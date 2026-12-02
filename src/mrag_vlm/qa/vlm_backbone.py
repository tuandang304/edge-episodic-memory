"""Single-resident quantized VLM wrapper (text-only ViT-skip path + visual prefill path).

Supports multi-GPU replica sharding on 2xT4 (one independent replica per GPU, locked
by a per-replica mutex) and single-GPU resident execution on Jetson Orin Nano 8 GB.
"""

from __future__ import annotations

import gc
import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from mrag_vlm.logging_utils import RunLogger

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _INFER_DEC = torch.inference_mode()
except ImportError:  # pragma: no cover - allows CPU unit tests without torch
    torch = None  # type: ignore[assignment]
    nn = object  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _INFER_DEC = lambda fn: fn  # noqa: E731


class PureW4A16Linear(nn.Module if torch is not None else object):  # type: ignore[misc]
    """Pure-PyTorch group-wise symmetric 4-bit weight-only linear layer (zero C++ deps).

    Guarantees true ~4.25 bits/weight (~1.4 GiB for 2.2B VLM) on ARM64 Jetson Tegra
    even when prebuilt bitsandbytes CUDA wheels are unavailable for JetPack's CUDA.
    """

    def __init__(self, linear: Any, group_size: int = 128) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.group_size = group_size

        w = linear.weight.detach().to(torch.float16)
        pad = (group_size - (self.in_features % group_size)) % group_size
        if pad > 0:
            w = F.pad(w, (0, pad))
        self.padded_in = int(w.shape[1])
        w_g = w.view(self.out_features, self.padded_in // group_size, group_size)
        max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        scales = (max_abs / 7.0).to(torch.float16)
        q = torch.clamp(torch.round(w_g / scales), -8, 7).to(torch.int8) + 8  # [0..15]
        q_flat = q.to(torch.uint8).view(self.out_features, self.padded_in)
        packed = (q_flat[:, 0::2] << 4) | (q_flat[:, 1::2] & 0x0F)

        self.register_buffer("qweight", packed.contiguous())
        self.register_buffer("scales", scales.squeeze(-1).contiguous())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.float16).contiguous())
        else:
            self.bias = None

    def forward(self, x: Any) -> Any:
        orig_dtype = x.dtype
        high = ((self.qweight >> 4) & 0x0F).to(torch.int8) - 8
        low = (self.qweight & 0x0F).to(torch.int8) - 8
        q_unpacked = torch.stack((high, low), dim=-1).view(self.out_features, self.padded_in)
        w_deq = (
            q_unpacked.view(self.out_features, self.padded_in // self.group_size, self.group_size).to(torch.float16)
            * self.scales.unsqueeze(-1)
        ).view(self.out_features, self.padded_in)
        if self.padded_in != self.in_features:
            w_deq = w_deq[:, : self.in_features]
        out = F.linear(x.to(torch.float16), w_deq, self.bias)
        return out.to(orig_dtype)


def quantize_language_linear_layers_w4a16(model: Any, group_size: int = 128) -> int:
    replaced = 0
    for name, module in list(model.named_children()):
        # Preserve vision patch/merger & final lm_head in FP16 for visual fidelity
        if name in ("visual", "vision_tower", "lm_head"):
            continue
        if isinstance(module, nn.Linear) and module.in_features >= 256 and module.in_features % 2 == 0:
            setattr(model, name, PureW4A16Linear(module, group_size=group_size))
            del module
            replaced += 1
        else:
            replaced += quantize_language_linear_layers_w4a16(module, group_size=group_size)
    return replaced


@dataclass
class ChoicePrediction:
    chosen_index: int
    option_probs: list[float]       # Calibrated/raw softmax over options A..E
    top_margin: float               # p_top1 - p_top2
    abstain_prob: float
    cited_event_ids: list[int]
    raw_text: str
    latency_s: float
    used_visual: bool


class _VLMReplica:
    def __init__(
        self,
        model_id: str,
        device: str,
        quantization: str,
        min_pixels: int,
        max_pixels: int,
        logger: RunLogger,
    ) -> None:
        self.device = device
        self.lock = threading.Lock()
        self.quant_mode_actual = quantization

        import transformers
        transformers.logging.set_verbosity_error()
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # Turing T4 (SM75) requires float16 compute; Ampere+ supports float16 cleanly everywhere
        compute_dtype = torch.float16 if device.startswith("cuda") else torch.float32

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
        }
        major = int(str(transformers.__version__).split(".", 1)[0])
        dtype_kw = {"dtype": compute_dtype} if major >= 5 else {"torch_dtype": compute_dtype}
        if device.startswith("cuda"):
            load_kwargs["attn_implementation"] = "sdpa"

        loaded = None
        if quantization == "int4" and device.startswith("cuda"):
            try:
                from transformers import BitsAndBytesConfig
                import bitsandbytes  # noqa: F401

                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                )
                loaded = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    quantization_config=bnb_cfg,
                    device_map={"": device},
                    **dtype_kw,
                    **load_kwargs,
                )
                self.quant_mode_actual = "int4_bnb_nf4"
            except (ImportError, RuntimeError, ValueError) as exc:
                logger.record_fallback("bnb_int4_unavailable_using_pytorch_w4a16", str(exc)[:160])
                loaded_cpu = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    device_map=None,
                    **dtype_kw,
                    **load_kwargs,
                )
                quantize_language_linear_layers_w4a16(loaded_cpu, group_size=128)
                gc.collect()
                loaded = loaded_cpu.to(device)
                torch.cuda.empty_cache()
                self.quant_mode_actual = "int4_pytorch_w4a16"

        if loaded is None:
            loaded = AutoModelForImageTextToText.from_pretrained(
                model_id,
                device_map={"": device} if device.startswith("cuda") else None,
                **dtype_kw,
                **load_kwargs,
            )
            if not device.startswith("cuda"):
                loaded = loaded.to(device)
            self.quant_mode_actual = "fp16" if compute_dtype == torch.float16 else "fp32"

        self.model = loaded.eval()
        self.option_token_ids: dict[str, int] = {}
        tok = self.processor.tokenizer
        for letter in ("A", "B", "C", "D", "E", "F"):
            ids = tok.encode(letter, add_special_tokens=False)
            self.option_token_ids[letter] = ids[0]

    @_INFER_DEC
    def caption_image(self, image: Image.Image, detected_summary: str, max_new_tokens: int = 44) -> tuple[str, float]:
        with self.lock:
            t0 = time.perf_counter()
            prompt_txt = (
                f"Detected objects: {detected_summary}. "
                "Describe the key objects, their attributes/colors, locations, and any active motion or state change in 1-2 concise factual sentences."
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt_txt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True)
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
            gen_ids = out.sequences[0, inputs["input_ids"].shape[1] :]
            caption = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            caption = " ".join(caption.split())

            # Mean token probability as VLM caption confidence
            token_probs = []
            for step_i, scores in enumerate(out.scores[: min(len(out.scores), len(gen_ids))]):
                probs = torch.softmax(scores[0].float(), dim=-1)
                tok_id = int(gen_ids[step_i].item())
                token_probs.append(float(probs[tok_id].item()))
            conf = float(np.mean(token_probs)) if token_probs else 0.5
            _ = time.perf_counter() - t0
            return caption, conf

    @_INFER_DEC
    def answer_mcq(
        self,
        prompt_text: str,
        num_options: int,
        images: list[Image.Image] | None = None,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
    ) -> ChoicePrediction:
        with self.lock:
            t0 = time.perf_counter()
            use_vis = bool(images)
            content: list[dict[str, Any]] = []
            if use_vis and images is not None:
                for _ in images:
                    content.append({"type": "image"})
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]

            chat_str = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if use_vis and images is not None:
                inputs = self.processor(text=[chat_str], images=images, return_tensors="pt", padding=True)
            else:
                # Text-only path: ViT vision encoder is completely skipped!
                inputs = self.processor(text=[chat_str], return_tensors="pt", padding=True)
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
            dt = time.perf_counter() - t0
            gen_ids = out.sequences[0, inputs["input_ids"].shape[1] :]
            raw_ans = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            letters = [chr(ord("A") + i) for i in range(num_options)]
            first_scores = out.scores[0][0].float()
            opt_logits = np.array([float(first_scores[self.option_token_ids[L]].item()) for L in letters], dtype=np.float64)
            scaled = (opt_logits - np.max(opt_logits)) / max(temperature, 1e-3)
            exp_v = np.exp(scaled)
            probs = (exp_v / np.sum(exp_v)).tolist()

            # Parse explicit option letter if present, else argmax of option logits
            chosen_idx = int(np.argmax(probs))
            m_let = re.match(r"^\s*\(?([A-F])\)?(?:\b|\s|\||\.|:)", raw_ans)
            if m_let:
                let = m_let.group(1)
                if let in letters:
                    chosen_idx = letters.index(let)

            cited = [int(x) for x in re.findall(r"\bE(\d+)\b", raw_ans)]
            sorted_p = sorted(probs, reverse=True)
            margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else 1.0

            return ChoicePrediction(
                chosen_index=chosen_idx,
                option_probs=[round(p, 6) for p in probs],
                top_margin=round(margin, 6),
                abstain_prob=round(probs[-1], 6),
                cited_event_ids=cited,
                raw_text=raw_ans,
                latency_s=dt,
                used_visual=use_vis,
            )

    @_INFER_DEC
    def generate_text(self, prompt_text: str, max_new_tokens: int = 56) -> tuple[str, float]:
        with self.lock:
            t0 = time.perf_counter()
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
            chat_str = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[chat_str], return_tensors="pt", padding=True)
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
            dt = time.perf_counter() - t0
            gen_ids = out[0, inputs["input_ids"].shape[1] :]
            txt = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            return txt, dt


class VLMBackbonePool:
    """Manages 1 or 2 GPU-resident VLM replicas for deterministic parallel execution."""

    def __init__(self, backbone_cfg: dict[str, Any], logger: RunLogger, max_replicas: int = 2) -> None:
        self.logger = logger
        self.model_id = str(backbone_cfg["vlm_id"])
        quant = str(backbone_cfg.get("quantization", "int4"))
        min_px = int(backbone_cfg.get("min_pixels", 100352))
        max_px = int(backbone_cfg.get("max_pixels", 351232))

        if torch.cuda.is_available():
            n_gpus = min(torch.cuda.device_count(), max_replicas)
            devices = [f"cuda:{i}" for i in range(n_gpus)]
        else:
            devices = ["cpu"]

        self.replicas = [
            _VLMReplica(self.model_id, dev, quant, min_px, max_px, logger)
            for dev in devices
        ]
        self._rr_lock = threading.Lock()
        self._rr_idx = 0

        param_count = sum(p.numel() for p in self.replicas[0].model.parameters())
        mem_info = logger.sample_memory()
        logger.emit_json(
            "model",
            {
                "vlm_id": self.model_id,
                "quantization_requested": quant,
                "quantization_actual": self.replicas[0].quant_mode_actual,
                "replicas": len(self.replicas),
                "devices": devices,
                "param_tensors_numel": param_count,
                "min_pixels": min_px,
                "max_pixels": max_px,
                "cuda_alloc_gib_after_load": mem_info["peak_cuda_alloc_gib"],
            },
        )

    @property
    def num_workers(self) -> int:
        return len(self.replicas)

    def _next_replica(self) -> _VLMReplica:
        with self._rr_lock:
            rep = self.replicas[self._rr_idx % len(self.replicas)]
            self._rr_idx += 1
            return rep

    def caption_image(self, image: Image.Image, detected_summary: str, max_new_tokens: int = 44) -> tuple[str, float]:
        rep = self._next_replica()
        return rep.caption_image(image, detected_summary, max_new_tokens=max_new_tokens)

    def generate_text(self, prompt_text: str, max_new_tokens: int = 56) -> tuple[str, float]:
        rep = self._next_replica()
        return rep.generate_text(prompt_text=prompt_text, max_new_tokens=max_new_tokens)

    def answer_mcq(
        self,
        prompt_text: str,
        num_options: int,
        images: list[Image.Image] | None = None,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
    ) -> ChoicePrediction:
        rep = self._next_replica()
        return rep.answer_mcq(
            prompt_text=prompt_text,
            num_options=num_options,
            images=images,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
