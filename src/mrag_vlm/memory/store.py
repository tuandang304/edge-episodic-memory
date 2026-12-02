"""Baseline Local SQLite + FTS5 + FAISS SQ8/Flat Episodic Store.

Supports strict causal prefix filtering (`timestamp <= query_time_s`),
window filtering (`[window_start_s, query_time_s]`), dense-only, lexical-only,
and Reciprocal Rank Fusion (RRF) retrieval, plus save/reload bit-equivalence
verification (Playbook §3 Rule 8) and disk storage growth (MB/hour) measurement.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from mrag_vlm.perception.event_extractor import EventRecord


_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_FTS_STOP = {
    "the", "and", "for", "with", "what", "where", "when", "which", "who", "how",
    "was", "were", "did", "does", "are", "from", "into", "onto", "that", "this",
    "between", "after", "before", "smart", "home", "camera", "video", "query",
}


def sanitize_fts_query(text: str) -> str:
    tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(text) if len(t) >= 2 and t.lower() not in _FTS_STOP]
    if not tokens:
        return ""
    unique = list(dict.fromkeys(tokens))[:14]
    return " OR ".join(f'"{tok}"' for tok in unique)


class TextEmbedder:
    """Official BGE/BERT CLS-pooled L2-normalized embedder via pure transformers (zero sklearn/scipy deps)."""

    def __init__(self, model_id: str) -> None:
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        major = int(str(transformers.__version__).split(".", 1)[0])
        dtype_kw = {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}
        self.model = AutoModel.from_pretrained(model_id, **dtype_kw).to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out_chunks: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(texts), 64):
                batch = texts[start : start + 64]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                hidden = self.model(**enc)[0][:, 0]  # Official BGE CLS pooling
                normed = F.normalize(hidden.float(), p=2, dim=-1)
                out_chunks.append(normed.cpu().numpy().astype(np.float32))
        return np.concatenate(out_chunks, axis=0)


class EpisodicMemoryStore:
    """SQLite + FTS5 + FAISS episodic memory store (one DB + FAISS per stream or unified with stream_id filter)."""

    def __init__(
        self,
        store_dir: Path,
        embedder: TextEmbedder,
        faiss_index_type: str = "sq8",
        rrf_k0: int = 60,
    ) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "episodic.db"
        self.faiss_path = self.store_dir / "vectors.faiss"
        self.idmap_path = self.store_dir / "idmap.npy"
        self.embedder = embedder
        self.faiss_index_type = faiss_index_type
        self.rrf_k0 = rrf_k0

        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

        self.index: faiss.Index | None = None
        self.event_ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self._raw_vectors: list[np.ndarray] = []

    def execute_fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self.conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def _configure_pragmas(self) -> None:
        # Safeguard B2: explicit WAL + bounded cache_size + predictable wal_autocheckpoint
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA cache_size=-32768;")  # 32 MiB cap
        self.conn.execute("PRAGMA wal_autocheckpoint=500;")

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY,
                stream_id TEXT NOT NULL,
                suite TEXT NOT NULL,
                t_start REAL NOT NULL,
                t_end REAL NOT NULL,
                timestamp REAL NOT NULL,
                objects_json TEXT NOT NULL,
                objects_text TEXT NOT NULL,
                description TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                keyframe_path TEXT NOT NULL,
                motion_score REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_events_stream_time ON events(stream_id, timestamp, t_start, t_end);

            CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
                stream_id UNINDEXED,
                objects_text,
                description,
                content='events',
                content_rowid='event_id'
            );
            """
        )
        self.conn.commit()

    def ingest_events(self, records: list[EventRecord]) -> None:
        if not records:
            return
        texts_to_embed: list[str] = []
        rows_sql = []
        for r in records:
            obj_labels = [f"{o['label']} {o['zone']}" for o in r.detected_objects]
            obj_txt = ", ".join(obj_labels) if obj_labels else "none"
            embed_doc = f"[{r.timestamp:.1f}s] Objects: {obj_txt}. {r.natural_language_description}"
            texts_to_embed.append(embed_doc)
            rows_sql.append(
                (
                    r.event_id,
                    r.stream_id,
                    r.suite,
                    r.t_start,
                    r.t_end,
                    r.timestamp,
                    json.dumps(r.detected_objects, separators=(",", ":")),
                    obj_txt,
                    r.natural_language_description,
                    r.confidence_score,
                    r.keyframe_path,
                    r.motion_score,
                )
            )

        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO events(
                    event_id, stream_id, suite, t_start, t_end, timestamp,
                    objects_json, objects_text, description, confidence_score, keyframe_path, motion_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows_sql,
            )
            self.conn.executemany(
                """
                INSERT INTO events_fts(rowid, stream_id, objects_text, description)
                VALUES (?, ?, ?, ?);
                """,
                [(r[0], r[1], r[7], r[8]) for r in rows_sql],
            )

        vecs = self.embedder.encode(texts_to_embed)
        self._raw_vectors.append(vecs)
        new_ids = np.array([r.event_id for r in records], dtype=np.int64)
        self.event_ids = np.concatenate([self.event_ids, new_ids], axis=0)
        self._rebuild_faiss()

    def _rebuild_faiss(self) -> None:
        if not self._raw_vectors:
            return
        all_vecs = np.concatenate(self._raw_vectors, axis=0).astype(np.float32)
        d = all_vecs.shape[1]
        if self.faiss_index_type == "sq8" and len(all_vecs) >= 4:
            idx = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
            idx.train(all_vecs)
            idx.add(all_vecs)
            self.index = idx
        else:
            idx = faiss.IndexFlatIP(d)
            idx.add(all_vecs)
            self.index = idx

    def save(self) -> None:
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        self.conn.commit()
        if self.index is not None:
            faiss.write_index(self.index, str(self.faiss_path))
            np.save(str(self.idmap_path), self.event_ids)

    @classmethod
    def load(cls, store_dir: Path, embedder: TextEmbedder, faiss_index_type: str = "sq8", rrf_k0: int = 60) -> "EpisodicMemoryStore":
        inst = cls(store_dir=store_dir, embedder=embedder, faiss_index_type=faiss_index_type, rrf_k0=rrf_k0)
        if inst.faiss_path.is_file() and inst.idmap_path.is_file():
            inst.index = faiss.read_index(str(inst.faiss_path))
            inst.event_ids = np.load(str(inst.idmap_path))
        return inst

    def close(self) -> None:
        self.conn.close()

    def retrieve(
        self,
        stream_id: str,
        query: str,
        causal_t_q: float,
        window_start_s: float | None = None,
        top_k: int = 5,
        mode: str = "hybrid_rrf",
    ) -> list[dict[str, Any]]:
        """Retrieves events strictly satisfying `timestamp <= causal_t_q` (and overlapping window if given)."""
        with self._lock:
            return self._retrieve_unlocked(
                stream_id=stream_id,
                query=query,
                causal_t_q=causal_t_q,
                window_start_s=window_start_s,
                top_k=top_k,
                mode=mode,
            )

    def _retrieve_unlocked(
        self,
        stream_id: str,
        query: str,
        causal_t_q: float,
        window_start_s: float | None = None,
        top_k: int = 5,
        mode: str = "hybrid_rrf",
    ) -> list[dict[str, Any]]:
        # 1. Fetch candidate valid event_ids from SQLite under strict causal prefix + optional time window
        if window_start_s is not None:
            cur = self.conn.execute(
                """
                SELECT event_id, stream_id, suite, t_start, t_end, timestamp,
                       objects_json, objects_text, description, confidence_score, keyframe_path
                FROM events
                WHERE stream_id = ? AND timestamp <= ? AND t_end >= ? AND t_start <= ?
                ORDER BY timestamp ASC;
                """,
                (stream_id, causal_t_q, window_start_s, causal_t_q),
            )
        else:
            cur = self.conn.execute(
                """
                SELECT event_id, stream_id, suite, t_start, t_end, timestamp,
                       objects_json, objects_text, description, confidence_score, keyframe_path
                FROM events
                WHERE stream_id = ? AND timestamp <= ?
                ORDER BY timestamp ASC;
                """,
                (stream_id, causal_t_q),
            )
        valid_rows = {int(r["event_id"]): dict(r) for r in cur.fetchall()}
        if not valid_rows:
            return []

        # 2. Dense semantic search via FAISS
        dense_ranks: dict[int, int] = {}
        dense_scores: dict[int, float] = {}
        if mode in ("hybrid_rrf", "dense_only") and self.index is not None and len(self.event_ids) > 0:
            q_vec = self.embedder.encode([query])
            search_k = min(len(self.event_ids), max(top_k * 12, 64))
            sims, idxs = self.index.search(q_vec, search_k)
            rank = 1
            for sim, pos in zip(sims[0], idxs[0]):
                if pos < 0 or pos >= len(self.event_ids):
                    continue
                eid = int(self.event_ids[pos])
                if eid in valid_rows and eid not in dense_ranks:
                    dense_ranks[eid] = rank
                    dense_scores[eid] = float(sim)
                    rank += 1
            # Ensure all valid rows in this stream get ranked if search_k missed them in multi-stream index
            if len(dense_ranks) < min(top_k, len(valid_rows)):
                missing_eids = [eid for eid in valid_rows if eid not in dense_ranks]
                docs = [
                    f"[{valid_rows[e]['timestamp']:.1f}s] Objects: {valid_rows[e]['objects_text']}. {valid_rows[e]['description']}"
                    for e in missing_eids
                ]
                d_vecs = self.embedder.encode(docs)
                extra_sims = (d_vecs @ q_vec[0]).tolist()
                for eid, s in sorted(zip(missing_eids, extra_sims), key=lambda x: -x[1]):
                    dense_ranks[eid] = rank
                    dense_scores[eid] = float(s)
                    rank += 1

        # 3. Lexical FTS5 BM25 search
        lex_ranks: dict[int, int] = {}
        lex_scores: dict[int, float] = {}
        if mode in ("hybrid_rrf", "lexical_only"):
            fts_q = sanitize_fts_query(query)
            if fts_q:
                fcur = self.conn.execute(
                    """
                    SELECT rowid AS event_id, -bm25(events_fts) AS bm25_score
                    FROM events_fts
                    WHERE events_fts MATCH ? AND stream_id = ?
                    ORDER BY bm25(events_fts) ASC
                    LIMIT ?;
                    """,
                    (fts_q, stream_id, max(top_k * 8, 50)),
                )
                rank = 1
                for fr in fcur.fetchall():
                    eid = int(fr["event_id"])
                    if eid in valid_rows:
                        lex_ranks[eid] = rank
                        lex_scores[eid] = float(fr["bm25_score"])
                        rank += 1

        # 4. Score & sort
        scored: list[tuple[float, int]] = []
        for eid in valid_rows:
            if mode == "dense_only":
                s = dense_scores.get(eid, -1e9)
            elif mode == "lexical_only":
                s = lex_scores.get(eid, -1e9) if eid in lex_ranks else (-1000.0 + valid_rows[eid]["timestamp"] * 1e-6)
            else:
                r_d = dense_ranks.get(eid)
                r_l = lex_ranks.get(eid)
                s = 0.0
                if r_d is not None:
                    s += 1.0 / (self.rrf_k0 + r_d)
                if r_l is not None:
                    s += 1.0 / (self.rrf_k0 + r_l)
                if s == 0.0:
                    s = -1000.0 + valid_rows[eid]["timestamp"] * 1e-6
            scored.append((s, eid))

        scored.sort(key=lambda x: (-x[0], -valid_rows[x[1]]["timestamp"]))
        results: list[dict[str, Any]] = []
        for rank_idx, (score, eid) in enumerate(scored[:top_k], 1):
            row = dict(valid_rows[eid])
            row["retrieval_score"] = round(float(score), 6)
            row["dense_score"] = round(float(dense_scores.get(eid, 0.0)), 6)
            row["lex_score"] = round(float(lex_scores.get(eid, 0.0)), 6)
            row["rank"] = rank_idx
            row["detected_objects"] = json.loads(row.pop("objects_json"))
            results.append(row)
        return results

    def compute_storage_bytes(self, keyframe_paths: list[str]) -> dict[str, int]:
        db_bytes = 0
        for p in (self.db_path, Path(str(self.db_path) + "-wal"), Path(str(self.db_path) + "-shm")):
            if p.is_file():
                db_bytes += p.stat().st_size
        faiss_bytes = self.faiss_path.stat().st_size if self.faiss_path.is_file() else 0
        id_bytes = self.idmap_path.stat().st_size if self.idmap_path.is_file() else 0
        img_bytes = 0
        for kp in set(keyframe_paths):
            if os.path.isfile(kp):
                img_bytes += os.path.getsize(kp)
        return {
            "sqlite_bytes": db_bytes,
            "faiss_bytes": faiss_bytes + id_bytes,
            "keyframes_bytes": img_bytes,
            "total_bytes": db_bytes + faiss_bytes + id_bytes + img_bytes,
        }
