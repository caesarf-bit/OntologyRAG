import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import List, Optional

# One database for every pipeline. The path is anchored to this file, so it doesn't
# depend on the folder an app is started from (and the viewer reads the same file).
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "rag_logs.db")
_local = threading.local()  # one connection per worker thread


def _conn() -> sqlite3.Connection:
    c = getattr(_local, "conn", None)
    if c is None:
        c = sqlite3.connect(DB_PATH, timeout=10)
        c.execute("PRAGMA journal_mode=WAL")
        _local.conn = c
    return c


def init_db() -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = _conn()
    c.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id            TEXT PRIMARY KEY,
            created_at    TEXT NOT NULL,
            description   TEXT NOT NULL,
            retrieved_ids TEXT NOT NULL,   -- JSON list of Qdrant point IDs
            response      TEXT,
            status        TEXT NOT NULL,   -- ok | error | incomplete
            error         TEXT,
            latency_ms    INTEGER,
            collection    TEXT,
            top_k         INTEGER,         -- NULL when the pipeline has no single top_k
            model         TEXT,            -- the chat model
            pipeline      TEXT DEFAULT 'rag_only',   -- rag_only | dictionary
            dictionary      TEXT,            -- JSON: identified weaknesses + counter tactics (dictionary pipeline)
            flagged       INTEGER DEFAULT 0          -- 1 = marked in the log viewer for analysis
            ,participant_id TEXT                     -- up to 3 digits, text so that "007" stays "007"
            ,image_attached INTEGER DEFAULT 0        -- 1 = the request came with an image
        )""")
    # older databases get the new columns; their existing rows count as 'rag_only' / not flagged
    cols = {row[1] for row in c.execute("PRAGMA table_info(requests)")}
    for name, ddl in (("pipeline", "TEXT DEFAULT 'rag_only'"), ("dictionary", "TEXT"), ("flagged", "INTEGER DEFAULT 0"),
                      ("participant_id", "TEXT"), ("image_attached", "INTEGER DEFAULT 0")):
        if name not in cols:
            try:
                c.execute(f"ALTER TABLE requests ADD COLUMN {name} {ddl}")
            except sqlite3.OperationalError:
                pass  # another app process added it first
    c.commit()


def log_request(*, description: str, retrieved_ids: List[str], response: str,
                status: str, error: Optional[str], latency_ms: int,
                collection: str, top_k: Optional[int], model: str,
                pipeline: str = "rag_only", dictionary: Optional[dict] = None,
                participant_id: Optional[str] = None, image_attached: bool = False) -> None:
    try:
        c = _conn()
        c.execute(
            """INSERT INTO requests
               (id, created_at, description, retrieved_ids, response, status, error,
                latency_ms, collection, top_k, model, pipeline, dictionary, participant_id, image_attached)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (str(uuid.uuid4()), datetime.now(timezone.utc).isoformat(), description,
             json.dumps(retrieved_ids), response, status, error, latency_ms,
             collection, top_k, model, pipeline,
             json.dumps(dictionary, ensure_ascii=False) if dictionary else None,
             participant_id, int(image_attached)),
        )
        c.commit()
    except Exception as e:  # logging must never break the request
        print(f"[log] failed to write log entry: {e}")


# ---- small helpers shared by the apps ----

def chunk_ids(chunks) -> List[str]:
    # langchain-qdrant puts the point id in metadata["_id"] (check your version)
    return [str(c.metadata.get("_id", "")) for c in chunks]


def model_name(m) -> str:
    # LangChain classes store the name under different attributes
    for attr in ("model_name", "model", "model_id", "model_path"):
        v = getattr(m, attr, None)
        if isinstance(v, str) and v:
            return v
    return type(m).__name__