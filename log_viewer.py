import os
import secrets
import sqlite3
import json

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

load_dotenv()
if not os.environ.get("LOG_USER") or not os.environ.get("LOG_PASSWORD"):
    raise SystemExit("Set LOG_USER and LOG_PASSWORD (e.g. in .env) before starting the log viewer.")

from query_log import DB_PATH, init_db  # the file the apps write to

init_db()  # makes sure the `flagged` column exists before the read-only connections are used
security = HTTPBasic()


def auth(cred: HTTPBasicCredentials = Depends(security)):
    ok = secrets.compare_digest(cred.username, os.environ["LOG_USER"]) and \
         secrets.compare_digest(cred.password, os.environ["LOG_PASSWORD"])
    if not ok:
        raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})


# The dependency is applied to every route, so the page and the API are both protected.
app = FastAPI(dependencies=[Depends(auth)])


def db() -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)  # read-only
    c.row_factory = sqlite3.Row
    return c


def db_write() -> sqlite3.Connection:
    # only used by the delete and flag endpoints; everything else stays read-only
    return sqlite3.connect(DB_PATH, timeout=10)


@app.get("/")
def index():
    return FileResponse("static/logs.html")


def build_where(q: str, status: str, collection: str, flagged: str = "", participant_id: str = ""):
    where, args = "WHERE 1=1", []
    if q:
        like = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        where += " AND (description LIKE ? ESCAPE '\\' OR response LIKE ? ESCAPE '\\')"
        args += [like, like]
    if status:
        where += " AND status = ?"
        args.append(status)
    if collection:
        where += " AND collection = ?"
        args.append(collection)
    if flagged:
        where += " AND flagged = 1"
    if participant_id:
        where += " AND participant_id = ?"  # exact match
        args.append(participant_id)
    return where, args


@app.get("/api/logs")
def list_logs(q: str = "", status: str = "", collection: str = "", flagged: str = "",
              participant_id: str = "",
              limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0)):
    where, args = build_where(q, status, collection, flagged, participant_id)
    with db() as c:
        total = c.execute(f"SELECT COUNT(*) FROM requests {where}", args).fetchone()[0]
        rows = c.execute(
            f"SELECT id, created_at, substr(description, 1, 160) AS description, status, latency_ms, flagged "
            f"FROM requests {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            args + [limit, offset],
        ).fetchall()
    return {"total": total, "items": [dict(r) for r in rows]}


@app.get("/api/collections")
def list_collections():
    with db() as c:
        rows = c.execute(
            "SELECT collection AS name, COUNT(*) AS count FROM requests "
            "WHERE collection IS NOT NULL GROUP BY collection ORDER BY collection"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/logs/{rid}")
def get_log(rid: str):
    with db() as c:
        r = c.execute("SELECT * FROM requests WHERE id = ?", (rid,)).fetchone()
    if not r:
        raise HTTPException(404, "Not found")
    d = dict(r)
    d["retrieved_ids"] = json.loads(d["retrieved_ids"])
    d["dictionary"] = json.loads(d["dictionary"]) if d.get("dictionary") else None
    d["flagged"] = bool(d.get("flagged"))
    d["image_attached"] = bool(d.get("image_attached"))
    return d


class FlagBody(BaseModel):
    flagged: bool


@app.patch("/api/logs/{rid}/flag")
def flag_log(rid: str, body: FlagBody):
    c = db_write()
    try:
        n = c.execute("UPDATE requests SET flagged = ? WHERE id = ?", (int(body.flagged), rid)).rowcount
        c.commit()
    finally:
        c.close()
    if not n:
        raise HTTPException(404, "Not found")
    return {"id": rid, "flagged": body.flagged}


@app.delete("/api/logs/{rid}")
def delete_log(rid: str):
    c = db_write()
    try:
        deleted = c.execute("DELETE FROM requests WHERE id = ?", (rid,)).rowcount
        c.commit()
    finally:
        c.close()
    if not deleted:
        raise HTTPException(404, "Not found")
    return {"deleted": rid}


@app.delete("/api/logs")
def delete_logs(q: str = "", status: str = "", collection: str = "", flagged: str = "",
                participant_id: str = ""):
    """Deletes every record matching the given filters (no filters = all records)."""
    where, args = build_where(q, status, collection, flagged, participant_id)
    c = db_write()
    try:
        deleted = c.execute(f"DELETE FROM requests {where}", args).rowcount
        c.commit()
    finally:
        c.close()
    return {"deleted": deleted}