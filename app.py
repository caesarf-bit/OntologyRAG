import base64
import json
import time
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import constants
import query_log
import retrieval_pipeline_UI as pipeline

app = FastAPI()
query_log.init_db()

PIPELINE = "annotation-driven"  # how this app's requests are labelled in the log

NO_INFO = "I do not have enough information to analyze this architecture."

# Stage numbers the frontend shows (index.html: STAGES), in pipeline order.
STAGE_ANALYZE, STAGE_ANSWER = 0, 1

# Image limits (index.html uses the same count and size)
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 3_750_000  # per image, after base64 decoding


class Image(BaseModel):
    media_type: Literal["image/png", "image/jpeg", "image/gif", "image/webp"]
    data: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)  # base64, without the "data:...;base64," prefix

    @field_validator("data")
    @classmethod
    def valid_base64(cls, value: str) -> str:
        if not base64.b64decode(value, validate=True):  # raises ValueError on bad input
            raise ValueError("empty image")
        return value


class AnalyzeRequest(BaseModel):
    description: str = Field(min_length=20, max_length=8000)
    participant_id: str = Field(default="", pattern=r"^[0-9]{0,3}$")  # optional, up to 3 digits
    images: list[Image] = Field(default_factory=list, max_length=MAX_IMAGES)


def event(**kw) -> str:
    return json.dumps(kw) + "\n"  # one JSON object per line (NDJSON)


def dictionary_for_log(identified: list, dictionary: dict) -> dict:
    """What the log keeps: every weakness ID the model identified, plus the weaknesses
    that were analyzed with the counter tactics mapped to each of them."""
    return {
        "identified": identified,
        "weaknesses": [
            {
                "id": wid,
                "name": w["name"],
                "tactics": [{"id": tid, "name": t["name"]} for tid, t in w.get("tactics", {}).items()],
            }
            for wid, w in dictionary.items()
        ],
    }


def analyze_stream(description: str, participant_id: str = "", images: list[dict] | None = None):
    """Yields events: stage, meta (weakness names), token (answer text), done / error."""
    t0 = time.perf_counter()
    status, error = "incomplete", None
    identified, dictionary, chunks, parts = [], {}, [], []
    try:
        # Stage 0: identify weaknesses, build the dictionary and add counter tactics
        yield event(event="stage", stage=STAGE_ANALYZE)
        weaknesses_csv = pipeline.initialize_environment()
        identified = pipeline.identify_architecture_weaknesses(weaknesses_csv, description, images)
        dictionary, weakness_chunks = pipeline.construct_dictionary(identified, description)
        chunks = weakness_chunks
        if not dictionary:
            parts.append(NO_INFO)
            status = "ok"
            yield event(event="token", text=NO_INFO)
            yield event(event="done")
            return

        dictionary, tactic_chunks = pipeline.add_counter_tactics(dictionary, description)
        chunks = pipeline.dedupe_chunks(weakness_chunks + tactic_chunks)

        # Stage 1: final answer, streamed token by token
        yield event(event="stage", stage=STAGE_ANSWER)
        yield event(event="meta", weaknesses=[{"id": k, "name": v["name"]} for k, v in dictionary.items()])
        for text in pipeline.stream_final_answer(chunks, dictionary, description, images):
            parts.append(text)
            yield event(event="token", text=text)

        status = "ok"
        yield event(event="done")
    except Exception as e:
        status, error = "error", str(e)
        yield event(event="error", detail=f"Analysis failed: {e}")
    finally:
        # also runs if the client disconnects mid-stream (status stays "incomplete");
        # whatever was gathered before a failure is still logged
        query_log.log_request(
            description=description,
            image_attached=bool(images),
            participant_id=participant_id or None,
            retrieved_ids=query_log.chunk_ids(chunks),
            response="".join(parts),
            status=status,
            error=error,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            collection=constants.db_name,
            top_k=None,  # this pipeline retrieves per weakness/tactic, not one top_k
            model=query_log.model_name(constants.chat_model),
            pipeline=PIPELINE,
            dictionary=dictionary_for_log(identified, dictionary) if identified else None,
        )


# A plain `def` generator is iterated in FastAPI's thread pool, so the slow LLM
# calls don't block the server. Input validation errors still return a normal 422.
@app.post("/api/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    return StreamingResponse(
        analyze_stream(req.description.strip(), req.participant_id, [i.model_dump() for i in req.images]),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # keep proxies from buffering
    )


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")