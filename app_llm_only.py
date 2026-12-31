import base64, json, time, query_log, constants
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import retrieval_pipeline_UI_llm_only as pipeline

query_log.init_db()

app = FastAPI()

# Stage numbers the frontend shows (static/index_llm_only.html: STAGES), in pipeline order.
# There is no retrieval here, so stage 0 is marked done as soon as stage 1 starts.
STAGE_ANSWER = 1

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

def analyze_stream(description: str, participant_id: str = "", images: list[dict] | None = None):
    t0 = time.perf_counter()
    status, error, parts = "incomplete", None, []
    try:
        yield event(event="stage", stage=STAGE_ANSWER)
        for text in pipeline.stream_final_answer(description, images):
            parts.append(text)
            yield event(event="token", text=text)

        status = "ok"
        yield event(event="done")
    except Exception as e:
        status, error = "error", str(e)
        yield event(event="error", detail=f"Analysis failed: {e}")
    finally:
        # also runs if the client disconnects mid-stream (status stays "incomplete")
        query_log.log_request(
            description=description, retrieved_ids=[], response="".join(parts),
            status=status, error=error, latency_ms=int((time.perf_counter() - t0) * 1000),
            collection="llm_only", top_k=None, pipeline="llm_only",
            model=query_log.model_name(constants.chat_model),
            participant_id=participant_id or None,
            image_attached=bool(images),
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
    return FileResponse("static/index_llm_only.html")


app.mount("/static", StaticFiles(directory="static"), name="static")