import json

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import retrieval_pipeline_UI_rag_only as pipeline

app = FastAPI()

# Qdrant runs as a server and the client is shared, so requests from several users
# can be handled at the same time without a lock.

NO_INFO = "I do not have enough information to answer your query."

# Stage numbers the frontend shows (static_rag_only/index.html: STAGES), in pipeline order.
STAGE_RETRIEVE, STAGE_ANSWER = 0, 1


class AnalyzeRequest(BaseModel):
    description: str = Field(min_length=20, max_length=8000)


def event(**kw) -> str:
    return json.dumps(kw) + "\n"  # one JSON object per line (NDJSON)


def analyze_stream(description: str):
    """Yields events: stage, token (answer text), done / error."""
    try:
        # Stage 0: retrieve the top matching chunks
        yield event(event="stage", stage=STAGE_RETRIEVE)
        chunks = pipeline.retrieve(description)
        if not chunks:
            yield event(event="token", text=NO_INFO)
            yield event(event="done")
            return

        # Stage 1: final answer, streamed token by token
        yield event(event="stage", stage=STAGE_ANSWER)
        for text in pipeline.stream_final_answer(chunks, description):
            yield event(event="token", text=text)

        yield event(event="done")
    except Exception as e:
        yield event(event="error", detail=f"Analysis failed: {e}")


# A plain `def` generator is iterated in FastAPI's thread pool, so the slow LLM
# calls don't block the server. Input validation errors still return a normal 422.
@app.post("/api/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    return StreamingResponse(
        analyze_stream(req.description.strip()),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # keep proxies from buffering
    )


@app.get("/")
def index():
    return FileResponse("static/index_rag_only.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
