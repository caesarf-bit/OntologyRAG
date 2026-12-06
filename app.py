import json

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import retrieval_pipeline_UI as pipeline  # your existing script, saved as pipeline.py (see the edits below)

app = FastAPI()

# Local Qdrant (path=...) allows one client at a time, and the monitor files are
# overwritten on every run, so process one analysis at a time.
# lock = threading.Lock()

NO_INFO = "I do not have enough information to analyze this architecture."

# Stage numbers the frontend shows (index.html: STAGES), in pipeline order.
STAGE_IDENTIFY, STAGE_COUNTER, STAGE_ANSWER = 0, 1, 2


class AnalyzeRequest(BaseModel):
    description: str = Field(min_length=20, max_length=8000)


def event(**kw) -> str:
    return json.dumps(kw) + "\n"  # one JSON object per line (NDJSON)


def analyze_stream(description: str):
    """Yields events: stage, meta (weakness names), token (answer text), done / error."""
    # with lock:
    try:
        # Stage 0: identify_architecture_weaknesses (plus the ontology build that follows it)
        yield event(event="stage", stage=STAGE_IDENTIFY)
        weaknesses_csv = pipeline.initialize_environment()
        ids = pipeline.identify_architecture_weaknesses(weaknesses_csv, description)
        ontology, weakness_chunks = pipeline.construct_ontology(ids[:3], description)
        if not ontology:
            yield event(event="token", text=NO_INFO)
            yield event(event="done")
            return

        # Stage 1: add_counter_tactics
        yield event(event="stage", stage=STAGE_COUNTER)
        ontology, tactic_chunks = pipeline.add_counter_tactics(ontology, description)
        chunks = pipeline.dedupe_chunks(weakness_chunks + tactic_chunks)

        # Stage 2: final answer, streamed token by token
        yield event(event="stage", stage=STAGE_ANSWER)
        yield event(event="meta", weaknesses=[{"id": k, "name": v["name"]} for k, v in ontology.items()])
        for text in pipeline.stream_final_answer(chunks, ontology, description):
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
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
