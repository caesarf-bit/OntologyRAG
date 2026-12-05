import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import pipeline  # your existing script, saved as pipeline.py (see the edits below)

app = FastAPI()

# Local Qdrant (path=...) allows one client at a time, and the monitor files are
# overwritten on every run, so process one analysis at a time.
lock = threading.Lock()

NO_INFO = "I do not have enough information to analyze this architecture."


class AnalyzeRequest(BaseModel):
    description: str = Field(min_length=20, max_length=8000)


def analyze(description: str) -> dict:
    weaknesses_csv = pipeline.initialize_environment()
    ids = pipeline.identify_architecture_weaknesses(weaknesses_csv, description)

    ontology, weakness_chunks = pipeline.construct_ontology(ids[:3], description)
    if not ontology:
        return {"weaknesses": [], "answer": NO_INFO}

    ontology, tactic_chunks = pipeline.add_counter_tactics(ontology, description)
    chunks = pipeline.dedupe_chunks(weakness_chunks + tactic_chunks)
    answer = pipeline.generate_final_answer(chunks, ontology, description)

    return {
        "weaknesses": [{"id": k, "name": v["name"]} for k, v in ontology.items()],
        "answer": answer,
    }


# A plain `def` endpoint runs in FastAPI's thread pool, so the slow LLM calls
# don't block the server.
@app.post("/api/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    with lock:
        try:
            return analyze(req.description.strip())
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
