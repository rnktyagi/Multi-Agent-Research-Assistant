from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.graph import workflow


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's research question.")


class ResearchResponse(BaseModel):
    report: str
    objectives: list[str]
    is_approved: bool
    improvements: list[str]
    retries_used: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Research assistant graph compiled and ready.")
    app.state.research_graph = workflow.compile()
    yield
    print("Shutting down.")


app = FastAPI(title="Multi-Agent Research Assistant", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
async def run_research(payload: ResearchRequest, request: Request):
    research_graph = getattr(request.app.state, "research_graph", None)
    if research_graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Research graph is not initialized.",
        )

    try:
        result = await research_graph.ainvoke({
            "user_query": payload.query,
            "retry": 0,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Research pipeline failed: {e}")

    return ResearchResponse(
        report=result.get("written_report", ""),
        objectives=result.get("objectives", []),
        is_approved=result.get("is_approved", False),
        improvements=result.get("improvements", []),
        retries_used=result.get("retry", 0),
    )


frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.is_dir():
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")