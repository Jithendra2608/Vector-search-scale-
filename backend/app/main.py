from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.routers import bench, ingest, search

app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.1.0",
    description="A visual lab for semantic search: load documents, watch each step, and compare speed vs accuracy.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router)
app.include_router(bench.router)
app.include_router(search.router)


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": settings.PROJECT_NAME}
