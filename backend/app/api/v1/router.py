"""Aggregates all v1 endpoint routers under one APIRouter."""

from fastapi import APIRouter

from app.api.v1.endpoints import health, ingestion, query

api_router = APIRouter()
api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(ingestion.router, prefix="/ingest", tags=["ingestion"])
api_router.include_router(query.router, prefix="/query", tags=["query"])
