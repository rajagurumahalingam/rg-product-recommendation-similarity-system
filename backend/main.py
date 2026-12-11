"""FastAPI service for the product recommendation similarity engine.

Run:  uvicorn main:app --reload --port 8000   (from the backend folder)
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import random
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from engine import SimilarityEngine

engine: SimilarityEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = SimilarityEngine()
    print(f"Engine ready: {len(engine.df):,} products in {engine.load_seconds}s")
    yield


app = FastAPI(title="Product Recommendation Similarity API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendRequest(BaseModel):
    product_id: Optional[int] = Field(None, description="Catalogue row id of the query product")
    text: Optional[str] = Field(None, max_length=5000, description="Free product text (title, description, category...)")
    top_n: int = Field(10, ge=1, le=50)
    method: Literal["word2vec", "tfidf", "hybrid"] = "word2vec"
    alpha: float = Field(0.7, ge=0, le=1, description="Word2Vec weight in hybrid mode")
    same_category: bool = False

    @model_validator(mode="after")
    def one_query(self):
        if (self.product_id is None) == (not self.text):
            raise ValueError("Provide exactly one of product_id or text")
        return self


@app.get("/api/health")
def health():
    return {"status": "ok", "ready": engine is not None}


@app.get("/api/stats")
def stats():
    return engine.stats()


@app.get("/api/products/search")
def search(q: str = Query(..., min_length=1), limit: int = Query(8, ge=1, le=30)):
    return engine.search(q, limit)


@app.get("/api/products/random")
def random_products(n: int = Query(6, ge=1, le=24)):
    ids = random.sample(range(len(engine.df)), n)
    return [engine.product(i) for i in ids]


@app.get("/api/products/{product_id}")
def get_product(product_id: int):
    if not 0 <= product_id < len(engine.df):
        raise HTTPException(404, "Product not found")
    return engine.product(product_id)


@app.get("/api/words/{word}/similar")
def similar_words(word: str, topn: int = Query(10, ge=1, le=30)):
    return engine.similar_words(word, topn)


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    try:
        return engine.recommend(product_id=req.product_id, text=req.text, top_n=req.top_n,
                                method=req.method, alpha=req.alpha, same_category=req.same_category)
    except KeyError:
        raise HTTPException(404, "Product not found")
    except ValueError as e:
        raise HTTPException(422, str(e))
