"""HTTP service: classify a text and show the training examples behind the answer."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, StringConstraints

from .classifier import NeighbourVote
from .data import TAXONOMIES, Split, load
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever

NEIGHBOURS = 80  # chosen on the dev split, see reports/results.json
BALANCE = 0.5
LEXICAL_WEIGHT = 0.7


class ClassifyRequest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    taxonomy: Literal["emotion", "ekman", "sentiment"] = "ekman"


class Neighbour(BaseModel):
    text: str
    label: str


class ClassifyResponse(BaseModel):
    label: str
    share_of_vote: float  # not a calibrated probability
    matched: bool  # False when no training text shares anything with the query
    neighbours: list[Neighbour]


class Engine:
    def __init__(self, train: Split):
        self.train = train
        self.retriever = HybridRetriever(
            BM25Retriever(), DenseRetriever(), lexical_weight=LEXICAL_WEIGHT
        ).fit(train.texts)
        self.votes = {t: NeighbourVote(train.relabel(t), BALANCE) for t in TAXONOMIES}

    def classify(self, text: str, taxonomy: str) -> ClassifyResponse:
        hits = self.retriever.search([text], min(NEIGHBOURS, len(self.train)))
        vote = self.votes[taxonomy]
        scores = vote.scores(hits)[0]
        best = int(scores.argmax())
        matched = [int(d) for d, s in zip(hits[0][0], hits[1][0], strict=True) if s > 0]
        return ClassifyResponse(
            label=vote.classes[best],
            share_of_vote=round(float(scores[best]), 4),
            matched=bool(matched),
            neighbours=[
                Neighbour(
                    text=self.train.texts[d], label=TAXONOMIES[taxonomy][self.train.labels[d]]
                )
                for d in matched[:5]
            ],
        )


def create_app(train: Split | None = None) -> FastAPI:
    """Tests pass a small `train` split. In production the dataset is loaded at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        data = train or load(Path(os.getenv("DATA_DIR", "data")))[0]
        app.state.engine = Engine(data)
        yield

    app = FastAPI(title="Hybrid emotion retrieval", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict[str, int | str]:
        return {"status": "ok", "indexed_texts": len(request.app.state.engine.train)}

    @app.post("/classify")
    def classify(body: ClassifyRequest, request: Request) -> ClassifyResponse:
        return request.app.state.engine.classify(body.text, body.taxonomy)

    return app


app = create_app()
