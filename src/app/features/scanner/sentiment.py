import hashlib
import json
import logging
import sqlite3
from collections.abc import Callable, Collection
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import NamedTuple, Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.core import sidecar
from app.core.settings import get_settings
from app.features.scanner import headlines
from app.features.scanner.headlines import Event
from app.features.scanner.news import Headline, NewsRepository, NewsStore, Sentiment

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PinnedSentimentModel:
    repo: str
    revision: str
    license: str
    commercial: bool
    folder: Path
    files: dict[str, str]

    @property
    def model_id(self) -> str:
        return f"{self.repo}@{self.revision[:7]}"


PINNED_MODELS: dict[str, PinnedSentimentModel] = {
    "ProsusAI/finbert": PinnedSentimentModel(
        repo="ProsusAI/finbert",
        revision="0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
        license="CC BY-NC-SA 4.0",
        commercial=False,
        folder=Path("data/models/finbert"),
        files={
            "model.safetensors": "e5897858ff819aad7629b96ce521ae5477952d03634ef5dd30ed2d76357a9f00",
            "config.json": "f6449ddda85eb726207a40be59c0cd3bd4b142ccb27298d5e45f9ae3396b1abe",
            "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            "tokenizer_config.json": (
                "ffc7913f6084b138dad68de5a0c2f0ee25ac983709260901e01f53be5796b9d9"
            ),
            "special_tokens_map.json": (
                "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"
            ),
        },
    ),
    "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis": PinnedSentimentModel(
        repo="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
        revision="ae0eab9ad336d7d548e0efe394b07c04bcaf6e91",
        license="Apache-2.0",
        commercial=True,
        folder=Path("data/models/sentiment-commercial"),
        files={
            "model.safetensors": "c0b61385e4482edd179b69042c014dcb53a79431784f34a0171f5d43b092feaa",
            "config.json": "c4128a9b546f4ea50590ca60db1e2bbadfd3726b8e1e70441be1b741a1083a72",
            "tokenizer.json": "6f95e8747d56797c00cb088bedbfac0a7b7d84d1d4a7503f0507c568c4ba583b",
            "tokenizer_config.json": (
                "5066b57002ab15418f3472aa53a8b083878f84050e8153ba62b9d40e10651a4c"
            ),
            "special_tokens_map.json": (
                "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d"
            ),
            "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
            "merges.txt": "fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862",
        },
    ),
}

REPO = "ProsusAI/finbert"
REVISION = PINNED_MODELS[REPO].revision
MODEL_DIR = PINNED_MODELS[REPO].folder
NONCOMMERCIAL_REPOS = frozenset(repo for repo, spec in PINNED_MODELS.items() if not spec.commercial)


def spec_for(repo: str | None = None) -> PinnedSentimentModel:
    """Return the pinned sentiment model metadata for `repo`, refusing unpinned repos."""
    name = (repo or REPO).strip()
    if name not in PINNED_MODELS:
        pinned = ", ".join(sorted(PINNED_MODELS))
        raise RuntimeError(
            f"SENTIMENT_MODEL_REPO={name!r} does not select a different artifact; "
            f"only pinned sentiment models are allowed ({pinned}). Use the offline challenger lab."
        )
    return PINNED_MODELS[name]


def active_spec() -> PinnedSentimentModel:
    """Return the pinned sentiment model selected by `SENTIMENT_MODEL_REPO`."""
    try:
        configured = get_settings().sentiment_model_repo
    except Exception:
        configured = REPO
    return spec_for(configured)


def active_model_id() -> str:
    return active_spec().model_id


def active_model_dir() -> Path:
    spec = active_spec()
    return MODEL_DIR if spec.repo == REPO else spec.folder


def assert_model_license(
    repo: str,
    *,
    environment: str,
    allow_noncommercial: bool = False,
) -> None:
    """Refuse non-commercial sentiment weights (e.g. CC BY-NC-SA 4.0) in production."""
    spec = PINNED_MODELS.get(repo)
    is_noncommercial = (not spec.commercial) if spec is not None else (repo in NONCOMMERCIAL_REPOS)
    if environment == "production" and is_noncommercial and not allow_noncommercial:
        license_name = spec.license if spec is not None else "non-commercial"
        raise RuntimeError(
            f"{repo} weights are {license_name} (non-commercial) and cannot run in production; "
            "set SENTIMENT_MODEL_REPO to a commercially licensed model."
        )


def assert_pinned_finbert_license(
    configured_repo: str, *, environment: str, allow_noncommercial: bool = False
) -> None:
    """Require `SENTIMENT_MODEL_REPO` to name a pinned artifact and satisfy licensing."""
    spec = spec_for(configured_repo)
    assert_model_license(
        spec.repo, environment=environment, allow_noncommercial=allow_noncommercial
    )


MODEL = PINNED_MODELS[REPO].model_id
FALLBACK_BELOW = 0.8
CHUNK = 2000
BATCH = 64
TIMEOUT = 1800
PASSES = 5
OPEN_RATE = 0.34
MIN_GATE_SAMPLE = 1000
SCHEMA = """
CREATE TABLE IF NOT EXISTS sentiment_cache (
    text_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    score REAL NOT NULL,
    risk INTEGER NOT NULL,
    confidence REAL NOT NULL,
    positive REAL NOT NULL,
    negative REAL NOT NULL,
    neutral REAL NOT NULL,
    fallback INTEGER NOT NULL,
    processed TEXT NOT NULL,
    PRIMARY KEY (text_hash, model)
);
CREATE TABLE IF NOT EXISTS article_sentiment (
    article INTEGER PRIMARY KEY REFERENCES articles(id),
    text_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sentiment_gate (
    model TEXT PRIMARY KEY,
    tau REAL NOT NULL,
    open_rate REAL NOT NULL,
    sample INTEGER NOT NULL,
    computed TEXT NOT NULL
);
"""
UNMEASURED = """
SELECT c.text_hash, MIN(a.headline) AS headline FROM sentiment_cache c
JOIN article_sentiment s ON s.text_hash = c.text_hash
JOIN articles a ON a.id = s.article
WHERE c.model = ? AND c.uncertainty IS NULL
GROUP BY c.text_hash LIMIT ?
"""
UNSCORED = """
SELECT a.id, a.headline FROM articles a
LEFT JOIN article_sentiment s ON s.article = a.id
WHERE s.article IS NULL AND TRIM(a.headline) != ''
ORDER BY a.created DESC LIMIT ?
"""
CACHED = (
    "SELECT * FROM sentiment_cache "
    "WHERE model = ? AND text_hash IN (SELECT value FROM json_each(?))"
)
Scores = list[tuple[float, float, float]]
RunJob = Callable[..., sidecar.JobResult]


class SentimentError(RuntimeError):
    """Raised when FinBERT cannot score a batch of headlines."""


class Batch(NamedTuple):
    """The probabilities of positive, negative and neutral for each text, the model, and how
    much the score moved under dropout when that was measured."""

    model: str
    scores: Scores
    uncertainty: list[float] | None = None


Classify = Callable[[list[str]], Batch]


class SentimentStatus(BaseModel):
    enabled: bool = False
    model: str = Field(default_factory=active_model_id)
    scored: int = 0
    backlog: int = 0
    below: float | None = None
    last: datetime | None = None
    error: str | None = None


def digest(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()


def risk_of(event: Event) -> int:
    """From 1 to 5 how serious a setback the headline reports, read from its rule typing."""
    if event.veto:
        return 5
    if event.direction == "negative":
        return 4 if event.severity == "medium" else 3
    return 2 if event.direction == "neutral" and event.severity != "low" else 1


def record(
    text: str,
    scores: tuple[float, float, float],
    model: str,
    now: datetime,
    uncertainty: float | None = None,
) -> Sentiment:
    """The structured record of one text: score, risk, confidence, model, time and text hash."""
    positive, negative, neutral = scores
    confidence = max(scores)
    return Sentiment(
        text_hash=digest(text),
        model=model,
        score=positive - negative,
        risk=risk_of(headlines.classify(text.strip())),
        confidence=confidence,
        positive=positive,
        negative=negative,
        neutral=neutral,
        fallback=confidence < FALLBACK_BELOW,
        processed=now,
        uncertainty=uncertainty,
    )


def finbert(
    texts: list[str],
    run: RunJob = sidecar.run_job,
    folder: Path | None = None,
    *,
    model_spec: PinnedSentimentModel | None = None,
) -> Batch:
    """Score `texts` with the active pinned sentiment model in the sidecar, with the score's
    spread over five dropout passes; weights other than the pinned ones are refused."""
    spec = model_spec or active_spec()
    target = folder if folder is not None else active_model_dir()
    params = {"model_dir": str(target.resolve()), "batch": BATCH, "passes": PASSES}
    outcome = run("sentiment", params, {"data": pd.DataFrame({"text": texts})}, timeout=TIMEOUT)
    if outcome.status != "ok" or outcome.data is None:
        raise SentimentError(outcome.error or "The sidecar returned nothing")
    found = outcome.data
    if found["revision"] != spec.revision:
        raise SentimentError(f"FinBERT {found['revision'][:7]} ran; {spec.revision[:7]} is pinned")
    order = [found["labels"].index(name) for name in ("positive", "negative", "neutral")]
    return Batch(
        spec.model_id,
        [(row[order[0]], row[order[1]], row[order[2]]) for row in found["probabilities"]],
        found.get("uncertainty"),
    )


def ready(folder: Path | None = None) -> bool:
    """Whether the sidecar is set up and holds the active sentiment model weights."""
    target = folder if folder is not None else active_model_dir()
    return sidecar.available() and (target / "model.safetensors").exists()


class SentimentStore:
    """The records, in the news database: one for each text, and which article has which."""

    def __init__(self, news: NewsStore) -> None:
        self.news = news

    def connect(self) -> sqlite3.Connection:
        connection = self.news.connect()
        connection.executescript(SCHEMA)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(sentiment_cache)")}
        if "uncertainty" not in columns:
            connection.execute("ALTER TABLE sentiment_cache ADD COLUMN uncertainty REAL")
        return connection

    def unscored(self, limit: int) -> list[tuple[int, str]]:
        """The newest headlines that no record is linked to yet."""
        with closing(self.connect()) as connection:
            return [(row["id"], row["headline"]) for row in connection.execute(UNSCORED, (limit,))]

    def cached(self, hashes: Collection[str], model: str) -> dict[str, Sentiment]:
        """The records of `model` for the texts with these hashes."""
        if not hashes:
            return {}
        with closing(self.connect()) as connection:
            rows = connection.execute(CACHED, (model, json.dumps(sorted(hashes)))).fetchall()
        return {row["text_hash"]: row_to_sentiment(row) for row in rows}

    def add(self, records: list[Sentiment]) -> None:
        with closing(self.connect()) as connection, connection:
            connection.executemany(
                "INSERT OR IGNORE INTO sentiment_cache (text_hash, model, score, risk, "
                "confidence, positive, negative, neutral, fallback, processed, uncertainty) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        item.text_hash,
                        item.model,
                        item.score,
                        item.risk,
                        item.confidence,
                        item.positive,
                        item.negative,
                        item.neutral,
                        int(item.fallback),
                        item.processed.isoformat(),
                        item.uncertainty,
                    )
                    for item in records
                ],
            )

    def unmeasured(self, limit: int, model: str | None = None) -> list[tuple[str, str]]:
        """Texts scored before their uncertainty was measured: a headline for each."""
        target = model if model is not None else active_model_id()
        with closing(self.connect()) as connection:
            rows = connection.execute(UNMEASURED, (target, limit)).fetchall()
        return [(row["text_hash"], row["headline"]) for row in rows]

    def measured(self, spreads: dict[str, float], model: str | None = None) -> None:
        target = model if model is not None else active_model_id()
        with closing(self.connect()) as connection, connection:
            connection.executemany(
                "UPDATE sentiment_cache SET uncertainty = ? WHERE text_hash = ? AND model = ?",
                [(value, key, target) for key, value in spreads.items()],
            )

    def calibrate(self, now: datetime, model: str | None = None) -> float | None:
        """The gate's threshold: the spread below which OPEN_RATE of past measured headlines
        (processed <= now) fall, avoiding look-ahead threshold leakage into historical tests."""
        target = model if model is not None else active_model_id()
        with closing(self.connect()) as connection, connection:
            values = [
                row[0]
                for row in connection.execute(
                    "SELECT uncertainty FROM sentiment_cache "
                    "WHERE model = ? AND uncertainty IS NOT NULL AND processed <= ?",
                    (target, now.isoformat()),
                )
            ]
            if len(values) < MIN_GATE_SAMPLE:
                return None
            tau = float(np.quantile(values, OPEN_RATE))
            connection.execute(
                "INSERT OR REPLACE INTO sentiment_gate VALUES (?, ?, ?, ?, ?)",
                (target, tau, OPEN_RATE, len(values), now.isoformat()),
            )
        return tau

    def gate(self, model: str | None = None) -> float | None:
        target = model if model is not None else active_model_id()
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT tau FROM sentiment_gate WHERE model = ?", (target,)
            ).fetchone()
        return None if row is None else float(row[0])

    def link(self, links: dict[int, str]) -> None:
        with closing(self.connect()) as connection, connection:
            connection.executemany(
                "INSERT OR REPLACE INTO article_sentiment VALUES (?, ?)", list(links.items())
            )

    def counts(self, model: str) -> tuple[int, int, float | None, datetime | None]:
        """The records of `model`, the headlines without one, and the share below the threshold."""
        with closing(self.connect()) as connection:
            scored, below, last = connection.execute(
                "SELECT COUNT(*), AVG(fallback), MAX(processed) "
                "FROM sentiment_cache WHERE model = ?",
                (model,),
            ).fetchone()
            backlog = connection.execute(
                "SELECT COUNT(*) FROM articles a LEFT JOIN article_sentiment s ON s.article = a.id "
                "WHERE s.article IS NULL AND TRIM(a.headline) != ''"
            ).fetchone()[0]
        return scored, backlog, below, None if last is None else datetime.fromisoformat(last)


def row_to_sentiment(row: sqlite3.Row) -> Sentiment:
    return Sentiment(
        text_hash=row["text_hash"],
        model=row["model"],
        score=row["score"],
        risk=row["risk"],
        confidence=row["confidence"],
        positive=row["positive"],
        negative=row["negative"],
        neutral=row["neutral"],
        fallback=bool(row["fallback"]),
        processed=datetime.fromisoformat(row["processed"]),
        uncertainty=row["uncertainty"],
    )


class SentimentRepository(Protocol):
    """Common interface implemented by SQLite `SentimentStore` and `PostgresSentimentStore`."""

    def unscored(self, limit: int) -> list[tuple[int, str]]: ...

    def cached(self, hashes: Collection[str], model: str) -> dict[str, Sentiment]: ...

    def add(self, records: list[Sentiment]) -> None: ...

    def unmeasured(self, limit: int, model: str | None = None) -> list[tuple[str, str]]: ...

    def measured(self, spreads: dict[str, float], model: str | None = None) -> None: ...

    def calibrate(self, now: datetime, model: str | None = None) -> float | None: ...

    def gate(self, model: str | None = None) -> float | None: ...

    def link(self, links: dict[int, str]) -> None: ...

    def counts(self, model: str) -> tuple[int, int, float | None, datetime | None]: ...


class Scorer:
    """Gives every headline a sentiment record, scoring each distinct text once."""

    def __init__(
        self,
        news: NewsRepository | None = None,
        classify: Classify = finbert,
        usable: Callable[[], bool] = ready,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        store: SentimentRepository | None = None,
        model: str | None = None,
    ) -> None:
        if store is not None:
            self.store: SentimentRepository = store
        elif isinstance(news, NewsStore):
            self.store = SentimentStore(news)
        else:
            raise ValueError("Provide either a SQLite NewsStore or an explicit SentimentRepository")
        self.classify = classify
        self.usable = usable
        self.clock = clock
        self.lock = Lock()
        self.error: str | None = None
        self._model = model

    @property
    def model(self) -> str:
        return self._model if self._model is not None else active_model_id()

    def chunk(self, pending: list[tuple[int, str]]) -> None:
        """Score the headlines whose text has no record, and link every one of them to its text."""
        hashes = {article: digest(text) for article, text in pending}
        known = self.store.cached(set(hashes.values()), self.model)
        fresh = {
            hashes[article]: text.strip()
            for article, text in pending
            if hashes[article] not in known
        }
        if fresh:
            batch = self.classify(list(fresh.values()))
            now = self.clock()
            spreads: list[float | None] = (
                list(batch.uncertainty) if batch.uncertainty else [None] * len(batch.scores)
            )
            self.store.add(
                [
                    record(text, scores, batch.model, now, spread)
                    for text, scores, spread in zip(
                        fresh.values(), batch.scores, spreads, strict=True
                    )
                ]
            )
        self.store.link(hashes)

    def measure(self, limit: int = CHUNK) -> int:
        """Measure the uncertainty of up to `limit` texts scored before it was kept, then set
        the gate's threshold again; how many were measured."""
        pending = self.store.unmeasured(limit, self.model)
        if pending:
            batch = self.classify([text.strip() for _, text in pending])
            if batch.uncertainty is None:
                raise SentimentError("The sidecar measured no uncertainty")
            self.store.measured(
                dict(zip([key for key, _ in pending], batch.uncertainty, strict=True)),
                self.model,
            )
        self.store.calibrate(self.clock(), self.model)
        return len(pending)

    def score_new(self) -> int:
        """Score the headlines that have no record yet, a chunk at a time; how many were linked."""
        if not self.usable() or not self.lock.acquire(blocking=False):
            return 0
        done = 0
        try:
            while pending := self.store.unscored(CHUNK):
                self.chunk(pending)
                done += len(pending)
            if done:
                self.store.calibrate(self.clock(), self.model)
            self.error = None
        except Exception as exc:
            logger.exception("Sentiment scoring failed")
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.lock.release()
        return done

    def attach(self, items: list[Headline]) -> list[Headline]:
        """The headlines with their sentiment record, where there is one."""
        found = self.store.cached({digest(item.headline) for item in items}, self.model)
        return [
            item.model_copy(update={"sentiment": found.get(digest(item.headline))})
            for item in items
        ]

    def status(self) -> SentimentStatus:
        model = self.model
        scored, backlog, below, last = self.store.counts(model)
        return SentimentStatus(
            enabled=self.usable(),
            model=model,
            scored=scored,
            backlog=backlog,
            below=below,
            last=last,
            error=self.error,
        )
