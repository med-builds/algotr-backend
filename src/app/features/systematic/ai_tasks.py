import contextlib
import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import redis
import sqlalchemy as sa
from celery import shared_task

from app.core import audit
from app.core.broker import (
    get_crypto_data_client,
    get_news_client,
    get_stock_data_client,
    get_trading_client,
)
from app.core.database import engine as db_engine
from app.core.settings import Settings, get_settings
from app.features.scanner.news import NewsFeed, NewsRepository, NewsStore
from app.features.scanner.pg_stores import PostgresNewsRepository
from app.features.scanner.service import ROOT as SCANNER_ROOT
from app.features.scanner.service import Scanner
from app.features.systematic.agents import ROOT as AGENTS_ROOT
from app.features.systematic.agents import TIMEOUT, AgentDesk
from app.features.systematic.model_registry import AgentRegistry

logger = logging.getLogger(__name__)

LOCK_NAME = "ai-agents-run"
REDIS_LOCK_KEY = "algotr:ai:lock"
REDIS_BUSY_KEY = "algotr:ai:busy"
QUEUE_NAME = "ai"
LOCK_TTL_SECONDS = TIMEOUT + 600
QUEUED_TTL_SECONDS = 300
_LOCAL_LOCK = Lock()


def _redis_client(settings: Settings | None = None) -> redis.Redis | None:
    try:
        cfg = settings or get_settings()
        return redis.Redis.from_url(cfg.redis_url, socket_timeout=2, decode_responses=True)
    except Exception:
        return None


def _resolve_redis(root: Path, redis_client: Any) -> Any:
    if redis_client is not None:
        return redis_client
    return _redis_client() if root == AGENTS_ROOT else None


def busy_path(root: Path = AGENTS_ROOT) -> Path:
    return root / "busy.json"


def read_busy_marker(root: Path = AGENTS_ROOT, redis_client: Any = None) -> str | None:
    path = busy_path(root)
    try:
        payload = json.loads(path.read_text())
        if isinstance(payload, dict):
            expires_at = payload.get("expires_at")
            valid = True
            if isinstance(expires_at, str):
                try:
                    valid = datetime.fromisoformat(expires_at) > datetime.now(UTC)
                except ValueError:
                    valid = False
            if valid:
                value = payload.get("algorithm") or payload.get("status")
                return str(value) if value else "running"
    except (FileNotFoundError, ValueError, OSError):
        pass

    client = _resolve_redis(root, redis_client)
    if client is None:
        return None
    try:
        found = client.get(REDIS_BUSY_KEY)
        if found:
            return str(found)
    except Exception:
        return None
    return None


def set_busy_marker(
    status: str,
    *,
    ttl_seconds: int = LOCK_TTL_SECONDS,
    root: Path = AGENTS_ROOT,
    redis_client: Any = None,
) -> None:
    now = datetime.now(UTC)
    payload = {
        "status": status,
        "pid": os.getpid(),
        "started_at": now.isoformat(),
        "expires_at": (now + timedelta(seconds=ttl_seconds)).isoformat(),
    }
    path = busy_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))

    client = _resolve_redis(root, redis_client)
    if client is not None:
        try:
            client.set(REDIS_BUSY_KEY, status, ex=ttl_seconds)
        except Exception:
            logger.debug("Could not write Redis AI busy key", exc_info=True)


def clear_busy_marker(*, root: Path = AGENTS_ROOT, redis_client: Any = None) -> None:
    with contextlib.suppress(OSError):
        busy_path(root).unlink(missing_ok=True)

    client = _resolve_redis(root, redis_client)
    if client is not None:
        try:
            client.delete(REDIS_BUSY_KEY)
        except Exception:
            logger.debug("Could not delete Redis AI busy key", exc_info=True)


@contextmanager
def _acquire_execution_lock(redis_client: Any = None) -> Iterator[bool]:
    pg_conn: sa.Connection | None = None
    pg_acquired = False
    use_fallback = False
    try:
        engine = db_engine()
        if engine.dialect.name == "postgresql":
            pg_conn = engine.connect()
            pg_acquired = bool(
                pg_conn.execute(
                    sa.text("SELECT pg_try_advisory_lock(hashtext(:name))"),
                    {"name": LOCK_NAME},
                ).scalar()
            )
        else:
            use_fallback = True
    except Exception:
        if pg_conn is not None:
            pg_conn.close()
            pg_conn = None
        use_fallback = True

    if not use_fallback:
        try:
            yield pg_acquired
        finally:
            if pg_conn is not None:
                try:
                    if pg_acquired:
                        pg_conn.execute(
                            sa.text("SELECT pg_advisory_unlock(hashtext(:name))"),
                            {"name": LOCK_NAME},
                        )
                finally:
                    pg_conn.close()
        return

    client = redis_client if redis_client is not None else _redis_client()
    if client is not None:
        token = uuid4().hex
        try:
            acquired = bool(client.set(REDIS_LOCK_KEY, token, nx=True, ex=LOCK_TTL_SECONDS))
        except Exception:
            acquired = False
        else:
            try:
                yield acquired
            finally:
                if acquired:
                    try:
                        if client.get(REDIS_LOCK_KEY) == token:
                            client.delete(REDIS_LOCK_KEY)
                    except Exception:
                        logger.debug("Could not release Redis AI lock", exc_info=True)
            return

    local_acquired = _LOCAL_LOCK.acquire(blocking=False)
    try:
        yield local_acquired
    finally:
        if local_acquired:
            _LOCAL_LOCK.release()


def _build_mood(settings: Settings, audit_store: audit.AuditStore) -> Scanner | None:
    try:
        headlines: NewsRepository = (
            PostgresNewsRepository(db_engine())
            if settings.state_backend == "postgres"
            else NewsStore(SCANNER_ROOT / "news.sqlite")
        )
        return Scanner(
            get_trading_client(),
            get_stock_data_client(),
            log=audit_store,
            news=NewsFeed(get_news_client(), headlines),
        )
    except Exception:
        logger.warning("Could not initialize MarketMood scanner in AI worker", exc_info=True)
        return None


def _build_audit(settings: Settings) -> audit.AuditStore:
    if settings.state_backend == "postgres":
        try:
            return audit.audit_log("postgres", db_engine())
        except Exception:
            logger.warning("Postgres audit log unavailable in AI worker; using local store")
    return audit.audit_log("local")


@shared_task(name="app.worker.run_ai_agents")  # type: ignore[untyped-decorator]
def run_ai_agents() -> dict[str, str]:
    """Run RL agent backfill/training/shadow/XAI updates on the Celery `ai` queue."""
    settings = get_settings()
    if not settings.ai_agents:
        return {"status": "disabled"}

    redis_client = _redis_client(settings)
    with _acquire_execution_lock(redis_client) as acquired:
        if not acquired:
            logger.info("Skipping run_ai_agents: execution lock already held")
            return {"status": "skipped", "reason": "locked"}
        set_busy_marker(
            "running",
            ttl_seconds=LOCK_TTL_SECONDS,
            root=AGENTS_ROOT,
            redis_client=redis_client,
        )
        try:
            audit_store = _build_audit(settings)
            desk = AgentDesk(
                get_stock_data_client(),
                get_crypto_data_client(),
                log=audit_store,
                root=AGENTS_ROOT,
            )
            desk.registry = AgentRegistry()
            desk.mood = _build_mood(settings, audit_store)
            desk.enabled = settings.ai_agents
            desk.run()
            return {"status": "ok"}
        finally:
            clear_busy_marker(root=AGENTS_ROOT, redis_client=redis_client)


def request_drift_retrain(stream: str, *, observed_on: date | None = None) -> str:
    """Queue a drift-triggered retrain if the agent has not already been attempted since drift."""
    settings = get_settings()
    desk = AgentDesk(
        get_stock_data_client(),
        get_crypto_data_client(),
        root=AGENTS_ROOT,
        dispatch=dispatch_ai_agents,
    )
    desk.enabled = settings.ai_agents
    return desk.request_drift_retrain(stream, observed_on=observed_on)


def dispatch_ai_agents() -> Any:
    """Enqueue AI agent training/sync on the Celery `ai` queue unless already busy."""
    settings = get_settings()
    if not settings.ai_agents:
        return None
    redis_client = _redis_client(settings)
    if read_busy_marker(AGENTS_ROOT, redis_client=redis_client) is not None:
        logger.info("Skipping AI agent dispatch: run already queued or active")
        return None
    import app.worker  # noqa: F401

    set_busy_marker(
        "queued",
        ttl_seconds=QUEUED_TTL_SECONDS,
        root=AGENTS_ROOT,
        redis_client=redis_client,
    )
    try:
        return run_ai_agents.apply_async(queue=QUEUE_NAME)
    except Exception:
        clear_busy_marker(root=AGENTS_ROOT, redis_client=redis_client)
        raise
