from pathlib import Path
from threading import RLock

import sqlalchemy as sa
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine

from app.core.settings import Settings
from app.core.settings_revision import check_revision
from app.core.tables import risk_limits

PATH = Path("data/limits.json")


class RiskLimits(BaseModel):
    """The limits every buy is checked against; defaults come from the environment."""

    position_share: float = Field(ge=0.01, le=1)
    daily_loss: float = Field(gt=0, le=0.5)
    adv_share: float = Field(gt=0, le=1)
    spread_bps: float = Field(gt=0, le=1000)
    sector_share: float = Field(gt=0, le=1)
    correlation: float = Field(gt=0, le=1)
    book_imbalance: float = Field(ge=0, le=1)


def defaults(settings: Settings) -> RiskLimits:
    return RiskLimits(
        position_share=settings.max_position_share,
        daily_loss=settings.daily_loss_limit,
        adv_share=settings.max_adv_share,
        spread_bps=settings.max_stock_spread_bps,
        sector_share=settings.max_sector_share,
        correlation=settings.max_correlation,
        book_imbalance=settings.max_book_imbalance,
    )


class LimitStore:
    """The limits in force: what was saved from the terminal, else the environment's."""

    def __init__(self, settings: Settings, path: Path = PATH) -> None:
        self.settings = settings
        self.path = path
        self.lock = RLock()

    def get(self) -> RiskLimits:
        try:
            return RiskLimits.model_validate_json(self.path.read_text())
        except (FileNotFoundError, ValidationError):
            return defaults(self.settings)

    def replace(
        self, limits: RiskLimits | None, expected: str | None = None
    ) -> tuple[RiskLimits, RiskLimits]:
        with self.lock:
            before = self.get()
            check_revision(before, expected)
            if limits is None:
                self.path.unlink(missing_ok=True)
                return before, defaults(self.settings)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            scratch = self.path.with_suffix(".json.tmp")
            scratch.write_text(limits.model_dump_json(indent=2))
            scratch.replace(self.path)
            return before, limits

    def set(self, limits: RiskLimits) -> RiskLimits:
        return self.replace(limits)[1]

    def reset(self) -> RiskLimits:
        return self.replace(None)[1]


class PostgresLimitStore:
    """Risk limits persisted in `platform.risk_limits` singleton row (`id = 1`)."""

    def __init__(self, settings: Settings, engine: Engine) -> None:
        self.settings = settings
        self.engine = engine
        self.lock = RLock()

    def get(self) -> RiskLimits:
        with self.engine.connect() as connection:
            row = connection.execute(
                sa.select(risk_limits.c.limits).where(risk_limits.c.id == 1)
            ).scalar_one_or_none()
        if row is None:
            return defaults(self.settings)
        return RiskLimits.model_validate(row)

    def replace(
        self, limits: RiskLimits | None, expected: str | None = None
    ) -> tuple[RiskLimits, RiskLimits]:
        with self.lock, self.engine.begin() as connection:
            # Serialize conditional and internal writes, including when the singleton row
            # does not yet exist. Row locking alone cannot protect a missing row.
            connection.execute(
                sa.text("select pg_advisory_xact_lock(hashtext(:name))"),
                {"name": "algotr:risk-limits"},
            )
            row = connection.execute(
                sa.select(risk_limits.c.limits).where(risk_limits.c.id == 1)
            ).scalar_one_or_none()
            before = defaults(self.settings) if row is None else RiskLimits.model_validate(row)
            check_revision(before, expected)
            if limits is None:
                connection.execute(sa.delete(risk_limits).where(risk_limits.c.id == 1))
                return before, defaults(self.settings)
            payload = limits.model_dump()
            statement = insert(risk_limits).values(id=1, limits=payload, updated=sa.func.now())
            connection.execute(
                statement.on_conflict_do_update(
                    index_elements=[risk_limits.c.id],
                    set_={"limits": payload, "updated": sa.func.now()},
                )
            )
            return before, limits

    def set(self, limits: RiskLimits) -> RiskLimits:
        return self.replace(limits)[1]

    def reset(self) -> RiskLimits:
        return self.replace(None)[1]
