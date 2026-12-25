import asyncio
import logging
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger

from app.core import data_quality
from app.core.database import transaction
from app.quant import history

logger = logging.getLogger(__name__)

JOB_ID = "data-quality"
# Run at a fixed minute past every hour, not an hour after whenever the API happened to start:
# US sessions close on the hour or half hour, so the finished bar is stored within minutes of the
# close instead of up to an hour later (which readiness reports as stale market data).
MINUTE = 5
# A failed run (a network that was down when the machine woke, a provider outage) is tried again
# soon rather than an hour later, a few times, so readiness does not sit on stale bars.
RETRY_AFTER = timedelta(minutes=5)
MAX_RETRIES = 3
RETRY_ID = "data-quality-retry"
REFERENCE_DAYS = 30
Reference = Callable[[str, date, date], pd.Series | None]


def eodhd_reference(api_key: str, client: Any = None) -> Reference:
    """EODHD's adjusted daily closes, the second source Alpaca's closes are checked against."""
    from eodhd import APIClient

    api = client or APIClient(api_key)

    def closes(symbol: str, start: date, end: date) -> pd.Series | None:
        code = f"{symbol.replace('/', '-')}.CC" if "/" in symbol else f"{symbol}.US"
        try:
            rows = api.get_eod_historical_stock_market_data(
                symbol=code, period="d", from_date=start.isoformat(), to_date=end.isoformat()
            )
        except Exception as exc:
            logger.warning("EODHD did not answer for %s: %s", symbol, exc)
            return None
        if not isinstance(rows, list) or not rows:
            return None
        frame = pd.DataFrame(rows)
        column = "adjusted_close" if "adjusted_close" in frame else "close"
        return pd.Series(
            frame[column].astype(float).to_numpy(), index=pd.to_datetime(frame["date"])
        )

    return closes


class DataQualityJob:
    """The validation stage: each symbol's finished daily bars, fetched alone so a coin keeps
    its weekends, checked for gaps, staleness,
    anomalies and the second source, every finding recorded and every bar stored with its
    flags for the backtests."""

    def __init__(
        self,
        symbols: Callable[[], Iterable[str]],
        prices: Callable[[list[str]], history.Prices],
        reference: Reference | None = None,
    ) -> None:
        self.symbols = symbols
        self.prices = prices
        self.reference = reference
        self.scheduler = AsyncIOScheduler(timezone=UTC)
        self.failures = 0

    def run(self, now: datetime | None = None) -> int:
        """Fetch and validate every symbol first, then write in one short transaction.

        The fetches go over the network and can stall for a long time; they must never run inside
        the transaction, or a hung connection holds the table locks and every later run waits on
        it. A symbol whose fetch fails does not stop the others from being stored.
        """
        moment = now or datetime.now(UTC)
        names = sorted(set(self.symbols()))
        if not names:
            return 0
        fetched = []
        failed: dict[str, Exception] = {}
        for symbol in names:
            try:
                prices = self.prices([symbol])
                if symbol not in prices.closes:
                    continue
                closes = prices.closes[symbol].dropna()
                other = None
                if self.reference is not None and not closes.empty:
                    end = closes.index[-1].date()
                    other = self.reference(symbol, end - timedelta(days=REFERENCE_DAYS), end)
                flags, findings = data_quality.validate(closes, symbol, moment, other)
            except Exception as exc:
                logger.warning("The data quality check could not read %s: %s", symbol, exc)
                failed[symbol] = exc
                continue
            fetched.append((symbol, closes, prices.opens.get(symbol), flags, findings))
        written = 0
        with transaction() as connection:
            for symbol, closes, opens, flags, findings in fetched:
                written += data_quality.record(connection, "api", findings)
                data_quality.store_bars(connection, symbol, closes, opens, flags, "alpaca")
        if failed:
            raise RuntimeError(
                f"Could not read {', '.join(sorted(failed))}; stored the other {len(fetched)}"
            ) from next(iter(failed.values()))
        return written

    async def _run(self) -> None:
        try:
            await asyncio.to_thread(self.run)
        except Exception:
            self.failures += 1
            logger.exception("The data quality check failed")
            self._retry()
        else:
            self.failures = 0

    def _retry(self) -> None:
        if self.failures > MAX_RETRIES or not self.scheduler.running:
            return
        self.scheduler.add_job(
            self._run,
            DateTrigger(run_date=datetime.now(UTC) + RETRY_AFTER),
            id=RETRY_ID,
            replace_existing=True,
            max_instances=1,
        )

    def start(self) -> None:
        self.scheduler.add_job(
            self._run,
            CronTrigger(minute=MINUTE, timezone=UTC),
            id=JOB_ID,
            coalesce=True,
            max_instances=1,
            next_run_time=datetime.now(UTC),
            misfire_grace_time=None,
        )
        self.scheduler.start()

    def stop(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
