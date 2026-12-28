import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fetch_kronos import revision_record, verified_snapshot
from runner import kronos_panel


class KronosIntegrity(unittest.TestCase):
    def test_snapshot_verifies_exact_bytes_and_ignores_unpinned_files(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("fetch_kronos.CODE", {"model/__init__.py": hashlib.sha256(b"code").hexdigest()}),
            patch(
                "fetch_kronos.WEIGHTS",
                {
                    "small": (
                        "repo",
                        "rev",
                        {"model.safetensors": hashlib.sha256(b"weights").hexdigest()},
                    )
                },
            ),
        ):
            root = Path(directory)
            source = root / "source"
            (source / "code/model").mkdir(parents=True)
            (source / "small").mkdir()
            (source / "code/model/__init__.py").write_bytes(b"code")
            (source / "code/model/unpinned.py").write_bytes(b"unexpected")
            (source / "small/model.safetensors").write_bytes(b"weights")
            (source / "revision.json").write_text(json.dumps(revision_record()))
            snapshot = root / "verified"
            verified_snapshot(source, snapshot)
            self.assertEqual((snapshot / "code/model/__init__.py").read_bytes(), b"code")
            self.assertFalse((snapshot / "code/model/unpinned.py").exists())
            (source / "small/model.safetensors").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verified_snapshot(source, root / "rejected")
            (source / "revision.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "revision"):
                verified_snapshot(source, root / "rejected-revision")

    def test_panel_requires_aligned_candles_and_past_context(self) -> None:
        dates = pd.date_range("2026-01-01", periods=10).strftime("%Y-%m-%d")
        frame = pd.DataFrame(
            [
                {
                    "tic": symbol,
                    "date": date,
                    "open": 10,
                    "high": 11,
                    "low": 9,
                    "close": 10,
                    "volume": 1,
                }
                for symbol in ("AAA", "BBB")
                for date in dates
            ]
        )
        params = {"context": 3, "seen_days": 2, "samples": 1, "since": dates[6]}
        bars, sessions, first, begin = kronos_panel(frame, params)
        self.assertEqual((len(bars), len(sessions), first, begin), (2, 10, 6, 3))
        with self.assertRaisesRegex(ValueError, "aligned"):
            kronos_panel(frame.iloc[1:], params)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            kronos_panel(pd.concat([frame, frame.iloc[:1]]), params)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            kronos_panel(frame, {**params, "since": dates[2]})
        bad = frame.copy()
        bad.loc[0, "high"] = 1
        with self.assertRaisesRegex(ValueError, "OHLCV"):
            kronos_panel(bad, params)
