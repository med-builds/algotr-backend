"""Synthetic fixtures only: verify FinRL features cannot read the future."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import runner
from test_mood import bars


class CausalFeatures(unittest.TestCase):
    def job(self, frame, market=None):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        data = Path(folder.name, "data.csv")
        frame.to_csv(data, index=False)
        files = {"data": str(data)}
        if market is not None:
            path = Path(folder.name, "market.csv")
            market.to_csv(path, index=False)
            files["market"] = str(path)
        return {"files": files}

    def test_agent_indicators_and_returns_are_prefix_invariant(self):
        frame = bars(140, mood=False)
        cutoff = sorted(frame.date.unique())[99]
        earlier = frame[frame.date <= cutoff]
        # Deliberately change every price in future candles, consistently within each bar.
        frame.loc[frame.date > cutoff, ["open", "high", "low", "close"]] *= 3
        features, returns = runner.prepare_agents(self.job(frame))
        old_features, old_returns = runner.prepare_agents(self.job(earlier))
        pd.testing.assert_frame_equal(features.loc[:cutoff], old_features)
        pd.testing.assert_frame_equal(returns.loc[:cutoff], old_returns)

    def test_invalid_candles_cannot_be_filled_or_removed(self):
        frame = bars(100, mood=False)
        with self.assertRaisesRegex(ValueError, "aligned sessions"):
            runner.prepare_agents(self.job(frame.drop(index=80)))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            runner.prepare_agents(self.job(pd.concat([frame, frame.iloc[:1]])))
        frame.loc[80, "close"] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid.*OHLCV"):
            runner.prepare_agents(self.job(frame))

    def test_missing_indicator_after_warmup_is_not_filled_or_skipped(self):
        frame = bars(110, mood=False)
        dates = sorted(frame.date.unique())
        causal = runner.technical_indicators

        def with_gap(raw):
            result = causal(raw)
            result.loc[(result.date == dates[85]) & (result.tic == "HLAL"), "macd"] = np.nan
            return result

        with (
            patch.object(runner, "technical_indicators", side_effect=with_gap),
            self.assertRaisesRegex(ValueError, "invalid agent features after warm-up"),
        ):
            runner.prepare_agents(self.job(frame))

    def test_legacy_finrl_turbulence_and_indicators_are_causal(self):
        frame = bars(325, mood=False)
        dates = sorted(frame.date.unique())
        cutoff = dates[299]
        earlier = frame[frame.date <= cutoff]
        result = runner.prepare(self.job(frame, frame))
        old = runner.prepare(self.job(earlier, earlier))
        self.assertEqual(result.date.min(), dates[252])
        pd.testing.assert_frame_equal(result[result.date <= cutoff], old)
        with self.assertRaisesRegex(ValueError, "252 market sessions"):
            runner.prepare(self.job(frame, frame[frame.date < dates[200]]))
