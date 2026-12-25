import asyncio
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app.core import models, sidecar
from app.core.settings import Settings


def test_run_job_preserves_stderr_and_returncode_when_result_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_with_stderr(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["python"],
            returncode=2,
            stdout="ignored stdout",
            stderr="  ModuleNotFoundError: No module named 'finrl'  \n",
        )

    monkeypatch.setattr(subprocess, "run", fail_with_stderr)
    outcome = sidecar.run_job("ai_train", {}, {"data": pd.DataFrame({"x": [1]})})
    assert outcome.status == "error"
    assert outcome.error == (
        "The FinRL process ended without a result (exit 2): "
        "ModuleNotFoundError: No module named 'finrl'"
    )


def test_run_job_falls_back_to_stdout_and_bounds_detail_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_stdout = "x" * 2000

    def fail_with_stdout(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["python"],
            returncode=137,
            stdout=long_stdout,
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fail_with_stdout)
    outcome = sidecar.run_job("ai_train", {}, {})
    assert outcome.status == "error"
    assert outcome.error is not None
    assert outcome.error.startswith("The FinRL process ended without a result (exit 137): ")
    assert len(outcome.error) == len("The FinRL process ended without a result (exit 137): ") + 1500


def test_run_job_reports_exit_code_when_both_streams_are_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_silent(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["python"], returncode=1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fail_silent)
    outcome = sidecar.run_job("ai_train", {}, {})
    assert outcome.status == "error"
    assert outcome.error == "The FinRL process ended without a result (exit 1)"


def test_install_sidecar_uses_cpu_torch_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []

    async def fake_run(command: list[str]) -> bool:
        commands.append(command)
        return True

    monkeypatch.setattr(models, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/uv")

    assert asyncio.run(models.install_sidecar()) is True
    assert len(commands) == 2
    assert commands[1][:5] == [
        "/usr/local/bin/uv",
        "pip",
        "install",
        "--torch-backend",
        "cpu",
    ]


def test_models_ensure_forwards_configured_sentiment_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    async def fake_run(command: list[str]) -> bool:
        commands.append(command)
        return True

    monkeypatch.setattr(models, "run", fake_run)
    monkeypatch.setattr(sidecar, "available", lambda: True)
    repo = "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
    monkeypatch.setattr(
        models,
        "get_settings",
        lambda: Settings(
            alpaca_api_key="key",
            alpaca_api_secret="secret",
            sentiment_model_repo=repo,
        ),
    )

    target = tmp_path / "sentiment-commercial"
    asyncio.run(models.ensure({"finbert": target}))

    assert commands == [
        [
            str(sidecar.sidecar_python()),
            str(sidecar.SIDECAR / "fetch_finbert.py"),
            "--repo",
            repo,
            str(target),
        ]
    ]


def test_env_example_and_main_reconcile_auto_fetch_and_production_sentiment() -> None:
    backend_root = Path(__file__).resolve().parents[1]
    env_example = (backend_root / ".env.example").read_text()
    main_source = (backend_root / "src" / "app" / "main.py").read_text()

    assert "only the configured sentiment model weights" in env_example
    assert "Kronos is opt-in via `uv run poe kronos-setup`" in env_example
    assert (
        "SENTIMENT_MODEL_REPO=mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
        in env_example
    )
    assert "SEC_CONTACT=" in env_example
    assert 'ensure_models({"finbert": active_model_dir()})' in main_source
