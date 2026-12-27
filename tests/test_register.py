"""Tests de régression pour la promotion atomique et sûre du champion (B1)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fraud_detection.pipeline import register


def _fake_client(current_champion: str | None = "7") -> MagicMock:
    client = MagicMock()
    aliases = {}
    if current_champion is not None:
        aliases["champion"] = current_champion

    def set_alias(_name, alias, version):
        aliases[alias] = str(version)

    def delete_alias(_name, alias):
        aliases.pop(alias, None)

    def get_by_alias(_name, alias):
        if alias not in aliases:
            raise KeyError(alias)
        return SimpleNamespace(version=aliases[alias])

    client.set_registered_model_alias.side_effect = set_alias
    client.delete_registered_model_alias.side_effect = delete_alias
    client.get_model_version_by_alias.side_effect = get_by_alias
    client._aliases = aliases
    return client


def _setup_register_env(tmp_path, monkeypatch, *, passed: bool):
    models = tmp_path / "models"
    (models / "reference").mkdir(parents=True)
    processed = tmp_path / "processed"
    processed.mkdir()
    reports = tmp_path / "reports"
    reports.mkdir()

    import json

    import pandas as pd

    from fraud_detection.features.build import FEATURES

    (models / "champion.joblib").write_bytes(b"OLD_CHAMPION_V7")
    (models / "bundle.joblib").write_bytes(b"NEW_CANDIDATE_V8")
    (models / "reference" / "bundle_v1.joblib").write_bytes(b"LEGACY_V1")
    (models / "run_info.json").write_text(json.dumps({"run_id": "run-8", "version": "1.0.1"}), encoding="utf-8")
    metrics = {"pr_auc": 0.90 if passed else 0.10, "baseline_pr_auc": 0.50}
    (reports / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    comparison = {"test": {"gain_pr_auc": {"ecart": 0.05 if passed else -0.50}}}
    (reports / "comparaison.json").write_text(json.dumps(comparison), encoding="utf-8")

    # Minimal parquet for example slice
    pd.DataFrame([{c: 0 for c in FEATURES}]).to_parquet(processed / "test.parquet", index=False)

    client = _fake_client("7")
    fake_bundle = MagicMock()
    fake_bundle.score.return_value = pd.DataFrame({"score": [0.5]})

    monkeypatch.setattr(register, "MODELS", models)
    monkeypatch.setattr(register, "PROCESSED", processed)
    monkeypatch.setattr(register, "REPORTS", reports)
    monkeypatch.setattr(
        register,
        "load_params",
        lambda: {"promotion": {"min_pr_auc": 0.6, "min_gain_vs_baseline": 0.1, "max_regression": 0.02}},
    )
    monkeypatch.setattr(register.tracking, "setup", lambda: None)
    monkeypatch.setattr(register, "MlflowClient", lambda: client)
    monkeypatch.setattr(register.mlflow, "start_run", lambda **_kw: MagicMock(__enter__=lambda s: s, __exit__=lambda *a: False))
    monkeypatch.setattr(
        register.mlflow.pyfunc,
        "log_model",
        lambda **_kw: SimpleNamespace(registered_model_version="8"),
    )
    monkeypatch.setattr(register, "infer_signature", lambda *_a, **_kw: None)
    monkeypatch.setattr("joblib.load", lambda _path: fake_bundle)
    return models, client


def test_rejected_promotion_preserves_existing_champion(tmp_path, monkeypatch):
    models, client = _setup_register_env(tmp_path, monkeypatch, passed=False)

    register.main()

    assert (models / "champion.joblib").read_bytes() == b"OLD_CHAMPION_V7"
    assert (models / "champion.joblib").read_bytes() != b"LEGACY_V1"
    assert client._aliases["champion"] == "7"
    assert client._aliases["challenger"] == "8"


def test_successful_promotion_replaces_champion_and_alias(tmp_path, monkeypatch):
    models, client = _setup_register_env(tmp_path, monkeypatch, passed=True)

    register.main()

    assert (models / "champion.joblib").read_bytes() == b"NEW_CANDIDATE_V8"
    assert client._aliases["champion"] == "8"
    assert client._aliases["challenger"] == "8"


def test_failed_alias_update_does_not_replace_champion(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "champion.joblib").write_bytes(b"OLD_CHAMPION_V7")
    (models / "bundle.joblib").write_bytes(b"NEW_CANDIDATE_V8")

    client = _fake_client("7")
    client.set_registered_model_alias.side_effect = RuntimeError("MLflow unreachable")

    with pytest.raises(RuntimeError, match="MLflow unreachable"):
        register._promote_champion(client, "8", models)

    assert (models / "champion.joblib").read_bytes() == b"OLD_CHAMPION_V7"
    assert list(models.glob("champion_*.tmp")) == []


def test_failed_atomic_replace_rolls_back_mlflow_alias(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "champion.joblib").write_bytes(b"OLD_CHAMPION_V7")
    (models / "bundle.joblib").write_bytes(b"NEW_CANDIDATE_V8")

    client = _fake_client("7")

    def boom(_src, _dst):
        raise OSError("disk full")

    monkeypatch.setattr(register.os, "replace", boom)

    with pytest.raises(OSError, match="disk full"):
        register._promote_champion(client, "8", models)

    assert (models / "champion.joblib").read_bytes() == b"OLD_CHAMPION_V7"
    assert client._aliases["champion"] == "7"
    assert list(models.glob("champion_*.tmp")) == []
