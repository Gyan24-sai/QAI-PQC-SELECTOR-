"""Unit tests for the classical ML recommendation engine and constraint post-filter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.data.pqc_catalog import PQC_CATALOG
from backend.app.models.classical_engine import (
    DEFAULT_ARTIFACTS_DIR,
    ClassicalPQCRecommender,
    train_classical_models,
)
from backend.app.models.constraint_validator import validate_and_filter


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Ensure trained artifacts exist (using real artifacts dir if present or training)."""
    metrics_file = DEFAULT_ARTIFACTS_DIR / "classical_metrics.json"
    if not metrics_file.exists():
        train_classical_models(artifacts_dir=DEFAULT_ARTIFACTS_DIR)
    return DEFAULT_ARTIFACTS_DIR


def test_training_artifacts_and_metrics(trained_artifacts: Path) -> None:
    """Verify saved artifacts, evaluation metrics, and benchmarked latency."""
    assert (trained_artifacts / "xgb_pipeline.joblib").exists()
    assert (trained_artifacts / "rf_pipeline.joblib").exists()
    assert (trained_artifacts / "label_encoder.joblib").exists()

    metrics = json.loads((trained_artifacts / "classical_metrics.json").read_text())
    xgb_metrics = metrics["models"]["xgboost"]
    rf_metrics = metrics["models"]["random_forest"]

    assert xgb_metrics["accuracy"] >= 0.90
    assert xgb_metrics["macro_f1"] >= 0.80
    assert xgb_metrics["single_inference_ms"] > 0.0
    assert rf_metrics["accuracy"] >= 0.85


def test_constrained_iot_64kb_ram_and_ultra_low_ram(trained_artifacts: Path) -> None:
    """Verify constrained IoT devices never receive recommendations exceeding RAM/sec limits."""
    recommender = ClassicalPQCRecommender(artifacts_dir=trained_artifacts, model_name="xgboost")

    # 64 KB RAM IoT device needing Level 3 signature -> ML-DSA-87 (96 KB) must be excluded
    iot_64kb_sig = {
        "cpu_mhz": 120.0,
        "ram_kb": 64.0,
        "security_level_req": 3,
        "max_latency_ms": 200.0,
        "energy_budget_mj": 25.0,
        "bandwidth_kbps": 500.0,
        "operation_type": "digital_signature",
        "long_term_trust_required": False,
    }
    res_64 = recommender.recommend(iot_64kb_sig)
    spec_64 = PQC_CATALOG[res_64["recommended_algorithm"]]
    assert res_64["feasible"] is True
    assert spec_64["type"] == "SIG"
    assert spec_64["ram_kb"] <= 64.0
    assert spec_64["nist_security_level"] >= 3

    # 24 KB RAM IoT node -> ML-DSA-44 (38 KB) cannot fit; only hash-based SLH-DSA fits
    iot_24kb_sig = {
        "cpu_mhz": 80.0,
        "ram_kb": 24.0,
        "security_level_req": 1,
        "max_latency_ms": 1200.0,
        "energy_budget_mj": 20.0,
        "bandwidth_kbps": 250.0,
        "operation_type": "digital_signature",
        "long_term_trust_required": True,
    }
    res_24 = recommender.recommend(iot_24kb_sig)
    spec_24 = PQC_CATALOG[res_24["recommended_algorithm"]]
    assert res_24["feasible"] is True
    assert spec_24["ram_kb"] <= 24.0
    assert spec_24["type"] == "SIG"

    # 12 KB RAM ultra-constrained KEM -> X25519MLKEM768 (14.5 KB) & ML-KEM-1024 (15.8 KB) excluded
    iot_12kb_kem = {
        "cpu_mhz": 48.0,
        "ram_kb": 12.0,
        "security_level_req": 1,
        "max_latency_ms": 100.0,
        "energy_budget_mj": 5.0,
        "bandwidth_kbps": 200.0,
        "operation_type": "key_exchange",
        "long_term_trust_required": False,
    }
    res_12 = recommender.recommend(iot_12kb_kem)
    spec_12 = PQC_CATALOG[res_12["recommended_algorithm"]]
    assert res_12["feasible"] is True
    assert spec_12["type"] == "KEM"
    assert spec_12["ram_kb"] <= 12.0


def test_high_security_cloud_cases(trained_artifacts: Path) -> None:
    """Verify cloud-grade Level 5 and long-term trust recommendations."""
    recommender = ClassicalPQCRecommender(artifacts_dir=trained_artifacts, model_name="xgboost")

    cloud_kem_lvl5 = {
        "cpu_mhz": 3600.0,
        "ram_kb": 524288.0,
        "security_level_req": 5,
        "max_latency_ms": 25.0,
        "energy_budget_mj": 200.0,
        "bandwidth_kbps": 500000.0,
        "operation_type": "key_exchange",
        "long_term_trust_required": True,
    }
    res_kem5 = recommender.recommend(cloud_kem_lvl5)
    assert res_kem5["feasible"] is True
    assert res_kem5["recommended_algorithm"] == "ML-KEM-1024"

    cloud_kem_hybrid = {
        "cpu_mhz": 3400.0,
        "ram_kb": 524288.0,
        "security_level_req": 3,
        "max_latency_ms": 50.0,
        "energy_budget_mj": 200.0,
        "bandwidth_kbps": 500000.0,
        "operation_type": "key_exchange",
        "long_term_trust_required": True,
    }
    res_hybrid = recommender.recommend(cloud_kem_hybrid)
    assert res_hybrid["feasible"] is True
    assert res_hybrid["recommended_algorithm"] == "X25519MLKEM768"

    cloud_sig_lvl5 = {
        "cpu_mhz": 3800.0,
        "ram_kb": 524288.0,
        "security_level_req": 5,
        "max_latency_ms": 50.0,
        "energy_budget_mj": 100.0,
        "bandwidth_kbps": 500000.0,
        "operation_type": "digital_signature",
        "long_term_trust_required": False,
    }
    res_sig5 = recommender.recommend(cloud_sig_lvl5)
    assert res_sig5["feasible"] is True
    assert res_sig5["recommended_algorithm"] == "ML-DSA-87"


def test_hard_constraint_post_filter_fallback() -> None:
    """Verify automatic fallback when highest-probability class violates RAM/security."""
    device_64kb = {
        "cpu_mhz": 120.0,
        "ram_kb": 64.0,
        "security_level_req": 3,
        "max_latency_ms": 250.0,
        "energy_budget_mj": 50.0,
        "bandwidth_kbps": 1000.0,
        "operation_type": "digital_signature",
        "long_term_trust_required": False,
    }
    # Force model probabilities to favor infeasible candidates (ML-DSA-87=96KB, ML-DSA-44=Lvl2)
    synthetic_probs = {
        "ML-DSA-87": 0.65,
        "ML-DSA-44": 0.25,
        "ML-DSA-65": 0.08,
        "SLH-DSA-SHA2-256s": 0.01,
        "ML-KEM-768": 0.01,
    }
    result = validate_and_filter(device_64kb, synthetic_probs)

    assert result.original_prediction == "ML-DSA-87"
    assert result.fallback_triggered is True
    assert result.feasible is True
    assert result.recommended_algorithm == "ML-DSA-65"
    assert "ML-DSA-87" in result.rejected_candidates
    assert "ML-DSA-44" in result.rejected_candidates
    assert "ML-KEM-768" in result.rejected_candidates
    assert "Override applied" in result.tradeoff_explanation
