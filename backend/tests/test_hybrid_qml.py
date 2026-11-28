"""Unit tests for the Hybrid Quantum-Classical ML model and training benchmark."""

from __future__ import annotations

import json
import math

import torch
from torch import nn

from backend.app.data.pqc_catalog import PQC_CATALOG
from backend.app.models.classical_engine import DEFAULT_ARTIFACTS_DIR
from backend.app.quantum.hybrid_qml import (
    DEFAULT_QML_CHECKPOINT,
    HybridQMLClassifier,
    HybridQMLPQCRecommender,
)


def test_qml_forward_bounds_and_gradients() -> None:
    """Verify [0, 2*pi] angle compression, [-1, 1] Pauli-Z expectations, and autograd flow."""
    torch.manual_seed(7)
    model = HybridQMLClassifier(
        input_dim=10,
        num_classes=10,
        n_qubits=4,
        reps=2,
        backend_mode="aer",
    )
    x = torch.randn(4, 10)
    y = torch.tensor([0, 3, 5, 9], dtype=torch.long)

    angles = model.encode_angles(x)
    assert angles.shape == (4, 4)
    assert torch.all(angles >= 0.0)
    assert torch.all(angles <= 2.0 * math.pi + 1e-6)

    q_feats = model.quantum_features(x)
    assert q_feats.shape == (4, 4)
    assert torch.all(q_feats >= -1.0001)
    assert torch.all(q_feats <= 1.0001)

    logits = model(x)
    assert logits.shape == (4, 10)
    probs = model.predict_proba(x)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)

    model.train()
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    assert model.quantum_weights.grad is not None
    assert torch.any(model.quantum_weights.grad.abs() > 0)
    encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert len(encoder_grads) > 0
    assert any(torch.any(g.abs() > 0) for g in encoder_grads)


def test_statevector_estimator_mode_compatibility() -> None:
    """Verify Qiskit v2 StatevectorEstimator backend mode works for inference."""
    model = HybridQMLClassifier(
        input_dim=10,
        num_classes=10,
        n_qubits=4,
        reps=1,
        backend_mode="statevector",
    )
    x = torch.randn(2, 10)
    probs = model.predict_proba(x)
    assert probs.shape == (2, 10)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_50_qubit_mps_forward_and_bounds() -> None:
    """Verify 50-qubit ZZFeatureMap + RealAmplitudes executes via Aer MPS simulator."""
    model = HybridQMLClassifier(
        input_dim=10,
        num_classes=10,
        n_qubits=50,
        reps=2,
        backend_mode="aer",
    )
    x = torch.randn(2, 10)
    angles = model.encode_angles(x)
    assert angles.shape == (2, 50)
    assert torch.all(angles >= 0.0)
    assert torch.all(angles <= 2.0 * math.pi + 1e-6)

    q_feats = model.quantum_features(x)
    assert q_feats.shape == (2, 50)
    assert torch.all(q_feats >= -1.0001)
    assert torch.all(q_feats <= 1.0001)

    probs = model.predict_proba(x)
    assert probs.shape == (2, 10)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_trained_qml_artifacts_and_convergence() -> None:
    """Verify hybrid_qml.pt and model_benchmark.json show 50-qubit convergence and valid metrics."""
    assert DEFAULT_QML_CHECKPOINT.exists(), f"Missing {DEFAULT_QML_CHECKPOINT}"
    benchmark_path = DEFAULT_ARTIFACTS_DIR / "model_benchmark.json"
    assert benchmark_path.exists(), f"Missing {benchmark_path}"

    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    qml_metrics = benchmark["hybrid_qml"]
    xgb_metrics = benchmark["classical_xgboost"]

    assert qml_metrics["n_qubits"] == 50
    assert qml_metrics["final_loss"] < qml_metrics["initial_loss"]
    assert qml_metrics["accuracy"] >= 0.40
    assert qml_metrics["macro_f1"] > 0.30
    assert xgb_metrics["accuracy"] >= 0.90


def test_hybrid_qml_recommender_inference_and_constraints() -> None:
    """Verify end-to-end Hybrid QML inference enforces hard device constraints."""
    recommender = HybridQMLPQCRecommender(
        checkpoint_path=DEFAULT_QML_CHECKPOINT,
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
    )

    iot_device = {
        "cpu_mhz": 96.0,
        "ram_kb": 64.0,
        "security_level_req": 3,
        "max_latency_ms": 200.0,
        "energy_budget_mj": 25.0,
        "bandwidth_kbps": 500.0,
        "operation_type": "digital_signature",
        "long_term_trust_required": False,
    }
    iot_rec = recommender.recommend(iot_device)
    iot_spec = PQC_CATALOG[iot_rec["recommended_algorithm"]]
    assert iot_rec["feasible"] is True
    assert iot_spec["type"] == "SIG"
    assert iot_spec["ram_kb"] <= 64.0
    assert iot_spec["nist_security_level"] >= 3

    cloud_device = {
        "cpu_mhz": 3600.0,
        "ram_kb": 524288.0,
        "security_level_req": 3,
        "max_latency_ms": 40.0,
        "energy_budget_mj": 200.0,
        "bandwidth_kbps": 500000.0,
        "operation_type": "key_exchange",
        "long_term_trust_required": True,
    }
    cloud_rec = recommender.recommend(cloud_device)
    cloud_spec = PQC_CATALOG[cloud_rec["recommended_algorithm"]]
    assert cloud_rec["feasible"] is True
    assert cloud_spec["type"] == "KEM"
    assert cloud_spec["nist_security_level"] >= 3
