"""FastAPI TestClient integration tests for the PQC QAI orchestration backend."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.data.pqc_catalog import PQC_CATALOG
from backend.app.main import create_app


def _base_request(mode: str = "classical") -> dict[str, object]:
    return {
        "cpu_mhz": 1600.0,
        "ram_kb": 65536.0,
        "security_level_req": 3,
        "max_latency_ms": 60.0,
        "energy_budget_mj": 80.0,
        "bandwidth_kbps": 25000.0,
        "operation_type": "key_exchange",
        "long_term_trust_required": True,
        "execution_mode": mode,
    }


def test_health_algorithms_and_benchmarks() -> None:
    """Verify /health, /api/v1/algorithms, and /api/v1/benchmarks endpoints."""
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["classical_model_loaded"] is True
        assert h_data["qml_model_loaded"] is True

        algos = client.get("/api/v1/algorithms")
        assert algos.status_code == 200
        assert algos.json()["count"] == 10
        assert "X25519MLKEM768" in algos.json()["algorithms"]

        bench = client.get("/api/v1/benchmarks")
        assert bench.status_code == 200
        b_data = bench.json()
        assert "classical_xgboost" in b_data
        assert "hybrid_qml" in b_data


def test_recommend_classical_and_qml_simulator() -> None:
    """Verify synchronous recommendations for classical and qml_simulator modes."""
    app = create_app()
    with TestClient(app) as client:
        cls_resp = client.post("/api/v1/recommend", json=_base_request("classical"))
        assert cls_resp.status_code == 200
        cls_data = cls_resp.json()
        assert cls_data["execution_mode"] == "classical"
        assert cls_data["quantum_telemetry"] is None
        assert cls_data["constraint_compliance"]["overall_feasible"] is True
        assert PQC_CATALOG[cls_data["recommended_algorithm"]]["type"] == "KEM"
        assert PQC_CATALOG[cls_data["paired_suite"]["kem_algorithm"]]["type"] == "KEM"
        assert PQC_CATALOG[cls_data["paired_suite"]["signature_algorithm"]]["type"] == "SIG"

        qml_resp = client.post("/api/v1/recommend", json=_base_request("qml_simulator"))
        assert qml_resp.status_code == 200
        qml_data = qml_resp.json()
        assert qml_data["execution_mode"] == "qml_simulator"
        assert qml_data["quantum_telemetry"]["backend_name"] == "aer_simulator_mps"
        assert qml_data["quantum_telemetry"]["num_qubits"] == 50
        assert qml_data["quantum_telemetry"]["transpiled_depth"] > 0
        assert qml_data["constraint_compliance"]["overall_feasible"] is True


def test_ibm_qpu_async_lifecycle_202_queued_to_done() -> None:
    """Verify 202 Accepted -> QUEUED -> DONE async lifecycle with mocked IBM hardware."""
    app = create_app()
    mock_submission = {
        "job_id": "ibm_job_999",
        "backend_name": "ibm_fez",
        "transpiled_depth": 28,
        "two_qubit_gate_count": 12,
        "status": "QUEUED",
        "execution_mode": "ibm_quantum_hardware",
        "primitive": "estimator",
    }
    mock_queued = {
        "job_id": "ibm_job_999",
        "status": "QUEUED",
        "execution_mode": "ibm_quantum_hardware",
    }
    mock_done = {
        "job_id": "ibm_job_999",
        "status": "DONE",
        "execution_mode": "ibm_quantum_hardware",
        "recommended_algorithm": "X25519MLKEM768",
        "class_probabilities": {
            "X25519MLKEM768": 0.84,
            "ML-KEM-768": 0.12,
            "ML-KEM-1024": 0.04,
        },
        "tradeoff_explanation": "'X25519MLKEM768' passed all hard device constraints (p=0.840).",
    }

    with TestClient(app) as client:
        with patch(
            "backend.app.api.routes.ibm_hardware.submit_pqc_recommendation_job",
            return_value=mock_submission,
        ) as submit_mock:
            payload = {**_base_request("ibm_qpu"), "preferred_backend": "ibm_fez"}
            resp = client.post("/api/v1/recommend", json=payload)

        assert resp.status_code == 202
        submit_mock.assert_called_once()
        queued_body = resp.json()
        assert queued_body["job_id"] == "ibm_job_999"
        assert queued_body["backend_name"] == "ibm_fez"
        assert queued_body["transpiled_depth"] == 28
        assert queued_body["two_qubit_gate_count"] == 12
        assert queued_body["status"] == "QUEUED"

        with patch(
            "backend.app.api.routes.ibm_hardware.get_job_result",
            return_value=mock_queued,
        ):
            poll1 = client.get("/api/v1/quantum/jobs/ibm_job_999")
        assert poll1.status_code == 200
        assert poll1.json()["status"] == "QUEUED"
        assert poll1.json()["recommendation"] is None

        with patch(
            "backend.app.api.routes.ibm_hardware.get_job_result",
            return_value=mock_done,
        ):
            poll2 = client.get("/api/v1/quantum/jobs/ibm_job_999")
        assert poll2.status_code == 200
        done_body = poll2.json()
        assert done_body["status"] == "DONE"
        assert done_body["backend_name"] == "ibm_fez"
        rec = done_body["recommendation"]
        assert rec["recommended_algorithm"] == "X25519MLKEM768"
        assert rec["quantum_telemetry"]["transpiled_depth"] == 28
        assert rec["quantum_telemetry"]["two_qubit_gate_count"] == 12
        assert rec["constraint_compliance"]["overall_feasible"] is True

        missing = client.get("/api/v1/quantum/jobs/nonexistent_job")
        assert missing.status_code == 404


def test_ibm_qpu_unreachable_falls_back_to_local_simulator() -> None:
    """Verify automatic fallback returns 200 OK with execution_mode='local_simulator_fallback'."""
    app = create_app()
    with TestClient(app) as client:
        with patch(
            "backend.app.api.routes.ibm_hardware.submit_pqc_recommendation_job",
            side_effect=ConnectionError("IBM Quantum service unreachable"),
        ):
            resp = client.post("/api/v1/recommend", json=_base_request("ibm_qpu"))

        assert resp.status_code == 200
        data = resp.json()
        assert data["execution_mode"] == "local_simulator_fallback"
        assert data["quantum_telemetry"]["backend_name"] == "aer_simulator_mps"
        assert data["quantum_telemetry"]["num_qubits"] == 50
        assert data["constraint_compliance"]["overall_feasible"] is True


def test_quantum_backends_60s_cache_and_schema_validation() -> None:
    """Verify 60-second backend cache and Pydantic v2 input validation."""
    app = create_app()
    sample_backends = [
        {"name": "ibm_fez", "num_qubits": 156, "pending_jobs": 0, "status_msg": "active"}
    ]
    with TestClient(app) as client:
        with patch(
            "backend.app.api.routes.ibm_hardware.get_available_backends",
            return_value=sample_backends,
        ) as mock_backends:
            r1 = client.get("/api/v1/quantum/backends")
            r2 = client.get("/api/v1/quantum/backends")

        assert r1.status_code == 200
        assert r1.json()["cached"] is False
        assert r1.json()["backends"] == sample_backends
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert mock_backends.call_count == 1

        invalid_payload = {**_base_request("classical"), "security_level_req": 4}
        bad = client.post("/api/v1/recommend", json=invalid_payload)
        assert bad.status_code == 422

        cors_resp = client.options(
            "/health",
            headers={
                "Origin": "http://quantum-ai-pqc-selector.local:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert cors_resp.status_code == 200
        assert (
            cors_resp.headers.get("access-control-allow-origin")
            == "http://quantum-ai-pqc-selector.local:3000"
        )
