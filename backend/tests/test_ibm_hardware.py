"""Mocked unit tests for IBM Quantum Runtime V2 integration and fallback behavior."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import SparsePauliOp

from backend.app.data.pqc_catalog import PQC_CATALOG
from backend.app.quantum import ibm_hardware


def _sample_device_profile() -> dict[str, object]:
    return {
        "cpu_mhz": 2400.0,
        "ram_kb": 131072.0,
        "security_level_req": 3,
        "max_latency_ms": 50.0,
        "energy_budget_mj": 100.0,
        "bandwidth_kbps": 100000.0,
        "operation_type": "key_exchange",
        "long_term_trust_required": True,
    }


def test_load_ibm_credentials_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify credentials load cleanly from `.env` and raise when missing."""
    monkeypatch.delenv("IBM_QUANTUM_API_KEY", raising=False)
    monkeypatch.delenv("IBM_QUANTUM_CRN", raising=False)
    monkeypatch.delenv("IBM_QUANTUM_CHANNEL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "IBM_QUANTUM_API_KEY=test_key_123\n"
        "IBM_QUANTUM_CRN=crn:v1:test:instance::\n"
        "IBM_QUANTUM_CHANNEL=ibm_quantum_platform\n",
        encoding="utf-8",
    )

    creds = ibm_hardware.load_ibm_credentials(env_path=env_file)
    assert creds["api_key"] == "test_key_123"
    assert creds["crn"] == "crn:v1:test:instance::"
    assert creds["channel"] == "ibm_quantum_platform"

    monkeypatch.delenv("IBM_QUANTUM_API_KEY", raising=False)
    monkeypatch.delenv("IBM_QUANTUM_CRN", raising=False)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("IBM_QUANTUM_API_KEY=\nIBM_QUANTUM_CRN=\n", encoding="utf-8")
    with pytest.raises(ibm_hardware.IBMCredentialsError):
        ibm_hardware.load_ibm_credentials(env_path=empty_env)


def test_backend_discovery_and_least_busy_selection() -> None:
    """Verify backend discovery formatting and least-busy QPU selection."""
    b1 = MagicMock()
    b1.name = "ibm_torino"
    b1.num_qubits = 133
    b1.status.return_value = SimpleNamespace(pending_jobs=12, status_msg="active")

    b2 = MagicMock()
    b2.name = "ibm_fez"
    b2.num_qubits = 156
    b2.status.return_value = SimpleNamespace(pending_jobs=3, status_msg="active")

    mock_service = MagicMock()
    mock_service.backends.return_value = [b1, b2]
    mock_service.least_busy.return_value = b2

    backends = ibm_hardware.get_available_backends(service=mock_service)
    assert len(backends) == 2
    assert backends[0]["name"] == "ibm_fez"
    assert backends[0]["pending_jobs"] == 3
    assert backends[1]["name"] == "ibm_torino"

    selected = ibm_hardware.select_least_busy_qpu(service=mock_service)
    assert selected.name == "ibm_fez"
    mock_service.least_busy.assert_called_once_with(
        simulator=False, operational=True, min_num_qubits=50
    )


def test_isa_transpilation_observable_layout_and_job_submission() -> None:
    """Verify ISA transpilation, layout-mapped observables, and EstimatorV2/SamplerV2 job submission."""
    fake_backend = GenericBackendV2(num_qubits=7, seed=42)
    mock_service = MagicMock()
    mock_service.least_busy.return_value = fake_backend

    circuit = real_amplitudes(4, reps=2, entanglement="linear")
    observables = [
        SparsePauliOp.from_list([("I" * (3 - q) + "Z" + "I" * q, 1.0)])
        for q in range(4)
    ]
    params = np.linspace(0.1, 1.0, circuit.num_parameters)

    mock_job = MagicMock()
    mock_job.job_id.return_value = "job_abc_123"
    mock_job.status.return_value = SimpleNamespace(name="QUEUED")

    with patch("backend.app.quantum.ibm_hardware.EstimatorV2") as mock_estimator_cls:
        mock_estimator = MagicMock()
        mock_estimator.run.return_value = mock_job
        mock_estimator_cls.return_value = mock_estimator

        submission = ibm_hardware.submit_quantum_job(
            circuit=circuit,
            observables=observables,
            params=params,
            primitive="estimator",
            min_qubits=4,
            service=mock_service,
        )

    assert submission["job_id"] == "job_abc_123"
    assert submission["backend_name"] == fake_backend.name
    assert submission["transpiled_depth"] > 0
    assert submission["two_qubit_gate_count"] > 0
    assert submission["status"] == "QUEUED"
    assert submission["execution_mode"] == "ibm_quantum_hardware"

    # Verify the submitted ISA circuit & layout-mapped observables span physical backend qubits (7)
    submitted_pub = mock_estimator.run.call_args[0][0][0]
    isa_circuit, isa_observables, submitted_params = submitted_pub
    assert isinstance(isa_circuit, QuantumCircuit)
    assert isa_circuit.num_qubits == 7
    assert all(obs.num_qubits == 7 for obs in isa_observables)
    assert len(submitted_params) == 1

    # Also verify SamplerV2 adds measurements and submits cleanly
    with patch("backend.app.quantum.ibm_hardware.SamplerV2") as mock_sampler_cls:
        mock_sampler = MagicMock()
        mock_sampler.run.return_value = mock_job
        mock_sampler_cls.return_value = mock_sampler

        sampler_sub = ibm_hardware.submit_quantum_job(
            circuit=circuit,
            observables=observables,
            params=params,
            primitive="sampler",
            min_qubits=4,
            service=mock_service,
        )
    assert sampler_sub["execution_mode"] == "ibm_quantum_hardware"
    sampler_pub = mock_sampler.run.call_args[0][0][0]
    assert sampler_pub[0].num_clbits >= 4


def test_async_job_polling_and_classification() -> None:
    """Verify polling handles QUEUED and DONE states and classifies expectation values."""
    mock_service = MagicMock()

    queued_job = MagicMock()
    queued_job.status.return_value = SimpleNamespace(name="RUNNING")
    mock_service.job.return_value = queued_job

    pending = ibm_hardware.get_job_result("job_pending_1", service=mock_service)
    assert pending["status"] == "RUNNING"
    assert "recommended_algorithm" not in pending

    done_job = MagicMock()
    done_job.status.return_value = SimpleNamespace(name="DONE")
    done_job.result.return_value = [
        SimpleNamespace(data=SimpleNamespace(evs=np.linspace(-0.5, 0.5, 50)))
    ]
    mock_service.job.return_value = done_job

    device = _sample_device_profile()
    completed = ibm_hardware.get_job_result(
        "job_done_1", device_profile=device, service=mock_service
    )
    assert completed["status"] == "DONE"
    assert completed["execution_mode"] == "ibm_quantum_hardware"
    assert completed["feasible"] is True
    assert PQC_CATALOG[completed["recommended_algorithm"]]["type"] == "KEM"
    assert len(completed["expectation_values"]) == 50


def test_local_simulator_fallback_when_credentials_missing_or_qpu_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify clean fallback to local simulator when credentials fail or QPU errors."""
    monkeypatch.delenv("IBM_QUANTUM_API_KEY", raising=False)
    monkeypatch.delenv("IBM_QUANTUM_CRN", raising=False)
    empty_env = tmp_path / "missing.env"
    empty_env.write_text("", encoding="utf-8")

    device = _sample_device_profile()
    res = ibm_hardware.submit_pqc_recommendation_job(
        device_profile=device,
        env_path=empty_env,
    )
    assert res["execution_mode"] == "local_simulator_fallback"
    assert res["status"] == "DONE"
    assert res["backend_name"] == "aer_simulator_mps"
    assert res["num_qubits"] == 50
    assert res["feasible"] is True
    assert PQC_CATALOG[res["recommended_algorithm"]]["type"] == "KEM"

    # Also test unreachable QPU during polling with a failing service
    broken_service = MagicMock()
    broken_service.job.side_effect = ConnectionError("IBM Quantum endpoint unreachable")
    poll_fallback = ibm_hardware.get_job_result(
        "job_unreachable", device_profile=device, service=broken_service
    )
    assert poll_fallback["execution_mode"] == "local_simulator_fallback"
    assert poll_fallback["status"] == "DONE"
    assert "IBM Quantum endpoint unreachable" in poll_fallback["fallback_reason"]
