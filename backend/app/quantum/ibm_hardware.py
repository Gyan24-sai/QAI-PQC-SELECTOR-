"""IBM Quantum Hardware integration via qiskit-ibm-runtime V2 Primitives.

Loads IBM Quantum credentials from `.env`, discovers operational QPUs, compiles
Hybrid QML circuits into ISA circuits with `generate_preset_pass_manager`,
submits jobs in `job` mode using `EstimatorV2` / `SamplerV2`, polls async job
results, and cleanly falls back to the local Aer statevector simulator when
credentials are missing or hardware is unreachable.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService, SamplerV2

from backend.app.models.classical_engine import (
    DEFAULT_ARTIFACTS_DIR,
    _prepare_dataframe,
)
from backend.app.models.constraint_validator import validate_and_filter
from backend.app.quantum.hybrid_qml import (
    DEFAULT_QML_CHECKPOINT,
    HybridQMLClassifier,
    build_pqc_quantum_circuit,
)

logger = logging.getLogger(__name__)

BACKEND_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
ROOT_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
DEFAULT_CHANNEL = "ibm_quantum_platform"

_SERVICE_CACHE: dict[tuple[str, str, str], QiskitRuntimeService] = {}


class IBMCredentialsError(RuntimeError):
    """Raised when IBM Quantum environment credentials are missing or invalid."""


def load_ibm_credentials(env_path: Path | str | None = None) -> dict[str, str]:
    """Load IBM Quantum credentials from `.env` and environment variables."""
    if env_path is not None:
        load_dotenv(dotenv_path=Path(env_path), override=False)
    elif BACKEND_ENV_PATH.exists():
        load_dotenv(dotenv_path=BACKEND_ENV_PATH, override=False)
    elif ROOT_ENV_PATH.exists():
        load_dotenv(dotenv_path=ROOT_ENV_PATH, override=False)

    api_key = (os.getenv("IBM_QUANTUM_API_KEY") or "").strip()
    crn = (os.getenv("IBM_QUANTUM_CRN") or "").strip()
    channel = (os.getenv("IBM_QUANTUM_CHANNEL") or DEFAULT_CHANNEL).strip() or DEFAULT_CHANNEL

    if not api_key or not crn:
        raise IBMCredentialsError(
            "IBM Quantum credentials missing: ensure IBM_QUANTUM_API_KEY and "
            "IBM_QUANTUM_CRN are configured in .env."
        )

    return {
        "api_key": api_key,
        "crn": crn,
        "channel": channel,
    }


def get_runtime_service(env_path: Path | str | None = None) -> QiskitRuntimeService:
    """Initialize (and reuse) QiskitRuntimeService using environment credentials."""
    creds = load_ibm_credentials(env_path=env_path)
    cache_key = (creds["channel"], creds["api_key"], creds["crn"])
    if env_path is None and cache_key in _SERVICE_CACHE:
        return _SERVICE_CACHE[cache_key]

    service = QiskitRuntimeService(
        channel=creds["channel"],
        token=creds["api_key"],
        instance=creds["crn"],
    )
    if env_path is None:
        _SERVICE_CACHE[cache_key] = service
    return service


def get_available_backends(
    service: QiskitRuntimeService | None = None,
    env_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Query operational real IBM Quantum QPUs and return queue/status summaries."""
    runtime_service = service or get_runtime_service(env_path=env_path)
    backends = runtime_service.backends(simulator=False, operational=True)

    summaries: list[dict[str, Any]] = []
    for backend in backends:
        status = backend.status()
        summaries.append(
            {
                "name": str(backend.name),
                "num_qubits": int(backend.num_qubits),
                "pending_jobs": int(getattr(status, "pending_jobs", 0)),
                "status_msg": str(getattr(status, "status_msg", "unknown")),
            }
        )
    summaries.sort(key=lambda item: (item["pending_jobs"], item["name"]))
    return summaries


def select_least_busy_qpu(
    min_qubits: int = 50,
    service: QiskitRuntimeService | None = None,
    env_path: Path | str | None = None,
) -> Any:
    """Select the least-busy operational real QPU meeting `min_qubits`."""
    runtime_service = service or get_runtime_service(env_path=env_path)
    return runtime_service.least_busy(
        simulator=False,
        operational=True,
        min_num_qubits=min_qubits,
    )


def _count_two_qubit_gates(circuit: QuantumCircuit) -> int:
    """Count two-qubit (and multi-qubit non-local) gates in a transpiled ISA circuit."""
    return int(circuit.num_nonlocal_gates())


def _apply_layout_to_observables(
    observables: list[SparsePauliOp],
    layout: Any,
) -> list[SparsePauliOp]:
    """Map logical Pauli-Z observables onto the physical qubit layout of an ISA circuit."""
    if layout is None:
        return list(observables)
    return [obs.apply_layout(layout) for obs in observables]


def _normalize_job_status(raw_status: Any) -> str:
    """Convert Qiskit JobStatus enum or string into uppercase status string."""
    if hasattr(raw_status, "name"):
        return str(raw_status.name).upper()
    return str(raw_status).upper()


def _load_trained_qml_components(
    checkpoint_path: Path | str = DEFAULT_QML_CHECKPOINT,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
) -> tuple[HybridQMLClassifier, Any, Any]:
    """Load trained Hybrid QML model, preprocessor, and label encoder."""
    ckpt_path = Path(checkpoint_path)
    art_dir = Path(artifacts_dir)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Trained Hybrid QML checkpoint not found at {ckpt_path}.")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    preprocessor = joblib.load(art_dir / "qml_preprocessor.joblib")
    label_encoder = joblib.load(art_dir / "label_encoder.joblib")
    cfg = checkpoint["model_config"]

    model = HybridQMLClassifier(
        input_dim=cfg["input_dim"],
        num_classes=cfg["num_classes"],
        n_qubits=cfg["n_qubits"],
        reps=cfg["reps"],
        backend_mode="aer",
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, preprocessor, label_encoder


def _prepare_qml_circuit_and_params(
    device_profile: dict[str, Any],
    checkpoint_path: Path | str = DEFAULT_QML_CHECKPOINT,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
) -> tuple[QuantumCircuit, list[SparsePauliOp], np.ndarray, HybridQMLClassifier, Any]:
    """Build the Hybrid QML circuit, Pauli-Z observables, and parameter vector for a device."""
    model, preprocessor, label_encoder = _load_trained_qml_components(
        checkpoint_path=checkpoint_path,
        artifacts_dir=artifacts_dir,
    )
    df = _prepare_dataframe(pd.DataFrame([device_profile]))
    x_scaled = preprocessor.transform(df).astype(np.float32)
    with torch.no_grad():
        angles = model.encode_angles(torch.tensor(x_scaled))[0].cpu().numpy()
    weights = model.quantum_weights.detach().cpu().numpy()

    ctx = build_pqc_quantum_circuit(
        n_qubits=model.n_qubits,
        reps=model.reps,
        backend_mode="aer",
    )
    raw_circuit: QuantumCircuit = ctx["raw_circuit"]
    logical_params = np.concatenate([angles, weights]).astype(np.float64)

    # Align parameter vector cleanly using exact Parameter objects (avoids x[10] < x[2] sort bug)
    logical_order = ctx["ordered_params"]
    param_value_map = {p: float(val) for p, val in zip(logical_order, logical_params)}
    ordered_params = np.array(
        [param_value_map[param] for param in raw_circuit.parameters],
        dtype=np.float64,
    )

    observables = [
        SparsePauliOp.from_list([("I" * (model.n_qubits - 1 - q) + "Z" + "I" * q, 1.0)])
        for q in range(model.n_qubits)
    ]
    return raw_circuit, observables, ordered_params, model, label_encoder


def _classify_expectation_values(
    evs: np.ndarray,
    model: HybridQMLClassifier,
    label_encoder: Any,
    device_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pass Pauli-Z expectation values through the PyTorch linear head and optional validator."""
    evs_1d = np.asarray(evs, dtype=np.float32).reshape(-1)[: model.n_qubits]
    with torch.no_grad():
        logits = model.classifier(torch.tensor(evs_1d, dtype=torch.float32).unsqueeze(0))
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    class_probs = {
        str(cls): float(prob) for cls, prob in zip(label_encoder.classes_, probs)
    }
    sorted_probs = dict(
        sorted(class_probs.items(), key=lambda item: (-item[1], item[0]))
    )

    if device_profile is not None:
        validation = validate_and_filter(device_profile, class_probs)
        return {
            "expectation_values": [round(float(v), 6) for v in evs_1d],
            "class_probabilities": sorted_probs,
            **validation.to_dict(),
        }

    top_algo = max(class_probs.items(), key=lambda item: (item[1], item[0]))[0]
    return {
        "recommended_algorithm": top_algo,
        "expectation_values": [round(float(v), 6) for v in evs_1d],
        "class_probabilities": sorted_probs,
    }


def _run_local_simulator_fallback(
    circuit: QuantumCircuit,
    observables: list[SparsePauliOp],
    params: np.ndarray,
    reason: str,
    model: HybridQMLClassifier | None = None,
    label_encoder: Any = None,
    device_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute circuit locally on AerSimulator (MPS for >20 qubits, statevector otherwise)."""
    aer_method = "matrix_product_state" if circuit.num_qubits > 20 else "statevector"
    backend = AerSimulator(method=aer_method)
    pm = generate_preset_pass_manager(optimization_level=2, backend=backend)
    isa_circuit = pm.run(circuit)
    isa_observables = _apply_layout_to_observables(observables, isa_circuit.layout)

    raw_param_map = {p: float(val) for p, val in zip(circuit.parameters, params)}
    isa_params_arr = np.array(
        [raw_param_map[p] for p in isa_circuit.parameters],
        dtype=np.float64,
    )

    estimator = AerEstimator(options={"backend_options": {"method": aer_method}})
    job = estimator.run([(isa_circuit, isa_observables, [isa_params_arr])])
    evs = np.asarray(job.result()[0].data.evs, dtype=np.float32).reshape(-1)
    sim_name = (
        "aer_simulator_mps"
        if aer_method == "matrix_product_state"
        else "aer_simulator_statevector"
    )

    payload: dict[str, Any] = {
        "job_id": f"local-sim-{job.job_id()}",
        "backend_name": sim_name,
        "num_qubits": int(circuit.num_qubits),
        "transpiled_depth": int(isa_circuit.depth()),
        "two_qubit_gate_count": _count_two_qubit_gates(isa_circuit),
        "status": "DONE",
        "execution_mode": "local_simulator_fallback",
        "fallback_reason": reason,
        "expectation_values": [round(float(v), 6) for v in evs],
    }

    if model is not None and label_encoder is not None:
        payload.update(
            _classify_expectation_values(
                evs=evs,
                model=model,
                label_encoder=label_encoder,
                device_profile=device_profile,
            )
        )
    return payload


def submit_quantum_job(
    circuit: QuantumCircuit,
    observables: list[SparsePauliOp],
    params: np.ndarray | list[float],
    primitive: Literal["estimator", "sampler"] = "estimator",
    backend_name: str | None = None,
    min_qubits: int = 50,
    service: QiskitRuntimeService | None = None,
    env_path: Path | str | None = None,
) -> dict[str, Any]:
    """Transpile with optimization_level=2 and submit a job to IBM Quantum in job mode."""
    params_arr = np.asarray(params, dtype=np.float64).reshape(-1)
    try:
        runtime_service = service or get_runtime_service(env_path=env_path)
        backend = (
            runtime_service.backend(backend_name)
            if backend_name
            else select_least_busy_qpu(min_qubits=min_qubits, service=runtime_service)
        )

        pm = generate_preset_pass_manager(optimization_level=2, backend=backend)
        isa_circuit = pm.run(circuit)

        # Align parameter vector to ISA circuit parameter order after transpilation
        raw_param_map = {p: float(val) for p, val in zip(circuit.parameters, params_arr)}
        isa_params_arr = np.array(
            [raw_param_map[p] for p in isa_circuit.parameters],
            dtype=np.float64,
        )

        if primitive == "estimator":
            isa_observables = _apply_layout_to_observables(observables, isa_circuit.layout)
            estimator = EstimatorV2(mode=backend)
            job = estimator.run([(isa_circuit, isa_observables, [isa_params_arr])])
        elif primitive == "sampler":
            sampler_circuit = isa_circuit.copy()
            if sampler_circuit.num_clbits == 0:
                sampler_circuit.measure_all()
            sampler = SamplerV2(mode=backend)
            job = sampler.run([(sampler_circuit, [isa_params_arr])])
        else:
            raise ValueError(f"Unsupported primitive: {primitive}")

        return {
            "job_id": str(job.job_id()),
            "backend_name": str(backend.name),
            "num_qubits": int(backend.num_qubits),
            "transpiled_depth": int(isa_circuit.depth()),
            "two_qubit_gate_count": _count_two_qubit_gates(isa_circuit),
            "status": _normalize_job_status(job.status()),
            "execution_mode": "ibm_quantum_hardware",
            "primitive": primitive,
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("IBM Quantum hardware unavailable (%s); falling back to local simulator.", exc)
        return _run_local_simulator_fallback(
            circuit=circuit,
            observables=observables,
            params=params_arr,
            reason=str(exc),
        )


def submit_pqc_recommendation_job(
    device_profile: dict[str, Any],
    primitive: Literal["estimator", "sampler"] = "estimator",
    backend_name: str | None = None,
    service: QiskitRuntimeService | None = None,
    env_path: Path | str | None = None,
    checkpoint_path: Path | str = DEFAULT_QML_CHECKPOINT,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Compile Hybrid QML circuit for a device profile and submit to IBM QPU (with fallback)."""
    circuit, observables, params, model, label_encoder = _prepare_qml_circuit_and_params(
        device_profile=device_profile,
        checkpoint_path=checkpoint_path,
        artifacts_dir=artifacts_dir,
    )
    result = submit_quantum_job(
        circuit=circuit,
        observables=observables,
        params=params,
        primitive=primitive,
        backend_name=backend_name,
        min_qubits=model.n_qubits,
        service=service,
        env_path=env_path,
    )

    if result["execution_mode"] == "local_simulator_fallback" and "recommended_algorithm" not in result:
        evs = np.asarray(result["expectation_values"], dtype=np.float32)
        result.update(
            _classify_expectation_values(
                evs=evs,
                model=model,
                label_encoder=label_encoder,
                device_profile=device_profile,
            )
        )
    return result


def get_job_result(
    job_id: str,
    device_profile: dict[str, Any] | None = None,
    service: QiskitRuntimeService | None = None,
    env_path: Path | str | None = None,
    checkpoint_path: Path | str = DEFAULT_QML_CHECKPOINT,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Poll RuntimeJobV2 status and classify Pauli-Z expectation values when DONE."""
    try:
        runtime_service = service or get_runtime_service(env_path=env_path)
        job = runtime_service.job(job_id)
        status = _normalize_job_status(job.status())

        response: dict[str, Any] = {
            "job_id": str(job_id),
            "status": status,
            "execution_mode": "ibm_quantum_hardware",
        }
        if status != "DONE":
            return response

        pub_result = job.result()[0]
        evs = np.asarray(pub_result.data.evs, dtype=np.float32).reshape(-1)
        model, _, label_encoder = _load_trained_qml_components(
            checkpoint_path=checkpoint_path,
            artifacts_dir=artifacts_dir,
        )
        response.update(
            _classify_expectation_values(
                evs=evs,
                model=model,
                label_encoder=label_encoder,
                device_profile=device_profile,
            )
        )
        return response
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to poll IBM Quantum job %s (%s).", job_id, exc)
        if device_profile is not None:
            circuit, observables, params, model, label_encoder = _prepare_qml_circuit_and_params(
                device_profile=device_profile,
                checkpoint_path=checkpoint_path,
                artifacts_dir=artifacts_dir,
            )
            return _run_local_simulator_fallback(
                circuit=circuit,
                observables=observables,
                params=params,
                reason=str(exc),
                model=model,
                label_encoder=label_encoder,
                device_profile=device_profile,
            )
        return {
            "job_id": str(job_id),
            "status": "FALLBACK_ERROR",
            "execution_mode": "local_simulator_fallback",
            "fallback_reason": str(exc),
        }
