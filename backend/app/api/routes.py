"""FastAPI route handlers for PQC recommendation, quantum jobs, catalog, and benchmarks."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse

from backend.app.api.schemas import (
    DeviceConstraintsRequest,
    HealthResponse,
    JobStatusResponse,
    PairedSuite,
    QuantumTelemetry,
    QueuedJobResponse,
    RecommendationResponse,
    ResourceFootprint,
)
from backend.app.core.job_store import AsyncJobStore, TTLCache
from backend.app.data.dataset_generator import solve_optimal_pqc
from backend.app.data.pqc_catalog import PQC_CATALOG
from backend.app.models.classical_engine import DEFAULT_ARTIFACTS_DIR
from backend.app.models.constraint_validator import evaluate_algorithm_for_device
from backend.app.quantum import ibm_hardware

logger = logging.getLogger(__name__)

router = APIRouter()


def _build_paired_suite(
    device_profile: dict[str, Any],
    recommended_algorithm: str,
) -> PairedSuite:
    """Pair the recommended algorithm with an optimal complementary KEM or SIG."""
    op_type = device_profile["operation_type"]
    if op_type == "key_exchange":
        sig_profile = {**device_profile, "operation_type": "digital_signature"}
        return PairedSuite(
            kem_algorithm=recommended_algorithm,
            signature_algorithm=solve_optimal_pqc(sig_profile),
        )
    kem_profile = {**device_profile, "operation_type": "key_exchange"}
    return PairedSuite(
        kem_algorithm=solve_optimal_pqc(kem_profile),
        signature_algorithm=recommended_algorithm,
    )


def _build_recommendation_response(
    device_profile: dict[str, Any],
    result: dict[str, Any],
    execution_mode: str,
    quantum_telemetry: QuantumTelemetry | None = None,
) -> RecommendationResponse:
    """Construct a complete RecommendationResponse from engine output and catalog specs."""
    algo = str(result["recommended_algorithm"])
    spec = PQC_CATALOG[algo]
    probs: dict[str, float] = result.get("class_probabilities", {})
    confidence = round(float(probs.get(algo, max(probs.values(), default=0.0))), 4)
    confidence = min(1.0, max(0.0, confidence))

    ev = evaluate_algorithm_for_device(algo, spec, device_profile, probability=confidence)
    max_lat = float(device_profile["max_latency_ms"])
    ram_lim = float(device_profile["ram_kb"])
    sec_req = int(device_profile["security_level_req"])
    eng_lim = float(device_profile["energy_budget_mj"])
    expected_type = "KEM" if device_profile["operation_type"] == "key_exchange" else "SIG"

    compliance = {
        "operation_type_match": spec["type"] == expected_type,
        "security_level_ok": ev.nist_security_level >= sec_req,
        "ram_ok": ev.ram_kb <= ram_lim,
        "bandwidth_ok": ev.tx_ms <= max_lat,
        "latency_ok": ev.total_latency_ms <= max_lat,
        "energy_ok": ev.energy_mj <= eng_lim,
        "overall_feasible": ev.feasible,
    }

    footprint = ResourceFootprint(
        total_latency_ms=ev.total_latency_ms,
        compute_ms=ev.compute_ms,
        tx_ms=ev.tx_ms,
        ram_kb=ev.ram_kb,
        public_key_bytes=int(spec["public_key_bytes"]),
        private_key_bytes=int(spec["private_key_bytes"]),
        ciphertext_or_sig_bytes=int(spec["ciphertext_or_sig_bytes"]),
        tx_bytes=ev.tx_bytes,
        energy_mj=ev.energy_mj,
    )

    return RecommendationResponse(
        recommended_algorithm=algo,
        paired_suite=_build_paired_suite(device_profile, algo),
        confidence_score=confidence,
        execution_mode=execution_mode,
        constraint_compliance=compliance,
        resource_footprint=footprint,
        rationale=str(result["tradeoff_explanation"]),
        quantum_telemetry=quantum_telemetry,
    )


def _get_local_qml_telemetry(request: Request) -> QuantumTelemetry:
    """Extract ISA circuit telemetry from the loaded Hybrid QML model."""
    qml_rec = request.app.state.qml_recommender
    isa_circuit = qml_rec.model.quantum_ctx["isa_circuit"]
    backend_name = str(
        qml_rec.model.quantum_ctx.get("sim_backend_name", "aer_simulator_mps")
    )
    return QuantumTelemetry(
        job_id="local-sim-aer",
        backend_name=backend_name,
        num_qubits=int(qml_rec.model.n_qubits),
        transpiled_depth=int(isa_circuit.depth()),
        two_qubit_gate_count=int(isa_circuit.num_nonlocal_gates()),
        status="DONE",
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(request: Request) -> HealthResponse:
    """Return service status and loaded ML/QML model availability."""
    classical_loaded = getattr(request.app.state, "classical_recommender", None) is not None
    qml_loaded = getattr(request.app.state, "qml_recommender", None) is not None
    modes: list[str] = []
    if classical_loaded:
        modes.append("classical")
    if qml_loaded:
        modes.extend(["qml_simulator", "ibm_qpu"])
    return HealthResponse(
        status="ok",
        classical_model_loaded=classical_loaded,
        qml_model_loaded=qml_loaded,
        available_modes=modes,
    )


@router.post(
    "/api/v1/recommend",
    response_model=RecommendationResponse | QueuedJobResponse,
    tags=["recommendation"],
)
def recommend_pqc(
    payload: DeviceConstraintsRequest,
    request: Request,
) -> RecommendationResponse | JSONResponse:
    """Recommend optimal NIST PQC suite via Classical ML, local QML, or IBM Quantum QPU."""
    device_profile = payload.model_dump(exclude={"execution_mode", "preferred_backend"})
    mode = payload.execution_mode

    if mode == "classical":
        recommender = getattr(request.app.state, "classical_recommender", None)
        if recommender is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Classical XGBoost model artifacts are not loaded.",
            )
        result = recommender.recommend(device_profile)
        return _build_recommendation_response(
            device_profile=device_profile,
            result=result,
            execution_mode="classical",
            quantum_telemetry=None,
        )

    if mode == "qml_simulator":
        qml_rec = getattr(request.app.state, "qml_recommender", None)
        if qml_rec is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Hybrid QML model weights are not loaded.",
            )
        result = qml_rec.recommend(device_profile)
        telemetry = _get_local_qml_telemetry(request)
        return _build_recommendation_response(
            device_profile=device_profile,
            result=result,
            execution_mode="qml_simulator",
            quantum_telemetry=telemetry,
        )

    # execution_mode == "ibm_qpu"
    qml_rec = getattr(request.app.state, "qml_recommender", None)
    if qml_rec is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Hybrid QML model weights are required for IBM QPU execution.",
        )

    job_store: AsyncJobStore = request.app.state.job_store
    try:
        submission = ibm_hardware.submit_pqc_recommendation_job(
            device_profile=device_profile,
            primitive="estimator",
            backend_name=payload.preferred_backend,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("QPU submission raised error (%s); falling back to qml_simulator.", exc)
        submission = {"execution_mode": "local_simulator_fallback"}

    if submission.get("execution_mode") == "ibm_quantum_hardware":
        job_id = str(submission["job_id"])
        backend_name = str(submission["backend_name"])
        depth = int(submission["transpiled_depth"])
        two_q = int(submission["two_qubit_gate_count"])
        job_status = str(submission.get("status", "QUEUED")).upper()
        if job_status in {"INITIALIZING", "VALIDATING"}:
            job_status = "QUEUED"

        job_store.save(
            job_id=job_id,
            device_profile=device_profile,
            backend_name=backend_name,
            transpiled_depth=depth,
            two_qubit_gate_count=two_q,
        )
        queued_payload = QueuedJobResponse(
            job_id=job_id,
            backend_name=backend_name,
            num_qubits=int(submission.get("num_qubits", qml_rec.model.n_qubits)),
            transpiled_depth=depth,
            two_qubit_gate_count=two_q,
            status=job_status,
            execution_mode="ibm_qpu",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=queued_payload.model_dump(),
        )

    # Automatic fallback to local QML simulator
    if "recommended_algorithm" in submission and "class_probabilities" in submission:
        fallback_result = submission
        telemetry = QuantumTelemetry(
            job_id=str(submission.get("job_id", "local-sim-fallback")),
            backend_name=str(submission.get("backend_name", "aer_simulator_mps")),
            num_qubits=int(submission.get("num_qubits", qml_rec.model.n_qubits)),
            transpiled_depth=int(submission.get("transpiled_depth", 0)),
            two_qubit_gate_count=int(submission.get("two_qubit_gate_count", 0)),
            status="DONE",
        )
    else:
        fallback_result = qml_rec.recommend(device_profile)
        telemetry = _get_local_qml_telemetry(request)

    return _build_recommendation_response(
        device_profile=device_profile,
        result=fallback_result,
        execution_mode="local_simulator_fallback",
        quantum_telemetry=telemetry,
    )


@router.get("/api/v1/quantum/backends", tags=["quantum"])
def list_quantum_backends(request: Request) -> dict[str, Any]:
    """Return operational IBM Quantum QPUs, cached in memory for 60 seconds."""
    cache: TTLCache = request.app.state.backend_cache
    cached = cache.get()
    if cached is not None:
        return {"backends": cached, "cached": True}

    try:
        backends = ibm_hardware.get_available_backends()
        cache.set(backends)
        return {"backends": backends, "cached": False}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch IBM Quantum backends: %s", exc)
        return {"backends": [], "cached": False, "error": str(exc)}


@router.get(
    "/api/v1/quantum/jobs/{job_id}",
    response_model=JobStatusResponse,
    tags=["quantum"],
)
def get_quantum_job_status(job_id: str, request: Request) -> JobStatusResponse:
    """Poll an async IBM Quantum job and build RecommendationResponse once DONE."""
    job_store: AsyncJobStore = request.app.state.job_store
    ctx = job_store.get(job_id)
    if ctx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found or expired in job store.",
        )

    poll_result = ibm_hardware.get_job_result(
        job_id=job_id,
        device_profile=ctx.device_profile,
    )
    raw_status = str(poll_result.get("status", "ERROR")).upper()
    if raw_status in {"INITIALIZING", "VALIDATING"}:
        raw_status = "QUEUED"
    valid_statuses = {"QUEUED", "RUNNING", "DONE", "ERROR", "CANCELLED"}
    normalized_status = raw_status if raw_status in valid_statuses else "ERROR"

    if normalized_status != "DONE":
        return JobStatusResponse(
            job_id=job_id,
            status=normalized_status,  # type: ignore[arg-type]
            backend_name=ctx.backend_name,
            recommendation=None,
        )

    exec_mode = str(poll_result.get("execution_mode", "ibm_quantum_hardware"))
    qml_rec = getattr(request.app.state, "qml_recommender", None)
    default_qubits = int(qml_rec.model.n_qubits) if qml_rec is not None else 50
    telemetry = QuantumTelemetry(
        job_id=str(poll_result.get("job_id", job_id)),
        backend_name=str(poll_result.get("backend_name", ctx.backend_name)),
        num_qubits=int(poll_result.get("num_qubits", default_qubits)),
        transpiled_depth=int(poll_result.get("transpiled_depth", ctx.transpiled_depth)),
        two_qubit_gate_count=int(
            poll_result.get("two_qubit_gate_count", ctx.two_qubit_gate_count)
        ),
        status="DONE",
    )
    recommendation = _build_recommendation_response(
        device_profile=ctx.device_profile,
        result=poll_result,
        execution_mode=exec_mode,
        quantum_telemetry=telemetry,
    )
    return JobStatusResponse(
        job_id=job_id,
        status="DONE",
        backend_name=telemetry.backend_name,
        recommendation=recommendation,
    )


@router.get("/api/v1/algorithms", tags=["catalog"])
def list_pqc_algorithms() -> dict[str, Any]:
    """Return the finalized NIST FIPS 203/204/205 and RFC 10024 algorithm catalog."""
    return {"count": len(PQC_CATALOG), "algorithms": PQC_CATALOG}


@router.get("/api/v1/benchmarks", tags=["benchmarks"])
def get_model_benchmarks() -> dict[str, Any]:
    """Return Classical XGBoost vs. Hybrid QML benchmark metrics."""
    benchmark_path = DEFAULT_ARTIFACTS_DIR / "model_benchmark.json"
    if not benchmark_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="model_benchmark.json not found. Run train_qml.py first.",
        )
    return json.loads(benchmark_path.read_text(encoding="utf-8"))
