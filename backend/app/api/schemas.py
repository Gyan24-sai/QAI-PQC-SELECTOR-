"""Pydantic v2 request and response schemas for the PQC QAI FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DeviceConstraintsRequest(BaseModel):
    """Hardware, network, and cryptographic constraints for a target device."""

    model_config = ConfigDict(extra="forbid")

    cpu_mhz: float = Field(..., gt=0, description="Processor clock speed in MHz.")
    ram_kb: float = Field(..., gt=0, description="Available cryptographic RAM in KB.")
    security_level_req: Literal[1, 2, 3, 5] = Field(
        ..., description="Minimum required NIST security category (1, 2, 3, or 5)."
    )
    max_latency_ms: float = Field(..., gt=0, description="Maximum allowed latency in ms.")
    energy_budget_mj: float = Field(..., gt=0, description="Energy budget per op in mJ.")
    bandwidth_kbps: float = Field(..., gt=0, description="Link bandwidth in kbps.")
    operation_type: Literal["key_exchange", "digital_signature"] = Field(
        ..., description="Primary cryptographic workload."
    )
    long_term_trust_required: bool = Field(
        default=False,
        description="Whether conservative hash/hybrid assumptions are preferred.",
    )
    execution_mode: Literal["classical", "qml_simulator", "ibm_qpu"] = Field(
        default="classical",
        description="Inference execution engine.",
    )
    preferred_backend: str | None = Field(
        default=None,
        description="Optional IBM Quantum backend name when execution_mode='ibm_qpu'.",
    )


class PairedSuite(BaseModel):
    """Complementary KEM + Digital Signature suite for the target device."""

    kem_algorithm: str
    signature_algorithm: str


class ResourceFootprint(BaseModel):
    """Estimated execution, memory, payload, and energy footprint."""

    total_latency_ms: float
    compute_ms: float
    tx_ms: float
    ram_kb: float
    public_key_bytes: int
    private_key_bytes: int
    ciphertext_or_sig_bytes: int
    tx_bytes: int
    energy_mj: float


class QuantumTelemetry(BaseModel):
    """Quantum circuit compilation and execution telemetry."""

    job_id: str
    backend_name: str
    num_qubits: int | None = None
    transpiled_depth: int
    two_qubit_gate_count: int
    status: str


class RecommendationResponse(BaseModel):
    """Complete PQC algorithm recommendation with compliance and telemetry."""

    recommended_algorithm: str
    paired_suite: PairedSuite
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    execution_mode: str
    constraint_compliance: dict[str, bool]
    resource_footprint: ResourceFootprint
    rationale: str
    quantum_telemetry: QuantumTelemetry | None = None


class QueuedJobResponse(BaseModel):
    """HTTP 202 Accepted payload returned when an IBM QPU job is queued."""

    job_id: str
    backend_name: str
    num_qubits: int | None = None
    transpiled_depth: int
    two_qubit_gate_count: int
    status: str
    execution_mode: str = "ibm_qpu"


class JobStatusResponse(BaseModel):
    """Response for async IBM Quantum job polling."""

    job_id: str
    status: Literal["QUEUED", "RUNNING", "DONE", "ERROR", "CANCELLED"]
    backend_name: str
    recommendation: RecommendationResponse | None = None


class HealthResponse(BaseModel):
    """API health and loaded artifact status."""

    status: str
    classical_model_loaded: bool
    qml_model_loaded: bool
    available_modes: list[str]
