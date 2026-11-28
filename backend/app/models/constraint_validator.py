"""Hard-constraint post-filter and trade-off explainer for PQC recommendations.

Guarantees that any recommended PQC algorithm respects hard device RAM, security
level, operation type, and bandwidth/latency/energy ceilings when feasible, falling
back to the highest-probability feasible algorithm with a structured explanation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from backend.app.data.pqc_catalog import PQC_CATALOG, get_algorithms_by_type


@dataclass(frozen=True)
class CandidateCheck:
    """Constraint evaluation details for a single PQC candidate on a device."""

    name: str
    probability: float
    feasible: bool
    hard_resource_feasible: bool
    violations: list[str]
    violation_score: float
    compute_ms: float
    tx_ms: float
    tx_bytes: int
    total_latency_ms: float
    ram_kb: float
    energy_mj: float
    nist_security_level: int
    quantum_assumption: str


@dataclass(frozen=True)
class ConstraintValidationResult:
    """Validated PQC recommendation with fallback metadata and trade-off explanation."""

    recommended_algorithm: str
    original_prediction: str
    fallback_triggered: bool
    feasible: bool
    feasible_candidates: list[str]
    rejected_candidates: dict[str, list[str]]
    tradeoff_explanation: str
    estimated_metrics: dict[str, float | int | str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation result to a JSON-friendly dictionary."""
        return asdict(self)


def evaluate_algorithm_for_device(
    name: str,
    spec: dict[str, Any],
    device: dict[str, Any],
    probability: float = 0.0,
) -> CandidateCheck:
    """Evaluate hard device constraints and estimated performance for one PQC algorithm."""
    cpu_mhz = float(device["cpu_mhz"])
    ram_limit_kb = float(device["ram_kb"])
    sec_req = int(device["security_level_req"])
    max_latency_ms = float(device["max_latency_ms"])
    energy_budget_mj = float(device["energy_budget_mj"])
    bandwidth_kbps = float(device["bandwidth_kbps"])
    max_tx_bytes = device.get("max_tx_bytes")

    op_cycles_k = float(spec["encap_or_sign_cycles_k"]) + float(spec["decap_or_verify_cycles_k"])
    compute_ms = op_cycles_k / max(cpu_mhz, 1e-6)
    tx_bytes = int(spec["public_key_bytes"]) + int(spec["ciphertext_or_sig_bytes"])
    tx_ms = (tx_bytes * 8.0) / max(bandwidth_kbps, 1e-6)
    total_latency_ms = compute_ms + tx_ms
    energy_mj = float(spec["energy_mj_estimate"]) * (1.0 + 0.02 * (tx_bytes / 1024.0))
    algo_ram_kb = float(spec["ram_kb"])
    algo_sec = int(spec["nist_security_level"])

    violations: list[str] = []
    violation_score = 0.0

    if algo_sec < sec_req:
        violations.append(
            f"NIST security level {algo_sec} < required level {sec_req}"
        )
        violation_score += (sec_req - algo_sec) * 10.0

    if algo_ram_kb > ram_limit_kb:
        violations.append(
            f"RAM footprint {algo_ram_kb:.1f} KB > device limit {ram_limit_kb:.1f} KB"
        )
        violation_score += (algo_ram_kb - ram_limit_kb) / max(ram_limit_kb, 1.0)

    if max_tx_bytes is not None and tx_bytes > int(max_tx_bytes):
        violations.append(
            f"Payload {tx_bytes} B > max_tx_bytes ceiling {int(max_tx_bytes)} B"
        )
        violation_score += (tx_bytes - int(max_tx_bytes)) / max(float(max_tx_bytes), 1.0)

    if tx_ms > max_latency_ms:
        violations.append(
            f"Bandwidth transfer time {tx_ms:.2f} ms (at {bandwidth_kbps:.1f} kbps) > latency ceiling {max_latency_ms:.2f} ms"
        )
        violation_score += (tx_ms - max_latency_ms) / max(max_latency_ms, 1e-6)
    elif total_latency_ms > max_latency_ms:
        violations.append(
            f"Total latency {total_latency_ms:.2f} ms > ceiling {max_latency_ms:.2f} ms"
        )
        violation_score += (total_latency_ms - max_latency_ms) / max(max_latency_ms, 1e-6)

    if energy_mj > energy_budget_mj:
        violations.append(
            f"Energy {energy_mj:.2f} mJ > budget {energy_budget_mj:.2f} mJ"
        )
        violation_score += (energy_mj - energy_budget_mj) / max(energy_budget_mj, 1e-6)

    hard_resource_feasible = (
        algo_sec >= sec_req
        and algo_ram_kb <= ram_limit_kb
        and (max_tx_bytes is None or tx_bytes <= int(max_tx_bytes))
    )

    return CandidateCheck(
        name=name,
        probability=float(probability),
        feasible=len(violations) == 0,
        hard_resource_feasible=hard_resource_feasible,
        violations=violations,
        violation_score=violation_score,
        compute_ms=round(compute_ms, 4),
        tx_ms=round(tx_ms, 4),
        tx_bytes=tx_bytes,
        total_latency_ms=round(total_latency_ms, 4),
        ram_kb=algo_ram_kb,
        energy_mj=round(energy_mj, 4),
        nist_security_level=algo_sec,
        quantum_assumption=str(spec["quantum_assumption"]),
    )


def _build_tradeoff_explanation(
    chosen: CandidateCheck,
    original: CandidateCheck | None,
    original_name: str,
    fallback_triggered: bool,
    strictly_feasible: bool,
    device: dict[str, Any],
) -> str:
    """Create a concise, domain-specific explanation of constraint compliance and trade-offs."""
    notes: list[str] = []

    if fallback_triggered:
        reasons = (
            "; ".join(original.violations)
            if original is not None and original.violations
            else "incompatible operation type for requested workload"
        )
        notes.append(
            f"Override applied: model predicted '{original_name}', rejected due to [{reasons}]."
        )
        if strictly_feasible:
            notes.append(
                f"Fell back to highest-probability feasible algorithm '{chosen.name}' "
                f"(p={chosen.probability:.3f})."
            )
        else:
            notes.append(
                f"No candidate satisfied every budget simultaneously; selected minimum-violation "
                f"algorithm '{chosen.name}' (violations: {'; '.join(chosen.violations)})."
            )
    else:
        notes.append(
            f"'{chosen.name}' passed all hard device constraints (p={chosen.probability:.3f})."
        )

    # Summarize cryptographic trade-offs
    assumption = chosen.quantum_assumption
    if assumption == "hybrid":
        notes.append(
            "Trade-off: Hybrid X25519+ML-KEM-768 hedges classical and lattice assumptions "
            "with modest key/ciphertext expansion."
        )
    elif assumption == "hash":
        notes.append(
            "Trade-off: Stateless hash-based SLH-DSA minimizes RAM footprint and relies solely "
            "on hash security, at the cost of larger signatures and/or slower signing."
        )
    elif bool(device.get("long_term_trust_required")):
        notes.append(
            "Trade-off: Selected lattice scheme meets strict latency/bandwidth/RAM ceilings "
            "where heavier hash-based or hybrid alternatives exceeded device limits."
        )
    else:
        notes.append(
            f"Trade-off: Lattice-based scheme achieves compact payload ({chosen.tx_bytes} B) "
            f"and low latency ({chosen.total_latency_ms:.2f} ms) within {chosen.ram_kb:.1f} KB RAM."
        )

    return " ".join(notes)


def validate_and_filter(
    device_profile: dict[str, Any],
    class_probabilities: dict[str, float],
) -> ConstraintValidationResult:
    """Enforce hard device constraints on classifier probabilities and select best feasible PQC."""
    if not class_probabilities:
        raise ValueError("class_probabilities must not be empty.")

    op_type = str(device_profile["operation_type"])
    expected_algo_type = "KEM" if op_type == "key_exchange" else "SIG"
    valid_pool = get_algorithms_by_type(expected_algo_type)
    if not valid_pool:
        raise ValueError(f"Unsupported operation_type: {op_type}")

    # Identify unconstrained top model prediction across all known classes
    original_prediction = max(
        class_probabilities.items(),
        key=lambda item: (item[1], item[0]),
    )[0]

    checks: dict[str, CandidateCheck] = {}
    rejected: dict[str, list[str]] = {}

    for name, prob in class_probabilities.items():
        spec = PQC_CATALOG.get(name)
        if spec is None:
            continue
        if spec["type"] != expected_algo_type:
            rejected[name] = [
                f"Algorithm type '{spec['type']}' incompatible with operation '{op_type}'"
            ]
            continue
        ev = evaluate_algorithm_for_device(name, spec, device_profile, probability=prob)
        checks[name] = ev
        if not ev.feasible:
            rejected[name] = list(ev.violations)

    # Also evaluate any catalog algorithms of the right type missing from class_probabilities
    for name, spec in valid_pool.items():
        if name not in checks:
            ev = evaluate_algorithm_for_device(name, spec, device_profile, probability=0.0)
            checks[name] = ev
            if not ev.feasible:
                rejected[name] = list(ev.violations)

    feasible_list = sorted(
        (ev for ev in checks.values() if ev.feasible),
        key=lambda ev: (-ev.probability, ev.total_latency_ms, ev.name),
    )

    if feasible_list:
        chosen = feasible_list[0]
        strictly_feasible = True
    else:
        # Prioritize candidates meeting RAM, security, and payload ceilings first
        hard_ok = [ev for ev in checks.values() if ev.hard_resource_feasible]
        pool_for_fallback = hard_ok if hard_ok else list(checks.values())
        chosen = min(
            pool_for_fallback,
            key=lambda ev: (ev.violation_score, -ev.probability, ev.total_latency_ms, ev.name),
        )
        strictly_feasible = False

    fallback_triggered = chosen.name != original_prediction
    original_check = checks.get(original_prediction)
    explanation = _build_tradeoff_explanation(
        chosen=chosen,
        original=original_check,
        original_name=original_prediction,
        fallback_triggered=fallback_triggered,
        strictly_feasible=strictly_feasible,
        device=device_profile,
    )

    return ConstraintValidationResult(
        recommended_algorithm=chosen.name,
        original_prediction=original_prediction,
        fallback_triggered=fallback_triggered,
        feasible=strictly_feasible,
        feasible_candidates=[ev.name for ev in feasible_list],
        rejected_candidates=rejected,
        tradeoff_explanation=explanation,
        estimated_metrics={
            "compute_ms": chosen.compute_ms,
            "tx_ms": chosen.tx_ms,
            "tx_bytes": chosen.tx_bytes,
            "total_latency_ms": chosen.total_latency_ms,
            "ram_kb": chosen.ram_kb,
            "energy_mj": chosen.energy_mj,
            "nist_security_level": chosen.nist_security_level,
            "quantum_assumption": chosen.quantum_assumption,
        },
    )
