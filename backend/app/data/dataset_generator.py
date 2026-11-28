"""Synthetic device profile generator and deterministic Pareto/TOPSIS PQC labeler.

Generates 5,000 realistic device profiles spanning IoT microcontrollers, edge gateways,
mobile devices, and cloud servers, and assigns ground-truth optimal NIST PQC algorithms
using a deterministic multi-objective Pareto front + TOPSIS constraint solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from backend.app.data.pqc_catalog import get_algorithms_by_type

OperationType = Literal["key_exchange", "digital_signature"]
DeviceTier = Literal["iot_mcu", "edge_gateway", "mobile", "cloud_server"]

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "pqc_training_data.csv"

FEATURE_COLUMNS = [
    "cpu_mhz",
    "ram_kb",
    "security_level_req",
    "max_latency_ms",
    "energy_budget_mj",
    "bandwidth_kbps",
    "operation_type",
    "long_term_trust_required",
]

TIER_WEIGHTS: dict[DeviceTier, float] = {
    "iot_mcu": 0.30,
    "edge_gateway": 0.25,
    "mobile": 0.25,
    "cloud_server": 0.20,
}


@dataclass(frozen=True)
class CandidateEvaluation:
    """Evaluated physical metrics and feasibility for one PQC algorithm on a device."""

    name: str
    feasible: bool
    violation_score: float
    total_latency_ms: float
    tx_bytes: float
    ram_kb: float
    energy_mj: float
    trust_score: float
    security_overshoot: float


def _evaluate_candidate(
    name: str,
    spec: dict[str, Any],
    profile: dict[str, Any],
) -> CandidateEvaluation:
    """Compute device-specific latency, transmission cost, energy, and feasibility."""
    cpu_mhz = float(profile["cpu_mhz"])
    ram_limit = float(profile["ram_kb"])
    sec_req = int(profile["security_level_req"])
    max_latency_ms = float(profile["max_latency_ms"])
    energy_budget_mj = float(profile["energy_budget_mj"])
    bandwidth_kbps = float(profile["bandwidth_kbps"])
    long_term_trust = bool(profile["long_term_trust_required"])

    op_cycles_k = float(spec["encap_or_sign_cycles_k"]) + float(spec["decap_or_verify_cycles_k"])
    # cycles_k * 1e3 / (cpu_mhz * 1e6) * 1e3 ms = cycles_k / cpu_mhz
    compute_ms = op_cycles_k / max(cpu_mhz, 1e-6)
    tx_bytes = float(spec["public_key_bytes"]) + float(spec["ciphertext_or_sig_bytes"])
    # (bytes * 8 bits) / (kbps * 1e3 bits/s) * 1e3 ms/s = (bytes * 8) / kbps
    tx_ms = (tx_bytes * 8.0) / max(bandwidth_kbps, 1e-6)
    total_latency_ms = compute_ms + tx_ms

    # Base cryptographic energy plus minor radio/NIC transmission overhead
    energy_mj = float(spec["energy_mj_estimate"]) * (1.0 + 0.02 * (tx_bytes / 1024.0))
    algo_ram_kb = float(spec["ram_kb"])
    algo_sec = int(spec["nist_security_level"])

    sec_viol = max(0.0, float(sec_req - algo_sec)) * 10.0
    ram_viol = max(0.0, (algo_ram_kb - ram_limit) / max(ram_limit, 1.0))
    lat_viol = max(0.0, (total_latency_ms - max_latency_ms) / max(max_latency_ms, 1e-6))
    eng_viol = max(0.0, (energy_mj - energy_budget_mj) / max(energy_budget_mj, 1e-6))

    violation_score = sec_viol + ram_viol + lat_viol + eng_viol
    feasible = (
        algo_sec >= sec_req
        and algo_ram_kb <= ram_limit
        and total_latency_ms <= max_latency_ms
        and energy_mj <= energy_budget_mj
    )

    assumption = str(spec["quantum_assumption"])
    if long_term_trust:
        trust_map = {"hash": 1.0, "hybrid": 0.95, "lattice": 0.40}
        trust_score = trust_map.get(assumption, 0.40)
    else:
        # When long-term trust hedging is not mandated, avoid unnecessary overhead
        trust_score = 1.0 if assumption == "lattice" else 0.78

    security_overshoot = float(max(0, algo_sec - sec_req))

    return CandidateEvaluation(
        name=name,
        feasible=feasible,
        violation_score=violation_score,
        total_latency_ms=total_latency_ms,
        tx_bytes=tx_bytes,
        ram_kb=algo_ram_kb,
        energy_mj=energy_mj,
        trust_score=trust_score,
        security_overshoot=security_overshoot,
    )


def _pareto_filter(
    candidates: list[CandidateEvaluation],
    long_term_trust: bool,
) -> list[CandidateEvaluation]:
    """Filter candidates down to the non-dominated Pareto front."""
    if len(candidates) <= 1:
        return candidates

    def dominates(a: CandidateEvaluation, b: CandidateEvaluation) -> bool:
        # Minimize costs; maximize trust_score (negative cost)
        a_vec = (
            a.total_latency_ms,
            a.tx_bytes,
            a.ram_kb,
            a.energy_mj,
            -a.trust_score if long_term_trust else a.security_overshoot,
        )
        b_vec = (
            b.total_latency_ms,
            b.tx_bytes,
            b.ram_kb,
            b.energy_mj,
            -b.trust_score if long_term_trust else b.security_overshoot,
        )
        return all(x <= y for x, y in zip(a_vec, b_vec)) and any(
            x < y for x, y in zip(a_vec, b_vec)
        )

    front: list[CandidateEvaluation] = []
    for cand in candidates:
        if not any(dominates(other, cand) for other in candidates if other.name != cand.name):
            front.append(cand)
    return front


def _topsis_select(
    front: list[CandidateEvaluation],
    profile: dict[str, Any],
) -> str:
    """Rank Pareto-front candidates using weighted TOPSIS closeness coefficient."""
    if len(front) == 1:
        return front[0].name

    long_term_trust = bool(profile["long_term_trust_required"])
    max_lat = float(profile["max_latency_ms"])
    ram_lim = float(profile["ram_kb"])
    eng_lim = float(profile["energy_budget_mj"])
    bw_kbps = float(profile["bandwidth_kbps"])

    # Criteria matrix: [latency (min), tx_bytes (min), ram_kb (min), energy_mj (min), trust_score (max)]
    matrix = np.array(
        [
            [c.total_latency_ms, c.tx_bytes, c.ram_kb, c.energy_mj, c.trust_score]
            for c in front
        ],
        dtype=np.float64,
    )

    # Adaptive weights reflecting constraint tightness + trust preference
    w_lat = 0.28 + (0.12 if max_lat <= 25.0 else 0.0)
    w_bw = 0.22 + (0.14 if bw_kbps <= 500.0 else 0.0)
    w_ram = 0.16 + (0.12 if ram_lim <= 64.0 else 0.0)
    w_eng = 0.18 + (0.12 if eng_lim <= 15.0 else 0.0)
    w_trust = 0.65 if long_term_trust else 0.10

    weights = np.array([w_lat, w_bw, w_ram, w_eng, w_trust], dtype=np.float64)
    weights /= weights.sum()

    # Vector normalization (guard zero-norm columns)
    norms = np.linalg.norm(matrix, axis=0)
    norms = np.where(norms == 0.0, 1.0, norms)
    weighted = (matrix / norms) * weights

    # First 4 criteria are costs (min), 5th criterion (trust_score) is benefit (max)
    is_benefit = np.array([False, False, False, False, True])
    ideal_best = np.where(is_benefit, weighted.max(axis=0), weighted.min(axis=0))
    ideal_worst = np.where(is_benefit, weighted.min(axis=0), weighted.max(axis=0))

    d_best = np.linalg.norm(weighted - ideal_best, axis=1)
    d_worst = np.linalg.norm(weighted - ideal_worst, axis=1)
    denom = d_best + d_worst
    closeness = np.where(denom == 0.0, 1.0, d_worst / denom)

    # Deterministic tie-breaking by descending closeness, then ascending name
    ranked = sorted(
        zip(front, closeness),
        key=lambda item: (-float(item[1]), item[0].name),
    )
    return ranked[0][0].name


def solve_optimal_pqc(profile: dict[str, Any]) -> str:
    """Deterministically select the optimal PQC algorithm for a device profile."""
    op_type = str(profile["operation_type"])
    algo_type = "KEM" if op_type == "key_exchange" else "SIG"
    pool = get_algorithms_by_type(algo_type)
    if not pool:
        raise ValueError(f"Unsupported operation_type: {op_type}")

    evaluations = [_evaluate_candidate(name, spec, profile) for name, spec in pool.items()]
    feasible = [ev for ev in evaluations if ev.feasible]

    if not feasible:
        # Minimum constraint-violation fallback if no algorithm satisfies all bounds
        return min(evaluations, key=lambda ev: (ev.violation_score, ev.total_latency_ms, ev.name)).name

    front = _pareto_filter(feasible, bool(profile["long_term_trust_required"]))
    return _topsis_select(front, profile)


def _sample_device_profile(rng: np.random.Generator, tier: DeviceTier) -> dict[str, Any]:
    """Sample a single realistic device profile conditioned on hardware tier."""
    op_type: OperationType = (
        "key_exchange" if rng.random() < 0.50 else "digital_signature"
    )

    if tier == "iot_mcu":
        cpu_mhz = float(rng.uniform(24.0, 168.0))
        ram_kb = float(rng.choice([12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 128.0, 256.0], p=[0.08, 0.20, 0.14, 0.14, 0.12, 0.12, 0.10, 0.10]))
        sec_req = int(rng.choice([1, 2, 3, 4, 5], p=[0.54, 0.16, 0.17, 0.05, 0.08]))
        # Include firmware-verification / LPWAN archival IoT nodes with tolerant latency/energy
        if rng.random() < 0.28:
            max_latency_ms = float(rng.uniform(5000.0, 45000.0))
            energy_budget_mj = float(rng.uniform(140.0, 650.0))
            bandwidth_kbps = float(rng.uniform(8.0, 120.0))
            long_term_trust = bool(rng.random() < 0.80)
        else:
            max_latency_ms = float(rng.uniform(12.0, 450.0))
            energy_budget_mj = float(rng.uniform(0.6, 35.0))
            bandwidth_kbps = float(rng.uniform(20.0, 1000.0))
            long_term_trust = bool(rng.random() < 0.35)

    elif tier == "edge_gateway":
        cpu_mhz = float(rng.uniform(400.0, 1600.0))
        ram_kb = float(rng.uniform(256.0, 65536.0))
        sec_req = int(rng.choice([1, 2, 3, 4, 5], p=[0.20, 0.18, 0.36, 0.10, 0.16]))
        if rng.random() < 0.22:
            max_latency_ms = float(rng.uniform(800.0, 5000.0))
            energy_budget_mj = float(rng.uniform(120.0, 550.0))
            bandwidth_kbps = float(rng.uniform(50.0, 600.0))
            long_term_trust = bool(rng.random() < 0.70)
        else:
            max_latency_ms = float(rng.uniform(5.0, 250.0))
            energy_budget_mj = float(rng.uniform(4.0, 180.0))
            bandwidth_kbps = float(rng.uniform(500.0, 50000.0))
            long_term_trust = bool(rng.random() < 0.45)

    elif tier == "mobile":
        cpu_mhz = float(rng.uniform(1500.0, 3200.0))
        ram_kb = float(rng.uniform(16384.0, 262144.0))
        sec_req = int(rng.choice([1, 2, 3, 4, 5], p=[0.15, 0.15, 0.44, 0.10, 0.16]))
        max_latency_ms = float(rng.uniform(3.0, 120.0))
        if rng.random() < 0.18:
            max_latency_ms = float(rng.uniform(250.0, 2000.0))
            energy_budget_mj = float(rng.uniform(50.0, 450.0))
        else:
            energy_budget_mj = float(rng.uniform(2.5, 90.0))
        bandwidth_kbps = float(rng.uniform(2000.0, 150000.0))
        long_term_trust = bool(rng.random() < 0.45)

    else:  # cloud_server
        cpu_mhz = float(rng.uniform(2400.0, 4500.0))
        ram_kb = float(rng.uniform(131072.0, 1048576.0))
        sec_req = int(rng.choice([1, 2, 3, 4, 5], p=[0.10, 0.10, 0.40, 0.12, 0.28]))
        max_latency_ms = float(rng.uniform(2.0, 800.0))
        energy_budget_mj = float(rng.uniform(20.0, 1000.0))
        bandwidth_kbps = float(rng.uniform(50000.0, 1000000.0))
        long_term_trust = bool(rng.random() < 0.55)

    return {
        "cpu_mhz": round(cpu_mhz, 2),
        "ram_kb": round(ram_kb, 2),
        "security_level_req": sec_req,
        "max_latency_ms": round(max_latency_ms, 2),
        "energy_budget_mj": round(energy_budget_mj, 2),
        "bandwidth_kbps": round(bandwidth_kbps, 2),
        "operation_type": op_type,
        "long_term_trust_required": long_term_trust,
    }


def _has_feasible_candidate(profile: dict[str, Any]) -> bool:
    """Return True if at least one catalog algorithm satisfies all hard constraints."""
    algo_type = "KEM" if profile["operation_type"] == "key_exchange" else "SIG"
    pool = get_algorithms_by_type(algo_type)
    return any(_evaluate_candidate(name, spec, profile).feasible for name, spec in pool.items())


def generate_dataset(
    n_samples: int = 5000,
    seed: int = 42,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Generate `n_samples` device profiles, label optimal PQC algorithms, and save CSV."""
    rng = np.random.default_rng(seed)
    tiers = list(TIER_WEIGHTS.keys())
    probs = list(TIER_WEIGHTS.values())

    records: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = n_samples * 10

    while len(records) < n_samples and attempts < max_attempts:
        attempts += 1
        tier: DeviceTier = str(rng.choice(tiers, p=probs))  # type: ignore[assignment]
        profile = _sample_device_profile(rng, tier)
        if not _has_feasible_candidate(profile):
            continue
        profile["optimal_pqc_algorithm"] = solve_optimal_pqc(profile)
        records.append(profile)

    if len(records) < n_samples:
        raise RuntimeError(
            f"Generated only {len(records)} feasible profiles out of {n_samples} requested."
        )

    df = pd.DataFrame(records, columns=[*FEATURE_COLUMNS, "optimal_pqc_algorithm"])
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    generated_df = generate_dataset()
    print(f"Saved {len(generated_df)} samples to {DEFAULT_OUTPUT_PATH}")
    print("\nClass distribution:")
    print(generated_df["optimal_pqc_algorithm"].value_counts().to_string())
