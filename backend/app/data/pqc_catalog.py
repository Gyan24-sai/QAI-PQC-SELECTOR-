"""Structured catalog of finalized NIST Post-Quantum Cryptography standards.

Covers:
- FIPS 203 (ML-KEM-512, ML-KEM-768, ML-KEM-1024)
- RFC 10024 (X25519MLKEM768 hybrid key exchange)
- FIPS 204 (ML-DSA-44, ML-DSA-65, ML-DSA-87)
- FIPS 205 (SLH-DSA-SHA2-128s, SLH-DSA-SHA2-128f, SLH-DSA-SHA2-256s)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

AlgorithmType = Literal["KEM", "SIG"]
QuantumAssumption = Literal["lattice", "hash", "hybrid"]


@dataclass(frozen=True)
class PQCAlgorithmSpec:
    """Specification and resource benchmark metrics for a finalized PQC scheme."""

    name: str
    standard: str
    type: AlgorithmType
    nist_security_level: int
    public_key_bytes: int
    private_key_bytes: int
    ciphertext_or_sig_bytes: int
    keygen_cycles_k: float
    encap_or_sign_cycles_k: float
    decap_or_verify_cycles_k: float
    ram_kb: float
    energy_mj_estimate: float
    quantum_assumption: QuantumAssumption

    def to_dict(self) -> dict[str, str | int | float]:
        """Return metrics dictionary excluding redundant name/standard metadata."""
        data = asdict(self)
        data.pop("name", None)
        data.pop("standard", None)
        return data


PQC_SPECS: dict[str, PQCAlgorithmSpec] = {
    "ML-KEM-512": PQCAlgorithmSpec(
        name="ML-KEM-512",
        standard="FIPS 203",
        type="KEM",
        nist_security_level=1,
        public_key_bytes=800,
        private_key_bytes=1632,
        ciphertext_or_sig_bytes=768,
        keygen_cycles_k=450.0,
        encap_or_sign_cycles_k=550.0,
        decap_or_verify_cycles_k=580.0,
        ram_kb=7.5,
        energy_mj_estimate=0.45,
        quantum_assumption="lattice",
    ),
    "ML-KEM-768": PQCAlgorithmSpec(
        name="ML-KEM-768",
        standard="FIPS 203",
        type="KEM",
        nist_security_level=3,
        public_key_bytes=1184,
        private_key_bytes=2400,
        ciphertext_or_sig_bytes=1088,
        keygen_cycles_k=740.0,
        encap_or_sign_cycles_k=900.0,
        decap_or_verify_cycles_k=950.0,
        ram_kb=11.2,
        energy_mj_estimate=0.72,
        quantum_assumption="lattice",
    ),
    "ML-KEM-1024": PQCAlgorithmSpec(
        name="ML-KEM-1024",
        standard="FIPS 203",
        type="KEM",
        nist_security_level=5,
        public_key_bytes=1568,
        private_key_bytes=3168,
        ciphertext_or_sig_bytes=1568,
        keygen_cycles_k=1180.0,
        encap_or_sign_cycles_k=1400.0,
        decap_or_verify_cycles_k=1480.0,
        ram_kb=15.8,
        energy_mj_estimate=1.15,
        quantum_assumption="lattice",
    ),
    "X25519MLKEM768": PQCAlgorithmSpec(
        name="X25519MLKEM768",
        standard="RFC 10024",
        type="KEM",
        nist_security_level=3,
        public_key_bytes=1216,
        private_key_bytes=2432,
        ciphertext_or_sig_bytes=1120,
        keygen_cycles_k=1240.0,
        encap_or_sign_cycles_k=1400.0,
        decap_or_verify_cycles_k=1450.0,
        ram_kb=14.5,
        energy_mj_estimate=1.10,
        quantum_assumption="hybrid",
    ),
    "ML-DSA-44": PQCAlgorithmSpec(
        name="ML-DSA-44",
        standard="FIPS 204",
        type="SIG",
        nist_security_level=2,
        public_key_bytes=1312,
        private_key_bytes=2560,
        ciphertext_or_sig_bytes=2420,
        keygen_cycles_k=1550.0,
        encap_or_sign_cycles_k=4100.0,
        decap_or_verify_cycles_k=1600.0,
        ram_kb=38.0,
        energy_mj_estimate=2.10,
        quantum_assumption="lattice",
    ),
    "ML-DSA-65": PQCAlgorithmSpec(
        name="ML-DSA-65",
        standard="FIPS 204",
        type="SIG",
        nist_security_level=3,
        public_key_bytes=1952,
        private_key_bytes=4032,
        ciphertext_or_sig_bytes=3309,
        keygen_cycles_k=2800.0,
        encap_or_sign_cycles_k=6800.0,
        decap_or_verify_cycles_k=2850.0,
        ram_kb=62.0,
        energy_mj_estimate=3.60,
        quantum_assumption="lattice",
    ),
    "ML-DSA-87": PQCAlgorithmSpec(
        name="ML-DSA-87",
        standard="FIPS 204",
        type="SIG",
        nist_security_level=5,
        public_key_bytes=2592,
        private_key_bytes=4896,
        ciphertext_or_sig_bytes=4627,
        keygen_cycles_k=4800.0,
        encap_or_sign_cycles_k=9600.0,
        decap_or_verify_cycles_k=4900.0,
        ram_kb=96.0,
        energy_mj_estimate=5.40,
        quantum_assumption="lattice",
    ),
    "SLH-DSA-SHA2-128s": PQCAlgorithmSpec(
        name="SLH-DSA-SHA2-128s",
        standard="FIPS 205",
        type="SIG",
        nist_security_level=1,
        public_key_bytes=32,
        private_key_bytes=64,
        ciphertext_or_sig_bytes=7856,
        keygen_cycles_k=24000.0,
        encap_or_sign_cycles_k=420000.0,
        decap_or_verify_cycles_k=2200.0,
        ram_kb=16.0,
        energy_mj_estimate=95.0,
        quantum_assumption="hash",
    ),
    "SLH-DSA-SHA2-128f": PQCAlgorithmSpec(
        name="SLH-DSA-SHA2-128f",
        standard="FIPS 205",
        type="SIG",
        nist_security_level=1,
        public_key_bytes=32,
        private_key_bytes=64,
        ciphertext_or_sig_bytes=17088,
        keygen_cycles_k=400.0,
        encap_or_sign_cycles_k=18000.0,
        decap_or_verify_cycles_k=5500.0,
        ram_kb=18.0,
        energy_mj_estimate=6.80,
        quantum_assumption="hash",
    ),
    "SLH-DSA-SHA2-256s": PQCAlgorithmSpec(
        name="SLH-DSA-SHA2-256s",
        standard="FIPS 205",
        type="SIG",
        nist_security_level=5,
        public_key_bytes=64,
        private_key_bytes=128,
        ciphertext_or_sig_bytes=29792,
        keygen_cycles_k=65000.0,
        encap_or_sign_cycles_k=850000.0,
        decap_or_verify_cycles_k=4800.0,
        ram_kb=24.0,
        energy_mj_estimate=210.0,
        quantum_assumption="hash",
    ),
}

PQC_CATALOG: dict[str, dict[str, str | int | float]] = {
    name: spec.to_dict() for name, spec in PQC_SPECS.items()
}


def get_algorithms_by_type(algo_type: AlgorithmType | None = None) -> dict[str, dict[str, str | int | float]]:
    """Return catalog entries filtered by algorithm type ('KEM' or 'SIG')."""
    if algo_type is None:
        return dict(PQC_CATALOG)
    return {
        name: metrics
        for name, metrics in PQC_CATALOG.items()
        if metrics["type"] == algo_type
    }
