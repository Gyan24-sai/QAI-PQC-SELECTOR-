"""Unit tests for the NIST PQC catalog and generated training dataset."""

from __future__ import annotations

import pandas as pd

from backend.app.data.dataset_generator import (
    DEFAULT_OUTPUT_PATH,
    FEATURE_COLUMNS,
    solve_optimal_pqc,
)
from backend.app.data.pqc_catalog import PQC_CATALOG

EXPECTED_ALGORITHMS = {
    "ML-KEM-512",
    "ML-KEM-768",
    "ML-KEM-1024",
    "X25519MLKEM768",
    "ML-DSA-44",
    "ML-DSA-65",
    "ML-DSA-87",
    "SLH-DSA-SHA2-128s",
    "SLH-DSA-SHA2-128f",
    "SLH-DSA-SHA2-256s",
}

REQUIRED_FIELDS = {
    "type",
    "nist_security_level",
    "public_key_bytes",
    "private_key_bytes",
    "ciphertext_or_sig_bytes",
    "keygen_cycles_k",
    "encap_or_sign_cycles_k",
    "decap_or_verify_cycles_k",
    "ram_kb",
    "energy_mj_estimate",
    "quantum_assumption",
}


def test_pqc_catalog_completeness_and_schema() -> None:
    """Verify all 10 finalized NIST/RFC PQC schemes and required metric fields exist."""
    assert set(PQC_CATALOG.keys()) == EXPECTED_ALGORITHMS
    for name, spec in PQC_CATALOG.items():
        assert REQUIRED_FIELDS.issubset(spec.keys()), f"Missing fields for {name}"
        assert spec["type"] in {"KEM", "SIG"}
        assert spec["nist_security_level"] in {1, 2, 3, 5}
        assert spec["quantum_assumption"] in {"lattice", "hash", "hybrid"}
        assert spec["public_key_bytes"] > 0
        assert spec["private_key_bytes"] > 0
        assert spec["ciphertext_or_sig_bytes"] > 0
        assert spec["ram_kb"] > 0


def test_generated_dataset_shape_and_columns() -> None:
    """Verify pqc_training_data.csv exists with 5,000 clean rows and exact schema."""
    assert DEFAULT_OUTPUT_PATH.exists(), f"Missing dataset at {DEFAULT_OUTPUT_PATH}"
    df = pd.read_csv(DEFAULT_OUTPUT_PATH)

    assert len(df) == 5000
    assert list(df.columns) == [*FEATURE_COLUMNS, "optimal_pqc_algorithm"]
    assert not df.isna().any().any()
    assert set(df["operation_type"].unique()) == {"key_exchange", "digital_signature"}
    assert set(df["security_level_req"].unique()).issubset({1, 2, 3, 4, 5})


def test_dataset_constraints_and_class_distribution() -> None:
    """Verify label validity, constraint adherence, and healthy class distribution."""
    df = pd.read_csv(DEFAULT_OUTPUT_PATH)
    counts = df["optimal_pqc_algorithm"].value_counts()

    # Every catalog algorithm should be represented with non-trivial support
    assert set(counts.index) == EXPECTED_ALGORITHMS
    assert (counts >= 25).all(), f"Underrepresented classes found:\n{counts}"

    # Verify operation_type matches algorithm type and hard RAM/security constraints hold
    for row in df.to_dict(orient="records"):
        label = row["optimal_pqc_algorithm"]
        spec = PQC_CATALOG[label]
        expected_type = "KEM" if row["operation_type"] == "key_exchange" else "SIG"
        assert spec["type"] == expected_type
        assert spec["nist_security_level"] >= row["security_level_req"]
        assert spec["ram_kb"] <= row["ram_kb"]

    # Spot-check deterministic solver consistency
    for row in df.head(50).to_dict(orient="records"):
        assert solve_optimal_pqc(row) == row["optimal_pqc_algorithm"]
