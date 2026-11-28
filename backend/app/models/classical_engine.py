"""Classical ML PQC recommendation baseline using scikit-learn and XGBoost.

Trains an XGBoost classifier (and RandomForest comparison baseline) on the
synthetic device benchmark dataset using an 80/20 stratified split, wraps
predictions with hard-constraint validation, and persists model artifacts.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from backend.app.data.dataset_generator import DEFAULT_OUTPUT_PATH, FEATURE_COLUMNS
from backend.app.models.constraint_validator import (
    ConstraintValidationResult,
    validate_and_filter,
)

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = [
    "cpu_mhz",
    "ram_kb",
    "security_level_req",
    "max_latency_ms",
    "energy_budget_mj",
    "bandwidth_kbps",
]
CATEGORICAL_FEATURES = [
    "operation_type",
    "long_term_trust_required",
]

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def build_preprocessor() -> ColumnTransformer:
    """Create scikit-learn ColumnTransformer for device hardware & policy features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure deterministic column order and normalized dtypes for preprocessing."""
    prepared = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        prepared[col] = prepared[col].astype(float)
    prepared["operation_type"] = prepared["operation_type"].astype(str)
    prepared["long_term_trust_required"] = (
        prepared["long_term_trust_required"].astype(bool).astype(str)
    )
    return prepared


def _benchmark_inference_ms(pipeline: Pipeline, X_sample: pd.DataFrame) -> dict[str, float]:
    """Measure single-query and batch inference latency in milliseconds."""
    single_row = X_sample.iloc[[0]]
    # Warm up once to exclude first-call overhead
    _ = pipeline.predict_proba(single_row)

    n_runs = 25
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = pipeline.predict_proba(single_row)
    single_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    t1 = time.perf_counter()
    _ = pipeline.predict_proba(X_sample)
    batch_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "single_inference_ms": round(single_ms, 4),
        "batch_inference_ms": round(batch_ms, 4),
        "batch_size": float(len(X_sample)),
    }


def train_classical_models(
    dataset_path: Path | str = DEFAULT_OUTPUT_PATH,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train XGBoost and RandomForest baselines, evaluate metrics, and save artifacts."""
    df = pd.read_csv(dataset_path)
    X = _prepare_dataframe(df)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["optimal_pqc_algorithm"].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_state,
    )

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=220,
                    max_depth=6,
                    learning_rate=0.08,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=18,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    xgb_pipeline.fit(X_train, y_train)
    rf_pipeline.fit(X_train, y_train)

    metrics: dict[str, Any] = {
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "classes": list(label_encoder.classes_),
        "models": {},
    }

    for model_name, pipe in [("xgboost", xgb_pipeline), ("random_forest", rf_pipeline)]:
        y_pred = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        latency = _benchmark_inference_ms(pipe, X_test)
        metrics["models"][model_name] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            **latency,
        }
        logger.info(
            "%s -> accuracy=%.4f, macro_f1=%.4f, single_inference_ms=%.3f",
            model_name,
            acc,
            macro_f1,
            latency["single_inference_ms"],
        )

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(xgb_pipeline, out_dir / "xgb_pipeline.joblib")
    joblib.dump(rf_pipeline, out_dir / "rf_pipeline.joblib")
    joblib.dump(label_encoder, out_dir / "label_encoder.joblib")
    (out_dir / "classical_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    return metrics


class ClassicalPQCRecommender:
    """Inference wrapper combining trained classifier probabilities with hard constraints."""

    def __init__(
        self,
        artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
        model_name: str = "xgboost",
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.model_name = model_name
        artifact_file = (
            "xgb_pipeline.joblib" if model_name == "xgboost" else "rf_pipeline.joblib"
        )
        model_path = self.artifacts_dir / artifact_file
        encoder_path = self.artifacts_dir / "label_encoder.joblib"
        if not model_path.exists() or not encoder_path.exists():
            raise FileNotFoundError(
                f"Classical artifacts not found in {self.artifacts_dir}. "
                "Run train_classical_models() first."
            )
        self.pipeline: Pipeline = joblib.load(model_path)
        self.label_encoder: LabelEncoder = joblib.load(encoder_path)

    def predict_probabilities(self, device_profile: dict[str, Any]) -> dict[str, float]:
        """Return class probability mapping for a single device profile."""
        df = _prepare_dataframe(pd.DataFrame([device_profile]))
        probs = self.pipeline.predict_proba(df)[0]
        return {
            str(cls): float(prob)
            for cls, prob in zip(self.label_encoder.classes_, probs)
        }

    def recommend(self, device_profile: dict[str, Any]) -> dict[str, Any]:
        """Predict optimal PQC algorithm with hard-constraint validation and latency telemetry."""
        t0 = time.perf_counter()
        class_probs = self.predict_probabilities(device_profile)
        validation: ConstraintValidationResult = validate_and_filter(
            device_profile=device_profile,
            class_probabilities=class_probs,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        sorted_probs = dict(
            sorted(class_probs.items(), key=lambda item: (-item[1], item[0]))
        )
        return {
            "model_used": self.model_name,
            "inference_ms": round(inference_ms, 4),
            "class_probabilities": sorted_probs,
            **validation.to_dict(),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary = train_classical_models()
    print(json.dumps(summary, indent=2))
