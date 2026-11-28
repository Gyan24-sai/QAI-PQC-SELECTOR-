"""Training and benchmarking script for the 50-qubit Hybrid Quantum-Classical PQC model.

Trains `HybridQMLClassifier` (n_qubits=50, reps=2) on a stratified balanced subset
of `pqc_training_data.csv` using two-stage training:
1. Joint SPSA quantum-classical optimization of the encoder, 50-qubit ansatz, and linear head.
2. Exact AdamW calibration of the classical linear head over extracted 50-qubit Pauli-Z features.

Saves weights to `/backend/app/models/artifacts/hybrid_qml.pt` and writes `model_benchmark.json`.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.app.data.dataset_generator import DEFAULT_OUTPUT_PATH
from backend.app.models.classical_engine import (
    DEFAULT_ARTIFACTS_DIR,
    _prepare_dataframe,
    build_preprocessor,
    train_classical_models,
)
from backend.app.quantum.hybrid_qml import DEFAULT_QUBITS, HybridQMLClassifier

logger = logging.getLogger(__name__)


def _select_balanced_subset(
    X: np.ndarray,
    y: np.ndarray,
    subset_size: int = 800,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Select a stratified balanced subset capped per majority class for local convergence."""
    if len(y) <= subset_size:
        return X, y

    rng = np.random.default_rng(random_state)
    classes = np.unique(y)
    per_class_cap = max(36, subset_size // len(classes))

    chosen_idx: list[int] = []
    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        if len(cls_indices) <= per_class_cap:
            chosen_idx.extend(cls_indices.tolist())
        else:
            picked = rng.choice(cls_indices, size=per_class_cap, replace=False)
            chosen_idx.extend(picked.tolist())

    chosen_set = set(chosen_idx)
    if len(chosen_idx) < subset_size:
        remaining = np.array([i for i in range(len(y)) if i not in chosen_set])
        needed = min(subset_size - len(chosen_idx), len(remaining))
        if needed > 0:
            splitter = StratifiedShuffleSplit(
                n_splits=1, train_size=needed, random_state=random_state
            )
            try:
                add_idx, _ = next(splitter.split(remaining, y[remaining]))
                chosen_idx.extend(remaining[add_idx].tolist())
            except ValueError:
                add_idx = rng.choice(remaining, size=needed, replace=False)
                chosen_idx.extend(add_idx.tolist())

    idx_arr = np.array(sorted(chosen_idx))
    return X[idx_arr], y[idx_arr]


def train_hybrid_qml(
    dataset_path: Path | str = DEFAULT_OUTPUT_PATH,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    subset_size: int = 600,
    joint_subset_size: int = 192,
    epochs: int = 3,
    batch_size: int = 64,
    learning_rate: float = 0.025,
    n_qubits: int = DEFAULT_QUBITS,
    reps: int = 2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train 50-qubit Hybrid QML, save checkpoint, and write model_benchmark.json."""
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    classical_metrics_path = art_dir / "classical_metrics.json"
    if not classical_metrics_path.exists() or not (art_dir / "label_encoder.joblib").exists():
        classical_summary = train_classical_models(
            dataset_path=dataset_path, artifacts_dir=art_dir, random_state=random_state
        )
    else:
        classical_summary = json.loads(classical_metrics_path.read_text(encoding="utf-8"))

    label_encoder: LabelEncoder = joblib.load(art_dir / "label_encoder.joblib")

    df = pd.read_csv(dataset_path)
    X_df = _prepare_dataframe(df)
    y_all = label_encoder.transform(df["optimal_pqc_algorithm"].astype(str))

    X_train_df, X_test_df, y_train_all, y_test = train_test_split(
        X_df,
        y_all,
        test_size=0.20,
        stratify=y_all,
        random_state=random_state,
    )

    preprocessor = build_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_test_scaled = preprocessor.transform(X_test_df).astype(np.float32)
    joblib.dump(preprocessor, art_dir / "qml_preprocessor.joblib")

    X_sub, y_sub = _select_balanced_subset(
        X_train_scaled, y_train_all, subset_size=subset_size, random_state=random_state
    )
    X_joint, y_joint = _select_balanced_subset(
        X_sub, y_sub, subset_size=joint_subset_size, random_state=random_state
    )

    class_counts = np.bincount(y_sub, minlength=len(label_encoder.classes_)).astype(np.float32)
    class_weights = np.where(class_counts > 0, 1.0 / np.sqrt(class_counts), 0.0)
    class_weights = class_weights / np.mean(class_weights[class_weights > 0])
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32)

    model = HybridQMLClassifier(
        input_dim=int(X_train_scaled.shape[1]),
        num_classes=len(label_encoder.classes_),
        n_qubits=n_qubits,
        reps=reps,
        backend_mode="aer",
    )

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    joint_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_joint, dtype=torch.float32),
            torch.tensor(y_joint, dtype=torch.long),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    history: list[dict[str, float]] = []
    train_start = time.perf_counter()

    # Stage 1: End-to-end joint optimization (encoder + 50-qubit PQC + head)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in joint_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            total_loss += float(loss.item()) * len(yb)
            preds = logits.argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += len(yb)

        epoch_loss = total_loss / max(total, 1)
        epoch_acc = correct / max(total, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(epoch_loss, 4),
                "train_accuracy": round(epoch_acc, 4),
            }
        )
        logger.info(
            "Joint Epoch %02d/%02d - loss: %.4f - train_acc: %.4f",
            epoch,
            epochs,
            epoch_loss,
            epoch_acc,
        )

    # Stage 2: Extract 50-qubit Pauli-Z features for balanced subset and calibrate linear head
    model.eval()
    with torch.no_grad():
        q_chunks: list[torch.Tensor] = []
        x_sub_tensor = torch.tensor(X_sub, dtype=torch.float32)
        for start in range(0, len(X_sub), batch_size):
            q_chunks.append(model.quantum_features(x_sub_tensor[start : start + batch_size]))
        q_train_feats = torch.cat(q_chunks, dim=0)

    y_sub_tensor = torch.tensor(y_sub, dtype=torch.long)
    head_opt = torch.optim.AdamW(model.classifier.parameters(), lr=0.08, weight_decay=1e-4)
    for step in range(1, 161):
        head_opt.zero_grad()
        logits = model.classifier(q_train_feats)
        loss = criterion(logits, y_sub_tensor)
        loss.backward()
        head_opt.step()
        if step in (40, 80, 120, 160):
            acc = float((logits.argmax(dim=1) == y_sub_tensor).float().mean().item())
            history.append(
                {
                    "epoch": epochs + (step // 40),
                    "train_loss": round(float(loss.item()), 4),
                    "train_accuracy": round(acc, 4),
                }
            )
            logger.info(
                "Head Calibration step %03d/160 - loss: %.4f - train_acc: %.4f",
                step,
                float(loss.item()),
                acc,
            )

    train_duration_s = time.perf_counter() - train_start

    checkpoint_path = art_dir / "hybrid_qml.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {
                "input_dim": int(X_train_scaled.shape[1]),
                "num_classes": len(label_encoder.classes_),
                "n_qubits": n_qubits,
                "reps": reps,
            },
            "classes": list(label_encoder.classes_),
            "history": history,
        },
        checkpoint_path,
    )

    # Evaluate on held-out 1,000-sample test split
    model.eval()
    with torch.no_grad():
        x_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
        t_single0 = time.perf_counter()
        _ = model.predict_proba(x_test_tensor[:1])
        single_ms = (time.perf_counter() - t_single0) * 1000.0

        t_batch0 = time.perf_counter()
        prob_chunks: list[np.ndarray] = []
        for start in range(0, len(X_test_scaled), batch_size):
            prob_chunks.append(
                model.predict_proba(x_test_tensor[start : start + batch_size]).cpu().numpy()
            )
        test_probs = np.concatenate(prob_chunks, axis=0)
        batch_ms = (time.perf_counter() - t_batch0) * 1000.0

    y_pred_qml = np.argmax(test_probs, axis=1)
    qml_acc = float(accuracy_score(y_test, y_pred_qml))
    qml_macro_f1 = float(f1_score(y_test, y_pred_qml, average="macro"))
    qml_weighted_f1 = float(f1_score(y_test, y_pred_qml, average="weighted"))

    xgb_metrics = classical_summary["models"]["xgboost"]
    benchmark = {
        "evaluation_split": {
            "test_samples": len(y_test),
            "qml_train_subset_samples": len(y_sub),
            "classical_train_samples": int(classical_summary["train_samples"]),
        },
        "classical_xgboost": {
            "accuracy": xgb_metrics["accuracy"],
            "macro_f1": xgb_metrics["macro_f1"],
            "single_inference_ms": xgb_metrics["single_inference_ms"],
        },
        "hybrid_qml": {
            "n_qubits": n_qubits,
            "reps": reps,
            "epochs": len(history),
            "training_seconds": round(train_duration_s, 2),
            "initial_loss": history[0]["train_loss"],
            "final_loss": history[-1]["train_loss"],
            "accuracy": round(qml_acc, 4),
            "macro_f1": round(qml_macro_f1, 4),
            "weighted_f1": round(qml_weighted_f1, 4),
            "single_inference_ms": round(single_ms, 4),
            "batch_inference_ms": round(batch_ms, 4),
        },
        "training_history": history,
    }

    (art_dir / "model_benchmark.json").write_text(
        json.dumps(benchmark, indent=2), encoding="utf-8"
    )
    return benchmark


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = train_hybrid_qml()
    print(json.dumps(result, indent=2))
