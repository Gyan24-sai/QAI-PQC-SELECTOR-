"""Hybrid Quantum-Classical ML model for PQC algorithm selection (PyTorch + Qiskit v2).

Architecture:
1. Classical dimensionality-compression encoder: maps scaled device constraints to
   `n_qubits` (default: 50) rotation angles bounded strictly to [0, 2*pi].
2. Parameterized Quantum Circuit (PQC): `zz_feature_map` (reps=2, linear
   entanglement) followed by `real_amplitudes` ansatz (reps=2, linear entanglement),
   transpiled via `generate_preset_pass_manager` for ISA compliance.
3. Quantum expectation layer: executes on Qiskit v2 V2 Primitives (`EstimatorV2`
   backed by `AerSimulator` using `matrix_product_state` for >20 qubits or
   `statevector` for <=20 qubits, or `StatevectorEstimator`) to extract per-qubit
   Pauli-Z expectation values with batched autograd support.
4. Classical linear classification head: maps quantum expectation features to
   class logits over finalized NIST PQC algorithms.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import torch
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from torch import nn

from backend.app.models.classical_engine import (
    DEFAULT_ARTIFACTS_DIR,
    _prepare_dataframe,
)
from backend.app.models.constraint_validator import validate_and_filter

DEFAULT_QML_CHECKPOINT = DEFAULT_ARTIFACTS_DIR / "hybrid_qml.pt"
DEFAULT_QUBITS = 50


def build_pqc_quantum_circuit(
    n_qubits: int = DEFAULT_QUBITS,
    reps: int = 2,
    backend_mode: Literal["aer", "statevector"] = "aer",
) -> dict[str, Any]:
    """Construct and ISA-transpile the ZZFeatureMap + RealAmplitudes circuit."""
    feature_map = zz_feature_map(
        feature_dimension=n_qubits,
        reps=reps,
        entanglement="linear",
    )
    ansatz = real_amplitudes(
        num_qubits=n_qubits,
        reps=reps,
        entanglement="linear",
    )
    combined = feature_map.compose(ansatz)

    if backend_mode == "aer":
        aer_method = "matrix_product_state" if n_qubits > 20 else "statevector"
        backend = AerSimulator(method=aer_method)
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
        estimator: Any = AerEstimator(options={"backend_options": {"method": aer_method}})
        sim_backend_name = f"aer_simulator_{'mps' if aer_method == 'matrix_product_state' else 'statevector'}"
    else:
        pm = generate_preset_pass_manager(
            optimization_level=1,
            basis_gates=["cx", "rz", "sx", "x"],
        )
        estimator = StatevectorEstimator()
        sim_backend_name = "statevector_estimator"

    isa_circuit = pm.run(combined)

    ordered_params = list(feature_map.parameters) + list(ansatz.parameters)
    param_to_idx = {p: i for i, p in enumerate(isa_circuit.parameters)}
    gather_order = [param_to_idx[p] for p in ordered_params]

    observables = [
        [
            SparsePauliOp.from_list([("I" * (n_qubits - 1 - q) + "Z" + "I" * q, 1.0)]).apply_layout(
                isa_circuit.layout
            )
        ]
        for q in range(n_qubits)
    ]

    return {
        "raw_circuit": combined,
        "isa_circuit": isa_circuit,
        "observables": observables,
        "estimator": estimator,
        "sim_backend_name": sim_backend_name,
        "n_qubits": n_qubits,
        "n_feature_params": len(feature_map.parameters),
        "n_ansatz_params": len(ansatz.parameters),
        "ordered_params": ordered_params,
        "gather_order": gather_order,
    }


class _QuantumExpectationFunction(torch.autograd.Function):
    """Autograd bridge evaluating batched Qiskit EstimatorV2 expectations and gradients."""

    @staticmethod
    def _run_batch(
        quantum_ctx: dict[str, Any],
        angles_np: np.ndarray,
        weights_np: np.ndarray,
    ) -> np.ndarray:
        """Run batched parameter matrix through Qiskit v2 EstimatorV2."""
        batch_size = angles_np.shape[0]
        tiled_weights = np.broadcast_to(weights_np[None, :], (batch_size, len(weights_np)))
        logical_params = np.concatenate([angles_np, tiled_weights], axis=1)

        gather_order = quantum_ctx["gather_order"]
        inv_order = np.argsort(gather_order)
        isa_params = logical_params[:, inv_order]

        pub = (quantum_ctx["isa_circuit"], quantum_ctx["observables"], isa_params)
        result = quantum_ctx["estimator"].run([pub]).result()[0]
        evs = np.asarray(result.data.evs, dtype=np.float32)
        if evs.ndim == 1:
            evs = evs[:, None]
        return evs.T

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        angles: torch.Tensor,
        weights: torch.Tensor,
        quantum_ctx: dict[str, Any],
    ) -> torch.Tensor:
        angles_np = angles.detach().cpu().numpy().astype(np.float64)
        weights_np = weights.detach().cpu().numpy().astype(np.float64)
        ctx.save_for_backward(angles.detach(), weights.detach())
        ctx.quantum_ctx = quantum_ctx
        evs = _QuantumExpectationFunction._run_batch(quantum_ctx, angles_np, weights_np)
        return torch.from_numpy(evs).to(device=angles.device, dtype=angles.dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        angles, weights = ctx.saved_tensors
        quantum_ctx = ctx.quantum_ctx

        angles_np = angles.cpu().numpy().astype(np.float64)
        weights_np = weights.cpu().numpy().astype(np.float64)
        grad_out_np = grad_output.detach().cpu().numpy().astype(np.float64)

        batch_size, n_angles = angles_np.shape
        n_weights = weights_np.shape[0]
        total_params = n_angles + n_weights

        tiled_weights = np.broadcast_to(weights_np[None, :], (batch_size, n_weights))
        base = np.concatenate([angles_np, tiled_weights], axis=1)

        gather_order = quantum_ctx["gather_order"]
        inv_order = np.argsort(gather_order)

        # Exact parameter-shift / finite-difference for <=40 params; SPSA for 50-qubit scale
        if total_params <= 40:
            eps = 1e-3
            shift_w = math.pi / 2.0
            shifts = np.zeros((2 * total_params, batch_size, total_params), dtype=np.float64)
            shifts[:] = base[None, :, :]

            for i in range(n_angles):
                shifts[2 * i, :, i] += eps
                shifts[2 * i + 1, :, i] -= eps
            for j in range(n_weights):
                idx = n_angles + j
                shifts[2 * idx, :, idx] += shift_w
                shifts[2 * idx + 1, :, idx] -= shift_w

            flat_params = shifts.reshape(-1, total_params)
            isa_params = flat_params[:, inv_order]

            pub = (quantum_ctx["isa_circuit"], quantum_ctx["observables"], isa_params)
            result = quantum_ctx["estimator"].run([pub]).result()[0]
            evs = np.asarray(result.data.evs, dtype=np.float64)
            if evs.ndim == 1:
                evs = evs[:, None]
            evs = evs.T.reshape(2 * total_params, batch_size, -1)

            grad_angles_np = np.zeros_like(angles_np)
            for i in range(n_angles):
                d_ev = (evs[2 * i] - evs[2 * i + 1]) / (2.0 * eps)
                grad_angles_np[:, i] = np.sum(d_ev * grad_out_np, axis=1)

            grad_weights_np = np.zeros_like(weights_np)
            for j in range(n_weights):
                idx = n_angles + j
                d_ev = 0.5 * (evs[2 * idx] - evs[2 * idx + 1])
                grad_weights_np[j] = np.sum(d_ev * grad_out_np)
        else:
            # Antithetic Rademacher SPSA perturbation keeps 50-qubit training tractable
            eps = 0.05
            delta_a = np.random.choice([-1.0, 1.0], size=(batch_size, n_angles))
            delta_w = np.random.choice([-1.0, 1.0], size=(1, n_weights))
            delta_full = np.concatenate(
                [delta_a, np.broadcast_to(delta_w, (batch_size, n_weights))], axis=1
            )
            params_plus = base + eps * delta_full
            params_minus = base - eps * delta_full
            flat_params = np.concatenate([params_plus, params_minus], axis=0)
            isa_params = flat_params[:, inv_order]

            pub = (quantum_ctx["isa_circuit"], quantum_ctx["observables"], isa_params)
            result = quantum_ctx["estimator"].run([pub]).result()[0]
            evs = np.asarray(result.data.evs, dtype=np.float64)
            if evs.ndim == 1:
                evs = evs[:, None]
            evs = evs.T.reshape(2, batch_size, -1)

            diff_proj = np.sum(((evs[0] - evs[1]) / (2.0 * eps)) * grad_out_np, axis=1)
            grad_angles_np = diff_proj[:, None] * delta_a
            grad_weights_np = np.sum(diff_proj) * delta_w[0]

        grad_angles = torch.from_numpy(grad_angles_np).to(device=angles.device, dtype=angles.dtype)
        grad_weights = torch.from_numpy(grad_weights_np).to(device=weights.device, dtype=weights.dtype)
        return grad_angles, grad_weights, None


class HybridQMLClassifier(nn.Module):
    """End-to-end PyTorch + Qiskit v2 Hybrid Quantum-Classical PQC classifier."""

    def __init__(
        self,
        input_dim: int = 10,
        num_classes: int = 10,
        n_qubits: int = DEFAULT_QUBITS,
        reps: int = 2,
        backend_mode: Literal["aer", "statevector"] = "aer",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.n_qubits = n_qubits
        self.reps = reps
        self.backend_mode = backend_mode

        # Classical dimensionality-compression encoder bounded to [0, 2*pi]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.SiLU(),
            nn.Linear(64, n_qubits),
            nn.Sigmoid(),
        )

        self.quantum_ctx = build_pqc_quantum_circuit(
            n_qubits=n_qubits,
            reps=reps,
            backend_mode=backend_mode,
        )
        n_ansatz = self.quantum_ctx["n_ansatz_params"]
        self.quantum_weights = nn.Parameter(
            0.1 * torch.randn(n_ansatz, dtype=torch.float32)
        )

        # Final classical linear classification head
        self.classifier = nn.Linear(n_qubits, num_classes)

    def encode_angles(self, x: torch.Tensor) -> torch.Tensor:
        """Compress scaled device features into [0, 2*pi] rotation angles."""
        return self.encoder(x) * (2.0 * math.pi)

    def quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        """Execute PQC and return per-qubit Pauli-Z expectation values in [-1, 1]."""
        angles = self.encode_angles(x)
        return _QuantumExpectationFunction.apply(angles, self.quantum_weights, self.quantum_ctx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits over PQC algorithms."""
        q_feats = self.quantum_features(x)
        return self.classifier(q_feats)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax class probabilities."""
        self.eval()
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


class HybridQMLPQCRecommender:
    """Inference wrapper for trained Hybrid QML model with hard-constraint filtering."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_QML_CHECKPOINT,
        artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
        backend_mode: Literal["aer", "statevector"] = "aer",
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        art_dir = Path(artifacts_dir)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Hybrid QML checkpoint not found at {ckpt_path}. Run train_qml.py first."
            )

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.preprocessor = joblib.load(art_dir / "qml_preprocessor.joblib")
        self.label_encoder = joblib.load(art_dir / "label_encoder.joblib")

        cfg = checkpoint["model_config"]
        self.model = HybridQMLClassifier(
            input_dim=cfg["input_dim"],
            num_classes=cfg["num_classes"],
            n_qubits=cfg["n_qubits"],
            reps=cfg["reps"],
            backend_mode=backend_mode,
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict_probabilities(self, device_profile: dict[str, Any]) -> dict[str, float]:
        """Compute Hybrid QML class probability distribution for one device profile."""
        df = _prepare_dataframe(pd.DataFrame([device_profile]))
        x_scaled = self.preprocessor.transform(df)
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
        probs = self.model.predict_proba(x_tensor)[0].cpu().numpy()
        return {
            str(cls): float(prob)
            for cls, prob in zip(self.label_encoder.classes_, probs)
        }

    def recommend(self, device_profile: dict[str, Any]) -> dict[str, Any]:
        """Predict optimal PQC algorithm via Hybrid QML + hard-constraint post-filter."""
        t0 = time.perf_counter()
        class_probs = self.predict_probabilities(device_profile)
        validation = validate_and_filter(
            device_profile=device_profile,
            class_probabilities=class_probs,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0
        sorted_probs = dict(
            sorted(class_probs.items(), key=lambda item: (-item[1], item[0]))
        )
        return {
            "model_used": "hybrid_qml",
            "n_qubits": self.model.n_qubits,
            "inference_ms": round(inference_ms, 4),
            "class_probabilities": sorted_probs,
            **validation.to_dict(),
        }
