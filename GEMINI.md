# Project Rules (`GEMINI.md`)

All development in this repository MUST strictly adhere to the following project rules.

## 1. Architecture
- **Monorepo Structure**:
  - `/backend`: Python 3.11+, FastAPI, Qiskit v2+, scikit-learn / XGBoost, PyTorch.
  - `/frontend`: Next.js App Router, TypeScript, Tailwind CSS, Recharts.

## 2. PQC Standards
- Strictly use **NIST finalized standards** and finalized IETF hybrid specifications:
  - **FIPS 203**: `ML-KEM-512`, `ML-KEM-768`, `ML-KEM-1024`
  - **FIPS 204**: `ML-DSA-44`, `ML-DSA-65`, `ML-DSA-87`
  - **FIPS 205**: `SLH-DSA-SHA2-128s`, `SLH-DSA-SHA2-128f`, `SLH-DSA-SHA2-192s`, `SLH-DSA-SHA2-192f`, `SLH-DSA-SHA2-256s`, `SLH-DSA-SHA2-256f`
  - **RFC 10024**: Hybrid key exchange (`X25519MLKEM768`)
- Do not use draft/deprecated algorithm names (e.g., Kyber, Dilithium, SPHINCS+ draft names) or pre-standard parameters.

## 3. Quantum Stack
- Use **Qiskit v2.x** and **`qiskit-ibm-runtime` V2 Primitives** (`SamplerV2` / `EstimatorV2` — i.e., `Sampler` / `Estimator` V2 primitives).
- Always use `generate_preset_pass_manager` for **ISA (Instruction Set Architecture) transpilation** before executing circuits on primitives.
- **NEVER** use deprecated Qiskit v0.x `execute()` or legacy `backend.run()` calls.

## 4. Security
- **NEVER** hardcode API keys, CRNs, tokens, or secrets anywhere in the codebase.
- Always load IBM Quantum credentials from `.env`:
  - `IBM_QUANTUM_API_KEY`
  - `IBM_QUANTUM_CRN`
  - `IBM_QUANTUM_CHANNEL`
- Add `.env` to `.gitignore`.

## 5. Verification
- After every major module, write and run `pytest` unit tests and verify they pass before proceeding to the next module.
