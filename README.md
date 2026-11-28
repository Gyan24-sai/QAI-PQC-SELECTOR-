# Quantum AI PQC Selector

**Quantum-Assisted Post-Quantum Cryptography (PQC) Recommendation & Hardware Telemetry Platform**

Quantum AI PQC Selector recommends optimal, constraint-compliant NIST Post-Quantum Cryptography suites tailored to specific hardware profiles—ranging from 32 KB ARM Cortex-M4 IoT microcontrollers to enterprise cloud servers—using a **Classical XGBoost** baseline, a **Hybrid Quantum-Classical ML (PyTorch + Qiskit v2)** model, and live **IBM Quantum Runtime V2** execution with automatic local simulator fallback.

---

## Supported Finalized PQC Standards

| Standard | Algorithm Family | Included Parameter Sets | Security Categories | Quantum Assumption |
| :--- | :--- | :--- | :--- | :--- |
| **NIST FIPS 203** | Module-Lattice Key Encapsulation (ML-KEM) | `ML-KEM-512`, `ML-KEM-768`, `ML-KEM-1024` | 1, 3, 5 | Structured Lattice |
| **RFC 10024** | Hybrid Key Exchange | `X25519MLKEM768` | 3 (Hybrid) | Classical ECDH + Lattice |
| **NIST FIPS 204** | Module-Lattice Digital Signature (ML-DSA) | `ML-DSA-44`, `ML-DSA-65`, `ML-DSA-87` | 2, 3, 5 | Structured Lattice |
| **NIST FIPS 205** | Stateless Hash-Based Signature (SLH-DSA) | `SLH-DSA-SHA2-128s`, `SLH-DSA-SHA2-128f`, `SLH-DSA-SHA2-256s` | 1, 5 | Stateless Hash |

---

## System Architecture

```mermaid
flowchart TD
    UI["Next.js 16 Dashboard (TypeScript + Tailwind + Recharts)"] -->|POST /api/v1/recommend| API["FastAPI Orchestration API"]
    UI -->|GET /api/v1/quantum/backends| API
    UI -->|Poll every 4s: GET /api/v1/quantum/jobs/job_id| API

    API -->|execution_mode: classical| XGB["Classical XGBoost Pipeline + StandardScaler/OHE"]
    API -->|execution_mode: qml_simulator| QML["Hybrid QML (PyTorch Encoder + Qiskit Aer EstimatorV2)"]
    API -->|execution_mode: ibm_qpu| IBM["IBM Quantum Runtime V2 (EstimatorV2 in job mode)"]

    XGB --> FILTER["Hard-Constraint Post-Filter (RAM, Security, Bandwidth, Energy)"]
    QML --> FILTER

    IBM -->|QPU Available: 202 Accepted| STORE["In-Memory AsyncJobStore (TTL Cache)"]
    IBM -->|Credentials Missing / Unreachable| FALLBACK["Local Aer Statevector Fallback (200 OK)"]
    FALLBACK --> FILTER

    STORE -->|Job DONE: Pauli-Z Expectation Values| HEAD["PyTorch Linear Classification Head"]
    HEAD --> FILTER
    FILTER --> RESP["RecommendationResponse (Paired KEM+SIG, Compliance, Telemetry)"]
```

---

## Prerequisites

- **Python**: 3.11+ (tested with Python 3.13)
- **Node.js**: 18+ (tested with Node.js v26 / npm v11)
- **IBM Quantum Platform Account** *(optional for live QPU runs; automatic local simulator fallback works offline)*

---

## Local Setup

### 1. Backend Setup (`/backend`)

1. **Install Python dependencies** from the repository root:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure IBM Quantum credentials** in `backend/.env` (copy from `backend/.env.example`):
   ```env
   IBM_QUANTUM_API_KEY=your_ibm_quantum_api_key
   IBM_QUANTUM_CRN=your_ibm_quantum_instance_crn
   IBM_QUANTUM_CHANNEL=ibm_quantum_platform
   ```
   > **Security Note:** Never commit `.env` files or real credentials. `.env` is ignored in `.gitignore`.

3. *(Optional)* Regenerate dataset and retrain models:
   ```bash
   python -m backend.app.data.dataset_generator
   python -m backend.app.models.classical_engine
   python -m backend.app.quantum.train_qml
   ```

4. **Start the FastAPI server** on `http://localhost:8000`:
   ```bash
   uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
   ```
   *(Or from inside `/backend`: `uvicorn app.main:app --host 0.0.0.0 --port 8000` with `PYTHONPATH` pointing to the repository root.)*

### 2. Frontend Setup (`/frontend`)

1. **Install Node dependencies** and configure `/frontend/.env.local`:
   ```bash
   cd frontend
   npm install
   ```
   Ensure `frontend/.env.local` contains:
   ```env
   NEXT_PUBLIC_API_URL=http://localhost:8000
   ```

2. **Start the Next.js development server** on `http://localhost:3000`:
   ```bash
   npm run dev
   ```

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health and model artifact load status (`classical_model_loaded`, `qml_model_loaded`). |
| `POST` | `/api/v1/recommend` | Recommend optimal PQC suite. Returns `200 OK` (`classical`, `qml_simulator`, or `local_simulator_fallback`) or `202 Accepted` (`ibm_qpu` async `job_id`). |
| `GET` | `/api/v1/quantum/backends` | List operational IBM Quantum QPUs with qubit counts and queue depths (60s TTL cache). |
| `GET` | `/api/v1/quantum/jobs/{job_id}` | Poll async IBM Quantum job status (`QUEUED`, `RUNNING`, `DONE`, `ERROR`, `CANCELLED`) and retrieve `RecommendationResponse` when `DONE`. |
| `GET` | `/api/v1/algorithms` | Full NIST FIPS 203 / 204 / 205 & RFC 10024 specification catalog. |
| `GET` | `/api/v1/benchmarks` | Classical XGBoost vs. Hybrid QML accuracy, F1, and inference latency metrics. |

---

## Free Cloud Deployment (Vercel + Hugging Face Spaces)

Because the backend uses PyTorch, Qiskit v2, and a 50-qubit Aer MPS simulator, it exceeds standard 250 MB–512 MB serverless/free-PaaS limits. The recommended free production architecture pairs:

1. **Backend on Hugging Face Spaces (Free Docker Space — 16 GB RAM / 2 vCPU)**
   - Create a new **Docker** Space at `https://huggingface.co/new-space` (choose `Blank` Docker template, `CPU Basic` free tier).
   - Push this repository (the root `Dockerfile` and `.dockerignore` automatically serve FastAPI on port `7860` and exclude `backend/.env`).
   - Under **Settings → Variables and secrets**, add:
     - `IBM_QUANTUM_API_KEY` *(Secret)*
     - `IBM_QUANTUM_CRN` *(Secret)*
     - `IBM_QUANTUM_CHANNEL=ibm_quantum_platform` *(Variable)*
     - `CORS_ORIGINS=https://your-app.vercel.app` *(optional; `*.vercel.app` is also allowed by default via `CORS_ORIGIN_REGEX`)*
   - Verify your backend URL: `https://<your-username>-<your-space>.hf.space/health`.

2. **Frontend on Vercel (Free Hobby Tier)**
   - Import the repository at `https://vercel.com/new`.
   - Set **Root Directory** to `frontend` (Next.js App Router is auto-detected).
   - Add Environment Variable:
     - `NEXT_PUBLIC_API_URL=https://<your-username>-<your-space>.hf.space`
   - Click **Deploy** to get your live `https://<your-app>.vercel.app` URL.

---

## Testing & Verification Commands

### Backend Unit & Integration Tests (`pytest`)
```bash
pytest backend/tests -v
```

### Frontend Production Build (`next build`)
```bash
cd frontend
npm run build
```

---

## Model Benchmark Summary (1,000-Sample Held-Out Split)

| Model | Train Samples | Accuracy | Macro F1 | Single Inference Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Classical XGBoost** | 4,000 | `98.20%` | `0.9189` | `4.44 ms` |
| **Hybrid QML (`50 qubits`, `reps=2`)** | 600 | `46.50%` | `0.3936` | `209.60 ms` |
