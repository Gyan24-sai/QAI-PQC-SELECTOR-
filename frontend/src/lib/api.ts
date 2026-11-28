export type SecurityLevel = 1 | 2 | 3 | 5;
export type OperationType = "key_exchange" | "digital_signature";
export type ExecutionMode = "classical" | "qml_simulator" | "ibm_qpu";
export type JobLifecycleStatus =
  | "QUEUED"
  | "RUNNING"
  | "DONE"
  | "ERROR"
  | "CANCELLED";

export interface DeviceConstraintsRequest {
  cpu_mhz: number;
  ram_kb: number;
  security_level_req: SecurityLevel;
  max_latency_ms: number;
  energy_budget_mj: number;
  bandwidth_kbps: number;
  operation_type: OperationType;
  long_term_trust_required: boolean;
  execution_mode: ExecutionMode;
  preferred_backend?: string | null;
}

export interface PairedSuite {
  kem_algorithm: string;
  signature_algorithm: string;
}

export interface ResourceFootprint {
  total_latency_ms: number;
  compute_ms: number;
  tx_ms: number;
  ram_kb: number;
  public_key_bytes: number;
  private_key_bytes: number;
  ciphertext_or_sig_bytes: number;
  tx_bytes: number;
  energy_mj: number;
}

export interface QuantumTelemetry {
  job_id: string;
  backend_name: string;
  num_qubits?: number | null;
  transpiled_depth: number;
  two_qubit_gate_count: number;
  status: string;
}

export interface RecommendationResponse {
  recommended_algorithm: string;
  paired_suite: PairedSuite;
  confidence_score: number;
  execution_mode: string;
  constraint_compliance: Record<string, boolean>;
  resource_footprint: ResourceFootprint;
  rationale: string;
  quantum_telemetry?: QuantumTelemetry | null;
}

export interface QueuedJobResponse {
  job_id: string;
  backend_name: string;
  num_qubits?: number | null;
  transpiled_depth: number;
  two_qubit_gate_count: number;
  status: JobLifecycleStatus;
  execution_mode: string;
}

export interface JobStatusResponse {
  job_id: string;
  status: JobLifecycleStatus;
  backend_name: string;
  recommendation?: RecommendationResponse | null;
}

export interface QuantumBackend {
  name: string;
  num_qubits: number;
  pending_jobs: number;
  status_msg: string;
}

export interface BackendsApiResponse {
  backends: QuantumBackend[];
  cached: boolean;
  error?: string;
}

export interface PQCAlgorithmMetrics {
  type: "KEM" | "SIG";
  nist_security_level: number;
  public_key_bytes: number;
  private_key_bytes: number;
  ciphertext_or_sig_bytes: number;
  keygen_cycles_k: number;
  encap_or_sign_cycles_k: number;
  decap_or_verify_cycles_k: number;
  ram_kb: number;
  energy_mj_estimate: number;
  quantum_assumption: "lattice" | "hash" | "hybrid";
}

export interface AlgorithmsResponse {
  count: number;
  algorithms: Record<string, PQCAlgorithmMetrics>;
}

export interface BenchmarkResponse {
  evaluation_split: {
    test_samples: number;
    qml_train_subset_samples: number;
    classical_train_samples: number;
  };
  classical_xgboost: {
    accuracy: number;
    macro_f1: number;
    single_inference_ms: number;
  };
  hybrid_qml: {
    n_qubits: number;
    reps: number;
    epochs: number;
    training_seconds: number;
    initial_loss: number;
    final_loss: number;
    accuracy: number;
    macro_f1: number;
    weighted_f1: number;
    single_inference_ms: number;
    batch_inference_ms: number;
  };
  training_history: Array<{
    epoch: number;
    train_loss: number;
    train_accuracy: number;
  }>;
}

export type RecommendApiResult =
  | { kind: "immediate"; data: RecommendationResponse }
  | { kind: "queued"; data: QueuedJobResponse };

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") ||
  "http://localhost:8000";

async function parseError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (body.detail) {
      return JSON.stringify(body.detail);
    }
  } catch {
    // Ignore non-JSON error body
  }
  return `Request failed with HTTP ${response.status}`;
}

export async function submitRecommendation(
  payload: DeviceConstraintsRequest
): Promise<RecommendApiResult> {
  const response = await fetch(`${API_BASE_URL}/api/v1/recommend`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (response.status === 202) {
    const queued = (await response.json()) as QueuedJobResponse;
    return { kind: "queued", data: queued };
  }

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  const immediate = (await response.json()) as RecommendationResponse;
  return { kind: "immediate", data: immediate };
}

export async function fetchQuantumBackends(): Promise<BackendsApiResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/quantum/backends`, {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as BackendsApiResponse;
}

export async function fetchQuantumJobStatus(
  jobId: string
): Promise<JobStatusResponse> {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/quantum/jobs/${encodeURIComponent(jobId)}`,
    { cache: "no-store" }
  );
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as JobStatusResponse;
}

export async function fetchAlgorithms(): Promise<AlgorithmsResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/algorithms`, {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as AlgorithmsResponse;
}

export async function fetchBenchmarks(): Promise<BenchmarkResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/benchmarks`, {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as BenchmarkResponse;
}
