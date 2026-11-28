"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchQuantumJobStatus,
  type JobLifecycleStatus,
  type QueuedJobResponse,
  type RecommendationResponse,
} from "@/lib/api";

export interface QuantumJobState {
  jobId: string | null;
  status: JobLifecycleStatus | null;
  backendName: string | null;
  transpiledDepth: number | null;
  twoQubitGateCount: number | null;
  elapsedSeconds: number;
  isPolling: boolean;
  error: string | null;
}

const INITIAL_STATE: QuantumJobState = {
  jobId: null,
  status: null,
  backendName: null,
  transpiledDepth: null,
  twoQubitGateCount: null,
  elapsedSeconds: 0,
  isPolling: false,
  error: null,
};

const TERMINAL_STATUSES: ReadonlySet<JobLifecycleStatus> = new Set([
  "DONE",
  "ERROR",
  "CANCELLED",
]);

export function useQuantumJob(
  onComplete: (recommendation: RecommendationResponse) => void
) {
  const [jobState, setJobState] = useState<QuantumJobState>(INITIAL_STATE);

  const pollIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const timerIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  const clearTimers = useCallback(() => {
    if (pollIntervalRef.current !== null) {
      clearInterval(pollIntervalRef.current);
      pollIntervalRef.current = null;
    }
    if (timerIntervalRef.current !== null) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }
  }, []);

  const resetJob = useCallback(() => {
    clearTimers();
    setJobState(INITIAL_STATE);
  }, [clearTimers]);

  const startPolling = useCallback(
    (queued: QueuedJobResponse) => {
      clearTimers();

      const startedAt = Date.now();
      setJobState({
        jobId: queued.job_id,
        status: queued.status,
        backendName: queued.backend_name,
        transpiledDepth: queued.transpiled_depth,
        twoQubitGateCount: queued.two_qubit_gate_count,
        elapsedSeconds: 0,
        isPolling: true,
        error: null,
      });

      timerIntervalRef.current = setInterval(() => {
        setJobState((prev) => ({
          ...prev,
          elapsedSeconds: Math.floor((Date.now() - startedAt) / 1000),
        }));
      }, 1000);

      const pollOnce = async () => {
        try {
          const result = await fetchQuantumJobStatus(queued.job_id);
          setJobState((prev) => ({
            ...prev,
            status: result.status,
            backendName: result.backend_name || prev.backendName,
            elapsedSeconds: Math.floor((Date.now() - startedAt) / 1000),
            isPolling: !TERMINAL_STATUSES.has(result.status),
          }));

          if (TERMINAL_STATUSES.has(result.status)) {
            clearTimers();
            if (result.status === "DONE" && result.recommendation) {
              onCompleteRef.current(result.recommendation);
            } else if (result.status === "ERROR" || result.status === "CANCELLED") {
              setJobState((prev) => ({
                ...prev,
                error: `IBM Quantum job ${result.job_id} ended with status ${result.status}.`,
              }));
            }
          }
        } catch (err) {
          clearTimers();
          setJobState((prev) => ({
            ...prev,
            status: "ERROR",
            isPolling: false,
            error:
              err instanceof Error
                ? err.message
                : "Failed to poll IBM Quantum job status.",
          }));
        }
      };

      pollIntervalRef.current = setInterval(() => {
        void pollOnce();
      }, 4000);
    },
    [clearTimers]
  );

  useEffect(() => {
    return () => {
      clearTimers();
    };
  }, [clearTimers]);

  return {
    jobState,
    startPolling,
    resetJob,
  };
}
