"use client";

import React from "react";
import { Atom, CheckCircle2, Clock, Cpu, GitBranch, Loader2, XCircle } from "lucide-react";
import type { QuantumJobState } from "@/hooks/useQuantumJob";
import type { QuantumBackend, QuantumTelemetry } from "@/lib/api";

interface QuantumTelemetryCardProps {
  jobState: QuantumJobState;
  telemetry?: QuantumTelemetry | null;
  backends?: QuantumBackend[];
  executionMode?: string;
}

const STEPS = ["QUEUED", "RUNNING", "DONE"] as const;

export function QuantumTelemetryCard({
  jobState,
  telemetry,
  backends = [],
  executionMode,
}: QuantumTelemetryCardProps) {
  const activeJobId = jobState.jobId ?? telemetry?.job_id ?? null;
  const activeBackend = jobState.backendName ?? telemetry?.backend_name ?? null;
  const activeStatus = jobState.status ?? telemetry?.status ?? null;
  const depth = jobState.transpiledDepth ?? telemetry?.transpiled_depth ?? null;
  const twoQubitGates =
    jobState.twoQubitGateCount ?? telemetry?.two_qubit_gate_count ?? null;

  if (!activeJobId && !telemetry) {
    return null;
  }

  const matchedBackend = backends.find((b) => b.name === activeBackend);
  const qubitCount =
    telemetry?.num_qubits ?? matchedBackend?.num_qubits ?? 50;
  const isError = activeStatus === "ERROR" || activeStatus === "CANCELLED";

  const activeStepIndex =
    activeStatus === "DONE"
      ? 2
      : activeStatus === "RUNNING"
      ? 1
      : activeStatus === "QUEUED"
      ? 0
      : -1;

  return (
    <section className="rounded-2xl border border-violet-500/30 bg-slate-900/80 p-5 shadow-xl shadow-black/30">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet-500/20 text-violet-300">
            <Atom className="h-4 w-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Quantum Execution & ISA Telemetry
            </h3>
            <p className="font-mono text-[11px] text-slate-400">
              {executionMode === "local_simulator_fallback"
                ? "Aer Statevector Simulator (Fallback)"
                : executionMode === "qml_simulator"
                ? "Local Hybrid QML Simulator"
                : "IBM Quantum Runtime V2"}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 font-mono text-xs">
          {jobState.isPolling && (
            <span className="flex items-center gap-1 rounded-full border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-0.5 text-cyan-300">
              <Clock className="h-3 w-3" />
              {jobState.elapsedSeconds}s
            </span>
          )}
          <span
            className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
              activeStatus === "DONE"
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                : isError
                ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                : "border-violet-400/40 bg-violet-500/15 text-violet-200"
            }`}
          >
            {activeStatus ?? "PENDING"}
          </span>
        </div>
      </div>

      {/* Animated Job Lifecycle Stepper */}
      <div className="mb-4 grid grid-cols-3 gap-2">
        {STEPS.map((step, idx) => {
          const completed = !isError && activeStepIndex >= idx;
          const isCurrent =
            !isError && activeStepIndex === idx && activeStatus !== "DONE";
          return (
            <div
              key={step}
              className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-medium transition ${
                completed
                  ? "border-violet-400/50 bg-violet-500/15 text-violet-100"
                  : "border-slate-800 bg-slate-950/60 text-slate-500"
              }`}
            >
              {isCurrent ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
              ) : completed ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
              ) : isError && idx === 0 ? (
                <XCircle className="h-3.5 w-3.5 text-rose-400" />
              ) : (
                <span className="h-2 w-2 rounded-full bg-slate-700" />
              )}
              <span className="font-mono">{step}</span>
            </div>
          );
        })}
      </div>

      {/* Telemetry Metrics Grid */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] text-slate-400">Backend</div>
          <div className="mt-0.5 truncate font-mono text-xs font-semibold text-slate-100">
            {activeBackend ?? "—"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center gap-1 text-[11px] text-slate-400">
            <Cpu className="h-3 w-3 text-cyan-400" />
            Qubits
          </div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-cyan-300">
            {qubitCount}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center gap-1 text-[11px] text-slate-400">
            <GitBranch className="h-3 w-3 text-violet-400" />
            ISA Depth
          </div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-violet-300">
            {depth ?? "—"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] text-slate-400">2-Qubit Gates</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-violet-300">
            {twoQubitGates ?? "—"}
          </div>
        </div>
      </div>

      {activeJobId && (
        <div className="mt-3 flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-1.5 font-mono text-[11px] text-slate-400">
          <span>Job ID</span>
          <span className="truncate pl-4 text-slate-200">{activeJobId}</span>
        </div>
      )}

      {jobState.error && (
        <p className="mt-2 text-xs text-rose-300">{jobState.error}</p>
      )}
    </section>
  );
}
