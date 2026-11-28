"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Atom,
  BarChart3,
  BookOpen,
  Shield,
  Sparkles,
} from "lucide-react";
import { AlgorithmTable } from "@/components/AlgorithmTable";
import { BenchmarkComparison } from "@/components/BenchmarkComparison";
import {
  ConstraintForm,
  DEVICE_PRESETS,
} from "@/components/ConstraintForm";
import { QuantumTelemetryCard } from "@/components/QuantumTelemetryCard";
import { RecommendationCard } from "@/components/RecommendationCard";
import { TradeoffRadarChart } from "@/components/TradeoffRadarChart";
import { useQuantumJob } from "@/hooks/useQuantumJob";
import {
  fetchAlgorithms,
  fetchBenchmarks,
  submitRecommendation,
  type BenchmarkResponse,
  type DeviceConstraintsRequest,
  type PQCAlgorithmMetrics,
  type QuantumBackend,
  type RecommendationResponse,
} from "@/lib/api";

const DEFAULT_CONSTRAINTS: DeviceConstraintsRequest = {
  ...DEVICE_PRESETS[2].values, // Mobile Banking App default
  execution_mode: "classical",
  preferred_backend: null,
};

export default function HomePage() {
  const [constraints, setConstraints] =
    useState<DeviceConstraintsRequest>(DEFAULT_CONSTRAINTS);
  const [recommendation, setRecommendation] =
    useState<RecommendationResponse | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [backends, setBackends] = useState<QuantumBackend[]>([]);

  const [algorithms, setAlgorithms] = useState<
    Record<string, PQCAlgorithmMetrics>
  >({});
  const [benchmarks, setBenchmarks] = useState<BenchmarkResponse | null>(null);
  const [referenceError, setReferenceError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"catalog" | "benchmarks">(
    "catalog"
  );

  const handleJobCompleted = useCallback((rec: RecommendationResponse) => {
    setRecommendation(rec);
  }, []);

  const { jobState, startPolling, resetJob } = useQuantumJob(handleJobCompleted);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const [algRes, benchRes] = await Promise.allSettled([
          fetchAlgorithms(),
          fetchBenchmarks(),
        ]);
        if (!active) return;
        if (algRes.status === "fulfilled") {
          setAlgorithms(algRes.value.algorithms);
          setReferenceError(null);
        } else {
          setReferenceError(
            "Unable to reach FastAPI backend at http://localhost:8000. Ensure the backend server is running."
          );
        }
        if (benchRes.status === "fulfilled") {
          setBenchmarks(benchRes.value);
        }
      } catch {
        // Non-blocking reference fetch
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleSubmit = async () => {
    setIsSubmitting(true);
    setErrorMessage(null);
    resetJob();

    try {
      const response = await submitRecommendation(constraints);
      if (response.kind === "queued") {
        setRecommendation(null);
        startPolling(response.data);
      } else {
        setRecommendation(response.data);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : "Failed to compute PQC recommendation. Check backend connectivity."
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-slate-900 via-slate-950 to-slate-950 text-slate-100">
      {/* Top Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500/25 to-violet-500/25 ring-1 ring-cyan-400/40">
              <Atom className="h-5 w-5 text-cyan-300" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white sm:text-xl">
                Quantum AI PQC Selector
              </h1>
              <p className="text-xs text-slate-400">
                Hybrid QML + XGBoost Post-Quantum Cryptographic Suite Advisor
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 font-mono text-[11px]">
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
              FIPS 203 · 204 · 205 · RFC 10024
            </span>
            <span className="hidden rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-300 sm:inline-flex">
              Qiskit v2 Runtime
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-8 px-4 py-6 sm:px-6 lg:px-8">
        {/* Responsive 2-Column Workspace */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Panel */}
          <div className="lg:col-span-5">
            <ConstraintForm
              value={constraints}
              onChange={setConstraints}
              onSubmit={() => void handleSubmit()}
              isSubmitting={isSubmitting || jobState.isPolling}
              onBackendsLoaded={setBackends}
            />
          </div>

          {/* Right Panel */}
          <div className="space-y-5 lg:col-span-7">
            {errorMessage && (
              <div className="flex items-start gap-3 rounded-2xl border border-rose-500/40 bg-rose-950/30 p-4 text-xs text-rose-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                <div>
                  <div className="font-semibold text-rose-100">
                    Recommendation Request Failed
                  </div>
                  <p className="mt-0.5 text-rose-200/90">{errorMessage}</p>
                </div>
              </div>
            )}

            {/* Local Simulator Fallback Notice */}
            {recommendation?.execution_mode === "local_simulator_fallback" && (
              <div className="flex items-start gap-3 rounded-2xl border border-amber-500/40 bg-amber-950/30 p-4 text-xs text-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <div>
                  <div className="font-semibold text-amber-100">
                    IBM Quantum Hardware Unavailable — Local Simulator Fallback Active
                  </div>
                  <p className="mt-0.5 text-amber-200/90">
                    IBM Quantum Runtime could not be reached or credentials were
                    unavailable. Executed the Hybrid QML circuit on the local Aer
                    statevector simulator instead.
                  </p>
                </div>
              </div>
            )}

            {/* Live QPU Job Progress / Telemetry */}
            {(jobState.jobId || recommendation?.quantum_telemetry) && (
              <QuantumTelemetryCard
                jobState={jobState}
                telemetry={recommendation?.quantum_telemetry}
                backends={backends}
                executionMode={recommendation?.execution_mode}
              />
            )}

            {/* Primary Recommendation + Radar Chart */}
            {recommendation ? (
              <>
                <RecommendationCard recommendation={recommendation} />
                <TradeoffRadarChart
                  recommendedAlgorithm={recommendation.recommended_algorithm}
                  algorithms={algorithms}
                  constraints={constraints}
                />
              </>
            ) : (
              !jobState.jobId && (
                <section className="flex min-h-[420px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/40 p-8 text-center">
                  <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-500/15 to-violet-500/15 ring-1 ring-slate-700">
                    <Shield className="h-7 w-7 text-cyan-300" />
                  </div>
                  <h2 className="text-base font-semibold text-slate-100">
                    Ready to Profile Target Device
                  </h2>
                  <p className="mt-2 max-w-md text-xs leading-relaxed text-slate-400">
                    Select a hardware preset or adjust CPU, RAM, latency, energy,
                    and NIST security budgets on the left, then click{" "}
                    <span className="font-semibold text-cyan-300">
                      Recommend Optimal PQC Suite
                    </span>{" "}
                    to evaluate Classical XGBoost, local Hybrid QML, or live IBM
                    Quantum hardware.
                  </p>
                  <div className="mt-5 flex flex-wrap justify-center gap-2 text-[11px] font-mono text-slate-400">
                    <span className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1">
                      <Sparkles className="h-3 w-3 text-cyan-400" />
                      Hard Constraint Post-Filter
                    </span>
                    <span className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1">
                      <Atom className="h-3 w-3 text-violet-400" />
                      Async IBM Runtime V2 Polling
                    </span>
                  </div>
                </section>
              )
            )}
          </div>
        </div>

        {/* Bottom Section: Reference Catalog & Benchmarks */}
        <section className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-5 shadow-xl shadow-black/30">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Reference Standards & Model Benchmarks
              </h2>
              <p className="text-xs text-slate-400">
                Live specifications and evaluation metrics served from the FastAPI
                backend
              </p>
            </div>

            <div className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-950 p-1">
              <button
                type="button"
                onClick={() => setActiveTab("catalog")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === "catalog"
                    ? "bg-cyan-500/20 text-cyan-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <BookOpen className="h-3.5 w-3.5" />
                NIST PQC Catalog
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("benchmarks")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === "benchmarks"
                    ? "bg-violet-500/20 text-violet-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <BarChart3 className="h-3.5 w-3.5" />
                Model Benchmarks
              </button>
            </div>
          </div>

          {referenceError && (
            <div className="mb-4 flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <span>{referenceError}</span>
            </div>
          )}

          {activeTab === "catalog" ? (
            <AlgorithmTable
              algorithms={algorithms}
              highlightedAlgorithm={recommendation?.recommended_algorithm}
            />
          ) : (
            <BenchmarkComparison benchmarks={benchmarks} />
          )}
        </section>
      </main>
    </div>
  );
}
