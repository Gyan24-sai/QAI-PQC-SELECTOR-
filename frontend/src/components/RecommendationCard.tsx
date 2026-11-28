"use client";

import React from "react";
import {
  CheckCircle2,
  XCircle,
  ShieldCheck,
  KeyRound,
  FileSignature,
  HardDrive,
  Clock,
  Zap,
  Network,
} from "lucide-react";
import type { RecommendationResponse } from "@/lib/api";

interface RecommendationCardProps {
  recommendation: RecommendationResponse;
}

const COMPLIANCE_LABELS: Record<string, string> = {
  operation_type_match: "Operation Type",
  security_level_ok: "NIST Security Level",
  ram_ok: "RAM Ceiling",
  bandwidth_ok: "Bandwidth Budget",
  latency_ok: "Max Latency",
  energy_ok: "Energy Budget",
  overall_feasible: "Overall Feasible",
};

export function RecommendationCard({ recommendation }: RecommendationCardProps) {
  const {
    recommended_algorithm,
    paired_suite,
    confidence_score,
    execution_mode,
    constraint_compliance,
    resource_footprint,
    rationale,
  } = recommendation;

  const confidencePct = Math.round(confidence_score * 1000) / 10;

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-slate-900/80 p-5 shadow-xl shadow-black/30">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-400">
            <ShieldCheck className="h-4 w-4" />
            Optimal NIST PQC Recommendation
          </div>
          <h2 className="mt-1 font-mono text-2xl font-bold tracking-tight text-white">
            {recommended_algorithm}
          </h2>
        </div>

        <div className="flex flex-col items-end gap-1.5">
          <span className="rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 font-mono text-xs font-semibold text-emerald-300">
            Confidence: {confidencePct.toFixed(1)}%
          </span>
          <span className="rounded-full border border-slate-700 bg-slate-950 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
            mode: {execution_mode}
          </span>
        </div>
      </div>

      {/* Paired KEM + Signature Suite */}
      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400">
            <KeyRound className="h-3.5 w-3.5 text-cyan-400" />
            Paired KEM (Key Exchange)
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-cyan-200">
            {paired_suite.kem_algorithm}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400">
            <FileSignature className="h-3.5 w-3.5 text-violet-400" />
            Paired Digital Signature
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-violet-200">
            {paired_suite.signature_algorithm}
          </div>
        </div>
      </div>

      {/* Constraint Compliance Chips */}
      <div className="mt-4">
        <div className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-400">
          Hard Constraint Compliance
        </div>
        <div className="flex flex-wrap gap-2">
          {Object.entries(constraint_compliance).map(([key, passed]) => (
            <span
              key={key}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium ${
                passed
                  ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                  : "border-rose-500/35 bg-rose-500/10 text-rose-300"
              }`}
            >
              {passed ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : (
                <XCircle className="h-3.5 w-3.5" />
              )}
              {COMPLIANCE_LABELS[key] ?? key}
            </span>
          ))}
        </div>
      </div>

      {/* Resource Footprint */}
      <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center gap-1 text-[11px] text-slate-400">
            <Clock className="h-3 w-3 text-cyan-400" />
            Total Latency
          </div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
            {resource_footprint.total_latency_ms.toFixed(2)} ms
          </div>
          <div className="font-mono text-[10px] text-slate-500">
            {resource_footprint.compute_ms.toFixed(1)}c +{" "}
            {resource_footprint.tx_ms.toFixed(1)}tx
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center gap-1 text-[11px] text-slate-400">
            <HardDrive className="h-3 w-3 text-cyan-400" />
            RAM Footprint
          </div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
            {resource_footprint.ram_kb.toFixed(1)} KB
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center gap-1 text-[11px] text-slate-400">
            <Network className="h-3 w-3 text-cyan-400" />
            Wire Payload
          </div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
            {resource_footprint.tx_bytes.toLocaleString()} B
          </div>
          <div className="font-mono text-[10px] text-slate-500">
            PK {resource_footprint.public_key_bytes} / CT·Sig{" "}
            {resource_footprint.ciphertext_or_sig_bytes}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center gap-1 text-[11px] text-slate-400">
            <Zap className="h-3 w-3 text-cyan-400" />
            Energy Est.
          </div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
            {resource_footprint.energy_mj.toFixed(2)} mJ
          </div>
        </div>
      </div>

      {/* Rationale */}
      <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
        <div className="mb-1 text-[11px] font-medium uppercase tracking-wider text-slate-400">
          Trade-Off & Selection Rationale
        </div>
        <p className="text-xs leading-relaxed text-slate-300">{rationale}</p>
      </div>
    </section>
  );
}
