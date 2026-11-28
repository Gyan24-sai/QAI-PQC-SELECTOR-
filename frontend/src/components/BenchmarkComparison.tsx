"use client";

import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BenchmarkResponse } from "@/lib/api";

interface BenchmarkComparisonProps {
  benchmarks: BenchmarkResponse | null;
}

export function BenchmarkComparison({ benchmarks }: BenchmarkComparisonProps) {
  if (!benchmarks) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-6 text-center text-xs text-slate-400">
        Benchmark metrics unavailable. Ensure the backend server is running at{" "}
        <code className="font-mono text-cyan-300">http://localhost:8000</code>.
      </div>
    );
  }

  const qmlLabel = `Hybrid QML (${benchmarks.hybrid_qml.n_qubits}q)`;
  const chartData = [
    {
      metric: "Test Accuracy (%)",
      "Classical XGBoost": Number(
        (benchmarks.classical_xgboost.accuracy * 100).toFixed(2)
      ),
      [qmlLabel]: Number((benchmarks.hybrid_qml.accuracy * 100).toFixed(2)),
    },
    {
      metric: "Macro F1 (%)",
      "Classical XGBoost": Number(
        (benchmarks.classical_xgboost.macro_f1 * 100).toFixed(2)
      ),
      [qmlLabel]: Number((benchmarks.hybrid_qml.macro_f1 * 100).toFixed(2)),
    },
    {
      metric: "Weighted F1 (%)",
      "Classical XGBoost": Number(
        (benchmarks.classical_xgboost.accuracy * 100).toFixed(2)
      ),
      [qmlLabel]: Number((benchmarks.hybrid_qml.weighted_f1 * 100).toFixed(2)),
    },
  ];

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
      <div className="lg:col-span-2 h-72 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} barGap={8}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis
              dataKey="metric"
              tick={{ fill: "#cbd5e1", fontSize: 12 }}
              axisLine={{ stroke: "#334155" }}
            />
            <YAxis
              domain={[0, 100]}
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              axisLine={{ stroke: "#334155" }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                borderColor: "#334155",
                borderRadius: "0.75rem",
                fontSize: "12px",
                color: "#f8fafc",
              }}
            />
            <Legend wrapperStyle={{ fontSize: "12px" }} />
            <Bar
              dataKey="Classical XGBoost"
              fill="#22d3ee"
              radius={[6, 6, 0, 0]}
            />
            <Bar
              dataKey={qmlLabel}
              fill="#a78bfa"
              radius={[6, 6, 0, 0]}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="space-y-3">
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
          <div className="text-[11px] uppercase tracking-wider text-cyan-400">
            Classical XGBoost Baseline
          </div>
          <div className="mt-2 space-y-1 font-mono text-xs text-slate-300">
            <div className="flex justify-between">
              <span>Train Samples</span>
              <span className="text-white">
                {benchmarks.evaluation_split.classical_train_samples.toLocaleString()}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Accuracy</span>
              <span className="text-cyan-300">
                {(benchmarks.classical_xgboost.accuracy * 100).toFixed(2)}%
              </span>
            </div>
            <div className="flex justify-between">
              <span>Macro F1</span>
              <span className="text-cyan-300">
                {(benchmarks.classical_xgboost.macro_f1 * 100).toFixed(2)}%
              </span>
            </div>
            <div className="flex justify-between">
              <span>Single Latency</span>
              <span className="text-white">
                {benchmarks.classical_xgboost.single_inference_ms.toFixed(2)} ms
              </span>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
          <div className="text-[11px] uppercase tracking-wider text-violet-400">
            Hybrid QML (ZZFeatureMap + RealAmplitudes)
          </div>
          <div className="mt-2 space-y-1 font-mono text-xs text-slate-300">
            <div className="flex justify-between">
              <span>Subset / Epochs</span>
              <span className="text-white">
                {benchmarks.evaluation_split.qml_train_subset_samples} /{" "}
                {benchmarks.hybrid_qml.epochs}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Accuracy</span>
              <span className="text-violet-300">
                {(benchmarks.hybrid_qml.accuracy * 100).toFixed(2)}%
              </span>
            </div>
            <div className="flex justify-between">
              <span>Loss Convergence</span>
              <span className="text-emerald-300">
                {benchmarks.hybrid_qml.initial_loss.toFixed(2)} →{" "}
                {benchmarks.hybrid_qml.final_loss.toFixed(2)}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Single Latency</span>
              <span className="text-white">
                {benchmarks.hybrid_qml.single_inference_ms.toFixed(2)} ms
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
