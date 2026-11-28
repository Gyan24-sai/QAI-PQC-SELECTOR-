"use client";

import React, { useMemo } from "react";
import {
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import type {
  DeviceConstraintsRequest,
  PQCAlgorithmMetrics,
} from "@/lib/api";

interface TradeoffRadarChartProps {
  recommendedAlgorithm: string;
  algorithms: Record<string, PQCAlgorithmMetrics>;
  constraints: DeviceConstraintsRequest;
}

function scoreAlgorithm(
  spec: PQCAlgorithmMetrics,
  familyPeers: PQCAlgorithmMetrics[],
  constraints: DeviceConstraintsRequest
) {
  const secScoreMap: Record<number, number> = { 1: 45, 2: 65, 3: 82, 5: 100 };
  const security = secScoreMap[spec.nist_security_level] ?? 60;

  const computeLatency = (m: PQCAlgorithmMetrics) => {
    const cycles = m.encap_or_sign_cycles_k + m.decap_or_verify_cycles_k;
    const compMs = cycles / Math.max(constraints.cpu_mhz, 1);
    const txBytes = m.public_key_bytes + m.ciphertext_or_sig_bytes;
    const txMs = (txBytes * 8) / Math.max(constraints.bandwidth_kbps, 1);
    return compMs + txMs;
  };

  const lat = computeLatency(spec);
  const maxLat = Math.max(...familyPeers.map(computeLatency), lat, 1);
  const minLat = Math.min(...familyPeers.map(computeLatency), lat);

  const txBytes = spec.public_key_bytes + spec.ciphertext_or_sig_bytes;
  const maxTx = Math.max(
    ...familyPeers.map((m) => m.public_key_bytes + m.ciphertext_or_sig_bytes),
    txBytes,
    1
  );
  const minTx = Math.min(
    ...familyPeers.map((m) => m.public_key_bytes + m.ciphertext_or_sig_bytes),
    txBytes
  );

  const maxRam = Math.max(...familyPeers.map((m) => m.ram_kb), spec.ram_kb, 1);
  const minRam = Math.min(...familyPeers.map((m) => m.ram_kb), spec.ram_kb);

  const maxEnergy = Math.max(
    ...familyPeers.map((m) => m.energy_mj_estimate),
    spec.energy_mj_estimate,
    1
  );
  const minEnergy = Math.min(
    ...familyPeers.map((m) => m.energy_mj_estimate),
    spec.energy_mj_estimate
  );

  const normInv = (val: number, min: number, max: number) => {
    if (max <= min) return 85;
    // Log-compressed inversion so huge SLH-DSA cycle gaps stay legible on radar
    const logVal = Math.log10(val + 1);
    const logMin = Math.log10(min + 1);
    const logMax = Math.log10(max + 1);
    if (logMax <= logMin) return 85;
    const ratio = (logMax - logVal) / (logMax - logMin);
    return Math.round(25 + ratio * 75);
  };

  return {
    security,
    speed: normInv(lat, minLat, maxLat),
    memory: normInv(spec.ram_kb, minRam, maxRam),
    bandwidth: normInv(txBytes, minTx, maxTx),
    energy: normInv(spec.energy_mj_estimate, minEnergy, maxEnergy),
  };
}

export function TradeoffRadarChart({
  recommendedAlgorithm,
  algorithms,
  constraints,
}: TradeoffRadarChartProps) {
  const { runnerUpName, chartData } = useMemo(() => {
    const recSpec = algorithms[recommendedAlgorithm];
    if (!recSpec) {
      return { runnerUpName: "Runner-Up", chartData: [] };
    }

    const sameFamily = Object.entries(algorithms).filter(
      ([, spec]) => spec.type === recSpec.type
    );
    const peers = sameFamily.map(([, spec]) => spec);

    // Pick closest feasible peer (or lowest overhead peer) as runner-up
    const candidates = sameFamily
      .filter(([name]) => name !== recommendedAlgorithm)
      .sort(([, a], [, b]) => {
        const aOk =
          a.nist_security_level >= constraints.security_level_req &&
          a.ram_kb <= constraints.ram_kb
            ? 0
            : 1;
        const bOk =
          b.nist_security_level >= constraints.security_level_req &&
          b.ram_kb <= constraints.ram_kb
            ? 0
            : 1;
        if (aOk !== bOk) return aOk - bOk;
        return (
          Math.abs(a.nist_security_level - recSpec.nist_security_level) -
            Math.abs(b.nist_security_level - recSpec.nist_security_level) ||
          a.ram_kb - b.ram_kb
        );
      });

    const runnerUpEntry = candidates[0];
    const runnerName = runnerUpEntry?.[0] ?? recommendedAlgorithm;
    const runnerSpec = runnerUpEntry?.[1] ?? recSpec;

    const recScores = scoreAlgorithm(recSpec, peers, constraints);
    const runScores = scoreAlgorithm(runnerSpec, peers, constraints);

    return {
      runnerUpName: runnerName,
      chartData: [
        {
          metric: "Security",
          [recommendedAlgorithm]: recScores.security,
          [runnerName]: runScores.security,
        },
        {
          metric: "Speed",
          [recommendedAlgorithm]: recScores.speed,
          [runnerName]: runScores.speed,
        },
        {
          metric: "Memory Eff.",
          [recommendedAlgorithm]: recScores.memory,
          [runnerName]: runScores.memory,
        },
        {
          metric: "Bandwidth Eff.",
          [recommendedAlgorithm]: recScores.bandwidth,
          [runnerName]: runScores.bandwidth,
        },
        {
          metric: "Energy Eff.",
          [recommendedAlgorithm]: recScores.energy,
          [runnerName]: runScores.energy,
        },
      ],
    };
  }, [recommendedAlgorithm, algorithms, constraints]);

  if (chartData.length === 0) {
    return null;
  }

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-slate-900/80 p-5 shadow-xl shadow-black/30">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Resource Trade-Off Radar
          </h3>
          <p className="text-xs text-slate-400">
            Normalized efficiency comparison vs. closest {runnerUpName} runner-up
          </p>
        </div>
        <span className="rounded-full border border-slate-700 bg-slate-950 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
          0–100 relative score
        </span>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <RadarChart cx="50%" cy="50%" outerRadius="72%" data={chartData}>
            <PolarGrid stroke="#334155" />
            <PolarAngleAxis
              dataKey="metric"
              tick={{ fill: "#cbd5e1", fontSize: 11 }}
            />
            <PolarRadiusAxis
              angle={30}
              domain={[0, 100]}
              tick={{ fill: "#64748b", fontSize: 10 }}
            />
            <Radar
              name={recommendedAlgorithm}
              dataKey={recommendedAlgorithm}
              stroke="#22d3ee"
              fill="#22d3ee"
              fillOpacity={0.28}
              strokeWidth={2}
            />
            {runnerUpName !== recommendedAlgorithm && (
              <Radar
                name={runnerUpName}
                dataKey={runnerUpName}
                stroke="#a78bfa"
                fill="#a78bfa"
                fillOpacity={0.16}
                strokeWidth={2}
              />
            )}
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                borderColor: "#334155",
                borderRadius: "0.75rem",
                fontSize: "12px",
                color: "#f8fafc",
              }}
            />
            <Legend wrapperStyle={{ fontSize: "12px", color: "#cbd5e1" }} />
          </RadarChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
