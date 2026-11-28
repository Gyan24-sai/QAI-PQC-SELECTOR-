"use client";

import React, { useMemo, useState } from "react";
import { ArrowUpDown, Search } from "lucide-react";
import type { PQCAlgorithmMetrics } from "@/lib/api";

interface AlgorithmTableProps {
  algorithms: Record<string, PQCAlgorithmMetrics>;
  highlightedAlgorithm?: string;
}

type SortKey =
  | "name"
  | "type"
  | "nist_security_level"
  | "public_key_bytes"
  | "ciphertext_or_sig_bytes"
  | "ram_kb"
  | "energy_mj_estimate";

export function AlgorithmTable({
  algorithms,
  highlightedAlgorithm,
}: AlgorithmTableProps) {
  const [query, setQuery] = useState("");
  const [typeFilter, setTypeFilter] = useState<"ALL" | "KEM" | "SIG">("ALL");
  const [sortKey, setSortKey] = useState<SortKey>("nist_security_level");
  const [sortAsc, setSortAsc] = useState(true);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return Object.entries(algorithms)
      .map(([name, metrics]) => ({ name, ...metrics }))
      .filter((row) => {
        if (typeFilter !== "ALL" && row.type !== typeFilter) return false;
        if (!q) return true;
        return (
          row.name.toLowerCase().includes(q) ||
          row.quantum_assumption.toLowerCase().includes(q) ||
          row.type.toLowerCase().includes(q)
        );
      })
      .sort((a, b) => {
        const av = a[sortKey];
        const bv = b[sortKey];
        if (typeof av === "string" && typeof bv === "string") {
          return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
        }
        return sortAsc
          ? Number(av) - Number(bv)
          : Number(bv) - Number(av);
      });
  }, [algorithms, query, typeFilter, sortKey, sortAsc]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(true);
    }
  };

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search ML-KEM, ML-DSA, SLH-DSA, hybrid, hash..."
            className="w-full rounded-xl border border-slate-800 bg-slate-950 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>

        <div className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-950 p-1">
          {(["ALL", "KEM", "SIG"] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setTypeFilter(tab)}
              className={`rounded-lg px-3 py-1 text-xs font-medium transition ${
                typeFilter === tab
                  ? "bg-cyan-500/20 text-cyan-200"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {tab}
            </button>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-slate-800">
        <table className="w-full border-collapse text-left text-xs">
          <thead className="bg-slate-950/90 text-[11px] uppercase tracking-wider text-slate-400">
            <tr>
              {(
                [
                  { key: "name", label: "Algorithm" },
                  { key: "type", label: "Type" },
                  { key: "nist_security_level", label: "NIST Lvl" },
                  { key: "public_key_bytes", label: "Public Key (B)" },
                  { key: "ciphertext_or_sig_bytes", label: "CT / Sig (B)" },
                  { key: "ram_kb", label: "RAM (KB)" },
                  { key: "energy_mj_estimate", label: "Energy (mJ)" },
                ] as Array<{ key: SortKey; label: string }>
              ).map((col) => (
                <th
                  key={col.key}
                  onClick={() => toggleSort(col.key)}
                  className="cursor-pointer select-none px-3.5 py-3 font-medium hover:text-cyan-300"
                >
                  <span className="inline-flex items-center gap-1">
                    {col.label}
                    <ArrowUpDown className="h-3 w-3 opacity-60" />
                  </span>
                </th>
              ))}
              <th className="px-3.5 py-3 font-medium">Assumption</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70 bg-slate-900/50">
            {rows.map((row) => {
              const isHighlighted = row.name === highlightedAlgorithm;
              return (
                <tr
                  key={row.name}
                  className={`transition hover:bg-slate-800/50 ${
                    isHighlighted ? "bg-cyan-500/10" : ""
                  }`}
                >
                  <td className="px-3.5 py-2.5 font-mono font-semibold text-slate-100">
                    {row.name}
                    {isHighlighted && (
                      <span className="ml-2 rounded bg-cyan-500/25 px-1.5 py-0.5 text-[10px] text-cyan-200">
                        SELECTED
                      </span>
                    )}
                  </td>
                  <td className="px-3.5 py-2.5">
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                        row.type === "KEM"
                          ? "bg-cyan-500/15 text-cyan-300"
                          : "bg-violet-500/15 text-violet-300"
                      }`}
                    >
                      {row.type}
                    </span>
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-slate-200">
                    L{row.nist_security_level}
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-slate-300">
                    {row.public_key_bytes.toLocaleString()}
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-slate-300">
                    {row.ciphertext_or_sig_bytes.toLocaleString()}
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-slate-300">
                    {row.ram_kb.toFixed(1)}
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-slate-300">
                    {row.energy_mj_estimate.toFixed(2)}
                  </td>
                  <td className="px-3.5 py-2.5 capitalize text-slate-300">
                    {row.quantum_assumption}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
