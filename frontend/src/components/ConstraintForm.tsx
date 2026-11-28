"use client";

import React, { useEffect, useState } from "react";
import {
  Cpu,
  HardDrive,
  Shield,
  Clock,
  Zap,
  Wifi,
  Lock,
  Sparkles,
  Atom,
  Server,
  RefreshCw,
} from "lucide-react";
import {
  fetchQuantumBackends,
  type DeviceConstraintsRequest,
  type ExecutionMode,
  type OperationType,
  type QuantumBackend,
  type SecurityLevel,
} from "@/lib/api";

interface DevicePreset {
  label: string;
  shortLabel: string;
  values: Omit<DeviceConstraintsRequest, "execution_mode" | "preferred_backend">;
}

export const DEVICE_PRESETS: DevicePreset[] = [
  {
    label: "Constrained IoT Sensor (ARM Cortex-M4)",
    shortLabel: "IoT Sensor (Cortex-M4)",
    values: {
      cpu_mhz: 64,
      ram_kb: 32,
      security_level_req: 1,
      max_latency_ms: 150,
      energy_budget_mj: 8,
      bandwidth_kbps: 250,
      operation_type: "key_exchange",
      long_term_trust_required: false,
    },
  },
  {
    label: "5G Edge Gateway",
    shortLabel: "5G Edge Gateway",
    values: {
      cpu_mhz: 1200,
      ram_kb: 16384,
      security_level_req: 3,
      max_latency_ms: 35,
      energy_budget_mj: 45,
      bandwidth_kbps: 25000,
      operation_type: "digital_signature",
      long_term_trust_required: false,
    },
  },
  {
    label: "Mobile Banking App",
    shortLabel: "Mobile Banking App",
    values: {
      cpu_mhz: 2600,
      ram_kb: 131072,
      security_level_req: 3,
      max_latency_ms: 40,
      energy_budget_mj: 60,
      bandwidth_kbps: 45000,
      operation_type: "key_exchange",
      long_term_trust_required: true,
    },
  },
  {
    label: "Enterprise Cloud Server",
    shortLabel: "Enterprise Cloud Server",
    values: {
      cpu_mhz: 3800,
      ram_kb: 524288,
      security_level_req: 5,
      max_latency_ms: 50,
      energy_budget_mj: 350,
      bandwidth_kbps: 500000,
      operation_type: "digital_signature",
      long_term_trust_required: true,
    },
  },
];

interface ConstraintFormProps {
  value: DeviceConstraintsRequest;
  onChange: (next: DeviceConstraintsRequest) => void;
  onSubmit: () => void;
  isSubmitting: boolean;
  onBackendsLoaded?: (backends: QuantumBackend[]) => void;
}

const SECURITY_LEVELS: SecurityLevel[] = [1, 2, 3, 5];

const SLIDER_STEPS = 1000;

function valueToLogSlider(val: number, min: number, max: number): number {
  const clamped = Math.min(max, Math.max(min, val));
  const ratio = (Math.log(clamped) - Math.log(min)) / (Math.log(max) - Math.log(min));
  return Math.round(ratio * SLIDER_STEPS);
}

function logSliderToValue(pos: number, min: number, max: number): number {
  const ratio = Math.min(1, Math.max(0, pos / SLIDER_STEPS));
  const raw = Math.exp(Math.log(min) + ratio * (Math.log(max) - Math.log(min)));
  if (raw >= 1000) return Math.round(raw);
  if (raw >= 10) return Math.round(raw * 10) / 10;
  return Math.round(raw * 100) / 100;
}

interface ConstraintSliderFieldProps {
  label: string;
  unit: string;
  helperText?: string;
  icon: React.ComponentType<{ className?: string }>;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (next: number) => void;
}

function ConstraintSliderField({
  label,
  unit,
  helperText,
  icon: Icon,
  value,
  min,
  max,
  step = 1,
  onChange,
}: ConstraintSliderFieldProps) {
  const [editingDraft, setEditingDraft] = useState<string | null>(null);
  const displayValue = editingDraft !== null ? editingDraft : String(value);
  const sliderPos = valueToLogSlider(value, min, max);

  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between gap-2 text-xs">
        <span className="flex items-center gap-1.5 text-slate-300">
          <Icon className="h-3.5 w-3.5 text-cyan-400" />
          <span>{label}</span>
          {helperText && (
            <span className="hidden font-mono text-[10px] text-slate-500 sm:inline">
              ({helperText})
            </span>
          )}
        </span>
        <div className="flex items-center gap-1.5">
          <input
            type="number"
            min={0.1}
            step={step}
            value={displayValue}
            onFocus={() => setEditingDraft(String(value))}
            onChange={(e) => {
              const raw = e.target.value;
              setEditingDraft(raw);
              const parsed = Number(raw);
              if (raw.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                onChange(parsed);
              }
            }}
            onBlur={() => setEditingDraft(null)}
            aria-label={label}
            className="w-24 rounded-md border border-slate-700 bg-slate-950 px-2 py-0.5 text-right font-mono text-xs text-cyan-300 focus:border-cyan-400 focus:outline-none"
          />
          <span className="w-10 font-mono text-[11px] text-slate-400">
            {unit}
          </span>
        </div>
      </div>
      <input
        type="range"
        min={0}
        max={SLIDER_STEPS}
        step={1}
        value={sliderPos}
        onChange={(e) => {
          setEditingDraft(null);
          onChange(logSliderToValue(Number(e.target.value), min, max));
        }}
        className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-cyan-400"
      />
    </div>
  );
}

export function ConstraintForm({
  value,
  onChange,
  onSubmit,
  isSubmitting,
  onBackendsLoaded,
}: ConstraintFormProps) {
  const [backends, setBackends] = useState<QuantumBackend[]>([]);
  const [backendsLoading, setBackendsLoading] = useState(false);
  const [backendsError, setBackendsError] = useState<string | null>(null);
  const [activePreset, setActivePreset] = useState<string | null>(
    "Mobile Banking App"
  );

  const onBackendsLoadedRef = React.useRef(onBackendsLoaded);
  useEffect(() => {
    onBackendsLoadedRef.current = onBackendsLoaded;
  }, [onBackendsLoaded]);

  const loadBackends = async () => {
    setBackendsLoading(true);
    setBackendsError(null);
    try {
      const res = await fetchQuantumBackends();
      setBackends(res.backends);
      onBackendsLoadedRef.current?.(res.backends);
      if (res.error) {
        setBackendsError(res.error);
      }
    } catch (err) {
      setBackendsError(
        err instanceof Error ? err.message : "Unable to load IBM QPUs"
      );
    } finally {
      setBackendsLoading(false);
    }
  };

  useEffect(() => {
    if (value.execution_mode !== "ibm_qpu") return;
    let active = true;
    void fetchQuantumBackends()
      .then((res) => {
        if (!active) return;
        setBackends(res.backends);
        onBackendsLoadedRef.current?.(res.backends);
        setBackendsError(res.error ?? null);
      })
      .catch((err) => {
        if (!active) return;
        setBackendsError(
          err instanceof Error ? err.message : "Unable to load IBM QPUs"
        );
      })
      .finally(() => {
        if (active) setBackendsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [value.execution_mode]);

  const applyPreset = (preset: DevicePreset) => {
    setActivePreset(preset.label);
    onChange({
      ...value,
      ...preset.values,
    });
  };

  const updateField = <K extends keyof DeviceConstraintsRequest>(
    key: K,
    fieldValue: DeviceConstraintsRequest[K]
  ) => {
    if (key !== "execution_mode" && key !== "preferred_backend") {
      setActivePreset(null);
    }
    onChange({
      ...value,
      [key]: fieldValue,
    });
  };

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-5 shadow-xl shadow-black/30 backdrop-blur-sm">
      <div className="mb-4 flex items-center justify-between border-b border-slate-800 pb-3">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-slate-100">
            Device & Constraint Profiler
          </h2>
          <p className="text-xs text-slate-400">
            Configure target hardware budgets and execution engine
          </p>
        </div>
        <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 font-mono text-[11px] text-cyan-300">
          NIST FIPS 203/204/205
        </span>
      </div>

      {/* Presets */}
      <div className="mb-5">
        <div className="mb-2 flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
          <span>Quick-Load Device Presets</span>
          <span className="font-mono text-[10px] normal-case text-slate-400">
            {activePreset ? "Preset loaded (editable)" : "Custom user profile"}
          </span>
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {DEVICE_PRESETS.map((preset) => {
            const isSelected = activePreset === preset.label;
            return (
              <button
                key={preset.label}
                type="button"
                onClick={() => applyPreset(preset)}
                className={`rounded-lg border px-3 py-2 text-left text-xs font-medium transition ${
                  isSelected
                    ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-200 shadow-sm shadow-cyan-500/10"
                    : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700 hover:bg-slate-800/60"
                }`}
                title={preset.label}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Sliders & Direct Numeric Inputs */}
      <div className="space-y-4">
        <ConstraintSliderField
          label="CPU Clock Speed"
          unit="MHz"
          icon={Cpu}
          value={value.cpu_mhz}
          min={16}
          max={5000}
          step={1}
          onChange={(next) => updateField("cpu_mhz", next)}
        />

        <ConstraintSliderField
          label="Available Crypto RAM"
          unit="KB"
          helperText={
            value.ram_kb >= 1024
              ? `${(value.ram_kb / 1024).toFixed(1)} MB`
              : undefined
          }
          icon={HardDrive}
          value={value.ram_kb}
          min={8}
          max={1048576}
          step={1}
          onChange={(next) => updateField("ram_kb", next)}
        />

        <ConstraintSliderField
          label="Max Latency Budget"
          unit="ms"
          icon={Clock}
          value={value.max_latency_ms}
          min={1}
          max={30000}
          step={0.5}
          onChange={(next) => updateField("max_latency_ms", next)}
        />

        <ConstraintSliderField
          label="Energy Budget"
          unit="mJ"
          icon={Zap}
          value={value.energy_budget_mj}
          min={0.5}
          max={1000}
          step={0.5}
          onChange={(next) => updateField("energy_budget_mj", next)}
        />

        <ConstraintSliderField
          label="Link Bandwidth"
          unit="kbps"
          helperText={
            value.bandwidth_kbps >= 1000
              ? `${(value.bandwidth_kbps / 1000).toFixed(1)} Mbps`
              : undefined
          }
          icon={Wifi}
          value={value.bandwidth_kbps}
          min={8}
          max={1000000}
          step={1}
          onChange={(next) => updateField("bandwidth_kbps", next)}
        />

        {/* NIST Security Level Segmented Control */}
        <div>
          <div className="mb-1.5 flex items-center gap-1.5 text-xs text-slate-300">
            <Shield className="h-3.5 w-3.5 text-cyan-400" />
            NIST Security Category
          </div>
          <div className="grid grid-cols-4 gap-2">
            {SECURITY_LEVELS.map((lvl) => {
              const active = value.security_level_req === lvl;
              return (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => updateField("security_level_req", lvl)}
                  className={`rounded-lg border py-1.5 font-mono text-xs font-semibold transition ${
                    active
                      ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                      : "border-slate-800 bg-slate-950/70 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  Level {lvl}
                </button>
              );
            })}
          </div>
        </div>

        {/* Operation Type & Long-Term Trust */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div>
            <div className="mb-1.5 flex items-center gap-1.5 text-xs text-slate-300">
              <Lock className="h-3.5 w-3.5 text-cyan-400" />
              Operation Type
            </div>
            <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 p-1">
              {(
                [
                  { id: "key_exchange", label: "KEM" },
                  { id: "digital_signature", label: "Signature" },
                ] as Array<{ id: OperationType; label: string }>
              ).map((op) => {
                const active = value.operation_type === op.id;
                return (
                  <button
                    key={op.id}
                    type="button"
                    onClick={() => updateField("operation_type", op.id)}
                    className={`rounded-md py-1.5 text-xs font-medium transition ${
                      active
                        ? "bg-cyan-500/20 text-cyan-200"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {op.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-col justify-end">
            <button
              type="button"
              onClick={() =>
                updateField(
                  "long_term_trust_required",
                  !value.long_term_trust_required
                )
              }
              className={`flex items-center justify-between rounded-lg border px-3 py-2 text-xs font-medium transition ${
                value.long_term_trust_required
                  ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                  : "border-slate-800 bg-slate-950/70 text-slate-400 hover:border-slate-700"
              }`}
            >
              <span>Long-Term Trust Hedge</span>
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                  value.long_term_trust_required
                    ? "bg-emerald-500/30 text-emerald-200"
                    : "bg-slate-800 text-slate-400"
                }`}
              >
                {value.long_term_trust_required ? "ON" : "OFF"}
              </span>
            </button>
          </div>
        </div>

        {/* Execution Engine Selector */}
        <div className="border-t border-slate-800 pt-4">
          <div className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-400">
            Execution Engine
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
            {(
              [
                {
                  id: "classical",
                  label: "Classical XGBoost",
                  icon: Server,
                  sub: "~4 ms local",
                },
                {
                  id: "qml_simulator",
                  label: "Hybrid QML Sim",
                  icon: Sparkles,
                  sub: "Aer statevector",
                },
                {
                  id: "ibm_qpu",
                  label: "IBM Quantum QPU",
                  icon: Atom,
                  sub: "Live V2 Runtime",
                },
              ] as Array<{
                id: ExecutionMode;
                label: string;
                icon: React.ComponentType<{ className?: string }>;
                sub: string;
              }>
            ).map((engine) => {
              const Icon = engine.icon;
              const active = value.execution_mode === engine.id;
              return (
                <button
                  key={engine.id}
                  type="button"
                  onClick={() => updateField("execution_mode", engine.id)}
                  className={`flex flex-col items-start rounded-xl border p-2.5 text-left transition ${
                    active
                      ? "border-violet-400/70 bg-violet-500/15 text-violet-100 shadow-sm shadow-violet-500/10"
                      : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs font-semibold">
                    <Icon className="h-3.5 w-3.5 text-violet-400" />
                    <span>{engine.label}</span>
                  </div>
                  <span className="mt-0.5 font-mono text-[10px] text-slate-400">
                    {engine.sub}
                  </span>
                </button>
              );
            })}
          </div>

          {value.execution_mode === "ibm_qpu" && (
            <div className="mt-3 rounded-xl border border-violet-500/30 bg-violet-950/20 p-3">
              <div className="mb-1.5 flex items-center justify-between">
                <label
                  htmlFor="ibm-backend-select"
                  className="text-xs font-medium text-violet-200"
                >
                  Target IBM QPU Backend
                </label>
                <button
                  type="button"
                  onClick={() => void loadBackends()}
                  disabled={backendsLoading}
                  className="flex items-center gap-1 text-[11px] text-violet-300 hover:text-violet-100 disabled:opacity-50"
                >
                  <RefreshCw
                    className={`h-3 w-3 ${backendsLoading ? "animate-spin" : ""}`}
                  />
                  Refresh
                </button>
              </div>
              <select
                id="ibm-backend-select"
                value={value.preferred_backend ?? ""}
                onChange={(e) =>
                  updateField(
                    "preferred_backend",
                    e.target.value ? e.target.value : null
                  )
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-slate-100 focus:border-violet-400 focus:outline-none"
              >
                <option value="">Auto-select least busy QPU</option>
                {backends.map((b) => (
                  <option key={b.name} value={b.name}>
                    {b.name} ({b.num_qubits} qubits • {b.pending_jobs} pending)
                  </option>
                ))}
              </select>
              {backendsError && (
                <p className="mt-1.5 text-[11px] text-amber-300">
                  {backendsError} (will fallback locally if unreachable)
                </p>
              )}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onSubmit}
          disabled={isSubmitting}
          className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-500 px-4 py-3 text-sm font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <Sparkles className="h-4 w-4" />
          {isSubmitting
            ? "Running Quantum / ML Pipeline..."
            : "Recommend Optimal PQC Suite"}
        </button>
      </div>
    </section>
  );
}
