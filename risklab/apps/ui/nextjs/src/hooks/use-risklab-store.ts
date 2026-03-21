import { create } from "zustand"
import type {
  SourceConfig,
  PipelineConfig,
  FactorPanelConfig,
  DataPayload,
  CorrelationPayload,
  FactorPayload,
} from "@/lib/types"

interface RiskLabState {
  // Config
  sourceConfig: SourceConfig
  pipelineConfig: PipelineConfig
  factorPanelConfig: FactorPanelConfig

  // Data
  pricesData: DataPayload | null
  transformedData: DataPayload | null
  correlationData: CorrelationPayload | null
  factorData: FactorPayload | null

  // Setters
  setSourceConfig: (cfg: SourceConfig) => void
  setPipelineConfig: (cfg: PipelineConfig) => void
  setFactorPanelConfig: (cfg: FactorPanelConfig) => void
  setPricesData: (d: DataPayload | null) => void
  setTransformedData: (d: DataPayload | null) => void
  setCorrelationData: (d: CorrelationPayload | null) => void
  setFactorData: (d: FactorPayload | null) => void

  // Reset downstream when source changes
  resetPipeline: () => void
}

const defaultSourceConfig: SourceConfig = {
  symbols: ["SPY", "QQQ", "GLD", "TLT"],
  startDate: new Date(Date.now() - 365 * 24 * 60 * 60 * 1000).toISOString().slice(0, 10),
  endDate: new Date().toISOString().slice(0, 10),
  field: "adj_close",
}

const defaultPipelineConfig: PipelineConfig = {
  resample: { enabled: false, rule: "W", how: "last" },
  outliers: { method: "none", lowerQ: 0.01, upperQ: 0.99, clipLow: null, clipHigh: null },
  returns: { enabled: true, method: "log" },
}

const defaultFactorPanelConfig: FactorPanelConfig = {
  vol: { enabled: true, window: 20, minPeriods: 10 },
  mean: { enabled: true, window: 30 },
  drawdown: { enabled: true },
  corr: { enabled: false, window: 60, benchmark: "SPY" },
}

export const useRiskLabStore = create<RiskLabState>((set) => ({
  sourceConfig: defaultSourceConfig,
  pipelineConfig: defaultPipelineConfig,
  factorPanelConfig: defaultFactorPanelConfig,

  pricesData: null,
  transformedData: null,
  correlationData: null,
  factorData: null,

  setSourceConfig: (cfg) => set({ sourceConfig: cfg }),
  setPipelineConfig: (cfg) => set({ pipelineConfig: cfg }),
  setFactorPanelConfig: (cfg) => set({ factorPanelConfig: cfg }),
  setPricesData: (d) => set({ pricesData: d }),
  setTransformedData: (d) => set({ transformedData: d }),
  setCorrelationData: (d) => set({ correlationData: d }),
  setFactorData: (d) => set({ factorData: d }),

  resetPipeline: () =>
    set({ transformedData: null, correlationData: null, factorData: null }),
}))
