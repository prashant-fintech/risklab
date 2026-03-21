// ---------- Market Data ----------

export type PriceField = "adj_close" | "close" | "open" | "high" | "low" | "volume"
export type ResampleFrequency = "D" | "W" | "M" | "Q" | "Y"
export type ResampleHow = "mean" | "sum" | "first" | "last"
export type OutlierMethod = "winsorize" | "clip" | "none"
export type ReturnsMethod = "simple" | "log"

export interface SourceConfig {
  symbols: string[]
  startDate: string   // "YYYY-MM-DD"
  endDate: string
  field: PriceField
}

export interface ResampleConfig {
  enabled: boolean
  rule: ResampleFrequency
  how: ResampleHow
}

export interface OutlierConfig {
  method: OutlierMethod
  lowerQ: number
  upperQ: number
  clipLow: number | null
  clipHigh: number | null
}

export interface ReturnsConfig {
  enabled: boolean
  method: ReturnsMethod
}

export interface PipelineConfig {
  resample: ResampleConfig
  outliers: OutlierConfig
  returns: ReturnsConfig
}

// ---------- Data payloads (from API) ----------

export interface DataPayload {
  dates: string[]
  columns: string[]
  data: Record<string, (number | null)[]>
  shape?: [number, number]
  date_range?: [string, string]
}

export interface CorrelationPayload {
  columns: string[]
  matrix: number[][]
}

// ---------- Factors ----------

export type FactorKind = "rolling_mean" | "rolling_vol" | "rolling_corr" | "drawdown"

export interface FactorSpec {
  name: string
  kind: FactorKind
  window?: number
  benchmark?: string
  minPeriods?: number
}

export interface VolConfig {
  enabled: boolean
  window: number
  minPeriods: number
}

export interface MeanConfig {
  enabled: boolean
  window: number
}

export interface DrawdownConfig {
  enabled: boolean
}

export interface CorrConfig {
  enabled: boolean
  window: number
  benchmark: string
}

export interface FactorPanelConfig {
  vol: VolConfig
  mean: MeanConfig
  drawdown: DrawdownConfig
  corr: CorrConfig
}

export interface FactorStats {
  total_factors: number
  time_series_length: number
  completeness_pct: number
}

export interface FactorPayload extends DataPayload {
  stats: FactorStats
}

// ---------- Chart helpers ----------

/** One row of data used by Recharts */
export interface ChartRow {
  date: string
  [key: string]: number | null | string
}

export function payloadToChartRows(payload: DataPayload): ChartRow[] {
  return payload.dates.map((date, i) => {
    const row: ChartRow = { date }
    for (const col of payload.columns) {
      row[col] = payload.data[col][i] ?? null
    }
    return row
  })
}

export const CHART_COLORS = [
  "#3b82f6", // blue
  "#10b981", // emerald
  "#f59e0b", // amber
  "#8b5cf6", // violet
  "#ef4444", // red
  "#06b6d4", // cyan
  "#f97316", // orange
  "#84cc16", // lime
]
