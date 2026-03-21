import axios, { type AxiosError } from "axios"

/** Extract a human-readable message from an axios error. */
export function apiErrorMessage(err: unknown): string {
  const axErr = err as AxiosError<{ detail?: string }>
  if (axErr.response?.data?.detail) return axErr.response.data.detail
  if (axErr.message) return axErr.message
  return String(err)
}
import type {
  SourceConfig,
  PipelineConfig,
  DataPayload,
  CorrelationPayload,
  FactorSpec,
  FactorPayload,
  EWMAPayload,
  GARCHFitPayload,
  VolModelConfig,
} from "@/lib/types"

const api = axios.create({
  baseURL: process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000",
  headers: { "Content-Type": "application/json" },
  timeout: 60_000,
})

// ---------- Market Data ----------

export async function fetchPrices(cfg: SourceConfig): Promise<DataPayload> {
  const { data } = await api.post("/api/v1/market-data/prices", {
    symbols: cfg.symbols,
    start_date: cfg.startDate,
    end_date: cfg.endDate,
    field: cfg.field,
  })
  return data
}

export async function transformPrices(
  payload: DataPayload,
  pipeline: PipelineConfig,
): Promise<DataPayload> {
  const body: Record<string, unknown> = {
    dates: payload.dates,
    columns: payload.columns,
    data: payload.data,
    returns: {
      enabled: pipeline.returns.enabled,
      method: pipeline.returns.method,
    },
  }

  if (pipeline.resample.enabled) {
    body.resample = {
      rule: pipeline.resample.rule,
      how: pipeline.resample.how,
    }
  }

  if (pipeline.outliers.method !== "none") {
    body.outliers = {
      method: pipeline.outliers.method,
      lower_q: pipeline.outliers.lowerQ,
      upper_q: pipeline.outliers.upperQ,
      clip_low: pipeline.outliers.clipLow,
      clip_high: pipeline.outliers.clipHigh,
    }
  }

  const { data } = await api.post("/api/v1/market-data/transform", body)
  return data
}

export async function correlatePrices(payload: DataPayload): Promise<CorrelationPayload> {
  const { data } = await api.post("/api/v1/market-data/correlate", {
    dates: payload.dates,
    columns: payload.columns,
    data: payload.data,
  })
  return data
}

// ---------- Factors ----------

export async function computeFactors(
  payload: DataPayload,
  factors: FactorSpec[],
): Promise<FactorPayload> {
  const { data } = await api.post("/api/v1/factors/compute", {
    dates: payload.dates,
    columns: payload.columns,
    data: payload.data,
    factors: factors.map((f) => ({
      name: f.name,
      kind: f.kind,
      window: f.window ?? null,
      benchmark: f.benchmark ?? null,
      min_periods: f.minPeriods ?? null,
    })),
  })
  return data
}

// ---------- Volatility Models ----------

export async function computeEWMA(
  payload: DataPayload,
  cfg: VolModelConfig["ewma"],
): Promise<EWMAPayload> {
  const { data } = await api.post("/api/v1/vol/ewma", {
    dates: payload.dates,
    columns: payload.columns,
    data: payload.data,
    lam: cfg.lam,
    annualize: cfg.annualize,
  })
  return data
}

export async function fitGARCH(
  payload: DataPayload,
  cfg: VolModelConfig,
): Promise<GARCHFitPayload> {
  const { data } = await api.post("/api/v1/vol/garch/fit", {
    dates: payload.dates,
    columns: payload.columns,
    data: payload.data,
    column: cfg.column,
    p: cfg.garch.p,
    q: cfg.garch.q,
    dist: cfg.garch.dist,
    horizon: cfg.garch.horizon,
    annualize: cfg.garch.annualize,
    eval_window: cfg.garch.evalWindow,
  })
  return data
}

// ---------- Health ----------

export async function getHealth(): Promise<{ status: string; version: string }> {
  const { data } = await api.get("/health")
  return data
}
