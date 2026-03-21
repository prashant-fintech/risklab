"use client"

import { useMemo } from "react"
import { useRiskLabStore } from "@/hooks/use-risklab-store"
import { VolConfigForm } from "@/components/vol/vol-config-form"
import { VolTimeSeriesChart } from "@/components/vol/vol-timeseries-chart"
import { GARCHForecastChart } from "@/components/vol/garch-forecast-chart"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Badge } from "@/components/ui/badge"
import { LinkButton } from "@/components/ui/link-button"
import { ChartWrapper } from "@/components/chart-wrapper"

export default function VolPage() {
  const { transformedData, volResult, volModelConfig } = useRiskLabStore()

  if (!transformedData) {
    return (
      <div className="p-8 max-w-2xl mx-auto text-center space-y-4 mt-16">
        <p className="text-muted-foreground">Run the Pipeline first to compute returns data.</p>
        <LinkButton href="/pipeline">← Go to Pipeline</LinkButton>
      </div>
    )
  }

  const column = volModelConfig.column
  const { ewma, garch } = volResult ?? { ewma: null, garch: null }

  // Compute realized vol proxy (rolling 21d std) from store data
  const realized = useMemo<(number | null)[]>(() => {
    if (!transformedData) return []
    const raw = transformedData.data[column] ?? []
    const window = 21
    return raw.map((_, i) => {
      if (i < window - 1) return null
      const slice = raw.slice(i - window + 1, i + 1).filter((v): v is number => v != null)
      if (slice.length < Math.floor(window / 2)) return null
      const mean = slice.reduce((a, b) => a + b, 0) / slice.length
      const variance = slice.reduce((a, b) => a + (b - mean) ** 2, 0) / slice.length
      return Math.sqrt(variance)
    })
  }, [transformedData, column])

  return (
    <div className="p-8 max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Volatility Models</h1>
        <p className="text-muted-foreground text-sm mt-1">
          EWMA (RiskMetrics) and GARCH(1,1) conditional volatility estimation and forecasting.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-[280px_1fr]">
        {/* Config panel */}
        <Card className="self-start">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">
              4 · Vol Model Config
            </CardTitle>
          </CardHeader>
          <CardContent>
            <VolConfigForm />
          </CardContent>
        </Card>

        {/* Results */}
        <div className="space-y-4">
          {volResult ? (
            <>
              {/* Stats row */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <StatCard
                  label="Asset"
                  value={garch?.column ?? column}
                />
                <StatCard
                  label="EWMA λ"
                  value={ewma ? volModelConfig.ewma.lam.toFixed(2) : "—"}
                />
                <StatCard
                  label="α + β"
                  value={
                    garch
                      ? ((garch.params["alpha[1]"] ?? 0) + (garch.params["beta[1]"] ?? 0)).toFixed(4)
                      : "—"
                  }
                  hint="GARCH persistence"
                />
                <StatCard
                  label="QLIKE"
                  value={garch?.metrics.qlike != null ? garch.metrics.qlike.toFixed(5) : "—"}
                  hint="GARCH vs realized"
                />
              </div>

              {/* Tabs */}
              <Card>
                <CardContent className="pt-4">
                  <Tabs defaultValue="timeseries">
                    <TabsList className="mb-4">
                      <TabsTrigger value="timeseries">Conditional Vol</TabsTrigger>
                      {garch && <TabsTrigger value="forecast">Forecast</TabsTrigger>}
                      {garch && <TabsTrigger value="params">GARCH Params</TabsTrigger>}
                      {ewma && <TabsTrigger value="ewma-all">EWMA All Assets</TabsTrigger>}
                    </TabsList>

                    <TabsContent value="timeseries">
                      <p className="text-xs text-muted-foreground mb-3">
                        Conditional σ vs 21-day realized vol proxy — {column}
                      </p>
                      <ChartWrapper height={320}>
                        <VolTimeSeriesChart
                          dates={transformedData.dates}
                          ewma={ewma}
                          garch={garch}
                          column={column}
                          realized={realized}
                        />
                      </ChartWrapper>
                    </TabsContent>

                    {garch && (
                      <TabsContent value="forecast">
                        <p className="text-xs text-muted-foreground mb-3">
                          GARCH({volModelConfig.garch.p},{volModelConfig.garch.q}) multi-step ahead forecast — {column}
                        </p>
                        <ChartWrapper height={260}>
                          <GARCHForecastChart garch={garch} />
                        </ChartWrapper>
                      </TabsContent>
                    )}

                    {garch && (
                      <TabsContent value="params">
                        <GARCHParamsPanel garch={garch} />
                      </TabsContent>
                    )}

                    {ewma && (
                      <TabsContent value="ewma-all">
                        <p className="text-xs text-muted-foreground mb-3">
                          EWMA σ across all columns (λ = {volModelConfig.ewma.lam.toFixed(2)})
                        </p>
                        <ChartWrapper height={320}>
                          <VolTimeSeriesChart
                            dates={transformedData.dates}
                            ewma={ewma}
                            garch={null}
                            column={column}
                            realized={realized}
                          />
                        </ChartWrapper>
                      </TabsContent>
                    )}
                  </Tabs>
                </CardContent>
              </Card>
            </>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed text-muted-foreground text-sm">
              Configure and run vol models using the panel on the left.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------

function StatCard({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <Card>
      <CardContent className="pt-4 text-center space-y-0.5">
        <p className="text-xl font-bold">{value}</p>
        <p className="text-xs text-muted-foreground">{label}</p>
        {hint && <p className="text-[10px] text-muted-foreground/70">{hint}</p>}
      </CardContent>
    </Card>
  )
}

function GARCHParamsPanel({ garch }: { garch: import("@/lib/types").GARCHFitPayload }) {
  const { params, info_criteria, metrics } = garch
  const persistence = (params["alpha[1]"] ?? 0) + (params["beta[1]"] ?? 0)

  return (
    <div className="space-y-5">
      {/* Parameters */}
      <div>
        <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wide mb-2">
          Fitted Parameters
        </p>
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
          {Object.entries(params).map(([k, v]) => (
            <div key={k} className="rounded-md border px-3 py-2 text-center text-xs">
              <p className="text-muted-foreground font-mono">{k}</p>
              <p className="font-semibold">{v.toFixed(6)}</p>
            </div>
          ))}
          <div className="rounded-md border px-3 py-2 text-center text-xs bg-muted/30">
            <p className="text-muted-foreground font-mono">α + β</p>
            <p className="font-semibold">
              {persistence.toFixed(4)}
              {persistence > 0.99 && (
                <Badge variant="outline" className="ml-1 text-[9px]">
                  near I-GARCH
                </Badge>
              )}
            </p>
          </div>
        </div>
      </div>

      {/* Information criteria */}
      <div>
        <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wide mb-2">
          Information Criteria
        </p>
        <div className="grid grid-cols-3 gap-2">
          {[
            { label: "AIC", value: info_criteria.aic },
            { label: "BIC", value: info_criteria.bic },
            { label: "Log-Lik", value: info_criteria.loglikelihood },
          ].map(({ label, value }) => (
            <div key={label} className="rounded-md border px-3 py-2 text-center text-xs">
              <p className="text-muted-foreground">{label}</p>
              <p className="font-semibold">{value != null ? value.toFixed(2) : "—"}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Evaluation metrics */}
      <div>
        <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wide mb-2">
          Evaluation vs Realized Vol (21d proxy)
        </p>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {[
            { label: "MSE ×1e6", value: metrics.mse != null ? (metrics.mse * 1e6).toFixed(4) : "—" },
            { label: "QLIKE",    value: metrics.qlike != null ? metrics.qlike.toFixed(6) : "—" },
            { label: "Corr",     value: metrics.corr != null ? metrics.corr.toFixed(4) : "—" },
            { label: "N obs",    value: metrics.n_obs.toString() },
          ].map(({ label, value }) => (
            <div key={label} className="rounded-md border px-3 py-2 text-center text-xs">
              <p className="text-muted-foreground">{label}</p>
              <p className="font-semibold">{value}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
