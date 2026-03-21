"use client"

import { useRiskLabStore } from "@/hooks/use-risklab-store"
import { FactorConfigForm } from "@/components/factors/factor-config-form"
import { FactorTimeSeries } from "@/components/factors/factor-timeseries"
import { FactorDistribution } from "@/components/factors/factor-distribution"
import { FactorHeatmap } from "@/components/factors/factor-heatmap"
import { FactorCorrMatrix } from "@/components/factors/factor-corr-matrix"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { LinkButton } from "@/components/ui/link-button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ChartWrapper } from "@/components/chart-wrapper"

export default function FactorsPage() {
  const { transformedData, factorData } = useRiskLabStore()

  if (!transformedData) {
    return (
      <div className="p-8 max-w-2xl mx-auto text-center space-y-4 mt-16">
        <p className="text-muted-foreground">Run the Pipeline first to compute returns data.</p>
        <LinkButton href="/pipeline">← Go to Pipeline</LinkButton>
      </div>
    )
  }

  return (
    <div className="p-8 max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Factor Analysis</h1>
        <p className="text-muted-foreground text-sm mt-1">
          Compute rolling volatility, mean, drawdown, and cross-asset correlation factors.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-[280px_1fr]">
        {/* Config */}
        <Card className="self-start">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">
              3 · Factor Config
            </CardTitle>
          </CardHeader>
          <CardContent>
            <FactorConfigForm />
          </CardContent>
        </Card>

        {/* Results */}
        <div className="space-y-4">
          {factorData ? (
            <>
              {/* Stats */}
              <div className="grid grid-cols-3 gap-3">
                <Card>
                  <CardContent className="pt-4 text-center">
                    <p className="text-2xl font-bold">{factorData.stats.total_factors}</p>
                    <p className="text-xs text-muted-foreground">Total Factors</p>
                  </CardContent>
                </Card>
                <Card>
                  <CardContent className="pt-4 text-center">
                    <p className="text-2xl font-bold">{factorData.stats.time_series_length}</p>
                    <p className="text-xs text-muted-foreground">Time Points</p>
                  </CardContent>
                </Card>
                <Card>
                  <CardContent className="pt-4 text-center">
                    <p className="text-2xl font-bold">{factorData.stats.completeness_pct}%</p>
                    <p className="text-xs text-muted-foreground">Completeness</p>
                  </CardContent>
                </Card>
              </div>

              {/* Tabs */}
              <Card>
                <CardContent className="pt-4">
                  <Tabs defaultValue="timeseries">
                    <TabsList className="mb-4">
                      <TabsTrigger value="timeseries">Time Series</TabsTrigger>
                      <TabsTrigger value="distribution">Distribution</TabsTrigger>
                      <TabsTrigger value="corr">Factor Correlation</TabsTrigger>
                      <TabsTrigger value="heatmap">Heatmap</TabsTrigger>
                    </TabsList>

                    <TabsContent value="timeseries">
                      <ChartWrapper height={340}>
                        <FactorTimeSeries payload={factorData} />
                      </ChartWrapper>
                    </TabsContent>

                    <TabsContent value="distribution">
                      <ChartWrapper height={340}>
                        <FactorDistribution payload={factorData} />
                      </ChartWrapper>
                    </TabsContent>

                    <TabsContent value="corr">
                      <FactorCorrMatrix payload={factorData} />
                    </TabsContent>

                    <TabsContent value="heatmap">
                      <FactorHeatmap payload={factorData} recentPeriods={30} />
                    </TabsContent>
                  </Tabs>
                </CardContent>
              </Card>

              {/* Latest data preview */}
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm">Latest 10 Observations</CardTitle>
                </CardHeader>
                <CardContent className="overflow-x-auto">
                  <FactorTable payload={factorData} rows={10} />
                </CardContent>
              </Card>

              {/* Export */}
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm">Export</CardTitle>
                </CardHeader>
                <CardContent className="flex gap-3">
                  <DownloadButton payload={factorData} filename="risklab_factors.csv" label="Download Factors CSV" />
                </CardContent>
              </Card>
            </>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed text-muted-foreground text-sm">
              Configure and compute factors using the panel on the left.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function FactorTable({ payload, rows }: { payload: { dates: string[]; columns: string[]; data: Record<string, (number | null)[]> }; rows: number }) {
  const n = payload.dates.length
  const start = Math.max(0, n - rows)
  const slice = payload.dates.slice(start)

  return (
    <table className="text-xs w-full border-collapse">
      <thead>
        <tr>
          <th className="border px-2 py-1 text-left font-medium bg-muted whitespace-nowrap">Date</th>
          {payload.columns.map((c) => (
            <th key={c} className="border px-2 py-1 text-right font-medium bg-muted whitespace-nowrap" title={c}>
              {c.length > 12 ? c.slice(0, 12) + "…" : c}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {slice.map((date, i) => (
          <tr key={date} className="even:bg-muted/30">
            <td className="border px-2 py-1">{date}</td>
            {payload.columns.map((c) => {
              const val = payload.data[c][start + i]
              return (
                <td key={c} className="border px-2 py-1 text-right">
                  {val != null ? val.toFixed(5) : "—"}
                </td>
              )
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function DownloadButton({ payload, filename, label }: { payload: { dates: string[]; columns: string[]; data: Record<string, (number | null)[]> }; filename: string; label: string }) {
  function handleDownload() {
    const header = ["date", ...payload.columns].join(",")
    const rows = payload.dates.map((date, i) => {
      const vals = payload.columns.map((c) => {
        const v = payload.data[c][i]
        return v != null ? v.toString() : ""
      })
      return [date, ...vals].join(",")
    })
    const csv = [header, ...rows].join("\n")
    const blob = new Blob([csv], { type: "text/csv" })
    const url = URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = filename
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <Button variant="outline" size="sm" onClick={handleDownload}>
      {label}
    </Button>
  )
}
