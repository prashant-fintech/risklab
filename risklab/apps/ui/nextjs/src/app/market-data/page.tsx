"use client"

import { useRiskLabStore } from "@/hooks/use-risklab-store"
import { DataSourceForm } from "@/components/market-data/data-source-form"
import { PriceChart } from "@/components/market-data/price-chart"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { LinkButton } from "@/components/ui/link-button"
import { ChartWrapper } from "@/components/chart-wrapper"

export default function MarketDataPage() {
  const { pricesData, sourceConfig } = useRiskLabStore()

  return (
    <div className="p-8 max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Market Data</h1>
        <p className="text-muted-foreground text-sm mt-1">
          Fetch historical prices from Yahoo Finance.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-[280px_1fr]">
        {/* Config Panel */}
        <div className="space-y-4">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">
                1 · Data Source
              </CardTitle>
            </CardHeader>
            <CardContent>
              <DataSourceForm />
            </CardContent>
          </Card>

          {pricesData && (
            <LinkButton href="/pipeline" className="w-full">
              Continue to Pipeline →
            </LinkButton>
          )}
        </div>

        {/* Results */}
        <div className="space-y-4">
          {pricesData ? (
            <>
              {/* Summary */}
              <Card>
                <CardContent className="pt-4 flex flex-wrap gap-3 text-sm">
                  <div className="flex items-center gap-2">
                    <span className="text-muted-foreground">Symbols:</span>
                    {sourceConfig.symbols.map((s) => (
                      <Badge key={s} variant="secondary">
                        {s}
                      </Badge>
                    ))}
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-muted-foreground">Rows:</span>
                    <span className="font-medium">{pricesData.dates.length}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-muted-foreground">Field:</span>
                    <Badge variant="outline">{sourceConfig.field}</Badge>
                  </div>
                </CardContent>
              </Card>

              {/* Chart */}
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm">Raw Prices</CardTitle>
                </CardHeader>
                <CardContent>
                  <ChartWrapper>
                    <PriceChart
                      payload={pricesData}
                      title={`${sourceConfig.field} — ${pricesData.dates[0]} to ${pricesData.dates[pricesData.dates.length - 1]}`}
                    />
                  </ChartWrapper>
                </CardContent>
              </Card>

              {/* Data Preview */}
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm">Latest 5 Rows</CardTitle>
                </CardHeader>
                <CardContent className="overflow-x-auto">
                  <DataTable payload={pricesData} rows={5} />
                </CardContent>
              </Card>
            </>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed text-muted-foreground text-sm">
              Load market data using the form on the left.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function DataTable({ payload, rows }: { payload: { dates: string[]; columns: string[]; data: Record<string, (number | null)[]> }; rows: number }) {
  const n = payload.dates.length
  const slice = payload.dates.slice(Math.max(0, n - rows))
  const startIdx = Math.max(0, n - rows)

  return (
    <table className="text-xs w-full border-collapse">
      <thead>
        <tr>
          <th className="border px-2 py-1 text-left font-medium bg-muted">Date</th>
          {payload.columns.map((c) => (
            <th key={c} className="border px-2 py-1 text-right font-medium bg-muted">
              {c}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {slice.map((date, i) => (
          <tr key={date} className="even:bg-muted/30">
            <td className="border px-2 py-1 text-left">{date}</td>
            {payload.columns.map((c) => {
              const val = payload.data[c][startIdx + i]
              return (
                <td key={c} className="border px-2 py-1 text-right">
                  {val != null ? val.toFixed(4) : "—"}
                </td>
              )
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )
}
