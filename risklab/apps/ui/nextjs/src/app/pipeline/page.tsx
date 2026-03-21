"use client"

import { useRiskLabStore } from "@/hooks/use-risklab-store"
import { PipelineConfigForm } from "@/components/pipeline/pipeline-config-form"
import { PriceChart } from "@/components/market-data/price-chart"
import { CorrelationHeatmap } from "@/components/pipeline/correlation-heatmap"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { LinkButton } from "@/components/ui/link-button"
import { ChartWrapper } from "@/components/chart-wrapper"

export default function PipelinePage() {
  const { pricesData, transformedData, correlationData, pipelineConfig } = useRiskLabStore()

  if (!pricesData) {
    return (
      <div className="p-8 max-w-2xl mx-auto text-center space-y-4 mt-16">
        <p className="text-muted-foreground">No market data loaded yet.</p>
        <LinkButton href="/market-data">← Go to Market Data</LinkButton>
      </div>
    )
  }

  return (
    <div className="p-8 max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Pipeline</h1>
        <p className="text-muted-foreground text-sm mt-1">
          Apply resampling, outlier handling, and returns computation.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-[280px_1fr]">
        {/* Config Panel */}
        <div className="space-y-4">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">
                2 · Pipeline Config
              </CardTitle>
            </CardHeader>
            <CardContent>
              <PipelineConfigForm />
            </CardContent>
          </Card>

          {transformedData && (
            <LinkButton href="/factors" className="w-full">
              Continue to Factors →
            </LinkButton>
          )}
        </div>

        {/* Results */}
        <div className="space-y-4">
          {transformedData ? (
            <>
              {/* Summary */}
              <Card>
                <CardContent className="pt-4 flex flex-wrap gap-3 text-sm">
                  <div className="flex items-center gap-2">
                    <span className="text-muted-foreground">Shape:</span>
                    <Badge variant="secondary">
                      {transformedData.shape ? transformedData.shape.join(" × ") : "—"}
                    </Badge>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-muted-foreground">Date range:</span>
                    <span className="font-medium text-xs">
                      {transformedData.date_range
                        ? `${transformedData.date_range[0]} → ${transformedData.date_range[1]}`
                        : "—"}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-muted-foreground">Returns:</span>
                    <Badge variant="outline">
                      {pipelineConfig.returns.enabled ? pipelineConfig.returns.method : "disabled"}
                    </Badge>
                  </div>
                </CardContent>
              </Card>

              {/* Chart */}
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm">
                    {pipelineConfig.returns.enabled ? "Returns" : "Prices"} (Transformed)
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <ChartWrapper>
                    <PriceChart payload={transformedData} />
                  </ChartWrapper>
                </CardContent>
              </Card>

              {/* Correlation */}
              {correlationData && correlationData.columns.length > 1 && (
                <Card>
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm">Asset Correlation Matrix</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <CorrelationHeatmap payload={correlationData} />
                  </CardContent>
                </Card>
              )}
            </>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed text-muted-foreground text-sm">
              Configure the pipeline and click Run Pipeline.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
