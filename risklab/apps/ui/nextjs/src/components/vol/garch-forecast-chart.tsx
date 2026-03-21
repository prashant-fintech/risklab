"use client"

import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
} from "recharts"
import type { GARCHFitPayload } from "@/lib/types"

interface GARCHForecastChartProps {
  garch: GARCHFitPayload
}

export function GARCHForecastChart({ garch }: GARCHForecastChartProps) {
  const { forecast, conditional_vol } = garch

  // Last in-sample vol as the starting reference
  const lastCondVol = conditional_vol.filter((v) => v != null).slice(-1)[0] ?? 0

  const chartData = forecast.values.map((v, i) => ({
    h: i + 1,
    vol: v,
  }))

  const suffix = forecast.annualize ? " (annualised)" : " (per-period)"

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-4 text-xs text-muted-foreground">
        <span>
          Last in-sample σ: <strong className="text-foreground">{lastCondVol.toFixed(5)}</strong>
        </span>
        <span>
          1-step forecast: <strong className="text-foreground">{(forecast.values[0] ?? 0).toFixed(5)}</strong>
        </span>
        <span>
          {forecast.horizon}-step forecast: <strong className="text-foreground">{(forecast.values[forecast.values.length - 1] ?? 0).toFixed(5)}</strong>
        </span>
      </div>

      <ResponsiveContainer width="100%" height={240}>
        <AreaChart data={chartData} margin={{ top: 4, right: 8, bottom: 4, left: 8 }}>
          <defs>
            <linearGradient id="volGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%"  stopColor="#3b82f6" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis
            dataKey="h"
            tick={{ fontSize: 11 }}
            label={{ value: "Horizon (steps)", position: "insideBottom", offset: -2, fontSize: 11 }}
          />
          <YAxis
            tick={{ fontSize: 11 }}
            width={64}
            tickFormatter={(v: number) => v.toFixed(4)}
          />
          <Tooltip
            contentStyle={{ fontSize: 11 }}
            formatter={(v: number) => [v.toFixed(5), `σ${suffix}`]}
            labelFormatter={(h) => `Horizon: ${h}`}
          />
          <ReferenceLine
            y={lastCondVol}
            stroke="#94a3b8"
            strokeDasharray="4 2"
            label={{ value: "Last σ", position: "insideTopRight", fontSize: 10 }}
          />
          <Area
            type="monotone"
            dataKey="vol"
            stroke="#3b82f6"
            strokeWidth={2}
            fill="url(#volGrad)"
            dot={false}
            connectNulls
            name={`σ${suffix}`}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}
