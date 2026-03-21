"use client"

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts"
import { CHART_COLORS } from "@/lib/types"
import type { EWMAPayload, GARCHFitPayload } from "@/lib/types"

interface VolTimeSeriesChartProps {
  dates: string[]
  ewma: EWMAPayload | null
  garch: GARCHFitPayload | null
  column: string
  realized: (number | null)[]  // pre-computed realized vol proxy
}

export function VolTimeSeriesChart({
  dates,
  ewma,
  garch,
  column,
  realized,
}: VolTimeSeriesChartProps) {
  const step = Math.ceil(dates.length / 500)

  const chartData = dates
    .map((date, i) => {
      const row: Record<string, number | null | string> = { date }
      if (realized[i] != null) row["Realized (21d)"] = realized[i]
      if (ewma) {
        const v = ewma.data[column]?.[i]
        row["EWMA"] = v ?? null
      }
      if (garch) {
        row["GARCH(1,1)"] = garch.conditional_vol[i] ?? null
      }
      return row
    })
    .filter((_, i) => i % step === 0)

  const lines = [
    { key: "Realized (21d)", color: "#94a3b8", dash: "4 2" },
    { key: "EWMA",           color: CHART_COLORS[0] },
    { key: "GARCH(1,1)",     color: CHART_COLORS[4] },
  ]

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={chartData} margin={{ top: 4, right: 8, bottom: 4, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
        <XAxis
          dataKey="date"
          tick={{ fontSize: 11 }}
          tickFormatter={(v: string) => v.slice(0, 7)}
          interval="preserveStartEnd"
        />
        <YAxis
          tick={{ fontSize: 11 }}
          width={64}
          tickFormatter={(v: number) => v.toFixed(4)}
        />
        <Tooltip
          contentStyle={{ fontSize: 11 }}
          formatter={(v: number) => (v != null ? v.toFixed(5) : "—")}
        />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {lines.map(({ key, color, dash }) => (
          <Line
            key={key}
            type="monotone"
            dataKey={key}
            dot={false}
            strokeWidth={key === "Realized (21d)" ? 1 : 1.5}
            stroke={color}
            strokeDasharray={dash}
            connectNulls
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}
