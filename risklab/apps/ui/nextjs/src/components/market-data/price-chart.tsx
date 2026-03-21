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
} from "recharts"
import { CHART_COLORS, payloadToChartRows } from "@/lib/types"
import type { DataPayload } from "@/lib/types"

interface PriceChartProps {
  payload: DataPayload
  title?: string
  height?: number
}

export function PriceChart({ payload, title = "Prices", height = 320 }: PriceChartProps) {
  const rows = payloadToChartRows(payload)

  // Thin the data for performance: show at most 500 points
  const step = Math.ceil(rows.length / 500)
  const chartData = step > 1 ? rows.filter((_, i) => i % step === 0) : rows

  return (
    <div className="space-y-2">
      {title && <p className="text-sm font-medium text-muted-foreground">{title}</p>}
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={chartData} margin={{ top: 4, right: 8, bottom: 4, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 11 }}
            tickFormatter={(v: string) => v.slice(0, 7)}
            interval="preserveStartEnd"
          />
          <YAxis tick={{ fontSize: 11 }} width={60} />
          <Tooltip
            contentStyle={{ fontSize: 12 }}
            formatter={(value: number) => (value != null ? value.toFixed(4) : "—")}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {payload.columns.map((col, i) => (
            <Line
              key={col}
              type="monotone"
              dataKey={col}
              dot={false}
              strokeWidth={1.5}
              stroke={CHART_COLORS[i % CHART_COLORS.length]}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
