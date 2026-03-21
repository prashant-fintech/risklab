"use client"

import { useState } from "react"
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
import { Badge } from "@/components/ui/badge"

interface FactorTimeSeriesProps {
  payload: DataPayload
}

export function FactorTimeSeries({ payload }: FactorTimeSeriesProps) {
  const allCols = payload.columns
  const [selected, setSelected] = useState<Set<string>>(new Set(allCols.slice(0, 6)))
  const rows = payloadToChartRows(payload)
  const step = Math.ceil(rows.length / 500)
  const chartData = step > 1 ? rows.filter((_, i) => i % step === 0) : rows
  const activeCols = allCols.filter((c) => selected.has(c))

  function toggle(col: string) {
    setSelected((prev) => {
      const next = new Set(prev)
      if (next.has(col)) next.delete(col)
      else next.add(col)
      return next
    })
  }

  return (
    <div className="space-y-3">
      {/* Factor selector */}
      <div className="flex flex-wrap gap-1.5">
        {allCols.map((col, i) => (
          <button key={col} onClick={() => toggle(col)} className="focus:outline-none">
            <Badge
              variant={selected.has(col) ? "default" : "outline"}
              style={selected.has(col) ? { backgroundColor: CHART_COLORS[i % CHART_COLORS.length] } : {}}
              className="cursor-pointer text-[10px] transition-colors"
            >
              {col}
            </Badge>
          </button>
        ))}
      </div>

      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={chartData} margin={{ top: 4, right: 8, bottom: 4, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 11 }}
            tickFormatter={(v: string) => v.slice(0, 7)}
            interval="preserveStartEnd"
          />
          <YAxis tick={{ fontSize: 11 }} width={64} tickFormatter={(v: number) => v.toFixed(3)} />
          <Tooltip
            contentStyle={{ fontSize: 11 }}
            formatter={(v: number) => (v != null ? v.toFixed(4) : "—")}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          {activeCols.map((col, i) => (
            <Line
              key={col}
              type="monotone"
              dataKey={col}
              dot={false}
              strokeWidth={1.5}
              stroke={CHART_COLORS[allCols.indexOf(col) % CHART_COLORS.length]}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
