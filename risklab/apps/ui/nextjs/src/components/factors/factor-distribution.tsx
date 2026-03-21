"use client"

import { useState, useMemo } from "react"
import { BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer } from "recharts"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { CHART_COLORS } from "@/lib/types"
import type { DataPayload } from "@/lib/types"

interface FactorDistributionProps {
  payload: DataPayload
}

function buildHistogram(values: number[], bins = 40) {
  const finite = values.filter(isFinite)
  if (finite.length === 0) return []
  const min = Math.min(...finite)
  const max = Math.max(...finite)
  const width = (max - min) / bins || 1
  const counts = Array(bins).fill(0)
  for (const v of finite) {
    const idx = Math.min(bins - 1, Math.floor((v - min) / width))
    counts[idx]++
  }
  return counts.map((count, i) => ({
    bin: (min + i * width + width / 2).toFixed(4),
    count,
  }))
}

function stat(values: number[], fn: (arr: number[]) => number) {
  const finite = values.filter(isFinite)
  return finite.length > 0 ? fn(finite) : NaN
}
const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length
const std = (a: number[]) => {
  const m = mean(a)
  return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length)
}
const skew = (a: number[]) => {
  const m = mean(a)
  const s = std(a)
  if (s === 0) return 0
  return a.reduce((acc, v) => acc + ((v - m) / s) ** 3, 0) / a.length
}
const kurt = (a: number[]) => {
  const m = mean(a)
  const s = std(a)
  if (s === 0) return 0
  return a.reduce((acc, v) => acc + ((v - m) / s) ** 4, 0) / a.length - 3
}

export function FactorDistribution({ payload }: FactorDistributionProps) {
  const [selected, setSelected] = useState(payload.columns[0] ?? "")
  const colIdx = payload.columns.indexOf(selected)

  const values = useMemo(() => {
    if (colIdx < 0) return []
    return (payload.data[selected] ?? []).filter((v): v is number => v != null)
  }, [selected, colIdx, payload.data])

  const histData = useMemo(() => buildHistogram(values), [values])

  const stats = useMemo(
    () => ({
      mean: stat(values, mean),
      std: stat(values, std),
      skewness: stat(values, skew),
      kurtosis: stat(values, kurt),
    }),
    [values],
  )

  const color = CHART_COLORS[colIdx % CHART_COLORS.length]

  return (
    <div className="space-y-4">
      <Select value={selected} onValueChange={(v) => v && setSelected(v)}>
        <SelectTrigger className="w-56">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {payload.columns.map((c) => (
            <SelectItem key={c} value={c}>
              {c}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>

      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={histData} margin={{ top: 4, right: 8, bottom: 4, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis dataKey="bin" tick={{ fontSize: 10 }} interval="preserveStartEnd" />
          <YAxis tick={{ fontSize: 10 }} />
          <Tooltip contentStyle={{ fontSize: 11 }} />
          <Bar dataKey="count" fill={color} radius={[2, 2, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>

      <div className="grid grid-cols-4 gap-3 text-center text-xs">
        {Object.entries(stats).map(([k, v]) => (
          <div key={k} className="rounded-md border px-2 py-2">
            <p className="text-muted-foreground capitalize">{k}</p>
            <p className="font-semibold">{isFinite(v) ? v.toFixed(4) : "—"}</p>
          </div>
        ))}
      </div>
    </div>
  )
}
