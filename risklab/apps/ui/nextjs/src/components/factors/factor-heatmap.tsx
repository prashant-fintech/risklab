"use client"

import type { DataPayload } from "@/lib/types"

interface FactorHeatmapProps {
  payload: DataPayload
  recentPeriods?: number
}

function normalizeColor(value: number): string {
  // -1 → red, 0 → white, +1 → blue (same as corr heatmap)
  const clamped = Math.max(-1, Math.min(1, value))
  if (clamped >= 0) {
    const t = clamped
    const r = Math.round(255 * (1 - t))
    const g = Math.round(255 * (1 - t * 0.3))
    return `rgb(${r},${g},255)`
  } else {
    const t = -clamped
    const g = Math.round(255 * (1 - t * 0.3))
    const b = Math.round(255 * (1 - t))
    return `rgb(255,${g},${b})`
  }
}

export function FactorHeatmap({ payload, recentPeriods = 30 }: FactorHeatmapProps) {
  const n = payload.dates.length
  const start = Math.max(0, n - recentPeriods)
  const dates = payload.dates.slice(start)
  const cols = payload.columns

  // Compute per-column max for normalisation
  const colMaxes: Record<string, number> = {}
  for (const col of cols) {
    const vals = (payload.data[col] ?? []).filter((v): v is number => v != null)
    colMaxes[col] = Math.max(...vals.map(Math.abs), 1e-10)
  }

  return (
    <div className="overflow-x-auto">
      <table className="text-[10px] border-collapse">
        <thead>
          <tr>
            <th className="sticky left-0 bg-background p-1 text-left text-muted-foreground font-medium min-w-[120px]">
              Factor
            </th>
            {dates.map((d) => (
              <th key={d} className="p-0.5 font-normal text-muted-foreground" style={{ minWidth: 28 }}>
                {d.slice(5)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cols.map((col) => {
            const slice = (payload.data[col] ?? []).slice(start)
            const maxVal = colMaxes[col]
            return (
              <tr key={col}>
                <td className="sticky left-0 bg-background px-2 py-0.5 font-medium text-muted-foreground truncate max-w-[120px]">
                  {col}
                </td>
                {slice.map((val, i) => {
                  const norm = val != null ? val / maxVal : 0
                  return (
                    <td
                      key={i}
                      className="h-7 border-[0.5px] border-background"
                      style={{ backgroundColor: val != null ? normalizeColor(norm) : "#f3f4f6" }}
                      title={val != null ? `${dates[i]}: ${val.toFixed(4)}` : "—"}
                    />
                  )
                })}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
