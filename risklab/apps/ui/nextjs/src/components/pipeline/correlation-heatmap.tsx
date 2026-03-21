"use client"

import type { CorrelationPayload } from "@/lib/types"

interface CorrelationHeatmapProps {
  payload: CorrelationPayload
}

function corrColor(value: number): string {
  // Red (negative) → White → Blue (positive)
  const clamped = Math.max(-1, Math.min(1, value))
  if (clamped >= 0) {
    const t = clamped
    const r = Math.round(255 * (1 - t))
    const g = Math.round(255 * (1 - t * 0.3))
    const b = 255
    return `rgb(${r},${g},${b})`
  } else {
    const t = -clamped
    const r = 255
    const g = Math.round(255 * (1 - t * 0.3))
    const b = Math.round(255 * (1 - t))
    return `rgb(${r},${g},${b})`
  }
}

export function CorrelationHeatmap({ payload }: CorrelationHeatmapProps) {
  const { columns, matrix } = payload

  return (
    <div className="overflow-x-auto">
      <table className="text-xs border-collapse mx-auto">
        <thead>
          <tr>
            <th className="p-1" />
            {columns.map((c) => (
              <th key={c} className="p-2 font-medium text-center text-muted-foreground">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, ri) => (
            <tr key={columns[ri]}>
              <th className="p-2 font-medium text-right text-muted-foreground pr-3">
                {columns[ri]}
              </th>
              {row.map((val, ci) => (
                <td
                  key={ci}
                  className="w-16 h-12 text-center font-medium border"
                  style={{ backgroundColor: corrColor(val), color: Math.abs(val) > 0.5 ? "#111" : "#333" }}
                >
                  {val.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
