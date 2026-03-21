"use client"

import { useMemo } from "react"
import type { DataPayload } from "@/lib/types"

interface FactorCorrMatrixProps {
  payload: DataPayload
}

function corrColor(value: number): string {
  const clamped = Math.max(-1, Math.min(1, value))
  if (clamped >= 0) {
    const t = clamped
    return `rgb(${Math.round(255 * (1 - t))},${Math.round(255 * (1 - t * 0.3))},255)`
  } else {
    const t = -clamped
    return `rgb(255,${Math.round(255 * (1 - t * 0.3))},${Math.round(255 * (1 - t))})`
  }
}

export function FactorCorrMatrix({ payload }: FactorCorrMatrixProps) {
  const { columns, data } = payload

  const matrix = useMemo(() => {
    // Build correlation matrix from columns data
    const arrays = columns.map((c) =>
      (data[c] ?? []).filter((v): v is number => v != null),
    )
    const n = columns.length
    const result: number[][] = Array.from({ length: n }, () => Array(n).fill(0))

    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const xi = arrays[i]
        const xj = arrays[j]
        const len = Math.min(xi.length, xj.length)
        if (len === 0) { result[i][j] = result[j][i] = 0; continue }
        const mi = xi.slice(0, len).reduce((a, b) => a + b, 0) / len
        const mj = xj.slice(0, len).reduce((a, b) => a + b, 0) / len
        let num = 0, di = 0, dj = 0
        for (let k = 0; k < len; k++) {
          const a = xi[k] - mi, b = xj[k] - mj
          num += a * b; di += a * a; dj += b * b
        }
        const corr = di === 0 || dj === 0 ? (i === j ? 1 : 0) : num / Math.sqrt(di * dj)
        result[i][j] = result[j][i] = corr
      }
    }
    return result
  }, [columns, data])

  if (columns.length < 2) {
    return <p className="text-sm text-muted-foreground">Need at least 2 factors.</p>
  }

  return (
    <div className="overflow-x-auto">
      <table className="text-[10px] border-collapse mx-auto">
        <thead>
          <tr>
            <th className="p-1" />
            {columns.map((c) => (
              <th key={c} className="p-1 font-medium text-muted-foreground max-w-[80px] truncate" title={c}>
                {c.length > 10 ? c.slice(0, 10) + "…" : c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, ri) => (
            <tr key={columns[ri]}>
              <th className="p-1 font-medium text-right text-muted-foreground max-w-[80px] truncate" title={columns[ri]}>
                {columns[ri].length > 10 ? columns[ri].slice(0, 10) + "…" : columns[ri]}
              </th>
              {row.map((val, ci) => (
                <td
                  key={ci}
                  className="w-12 h-10 text-center border"
                  style={{ backgroundColor: corrColor(val), color: "#111" }}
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
