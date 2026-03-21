"use client"

import { useEffect, useState } from "react"

interface ChartWrapperProps {
  children: React.ReactNode
  height?: number
}

/**
 * Renders children only after client-side hydration.
 * Required for Recharts components that read DOM dimensions (ResponsiveContainer).
 */
export function ChartWrapper({ children, height = 320 }: ChartWrapperProps) {
  const [mounted, setMounted] = useState(false)
  useEffect(() => { setMounted(true) }, [])

  if (!mounted) {
    return (
      <div
        className="w-full animate-pulse rounded-md bg-muted"
        style={{ height }}
        aria-hidden
      />
    )
  }

  return <>{children}</>
}
