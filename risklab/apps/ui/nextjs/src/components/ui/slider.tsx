"use client"

import * as React from "react"
import { cn } from "@/lib/utils"

interface SliderProps {
  min?: number
  max?: number
  step?: number
  value?: number[]
  defaultValue?: number[]
  onValueChange?: (value: number[]) => void
  disabled?: boolean
  className?: string
}

function Slider({
  min = 0,
  max = 100,
  step = 1,
  value,
  defaultValue,
  onValueChange,
  disabled,
  className,
}: SliderProps) {
  const controlled = value !== undefined
  const initial = (controlled ? value : defaultValue) ?? [min]
  const [internal, setInternal] = React.useState(initial)
  const current = controlled ? value! : internal

  function handleChange(e: React.ChangeEvent<HTMLInputElement>) {
    const next = [Number(e.target.value)]
    if (!controlled) setInternal(next)
    onValueChange?.(next)
  }

  const pct = ((current[0] - min) / (max - min)) * 100

  return (
    <div className={cn("relative flex w-full touch-none items-center", className)}>
      <div className="relative h-1.5 w-full grow overflow-hidden rounded-full bg-muted">
        <div
          className="absolute h-full bg-primary rounded-full"
          style={{ width: `${pct}%` }}
        />
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={current[0]}
        disabled={disabled}
        onChange={handleChange}
        className="absolute inset-0 w-full opacity-0 cursor-pointer disabled:cursor-not-allowed"
      />
      <div
        className="absolute size-3 rounded-full border border-ring bg-white shadow ring-ring/50 transition-shadow hover:ring-3 focus-visible:ring-3"
        style={{ left: `calc(${pct}% - 6px)` }}
        aria-hidden
      />
    </div>
  )
}

export { Slider }
