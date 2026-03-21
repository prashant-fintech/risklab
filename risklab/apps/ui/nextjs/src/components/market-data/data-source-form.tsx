"use client"

import { useState } from "react"
import { useMutation } from "@tanstack/react-query"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { fetchPrices, apiErrorMessage } from "@/lib/api"
import { useRiskLabStore } from "@/hooks/use-risklab-store"
import type { PriceField, SourceConfig } from "@/lib/types"

const FIELDS: { value: PriceField; label: string }[] = [
  { value: "adj_close", label: "Adj Close" },
  { value: "close", label: "Close" },
  { value: "open", label: "Open" },
  { value: "high", label: "High" },
  { value: "low", label: "Low" },
  { value: "volume", label: "Volume" },
]

export function DataSourceForm() {
  const { sourceConfig, setSourceConfig, setPricesData, resetPipeline } = useRiskLabStore()

  const [tickersInput, setTickersInput] = useState(sourceConfig.symbols.join(", "))
  const [startDate, setStartDate] = useState(sourceConfig.startDate)
  const [endDate, setEndDate] = useState(sourceConfig.endDate)
  const [field, setField] = useState<PriceField>(sourceConfig.field)
  const [error, setError] = useState<string | null>(null)

  const mutation = useMutation({
    mutationFn: (cfg: SourceConfig) => fetchPrices(cfg),
    onSuccess: (data) => {
      setPricesData(data)
      resetPipeline()
      setError(null)
    },
    onError: (err) => {
      setError(apiErrorMessage(err))
    },
  })

  function handleLoad() {
    const symbols = tickersInput
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter(Boolean)
    if (symbols.length === 0) {
      setError("Enter at least one ticker symbol.")
      return
    }
    const cfg: SourceConfig = { symbols, startDate, endDate, field }
    setSourceConfig(cfg)
    mutation.mutate(cfg)
  }

  return (
    <div className="space-y-4">
      {/* Symbols */}
      <div className="space-y-1.5">
        <Label htmlFor="symbols">Tickers (comma-separated)</Label>
        <Input
          id="symbols"
          placeholder="SPY, QQQ, GLD, TLT"
          value={tickersInput}
          onChange={(e) => setTickersInput(e.target.value)}
        />
      </div>

      {/* Dates */}
      <div className="grid grid-cols-2 gap-3">
        <div className="space-y-1.5">
          <Label htmlFor="start">Start Date</Label>
          <Input
            id="start"
            type="date"
            value={startDate}
            onChange={(e) => setStartDate(e.target.value)}
          />
        </div>
        <div className="space-y-1.5">
          <Label htmlFor="end">End Date</Label>
          <Input
            id="end"
            type="date"
            value={endDate}
            onChange={(e) => setEndDate(e.target.value)}
          />
        </div>
      </div>

      {/* Field */}
      <div className="space-y-1.5">
        <Label>Price Field</Label>
        <Select value={field} onValueChange={(v) => v && setField(v as PriceField)}>
          <SelectTrigger>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {FIELDS.map((f) => (
              <SelectItem key={f.value} value={f.value}>
                {f.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      {/* Error */}
      {error && <p className="text-sm text-destructive">{error}</p>}

      {/* Submit */}
      <Button className="w-full" onClick={handleLoad} disabled={mutation.isPending}>
        {mutation.isPending ? "Loading…" : "Load Market Data"}
      </Button>
    </div>
  )
}
