"use client"

import { useMutation } from "@tanstack/react-query"
import { Switch } from "@/components/ui/switch"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { computeEWMA, fitGARCH, apiErrorMessage } from "@/lib/api"
import { useRiskLabStore } from "@/hooks/use-risklab-store"
import type { VolModelConfig, VolResult } from "@/lib/types"

export function VolConfigForm() {
  const {
    transformedData,
    volModelConfig,
    setVolModelConfig,
    setVolResult,
  } = useRiskLabStore()

  const cfg = volModelConfig

  function update(partial: Partial<VolModelConfig>) {
    setVolModelConfig({ ...cfg, ...partial })
  }

  const columns = transformedData?.columns ?? []

  const mutation = useMutation({
    mutationFn: async (): Promise<VolResult> => {
      if (!transformedData) throw new Error("No transformed data available")
      if (!cfg.ewma.enabled && !cfg.garch.enabled)
        throw new Error("Enable at least one model (EWMA or GARCH).")

      const [ewmaResult, garchResult] = await Promise.all([
        cfg.ewma.enabled ? computeEWMA(transformedData, cfg.ewma) : Promise.resolve(null),
        cfg.garch.enabled ? fitGARCH(transformedData, cfg) : Promise.resolve(null),
      ])

      return { ewma: ewmaResult, garch: garchResult }
    },
    onSuccess: (data) => setVolResult(data),
  })

  return (
    <div className="space-y-5">
      {/* Column selector */}
      <div className="space-y-2">
        <Label className="text-sm font-semibold">Asset Column</Label>
        <Select
          value={cfg.column}
          onValueChange={(v) => v && update({ column: v })}
        >
          <SelectTrigger>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {columns.map((c) => (
              <SelectItem key={c} value={c}>
                {c}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <p className="text-xs text-muted-foreground">
          GARCH fits to a single series. EWMA runs on all columns.
        </p>
      </div>

      <Separator />

      {/* EWMA */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <Label className="text-sm font-semibold">EWMA (RiskMetrics)</Label>
          <Switch
            checked={cfg.ewma.enabled}
            onCheckedChange={(v) => update({ ewma: { ...cfg.ewma, enabled: v } })}
          />
        </div>
        {cfg.ewma.enabled && (
          <div className="space-y-3 pl-1">
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Decay λ</span>
                <span>{cfg.ewma.lam.toFixed(2)}</span>
              </div>
              <Slider
                min={50}
                max={99}
                step={1}
                value={[Math.round(cfg.ewma.lam * 100)]}
                onValueChange={(v) => update({ ewma: { ...cfg.ewma, lam: v[0] / 100 } })}
              />
              <p className="text-xs text-muted-foreground">
                0.94 = daily RiskMetrics · 0.97 = monthly
              </p>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-muted-foreground">Annualise (×√252)</span>
              <Switch
                checked={cfg.ewma.annualize}
                onCheckedChange={(v) => update({ ewma: { ...cfg.ewma, annualize: v } })}
              />
            </div>
          </div>
        )}
      </div>

      <Separator />

      {/* GARCH */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <Label className="text-sm font-semibold">GARCH(p, q)</Label>
          <Switch
            checked={cfg.garch.enabled}
            onCheckedChange={(v) => update({ garch: { ...cfg.garch, enabled: v } })}
          />
        </div>
        {cfg.garch.enabled && (
          <div className="space-y-3 pl-1">
            {/* p */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>ARCH lag p</span>
                <span>{cfg.garch.p}</span>
              </div>
              <Slider
                min={1}
                max={3}
                step={1}
                value={[cfg.garch.p]}
                onValueChange={(v) => update({ garch: { ...cfg.garch, p: v[0] } })}
              />
            </div>
            {/* q */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>GARCH lag q</span>
                <span>{cfg.garch.q}</span>
              </div>
              <Slider
                min={1}
                max={3}
                step={1}
                value={[cfg.garch.q]}
                onValueChange={(v) => update({ garch: { ...cfg.garch, q: v[0] } })}
              />
            </div>
            {/* dist */}
            <div className="space-y-1">
              <Label className="text-xs text-muted-foreground">Innovation distribution</Label>
              <Select
                value={cfg.garch.dist}
                onValueChange={(v) => v && update({ garch: { ...cfg.garch, dist: v as typeof cfg.garch.dist } })}
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="normal">Normal</SelectItem>
                  <SelectItem value="t">Student-t</SelectItem>
                  <SelectItem value="skewt">Skewed-t</SelectItem>
                  <SelectItem value="ged">GED</SelectItem>
                </SelectContent>
              </Select>
            </div>
            {/* horizon */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Forecast horizon</span>
                <span>{cfg.garch.horizon}d</span>
              </div>
              <Slider
                min={1}
                max={63}
                step={1}
                value={[cfg.garch.horizon]}
                onValueChange={(v) => update({ garch: { ...cfg.garch, horizon: v[0] } })}
              />
            </div>
            {/* annualize */}
            <div className="flex items-center justify-between text-xs">
              <span className="text-muted-foreground">Annualise (×√252)</span>
              <Switch
                checked={cfg.garch.annualize}
                onCheckedChange={(v) => update({ garch: { ...cfg.garch, annualize: v } })}
              />
            </div>
          </div>
        )}
      </div>

      {mutation.isError && (
        <p className="text-sm text-destructive break-words">
          {apiErrorMessage(mutation.error)}
        </p>
      )}

      <Button
        className="w-full"
        onClick={() => mutation.mutate()}
        disabled={!transformedData || mutation.isPending}
      >
        {mutation.isPending ? "Computing…" : "Run Vol Models"}
      </Button>
    </div>
  )
}
