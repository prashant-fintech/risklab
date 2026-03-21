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
import { computeFactors, apiErrorMessage } from "@/lib/api"
import { useRiskLabStore } from "@/hooks/use-risklab-store"
import type { FactorSpec, FactorPanelConfig } from "@/lib/types"

export function FactorConfigForm() {
  const {
    transformedData,
    sourceConfig,
    factorPanelConfig,
    setFactorPanelConfig,
    setFactorData,
  } = useRiskLabStore()

  const cfg = factorPanelConfig
  const symbols = sourceConfig.symbols

  function update(partial: Partial<FactorPanelConfig>) {
    setFactorPanelConfig({ ...cfg, ...partial })
  }

  const mutation = useMutation({
    mutationFn: async () => {
      if (!transformedData) throw new Error("No transformed data")

      const specs: FactorSpec[] = []

      if (cfg.vol.enabled) {
        specs.push({
          name: `vol_${cfg.vol.window}d`,
          kind: "rolling_vol",
          window: cfg.vol.window,
          minPeriods: cfg.vol.minPeriods,
        })
      }

      if (cfg.mean.enabled) {
        specs.push({
          name: `mean_${cfg.mean.window}d`,
          kind: "rolling_mean",
          window: cfg.mean.window,
        })
      }

      if (cfg.drawdown.enabled) {
        specs.push({ name: "drawdown", kind: "drawdown" })
      }

      if (cfg.corr.enabled && symbols.length > 1 && cfg.corr.benchmark) {
        specs.push({
          name: `corr_${cfg.corr.benchmark.toLowerCase()}_${cfg.corr.window}d`,
          kind: "rolling_corr",
          window: cfg.corr.window,
          benchmark: cfg.corr.benchmark,
        })
      }

      if (specs.length === 0) throw new Error("Enable at least one factor.")
      return computeFactors(transformedData, specs)
    },
    onSuccess: (data) => setFactorData(data),
  })

  return (
    <div className="space-y-5">
      {/* Rolling Vol */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <Label className="text-sm font-semibold">Rolling Volatility</Label>
          <Switch
            checked={cfg.vol.enabled}
            onCheckedChange={(v) => update({ vol: { ...cfg.vol, enabled: v } })}
          />
        </div>
        {cfg.vol.enabled && (
          <div className="space-y-3 pl-1">
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Window</span>
                <span>{cfg.vol.window}d</span>
              </div>
              <Slider
                min={5}
                max={60}
                step={1}
                value={[cfg.vol.window]}
                onValueChange={(v) => update({ vol: { ...cfg.vol, window: v[0] } })}
              />
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Min periods</span>
                <span>{cfg.vol.minPeriods}</span>
              </div>
              <Slider
                min={1}
                max={cfg.vol.window}
                step={1}
                value={[cfg.vol.minPeriods]}
                onValueChange={(v) => update({ vol: { ...cfg.vol, minPeriods: v[0] } })}
              />
            </div>
          </div>
        )}
      </div>

      <Separator />

      {/* Rolling Mean */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <Label className="text-sm font-semibold">Rolling Mean</Label>
          <Switch
            checked={cfg.mean.enabled}
            onCheckedChange={(v) => update({ mean: { ...cfg.mean, enabled: v } })}
          />
        </div>
        {cfg.mean.enabled && (
          <div className="space-y-1 pl-1">
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>Window</span>
              <span>{cfg.mean.window}d</span>
            </div>
            <Slider
              min={5}
              max={60}
              step={1}
              value={[cfg.mean.window]}
              onValueChange={(v) => update({ mean: { ...cfg.mean, window: v[0] } })}
            />
          </div>
        )}
      </div>

      <Separator />

      {/* Drawdown */}
      <div className="flex items-center justify-between">
        <div>
          <Label className="text-sm font-semibold">Drawdown</Label>
          <p className="text-xs text-muted-foreground">Cumulative drawdown series</p>
        </div>
        <Switch
          checked={cfg.drawdown.enabled}
          onCheckedChange={(v) => update({ drawdown: { enabled: v } })}
        />
      </div>

      <Separator />

      {/* Rolling Correlation */}
      {symbols.length > 1 && (
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <Label className="text-sm font-semibold">Rolling Correlation</Label>
            <Switch
              checked={cfg.corr.enabled}
              onCheckedChange={(v) => update({ corr: { ...cfg.corr, enabled: v } })}
            />
          </div>
          {cfg.corr.enabled && (
            <div className="space-y-3 pl-1">
              <div className="space-y-1">
                <Label className="text-xs text-muted-foreground">Benchmark</Label>
                <Select
                  value={cfg.corr.benchmark}
                  onValueChange={(v) => update({ corr: { ...cfg.corr, benchmark: v ?? cfg.corr.benchmark } })}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {symbols.map((s) => (
                      <SelectItem key={s} value={s}>
                        {s}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>Window</span>
                  <span>{cfg.corr.window}d</span>
                </div>
                <Slider
                  min={10}
                  max={90}
                  step={5}
                  value={[cfg.corr.window]}
                  onValueChange={(v) => update({ corr: { ...cfg.corr, window: v[0] } })}
                />
              </div>
            </div>
          )}
        </div>
      )}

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
        {mutation.isPending ? "Computing…" : "Compute Factors"}
      </Button>
    </div>
  )
}
