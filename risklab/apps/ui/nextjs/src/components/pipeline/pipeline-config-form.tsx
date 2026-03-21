"use client"

import { useMutation } from "@tanstack/react-query"
import { Switch } from "@/components/ui/switch"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { Input } from "@/components/ui/input"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { transformPrices, correlatePrices, apiErrorMessage } from "@/lib/api"
import { useRiskLabStore } from "@/hooks/use-risklab-store"
import type {
  PipelineConfig,
  ResampleFrequency,
  ResampleHow,
  OutlierMethod,
  ReturnsMethod,
} from "@/lib/types"

export function PipelineConfigForm() {
  const {
    pricesData,
    pipelineConfig,
    setPipelineConfig,
    setTransformedData,
    setCorrelationData,
    setFactorData,
  } = useRiskLabStore()

  const cfg = pipelineConfig

  function update(partial: Partial<PipelineConfig>) {
    setPipelineConfig({ ...cfg, ...partial })
  }

  const mutation = useMutation({
    mutationFn: async () => {
      if (!pricesData) throw new Error("No price data loaded")
      const transformed = await transformPrices(pricesData, cfg)
      // Also fetch correlation if >1 symbol and returns enabled
      if (cfg.returns.enabled && pricesData.columns.length > 1) {
        const corr = await correlatePrices(transformed)
        setCorrelationData(corr)
      } else {
        setCorrelationData(null)
      }
      return transformed
    },
    onSuccess: (data) => {
      setTransformedData(data)
      setFactorData(null) // reset downstream
    },
  })

  return (
    <div className="space-y-5">
      {/* Resample */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <Label className="text-sm font-semibold">Resampling</Label>
          <Switch
            checked={cfg.resample.enabled}
            onCheckedChange={(v) => update({ resample: { ...cfg.resample, enabled: v } })}
          />
        </div>
        {cfg.resample.enabled && (
          <div className="grid grid-cols-2 gap-3 pl-1">
            <div className="space-y-1">
              <Label className="text-xs text-muted-foreground">Frequency</Label>
              <Select
                value={cfg.resample.rule}
                onValueChange={(v) =>
                  v && update({ resample: { ...cfg.resample, rule: v as ResampleFrequency } })
                }
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {["D", "W", "M", "Q", "Y"].map((r) => (
                    <SelectItem key={r} value={r}>
                      {r}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-1">
              <Label className="text-xs text-muted-foreground">Method</Label>
              <Select
                value={cfg.resample.how}
                onValueChange={(v) =>
                  v && update({ resample: { ...cfg.resample, how: v as ResampleHow } })
                }
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {["last", "mean", "first"].map((h) => (
                    <SelectItem key={h} value={h}>
                      {h}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>
        )}
      </div>

      <Separator />

      {/* Outliers */}
      <div className="space-y-3">
        <Label className="text-sm font-semibold">Outlier Handling</Label>
        <Select
          value={cfg.outliers.method}
          onValueChange={(v) =>
            v && update({ outliers: { ...cfg.outliers, method: v as OutlierMethod } })
          }
        >
          <SelectTrigger>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="none">None</SelectItem>
            <SelectItem value="winsorize">Winsorize</SelectItem>
            <SelectItem value="clip">Clip</SelectItem>
          </SelectContent>
        </Select>

        {cfg.outliers.method === "winsorize" && (
          <div className="space-y-3 pl-1">
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Lower quantile</span>
                <span>{cfg.outliers.lowerQ.toFixed(2)}</span>
              </div>
              <Slider
                min={0}
                max={0.1}
                step={0.005}
                value={[cfg.outliers.lowerQ]}
                onValueChange={(v) =>
                  update({ outliers: { ...cfg.outliers, lowerQ: v[0] } })
                }
              />
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Upper quantile</span>
                <span>{cfg.outliers.upperQ.toFixed(2)}</span>
              </div>
              <Slider
                min={0.9}
                max={1}
                step={0.005}
                value={[cfg.outliers.upperQ]}
                onValueChange={(v) =>
                  update({ outliers: { ...cfg.outliers, upperQ: v[0] } })
                }
              />
            </div>
          </div>
        )}

        {cfg.outliers.method === "clip" && (
          <div className="grid grid-cols-2 gap-3 pl-1">
            <div className="space-y-1">
              <Label className="text-xs text-muted-foreground">Clip Low</Label>
              <Input
                type="number"
                placeholder="e.g. -0.1"
                value={cfg.outliers.clipLow ?? ""}
                onChange={(e) =>
                  update({
                    outliers: {
                      ...cfg.outliers,
                      clipLow: e.target.value ? Number(e.target.value) : null,
                    },
                  })
                }
              />
            </div>
            <div className="space-y-1">
              <Label className="text-xs text-muted-foreground">Clip High</Label>
              <Input
                type="number"
                placeholder="e.g. 0.1"
                value={cfg.outliers.clipHigh ?? ""}
                onChange={(e) =>
                  update({
                    outliers: {
                      ...cfg.outliers,
                      clipHigh: e.target.value ? Number(e.target.value) : null,
                    },
                  })
                }
              />
            </div>
          </div>
        )}
      </div>

      <Separator />

      {/* Returns */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <Label className="text-sm font-semibold">Returns</Label>
          <Switch
            checked={cfg.returns.enabled}
            onCheckedChange={(v) => update({ returns: { ...cfg.returns, enabled: v } })}
          />
        </div>
        {cfg.returns.enabled && (
          <Select
            value={cfg.returns.method}
            onValueChange={(v) =>
              v && update({ returns: { ...cfg.returns, method: v as ReturnsMethod } })
            }
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="log">Log returns</SelectItem>
              <SelectItem value="simple">Simple returns</SelectItem>
            </SelectContent>
          </Select>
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
        disabled={!pricesData || mutation.isPending}
      >
        {mutation.isPending ? "Transforming…" : "Run Pipeline"}
      </Button>
    </div>
  )
}
