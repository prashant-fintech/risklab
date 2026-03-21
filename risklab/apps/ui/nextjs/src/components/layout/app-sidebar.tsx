"use client"

import Link from "next/link"
import { usePathname } from "next/navigation"
import { cn } from "@/lib/utils"
import { Badge } from "@/components/ui/badge"
import { Separator } from "@/components/ui/separator"
import { useRiskLabStore } from "@/hooks/use-risklab-store"

interface NavItem {
  href: string
  label: string
  step: number
  description: string
}

const NAV_ITEMS: NavItem[] = [
  { href: "/", label: "Dashboard", step: 0, description: "Overview" },
  { href: "/market-data", label: "Market Data", step: 1, description: "Fetch prices" },
  { href: "/pipeline", label: "Pipeline", step: 2, description: "Transform data" },
  { href: "/factors", label: "Factor Analysis", step: 3, description: "Compute factors" },
  { href: "/vol", label: "Vol Models", step: 4, description: "EWMA · GARCH" },
]

export function AppSidebar() {
  const pathname = usePathname()
  const { pricesData, transformedData, factorData, volResult } = useRiskLabStore()

  function stepStatus(step: number): "done" | "active" | "locked" {
    if (step === 0) return "done"
    if (step === 1) return pricesData ? "done" : "active"
    if (step === 2) return transformedData ? "done" : pricesData ? "active" : "locked"
    if (step === 3) return factorData ? "done" : transformedData ? "active" : "locked"
    if (step === 4) return volResult ? "done" : transformedData ? "active" : "locked"
    return "locked"
  }

  return (
    <aside className="flex h-screen w-56 flex-col border-r bg-sidebar px-3 py-4 shrink-0">
      {/* Brand */}
      <div className="mb-4 px-2">
        <span className="text-lg font-bold tracking-tight">RiskLab</span>
        <p className="text-xs text-muted-foreground">Risk Factor Platform</p>
      </div>

      <Separator className="mb-4" />

      {/* Nav */}
      <nav className="flex flex-col gap-1">
        {NAV_ITEMS.map((item) => {
          const status = stepStatus(item.step)
          const isActive = pathname === item.href
          const isLocked = status === "locked"

          return (
            <Link
              key={item.href}
              href={isLocked ? "#" : item.href}
              aria-disabled={isLocked}
              className={cn(
                "group flex flex-col rounded-md px-3 py-2 text-sm transition-colors",
                isActive
                  ? "bg-primary text-primary-foreground"
                  : isLocked
                    ? "cursor-not-allowed text-muted-foreground opacity-50"
                    : "hover:bg-accent hover:text-accent-foreground",
              )}
            >
              <div className="flex items-center justify-between">
                <span className="font-medium">{item.label}</span>
                {item.step > 0 && (
                  <Badge
                    variant={
                      status === "done"
                        ? "default"
                        : status === "active"
                          ? "secondary"
                          : "outline"
                    }
                    className="h-4 px-1 text-[10px]"
                  >
                    {status === "done" ? "✓" : status === "active" ? "●" : "—"}
                  </Badge>
                )}
              </div>
              <span
                className={cn(
                  "text-xs",
                  isActive ? "text-primary-foreground/70" : "text-muted-foreground",
                )}
              >
                {item.description}
              </span>
            </Link>
          )
        })}
      </nav>

      {/* Footer */}
      <div className="mt-auto px-2 text-xs text-muted-foreground">
        <Separator className="mb-3" />
        <p>v0.1.0 · Phase 1</p>
      </div>
    </aside>
  )
}
