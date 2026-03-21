import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { LinkButton } from "@/components/ui/link-button"

const PIPELINE_STEPS = [
  {
    step: "01",
    href: "/market-data",
    title: "Market Data",
    description:
      "Fetch historical prices from Yahoo Finance for any set of tickers. Configure the date range and price field.",
    badge: "Source",
    color: "text-blue-600",
  },
  {
    step: "02",
    href: "/pipeline",
    title: "Pipeline",
    description:
      "Apply resampling (D/W/M/Q/Y), outlier handling (winsorize/clip), and compute log or simple returns.",
    badge: "Transform",
    color: "text-emerald-600",
  },
  {
    step: "03",
    href: "/factors",
    title: "Factor Analysis",
    description:
      "Compute risk factors: rolling volatility, rolling mean, drawdown series, and rolling cross-asset correlation.",
    badge: "Compute",
    color: "text-violet-600",
  },
]

const FEATURES = [
  { label: "Market Data Core", status: "Phase 1 ✓" },
  { label: "Risk Factor Store", status: "Phase 1 ✓" },
  { label: "Business Calendars", status: "Phase 1 ✓" },
  { label: "Volatility Models (EWMA/GARCH)", status: "Upcoming" },
  { label: "VaR / ES Engines", status: "Upcoming" },
  { label: "Backtesting Framework", status: "Upcoming" },
]

export default function DashboardPage() {
  return (
    <div className="p-8 max-w-4xl mx-auto space-y-8">
      {/* Hero */}
      <div className="space-y-2">
        <h1 className="text-3xl font-bold tracking-tight">RiskLab Explorer</h1>
        <p className="text-muted-foreground text-lg">
          Market Data &amp; Risk Factor Pipeline — Phase 1
        </p>
        <p className="text-sm text-muted-foreground max-w-2xl">
          A modular quantitative finance platform. Follow the three-step pipeline below to fetch
          market data, apply transforms, and compute risk factors.
        </p>
      </div>

      {/* Pipeline Steps */}
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Pipeline</h2>
        <div className="grid gap-4 sm:grid-cols-3">
          {PIPELINE_STEPS.map((s) => (
            <Card key={s.step} className="flex flex-col">
              <CardHeader className="pb-2">
                <div className="flex items-start justify-between">
                  <span className={`text-3xl font-black ${s.color}`}>{s.step}</span>
                  <Badge variant="secondary">{s.badge}</Badge>
                </div>
                <CardTitle className="text-base">{s.title}</CardTitle>
              </CardHeader>
              <CardContent className="flex flex-col flex-1 gap-4">
                <CardDescription className="flex-1">{s.description}</CardDescription>
                <LinkButton href={s.href} size="sm" variant="outline" className="w-full">
                  Open →
                </LinkButton>
              </CardContent>
            </Card>
          ))}
        </div>
      </section>

      {/* Feature Roadmap */}
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Roadmap</h2>
        <div className="grid gap-2 sm:grid-cols-2">
          {FEATURES.map((f) => (
            <div
              key={f.label}
              className="flex items-center justify-between rounded-md border px-4 py-3 text-sm"
            >
              <span>{f.label}</span>
              <Badge variant={f.status.includes("✓") ? "default" : "outline"}>{f.status}</Badge>
            </div>
          ))}
        </div>
      </section>

      {/* Quick Start */}
      <section>
        <Card className="bg-muted/40">
          <CardHeader>
            <CardTitle className="text-base">Quick Start</CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-muted-foreground space-y-1">
            <p>
              1. Go to <strong>Market Data</strong> — enter tickers like{" "}
              <code className="rounded bg-muted px-1">SPY, QQQ, GLD, TLT</code> and click Load.
            </p>
            <p>
              2. Go to <strong>Pipeline</strong> — enable weekly resampling + log returns, click
              Transform.
            </p>
            <p>
              3. Go to <strong>Factor Analysis</strong> — enable rolling vol and drawdown, click
              Compute.
            </p>
          </CardContent>
        </Card>
      </section>
    </div>
  )
}
