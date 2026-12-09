"use client"

import { CheckCircle2, Plane, Ship, TrendingDown, TrendingUp } from "lucide-react"
import { useState } from "react"
import { Slider } from "@/components/ui/slider"
import { useScenario } from "@/hooks/use-control-tower-data"
import { formatCurrency, formatNumber, type TranslationKey } from "@/lib/i18n"
import type { CostBreakdown } from "@/lib/types"
import { useDashboard } from "./dashboard-provider"

const firstValue = (value: number | readonly number[]) => (Array.isArray(value) ? value[0] : (value as number))

export function SimulatorView() {
  const { t, lang } = useDashboard()
  const [extraDelay, setExtraDelay] = useState(6)
  const [surge, setSurge] = useState(1.3)
  const [airShare, setAirShare] = useState(30)
  const { data } = useScenario(extraDelay, surge, airShare)

  return (
    <div className="flex flex-col gap-4">
      <section className="flex flex-col gap-5 rounded-lg border border-border bg-card p-4 md:p-5">
        <div className="flex flex-col gap-1">
          <h2 className="text-lg font-semibold text-balance">{t("sim.title")}</h2>
          <p className="text-sm leading-relaxed text-muted-foreground text-pretty">{t("sim.subtitle")}</p>
        </div>
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          <ScenarioSlider id="delay" label={t("sim.delay")} display={`+${extraDelay} ${t("days")}`} min={0} max={14} step={1} value={extraDelay} onChange={setExtraDelay} minLabel="0" maxLabel={`+14 ${t("daysShort")}`} />
          <ScenarioSlider id="surge" label={t("sim.surge")} display={`${formatNumber(lang, surge, 1)}x`} min={1} max={2.5} step={0.1} value={surge} onChange={(v) => setSurge(Math.round(v * 10) / 10)} minLabel="1.0x" maxLabel="2.5x" />
          <ScenarioSlider id="air" label={t("sim.air")} display={`${airShare}%`} min={0} max={100} step={5} value={airShare} onChange={setAirShare} minLabel="0%" maxLabel="100%" />
        </div>
      </section>

      {data && (
        <>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_1fr_auto]">
            <CostCard icon={<Ship className="size-4" aria-hidden />} title={t("sim.baseline")} costs={data.baseline} leadLabel={t("sim.seaLead")} lead={data.seaLeadTime} />
            <CostCard icon={<Plane className="size-4" aria-hidden />} title={t("sim.mitigated")} costs={data.mitigated} leadLabel={t("sim.effLead")} lead={data.effectiveLeadTime} highlight />
            <div className={`flex flex-col justify-center gap-1 rounded-lg border p-5 lg:min-w-56 ${data.netSaved >= 0 ? "border-success/50 bg-success/10" : "border-destructive/50 bg-destructive/10"}`}>
              <p className="text-xs font-medium text-muted-foreground">{t("sim.netSaved")}</p>
              <p className={`flex items-center gap-2 font-mono text-3xl font-semibold tabular-nums ${data.netSaved >= 0 ? "text-success" : "text-destructive"}`}>
                {data.netSaved >= 0 ? <TrendingUp className="size-6" aria-hidden /> : <TrendingDown className="size-6" aria-hidden />}
                {formatCurrency(lang, data.netSaved)}
              </p>
              <p className="font-mono text-xs text-muted-foreground">
                {t("sim.optimal")}: {data.optimalAirShare}%
              </p>
            </div>
          </div>

          <Recommendation recommendation={data.recommendation} share={airShare} optimal={data.optimalAirShare} saved={formatCurrency(lang, data.netSaved)} optimalSaved={formatCurrency(lang, data.optimalNetSaved)} />
        </>
      )}
    </div>
  )

  function Recommendation({ recommendation, share, optimal, saved, optimalSaved }: { recommendation: string; share: number; optimal: number; saved: string; optimalSaved: string }) {
    const vars = { share, optimal, saved, optimalSaved, loss: formatCurrency(lang, Math.abs(data?.netSaved ?? 0)) }
    return (
      <div role="status" className="flex items-start gap-3 rounded-lg border border-primary/50 bg-primary/10 p-4">
        <CheckCircle2 className="mt-0.5 size-5 shrink-0 text-primary" aria-hidden />
        <div className="flex flex-col gap-1">
          <p className="font-semibold">{t(`sim.rec.${recommendation}` as TranslationKey, vars)}</p>
          <p className="text-sm leading-relaxed text-muted-foreground">{t(`sim.rec.${recommendation}Body` as TranslationKey, vars)}</p>
        </div>
      </div>
    )
  }

  function CostCard({ icon, title, costs, leadLabel, lead, highlight }: { icon: React.ReactNode; title: string; costs: CostBreakdown; leadLabel: string; lead: number; highlight?: boolean }) {
    const rows: [string, number][] = [
      [t("sim.holding"), costs.holding],
      [t("sim.airFreight"), costs.airFreight],
      [t("sim.penalty"), costs.stockoutPenalty],
    ]
    return (
      <section className={`flex flex-col gap-4 rounded-lg border bg-card p-5 ${highlight ? "border-accent/50" : "border-border"}`}>
        <div className="flex items-center justify-between gap-2">
          <h3 className={`flex items-center gap-2 text-sm font-semibold ${highlight ? "text-accent" : ""}`}>
            {icon}
            {title}
          </h3>
          <span className="font-mono text-xs text-muted-foreground">
            {leadLabel} {formatNumber(lang, lead, 1)} {t("daysShort")}
          </span>
        </div>
        <dl className="flex flex-col gap-2">
          {rows.map(([label, value]) => (
            <div key={label} className="flex items-center justify-between gap-4 text-sm">
              <dt className="text-muted-foreground">{label}</dt>
              <dd className="font-mono tabular-nums">{formatCurrency(lang, value)}</dd>
            </div>
          ))}
          <div className="mt-1 flex items-center justify-between gap-4 border-t border-border pt-3">
            <dt className="text-sm font-semibold">{t("sim.total")}</dt>
            <dd className="font-mono text-lg font-semibold tabular-nums">{formatCurrency(lang, costs.total)}</dd>
          </div>
        </dl>
      </section>
    )
  }
}

interface ScenarioSliderProps {
  id: string
  label: string
  display: string
  min: number
  max: number
  step: number
  value: number
  onChange: (value: number) => void
  minLabel: string
  maxLabel: string
}

function ScenarioSlider({ id, label, display, min, max, step, value, onChange, minLabel, maxLabel }: ScenarioSliderProps) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="text-sm font-medium">
          {label}
        </label>
        <span className="font-mono text-lg font-semibold text-primary">{display}</span>
      </div>
      <Slider id={id} aria-label={label} min={min} max={max} step={step} value={[value]} onValueChange={(v) => onChange(firstValue(v))} />
      <div className="flex justify-between font-mono text-xs text-muted-foreground">
        <span>{minLabel}</span>
        <span>{maxLabel}</span>
      </div>
    </div>
  )
}
