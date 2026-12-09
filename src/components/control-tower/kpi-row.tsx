"use client"

import { ArrowDownRight, ArrowUpRight } from "lucide-react"
import { useKpis } from "@/hooks/use-control-tower-data"
import { formatCurrency, formatNumber } from "@/lib/i18n"
import { useDashboard } from "./dashboard-provider"

interface KpiProps {
  label: string
  value: string
  detail: string
  delta: string
  good: boolean
  up: boolean
  emphasis?: boolean
}

function Kpi({ label, value, detail, delta, good, up, emphasis }: KpiProps) {
  const Arrow = up ? ArrowUpRight : ArrowDownRight
  return (
    <div className={`flex flex-col gap-2 rounded-lg border bg-card p-4 ${emphasis ? "border-destructive/50" : "border-border"}`}>
      <p className="text-xs font-medium text-muted-foreground">{label}</p>
      <p className={`font-mono text-2xl font-semibold tabular-nums ${emphasis ? "text-destructive" : "text-foreground"}`}>{value}</p>
      <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-xs">
        <span className="text-muted-foreground">{detail}</span>
        <span className={`flex items-center gap-0.5 font-mono ${good ? "text-success" : "text-destructive"}`}>
          <Arrow className="size-3.5" aria-hidden />
          {delta}
        </span>
      </div>
    </div>
  )
}

export function KpiRow() {
  const { t, lang } = useDashboard()
  const { data } = useKpis()

  if (!data) return <div className="grid h-28 grid-cols-2 gap-3 lg:grid-cols-4" aria-busy="true" />

  return (
    <section aria-label="Key performance indicators" className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <Kpi
        label={t("kpi.fillRate")}
        value={`${formatNumber(lang, data.fillRate, 1)}%`}
        detail={t("kpi.vsLastWeek")}
        delta={`+${formatNumber(lang, data.fillRateDelta, 1)} pp`}
        good
        up
      />
      <Kpi
        label={t("kpi.alerts")}
        value={`${data.stockoutAlerts}`}
        detail={t("kpi.alertsUnit")}
        delta={`${data.stockoutAlertsDelta > 0 ? "+" : ""}${data.stockoutAlertsDelta} ${t("kpi.vsLastWeek")}`}
        good={data.stockoutAlertsDelta < 0}
        up={data.stockoutAlertsDelta > 0}
        emphasis={data.stockoutAlerts > 0}
      />
      <Kpi
        label={t("kpi.customs")}
        value={`${formatNumber(lang, data.customsDelay, 1)} ${t("days")}`}
        detail={`${t("kpi.customsBottleneck")}: ${data.bottleneckHub}`}
        delta={`+${formatNumber(lang, data.customsDelayDelta, 1)} ${t("daysShort")}`}
        good={false}
        up
      />
      <Kpi
        label={t("kpi.wc")}
        value={formatCurrency(lang, data.workingCapital)}
        detail={t("kpi.vs95")}
        delta={`${data.workingCapitalDelta >= 0 ? "+" : ""}${formatNumber(lang, data.workingCapitalDelta, 1)}%`}
        good={data.workingCapitalDelta <= 0}
        up={data.workingCapitalDelta > 0}
      />
    </section>
  )
}
