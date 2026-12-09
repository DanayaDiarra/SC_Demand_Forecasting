"use client"

import { AlertTriangle, ShieldCheck } from "lucide-react"
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, XAxis, YAxis } from "recharts"
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { useForecast } from "@/hooks/use-control-tower-data"
import { formatDate, formatNumber } from "@/lib/i18n"
import { useDashboard } from "./dashboard-provider"

export function ForecastView() {
  const { t, lang, filters } = useDashboard()
  const { data } = useForecast()

  if (!data) return <div className="h-96 rounded-lg border border-border bg-card" aria-busy="true" />

  const chartConfig = {
    actual: { label: t("fc.actual"), color: "var(--chart-3)" },
    band: { label: t("fc.band"), color: "var(--chart-1)" },
    p50: { label: t("fc.p50"), color: "var(--chart-2)" },
    p90: { label: t("fc.p90"), color: "var(--chart-1)" },
    p10: { label: t("fc.p10"), color: "var(--chart-5)" },
    invP90: { label: t("fc.invP90"), color: "var(--chart-4)" },
  } satisfies ChartConfig

  const lastActual = [...data.points].reverse().find((p) => p.actual !== null)?.date
  const daysOut = data.stockoutDateP90 && lastActual ? Math.round((Date.parse(data.stockoutDateP90) - Date.parse(lastActual)) / 86400000) : 0

  return (
    <div className="flex flex-col gap-4">
      {data.stockoutDateP90 ? (
        <div role="alert" className="flex items-start gap-3 rounded-lg border border-destructive/50 bg-destructive/10 p-4">
          <AlertTriangle className="mt-0.5 size-5 shrink-0 text-destructive" aria-hidden />
          <div className="flex flex-col gap-1">
            <p className="font-semibold">
              {t("fc.stockoutAlert")}: <span className="font-mono text-destructive">{formatDate(lang, data.stockoutDateP90, { year: "numeric", month: "short", day: "numeric" })}</span>
            </p>
            <p className="text-sm leading-relaxed text-muted-foreground">
              {t("fc.stockoutBody", {
                date: formatDate(lang, data.stockoutDateP90),
                days: daysOut,
                p50: data.stockoutDateP50 ? formatDate(lang, data.stockoutDateP50) : t("fc.none"),
              })}
            </p>
          </div>
        </div>
      ) : (
        <div role="status" className="flex items-start gap-3 rounded-lg border border-success/40 bg-success/10 p-4">
          <ShieldCheck className="mt-0.5 size-5 shrink-0 text-success" aria-hidden />
          <div className="flex flex-col gap-1">
            <p className="font-semibold">{t("fc.noStockout", { horizon: filters.horizon })}</p>
            <p className="text-sm leading-relaxed text-muted-foreground">{t("fc.noStockoutBody", { position: formatNumber(lang, data.inventoryPosition) })}</p>
          </div>
        </div>
      )}

      <section className="flex flex-col gap-4 rounded-lg border border-border bg-card p-4 md:p-5">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
          <div className="flex flex-col gap-1">
            <h2 className="text-lg font-semibold text-balance">{t("fc.title")}</h2>
            <p className="text-sm leading-relaxed text-muted-foreground text-pretty">{t("fc.subtitle")}</p>
          </div>
          <dl className="flex flex-wrap gap-x-6 gap-y-2 font-mono text-xs">
            <Stat label={t("fc.avgDemand")} value={formatNumber(lang, data.avgDailyDemand)} />
            <Stat label={t("fc.position")} value={formatNumber(lang, data.inventoryPosition)} />
            <Stat label={t("safetyStock")} value={formatNumber(lang, data.safetyStock)} color="text-accent" />
            <Stat label={t("reorderPoint")} value={formatNumber(lang, data.reorderPoint)} color="text-primary" />
          </dl>
        </div>

        <ChartContainer config={chartConfig} className="aspect-auto h-80 w-full md:h-96">
          <ComposedChart data={data.points} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} strokeDasharray="3 3" />
            <XAxis dataKey="date" tickLine={false} axisLine={false} minTickGap={36} tickFormatter={(v: string) => formatDate(lang, v)} />
            <YAxis yAxisId="demand" tickLine={false} axisLine={false} width={48} tickFormatter={(v: number) => formatNumber(lang, v)} />
            <YAxis yAxisId="inv" orientation="right" tickLine={false} axisLine={false} width={56} tickFormatter={(v: number) => formatNumber(lang, v)} />
            <ChartTooltip content={<ChartTooltipContent labelFormatter={(v) => formatDate(lang, String(v), { weekday: "short", month: "short", day: "numeric" })} />} />
            <ChartLegend content={<ChartLegendContent />} />
            {lastActual && <ReferenceLine yAxisId="demand" x={lastActual} stroke="var(--muted-foreground)" strokeDasharray="2 4" />}
            <ReferenceLine yAxisId="inv" y={data.safetyStock} stroke="var(--chart-2)" strokeDasharray="6 4" label={{ value: t("safetyStock"), position: "insideTopLeft", fill: "var(--chart-2)", fontSize: 11 }} />
            <ReferenceLine yAxisId="inv" y={data.reorderPoint} stroke="var(--chart-1)" strokeDasharray="6 4" label={{ value: t("reorderPoint"), position: "insideTopLeft", fill: "var(--chart-1)", fontSize: 11 }} />
            <ReferenceLine yAxisId="inv" y={0} stroke="var(--chart-4)" strokeOpacity={0.5} />
            <Area yAxisId="demand" dataKey="band" type="monotone" fill="var(--color-band)" fillOpacity={0.18} stroke="none" isAnimationActive={false} />
            <Line yAxisId="demand" dataKey="actual" type="monotone" stroke="var(--color-actual)" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            <Line yAxisId="demand" dataKey="p10" type="monotone" stroke="var(--color-p10)" strokeWidth={1} strokeDasharray="3 3" dot={false} isAnimationActive={false} />
            <Line yAxisId="demand" dataKey="p50" type="monotone" stroke="var(--color-p50)" strokeWidth={2} dot={false} isAnimationActive={false} />
            <Line yAxisId="demand" dataKey="p90" type="monotone" stroke="var(--color-p90)" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            <Line yAxisId="inv" dataKey="invP90" type="monotone" stroke="var(--color-invP90)" strokeWidth={1.5} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
          </ComposedChart>
        </ChartContainer>
        <p className="font-mono text-xs text-muted-foreground">
          {t("fc.demandAxis")} ← · → {t("fc.inventoryAxis")}
        </p>
      </section>
    </div>
  )
}

function Stat({ label, value, color = "text-foreground" }: { label: string; value: string; color?: string }) {
  return (
    <div className="flex flex-col gap-0.5">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className={`text-sm font-semibold ${color}`}>{value}</dd>
    </div>
  )
}
