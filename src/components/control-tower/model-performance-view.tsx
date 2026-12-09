"use client"

import { History } from "lucide-react"
import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts"
import { Badge } from "@/components/ui/badge"
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useModelPerformance } from "@/hooks/use-control-tower-data"
import { formatNumber, type TranslationKey } from "@/lib/i18n"
import { LEGACY_BENCHMARK } from "@/lib/reference-data"
import type { ModelMetric } from "@/lib/types"
import { useDashboard } from "./dashboard-provider"

type MetricKey = Exclude<keyof ModelMetric, "model">

export function ModelPerformanceView() {
  const { t, lang } = useDashboard()
  const { data } = useModelPerformance()
  if (!data) return null

  const best = (key: MetricKey, higherIsBetter = false) => {
    const values = data.map((m) => (key === "coverage90" ? -Math.abs(m[key] - 90) : m[key]))
    const target = higherIsBetter || key === "coverage90" ? Math.max(...values) : Math.min(...values)
    return data[values.indexOf(target)].model
  }

  const chartConfig = {
    rmse: { label: t("mp.rmse"), color: "var(--chart-1)" },
    mae: { label: t("mp.mae"), color: "var(--chart-2)" },
  } satisfies ChartConfig
  const chartData = data.map((m) => ({ model: t(`model.${m.model}` as TranslationKey), rmse: Math.round(m.rmse), mae: Math.round(m.mae) }))

  const columns: { key: MetricKey; label: string; digits: number; suffix?: string }[] = [
    { key: "rmse", label: t("mp.rmse"), digits: 1 },
    { key: "mae", label: t("mp.mae"), digits: 1 },
    { key: "pinballP10", label: `${t("mp.pinball")} P10`, digits: 2 },
    { key: "pinballP50", label: `${t("mp.pinball")} P50`, digits: 2 },
    { key: "pinballP90", label: `${t("mp.pinball")} P90`, digits: 2 },
    { key: "coverage90", label: t("mp.coverage"), digits: 1, suffix: "%" },
  ]

  return (
    <div className="flex flex-col gap-4">
      <section className="flex flex-col gap-4 rounded-lg border border-border bg-card p-4 md:p-5">
        <div className="flex flex-col gap-1">
          <h2 className="text-lg font-semibold">{t("mp.title")}</h2>
          <p className="text-sm leading-relaxed text-muted-foreground text-pretty">{t("mp.subtitle")}</p>
        </div>
        <div className="overflow-x-auto rounded-md border border-border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{t("mp.model")}</TableHead>
                {columns.map((c) => (
                  <TableHead key={c.key} className="text-right">
                    {c.label}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.map((m) => (
                <TableRow key={m.model}>
                  <TableCell className="font-medium">
                    <span className="flex items-center gap-2">
                      {t(`model.${m.model}` as TranslationKey)}
                      {m.model === best("rmse") && <Badge className="bg-primary text-primary-foreground">{t("mp.best")}</Badge>}
                    </span>
                  </TableCell>
                  {columns.map((c) => (
                    <TableCell key={c.key} className={`text-right font-mono tabular-nums ${best(c.key) === m.model ? "font-semibold text-primary" : ""}`}>
                      {formatNumber(lang, m[c.key], c.digits)}
                      {c.suffix}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[2fr_1fr]">
        <section className="flex flex-col gap-3 rounded-lg border border-border bg-card p-4 md:p-5">
          <h3 className="text-sm font-semibold">{t("mp.chart")}</h3>
          <ChartContainer config={chartConfig} className="aspect-auto h-64 w-full">
            <BarChart data={chartData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
              <CartesianGrid vertical={false} strokeDasharray="3 3" />
              <XAxis dataKey="model" tickLine={false} axisLine={false} interval={0} fontSize={11} />
              <YAxis tickLine={false} axisLine={false} width={40} />
              <ChartTooltip content={<ChartTooltipContent />} />
              <ChartLegend content={<ChartLegendContent />} />
              <Bar dataKey="rmse" fill="var(--color-rmse)" radius={3} />
              <Bar dataKey="mae" fill="var(--color-mae)" radius={3} />
            </BarChart>
          </ChartContainer>
        </section>
        <section className="flex flex-col gap-3 rounded-lg border border-border bg-card p-4 md:p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold">
            <History className="size-4 text-muted-foreground" aria-hidden />
            {t("mp.legacy")}
          </h3>
          <p className="font-mono text-xs text-muted-foreground">{LEGACY_BENCHMARK.label}</p>
          <p className="text-sm leading-relaxed text-pretty">
            {t("mp.legacyBody", {
              rmse: formatNumber(lang, LEGACY_BENCHMARK.rmse, 1),
              mae: formatNumber(lang, LEGACY_BENCHMARK.mae, 1),
              days: LEGACY_BENCHMARK.days,
              pct: formatNumber(lang, (LEGACY_BENCHMARK.rmse / LEGACY_BENCHMARK.meanDemand) * 100, 1),
            })}
          </p>
        </section>
      </div>
    </div>
  )
}
