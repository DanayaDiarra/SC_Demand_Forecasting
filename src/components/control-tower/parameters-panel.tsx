"use client"

import { Slider } from "@/components/ui/slider"
import { formatNumber } from "@/lib/i18n"
import { useForecast } from "@/hooks/use-control-tower-data"
import { inverseNormal } from "@/services/simulation"
import { useDashboard } from "./dashboard-provider"

const firstValue = (value: number | readonly number[]) => (Array.isArray(value) ? value[0] : (value as number))

export function ParametersPanel() {
  const { t, lang, filters, setServiceLevel, setHorizon } = useDashboard()
  const { data: forecast } = useForecast()

  return (
    <aside aria-labelledby="params-heading" className="flex flex-col gap-6 border-b border-border bg-sidebar p-4 md:w-64 md:shrink-0 md:border-r md:border-b-0 md:p-5">
      <h2 id="params-heading" className="font-mono text-xs tracking-wider text-muted-foreground uppercase">
        {t("globalParams")}
      </h2>

      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 md:grid-cols-1">
        <div className="flex flex-col gap-3">
          <div className="flex items-baseline justify-between">
            <label htmlFor="service-level" className="text-sm font-medium">
              {t("serviceLevel")}
            </label>
            <span className="font-mono text-lg font-semibold text-primary">{formatNumber(lang, filters.serviceLevel, 1)}%</span>
          </div>
          <Slider
            id="service-level"
            aria-label={t("serviceLevel")}
            min={90}
            max={99.9}
            step={0.1}
            value={[filters.serviceLevel]}
            onValueChange={(v) => setServiceLevel(Math.round(firstValue(v) * 10) / 10)}
          />
          <div className="flex justify-between font-mono text-xs text-muted-foreground">
            <span>90%</span>
            <span>
              {t("zScore")} {formatNumber(lang, inverseNormal(filters.serviceLevel / 100), 2)}
            </span>
            <span>99.9%</span>
          </div>
        </div>

        <div className="flex flex-col gap-3">
          <div className="flex items-baseline justify-between">
            <label htmlFor="horizon" className="text-sm font-medium">
              {t("forecastHorizon")}
            </label>
            <span className="font-mono text-lg font-semibold text-primary">
              {filters.horizon} {t("daysShort")}
            </span>
          </div>
          <Slider id="horizon" aria-label={t("forecastHorizon")} min={7} max={60} step={1} value={[filters.horizon]} onValueChange={(v) => setHorizon(firstValue(v))} />
          <div className="flex justify-between font-mono text-xs text-muted-foreground">
            <span>7 {t("daysShort")}</span>
            <span>60 {t("daysShort")}</span>
          </div>
        </div>
      </div>

      <dl className="grid grid-cols-3 gap-3 border-t border-border pt-4 md:grid-cols-1">
        <ParamStat label={t("safetyStock")} value={forecast ? `${formatNumber(lang, forecast.safetyStock)} ${t("units")}` : "—"} />
        <ParamStat label={t("reorderPoint")} value={forecast ? `${formatNumber(lang, forecast.reorderPoint)} ${t("units")}` : "—"} />
        <ParamStat label={t("leadTime")} value={forecast ? `${formatNumber(lang, forecast.leadTimeDays, 1)} ${t("days")}` : "—"} />
      </dl>
      <p className="text-xs leading-relaxed text-muted-foreground text-pretty">{t("paramsNote")}</p>
    </aside>
  )
}

function ParamStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col gap-0.5">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="font-mono text-sm font-medium">{value}</dd>
    </div>
  )
}
