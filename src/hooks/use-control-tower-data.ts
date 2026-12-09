"use client"

import useSWR from "swr"
import { useDashboard } from "@/components/control-tower/dashboard-provider"
import { getForecast, getInventory, getKpis, getModelPerformance, getPipelineHealth, runScenario } from "@/services/api"

const swrOptions = { keepPreviousData: true, revalidateOnFocus: false }

function useContextKey() {
  const { filters, overrides, lang } = useDashboard()
  return { ctx: { filters, overrides, lang }, key: JSON.stringify({ filters, overrides, lang }) }
}

export function useKpis() {
  const { ctx, key } = useContextKey()
  return useSWR(["kpis", key], () => getKpis(ctx), swrOptions)
}

export function useForecast() {
  const { uploadedHistory } = useDashboard()
  const { ctx, key } = useContextKey()
  return useSWR(["forecast", key, uploadedHistory?.length ?? 0, uploadedHistory?.[0]?.date], () => getForecast(ctx, uploadedHistory), swrOptions)
}

export function useInventory() {
  const { ctx, key } = useContextKey()
  return useSWR(["inventory", key], () => getInventory(ctx), swrOptions)
}

export function usePipelineHealth() {
  const { ctx, key } = useContextKey()
  return useSWR(["pipeline", key], () => getPipelineHealth(ctx), swrOptions)
}

export function useModelPerformance() {
  const { ctx, key } = useContextKey()
  return useSWR(["models", key], () => getModelPerformance(ctx), swrOptions)
}

export function useScenario(extraDelay: number, surge: number, airShare: number) {
  const { filters } = useDashboard()
  return useSWR(["scenario", JSON.stringify(filters), extraDelay, surge, airShare], () => runScenario({ filters, extraDelay, surge, airShare }), swrOptions)
}
