import type {
  CopilotAnswer,
  CopilotPromptId,
  Filters,
  ForecastResult,
  HistoryPoint,
  InventoryRow,
  Kpis,
  Lang,
  ModelMetric,
  PipelineHealth,
  RowOverride,
  ScenarioInput,
  ScenarioResult,
} from "@/lib/types"
import {
  routeCopilotQuestion,
  simulateCopilot,
  simulateForecast,
  simulateInventory,
  simulateKpis,
  simulateModelPerformance,
  simulatePipeline,
  simulateScenario,
} from "./simulation"

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "")

export const isLiveBackend = Boolean(API_BASE_URL)

async function post<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  })
  if (!response.ok) throw new Error(`API ${path} failed with ${response.status}`)
  return (await response.json()) as T
}

export interface DashboardContext {
  filters: Filters
  overrides: Record<string, RowOverride>
  lang: Lang
}

export function getKpis({ filters, overrides }: DashboardContext): Promise<Kpis> {
  if (API_BASE_URL) return post("/kpis", { filters, overrides })
  return Promise.resolve(simulateKpis(filters, overrides))
}

export function getForecast({ filters, overrides }: DashboardContext, uploadedHistory?: HistoryPoint[]): Promise<ForecastResult> {
  if (API_BASE_URL) return post("/forecast", { filters, overrides, history: uploadedHistory })
  return Promise.resolve(simulateForecast(filters, overrides, uploadedHistory))
}

export function getInventory({ filters, overrides, lang }: DashboardContext): Promise<InventoryRow[]> {
  if (API_BASE_URL) return post("/inventory", { filters, overrides, lang })
  return Promise.resolve(simulateInventory(filters, overrides, lang))
}

export function getPipelineHealth({ filters, overrides }: DashboardContext): Promise<PipelineHealth> {
  if (API_BASE_URL) return post("/pipeline-health", { filters, overrides })
  return Promise.resolve(simulatePipeline(filters, overrides))
}

export function getModelPerformance({ filters }: DashboardContext): Promise<ModelMetric[]> {
  if (API_BASE_URL) return post("/model-performance", { filters })
  return Promise.resolve(simulateModelPerformance(filters))
}

export function runScenario(input: ScenarioInput): Promise<ScenarioResult> {
  if (API_BASE_URL) return post("/scenario", input)
  return Promise.resolve(simulateScenario(input))
}

export async function askCopilot(
  question: string,
  promptId: CopilotPromptId | undefined,
  { filters, overrides, lang }: DashboardContext,
): Promise<CopilotAnswer> {
  const resolvedPrompt = promptId ?? routeCopilotQuestion(question)
  if (API_BASE_URL) return post("/copilot", { question, promptId: resolvedPrompt, filters, overrides, lang })
  await new Promise((resolve) => setTimeout(resolve, 450))
  return simulateCopilot(resolvedPrompt, question, filters, lang, overrides)
}
