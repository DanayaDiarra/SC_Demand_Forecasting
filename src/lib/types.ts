export type Lang = "en" | "fr"

export type HubId = "ALL" | "HUB-BKO" | "HUB-DKR" | "HUB-ABJ" | "HUB-RTM" | "HUB-LED"
export type CategoryId = "ALL" | "telecom" | "medical" | "agro"

export interface Filters {
  hub: HubId
  category: CategoryId
  serviceLevel: number
  horizon: number
}

export interface HistoryPoint {
  date: string
  demand: number
}

export interface ForecastPoint {
  date: string
  actual: number | null
  p10: number | null
  p50: number | null
  p90: number | null
  band: [number, number] | null
  invP50: number | null
  invP90: number | null
}

export interface ForecastResult {
  points: ForecastPoint[]
  safetyStock: number
  reorderPoint: number
  leadTimeDays: number
  avgDailyDemand: number
  demandStd: number
  inventoryPosition: number
  stockoutDateP90: string | null
  stockoutDateP50: string | null
  source: "sample" | "upload"
}

export type InventoryStatus = "healthy" | "watchlist" | "stockout" | "quarantined"
export type DqIssue = "negative_qty" | "missing_customs_docs"
export type RowOverride = "resolved" | "quarantined"

export interface InventoryRow {
  id: string
  sku: string
  name: string
  hub: Exclude<HubId, "ALL">
  category: Exclude<CategoryId, "ALL">
  onHand: number
  inTransit: number
  dailyDemand: number
  safetyStock: number
  reorderPoint: number
  daysOfCover: number
  unitCost: number
  status: InventoryStatus
  dqIssue: DqIssue | null
  manuallyQuarantined: boolean
}

export interface Kpis {
  fillRate: number
  fillRateDelta: number
  stockoutAlerts: number
  stockoutAlertsDelta: number
  customsDelay: number
  customsDelayDelta: number
  bottleneckHub: string
  workingCapital: number
  workingCapitalDelta: number
}

export interface ScenarioInput {
  filters: Filters
  extraDelay: number
  surge: number
  airShare: number
}

export interface CostBreakdown {
  holding: number
  airFreight: number
  stockoutPenalty: number
  total: number
}

export type Recommendation = "activate" | "hold" | "increase" | "reduce"

export interface ScenarioResult {
  baseline: CostBreakdown
  mitigated: CostBreakdown
  netSaved: number
  optimalAirShare: number
  optimalNetSaved: number
  recommendation: Recommendation
  seaLeadTime: number
  effectiveLeadTime: number
}

export type ModelId = "lightgbm_quantile" | "prophet" | "xgboost" | "seasonal_naive"

export interface ModelMetric {
  model: ModelId
  rmse: number
  mae: number
  pinballP10: number
  pinballP50: number
  pinballP90: number
  coverage90: number
}

export interface PipelineStage {
  id: "bronze" | "silver" | "gold"
  rows: number
  rulesPassed: number
  rulesTotal: number
}

export interface PipelineHealth {
  stages: PipelineStage[]
  rulesPassed: number
  rulesTotal: number
  failingRules: DqIssue[]
}

export type CopilotPromptId = "stockout14" | "airVsSea" | "serviceLevel" | "freeform"

export interface CopilotAnswer {
  id: string
  promptId: CopilotPromptId
  question: string
  answer: string
  sql: string
  sop: { code: string; title: string; excerpt: string }
}
