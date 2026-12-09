import { CATEGORIES, HUBS, SKUS, hubLabel } from "@/lib/reference-data"
import type {
  CopilotAnswer,
  CopilotPromptId,
  CostBreakdown,
  Filters,
  ForecastPoint,
  ForecastResult,
  HistoryPoint,
  InventoryRow,
  InventoryStatus,
  Kpis,
  Lang,
  ModelMetric,
  PipelineHealth,
  RowOverride,
  ScenarioInput,
  ScenarioResult,
} from "@/lib/types"

const HISTORY_DAYS = 60
const HOLDING_RATE_PER_DAY = 0.28 / 365
const STOCKOUT_PENALTY_MULTIPLIER = 1.6
const SEA_COST_PER_KG = 0.42
const AIR_COST_PER_KG = 4.8
const Z_P90 = 1.2816

function hashString(value: string): number {
  let hash = 2166136261
  for (let i = 0; i < value.length; i++) {
    hash ^= value.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return hash >>> 0
}

function seededRandom(seed: string) {
  let state = hashString(seed)
  return () => {
    state = (state + 0x6d2b79f5) | 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function gaussian(rand: () => number): number {
  const u = Math.max(rand(), 1e-9)
  const v = rand()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

export function inverseNormal(p: number): number {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239]
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
  const pLow = 0.02425
  const clamped = Math.min(Math.max(p, 1e-6), 1 - 1e-6)
  if (clamped < pLow) {
    const q = Math.sqrt(-2 * Math.log(clamped))
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
  }
  if (clamped <= 1 - pLow) {
    const q = clamped - 0.5
    const r = q * q
    return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
  }
  const q = Math.sqrt(-2 * Math.log(1 - clamped))
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
}

function isoDate(base: Date, offsetDays: number): string {
  const next = new Date(base)
  next.setUTCDate(next.getUTCDate() + offsetDays)
  return next.toISOString().slice(0, 10)
}

function todayUtc(): Date {
  const now = new Date()
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()))
}

function matchesFilters(hub: string, category: string, filters: Pick<Filters, "hub" | "category">) {
  return (filters.hub === "ALL" || filters.hub === hub) && (filters.category === "ALL" || filters.category === category)
}

interface BaseRow {
  id: string
  sku: string
  hub: (typeof HUBS)[number]
  category: (typeof CATEGORIES)[number]
  name: { en: string; fr: string }
  unitCost: number
  meanDaily: number
  stdDaily: number
  leadTime: number
  onHand: number
  inTransit: number
  dqIssue: InventoryRow["dqIssue"]
}

const RISK_SEEDS: Record<string, number> = {
  "HUB-BKO:TEL-5G-TRX64": 0.62,
  "HUB-DKR:MED-VAC-2C8": 0.74,
  "HUB-ABJ:MED-SOL-CC50": 0.81,
}
const WATCH_SEEDS = new Set(["HUB-BKO:AGR-BIO-AMN", "HUB-LED:TEL-FIB-SM48", "HUB-ABJ:AGR-BIO-KLP", "HUB-RTM:MED-VAC-2C8"])
const DQ_SEEDS: Record<string, InventoryRow["dqIssue"]> = {
  "HUB-BKO:MED-VAC-2C8": "negative_qty",
  "HUB-DKR:TEL-FIB-SM48": "missing_customs_docs",
}

function buildBaseRows(): BaseRow[] {
  const rows: BaseRow[] = []
  for (const hub of HUBS) {
    for (const sku of SKUS) {
      const category = CATEGORIES.find((c) => c.id === sku.category)!
      const key = `${hub.id}:${sku.sku}`
      const rand = seededRandom(key)
      const meanDaily = category.baseDaily * hub.demandWeight * sku.share * (0.85 + rand() * 0.3)
      const stdDaily = meanDaily * category.cv
      const leadTime = hub.seaLeadDays + hub.customsDays
      const reorderAt95 = meanDaily * leadTime + 1.645 * stdDaily * Math.sqrt(leadTime)
      const p90LeadDemand = meanDaily * leadTime + Z_P90 * stdDaily * Math.sqrt(leadTime)

      let position: number
      if (RISK_SEEDS[key]) position = p90LeadDemand * RISK_SEEDS[key]
      else if (WATCH_SEEDS.has(key)) position = reorderAt95 * (1.0 + rand() * 0.06)
      else position = reorderAt95 * (1.45 + rand() * 1.4)

      const inTransitShare = 0.2 + rand() * 0.25
      let onHand = Math.round(position * (1 - inTransitShare))
      const inTransit = Math.round(position * inTransitShare)
      const dqIssue = DQ_SEEDS[key] ?? null
      if (dqIssue === "negative_qty") onHand = -Math.round(meanDaily * 3.2)

      rows.push({ id: key, sku: sku.sku, hub, category, name: sku.name, unitCost: sku.unitCost, meanDaily, stdDaily, leadTime, onHand, inTransit, dqIssue })
    }
  }
  return rows
}

const BASE_ROWS = buildBaseRows()

function zFor(serviceLevel: number) {
  return inverseNormal(serviceLevel / 100)
}

function classify(row: BaseRow, z: number, override?: RowOverride): InventoryRow {
  const safetyStock = z * row.stdDaily * Math.sqrt(row.leadTime)
  const reorderPoint = row.meanDaily * row.leadTime + safetyStock
  const p90LeadDemand = row.meanDaily * row.leadTime + Z_P90 * row.stdDaily * Math.sqrt(row.leadTime)
  const resolved = override === "resolved"
  const onHand = resolved && row.dqIssue === "negative_qty" ? Math.abs(row.onHand) : row.onHand
  const dqIssue = resolved ? null : row.dqIssue
  const manuallyQuarantined = override === "quarantined" && !row.dqIssue
  const position = onHand + row.inTransit

  let status: InventoryStatus
  if (dqIssue || manuallyQuarantined) status = "quarantined"
  else if (position < p90LeadDemand) status = "stockout"
  else if (position < reorderPoint) status = "watchlist"
  else status = "healthy"

  return {
    id: row.id,
    sku: row.sku,
    name: row.name.en,
    hub: row.hub.id,
    category: row.category.id,
    onHand,
    inTransit: row.inTransit,
    dailyDemand: row.meanDaily,
    safetyStock,
    reorderPoint,
    daysOfCover: Math.max(0, position) / (row.meanDaily + Z_P90 * row.stdDaily),
    unitCost: row.unitCost,
    status,
    dqIssue,
    manuallyQuarantined,
  }
}

export function simulateInventory(filters: Filters, overrides: Record<string, RowOverride> = {}, lang: Lang = "en"): InventoryRow[] {
  const z = zFor(filters.serviceLevel)
  return BASE_ROWS.filter((row) => matchesFilters(row.hub.id, row.category.id, filters)).map((row) => ({
    ...classify(row, z, overrides[row.id]),
    name: row.name[lang],
  }))
}

interface Aggregate {
  meanDaily: number
  stdDaily: number
  leadTime: number
  customs: number
  seaLead: number
  unitCost: number
  weightKg: number
  position: number
  safetyStock: number
  reorderPoint: number
}

function aggregate(filters: Filters, overrides: Record<string, RowOverride> = {}): Aggregate {
  const z = zFor(filters.serviceLevel)
  const rows = BASE_ROWS.filter((row) => matchesFilters(row.hub.id, row.category.id, filters))
  const meanDaily = rows.reduce((sum, r) => sum + r.meanDaily, 0)
  const weight = (pick: (r: BaseRow) => number) => rows.reduce((sum, r) => sum + pick(r) * r.meanDaily, 0) / (meanDaily || 1)
  const classified = rows.map((r) => classify(r, z, overrides[r.id]))
  return {
    meanDaily,
    stdDaily: Math.sqrt(rows.reduce((sum, r) => sum + r.stdDaily ** 2, 0)),
    leadTime: weight((r) => r.leadTime),
    customs: weight((r) => r.hub.customsDays),
    seaLead: weight((r) => r.hub.seaLeadDays),
    unitCost: weight((r) => r.unitCost),
    weightKg: weight((r) => r.category.weightKg),
    position: classified.reduce((sum, r) => sum + Math.max(0, r.onHand) + r.inTransit, 0),
    safetyStock: classified.reduce((sum, r) => sum + r.safetyStock, 0),
    reorderPoint: classified.reduce((sum, r) => sum + r.reorderPoint, 0),
  }
}

function sampleHistory(filters: Filters, agg: Aggregate, today: Date): HistoryPoint[] {
  const rand = seededRandom(`history:${filters.hub}:${filters.category}`)
  const history: HistoryPoint[] = []
  for (let i = HISTORY_DAYS; i >= 1; i--) {
    const dayIndex = HISTORY_DAYS - i
    const weekly = 1 + 0.12 * Math.sin((2 * Math.PI * dayIndex) / 7)
    const trend = 0.92 + (0.08 * dayIndex) / HISTORY_DAYS
    const value = agg.meanDaily * weekly * trend + gaussian(rand) * agg.stdDaily * 0.8
    history.push({ date: isoDate(today, -i), demand: Math.max(0, Math.round(value)) })
  }
  return history
}

export function simulateForecast(filters: Filters, overrides: Record<string, RowOverride> = {}, uploaded?: HistoryPoint[]): ForecastResult {
  const agg = aggregate(filters, overrides)
  const today = todayUtc()
  const history = uploaded && uploaded.length >= 14 ? uploaded.slice(-HISTORY_DAYS) : sampleHistory(filters, agg, today)
  const recent = history.slice(-14).map((h) => h.demand)
  const level = recent.reduce((s, v) => s + v, 0) / recent.length
  const variance = recent.reduce((s, v) => s + (v - level) ** 2, 0) / Math.max(1, recent.length - 1)
  const std = Math.max(Math.sqrt(variance), level * 0.05)
  const z = zFor(filters.serviceLevel)

  const isUpload = Boolean(uploaded && uploaded.length >= 14)
  const leadTime = agg.leadTime || 14
  const safetyStock = isUpload ? z * std * Math.sqrt(leadTime) : agg.safetyStock
  const reorderPoint = isUpload ? level * leadTime + safetyStock : agg.reorderPoint
  const startPosition = isUpload ? reorderPoint * 1.25 : agg.position
  const lastDate = new Date(`${history[history.length - 1].date}T00:00:00Z`)

  const points: ForecastPoint[] = history.map((h) => ({ date: h.date, actual: h.demand, p10: null, p50: null, p90: null, band: null, invP50: null, invP90: null }))
  points[points.length - 1] = { ...points[points.length - 1], invP50: Math.round(startPosition), invP90: Math.round(startPosition) }

  let invP50 = startPosition
  let invP90 = startPosition
  let stockoutDateP90: string | null = null
  let stockoutDateP50: string | null = null
  for (let t = 1; t <= filters.horizon; t++) {
    const weekly = 1 + 0.12 * Math.sin((2 * Math.PI * (HISTORY_DAYS + t - 1)) / 7)
    const p50 = level * weekly * (1 + 0.0015 * t)
    const sigma = std * Math.sqrt(1 + t / 10)
    const p10 = Math.max(0, p50 - Z_P90 * sigma)
    const p90 = p50 + Z_P90 * sigma
    invP50 -= p50
    invP90 -= p90
    const date = isoDate(lastDate, t)
    if (invP90 < 0 && !stockoutDateP90) stockoutDateP90 = date
    if (invP50 < 0 && !stockoutDateP50) stockoutDateP50 = date
    points.push({
      date,
      actual: null,
      p10: Math.round(p10),
      p50: Math.round(p50),
      p90: Math.round(p90),
      band: [Math.round(p10), Math.round(p90)],
      invP50: Math.round(invP50),
      invP90: Math.round(invP90),
    })
  }

  return {
    points,
    safetyStock: Math.round(safetyStock),
    reorderPoint: Math.round(reorderPoint),
    leadTimeDays: Math.round(leadTime * 10) / 10,
    avgDailyDemand: Math.round(level),
    demandStd: Math.round(std),
    inventoryPosition: Math.round(startPosition),
    stockoutDateP90,
    stockoutDateP50,
    source: isUpload ? "upload" : "sample",
  }
}

function fillRateFor(rows: InventoryRow[]) {
  const weights: Record<InventoryStatus, number> = { healthy: 0.975, watchlist: 0.925, stockout: 0.71, quarantined: 0.88 }
  const total = rows.reduce((s, r) => s + r.dailyDemand * r.unitCost, 0) || 1
  return (rows.reduce((s, r) => s + r.dailyDemand * r.unitCost * weights[r.status], 0) / total) * 100
}

export function simulateKpis(filters: Filters, overrides: Record<string, RowOverride> = {}): Kpis {
  const rows = simulateInventory(filters, overrides)
  const hubs = filters.hub === "ALL" ? HUBS : HUBS.filter((h) => h.id === filters.hub)
  const customsDelay = hubs.reduce((s, h) => s + h.customsDays, 0) / hubs.length
  const bottleneck = [...hubs].sort((a, b) => b.customsDays - a.customsDays)[0]
  const workingCapital = rows.reduce((s, r) => s + r.safetyStock * r.unitCost, 0)
  const baselineWc = simulateInventory({ ...filters, serviceLevel: 95 }).reduce((s, r) => s + r.safetyStock * r.unitCost, 0)
  const rand = seededRandom(`kpi:${filters.hub}:${filters.category}`)

  return {
    fillRate: fillRateFor(rows),
    fillRateDelta: 0.6 + rand() * 1.2,
    stockoutAlerts: rows.filter((r) => r.status === "stockout").length,
    stockoutAlertsDelta: rand() > 0.5 ? 1 : -1,
    customsDelay,
    customsDelayDelta: 0.3 + rand() * 0.6,
    bottleneckHub: bottleneck.id === "HUB-BKO" ? "Dakar → Bamako" : bottleneck.city,
    workingCapital,
    workingCapitalDelta: baselineWc ? ((workingCapital - baselineWc) / baselineWc) * 100 : 0,
  }
}

function costPlan(agg: Aggregate, input: ScenarioInput, airShare: number, z: number): { costs: CostBreakdown; effectiveLead: number; seaLead: number } {
  const { horizon } = input.filters
  const demand = agg.meanDaily * input.surge
  const seaLead = agg.leadTime + input.extraDelay
  const airLead = 3 + 0.3 * agg.customs + 0.25 * input.extraDelay
  const effectiveLead = (1 - airShare) * seaLead + airShare * airLead
  const plannedLead = agg.leadTime
  const plannedRop = agg.meanDaily * plannedLead + z * agg.stdDaily * Math.sqrt(plannedLead)

  const safetyUnits = z * agg.stdDaily * Math.sqrt(effectiveLead)
  const cycleUnits = (demand * Math.min(horizon, 30)) / 2
  const pipelineUnits = demand * effectiveLead
  const holding = (safetyUnits + cycleUnits + pipelineUnits) * agg.unitCost * HOLDING_RATE_PER_DAY * horizon

  const totalUnits = demand * horizon
  const airFreight = airShare * totalUnits * agg.weightKg * (AIR_COST_PER_KG - SEA_COST_PER_KG)

  const leadDemand = demand * effectiveLead + z * agg.stdDaily * input.surge * Math.sqrt(effectiveLead)
  const shortfall = Math.max(0, leadDemand - plannedRop) * (horizon / Math.max(plannedLead, 1))
  const stockoutPenalty = shortfall * agg.unitCost * STOCKOUT_PENALTY_MULTIPLIER

  return {
    costs: { holding, airFreight, stockoutPenalty, total: holding + airFreight + stockoutPenalty },
    effectiveLead,
    seaLead,
  }
}

export function simulateScenario(input: ScenarioInput): ScenarioResult {
  const agg = aggregate(input.filters)
  const z = zFor(input.filters.serviceLevel)
  const baseline = costPlan(agg, input, 0, z)
  const mitigated = costPlan(agg, input, input.airShare / 100, z)

  let optimalAirShare = 0
  let optimalNetSaved = 0
  for (let share = 0; share <= 100; share += 5) {
    const plan = costPlan(agg, input, share / 100, z)
    const saved = baseline.costs.total - plan.costs.total
    if (saved > optimalNetSaved) {
      optimalNetSaved = saved
      optimalAirShare = share
    }
  }

  const netSaved = baseline.costs.total - mitigated.costs.total
  let recommendation: ScenarioResult["recommendation"]
  if (optimalAirShare === 0) recommendation = "hold"
  else if (Math.abs(input.airShare - optimalAirShare) <= 10) recommendation = "activate"
  else if (input.airShare < optimalAirShare) recommendation = "increase"
  else recommendation = "reduce"

  return {
    baseline: baseline.costs,
    mitigated: mitigated.costs,
    netSaved,
    optimalAirShare,
    optimalNetSaved,
    recommendation,
    seaLeadTime: baseline.seaLead,
    effectiveLeadTime: mitigated.effectiveLead,
  }
}

export function simulateModelPerformance(filters: Filters): ModelMetric[] {
  const agg = aggregate(filters)
  const d = agg.meanDaily || 1
  const rand = seededRandom(`models:${filters.hub}:${filters.category}`)
  const profiles = [
    { model: "lightgbm_quantile", k: 0.138, coverage: 89.4, tail: 0.92 },
    { model: "xgboost", k: 0.157, coverage: 84.6, tail: 1.08 },
    { model: "prophet", k: 0.204, coverage: 81.2, tail: 1.18 },
    { model: "seasonal_naive", k: 0.287, coverage: 71.8, tail: 1.42 },
  ] as const
  return profiles.map((p) => {
    const jitter = 0.94 + rand() * 0.12
    const rmse = d * p.k * jitter
    const mae = rmse * 0.78
    return {
      model: p.model,
      rmse,
      mae,
      pinballP10: mae * 0.21 * p.tail,
      pinballP50: mae / 2,
      pinballP90: mae * 0.24 * p.tail,
      coverage90: Math.min(95, p.coverage + (rand() - 0.5) * 2),
    }
  })
}

export function simulatePipeline(filters: Filters, overrides: Record<string, RowOverride> = {}): PipelineHealth {
  const rows = simulateInventory(filters, overrides)
  const failing = Array.from(new Set(rows.map((r) => r.dqIssue).filter((i): i is NonNullable<typeof i> => Boolean(i))))
  const bronzeRows = 48210 + rows.length * 37
  const silverTotal = 21
  const silverPassed = silverTotal - failing.length
  return {
    stages: [
      { id: "bronze", rows: bronzeRows, rulesPassed: 4, rulesTotal: 4 },
      { id: "silver", rows: bronzeRows - rows.filter((r) => r.status === "quarantined").length * 112, rulesPassed: silverPassed, rulesTotal: silverTotal },
      { id: "gold", rows: rows.length * 365, rulesPassed: 4, rulesTotal: 4 },
    ],
    rulesPassed: 8 + silverPassed,
    rulesTotal: 8 + silverTotal,
    failingRules: failing,
  }
}

const money = (value: number, lang: Lang) =>
  new Intl.NumberFormat(lang === "fr" ? "fr-FR" : "en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).format(value)

export function simulateCopilot(promptId: CopilotPromptId, question: string, filters: Filters, lang: Lang, overrides: Record<string, RowOverride> = {}): CopilotAnswer {
  const id = `${promptId}-${Date.now()}`
  const fr = lang === "fr"

  if (promptId === "stockout14") {
    const rows = simulateInventory({ ...filters, hub: "ALL", category: filters.category }, overrides, lang)
      .filter((r) => r.status !== "quarantined" && r.daysOfCover < 14)
      .sort((a, b) => a.daysOfCover - b.daysOfCover)
      .slice(0, 4)
    const lines = rows.map((r) => `• ${hubLabel(r.hub)} — ${r.sku}: ${r.daysOfCover.toFixed(1)} ${fr ? "jours de couverture P90" : "days of P90 cover"}`)
    const answer = rows.length
      ? (fr
          ? `${rows.length} position(s) passent sous 14 jours de couverture au scénario P90 :\n${lines.join("\n")}\nAction : déclencher un réapprovisionnement prioritaire pour ces positions et vérifier le dédouanement en cours.`
          : `${rows.length} position(s) fall below 14 days of cover under the P90 demand scenario:\n${lines.join("\n")}\nAction: trigger priority replenishment for these positions and confirm in-flight customs clearance.`)
      : fr
        ? "Aucun hub ne passe sous 14 jours de couverture au scénario P90 avec les filtres actuels."
        : "No hub falls below 14 days of cover under the P90 scenario for the current filters."
    return {
      id,
      promptId,
      question,
      answer,
      sql: `SELECT hub_id, sku,\n       (on_hand + in_transit) / NULLIF(p90_daily_demand, 0) AS p90_days_of_cover\nFROM gold.inventory_position ip\nJOIN gold.demand_forecast f USING (hub_id, sku)\nWHERE f.horizon_day = 1\n  AND ip.dq_status = 'PASSED'${filters.category !== "ALL" ? `\n  AND ip.category = '${filters.category}'` : ""}\n  AND (on_hand + in_transit) / NULLIF(p90_daily_demand, 0) < 14\nORDER BY p90_days_of_cover ASC;`,
      sop: {
        code: "SOP-INV-007",
        title: fr ? "Escalade des ruptures de stock" : "Stockout Escalation Protocol",
        excerpt: fr
          ? "§3.2 — Toute position sous 14 jours de couverture P90 doit être escaladée au planificateur régional sous 24 h, avec une option de fret express chiffrée."
          : "§3.2 — Any position below 14 days of P90 cover must be escalated to the regional planner within 24h with a costed expedite option attached.",
      },
    }
  }

  if (promptId === "airVsSea") {
    const scenarioFilters: Filters = { ...filters, hub: "HUB-BKO", category: "medical" }
    const sea = simulateScenario({ filters: scenarioFilters, extraDelay: 5, surge: 1.1, airShare: 0 })
    const air = simulateScenario({ filters: scenarioFilters, extraDelay: 5, surge: 1.1, airShare: 100 })
    const best = sea.optimalAirShare
    const answer = fr
      ? `Vaccins Bamako (HUB-BKO), horizon ${filters.horizon} j, +5 j de retard douanier à Dakar, demande x1,1 :\n• 100 % maritime/routier : coût total ${money(sea.baseline.total, lang)} (dont pénalité de rupture ${money(sea.baseline.stockoutPenalty, lang)}).\n• 100 % aérien : coût total ${money(air.mitigated.total, lang)} (fret aérien ${money(air.mitigated.airFreight, lang)}).\n• Mix optimal : ${best} % aérien, économie nette ${money(sea.optimalNetSaved, lang)}.\nRecommandation : ${best > 0 ? `basculer ${best} % du volume vers l'aérien via BKO jusqu'à normalisation du corridor.` : "maintenir le plan maritime/routier."}`
      : `Bamako vaccines (HUB-BKO), ${filters.horizon}-day horizon, +5 days Dakar customs delay, 1.1x demand:\n• 100% sea/road: total cost ${money(sea.baseline.total, lang)} (incl. ${money(sea.baseline.stockoutPenalty, lang)} stockout penalty).\n• 100% air: total cost ${money(air.mitigated.total, lang)} (${money(air.mitigated.airFreight, lang)} air freight).\n• Optimal mix: ${best}% air, net saving ${money(sea.optimalNetSaved, lang)}.\nRecommendation: ${best > 0 ? `shift ${best}% of volume to air into BKO until the corridor normalizes.` : "keep the sea/road plan."}`
    return {
      id,
      promptId,
      question,
      answer,
      sql: `WITH lane AS (\n  SELECT mode, avg_transit_days, cost_per_kg\n  FROM gold.freight_lanes\n  WHERE origin = 'HUB-DKR' AND destination = 'HUB-BKO'\n    AND sku_family = 'MED-VAC'\n)\nSELECT mode,\n       avg_transit_days + customs_p50_days + 5 AS lead_time_days,\n       cost_per_kg * forecast_kg AS freight_cost,\n       stockout_units * unit_margin * 1.6 AS stockout_penalty\nFROM lane\nCROSS JOIN gold.replenishment_plan_${filters.horizon}d;`,
      sop: {
        code: "SOP-CUS-012",
        title: fr ? "Transit corridor Dakar–Bamako (ISRT CEDEAO)" : "Dakar–Bamako Corridor Transit (ECOWAS ISRT)",
        excerpt: fr
          ? "§5.1 — Les produits de la chaîne du froid bloqués plus de 72 h au poste de Kati déclenchent une revue de fret aérien d'urgence. Le carnet ISRT et le certificat d'origine doivent accompagner chaque envoi."
          : "§5.1 — Cold-chain consignments held more than 72h at the Kati customs post trigger an emergency air-freight review. ISRT carnet and certificate of origin must accompany every shipment.",
      },
    }
  }

  if (promptId === "serviceLevel") {
    const current = simulateKpis(filters, overrides).workingCapital
    const raised = simulateKpis({ ...filters, serviceLevel: 99 }, overrides).workingCapital
    const delta = raised - current
    const answer = fr
      ? `Passer le niveau de service de ${filters.serviceLevel.toFixed(1)} % à 99 % fait évoluer le capital immobilisé en stock de sécurité de ${money(current, lang)} à ${money(raised, lang)} (${delta >= 0 ? "+" : ""}${money(delta, lang)}).\nLe gain marginal de taux de service diminue au-delà de 97 % : privilégier 99 % uniquement pour les vaccins et les émetteurs 5G critiques.`
      : `Raising service level from ${filters.serviceLevel.toFixed(1)}% to 99% moves safety-stock working capital from ${money(current, lang)} to ${money(raised, lang)} (${delta >= 0 ? "+" : ""}${money(delta, lang)}).\nMarginal fill-rate gains flatten beyond 97%: reserve 99% for vaccines and critical 5G transceivers only.`
    return {
      id,
      promptId,
      question,
      answer,
      sql: `SELECT hub_id, sku,\n       NORM_INV(0.99) * demand_std * SQRT(lead_time_days) AS ss_units_99,\n       NORM_INV(${(filters.serviceLevel / 100).toFixed(3)}) * demand_std * SQRT(lead_time_days) AS ss_units_now,\n       (ss_units_99 - ss_units_now) * landed_unit_cost AS wc_delta_usd\nFROM gold.safety_stock_inputs${filters.hub !== "ALL" ? `\nWHERE hub_id = '${filters.hub}'` : ""};`,
      sop: {
        code: "SOP-FIN-003",
        title: fr ? "Politique de stock de sécurité" : "Safety Stock Policy",
        excerpt: fr
          ? "§2.4 — Les niveaux de service supérieurs à 97 % nécessitent l'approbation du contrôleur financier régional et une justification par criticité SKU."
          : "§2.4 — Service levels above 97% require regional finance controller approval and a per-SKU criticality justification.",
      },
    }
  }

  return {
    id,
    promptId,
    question,
    answer: fr
      ? "Je peux analyser les risques de rupture, comparer les modes de fret et chiffrer l'impact du niveau de service. Essayez une question sur une rupture, le fret aérien/maritime ou le stock de sécurité."
      : "I can analyse stockout risk, compare freight modes, and price service-level changes. Try asking about stockouts, air vs. sea freight, or safety stock.",
    sql: "-- No query generated: intent not recognised.",
    sop: {
      code: "SOP-GEN-000",
      title: fr ? "Guide d'utilisation du Copilot" : "Copilot Usage Guide",
      excerpt: fr ? "Le Copilot répond uniquement à partir des marts Gold validés." : "The Copilot answers exclusively from validated Gold marts.",
    },
  }
}

export function routeCopilotQuestion(question: string): CopilotPromptId {
  const q = question.toLowerCase()
  if (/(stockout|rupture|risk|risque|cover|couverture)/.test(q)) return "stockout14"
  if (/(air|sea|freight|fret|maritime|vaccin)/.test(q)) return "airVsSea"
  if (/(service|safety|sécurité|securite|capital|working)/.test(q)) return "serviceLevel"
  return "freeform"
}
