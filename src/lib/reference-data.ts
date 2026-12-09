import type { CategoryId, HubId } from "./types"

export interface HubMeta {
  id: Exclude<HubId, "ALL">
  city: string
  code: string
  seaLeadDays: number
  customsDays: number
  demandWeight: number
}

export const HUBS: HubMeta[] = [
  { id: "HUB-BKO", city: "Bamako", code: "BKO", seaLeadDays: 24, customsDays: 8.6, demandWeight: 1.0 },
  { id: "HUB-DKR", city: "Dakar", code: "DKR", seaLeadDays: 16, customsDays: 5.2, demandWeight: 1.2 },
  { id: "HUB-ABJ", city: "Abidjan", code: "ABJ", seaLeadDays: 15, customsDays: 4.1, demandWeight: 1.1 },
  { id: "HUB-RTM", city: "Rotterdam", code: "RTM", seaLeadDays: 8, customsDays: 1.6, demandWeight: 1.5 },
  { id: "HUB-LED", city: "St. Petersburg", code: "LED", seaLeadDays: 12, customsDays: 4.5, demandWeight: 0.8 },
]

export interface CategoryMeta {
  id: Exclude<CategoryId, "ALL">
  baseDaily: number
  cv: number
  weightKg: number
}

export const CATEGORIES: CategoryMeta[] = [
  { id: "telecom", baseDaily: 9, cv: 0.28, weightKg: 18 },
  { id: "medical", baseDaily: 60, cv: 0.35, weightKg: 3.5 },
  { id: "agro", baseDaily: 140, cv: 0.22, weightKg: 25 },
]

export interface SkuMeta {
  sku: string
  category: Exclude<CategoryId, "ALL">
  name: { en: string; fr: string }
  share: number
  unitCost: number
}

export const SKUS: SkuMeta[] = [
  { sku: "TEL-5G-TRX64", category: "telecom", share: 0.55, unitCost: 1850, name: { en: "5G Massive MIMO Transceiver 64T64R", fr: "Émetteur-récepteur 5G MIMO 64T64R" } },
  { sku: "TEL-FIB-SM48", category: "telecom", share: 0.45, unitCost: 920, name: { en: "Single-mode Fiber Cable 48C (km)", fr: "Câble fibre monomode 48C (km)" } },
  { sku: "MED-VAC-2C8", category: "medical", share: 0.65, unitCost: 210, name: { en: "Vaccine Carton (2-8 °C)", fr: "Carton de vaccins (2-8 °C)" } },
  { sku: "MED-SOL-CC50", category: "medical", share: 0.35, unitCost: 340, name: { en: "Solar Cold-Chain Carrier 50L", fr: "Glacière solaire chaîne du froid 50L" } },
  { sku: "AGR-BIO-AMN", category: "agro", share: 0.6, unitCost: 58, name: { en: "Amino-Acid Biostimulant 20L", fr: "Biostimulant aux acides aminés 20L" } },
  { sku: "AGR-BIO-KLP", category: "agro", share: 0.4, unitCost: 74, name: { en: "Kelp Extract Biostimulant 20L", fr: "Biostimulant extrait d'algues 20L" } },
]

export const LEGACY_BENCHMARK = {
  label: "Rossmann Store 1 · XGBoost (legacy_streamlit)",
  rmse: 300.2,
  mae: 212.7,
  meanDemand: 3868.1,
  days: 30,
}

export function hubLabel(id: HubId): string {
  const hub = HUBS.find((h) => h.id === id)
  return hub ? `${hub.city} (${hub.id})` : id
}
