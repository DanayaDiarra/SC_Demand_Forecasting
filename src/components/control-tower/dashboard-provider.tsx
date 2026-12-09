"use client"

import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react"
import { translate, type TranslationKey } from "@/lib/i18n"
import type { CategoryId, Filters, HistoryPoint, HubId, Lang, RowOverride } from "@/lib/types"

interface DashboardState {
  lang: Lang
  setLang: (lang: Lang) => void
  filters: Filters
  setHub: (hub: HubId) => void
  setCategory: (category: CategoryId) => void
  setServiceLevel: (value: number) => void
  setHorizon: (value: number) => void
  overrides: Record<string, RowOverride>
  setOverride: (id: string, value: RowOverride | null) => void
  uploadedHistory: HistoryPoint[] | undefined
  setUploadedHistory: (history: HistoryPoint[] | undefined) => void
  loadSampleData: () => void
  copilotOpen: boolean
  setCopilotOpen: (open: boolean) => void
  t: (key: TranslationKey, vars?: Record<string, string | number>) => string
}

const DashboardContext = createContext<DashboardState | null>(null)

export const DEFAULT_FILTERS: Filters = { hub: "ALL", category: "ALL", serviceLevel: 95, horizon: 30 }

export function DashboardProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>("en")
  const [filters, setFilters] = useState<Filters>(DEFAULT_FILTERS)
  const [overrides, setOverrides] = useState<Record<string, RowOverride>>({})
  const [uploadedHistory, setUploadedHistory] = useState<HistoryPoint[] | undefined>()
  const [copilotOpen, setCopilotOpen] = useState(false)

  const setOverride = useCallback((id: string, value: RowOverride | null) => {
    setOverrides((current) => {
      const next = { ...current }
      if (value) next[id] = value
      else delete next[id]
      return next
    })
  }, [])

  const loadSampleData = useCallback(() => {
    setFilters(DEFAULT_FILTERS)
    setOverrides({})
    setUploadedHistory(undefined)
  }, [])

  const value = useMemo<DashboardState>(
    () => ({
      lang,
      setLang,
      filters,
      setHub: (hub) => setFilters((f) => ({ ...f, hub })),
      setCategory: (category) => setFilters((f) => ({ ...f, category })),
      setServiceLevel: (serviceLevel) => setFilters((f) => ({ ...f, serviceLevel })),
      setHorizon: (horizon) => setFilters((f) => ({ ...f, horizon })),
      overrides,
      setOverride,
      uploadedHistory,
      setUploadedHistory,
      loadSampleData,
      copilotOpen,
      setCopilotOpen,
      t: (key, vars) => translate(lang, key, vars),
    }),
    [lang, filters, overrides, setOverride, uploadedHistory, loadSampleData, copilotOpen],
  )

  return <DashboardContext.Provider value={value}>{children}</DashboardContext.Provider>
}

export function useDashboard() {
  const context = useContext(DashboardContext)
  if (!context) throw new Error("useDashboard must be used within DashboardProvider")
  return context
}
