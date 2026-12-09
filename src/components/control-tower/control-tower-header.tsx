"use client"

import { Bot, Database, RotateCcw, Upload } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { HUBS } from "@/lib/reference-data"
import type { CategoryId, HubId, Lang } from "@/lib/types"
import { isLiveBackend } from "@/services/api"
import { useDashboard } from "./dashboard-provider"

export function ControlTowerHeader({ onUpload }: { onUpload: () => void }) {
  const { t, lang, setLang, filters, setHub, setCategory, loadSampleData, setCopilotOpen, uploadedHistory } = useDashboard()

  const hubItems = [{ value: "ALL", label: t("allHubs") }, ...HUBS.map((h) => ({ value: h.id, label: `${h.city} (${h.id})` }))]
  const categoryItems = [
    { value: "ALL", label: t("allCategories") },
    { value: "telecom", label: t("cat.telecom") },
    { value: "medical", label: t("cat.medical") },
    { value: "agro", label: t("cat.agro") },
  ]

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-background/95 backdrop-blur">
      <div className="flex flex-col gap-3 px-4 py-3 md:px-6 xl:flex-row xl:items-center xl:justify-between">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div aria-hidden className="flex size-9 items-center justify-center rounded-md bg-primary font-mono text-sm font-semibold text-primary-foreground">
              AC
            </div>
            <div className="flex flex-col">
              <h1 className="text-base leading-tight font-semibold text-balance">
                {t("appName")} <span className="text-muted-foreground">|</span> {t("appSuffix")}
              </h1>
              <p className="flex items-center gap-1.5 font-mono text-xs text-muted-foreground">
                <span className={`inline-block size-1.5 rounded-full ${isLiveBackend ? "bg-success" : "bg-primary"}`} aria-hidden />
                {isLiveBackend ? t("liveBackend") : t("simulation")} · {uploadedHistory ? t("sourceUpload") : t("sourceSample")}
              </p>
            </div>
          </div>
          <LanguageToggle lang={lang} onChange={setLang} className="xl:hidden" />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Select items={hubItems} value={filters.hub} onValueChange={(v) => v && setHub(v as HubId)}>
            <SelectTrigger aria-label={t("hub")} className="w-48">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {hubItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select items={categoryItems} value={filters.category} onValueChange={(v) => v && setCategory(v as CategoryId)}>
            <SelectTrigger aria-label={t("category")} className="w-56">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {categoryItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button variant="outline" onClick={loadSampleData}>
            {uploadedHistory ? <RotateCcw data-icon="inline-start" /> : <Database data-icon="inline-start" />}
            {t("loadSample")}
          </Button>
          <Button variant="outline" onClick={onUpload}>
            <Upload data-icon="inline-start" />
            {t("uploadCsv")}
          </Button>
          <Button onClick={() => setCopilotOpen(true)}>
            <Bot data-icon="inline-start" />
            {t("copilot")}
          </Button>
          <LanguageToggle lang={lang} onChange={setLang} className="hidden xl:flex" />
        </div>
      </div>
    </header>
  )
}

function LanguageToggle({ lang, onChange, className = "" }: { lang: Lang; onChange: (lang: Lang) => void; className?: string }) {
  return (
    <div role="group" aria-label="Language" className={`flex items-center rounded-md border border-border p-0.5 font-mono text-xs ${className}`}>
      {(["en", "fr"] as const).map((code) => (
        <button
          key={code}
          type="button"
          aria-pressed={lang === code}
          onClick={() => onChange(code)}
          className={`rounded px-2 py-1 uppercase transition-colors ${lang === code ? "bg-secondary text-foreground" : "text-muted-foreground hover:text-foreground"}`}
        >
          {code}
        </button>
      ))}
    </div>
  )
}
