"use client"

import { useState, type ChangeEvent } from "react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import type { HistoryPoint } from "@/lib/types"
import { useDashboard } from "./dashboard-provider"

const MAX_BYTES = 2 * 1024 * 1024

function parseCsv(text: string): { rows: HistoryPoint[]; headerOk: boolean } {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean)
  const header = (lines[0] ?? "").toLowerCase().split(",").map((h) => h.trim())
  const dateIdx = header.indexOf("date")
  const demandIdx = header.indexOf("demand")
  if (dateIdx < 0 || demandIdx < 0) return { rows: [], headerOk: false }
  const rows: HistoryPoint[] = []
  for (const line of lines.slice(1)) {
    const cells = line.split(",")
    const date = cells[dateIdx]?.trim()
    const demand = Number(cells[demandIdx])
    if (date && /^\d{4}-\d{2}-\d{2}$/.test(date) && Number.isFinite(demand) && demand >= 0) rows.push({ date, demand })
  }
  rows.sort((a, b) => a.date.localeCompare(b.date))
  return { rows, headerOk: true }
}

export function UploadCsvDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t, setUploadedHistory } = useDashboard()
  const [rows, setRows] = useState<HistoryPoint[]>([])
  const [error, setError] = useState<string | null>(null)

  async function onFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    setRows([])
    setError(null)
    if (!file || file.size > MAX_BYTES) return
    const result = parseCsv(await file.text())
    if (!result.headerOk) return setError(t("up.errorHeader"))
    if (result.rows.length < 14) return setError(t("up.errorRows", { count: result.rows.length }))
    setRows(result.rows)
  }

  function apply() {
    setUploadedHistory(rows)
    onOpenChange(false)
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{t("up.title")}</DialogTitle>
          <DialogDescription>{t("up.body")}</DialogDescription>
        </DialogHeader>
        <div className="flex flex-col gap-3">
          <label htmlFor="csv-file" className="text-sm font-medium">
            {t("up.choose")}
          </label>
          <input id="csv-file" type="file" accept=".csv,text/csv" onChange={onFile} className="text-sm file:mr-3 file:rounded-md file:border-0 file:bg-secondary file:px-3 file:py-1.5 file:text-foreground" />
          <div className="flex flex-col gap-1">
            <p className="text-xs text-muted-foreground">{t("up.template")}</p>
            <pre className="rounded bg-background p-2 font-mono text-xs text-muted-foreground">{"date,demand\n2026-10-01,412\n2026-10-02,398"}</pre>
          </div>
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
          {rows.length > 0 && <p className="text-sm text-success">{t("up.parsed", { count: rows.length, from: rows[0].date, to: rows[rows.length - 1].date })}</p>}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            {t("up.cancel")}
          </Button>
          <Button onClick={apply} disabled={rows.length === 0}>
            {t("up.apply")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
