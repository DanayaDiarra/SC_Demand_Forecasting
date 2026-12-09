"use client"

import { ArrowRight, CircleAlert, CircleCheck } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useInventory, usePipelineHealth } from "@/hooks/use-control-tower-data"
import { formatNumber, type TranslationKey } from "@/lib/i18n"
import { HUBS } from "@/lib/reference-data"
import type { InventoryRow, InventoryStatus } from "@/lib/types"
import { useDashboard } from "./dashboard-provider"

const STATUS_STYLES: Record<InventoryStatus, string> = {
  healthy: "border-success/40 bg-success/10 text-success",
  watchlist: "border-primary/40 bg-primary/10 text-primary",
  stockout: "border-destructive/50 bg-destructive/15 text-destructive",
  quarantined: "border-border bg-muted text-muted-foreground",
}

export function InventoryView() {
  return (
    <div className="flex flex-col gap-4">
      <PipelineHealthPanel />
      <InventoryTable />
    </div>
  )
}

function PipelineHealthPanel() {
  const { t, lang } = useDashboard()
  const { data } = usePipelineHealth()
  if (!data) return null
  const allPassed = data.rulesPassed === data.rulesTotal

  return (
    <section className="flex flex-col gap-4 rounded-lg border border-border bg-card p-4 md:p-5">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex flex-col gap-1">
          <h2 className="text-lg font-semibold">{t("inv.pipeline")}</h2>
          <p className="text-sm leading-relaxed text-muted-foreground">{t("inv.pipelineBody")}</p>
        </div>
        <span className={`flex w-fit items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-sm ${allPassed ? "border-success/40 text-success" : "border-primary/40 text-primary"}`}>
          {allPassed ? <CircleCheck className="size-4" aria-hidden /> : <CircleAlert className="size-4" aria-hidden />}
          {t("inv.rulesPassed", { passed: data.rulesPassed, total: data.rulesTotal })}
        </span>
      </div>
      <ol className="flex flex-col gap-2 md:flex-row md:items-stretch">
        {data.stages.map((stage, index) => {
          const ok = stage.rulesPassed === stage.rulesTotal
          return (
            <li key={stage.id} className="flex flex-1 items-center gap-2">
              <div className={`flex flex-1 flex-col gap-1 rounded-md border p-3 ${ok ? "border-border" : "border-primary/50"}`}>
                <p className="text-sm font-medium">{t(`inv.${stage.id}` as TranslationKey)}</p>
                <p className="font-mono text-xs text-muted-foreground">
                  {formatNumber(lang, stage.rows)} {t("inv.rows")} · {stage.rulesPassed}/{stage.rulesTotal}
                </p>
                <div className="h-1 overflow-hidden rounded-full bg-muted" aria-hidden>
                  <div className={`h-full ${ok ? "bg-success" : "bg-primary"}`} style={{ width: `${(stage.rulesPassed / stage.rulesTotal) * 100}%` }} />
                </div>
              </div>
              {index < data.stages.length - 1 && <ArrowRight className="hidden size-4 shrink-0 text-muted-foreground md:block" aria-hidden />}
            </li>
          )
        })}
      </ol>
      {data.failingRules.length > 0 && (
        <p className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          {t("inv.failing")}:
          {data.failingRules.map((rule) => (
            <code key={rule} className="rounded bg-muted px-1.5 py-0.5 font-mono text-primary">
              {t(`inv.rule.${rule}` as TranslationKey)}
            </code>
          ))}
        </p>
      )}
    </section>
  )
}

function InventoryTable() {
  const { t, lang, overrides, setOverride } = useDashboard()
  const { data } = useInventory()
  if (!data) return null

  const sorted = [...data].sort((a, b) => order(a) - order(b) || a.daysOfCover - b.daysOfCover)

  return (
    <section className="flex flex-col gap-4 rounded-lg border border-border bg-card p-4 md:p-5">
      <div className="flex flex-col gap-1">
        <h2 className="text-lg font-semibold">{t("inv.table")}</h2>
        <p className="text-sm leading-relaxed text-muted-foreground">{t("inv.tableBody")}</p>
      </div>
      <div className="max-h-[32rem] overflow-auto rounded-md border border-border">
        <Table>
          <TableHeader className="sticky top-0 bg-card">
            <TableRow>
              <TableHead>{t("hub")}</TableHead>
              <TableHead>{t("inv.sku")}</TableHead>
              <TableHead className="text-right">{t("inv.onHand")}</TableHead>
              <TableHead className="text-right">{t("inv.inTransit")}</TableHead>
              <TableHead className="text-right">{t("reorderPoint")}</TableHead>
              <TableHead className="text-right">{t("inv.cover")}</TableHead>
              <TableHead>{t("inv.status")}</TableHead>
              <TableHead className="text-right">{t("inv.action")}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {sorted.map((row) => (
              <TableRow key={row.id}>
                <TableCell className="font-mono text-xs">{HUBS.find((h) => h.id === row.hub)?.code}</TableCell>
                <TableCell>
                  <div className="flex flex-col">
                    <span className="font-mono text-xs">{row.sku}</span>
                    <span className="text-xs text-muted-foreground">{row.name}</span>
                  </div>
                </TableCell>
                <TableCell className={`text-right font-mono tabular-nums ${row.onHand < 0 ? "text-destructive" : ""}`}>{formatNumber(lang, row.onHand)}</TableCell>
                <TableCell className="text-right font-mono tabular-nums">{formatNumber(lang, row.inTransit)}</TableCell>
                <TableCell className="text-right font-mono tabular-nums">{formatNumber(lang, row.reorderPoint)}</TableCell>
                <TableCell className="text-right font-mono tabular-nums">
                  {formatNumber(lang, row.daysOfCover, 1)} {t("daysShort")}
                </TableCell>
                <TableCell>
                  <div className="flex flex-col items-start gap-1">
                    <Badge variant="outline" className={STATUS_STYLES[row.status]}>
                      {t(`status.${row.status}`)}
                    </Badge>
                    {row.dqIssue && <span className="text-xs text-muted-foreground">{t(`dq.${row.dqIssue}`)}</span>}
                    {row.manuallyQuarantined && <span className="text-xs text-muted-foreground">{t("dq.manual")}</span>}
                  </div>
                </TableCell>
                <TableCell className="text-right">
                  <RowAction row={row} overridden={Boolean(overrides[row.id])} onResolve={() => setOverride(row.id, "resolved")} onQuarantine={() => setOverride(row.id, "quarantined")} onRelease={() => setOverride(row.id, null)} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </section>
  )
}

function order(row: InventoryRow) {
  return { quarantined: 0, stockout: 1, watchlist: 2, healthy: 3 }[row.status]
}

function RowAction({ row, overridden, onResolve, onQuarantine, onRelease }: { row: InventoryRow; overridden: boolean; onResolve: () => void; onQuarantine: () => void; onRelease: () => void }) {
  const { t } = useDashboard()
  if (row.dqIssue)
    return (
      <Button size="sm" variant="outline" onClick={onResolve} aria-label={`${t("inv.resolve")} ${row.sku} ${row.hub}`}>
        {t("inv.resolve")}
      </Button>
    )
  if (row.manuallyQuarantined || overridden)
    return (
      <Button size="sm" variant="ghost" onClick={onRelease} aria-label={`${t("inv.release")} ${row.sku} ${row.hub}`}>
        {t("inv.release")}
      </Button>
    )
  return (
    <Button size="sm" variant="ghost" onClick={onQuarantine} aria-label={`${t("inv.quarantine")} ${row.sku} ${row.hub}`}>
      {t("inv.quarantine")}
    </Button>
  )
}
