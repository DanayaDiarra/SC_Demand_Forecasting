"use client"

import { useState } from "react"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ControlTowerHeader } from "./control-tower-header"
import { CopilotDrawer } from "./copilot-drawer"
import { useDashboard } from "./dashboard-provider"
import { ForecastView } from "./forecast-view"
import { InventoryView } from "./inventory-view"
import { KpiRow } from "./kpi-row"
import { ModelPerformanceView } from "./model-performance-view"
import { ParametersPanel } from "./parameters-panel"
import { SimulatorView } from "./simulator-view"
import { UploadCsvDialog } from "./upload-csv-dialog"

export function DashboardShell() {
  const { t } = useDashboard()
  const [uploadOpen, setUploadOpen] = useState(false)

  return (
    <div className="flex min-h-dvh flex-col">
      <ControlTowerHeader onUpload={() => setUploadOpen(true)} />
      <div className="flex flex-1 flex-col md:flex-row">
        <ParametersPanel />
        <main className="flex min-w-0 flex-1 flex-col gap-5 p-4 md:p-6">
          <KpiRow />
          <Tabs defaultValue="forecast" className="gap-4">
            <TabsList variant="line" className="w-full justify-start overflow-x-auto border-b border-border">
              <TabsTrigger value="forecast" className="flex-none">{t("tab.forecast")}</TabsTrigger>
              <TabsTrigger value="simulator" className="flex-none">{t("tab.simulator")}</TabsTrigger>
              <TabsTrigger value="inventory" className="flex-none">{t("tab.inventory")}</TabsTrigger>
              <TabsTrigger value="models" className="flex-none">{t("tab.models")}</TabsTrigger>
            </TabsList>
            <TabsContent value="forecast">
              <ForecastView />
            </TabsContent>
            <TabsContent value="simulator">
              <SimulatorView />
            </TabsContent>
            <TabsContent value="inventory">
              <InventoryView />
            </TabsContent>
            <TabsContent value="models">
              <ModelPerformanceView />
            </TabsContent>
          </Tabs>
        </main>
      </div>
      <CopilotDrawer />
      <UploadCsvDialog open={uploadOpen} onOpenChange={setUploadOpen} />
    </div>
  )
}
