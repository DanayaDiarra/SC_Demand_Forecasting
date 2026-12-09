import { DashboardProvider } from "@/components/control-tower/dashboard-provider"
import { DashboardShell } from "@/components/control-tower/dashboard-shell"

export default function Page() {
  return (
    <DashboardProvider>
      <DashboardShell />
    </DashboardProvider>
  )
}
