import type { Metadata, Viewport } from "next"
import { IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google"
import { TooltipProvider } from "@/components/ui/tooltip"
import "./globals.css"

const plexSans = IBM_Plex_Sans({ variable: "--font-plex-sans", subsets: ["latin"], weight: ["400", "500", "600", "700"] })
const plexMono = IBM_Plex_Mono({ variable: "--font-plex-mono", subsets: ["latin"], weight: ["400", "500", "600"] })

export const metadata: Metadata = {
  title: "AfriChain | GlobalFlow AI Control Tower",
  description:
    "Probabilistic demand forecasting, disruption simulation, medallion data quality, and AI replenishment copilot for West African and European supply hubs.",
}

export const viewport: Viewport = {
  themeColor: "#1a1f29",
  colorScheme: "dark",
}

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${plexSans.variable} ${plexMono.variable} dark bg-background antialiased`}>
      <body className="min-h-dvh bg-background font-sans text-foreground">
        <TooltipProvider>{children}</TooltipProvider>
      </body>
    </html>
  )
}
