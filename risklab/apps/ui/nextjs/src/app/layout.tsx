import type { Metadata } from "next"
import { Geist, Geist_Mono } from "next/font/google"
import "./globals.css"
import { AppSidebar } from "@/components/layout/app-sidebar"
import { QueryProvider } from "@/providers/query-provider"

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] })
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] })

export const metadata: Metadata = {
  title: "RiskLab — Market Data & Risk Factor Platform",
  description: "Quantitative finance risk factor pipeline",
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="flex h-full">
        <QueryProvider>
          <AppSidebar />
          <main className="flex-1 overflow-y-auto bg-background">{children}</main>
        </QueryProvider>
      </body>
    </html>
  )
}
