import { Compass } from 'lucide-react'
import { Link, Navigate, Route, Routes } from 'react-router-dom'

import { Layout } from './components/Layout'
import { ModelTabs } from './components/ModelTabs'
import { ToastProvider } from './components/Toasts'
import { EmptyState } from './components/ui'
import { ComparePage } from './pages/Compare'
import { HistoryPage } from './pages/History'
import { NewAnalysisPage } from './pages/NewAnalysis'
import { OverviewPage } from './pages/Overview'
import { ResearchPage } from './pages/Research'
import { ResultsIndexPage, ResultsPage } from './pages/Results'
import { SettingsPage } from './pages/Settings'

function NotFound() {
  return (
    <EmptyState icon={<Compass className="h-8 w-8" />} title="Page not found" action={<Link className="text-forest underline underline-offset-4" to="/">Back to overview</Link>}>
      This address does not match any TerraVision page.
    </EmptyState>
  )
}

export default function App() {
  return (
    <ToastProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<OverviewPage />} />
          <Route path="new" element={<NewAnalysisPage />} />
          <Route path="map" element={<Navigate to="/new?source=satellite" replace />} />
          <Route path="results" element={<ResultsIndexPage />} />
          <Route path="results/:id" element={<ResultsPage />} />
          <Route path="compare" element={<><ModelTabs /><ComparePage /></>} />
          <Route path="history" element={<HistoryPage />} />
          <Route path="research" element={<><ModelTabs /><ResearchPage /></>} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </ToastProvider>
  )
}
