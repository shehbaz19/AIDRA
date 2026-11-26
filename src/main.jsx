import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import AIDRA from './AIDRA.jsx'
import ErrorBoundary from './ErrorBoundary.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <ErrorBoundary>
      <AIDRA />
    </ErrorBoundary>
  </StrictMode>
)