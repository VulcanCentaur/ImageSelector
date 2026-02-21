import { useCallback, useState } from 'react'
import { rankImages } from './api/client'
import type { RankResponse } from './types'
import { ResultView } from './components/ResultView'
import { UploadZone } from './components/UploadZone'

const REQUIRED = 10

function App() {
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<RankResponse | null>(null)

  const handleSelect = useCallback((files: File[]) => {
    setResult(null)
    setError(null)
    setSelectedFiles(files)
  }, [])

  const handleRank = useCallback(async () => {
    if (selectedFiles.length !== REQUIRED) return
    setError(null)
    setLoading(true)
    try {
      const data = await rankImages(selectedFiles)
      setResult(data)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Request failed')
    } finally {
      setLoading(false)
    }
  }, [selectedFiles])

  const handleReset = useCallback(() => {
    setResult(null)
    setError(null)
    setSelectedFiles([])
  }, [])

  return (
    <div className="app">
      <header className="header">
        <h1>Landscape Aesthetic Ranker</h1>
        <p>Upload 10 landscape images. We’ll pick the best one using NIMA + CLIP.</p>
      </header>

      <main className="main">
        {result ? (
          <ResultView data={result} onReset={handleReset} />
        ) : (
          <>
            <UploadZone onSelect={handleSelect} disabled={loading} />
            {error && <div className="error" role="alert">{error}</div>}
            <button
              type="button"
              className="rank-btn"
              disabled={selectedFiles.length !== REQUIRED || loading}
              onClick={handleRank}
            >
              {loading ? 'Ranking…' : 'Rank images'}
            </button>
          </>
        )}
      </main>
    </div>
  )
}

export default App
