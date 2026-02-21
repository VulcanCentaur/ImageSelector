import type { RankResponse } from '../types'

const API_BASE = import.meta.env.VITE_API_URL ?? ''

export async function rankImages(files: File[]): Promise<RankResponse> {
  const formData = new FormData()
  files.forEach((file) => formData.append('images', file))

  const res = await fetch(`${API_BASE}/api/rank`, {
    method: 'POST',
    body: formData,
  })

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail ?? `Request failed: ${res.status}`)
  }

  return res.json() as Promise<RankResponse>
}

export async function healthCheck(): Promise<{ status: string }> {
  const res = await fetch(`${API_BASE}/health`)
  if (!res.ok) throw new Error('Backend unavailable')
  return res.json() as Promise<{ status: string }>
}
