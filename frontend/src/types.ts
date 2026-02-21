export interface RankScores {
  final_score: number
  nima_score: number
  clip_score: number
  sharpness_normalized: number
  exposure: number
  vibrancy: number
  horizon_alignment: number
}

export interface RankingEntry {
  filename: string
  final_score: number
  nima_score: number
  clip_score: number
  sharpness_normalized: number
  exposure: number
  vibrancy: number
  horizon_alignment: number
}

export interface RankResponse {
  best_image_base64: string
  best_image_media_type: string
  best_filename: string
  scores: RankScores
  ranking: RankingEntry[]
}
