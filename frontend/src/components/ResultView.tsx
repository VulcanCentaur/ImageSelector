import type { RankResponse } from '../types'

interface ResultViewProps {
  data: RankResponse
  onReset: () => void
}

export function ResultView({ data, onReset }: ResultViewProps) {
  const dataUrl = `data:${data.best_image_media_type};base64,${data.best_image_base64}`

  return (
    <section className="result-view">
      <h2>Best image for posting</h2>
      <div className="best-image-wrap">
        <img
          src={dataUrl}
          alt={data.best_filename}
          className="best-image"
        />
      </div>
      <p className="best-filename">{data.best_filename}</p>
      <div className="scores">
        <h3>Score breakdown</h3>
        <ul>
          <li><strong>Final score</strong>: {data.scores.final_score}/10</li>
          <li>NIMA aesthetic: {data.scores.nima_score}/10</li>
          <li>CLIP semantic: {data.scores.clip_score}/1</li>
          <li>Sharpness: {data.scores.sharpness_normalized}/1</li>
          <li>Exposure: {data.scores.exposure}/1</li>
          <li>Vibrancy: {data.scores.vibrancy}/1</li>
          <li>Horizon: {data.scores.horizon_alignment}/1</li>
        </ul>
      </div>
      <div className="ranking-table-wrap">
        <h3>Full ranking</h3>
        <table className="ranking-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Filename</th>
              <th>Final</th>
              <th>NIMA</th>
              <th>CLIP</th>
            </tr>
          </thead>
          <tbody>
            {data.ranking.map((row, i) => (
              <tr key={i}>
                <td>{i + 1}</td>
                <td title={row.filename}>{row.filename.length > 30 ? row.filename.slice(0, 27) + '…' : row.filename}</td>
                <td>{row.final_score}</td>
                <td>{row.nima_score}</td>
                <td>{row.clip_score}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <button type="button" className="reset-btn" onClick={onReset}>
        Rank another set
      </button>
    </section>
  )
}
