import { useEffect, useState } from 'react'
import { get, post } from '../auth/webauthn'

interface Horizon { horizonMs: number; summary: Record<string, unknown>; rows: unknown[] }
interface Report { available: boolean; generatedAt?: string; horizons: Horizon[]; note?: string }
interface Status { running: boolean; report_ready: boolean; started_at: number | null; error: string | null }

export default function FasttradeReport({ token }: { token: string }) {
  const [report, setReport] = useState<Report | null>(null)
  const [status, setStatus] = useState<Status | null>(null)
  const [starting, setStarting] = useState(false)
  const [message, setMessage] = useState('')

  async function load() {
    try {
      const [nextReport, nextStatus] = await Promise.all([
        get<Report>('/api/market/kalshi/fasttrade', token),
        get<Status>('/api/market/kalshi/fasttrade/status', token),
      ])
      setReport(nextReport)
      setStatus(nextStatus)
    } catch {
      setMessage('Fasttrade status is unavailable.')
    }
  }

  useEffect(() => {
    void load()
    const timer = window.setInterval(() => void load(), 5000)
    return () => window.clearInterval(timer)
  }, [])

  async function start() {
    setStarting(true)
    setMessage('')
    try {
      const next = await post<Status>('/api/market/kalshi/fasttrade/start', {}, token)
      setStatus(next)
      setMessage(next.running ? 'Research started. It will collect synchronized data for about 15 minutes.' : next.error ?? 'Research did not start.')
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Research could not be started.')
    } finally {
      setStarting(false)
    }
  }

  const elapsed = status?.started_at ? Math.max(0, Math.floor(Date.now() / 1000 - status.started_at)) : 0
  const remaining = Math.max(0, 900 - elapsed)

  return <section className="kalshi-flow fasttrade-report">
    <div className="kalshi-flow-head"><div><h3>Fasttrade research engine</h3><p className="hint">Realistic order-book research. Read-only and separate from paper trading.</p></div><span className="tag">RESEARCH ONLY</span></div>
    {status?.running ? <div className="research-running"><strong>Research is running</strong><span className="hint">Collecting synchronized trades and quotes. About {Math.ceil(remaining / 60)} minutes remaining.</span><button className="ghost" disabled>Running…</button></div> : <div className="research-start"><div><strong>{status?.report_ready ? 'Latest report available' : 'No report yet'}</strong><span className="hint">Run a 15-minute study to compare follow versus fade using executable book data.</span></div><button onClick={() => void start()} disabled={starting}>{starting ? 'Starting…' : 'Start Fasttrade research'}</button></div>}
    {message && <p className="hint" role="status">{message}</p>}
    {!report?.available ? <p className="muted">{report?.note ?? 'No Fasttrade report has been exported yet.'}</p> : <>
      <p className="hint">Generated {report.generatedAt ? new Date(report.generatedAt).toLocaleString() : '—'}. Positive follow values mean aggressive trades moved in their direction before costs.</p>
      <div className="kalshi-flow-scroll"><table><thead><tr><th>Horizon</th><th>Events</th><th>Follow net</th><th>Fade net</th><th>Clusters</th></tr></thead><tbody>{report.horizons.map((item) => { const summary = item.summary as Record<string, number>; return <tr key={item.horizonMs}><td>{item.horizonMs >= 60000 ? `${item.horizonMs / 60000}m` : `${item.horizonMs / 1000}s`}</td><td>{summary.n ?? summary.events ?? item.rows.length}</td><td>{format(summary.followNet ?? summary.follow_net)}</td><td>{format(summary.fadeNet ?? summary.fade_net)}</td><td>{summary.clusters ?? '—'}</td></tr> })}</tbody></table></div>
    </>}
  </section>
}
function format(value: unknown): string { return typeof value === 'number' ? value.toLocaleString(undefined, { maximumFractionDigits: 4 }) : '—' }
