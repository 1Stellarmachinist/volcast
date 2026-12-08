import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { get } from '../auth/webauthn'

interface Summary {
  empty: boolean
  paper: boolean
  equity_start: number | null
  equity_now: number | null
  net: number | null
  max_drawdown: number | null
  max_drawdown_pct: number | null
  fees: number
  funding: number
  trade_count: number
  win_rate: number | null
  last_update: string | null
  stale: boolean
  stale_after_minutes: number
  note: string | null
}

interface Position {
  ticker: string
  side: string
  qty: number
  entry: number
  mark: number
  roe: number
  stop_roe: number
  notional?: number
}

interface Positions {
  time: string | null
  positions: Position[]
  note?: string
}

interface Fill {
  time: string
  ticker: string
  side: string
  qty: number
  price: number
  fee: number
  reason: string
  realized: number | null
  closed?: boolean
}

interface Fills {
  total: number
  rows: Fill[]
}

interface EquityPoint {
  time: string
  equity: number
  drawdown: number
  net: number
  gross: number
  funding_paid: number
}

interface Equity {
  total: number
  points: EquityPoint[]
}

interface Leg {
  leg: string
  on: boolean
  hit_rate: number | null
  scored_holds: number
  reason: string
  weight: number
}

interface Health {
  time: string | null
  legs: Leg[]
  min_observations?: number
  flat_reason?: string | null
  chronos?: string | null
  risk_gate?: { status: string; reason: string; entries_allowed?: boolean } | null
  note?: string
}

const money = (value: number | null | undefined) =>
  value === null || value === undefined
    ? '—'
    : value.toLocaleString(undefined, { style: 'currency', currency: 'USD' })

const pct = (value: number | null | undefined, digits = 1) =>
  value === null || value === undefined ? '—' : `${(value * 100).toFixed(digits)}%`

const when = (value: string | null | undefined, style: 'long' | 'short' = 'long') => {
  if (!value) return '—'
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return value
  if (style === 'short') {
    return parsed.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })
  }
  return parsed.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

const sideLabel = (side: string) => {
  if (side === 'bid' || side === 'long') return 'Buy'
  if (side === 'ask' || side === 'short') return 'Sell'
  return side
}

export default function FastcastPaper() {
  const [summary, setSummary] = useState<Summary | null>(null)
  const [positions, setPositions] = useState<Positions | null>(null)
  const [fills, setFills] = useState<Fills | null>(null)
  const [equity, setEquity] = useState<Equity | null>(null)
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const previous = document.title
    document.title = 'Fastcast Paper'
    return () => { document.title = previous }
  }, [])

  useEffect(() => {
    let stopped = false
    async function load() {
      try {
        const [nextSummary, nextPositions, nextFills, nextEquity, nextHealth] = await Promise.all([
          get<Summary>('/api/research/fastcast/summary'),
          get<Positions>('/api/research/fastcast/positions'),
          get<Fills>('/api/research/fastcast/fills?limit=30'),
          get<Equity>('/api/research/fastcast/equity'),
          get<Health>('/api/research/fastcast/health'),
        ])
        if (stopped) return
        setSummary(nextSummary)
        setPositions(nextPositions)
        setFills(nextFills)
        setEquity(nextEquity)
        setHealth(nextHealth)
        setError(null)
      } catch {
        if (!stopped) setError('The dashboard cannot reach the API. On a phone, this page has to be opened from the computer that is running volcast.')
      } finally {
        if (!stopped) setLoading(false)
      }
    }
    void load()
    const timer = window.setInterval(() => void load(), 30000)
    const onVisible = () => {
      if (document.visibilityState === 'visible') void load()
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => {
      stopped = true
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [])

  const open = positions?.positions ?? []
  const legs = health?.legs ?? []
  const need = health?.min_observations ?? 14
  const flatReason = health?.flat_reason

  return (
    <main className="board fastcast-page">
      <header>
        <div>
          <h1>Fastcast Paper</h1>
          <p className="muted">Crypto perp book. Fills are simulated at the public mark plus the 0.12% taker fee.</p>
        </div>
        <div className="head-actions">
          <span className="tag paper-badge">PAPER</span>
          <Link className="tracker-link" to="/">Penny board</Link>
        </div>
      </header>

      <p className="hint">Simulated book only. This page never sends an order. It refreshes every 30 seconds.</p>

      {error && <p className="error" role="alert">{error}</p>}
      {loading && !summary && <p className="muted">Loading the paper book…</p>}

      {summary?.stale && (
        <p className="fastcast-note" role="status">
          The runner looks stale. The last update was {when(summary.last_update)}, and a healthy loop writes about every 15 minutes
          (this page calls it stale after {summary.stale_after_minutes} minutes).
        </p>
      )}

      {summary?.empty && (
        <section className="fastcast-note">
          <strong>No paper book yet.</strong>
          <p className="hint">
            Start the runner on the computer that holds the data files:
          </p>
          <p className="mono">python -m volcast.fastcast.paper</p>
          <p className="hint">
            The book stays flat for the first {need} scored holds. Each leg has to warm up on prices before it is allowed to take a position, and a fill is not required for a hold to count.
          </p>
        </section>
      )}

      {summary && !summary.empty && (
        <section className="paper-pnl-grid" aria-label="Paper summary">
          <Tile k="Equity" v={money(summary.equity_now)} sub={summary.equity_start === null ? undefined : `started ${money(summary.equity_start)}`} />
          <Tile k="Net" v={money(summary.net)} tone={tone(summary.net)} />
          <Tile k="Max drawdown" v={money(summary.max_drawdown)} sub={pct(summary.max_drawdown_pct)} tone="down" />
          <Tile k="Fees" v={money(summary.fees)} />
          <Tile k="Funding paid" v={money(summary.funding)} />
          <Tile k="Trades" v={String(summary.trade_count)} />
          <Tile k="Win rate" v={summary.win_rate === null ? '—' : pct(summary.win_rate)} sub="closed round trips" />
          <Tile k="Updated" v={when(summary.last_update)} />
        </section>
      )}
      {summary && !summary.empty && <p className="hint">Funding paid is what the book paid. A negative number means it received funding.</p>}

      <section className="kalshi-flow">
        <div className="kalshi-flow-head">
          <h3>Equity and drawdown</h3>
        </div>
        <Chart points={equity?.points ?? []} />
      </section>

      <section className="kalshi-flow">
        <div className="kalshi-flow-head">
          <h3>Leg health</h3>
          <span className="hint">{health?.risk_gate ? `Risk gate: ${health.risk_gate.reason}` : 'Risk gate has not reported yet.'}</span>
        </div>
        {flatReason && <p className="fastcast-note">{flatReason}</p>}
        {!legs.length && !summary?.empty && <p className="muted">No health record yet.</p>}
        {!!legs.length && (
          <div className="leg-grid">
            {legs.map((leg) => (
              <article key={leg.leg} className="fastcast-leg">
                <div className="kalshi-flow-head">
                  <strong>{label(leg.leg)}</strong>
                  <span className={`tag ${leg.on ? 't-breakout' : 't-volume_only'}`}>{leg.on ? 'On' : 'Off'}</span>
                </div>
                <p>{legSentence(leg, need)}</p>
                <p className="hint">Hit rate {leg.hit_rate === null ? '—' : pct(leg.hit_rate, 0)} · {leg.scored_holds} of {need} scored holds</p>
              </article>
            ))}
          </div>
        )}
        {health?.chronos && <p className="hint">{chronosSentence(health.chronos)}</p>}
      </section>

      <section className="kalshi-flow">
        <div className="kalshi-flow-head"><h3>Open positions</h3></div>
        {open.length ? (
          <div className="kalshi-flow-scroll">
            <table>
              <thead>
                <tr><th>Market</th><th>Side</th><th>Qty</th><th>Entry</th><th>Mark</th><th>ROE</th><th>Stop</th></tr>
              </thead>
              <tbody>
                {open.map((row) => (
                  <tr key={row.ticker}>
                    <td>{row.ticker}</td>
                    <td>{row.side}</td>
                    <td>{row.qty}</td>
                    <td>{row.entry.toFixed(4)}</td>
                    <td>{row.mark.toFixed(4)}</td>
                    <td className={row.roe >= 0 ? 'up' : 'down'}>{pct(row.roe)}</td>
                    <td>{pct(row.stop_roe)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <p className="muted">{summary?.empty ? 'Positions show up here after a leg turns on.' : 'No open positions. The book is flat.'}</p>}
      </section>

      <section className="kalshi-flow">
        <div className="kalshi-flow-head">
          <h3>Recent fills</h3>
          <span className="hint">{fills ? `${Math.min(fills.rows.length, fills.total)} of ${fills.total}` : ''}</span>
        </div>
        {fills?.rows.length ? (
          <div className="kalshi-flow-scroll">
            <table>
              <thead>
                <tr><th>Time</th><th>Market</th><th>Side</th><th>Qty</th><th>Price</th><th>Fee</th><th>Reason</th></tr>
              </thead>
              <tbody>
                {fills.rows.map((row) => (
                  <tr key={`${row.time}-${row.ticker}-${row.side}-${row.qty}`}>
                    <td>{when(row.time, 'short')}</td>
                    <td>{row.ticker}</td>
                    <td>{sideLabel(row.side)}</td>
                    <td>{row.qty}</td>
                    <td>{row.price.toFixed(4)}</td>
                    <td>{money(row.fee)}</td>
                    <td>{row.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <p className="muted">No fills yet.</p>}
      </section>
    </main>
  )
}

function Tile({ k, v, sub, tone }: { k: string; v: string; sub?: string; tone?: 'up' | 'down' }) {
  return (
    <div>
      <span className="k">{k}</span>
      <strong className={tone ?? ''}>{v}</strong>
      {sub && <span className="hint">{sub}</span>}
    </div>
  )
}

function tone(value: number | null): 'up' | 'down' | undefined {
  if (value === null || value === 0) return undefined
  return value > 0 ? 'up' : 'down'
}

function label(leg: string): string {
  if (leg === 'momentum') return 'Momentum'
  if (leg === 'reversal') return 'Reversal'
  if (leg === 'chronos') return 'Chronos'
  return leg
}

function legSentence(leg: Leg, need: number): string {
  const name = label(leg.leg)
  if (leg.on) return `${name} is on, so it can take a position when the cost and risk checks agree.`
  if (leg.reason === 'warming up' || leg.reason === 'no forecasts scored') {
    return `${name} is off. ${leg.scored_holds} of ${need} holds are scored. The book does not trade this leg during the warm-up.`
  }
  if (leg.reason === 'hit rate below the floor') return `${name} is off because the recent calls were right less than half the time.`
  if (leg.reason === 'forecast error blowout') return `${name} is off because the forecast error is too large versus the moves that actually happened.`
  if (leg.reason === 'trailing signed return is not positive') return `${name} is off because the recent calls have not made money in aggregate.`
  return `${name} is off. ${leg.reason}.`
}

function chronosSentence(note: string): string {
  if (note.includes('not installed')) return 'Chronos is not installed on this machine, so that leg stays off. Momentum and reversal still score.'
  if (note.startsWith('skipped')) return `Chronos was skipped (${note.replace(/^skipped:\s*/, '')}). Momentum and reversal still score.`
  return 'Chronos ran for the latest signal.'
}

function Chart({ points }: { points: EquityPoint[] }) {
  if (points.length < 2) {
    return <p className="muted">The equity line appears after the second check.</p>
  }
  return (
    <div className="fastcast-charts">
      <Sparkline values={points.map((point) => point.equity)} color="#4ade80" label="Equity" />
      <Sparkline values={points.map((point) => point.drawdown)} color="#f87171" label="Drawdown" />
    </div>
  )
}

function Sparkline({ values, color, label }: { values: number[]; color: string; label: string }) {
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const span = hi - lo || 1
  const pts = values.map((value, index) => {
    const x = (index / (values.length - 1)) * 100
    const y = 36 - ((value - lo) / span) * 30
    return `${x.toFixed(2)},${y.toFixed(2)}`
  }).join(' ')
  return (
    <figure className="fastcast-chart-wrap">
      <figcaption className="k">{label}</figcaption>
      <svg className="fastcast-chart" viewBox="0 0 100 40" preserveAspectRatio="none" role="img" aria-label={label}>
        <polyline points={pts} fill="none" stroke={color} strokeWidth="1.6" vectorEffect="non-scaling-stroke" />
      </svg>
    </figure>
  )
}
