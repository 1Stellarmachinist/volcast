import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import KalshiLive from './KalshiLive'
import PaperJournal from './PaperJournal'
import FasttradeReport from './FasttradeReport'
import { ApiError, get, post } from '../auth/webauthn'

interface Card {
  ticker: string
  last: number
  change_1d: number | null
  rvol: number | null
  ma20_pos: number | null
  ma20_slope: number | null
  cross: boolean
  from_high: number | null
  signal: 'breakout' | 'trending' | 'volume_only' | 'quiet'
  tier: 'sub_penny' | 'low_penny' | 'penny' | 'small_cap'
  tick_pct: number | null
  score: number
  flags: string[]
  spark: number[]
}

interface BoardResponse {
  as_of: string | null
  rvol_min: number
  cards: Card[]
  note?: string
  error?: string
}

interface KalshiLeader {
  rank: number | null
  volume: number | null
  trader: string
  profit: number | null
  period: string
  category: string
  observed_at: string
}

interface KalshiMarket {
  ticker: string
  title: string
  yes_ask: number | null
  no_ask: number | null
  volume: number
  captured_at: string
}

interface Props {
  token: string
  displayName: string | null
  onSignOut: () => void
}

interface KalshiCopy {
  id: number
  trader: string
  ticker: string
  side: 'yes' | 'no'
  entry_price: number
  exit_price: number | null
  contracts: number
  fee: number
  pnl: number | null
}

interface KalshiActivity {
  id: number
  trader: string
  ticker: string
  kind: string
  side: string
  price: number | null
  contracts: number | null
  observed_at: string
}

type KalshiImport = 'leaderboard' | 'activity'


interface KalshiResponse {
  activity: KalshiActivity[]
  copies: KalshiCopy[]
  leaders: KalshiLeader[]
  markets: KalshiMarket[]
}

type Filter = 'all' | 'breakout' | 'trending' | 'subpenny'
type SortKey = 'score' | 'rvol' | 'change_1d' | 'ticker'

function pct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined) return '-'
  return `${v >= 0 ? '+' : ''}${(v * 100).toFixed(digits)}%`
}

/** Sub-penny names need 4-5 decimals; rounding to cents hides the real move. */
function price(v: number): string {
  if (!isFinite(v)) return '-'
  if (v >= 1) return `$${v.toFixed(2)}`
  if (v >= 0.001) return `$${v.toFixed(4)}`
  return `$${v.toFixed(5)}`
}

/**
 * Kalshi-style board: a dense grid of self-contained cards, each with one
 * dominant number, so the whole market reads at a glance instead of requiring a
 * table scan. Deliberately no charts on the cards beyond a sparkline.
 */
export default function Board({ token, displayName, onSignOut }: Props) {
  const [data, setData] = useState<BoardResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [filter, setFilter] = useState<Filter>('all')
  const [sortKey, setSortKey] = useState<SortKey>('score')
  const [query, setQuery] = useState('')
  const [kalshi, setKalshi] = useState<KalshiResponse | null>(null)
  const [marketRefreshing, setMarketRefreshing] = useState(false)
  const [kalshiError, setKalshiError] = useState<string | null>(null)

  const withRefresh = useCallback(
    async <T,>(fn: (t: string) => Promise<T>): Promise<T> => {
      try {
        return await fn(token)
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          const r = await post<{ access_token: string }>('/api/auth/refresh/cookie', {})
          return fn(r.access_token)
        }
        throw err
      }
    },
    [token],
  )

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const board = await withRefresh((t) => get<BoardResponse>('/api/market/penny', t))
      setData(board)
      if (board.error) setError(board.error)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }, [withRefresh])

  const loadKalshi = useCallback(async () => {
    setKalshiError(null)
    try {
      setKalshi(await withRefresh((t) => get<KalshiResponse>('/api/market/kalshi', t)))
    } catch (err) {
      setKalshiError(err instanceof Error ? err.message : String(err))
    }
  }, [withRefresh])

  useEffect(() => {
    void load()
    void loadKalshi()
  }, [load, loadKalshi])

  async function refreshKalshiMarkets() {

    setMarketRefreshing(true)
    try {
      await withRefresh((t) => post('/api/market/kalshi/refresh', {}, t))
      await loadKalshi()
    } finally {
      setMarketRefreshing(false)
    }
  }
  async function importKalshi(kind: KalshiImport, rows: unknown) {
    const result = await withRefresh((t) => post<{ saved: number }>(`/api/market/kalshi/${kind}`, rows, t))
    await loadKalshi()
    return result.saved
  }

  const cards = useMemo(() => {
    if (!data) return []
    let out = [...data.cards]
    if (filter === 'breakout') out = out.filter((c) => c.signal === 'breakout')
    if (filter === 'trending') {
      out = out.filter((c) => c.signal === 'trending' || c.signal === 'breakout')
    }
    // Under one tenth of a cent is where the 100x-possible moves live, and where
    // a single tick is 10%+ of the price.
    if (filter === 'subpenny') out = out.filter((c) => c.tier === 'sub_penny')
    if (query.trim()) {
      const q = query.trim().toUpperCase()
      out = out.filter((c) => c.ticker.includes(q))
    }
    out.sort((a, b) => {
      if (sortKey === 'ticker') return a.ticker.localeCompare(b.ticker)
      if (sortKey === 'rvol') return (b.rvol ?? 0) - (a.rvol ?? 0)
      if (sortKey === 'change_1d') return (b.change_1d ?? -9) - (a.change_1d ?? -9)
      return b.score - a.score
    })
    return out
  }, [data, filter, sortKey, query])

  const counts = useMemo(() => {
    const c = { breakout: 0, trending: 0, volume_only: 0, quiet: 0 }
    data?.cards.forEach((x) => {
      c[x.signal] += 1
    })
    return c
  }, [data])

  return (
    <main className="board">
      <header>
        <div>
          <h1>penny board</h1>
          <p className="muted">
            {displayName ?? 'signed in'} ·{' '}
            {data?.as_of ? `as of ${data.as_of.slice(0, 10)}` : 'loading'}
          </p>
        </div>
        <div className="head-actions">
          <Link className="tracker-link" to="/fastcast">Fastcast Paper</Link>
          <a className="tracker-link" href="#kalshi-heading">Kalshi tracker</a>
          <button className="ghost" onClick={() => { void load(); void loadKalshi() }}>
            Refresh
          </button>
          <button className="ghost" onClick={onSignOut}>
            Sign out
          </button>
        </div>
      </header>

      <section className="toolbar">
        <div className="segmented">
          {(['all', 'breakout', 'trending', 'subpenny'] as Filter[]).map((f) => (
            <button
              key={f}
              className={filter === f ? 'seg active' : 'seg'}
              onClick={() => setFilter(f)}
            >
              {f === 'all'
                ? `All ${data?.cards.length ?? 0}`
                : f === 'subpenny'
                  ? `Under 0.001 ${data?.cards.filter((c) => c.tier === 'sub_penny').length ?? 0}`
                  : f}
              {f === 'breakout' && counts.breakout ? ` ${counts.breakout}` : ''}
              {f === 'trending' && counts.trending + counts.breakout
                ? ` ${counts.trending + counts.breakout}`
                : ''}
            </button>
          ))}
        </div>
        <div className="toolbar-right">
          <input
            className="search"
            placeholder="filter ticker"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            spellCheck={false}
          />
          <select
            className="sort"
            value={sortKey}
            onChange={(e) => setSortKey(e.target.value as SortKey)}
          >
            <option value="score">score</option>
            <option value="rvol">volume</option>
            <option value="change_1d">change</option>
            <option value="ticker">ticker</option>
          </select>
        </div>
      </section>

      {error && <p className="error">{error}</p>}
      {loading && <p className="muted">Loading board…</p>}
      {!loading && !cards.length && !error && (
        <p className="muted">Nothing matches that filter.</p>
      )}

      <section className="grid">
        {cards.map((c) => (
          <article key={c.ticker} className={`card sig-${c.signal}`}>
            <div className="card-top">
              <span className="sym">{c.ticker}</span>
              <span className="px">{price(c.last)}</span>
            </div>

            <div className="big">{Math.round(c.score)}</div>
            <div className={`chg ${(c.change_1d ?? 0) >= 0 ? 'up' : 'down'}`}>
              {pct(c.change_1d, 2)} today
            </div>

            <Spark values={c.spark} />

            <div className="metrics">
              <div>
                <span className="k">volume</span>
                <span className="v">{c.rvol === null ? '-' : `${c.rvol.toFixed(1)}x`}</span>
              </div>
              <div>
                <span className="k">vs MA20</span>
                <span className={`v ${(c.ma20_pos ?? 0) >= 0 ? 'up' : 'down'}`}>
                  {c.ma20_pos === null ? '-' : pct(c.ma20_pos / 100, 1)}
                </span>
              </div>
              <div>
                <span className="k">tick cost</span>
                <span className={(c.tick_pct ?? 0) > 0.2 ? 'v down' : 'v'}>
                  {c.tick_pct === null || c.tick_pct === undefined
                    ? '-'
                    : `${(c.tick_pct * 100).toFixed(0)}%`}
                </span>
              </div>
            </div>

            <div className="card-foot">
              <span className={`tag tier-${c.tier}`}>
                {c.tier.replace('_', '\u00a0')}
              </span>
              <span className={`tag t-${c.signal}`}>
                {c.signal.replace('_', ' ')}
              </span>
              {c.flags.slice(0, 2).map((f) => (
                <span key={f} className="tag t-warn">
                  {f.replace(/_/g, ' ')}
                </span>
              ))}
            </div>
          </article>
        ))}
      </section>

      <KalshiPanel token={token} data={kalshi} error={kalshiError} onImport={importKalshi} onRefreshMarkets={refreshKalshiMarkets} refreshing={marketRefreshing} />

      {data?.note && <p className="hint footer">{data.note}</p>}
    </main>
  )
}

function KalshiPanel({ token, data, error, onImport, onRefreshMarkets, refreshing }: {
  token: string
  data: KalshiResponse | null
  error: string | null
  onImport: (kind: KalshiImport, rows: unknown) => Promise<number>
  onRefreshMarkets: () => Promise<void>
  refreshing: boolean
}) {
  const [kind, setKind] = useState<KalshiImport>('leaderboard')
  const [rows, setRows] = useState('')
  const [message, setMessage] = useState('')
  const [failed, setFailed] = useState(false)
  const [saving, setSaving] = useState(false)
  const example = kind === 'leaderboard'
    ? '[{"trader":"Handle","profit":125.50,"rank":3,"period":"weekly","category":"all"}]'
    : '[{"trader":"Handle","ticker":"MARKET-TICKER","kind":"buy","side":"yes","price":0.42,"contracts":10}]'

  async function save() {
    setSaving(true)
    setFailed(false)
    setMessage('')
    try {
      const parsed: unknown = JSON.parse(rows)
      if (!Array.isArray(parsed) || !parsed.length) throw new Error('Paste a JSON array with at least one row.')
      const saved = await onImport(kind, parsed)
      setMessage(`Saved ${saved} ${saved === 1 ? 'observation' : 'observations'}.`)
      setRows('')
    } catch (err) {
      setFailed(true)
      if (err instanceof ApiError && Array.isArray(err.detail)) {
        const issue = err.detail[0] as { loc?: unknown[]; msg?: string } | undefined
        setMessage(`${issue?.loc?.slice(1).join(' → ') || 'Import'}: ${issue?.msg ?? 'Check the row format.'}`)
      } else {
        setMessage(err instanceof SyntaxError ? 'Invalid JSON. Check the example format.' : String(err instanceof Error ? err.message : err))
      }
    } finally {
      setSaving(false)
    }
  }

  const leaders = data?.leaders ?? []
  const markets = data?.markets ?? []
  return (
    <section className="kalshi-panel" aria-labelledby="kalshi-heading">
      <h2 id="kalshi-heading">Kalshi tracker</h2>
      <KalshiLive />
      <PaperJournal />
      <FasttradeReport token={token} />
      <div className="kalshi-actions">
        <button type="button" className="ghost" onClick={() => void onRefreshMarkets()} disabled={refreshing}>
          {refreshing ? 'Refreshing markets…' : 'Refresh markets'}
        </button>
        <a className="tracker-link" href="https://kalshi.com/social" target="_blank" rel="noreferrer">Open Kalshi Social</a>
      </div>
      <p className="hint">Saved market quotes update when you select Refresh markets. Trader activity shared on Kalshi Social can be imported below.</p>
      <details className="advanced-import">
        <summary>Advanced: import Social observations</summary>
        <form onSubmit={(event) => { event.preventDefault(); void save() }}>
          <p className="hint">Copy details you can see in <a className="tracker-link" href="https://kalshi.com/social" target="_blank" rel="noreferrer">Kalshi Social</a>. Leaderboard profit is estimated, and trader activity is manually recorded.</p>
          <label htmlFor="kalshi-import-kind">Import type</label>
          <select className="sort" id="kalshi-import-kind" value={kind} disabled={saving} onChange={(event) => {
            setKind(event.target.value as KalshiImport)
            setMessage('')
          }}>
            <option value="leaderboard">Leaderboard</option>
            <option value="activity">Trades and positions</option>
          </select>
          <label htmlFor="kalshi-import-rows">Paste JSON rows</label>
          <textarea id="kalshi-import-rows" className="sort mono" rows={4} value={rows} disabled={saving} onChange={(event) => setRows(event.target.value)} spellCheck={false} />
          <p className="hint">Example <code>{example}</code></p>
          {kind === 'activity' && <p className="hint">Use buy, sell, or position. Enter price in dollars and omit any price or quantity Kalshi does not show.</p>}
          <button type="submit" disabled={saving || !rows.trim()}>{saving ? 'Saving…' : 'Save observations'}</button>
          {message && <p role={failed ? 'alert' : 'status'} className={failed ? 'error' : 'hint'}>{message}</p>}
        </form>
      </details>
      {error && <p className="error" role="alert">Couldn’t load Kalshi observations. {error}</p>}
      {!data && !error && <p className="muted" role="status">Loading Kalshi observations…</p>}
      {data && (
        <div className="kalshi-columns">
          <div>
            <h3>Observed traders</h3>
            {!leaders.length ? <p className="muted">No leaderboard observations imported.</p> : (
              <table>
                <thead><tr><th>Trader</th><th>Rank</th><th>Est. profit</th><th>Volume</th><th>Period</th></tr></thead>
                <tbody>{leaders.map((leader) => (
                  <tr key={JSON.stringify([leader.trader, leader.period, leader.category])}>
                    <td title={dateTime(leader.observed_at)}>{leader.trader}</td>
                    <td>{leader.rank ?? '—'}</td>
                    <td>{money(leader.profit)}</td>
                    <td>{leader.volume?.toLocaleString() ?? '—'}</td>
                    <td>{leader.period} · {leader.category}</td>
                  </tr>
                ))}</tbody>
              </table>
            )}
          </div>
          <div>
            <h3>Saved market quotes</h3>
            {!markets.length ? <p className="muted">No saved quotes with trading volume.</p> : (
              <table>
                <thead><tr><th>Contract</th><th>Yes ask</th><th>No ask</th><th>Volume</th><th>Captured</th></tr></thead>
                <tbody>{markets.map((market) => (
                  <tr key={market.ticker}>
                    <td>{market.title || market.ticker}<small className="kalshi-ticker">{market.ticker}</small></td>
                    <td>{cents(market.yes_ask)}</td>
                    <td>{cents(market.no_ask)}</td>
                    <td>{market.volume.toLocaleString()}</td>
                    <td>{dateTime(market.captured_at)}</td>
                  </tr>
                ))}</tbody>
              </table>
            )}
          </div>
        </div>
      )}
      {data && (
        <div className="kalshi-copies">
          <h3>Observed trader activity</h3>
          {!data.activity?.length ? <p className="muted">No trades or positions imported from Kalshi Social.</p> : (
            <table>
              <thead><tr><th>Trader / contract</th><th>Activity</th><th>Side</th><th>Price</th><th>Qty</th><th>Recorded</th></tr></thead>
              <tbody>{data.activity.map((item) => (
                <tr key={item.id}>
                  <td>{item.trader}<small className="kalshi-ticker">{item.ticker}</small></td>
                  <td>{item.kind}</td>
                  <td>{item.side.toUpperCase()}</td>
                  <td>{cents(item.price)}</td>
                  <td>{item.contracts?.toLocaleString() ?? '—'}</td>
                  <td>{dateTime(item.observed_at)}</td>
                </tr>
              ))}</tbody>
            </table>
          )}
          <h3>Hypothetical copy trades</h3>
          {!data.copies.length ? <p className="muted">No hypothetical copy trades saved.</p> : (
            <table>
              <thead><tr><th>Trader / contract</th><th>Side</th><th>Qty</th><th>Entry</th><th>Exit</th><th>Fees</th><th>P&amp;L</th></tr></thead>
              <tbody>{data.copies.map((copy) => (
                <tr key={copy.id}>
                  <td>{copy.trader}<small className="kalshi-ticker">{copy.ticker}</small></td>
                  <td>{copy.side.toUpperCase()}</td>
                  <td>{copy.contracts}</td>
                  <td>{cents(copy.entry_price)}</td>
                  <td>{cents(copy.exit_price)}</td>
                  <td>{money(copy.fee)}</td>
                  <td>{money(copy.pnl)}</td>
                </tr>
              ))}</tbody>
            </table>
          )}
        </div>
      )}
    </section>
  )
}

function dateTime(value: string): string {
  return new Date(value).toLocaleString(undefined, { dateStyle: 'short', timeStyle: 'short' })
}
function cents(value: number | null): string {
  return value === null ? '—' : `${(value * 100).toLocaleString(undefined, { maximumFractionDigits: 2 })}¢`
}

function money(value: number | null): string {
  return value === null ? '—' : value.toLocaleString(undefined, {
    style: 'currency', currency: 'USD', maximumFractionDigits: 2,
  })
}

function Spark({ values }: { values: number[] }) {
  if (!values || values.length < 2) return <svg className="spark" viewBox="0 0 100 24" />
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const span = hi - lo || 1
  const pts = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * 100
      const y = 22 - ((v - lo) / span) * 20
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
  const rising = values[values.length - 1] >= values[0]
  return (
    <svg className="spark" viewBox="0 0 100 24" preserveAspectRatio="none">
      <polyline
        points={pts}
        fill="none"
        stroke={rising ? '#4ade80' : '#f87171'}
        strokeWidth="1.6"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  )
}
