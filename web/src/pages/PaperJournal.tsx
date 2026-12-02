import { useEffect, useRef, useState } from 'react'
import { get } from '../auth/webauthn'

interface Trade { id: string; ticker: string; side: 'yes' | 'no'; price: number; contracts: number; dollars: number; timestamp: string | number }
interface Feed { status: string; trades: Trade[] }
interface PaperTrade { id: number; ticker: string; side: 'yes' | 'no'; entry: number; qty: number; fee: number; sourceId: string; openedAt: number; holdSeconds: number; exit?: number; exitFee?: number; closedAt?: number }

const KEY = 'volcast.paper.v2'
const AUTO_KEY = 'volcast.paper.auto.v2'
const START_KEY = 'volcast.paper.start.v2'
const MAX_POSITION = 10
const MAX_EXPOSURE = 50
const MAX_TRADE_AGE_MS = 15000
const fee = (price: number, quantity: number) => Math.ceil(7 * quantity * price * (1 - price)) / 100
const money = (value: number) => value.toLocaleString(undefined, { style: 'currency', currency: 'USD' })
const observedMs = (value: string | number) => typeof value === 'number' ? (value < 1e12 ? value * 1000 : value) : Date.parse(value)
const read = (): PaperTrade[] => { try { return JSON.parse(localStorage.getItem(KEY) || '[]') as PaperTrade[] } catch { return [] } }
const readBool = () => localStorage.getItem(AUTO_KEY) === 'on'
const readStart = () => Number(localStorage.getItem(START_KEY) || 0)
const pnl = (trade: PaperTrade, exit: number) => (trade.side === 'yes' ? 1 : -1) * (exit - trade.entry) * trade.qty - trade.fee - fee(exit, trade.qty)

export default function PaperJournal() {
  const [trades, setTrades] = useState(read)
  const tradesRef = useRef<PaperTrade[]>(trades)
  const marksRef = useRef<Record<string, number>>({})
  const [automatic, setAutomatic] = useState(readBool)
  const [holdSeconds, setHoldSeconds] = useState(60)
  const [sessionStart, setSessionStart] = useState(readStart)
  const [minTrade, setMinTrade] = useState(10)
  const [message, setMessage] = useState('')

  function save(next: PaperTrade[]) { tradesRef.current = next; setTrades(next); localStorage.setItem(KEY, JSON.stringify(next)) }
  function start() { const now = Date.now(); setSessionStart(now); localStorage.setItem(START_KEY, String(now)); setAutomatic(true); setMessage('Started. Only new trades observed from now are eligible.') }
  function resetTest() {
    localStorage.removeItem(KEY)
    const now = Date.now()
    setTrades([])
    tradesRef.current = []
    setSessionStart(now)
    localStorage.setItem(START_KEY, String(now))
    setAutomatic(false)
    setMessage('Clean test created. Press Start automatic trades when ready.')
  }

  useEffect(() => { localStorage.setItem(AUTO_KEY, automatic ? 'on' : 'off') }, [automatic])
  useEffect(() => {
    if (!automatic) return
    let stopped = false
    let timer: number | undefined
    async function scan() {
      try {
        const feed = await get<Feed>('/api/market/kalshi/live')
        if (!stopped) process(feed.trades)
      } catch { if (!stopped) setMessage('Live feed unavailable. Waiting to resume.') }
      finally { if (!stopped) timer = window.setTimeout(scan, 5000) }
    }
    void scan()
    return () => { stopped = true; window.clearTimeout(timer) }
  }, [automatic, holdSeconds, sessionStart, minTrade])

  function process(incoming: Trade[]) {
    const now = Date.now()
    const current = tradesRef.current
    const nextMarks = { ...marksRef.current }
    for (const trade of incoming) nextMarks[`${trade.ticker}:${trade.side}`] = trade.price
    marksRef.current = nextMarks
    const next = current.map((trade) => {
      if (trade.exit !== undefined || now - trade.openedAt < trade.holdSeconds * 1000) return trade
      const mark = nextMarks[`${trade.ticker}:${trade.side}`]
      return mark === undefined ? trade : { ...trade, exit: mark, exitFee: fee(mark, trade.qty), closedAt: now }
    })
    const existing = new Set(next.map((trade) => trade.sourceId))
    const openMarkets = new Set(next.filter((trade) => trade.exit === undefined).map((trade) => `${trade.ticker}:${trade.side}`))
    let exposure = next.filter((trade) => trade.exit === undefined).reduce((sum, trade) => sum + trade.entry * trade.qty + trade.fee, 0)
    for (const trade of incoming) {
      const time = observedMs(trade.timestamp)
      marksRef.current[`${trade.ticker}:${trade.side}`] = trade.price
      if (!Number.isFinite(time) || time < sessionStart || now - time > MAX_TRADE_AGE_MS || trade.dollars < minTrade || existing.has(trade.id) || openMarkets.has(`${trade.ticker}:${trade.side}`)) continue
      const qty = Math.max(1, Math.floor((MAX_POSITION - fee(trade.price, 1)) / trade.price))
      const cost = trade.price * qty + fee(trade.price, qty)
      if (cost > MAX_POSITION || exposure + cost > MAX_EXPOSURE) continue
      next.push({ id: Date.now() + next.length, ticker: trade.ticker, side: trade.side, entry: trade.price, qty, fee: fee(trade.price, qty), sourceId: trade.id, openedAt: now, holdSeconds })
      existing.add(trade.id); openMarkets.add(`${trade.ticker}:${trade.side}`); exposure += cost
    }
    if (JSON.stringify(next) !== JSON.stringify(current)) { save(next); setMessage('Paper journal updated.') }
  }

  const open = trades.filter((trade) => trade.exit === undefined)
  const closed = trades.filter((trade) => trade.exit !== undefined)
  const realized = closed.reduce((sum, trade) => sum + pnl(trade, trade.exit!), 0)
  const unrealized = open.reduce((sum, trade) => { const mark = marksRef.current[`${trade.ticker}:${trade.side}`]; return mark === undefined ? sum : sum + pnl(trade, mark) }, 0)
  const exposure = open.reduce((sum, trade) => sum + trade.entry * trade.qty + trade.fee, 0)
  const wins = closed.filter((trade) => pnl(trade, trade.exit!) > 0).length
  const feesPaid = closed.reduce((sum, trade) => sum + trade.fee + (trade.exitFee ?? fee(trade.exit!, trade.qty)), 0)
  const averageTrade = closed.length ? realized / closed.length : 0
  const periods = [30, 60, 300, 900].map((seconds) => { const group = closed.filter((trade) => trade.holdSeconds === seconds); const result = group.reduce((sum, trade) => sum + pnl(trade, trade.exit!), 0); return { seconds, count: group.length, result, hourly: group.length ? result / group.length / seconds * 3600 : 0 } })

  return <section className="kalshi-flow">
    <div className="kalshi-flow-head"><div><h3>Paper trading journal</h3><p className="hint">Fast mode tests holding periods with fresh public trades only. It never places live orders.</p></div><span className={`tag ${automatic ? 't-breakout' : ''}`}>{automatic ? 'AUTOMATIC ON' : 'MANUAL'}</span></div>
    {!automatic ? <div className="paper-auto-start"><div><strong>Automatic paper trading is OFF</strong><span className="hint">Old feed history will be ignored when you start.</span></div><label>Hold <select className="sort" value={holdSeconds} onChange={e => setHoldSeconds(Number(e.target.value))}><option value="30">30 seconds</option><option value="60">1 minute</option><option value="300">5 minutes</option><option value="900">15 minutes</option></select></label><label>Minimum value <input className="sort paper-threshold" type="number" min="1" value={minTrade} onChange={e => setMinTrade(Number(e.target.value))} /></label><button onClick={start}>Start automatic trades</button><button className="ghost" onClick={resetTest}>Start clean test</button></div> : <div className="paper-auto-start"><div><strong>Automatic paper trading is ON</strong><span className="hint">New entries close after {holdSeconds} seconds when a fresh mark is available.</span></div><button className="ghost" onClick={() => { setAutomatic(false); setMessage('Automatic paper trading stopped.') }}>Stop automatic trades</button></div>}
    {message && <p className="hint" role="status">{message}</p>}
    <div className="paper-pnl-grid"><div><span className="k">Realized P&amp;L</span><strong className={realized >= 0 ? 'up' : 'down'}>{money(realized)}</strong></div><div><span className="k">Unrealized P&amp;L</span><strong className={unrealized >= 0 ? 'up' : 'down'}>{money(unrealized)}</strong></div><div><span className="k">Total P&amp;L</span><strong className={realized + unrealized >= 0 ? 'up' : 'down'}>{money(realized + unrealized)}</strong></div><div><span className="k">Closed trades</span><strong>{closed.length}</strong></div><div><span className="k">Win rate</span><strong>{closed.length ? (wins / closed.length * 100).toFixed(1) : '0.0'}%</strong></div><div><span className="k">Open exposure</span><strong>{money(exposure)}</strong></div><div><span className="k">Fees paid</span><strong>{money(feesPaid)}</strong></div><div><span className="k">Average trade</span><strong className={averageTrade >= 0 ? 'up' : 'down'}>{money(averageTrade)}</strong></div></div>
    <p className="hint">Net P&amp;L includes estimated entry and exit fees. The exit is marked at the latest observed trade, which can be better than an executable bid.</p>
    <h4>Performance by holding period</h4><div className="kalshi-flow-scroll"><table><thead><tr><th>Hold</th><th>Closed</th><th>Net P&amp;L</th><th>Average pace</th></tr></thead><tbody>{periods.map(row => <tr key={row.seconds}><td>{row.seconds < 60 ? `${row.seconds}s` : `${row.seconds / 60}m`}</td><td>{row.count}</td><td className={row.result >= 0 ? 'up' : 'down'}>{money(row.result)}</td><td>{row.count ? `${money(row.hourly)} / hour` : '—'}</td></tr>)}</tbody></table></div>
    {open.length ? <div className="kalshi-flow-scroll"><table><thead><tr><th>Market</th><th>Side</th><th>Entry</th><th>Mark</th><th>Qty</th><th>P&amp;L</th><th>Status</th></tr></thead><tbody>{trades.slice().reverse().slice(0,20).map(trade => { const mark = trade.exit ?? marksRef.current[`${trade.ticker}:${trade.side}`]; const value = mark === undefined ? null : pnl(trade, mark); return <tr key={trade.id}><td>{trade.ticker}</td><td>{trade.side.toUpperCase()}</td><td>{(trade.entry * 100).toFixed(2)}¢</td><td>{mark === undefined ? '—' : `${(mark * 100).toFixed(2)}¢`}</td><td>{trade.qty}</td><td className={value === null || value >= 0 ? 'up' : 'down'}>{value === null ? '—' : money(value)}</td><td>{trade.exit === undefined ? 'OPEN' : 'CLOSED'}</td></tr> })}</tbody></table></div> : <p className="muted">No paper trades yet.</p>}
  </section>
}
