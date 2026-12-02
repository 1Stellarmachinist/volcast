import { useEffect, useState } from 'react'
import { get } from '../auth/webauthn'

interface Trade {
  id: string
  ticker: string
  side: 'yes' | 'no'
  price: number
  contracts: number
  dollars: number
  timestamp: string | number
}

interface Feed {
  status: 'live' | 'polling' | 'cached'
  trades: Trade[]
}

const usd = new Intl.NumberFormat(undefined, { style: 'currency', currency: 'USD' })

export default function KalshiLive() {
  const [feed, setFeed] = useState<Feed | null>(null)
  const [failed, setFailed] = useState(false)
  const [largest, setLargest] = useState(true)

  useEffect(() => {
    let stopped = false
    let timer: number | undefined
    async function refresh() {
      try {
        const next = await get<Feed>('/api/market/kalshi/live')
        if (!stopped) {
          setFeed(next)
          setFailed(false)
        }
      } catch {
        if (!stopped) setFailed(true)
      } finally {
        if (!stopped) timer = window.setTimeout(refresh, 5000)
      }
    }
    void refresh()
    return () => { stopped = true; window.clearTimeout(timer) }
  }, [])

  const trades = feed?.trades ?? []
  const yes = trades.reduce((sum, trade) => trade.side === 'yes' ? sum + trade.contracts : sum, 0)
  const no = trades.reduce((sum, trade) => trade.side === 'no' ? sum + trade.contracts : sum, 0)
  const yesShare = yes + no ? yes / (yes + no) * 100 : 0
  const shown = (largest ? [...trades].sort((a, b) => b.dollars - a.dollars) : trades).slice(0, 10)
  const status = failed || feed?.status === 'cached'
    ? 'Updates interrupted'
    : feed?.status === 'live' ? 'WebSocket live' : feed ? 'Updates every 5 seconds' : 'Connecting…'

  return (
    <section className="kalshi-flow" aria-labelledby="kalshi-flow-title">
      <div className="kalshi-flow-head">
        <div>
          <h3 id="kalshi-flow-title">Kalshi trade activity</h3>
          <p className="hint">Public executions are anonymous. Trade value is the taker-side price × contracts, before fees.</p>
        </div>
        <span className="tag" role="status">{status}</span>
      </div>
      {trades.length > 0 ? (
        <>
          <div className="kalshi-flow-head">
            <span className="hint">Taker-side flow across {trades.length} recent trades</span>
            <div className="segmented" aria-label="Trade sort">
              <button type="button" className={`seg${largest ? ' active' : ''}`} aria-pressed={largest} onClick={() => setLargest(true)}>Largest</button>
              <button type="button" className={`seg${largest ? '' : ' active'}`} aria-pressed={!largest} onClick={() => setLargest(false)}>Latest</button>
            </div>
          </div>
          <p className="hint">Large execution alert: {usd.format(Math.max(...trades.map(t => t.dollars)))} is the largest observed trade in this sample. Size alone does not establish an edge.</p>
          <div className="kalshi-flow-labels"><span>YES {yesShare.toFixed(0)}%</span><span>NO {(100 - yesShare).toFixed(0)}%</span></div>
          <div className="kalshi-flow-bar" aria-hidden="true"><span style={{ width: `${yesShare}%` }} /></div>
          <div className="kalshi-flow-scroll">
            <table>
              <thead><tr><th>Market ticker</th><th>Taker side</th><th>Price</th><th>Contracts</th><th>Trade value</th><th>Time</th></tr></thead>
              <tbody>{shown.map((trade) => (
                <tr key={trade.id}>
                  <td>{trade.ticker}</td>
                  <td>{trade.side.toUpperCase()}</td>
                  <td>{(trade.price * 100).toLocaleString(undefined, { maximumFractionDigits: 2 })}¢</td>
                  <td>{trade.contracts.toLocaleString()}</td>
                  <td>{usd.format(trade.dollars)}</td>
                  <td>{new Date(typeof trade.timestamp === 'number' && trade.timestamp < 1e12 ? trade.timestamp * 1000 : trade.timestamp).toLocaleTimeString()}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </>
      ) : <p className="muted">{failed || feed?.status === 'cached' ? 'Kalshi trade activity is temporarily unavailable.' : 'Waiting for public trades…'}</p>}
    </section>
  )
}
