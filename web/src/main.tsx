import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './styles.css'

const url = new URL(window.location.href)
if (url.hostname === '127.0.0.1') {
  url.hostname = 'localhost'
  window.location.replace(url)
} else {
  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>,
  )
}
