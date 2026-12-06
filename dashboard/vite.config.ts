import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target:       'http://127.0.0.1:8080',   // explicit IPv4, not localhost
        changeOrigin: true,
        secure:       false,
        configure: (proxy) => {
          proxy.on('error', (err) => {
            console.error('[proxy] ⚠ backend unreachable:', err.message, '— is python main.py running?')
          })
          proxy.on('proxyReq', (_req, req) => {
            console.log('[proxy] →', req.method, req.url)
          })
        },
      },
      '/ws': {
        target:       'ws://127.0.0.1:8080',
        ws:           true,
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: '../static/backtest',
    emptyOutDir: true,
  },
})
