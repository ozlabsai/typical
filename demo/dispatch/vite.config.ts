import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig(({ mode }) => ({
  worker: { format: 'es' },
  build:
    mode === 'browser'
      ? { outDir: '../../.context/tmp/signal-site', emptyOutDir: true }
      : { outDir: '../../.context/tmp/dispatch-build' },
  base: './',
  plugins: [react(), tailwindcss()],
}))
