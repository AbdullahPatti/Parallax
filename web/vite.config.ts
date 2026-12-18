import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// dev: npm run dev (port 5173) proxies /api to the FastAPI server on 8000
// prod: npm run build, then python app.py serves web/dist on 8000
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
})
