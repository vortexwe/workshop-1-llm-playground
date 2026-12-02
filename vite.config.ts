import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  // No SPA fallback: a missing /models/... file must 404, not return index.html.
  appType: 'mpa',
  worker: { format: 'es' },
  // transformers.js alone is ~900 kB; splitting it buys nothing for a local tool.
  build: { chunkSizeWarningLimit: 1500 },
  optimizeDeps: { exclude: ['@huggingface/transformers', 'onnxruntime-web'] },
});
