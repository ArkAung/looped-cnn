import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = path.join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dstDir = path.join(root, 'public', 'ort');

fs.mkdirSync(dstDir, { recursive: true });

if (fs.existsSync(srcDir)) {
  const files = fs.readdirSync(srcDir).filter((f) => {
    return f.endsWith('.wasm') || f.endsWith('.mjs');
  });
  for (const file of files) {
    fs.copyFileSync(path.join(srcDir, file), path.join(dstDir, file));
  }
  console.log(`[sync-ort] Copied ${files.length} onnxruntime-web runtime assets to public/ort/`);
} else {
  console.warn('[sync-ort] onnxruntime-web/dist not found; run npm install first.');
}
