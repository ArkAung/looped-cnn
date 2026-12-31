import React, { useEffect, useRef, useState } from 'react';
import * as ort from 'onnxruntime-web';
import { Eraser, Play, RotateCcw, Upload, Zap } from 'lucide-react';
import { Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { EditorialStage } from './EditorialChrome';
import { PALETTE, seqRgb } from '../styles/palette';

interface Props {
  data: Act1InternalsData | null;
}

const IMAGENETTE_CLASSES = [
  'tench',
  'English springer',
  'cassette player',
  'chain saw',
  'church',
  'French horn',
  'garbage truck',
  'gas pump',
  'golf ball',
  'parachute',
];

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const IMG_SIZE = 128;

interface ModelRunResult {
  probs: number[];
  predIdx: number;
  predClass: string;
  entropy: number;
  spatialTrue: number[][];
  stepMs: number;
}

function softmax(logits: Float32Array): number[] {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]);
  let sum = 0;
  const exps = new Array<number>(logits.length);
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    exps[i] = e;
    sum += e;
  }
  return exps.map((e) => e / sum);
}

function spatialTrueMap(spatialLogits: Float32Array, trueIdx: number, side = 16): number[][] {
  // Layout: (1, 10, 16, 16)
  const kStride = side * side;
  const out: number[][] = [];
  for (let r = 0; r < side; r++) {
    const row: number[] = [];
    for (let c = 0; c < side; c++) {
      const idx = r * side + c;
      let mx = -Infinity;
      for (let k = 0; k < 10; k++) mx = Math.max(mx, spatialLogits[k * kStride + idx]);
      let sm = 0;
      for (let k = 0; k < 10; k++) sm += Math.exp(spatialLogits[k * kStride + idx] - mx);
      row.push(Math.exp(spatialLogits[trueIdx * kStride + idx] - mx) / sm);
    }
    out.push(row);
  }
  return out;
}

export const LiveVisionSurgeryLab: React.FC<Props> = ({ data }) => {
  const { selectedSampleIdx, setSelectedSampleIdx } = useExplainer();
  const [status, setStatus] = useState<'loading' | 'ready' | 'unavailable'>('loading');
  const [brush, setBrush] = useState<'occlude' | 'noise' | 'erase'>('occlude');
  const [cutStep, setCutStep] = useState<number>(0); // 0 = off
  const [gammaScale, setGammaScale] = useState<number>(1.0);
  const [steps, setSteps] = useState<number>(8);
  const [running, setRunning] = useState(false);
  const [cnnRes, setCnnRes] = useState<ModelRunResult | null>(null);
  const [vitRes, setVitRes] = useState<ModelRunResult | null>(null);
  const [painting, setPainting] = useState(false);
  const [dirtyCount, setDirtyCount] = useState(0);
  const [customUrl, setCustomUrl] = useState<string | null>(null);

  const sessionsRef = useRef<{
    cnnStem: ort.InferenceSession;
    cnnStep: ort.InferenceSession;
    cnnHead: ort.InferenceSession;
    vitStem: ort.InferenceSession;
    vitStep: ort.InferenceSession;
    vitHead: ort.InferenceSession;
  } | null>(null);

  const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cnnOverlayRef = useRef<HTMLCanvasElement | null>(null);
  const vitOverlayRef = useRef<HTMLCanvasElement | null>(null);
  const origImgDataRef = useRef<ImageData | null>(null);

  const meta = data?.microscopeMeta[selectedSampleIdx];
  const trueLabel = meta?.trueLabel ?? 0;

  // Load 6 split Act 1 ONNX models once
  useEffect(() => {
    let alive = true;
    async function load() {
      try {
        ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}ort/`;
        ort.env.wasm.numThreads = 1;
        const base = `${import.meta.env.BASE_URL}data/onnx/`;
        const opts: ort.InferenceSession.SessionOptions = { executionProviders: ['wasm'] };
        const [cnnStem, cnnStep, cnnHead, vitStem, vitStep, vitHead] = await Promise.all([
          ort.InferenceSession.create(`${base}cnn_stem.onnx`, opts),
          ort.InferenceSession.create(`${base}cnn_step.onnx`, opts),
          ort.InferenceSession.create(`${base}cnn_head.onnx`, opts),
          ort.InferenceSession.create(`${base}vit_stem.onnx`, opts),
          ort.InferenceSession.create(`${base}vit_step.onnx`, opts),
          ort.InferenceSession.create(`${base}vit_head.onnx`, opts),
        ]);
        if (!alive) return;
        sessionsRef.current = { cnnStem, cnnStep, cnnHead, vitStem, vitStep, vitHead };
        setStatus('ready');
      } catch {
        if (alive) setStatus('unavailable');
      }
    }
    load();
    return () => {
      alive = false;
    };
  }, []);

  // Load selected photograph onto editable canvas
  useEffect(() => {
    const src = customUrl ?? (meta ? `${import.meta.env.BASE_URL}${meta.imageUrl}` : null);
    if (!src) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const c = baseCanvasRef.current;
      if (!c) return;
      const ctx = c.getContext('2d');
      if (!ctx) return;
      c.width = IMG_SIZE;
      c.height = IMG_SIZE;
      ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
      origImgDataRef.current = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
      setDirtyCount((d) => d + 1);
    };
    img.src = src;
  }, [meta?.imageUrl, customUrl]);

  const paintAt = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = baseCanvasRef.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const rect = c.getBoundingClientRect();
    const x = Math.round(((e.clientX - rect.left) / rect.width) * IMG_SIZE);
    const y = Math.round(((e.clientY - rect.top) / rect.height) * IMG_SIZE);
    const rad = 11;
    if (brush === 'occlude') {
      ctx.fillStyle = '#8b887e';
      ctx.beginPath();
      ctx.arc(x, y, rad, 0, Math.PI * 2);
      ctx.fill();
    } else if (brush === 'noise') {
      const imgData = ctx.getImageData(Math.max(0, x - rad), Math.max(0, y - rad), rad * 2, rad * 2);
      for (let i = 0; i < imgData.data.length; i += 4) {
        const dx = ((i / 4) % imgData.width) - rad;
        const dy = Math.floor(i / 4 / imgData.width) - rad;
        if (dx * dx + dy * dy <= rad * rad) {
          imgData.data[i] = Math.floor(Math.random() * 255);
          imgData.data[i + 1] = Math.floor(Math.random() * 255);
          imgData.data[i + 2] = Math.floor(Math.random() * 255);
        }
      }
      ctx.putImageData(imgData, Math.max(0, x - rad), Math.max(0, y - rad));
    } else if (brush === 'erase' && origImgDataRef.current) {
      const orig = origImgDataRef.current;
      const cur = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
      for (let py = Math.max(0, y - rad); py < Math.min(IMG_SIZE, y + rad); py++) {
        for (let px = Math.max(0, x - rad); px < Math.min(IMG_SIZE, x + rad); px++) {
          if ((px - x) ** 2 + (py - y) ** 2 <= rad * rad) {
            const idx = (py * IMG_SIZE + px) * 4;
            cur.data[idx] = orig.data[idx];
            cur.data[idx + 1] = orig.data[idx + 1];
            cur.data[idx + 2] = orig.data[idx + 2];
          }
        }
      }
      ctx.putImageData(cur, 0, 0);
    }
  };

  const runLiveSurgery = async () => {
    const sess = sessionsRef.current;
    const c = baseCanvasRef.current;
    if (!sess || !c || running) return;
    setRunning(true);
    try {
      const ctx = c.getContext('2d');
      if (!ctx) return;
      const px = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
      const arr = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
      const plane = IMG_SIZE * IMG_SIZE;
      for (let i = 0; i < plane; i++) {
        arr[i] = (px[i * 4] / 255 - MEAN[0]) / STD[0];
        arr[plane + i] = (px[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
        arr[2 * plane + i] = (px[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
      }
      const xTensor = new ort.Tensor('float32', arr, [1, 3, IMG_SIZE, IMG_SIZE]);
      const gTensor = new ort.Tensor('float32', new Float32Array([gammaScale]), [1]);
      const rOn = new ort.Tensor('float32', new Float32Array([1.0]), [1]);
      const rOff = new ort.Tensor('float32', new Float32Array([0.0]), [1]);

      // Run CNN
      const tc0 = performance.now();
      const cnnStemOut = await sess.cnnStem.run({ x: xTensor });
      const x0c = cnnStemOut.x0;
      let hc = x0c;
      for (let t = 1; t <= steps; t++) {
        const rs = cutStep > 0 && t > cutStep ? rOff : rOn;
        const out = await sess.cnnStep.run({ h: hc, x0: x0c, recall_scale: rs, gamma_scale: gTensor });
        hc = out.h_next;
      }
      const cnnHeadOut = await sess.cnnHead.run({ h: hc });
      const cnnProbs = softmax(cnnHeadOut.logits.data as Float32Array);
      const cnnTop = cnnProbs.indexOf(Math.max(...cnnProbs));
      const cnnEnt = -cnnProbs.reduce((s, p) => s + p * Math.log(Math.max(p, 1e-8)), 0);
      const cnnMs = performance.now() - tc0;
      setCnnRes({
        probs: cnnProbs,
        predIdx: cnnTop,
        predClass: IMAGENETTE_CLASSES[cnnTop],
        entropy: cnnEnt,
        spatialTrue: spatialTrueMap(cnnHeadOut.spatial_logits.data as Float32Array, trueLabel),
        stepMs: cnnMs,
      });

      // Run ViT
      const tv0 = performance.now();
      const vitStemOut = await sess.vitStem.run({ x: xTensor });
      const x0v = vitStemOut.x0;
      let hv = x0v;
      for (let t = 1; t <= steps; t++) {
        const rs = cutStep > 0 && t > cutStep ? rOff : rOn;
        const out = await sess.vitStep.run({ h: hv, x0: x0v, recall_scale: rs, gamma_scale: gTensor });
        hv = out.h_next;
      }
      const vitHeadOut = await sess.vitHead.run({ h: hv });
      const vitProbs = softmax(vitHeadOut.logits.data as Float32Array);
      const vitTop = vitProbs.indexOf(Math.max(...vitProbs));
      const vitEnt = -vitProbs.reduce((s, p) => s + p * Math.log(Math.max(p, 1e-8)), 0);
      const vitMs = performance.now() - tv0;
      setVitRes({
        probs: vitProbs,
        predIdx: vitTop,
        predClass: IMAGENETTE_CLASSES[vitTop],
        entropy: vitEnt,
        spatialTrue: spatialTrueMap(vitHeadOut.spatial_logits.data as Float32Array, trueLabel),
        stepMs: vitMs,
      });
    } finally {
      setRunning(false);
    }
  };

  // Auto-run on ready or parameter change
  useEffect(() => {
    if (status === 'ready') {
      runLiveSurgery();
    }
  }, [status, dirtyCount, cutStep, gammaScale, steps]);

  // Draw Spatial Logit Lens overlays directly onto edited photo
  const drawOverlay = (target: HTMLCanvasElement | null, map: number[][] | undefined, tone: 'blue' | 'terracotta') => {
    const src = baseCanvasRef.current;
    if (!target || !src) return;
    const ctx = target.getContext('2d');
    if (!ctx) return;
    target.width = 224;
    target.height = 224;
    ctx.drawImage(src, 0, 0, 224, 224);
    if (!map) return;
    const cw = 224 / map[0].length;
    const ch = 224 / map.length;
    for (let r = 0; r < map.length; r++) {
      for (let c = 0; c < map[0].length; c++) {
        const v = map[r][c];
        const [rr, gg, bb] = seqRgb(v, tone);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.6})`;
        ctx.fillRect(c * cw, r * ch, cw + 0.4, ch + 0.4);
      }
    }
  };

  useEffect(() => {
    drawOverlay(cnnOverlayRef.current, cnnRes?.spatialTrue, 'blue');
    drawOverlay(vitOverlayRef.current, vitRes?.spatialTrue, 'terracotta');
  }, [cnnRes, vitRes, dirtyCount]);

  return (
    <EditorialStage
      id="fig-live-surgery"
      label="Lab 4 · Live In-Browser ONNX"
      title="Causal Intervention Lab: Paint Occlusions, Cut x₀ Recall & Scale γ Live"
      controls={
        <div className="ctrl-row">
          <button type="button" className={`chip-btn ${brush === 'occlude' ? 'active' : ''}`} onClick={() => setBrush('occlude')}>
            Occlude
          </button>
          <button type="button" className={`chip-btn ${brush === 'noise' ? 'vit-active' : ''}`} onClick={() => setBrush('noise')}>
            Noise Brush
          </button>
          <button type="button" className={`chip-btn ${brush === 'erase' ? 'recall-active' : ''}`} onClick={() => setBrush('erase')}>
            <Eraser size={11} /> Erase
          </button>
          <button
            type="button"
            className="chip-btn"
            onClick={() => {
              setCustomUrl(null);
              const c = baseCanvasRef.current;
              const orig = origImgDataRef.current;
              if (c && orig) {
                c.getContext('2d')?.putImageData(orig, 0, 0);
                setDirtyCount((d) => d + 1);
              }
            }}
          >
            <RotateCcw size={11} /> Restore
          </button>
          <label className="chip-btn" style={{ cursor: 'pointer' }}>
            <Upload size={11} /> Own photo
            <input
              type="file"
              accept="image/*"
              style={{ display: 'none' }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) setCustomUrl(URL.createObjectURL(file));
              }}
            />
          </label>
        </div>
      }
      caption={
        <>
          <strong>Real weights running in your browser:</strong> Both looped models (<code>cnn_stem/step/head.onnx</code>{' '}
          and <code>vit_stem/step/head.onnx</code>) execute directly via <code>onnxruntime-web</code>{' '}
          WebAssembly with zero server calls. Paint over the main subject, then toggle{' '}
          <strong>Cut x₀ Recall</strong> or drag <strong>LayerScale γ</strong> to test causal
          hypotheses on live probabilities and per-patch Spatial Logit Lens maps.
        </>
      }
    >
      {status === 'unavailable' ? (
        <div style={{ padding: '20px 0', color: PALETTE.inkSecondary, fontSize: 13 }}>
          Split Act 1 ONNX models (<code>cnn_stem/step/head.onnx</code> and <code>vit_stem/step/head.onnx</code>) are currently exporting on Kaggle Tesla T4 and will activate automatically once committed.
        </div>
      ) : (
        <div>
          {/* Photo selector + Surgery Dials */}
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 14, paddingBottom: 12, borderBottom: `1px solid ${PALETTE.border}` }}>
            {data && (
              <div className="thumb-strip" style={{ paddingBottom: 0 }}>
                {data.microscopeMeta.slice(0, 6).map((m, i) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`thumb-btn ${!customUrl && i === selectedSampleIdx ? 'active' : ''}`}
                    onClick={() => {
                      setCustomUrl(null);
                      setSelectedSampleIdx(i);
                    }}
                  >
                    <img src={`${import.meta.env.BASE_URL}${m.imageUrl}`} alt={m.trueClass} style={{ width: 38, height: 38 }} />
                  </button>
                ))}
              </div>
            )}

            <div className="ctrl-row">
              <div className="seg-group" aria-label="Cut x0 recall at step">
                {[
                  { v: 0, l: 'x₀ ON' },
                  { v: 1, l: 'Cut t>1' },
                  { v: 4, l: 'Cut t>4' },
                ].map((opt) => (
                  <button
                    key={opt.v}
                    type="button"
                    className={`seg-btn ${cutStep === opt.v ? (opt.v === 0 ? 'viridian active' : 'vit active') : ''}`}
                    onClick={() => setCutStep(opt.v)}
                  >
                    {opt.l}
                  </button>
                ))}
              </div>
              <label className="slider-wrap">
                <span>γ × <strong>{gammaScale.toFixed(2)}</strong></span>
                <input type="range" min={0.25} max={2.0} step={0.05} value={gammaScale} onChange={(e) => setGammaScale(Number(e.target.value))} style={{ width: 88, accentColor: PALETTE.vit }} />
              </label>
              <label className="slider-wrap">
                <span>T = <strong>{steps}</strong></span>
                <input type="range" min={1} max={16} value={steps} onChange={(e) => setSteps(Number(e.target.value))} style={{ width: 82 }} />
              </label>
              <button type="button" className="chip-btn primary" onClick={runLiveSurgery} disabled={status !== 'ready' || running}>
                {running ? <Zap size={11} /> : <Play size={11} />} {running ? 'Running...' : 'Re-run'}
              </button>
            </div>
          </div>

          <div className="grid-3" style={{ alignItems: 'start' }}>
            {/* Editable Input Canvas */}
            <div>
              <div style={{ fontSize: 11.6, fontWeight: 600, marginBottom: 6 }}>
                Editable Input ({customUrl ? 'Custom' : meta?.trueClass})
              </div>
              <canvas
                ref={baseCanvasRef}
                onPointerDown={(e) => {
                  setPainting(true);
                  e.currentTarget.setPointerCapture(e.pointerId);
                  paintAt(e);
                }}
                onPointerMove={(e) => {
                  if (painting) paintAt(e);
                }}
                onPointerUp={() => {
                  setPainting(false);
                  setDirtyCount((d) => d + 1);
                }}
                style={{ width: '100%', maxWidth: 240, aspectRatio: '1/1', display: 'block', border: `1.5px solid ${PALETTE.ink}`, cursor: 'crosshair', touchAction: 'none', imageRendering: 'pixelated' }}
              />
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginTop: 5 }}>
                {status === 'loading' ? 'Loading 6 ONNX WASM sessions...' : 'Paint directly to perturb & recompute'}
              </div>
            </div>

            {/* Live CNN Logit Lens */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 11.6 }}>
                <strong style={{ color: PALETTE.cnn }}>Live Looped CNN</strong>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, fontVariantNumeric: 'tabular-nums' }}>
                  {cnnRes ? `${cnnRes.stepMs.toFixed(0)} ms` : '...'}
                </span>
              </div>
              <canvas ref={cnnOverlayRef} style={{ width: '100%', maxWidth: 240, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}` }} />
              {cnnRes && (
                <div style={{ marginTop: 6, fontSize: 11.6, fontVariantNumeric: 'tabular-nums' }}>
                  <strong style={{ color: cnnRes.predIdx === trueLabel ? PALETTE.recall : PALETTE.danger }}>
                    {cnnRes.predClass} ({(cnnRes.probs[cnnRes.predIdx] * 100).toFixed(1)}%)
                  </strong>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginLeft: 8 }}>
                    H={cnnRes.entropy.toFixed(2)}
                  </span>
                </div>
              )}
            </div>

            {/* Live ViT Logit Lens */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 11.6 }}>
                <strong style={{ color: PALETTE.vit }}>Live Looped ViT</strong>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, fontVariantNumeric: 'tabular-nums' }}>
                  {vitRes ? `${vitRes.stepMs.toFixed(0)} ms` : '...'}
                </span>
              </div>
              <canvas ref={vitOverlayRef} style={{ width: '100%', maxWidth: 240, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}` }} />
              {vitRes && (
                <div style={{ marginTop: 6, fontSize: 11.6, fontVariantNumeric: 'tabular-nums' }}>
                  <strong style={{ color: vitRes.predIdx === trueLabel ? PALETTE.recall : PALETTE.danger }}>
                    {vitRes.predClass} ({(vitRes.probs[vitRes.predIdx] * 100).toFixed(1)}%)
                  </strong>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginLeft: 8 }}>
                    H={vitRes.entropy.toFixed(2)}
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </EditorialStage>
  );
};
