import React, { useEffect, useRef, useState } from 'react';
import * as ort from 'onnxruntime-web';
import { Eraser, RotateCcw, Upload, Zap } from 'lucide-react';
import { Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import {
  EditorialStage,
  GuidedMissions,
  LiveTakeaway,
  ProbMeters,
} from './EditorialChrome';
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
const BRUSH_RAD = 11;

interface ModelRunResult {
  probs: number[];
  top3: { classIdx: number; className: string; prob: number }[];
  predIdx: number;
  predClass: string;
  entropy: number;
  spatialMap: number[][];
  stepMs: number;
}

interface SurgeryParams {
  cutStep: number;
  gammaScale: number;
  steps: number;
  trueLabel: number;
  isCustom: boolean;
  isCleanBaseline: boolean;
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

function getTop3(probs: number[]) {
  return probs
    .map((prob, classIdx) => ({ classIdx, className: IMAGENETTE_CLASSES[classIdx], prob }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, 3);
}

function spatialClassMap(spatialLogits: Float32Array, classIdx: number, side = 16): number[][] {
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
      row.push(Math.exp(spatialLogits[classIdx * kStride + idx] - mx) / sm);
    }
    out.push(row);
  }
  return out;
}

export const LiveVisionSurgeryLab: React.FC<Props> = ({ data }) => {
  const { selectedSampleIdx, setSelectedSampleIdx, markExplored } = useExplainer();
  const [status, setStatus] = useState<'loading' | 'ready' | 'unavailable'>('loading');
  const [brush, setBrush] = useState<'occlude' | 'noise' | 'erase'>('occlude');
  const [cutStep, setCutStep] = useState<number>(0);
  const [gammaScale, setGammaScale] = useState<number>(1.0);
  const [steps, setSteps] = useState<number>(8);
  const [isRunning, setIsRunning] = useState(false);
  const [editedPixels, setEditedPixels] = useState(false);
  const [cnnRes, setCnnRes] = useState<ModelRunResult | null>(null);
  const [vitRes, setVitRes] = useState<ModelRunResult | null>(null);
  const [baseCnn, setBaseCnn] = useState<ModelRunResult | null>(null);
  const [baseVit, setBaseVit] = useState<ModelRunResult | null>(null);
  const [painting, setPainting] = useState(false);
  const [hoverPos, setHoverPos] = useState<{ x: number; y: number } | null>(null);
  const [dirtyCount, setDirtyCount] = useState(0);
  const [customUrl, setCustomUrl] = useState<string | null>(null);
  const [activeMission, setActiveMission] = useState<string | undefined>(undefined);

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
  const prevCustomUrlRef = useRef<string | null>(null);

  // Ref-based run queue so slider drags never drop updates and WASM never runs concurrently
  const runningRef = useRef(false);
  const rerunRef = useRef(false);
  const paramsRef = useRef<SurgeryParams>({
    cutStep: 0,
    gammaScale: 1.0,
    steps: 8,
    trueLabel: 1,
    isCustom: false,
    isCleanBaseline: true,
  });

  const meta = data?.microscopeMeta[selectedSampleIdx];
  const isCustom = Boolean(customUrl);
  const trueLabel = meta?.trueLabel ?? 0;
  paramsRef.current = {
    cutStep,
    gammaScale,
    steps,
    trueLabel,
    isCustom,
    isCleanBaseline: !editedPixels && cutStep === 0 && gammaScale === 1.0 && steps === 8,
  };

  // Cleanup custom object URLs to avoid memory leaks
  useEffect(() => {
    if (prevCustomUrlRef.current && prevCustomUrlRef.current !== customUrl) {
      URL.revokeObjectURL(prevCustomUrlRef.current);
    }
    prevCustomUrlRef.current = customUrl;
  }, [customUrl]);

  useEffect(() => {
    return () => {
      if (prevCustomUrlRef.current) URL.revokeObjectURL(prevCustomUrlRef.current);
    };
  }, []);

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
      setEditedPixels(false);
      setBaseCnn(null);
      setBaseVit(null);
      setDirtyCount((d) => d + 1);
    };
    img.src = src;
  }, [meta?.imageUrl, customUrl]);

  const scheduleRun = async () => {
    if (!sessionsRef.current || !baseCanvasRef.current) return;
    if (runningRef.current) {
      rerunRef.current = true;
      return;
    }
    runningRef.current = true;
    setIsRunning(true);
    try {
      do {
        rerunRef.current = false;
        const sess = sessionsRef.current;
        const c = baseCanvasRef.current;
        if (!sess || !c) break;
        const p = paramsRef.current;
        const ctx = c.getContext('2d');
        if (!ctx) break;

        const px = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
        const arr = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
        const plane = IMG_SIZE * IMG_SIZE;
        for (let i = 0; i < plane; i++) {
          arr[i] = (px[i * 4] / 255 - MEAN[0]) / STD[0];
          arr[plane + i] = (px[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
          arr[2 * plane + i] = (px[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
        }
        const xTensor = new ort.Tensor('float32', arr, [1, 3, IMG_SIZE, IMG_SIZE]);
        const gTensor = new ort.Tensor('float32', new Float32Array([p.gammaScale]), [1]);
        const rOn = new ort.Tensor('float32', new Float32Array([1.0]), [1]);
        const rOff = new ort.Tensor('float32', new Float32Array([0.0]), [1]);

        // Run CNN
        const tc0 = performance.now();
        const cnnStemOut = await sess.cnnStem.run({ x: xTensor });
        const x0c = cnnStemOut.x0;
        let hc = x0c;
        for (let t = 1; t <= p.steps; t++) {
          const rs = p.cutStep > 0 && t > p.cutStep ? rOff : rOn;
          const out = await sess.cnnStep.run({ h: hc, x0: x0c, recall_scale: rs, gamma_scale: gTensor });
          hc = out.h_next;
        }
        const cnnHeadOut = await sess.cnnHead.run({ h: hc });
        const cnnProbs = softmax(cnnHeadOut.logits.data as Float32Array);
        const cnnTop = cnnProbs.indexOf(Math.max(...cnnProbs));
        const cnnEnt = -cnnProbs.reduce((s, v) => s + v * Math.log(Math.max(v, 1e-8)), 0);
        const cnnMs = performance.now() - tc0;
        const cTarget = p.isCustom ? cnnTop : p.trueLabel;
        const cOut: ModelRunResult = {
          probs: cnnProbs,
          top3: getTop3(cnnProbs),
          predIdx: cnnTop,
          predClass: IMAGENETTE_CLASSES[cnnTop],
          entropy: cnnEnt,
          spatialMap: spatialClassMap(cnnHeadOut.spatial_logits.data as Float32Array, cTarget),
          stepMs: cnnMs,
        };
        setCnnRes(cOut);
        if (p.isCleanBaseline) setBaseCnn(cOut);

        // Run ViT
        const tv0 = performance.now();
        const vitStemOut = await sess.vitStem.run({ x: xTensor });
        const x0v = vitStemOut.x0;
        let hv = x0v;
        for (let t = 1; t <= p.steps; t++) {
          const rs = p.cutStep > 0 && t > p.cutStep ? rOff : rOn;
          const out = await sess.vitStep.run({ h: hv, x0: x0v, recall_scale: rs, gamma_scale: gTensor });
          hv = out.h_next;
        }
        const vitHeadOut = await sess.vitHead.run({ h: hv });
        const vitProbs = softmax(vitHeadOut.logits.data as Float32Array);
        const vitTop = vitProbs.indexOf(Math.max(...vitProbs));
        const vitEnt = -vitProbs.reduce((s, v) => s + v * Math.log(Math.max(v, 1e-8)), 0);
        const vitMs = performance.now() - tv0;
        const vTarget = p.isCustom ? vitTop : p.trueLabel;
        const vOut: ModelRunResult = {
          probs: vitProbs,
          top3: getTop3(vitProbs),
          predIdx: vitTop,
          predClass: IMAGENETTE_CLASSES[vitTop],
          entropy: vitEnt,
          spatialMap: spatialClassMap(vitHeadOut.spatial_logits.data as Float32Array, vTarget),
          stepMs: vitMs,
        };
        setVitRes(vOut);
        if (p.isCleanBaseline) setBaseVit(vOut);
      } while (rerunRef.current);
    } finally {
      runningRef.current = false;
      setIsRunning(false);
    }
  };

  useEffect(() => {
    if (status === 'ready') scheduleRun();
  }, [status, dirtyCount, cutStep, gammaScale, steps]);

  const drawOverlay = (target: HTMLCanvasElement | null, map: number[][] | undefined, tone: 'blue' | 'terracotta') => {
    const src = baseCanvasRef.current;
    if (!target || !src) return;
    const ctx = target.getContext('2d');
    if (!ctx) return;
    const S = 180;
    target.width = S;
    target.height = S;
    ctx.drawImage(src, 0, 0, S, S);
    if (map) {
      const cw = S / map[0].length;
      const ch = S / map.length;
      for (let r = 0; r < map.length; r++) {
        for (let c = 0; c < map[0].length; c++) {
          const v = map[r][c];
          const [rr, gg, bb] = seqRgb(v, tone);
          ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.56})`;
          ctx.fillRect(c * cw, r * ch, cw + 0.4, ch + 0.4);
        }
      }
    }
    if (hoverPos) {
      ctx.beginPath();
      ctx.arc(hoverPos.x * S, hoverPos.y * S, (BRUSH_RAD / IMG_SIZE) * S, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  };

  useEffect(() => {
    drawOverlay(cnnOverlayRef.current, cnnRes?.spatialMap, 'blue');
    drawOverlay(vitOverlayRef.current, vitRes?.spatialMap, 'terracotta');
  }, [cnnRes, vitRes, dirtyCount, hoverPos]);

  const paintAt = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = baseCanvasRef.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const fx = (e.clientX - rect.left) / rect.width;
    const fy = (e.clientY - rect.top) / rect.height;
    const x = Math.round(fx * IMG_SIZE);
    const y = Math.round(fy * IMG_SIZE);
    if (brush === 'occlude') {
      ctx.fillStyle = '#8b8f99';
      ctx.beginPath();
      ctx.arc(x, y, BRUSH_RAD, 0, Math.PI * 2);
      ctx.fill();
      setEditedPixels(true);
    } else if (brush === 'noise') {
      const x0 = Math.max(0, x - BRUSH_RAD);
      const y0 = Math.max(0, y - BRUSH_RAD);
      const w = Math.min(IMG_SIZE - x0, BRUSH_RAD * 2);
      const h = Math.min(IMG_SIZE - y0, BRUSH_RAD * 2);
      const imgData = ctx.getImageData(x0, y0, w, h);
      for (let py = 0; py < h; py++) {
        for (let px = 0; px < w; px++) {
          if ((x0 + px - x) ** 2 + (y0 + py - y) ** 2 <= BRUSH_RAD ** 2) {
            const idx = (py * w + px) * 4;
            imgData.data[idx] = Math.floor(Math.random() * 255);
            imgData.data[idx + 1] = Math.floor(Math.random() * 255);
            imgData.data[idx + 2] = Math.floor(Math.random() * 255);
          }
        }
      }
      ctx.putImageData(imgData, x0, y0);
      setEditedPixels(true);
    } else if (brush === 'erase' && origImgDataRef.current) {
      const orig = origImgDataRef.current;
      const cur = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
      for (let py = Math.max(0, y - BRUSH_RAD); py < Math.min(IMG_SIZE, y + BRUSH_RAD); py++) {
        for (let px = Math.max(0, x - BRUSH_RAD); px < Math.min(IMG_SIZE, x + BRUSH_RAD); px++) {
          if ((px - x) ** 2 + (py - y) ** 2 <= BRUSH_RAD ** 2) {
            const idx = (py * IMG_SIZE + px) * 4;
            cur.data[idx] = orig.data[idx];
            cur.data[idx + 1] = orig.data[idx + 1];
            cur.data[idx + 2] = orig.data[idx + 2];
          }
        }
      }
      ctx.putImageData(cur, 0, 0);
    }
    drawOverlay(cnnOverlayRef.current, cnnRes?.spatialMap, 'blue');
    drawOverlay(vitOverlayRef.current, vitRes?.spatialMap, 'terracotta');
  };

  const resetAll = () => {
    const c = baseCanvasRef.current;
    if (c && origImgDataRef.current) {
      const ctx = c.getContext('2d');
      ctx?.putImageData(origImgDataRef.current, 0, 0);
    }
    setEditedPixels(false);
    setCutStep(0);
    setGammaScale(1.0);
    setSteps(8);
    setActiveMission(undefined);
    setDirtyCount((d) => d + 1);
  };

  const stampCenterOcclusion = () => {
    markExplored('sec-surgery');
    const c = baseCanvasRef.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    if (origImgDataRef.current) ctx.putImageData(origImgDataRef.current, 0, 0);
    ctx.fillStyle = '#8b8f99';
    ctx.beginPath();
    ctx.arc(IMG_SIZE / 2, IMG_SIZE / 2, 28, 0, Math.PI * 2);
    ctx.fill();
    setEditedPixels(true);
    setDirtyCount((d) => d + 1);
    setActiveMission('center');
  };

  const missions = [
    { id: 'center', label: 'Occlude image center', onClick: stampCenterOcclusion },
    {
      id: 'cut1',
      label: 'Zero x₀ recall after pass 1',
      onClick: () => {
        setCutStep(1);
        setGammaScale(1.0);
        setActiveMission('cut1');
      },
    },
    {
      id: 'gamma2',
      label: 'Scale residual γ = 2.0×',
      onClick: () => {
        setCutStep(0);
        setGammaScale(2.0);
        setActiveMission('gamma2');
      },
    },
    { id: 'reset', label: 'Reset image & controls', onClick: resetAll },
  ];

  const paintHandlers = {
    onPointerDown: (e: React.PointerEvent<HTMLCanvasElement>) => {
      markExplored('sec-surgery');
      setPainting(true);
      e.currentTarget.setPointerCapture(e.pointerId);
      paintAt(e);
    },
    onPointerMove: (e: React.PointerEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      setHoverPos({
        x: Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)),
        y: Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height)),
      });
      if (painting) paintAt(e);
    },
    onPointerUp: () => {
      if (painting) {
        setPainting(false);
        setDirtyCount((d) => d + 1);
      }
    },
    onPointerCancel: () => setPainting(false),
    onPointerLeave: () => setHoverPos(null),
  };

  const deltaFromBase = (res: ModelRunResult | null, base: ModelRunResult | null, classIdx: number) =>
    base && res ? res.probs[classIdx] - base.probs[classIdx] : undefined;

  return (
    <EditorialStage
      id="fig-surgery"
      label="Lab 5"
      title="Client-Side ONNX Interventions: Occlusion and Recall Ablation"
      controls={
        <div className="ctrl-row">
          <div className="seg-group">
            <button type="button" className={`seg-btn ${brush === 'occlude' ? 'active' : ''}`} onClick={() => setBrush('occlude')}>
              Gray Mask
            </button>
            <button type="button" className={`seg-btn ${brush === 'noise' ? 'active' : ''}`} onClick={() => setBrush('noise')}>
              Random Noise
            </button>
            <button type="button" className={`seg-btn ${brush === 'erase' ? 'active' : ''}`} onClick={() => setBrush('erase')}>
              <Eraser size={11} style={{ marginRight: 3, verticalAlign: -1 }} /> Restore
            </button>
          </div>
          <label className="chip-btn" style={{ cursor: 'pointer' }}>
            <Upload size={11} /> Upload Image
            <input
              type="file"
              accept="image/*"
              style={{ display: 'none' }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) {
                  markExplored('sec-surgery');
                  setCustomUrl(URL.createObjectURL(f));
                }
              }}
            />
          </label>
          <button type="button" className="chip-btn" onClick={resetAll}>
            <RotateCcw size={11} /> Reset
          </button>
        </div>
      }
      caption={
        <>
          <strong>Client-side inference:</strong> All six split ONNX models (<code>cnn_stem/step/head.onnx</code> and <code>vit_stem/step/head.onnx</code>) run in the browser via WebAssembly. Painting on any of the three canvases modifies the input image and reruns both models.
          {status === 'ready' && cnnRes && vitRes && (
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, marginLeft: 8, color: PALETTE.inkMuted }}>
              (CNN {cnnRes.stepMs.toFixed(0)} ms · ViT {vitRes.stepMs.toFixed(0)} ms)
            </span>
          )}
        </>
      }
    >
      <GuidedMissions missions={missions} activeId={activeMission} sectionId="sec-surgery" />

      {/* Synced photo selector */}
      {data && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
          <div style={{ display: 'flex', gap: 5, alignItems: 'center', overflowX: 'auto' }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>Image:</span>
            {data.microscopeMeta.slice(0, 6).map((m, i) => (
              <button
                key={m.id}
                type="button"
                className={`thumb-btn ${!isCustom && i === selectedSampleIdx ? 'active' : ''}`}
                onClick={() => {
                  markExplored('sec-surgery');
                  setCustomUrl(null);
                  setSelectedSampleIdx(i);
                }}
              >
                <img src={`${import.meta.env.BASE_URL}${m.imageUrl}`} alt={m.trueClass} style={{ width: 34, height: 34 }} />
              </button>
            ))}
          </div>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.4, color: isRunning ? PALETTE.cnn : PALETTE.recall }}>
            {status === 'loading'
              ? 'Loading 6 ONNX models...'
              : status === 'unavailable'
                ? 'ONNX WebAssembly unavailable'
                : isRunning
                  ? 'Running forward pass...'
                  : 'ONNX ready'}
          </span>
        </div>
      )}

      {/* Mid-loop surgery wire controls */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '10px 18px', padding: '10px 0 12px', borderTop: `1px solid ${PALETTE.border}`, borderBottom: `1px solid ${PALETTE.border}`, marginBottom: 16 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
            <Zap size={10} style={{ verticalAlign: -1 }} /> x₀ Recall:
          </span>
          {[
            { k: 0, label: 'Active' },
            { k: 1, label: 'Zero t > 1' },
            { k: 4, label: 'Zero t > 4' },
          ].map((o) => (
            <button
              key={o.k}
              type="button"
              className={`chip-btn ${cutStep === o.k ? (o.k === 0 ? 'recall-active' : 'danger-active') : ''}`}
              style={{ padding: '3px 9px', fontSize: 11.2 }}
              onClick={() => {
                markExplored('sec-surgery');
                setCutStep(o.k);
              }}
            >
              {o.label}
            </button>
          ))}
        </div>
        <label className="slider-wrap">
          <span>Residual Scale γ = <strong>{gammaScale.toFixed(1)}×</strong></span>
          <input type="range" min={0} max={2.0} step={0.1} value={gammaScale} onChange={(e) => { markExplored('sec-surgery'); setGammaScale(Number(e.target.value)); }} style={{ width: 92 }} />
        </label>
        <label className="slider-wrap">
          <span>Passes <strong>T = {steps}</strong></span>
          <input type="range" min={1} max={16} value={steps} onChange={(e) => { markExplored('sec-surgery'); setSteps(Number(e.target.value)); }} style={{ width: 92 }} />
        </label>
      </div>

      {/* 3 Synchronized Paintable Canvases + Before/After Probability Bars */}
      <div className="grid-3" style={{ alignItems: 'start' }}>
        <div>
          <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
            1. Input Image {isCustom ? '(uploaded)' : `(${meta?.trueClass ?? ''})`}
          </div>
          <canvas
            ref={baseCanvasRef}
            {...paintHandlers}
            style={{ width: '100%', maxWidth: 260, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, cursor: 'crosshair', touchAction: 'none' }}
          />
          <div style={{ fontSize: 11, color: PALETTE.inkMuted, marginTop: 6 }}>
            Click or drag on this canvas or either spatial map to mask pixels.
          </div>
        </div>

        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6, maxWidth: 260 }}>
            <strong style={{ fontSize: 12, color: PALETTE.cnn }}>2. Looped CNN</strong>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, fontWeight: 600, color: isCustom ? PALETTE.inkMuted : cnnRes?.predIdx === trueLabel ? PALETTE.recall : PALETTE.danger }}>
              {cnnRes ? (isCustom ? 'top pred' : cnnRes.predIdx === trueLabel ? 'Correct ✓' : 'Wrong ✗') : '...'}
            </span>
          </div>
          <canvas
            ref={cnnOverlayRef}
            {...paintHandlers}
            style={{ width: '100%', maxWidth: 260, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, cursor: 'crosshair', touchAction: 'none' }}
          />
          <div style={{ maxWidth: 260 }}>
            {cnnRes && (
              <ProbMeters
                compact
                accent={PALETTE.cnn}
                entries={cnnRes.top3.map((item) => ({
                  label: item.className,
                  prob: item.prob,
                  isTrue: !isCustom && item.classIdx === trueLabel,
                  delta: !paramsRef.current.isCleanBaseline ? deltaFromBase(cnnRes, baseCnn, item.classIdx) : undefined,
                }))}
              />
            )}
          </div>
        </div>

        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6, maxWidth: 260 }}>
            <strong style={{ fontSize: 12, color: PALETTE.vit }}>3. Looped ViT</strong>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, fontWeight: 600, color: isCustom ? PALETTE.inkMuted : vitRes?.predIdx === trueLabel ? PALETTE.recall : PALETTE.danger }}>
              {vitRes ? (isCustom ? 'top pred' : vitRes.predIdx === trueLabel ? 'Correct ✓' : 'Wrong ✗') : '...'}
            </span>
          </div>
          <canvas
            ref={vitOverlayRef}
            {...paintHandlers}
            style={{ width: '100%', maxWidth: 260, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, cursor: 'crosshair', touchAction: 'none' }}
          />
          <div style={{ maxWidth: 260 }}>
            {vitRes && (
              <ProbMeters
                compact
                accent={PALETTE.vit}
                entries={vitRes.top3.map((item) => ({
                  label: item.className,
                  prob: item.prob,
                  isTrue: !isCustom && item.classIdx === trueLabel,
                  delta: !paramsRef.current.isCleanBaseline ? deltaFromBase(vitRes, baseVit, item.classIdx) : undefined,
                }))}
              />
            )}
          </div>
        </div>
      </div>

      <LiveTakeaway tone={cutStep > 0 || gammaScale > 1.3 ? 'ochre' : 'viridian'}>
        {!cnnRes || !vitRes ? (
          'Loading split ONNX models into WebAssembly...'
        ) : isCustom ? (
          <>
            On the uploaded image, Looped CNN predicts <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) and Looped ViT predicts <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%). Each spatial map tracks that model&apos;s top predicted class.
          </>
        ) : cutStep > 0 ? (
          <>
            With <strong>x₀ recall zeroed after pass {cutStep}</strong>, CNN predicts <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) and ViT predicts <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%). Delta tags show percentage-point shifts relative to the unmodified baseline.
          </>
        ) : (
          <>
            At <strong>T = {steps}</strong> and <strong>γ = {gammaScale.toFixed(1)}×</strong>, CNN predicts <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) and ViT predicts <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%). Delta tags show percentage-point changes relative to the unmasked baseline.
          </>
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
