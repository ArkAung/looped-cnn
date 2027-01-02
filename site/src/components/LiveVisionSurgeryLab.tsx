import React, { useEffect, useRef, useState } from 'react';
import * as ort from 'onnxruntime-web';
import { Eraser, RotateCcw, Upload, Zap } from 'lucide-react';
import { Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';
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
  const { selectedSampleIdx, setSelectedSampleIdx, markExplored, lang } = useExplainer();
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
    { id: 'center', label: pick(lang, 'Occlude image center', 'ပုံအလယ်ကို ဖုံးကြည့်ပါ'), onClick: stampCenterOcclusion },
    {
      id: 'cut1',
      label: pick(lang, 'Zero x₀ recall after pass 1', 'pass 1 ပြီးနောက် x₀ recall ကို 0 လုပ်ပါ'),
      onClick: () => {
        setCutStep(1);
        setGammaScale(1.0);
        setActiveMission('cut1');
      },
    },
    {
      id: 'gamma2',
      label: pick(lang, 'Scale residual γ = 2.0×', 'residual γ ကို 2.0× ချဲ့ပါ'),
      onClick: () => {
        setCutStep(0);
        setGammaScale(2.0);
        setActiveMission('gamma2');
      },
    },
    { id: 'reset', label: pick(lang, 'Reset image & controls', 'ပုံနဲ့ control တွေ ပြန်စပါ'), onClick: resetAll },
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
      label="Figure 5"
      title={pick(
        lang,
        'Client-Side ONNX Interventions: Occlusion and Recall Ablation',
        'Browser တွင်း ONNX လက်တွေ့စမ်းသပ်ချက်: ဖုံးအုပ်ခြင်း (occlusion) နဲ့ recall ဖြုတ်ကြည့်ခြင်း'
      )}
      controls={
        <div className="ctrl-row">
          <div className="seg-group">
            <button type="button" className={`seg-btn ${brush === 'occlude' ? 'active' : ''}`} onClick={() => setBrush('occlude')}>
              {pick(lang, 'Gray Mask', 'မီးခိုးရောင်ဖုံး')}
            </button>
            <button type="button" className={`seg-btn ${brush === 'noise' ? 'active' : ''}`} onClick={() => setBrush('noise')}>
              {pick(lang, 'Random Noise', 'ကျပန်း noise')}
            </button>
            <button type="button" className={`seg-btn ${brush === 'erase' ? 'active' : ''}`} onClick={() => setBrush('erase')}>
              <Eraser size={11} style={{ marginRight: 3, verticalAlign: -1 }} /> {pick(lang, 'Restore', 'ပြန်ဖော်')}
            </button>
          </div>
          <label className="chip-btn" style={{ cursor: 'pointer' }}>
            <Upload size={11} /> {pick(lang, 'Upload Image', 'ပုံတင်ပါ')}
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
            <RotateCcw size={11} /> {pick(lang, 'Reset', 'ပြန်စပါ')}
          </button>
        </div>
      }
      caption={
        <>
          {pick(
            lang,
            <>
              <strong>Client-side inference:</strong> All six split ONNX models (<code>cnn_stem/step/head.onnx</code> and <code>vit_stem/step/head.onnx</code>) run in the browser via WebAssembly. Painting on any of the three canvases modifies the input image and reruns both models.
            </>,
            <>
              <strong>Browser တွင်း inference:</strong> ခွဲထုတ်ထားတဲ့ ONNX model 6 ခုလုံး (<code>cnn_stem/step/head.onnx</code> နဲ့ <code>vit_stem/step/head.onnx</code>) ကို browser ထဲမှာ WebAssembly နဲ့ run ထားတာပါ။ canvas 3 ခုထဲက ကြိုက်တဲ့တစ်ခုပေါ် ဆွဲလိုက်ရင် input ပုံကို ပြောင်းလဲပြီး model နှစ်ခုလုံးကို ပြန် run ပေးပါတယ်။
            </>
          )}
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
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, textTransform: lang === 'my' ? 'none' : 'uppercase' }}>
              {pick(lang, 'Image:', 'ပုံ:')}
            </span>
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
              ? pick(lang, 'Loading 6 ONNX models...', 'ONNX model 6 ခုကို တင်နေပါတယ်...')
              : status === 'unavailable'
                ? pick(lang, 'ONNX WebAssembly unavailable', 'ONNX WebAssembly အသုံးပြုလို့ မရပါဘူး')
                : isRunning
                  ? pick(lang, 'Running forward pass...', 'forward pass တွက်နေပါတယ်...')
                  : pick(lang, 'ONNX ready', 'ONNX အသင့်ဖြစ်ပါပြီ')}
          </span>
        </div>
      )}

      {/* Mid-loop surgery wire controls */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '10px 18px', padding: '10px 0 12px', borderTop: `1px solid ${PALETTE.border}`, borderBottom: `1px solid ${PALETTE.border}`, marginBottom: 16 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, textTransform: lang === 'my' ? 'none' : 'uppercase' }}>
            <Zap size={10} style={{ verticalAlign: -1 }} /> x₀ Recall:
          </span>
          {[
            { k: 0, label: pick(lang, 'Active', 'ဖွင့်ထား') },
            { k: 1, label: pick(lang, 'Zero t > 1', 't > 1 မှာ 0') },
            { k: 4, label: pick(lang, 'Zero t > 4', 't > 4 မှာ 0') },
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
          <span>{pick(lang, 'Residual Scale γ =', 'Residual scale γ =')} <strong>{gammaScale.toFixed(1)}×</strong></span>
          <input type="range" min={0} max={2.0} step={0.1} value={gammaScale} onChange={(e) => { markExplored('sec-surgery'); setGammaScale(Number(e.target.value)); }} style={{ width: 92 }} />
        </label>
        <label className="slider-wrap">
          <span>{pick(lang, 'Passes', 'Pass အရေအတွက်')} <strong>T = {steps}</strong></span>
          <input type="range" min={1} max={16} value={steps} onChange={(e) => { markExplored('sec-surgery'); setSteps(Number(e.target.value)); }} style={{ width: 92 }} />
        </label>
      </div>

      {/* Live Interactive Split-ONNX Execution Pipeline */}
      <div style={{ marginBottom: 16, paddingBottom: 12, borderBottom: `1px solid ${PALETTE.border}` }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: 6, marginBottom: 6 }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, fontWeight: 600, color: PALETTE.inkSecondary, textTransform: lang === 'my' ? 'none' : 'uppercase', letterSpacing: lang === 'my' ? 0 : '0.06em' }}>
            {pick(
              lang,
              'Split-ONNX Execution Graph (click x₀ wire to cycle recall)',
              'Split-ONNX လုပ်ဆောင်မှု diagram (recall ပြောင်းရန် x₀ ကြိုးကို နှိပ်ပါ)'
            )}
          </span>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: isRunning ? PALETTE.cnn : PALETTE.inkMuted }}>
            {isRunning
              ? pick(lang, 'Executing WASM sessions...', 'WASM session တွေ တွက်နေပါတယ်...')
              : pick(
                  lang,
                  `T = ${steps} passes · γ = ${gammaScale.toFixed(1)}× · x₀ ${cutStep === 0 ? 'active' : `zeroed t > ${cutStep}`}`,
                  `T = ${steps} passes · γ = ${gammaScale.toFixed(1)}× · x₀ ${cutStep === 0 ? 'ဖွင့်ထား' : `t > ${cutStep} မှာ 0`}`
                )}
          </span>
        </div>
        <svg
          viewBox="0 0 880 124"
          style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.surface }}
          role="img"
          aria-label="Interactive split-ONNX execution pipeline from 128x128 input through stem, clickable x0 recall wire, looped step session, and head to logits"
        >
          <defs>
            <marker id="onnx-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill={PALETTE.inkSecondary} />
            </marker>
            <marker id="onnx-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill={PALETTE.recall} />
            </marker>
            <marker id="onnx-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill={PALETTE.danger} />
            </marker>
            <marker id="onnx-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill={PALETTE.cnn} />
            </marker>
          </defs>

          {/* [Input 128x128] */}
          <rect
            x={8}
            y={46}
            width={108}
            height={48}
            rx={6}
            fill={editedPixels ? 'rgba(180, 83, 9, 0.08)' : PALETTE.paperTop}
            stroke={editedPixels ? PALETTE.ochre : PALETTE.borderStrong}
            strokeWidth={1.5}
          />
          <text x={62} y={66} textAnchor="middle" fontSize={11} fontWeight={600} fill={PALETTE.ink}>
            Input 128×128
          </text>
          <text x={62} y={82} textAnchor="middle" fontSize={9.4} fill={editedPixels ? PALETTE.ochre : PALETTE.inkMuted} fontFamily="var(--font-mono)">
            {editedPixels ? 'masked tensor' : '3×128×128'}
          </text>

          <line x1={116} y1={70} x2={138} y2={70} stroke={PALETTE.inkSecondary} strokeWidth={1.5} markerEnd="url(#onnx-arr)" />

          {/* stem.onnx */}
          <rect
            x={142}
            y={46}
            width={92}
            height={48}
            rx={6}
            fill={PALETTE.surface}
            stroke={isRunning ? PALETTE.cnn : PALETTE.borderStrong}
            strokeWidth={isRunning ? 1.8 : 1.4}
          />
          <text x={188} y={66} textAnchor="middle" fontSize={10.6} fontWeight={600} fill={PALETTE.ink} fontFamily="var(--font-mono)">
            stem.onnx
          </text>
          <text x={188} y={82} textAnchor="middle" fontSize={9.2} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
            run 1×
          </text>

          <line x1={234} y1={70} x2={256} y2={70} stroke={PALETTE.inkSecondary} strokeWidth={1.5} markerEnd="url(#onnx-arr)" />

          {/* [x0] */}
          <rect
            x={260}
            y={48}
            width={50}
            height={44}
            rx={6}
            fill="rgba(21, 128, 61, 0.09)"
            stroke={PALETTE.recall}
            strokeWidth={1.6}
          />
          <text x={285} y={67} textAnchor="middle" fontSize={11.5} fontWeight={700} fill={PALETTE.recall} fontFamily="var(--font-mono)">
            x₀
          </text>
          <text x={285} y={81} textAnchor="middle" fontSize={8.8} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
            16×16
          </text>

          {/* Clickable x0 Recall Wire Switch */}
          <g
            role="button"
            tabIndex={0}
            aria-label={`Cycle x0 recall wire, currently ${cutStep === 0 ? 'Active' : `Zero t greater than ${cutStep}`}`}
            style={{ cursor: 'pointer' }}
            onClick={() => {
              markExplored('sec-surgery');
              setCutStep((cur) => (cur === 0 ? 1 : cur === 1 ? 4 : 0));
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                markExplored('sec-surgery');
                setCutStep((cur) => (cur === 0 ? 1 : cur === 1 ? 4 : 0));
              }
            }}
          >
            {/* Generous hit target */}
            <rect x={310} y={36} width={150} height={66} fill="transparent" />

            {cutStep === 0 ? (
              <line
                x1={310}
                y1={70}
                x2={456}
                y2={70}
                stroke={PALETTE.recall}
                strokeWidth={2.4}
                markerEnd="url(#onnx-arr-green)"
              />
            ) : (
              <>
                <line x1={310} y1={70} x2={374} y2={70} stroke={PALETTE.danger} strokeWidth={2.2} strokeDasharray="5 3" />
                <line x1={394} y1={70} x2={456} y2={70} stroke={PALETTE.danger} strokeWidth={2.2} strokeDasharray="5 3" markerEnd="url(#onnx-arr-red)" />
                {/* Open switch gap slashes */}
                <line x1={374} y1={63} x2={384} y2={77} stroke={PALETTE.danger} strokeWidth={2.2} />
                <line x1={384} y1={63} x2={394} y2={77} stroke={PALETTE.danger} strokeWidth={2.2} />
              </>
            )}

            {/* Clickable status badge */}
            <rect
              x={324}
              y={40}
              width={118}
              height={20}
              rx={10}
              fill={cutStep === 0 ? 'rgba(21, 128, 61, 0.12)' : 'rgba(185, 28, 28, 0.10)'}
              stroke={cutStep === 0 ? PALETTE.recall : PALETTE.danger}
              strokeWidth={1.2}
            />
            <text
              x={383}
              y={53.5}
              textAnchor="middle"
              fontSize={9.6}
              fontWeight={700}
              fill={cutStep === 0 ? PALETTE.recall : PALETTE.danger}
              fontFamily="var(--font-mono)"
            >
              {cutStep === 0 ? 'x₀ wire: Active' : `x₀: Zero t > ${cutStep}`}
            </text>
            <text x={383} y={92} textAnchor="middle" fontSize={8.8} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
              click wire to switch
            </text>
          </g>

          {/* Recurrent feedback arc above step.onnx */}
          <path
            d="M 606 44 C 606 18, 496 18, 496 42"
            fill="none"
            stroke={PALETTE.cnn}
            strokeWidth={isRunning ? 2.4 : 1.7}
            strokeDasharray={isRunning ? '4 2' : 'none'}
            markerEnd="url(#onnx-arr-blue)"
          />
          <text x={551} y={13} textAnchor="middle" fontSize={9.6} fontWeight={600} fill={PALETTE.cnn} fontFamily="var(--font-mono)">
            loop hₜ₋₁ → hₜ ({steps}×)
          </text>

          {/* [step.onnx x T (scale gamma)] */}
          <rect
            x={462}
            y={44}
            width={178}
            height={52}
            rx={7}
            fill={isRunning ? 'rgba(29, 78, 216, 0.14)' : 'rgba(29, 78, 216, 0.07)'}
            stroke={gammaScale !== 1.0 ? PALETTE.ochre : PALETTE.cnn}
            strokeWidth={isRunning ? 2.2 : 1.8}
          />
          <text x={551} y={65} textAnchor="middle" fontSize={11.2} fontWeight={700} fill={PALETTE.cnn} fontFamily="var(--font-mono)">
            step.onnx × {steps}
          </text>
          <text
            x={551}
            y={83}
            textAnchor="middle"
            fontSize={9.8}
            fontWeight={gammaScale !== 1.0 ? 700 : 500}
            fill={gammaScale !== 1.0 ? PALETTE.ochre : PALETTE.inkSecondary}
            fontFamily="var(--font-mono)"
          >
            scale γ = {gammaScale.toFixed(1)}×
          </text>

          <line x1={640} y1={70} x2={662} y2={70} stroke={PALETTE.inkSecondary} strokeWidth={1.5} markerEnd="url(#onnx-arr)" />

          {/* head.onnx */}
          <rect
            x={666}
            y={46}
            width={90}
            height={48}
            rx={6}
            fill={PALETTE.surface}
            stroke={isRunning ? PALETTE.cnn : PALETTE.borderStrong}
            strokeWidth={isRunning ? 1.8 : 1.4}
          />
          <text x={711} y={66} textAnchor="middle" fontSize={10.6} fontWeight={600} fill={PALETTE.ink} fontFamily="var(--font-mono)">
            head.onnx
          </text>
          <text x={711} y={82} textAnchor="middle" fontSize={9.2} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
            pool + linear
          </text>

          <line x1={756} y1={70} x2={778} y2={70} stroke={PALETTE.inkSecondary} strokeWidth={1.5} markerEnd="url(#onnx-arr)" />

          {/* [Logits] */}
          <rect
            x={782}
            y={46}
            width={90}
            height={48}
            rx={6}
            fill={PALETTE.paperTop}
            stroke={isRunning ? PALETTE.cnn : PALETTE.borderStrong}
            strokeWidth={1.5}
          />
          <text x={827} y={66} textAnchor="middle" fontSize={11} fontWeight={600} fill={PALETTE.ink}>
            Logits
          </text>
          <text x={827} y={82} textAnchor="middle" fontSize={9.2} fill={isRunning ? PALETTE.cnn : PALETTE.recall} fontFamily="var(--font-mono)">
            {isRunning ? 'updating' : '10 classes'}
          </text>
        </svg>
      </div>

      {/* 3 Synchronized Paintable Canvases + Before/After Probability Bars */}
      <div className="grid-3" style={{ alignItems: 'start' }}>
        <div>
          <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
            {pick(lang, '1. Input Image', '1. Input ပုံ')} {isCustom ? pick(lang, '(uploaded)', '(တင်ထားတဲ့ပုံ)') : `(${meta?.trueClass ?? ''})`}
          </div>
          <canvas
            ref={baseCanvasRef}
            {...paintHandlers}
            style={{ width: '100%', maxWidth: 260, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, cursor: 'crosshair', touchAction: 'none' }}
          />
          <div style={{ fontSize: 11, color: PALETTE.inkMuted, marginTop: 6 }}>
            {pick(
              lang,
              'Click or drag on this canvas or either spatial map to mask pixels.',
              'pixel တွေကို ဖုံးရန် ဒီ canvas ဒါမှမဟုတ် spatial map နှစ်ခုထဲက တစ်ခုပေါ် နှိပ်ပြီး ဆွဲကြည့်ပါ။'
            )}
          </div>
        </div>

        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6, maxWidth: 260 }}>
            <strong style={{ fontSize: 12, color: PALETTE.cnn }}>2. Looped CNN</strong>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, fontWeight: 600, color: isCustom ? PALETTE.inkMuted : cnnRes?.predIdx === trueLabel ? PALETTE.recall : PALETTE.danger }}>
              {cnnRes
                ? isCustom
                  ? pick(lang, 'top pred', 'ထိပ်ဆုံးခန့်မှန်းချက်')
                  : cnnRes.predIdx === trueLabel
                    ? pick(lang, 'Correct ✓', 'မှန် ✓')
                    : pick(lang, 'Wrong ✗', 'မှား ✗')
                : '...'}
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
              {vitRes
                ? isCustom
                  ? pick(lang, 'top pred', 'ထိပ်ဆုံးခန့်မှန်းချက်')
                  : vitRes.predIdx === trueLabel
                    ? pick(lang, 'Correct ✓', 'မှန် ✓')
                    : pick(lang, 'Wrong ✗', 'မှား ✗')
                : '...'}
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
          pick(lang, 'Loading split ONNX models into WebAssembly...', 'ခွဲထုတ်ထားတဲ့ ONNX model တွေကို WebAssembly ထဲ တင်နေပါတယ်...')
        ) : isCustom ? (
          pick(
            lang,
            <>
              On the uploaded image, Looped CNN predicts <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) and Looped ViT predicts <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%). Each spatial map tracks that model&apos;s top predicted class.
            </>,
            <>
              တင်ထားတဲ့ပုံပေါ်မှာ Looped CNN က <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) လို့ ခန့်မှန်းပြီး Looped ViT က <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%) လို့ ခန့်မှန်းပါတယ်။ spatial map တစ်ခုချင်းစီက သက်ဆိုင်ရာ model ရဲ့ ထိပ်ဆုံးခန့်မှန်း class ကို ပြထားပါတယ်။
            </>
          )
        ) : cutStep > 0 ? (
          pick(
            lang,
            <>
              With <strong>x₀ recall zeroed after pass {cutStep}</strong>, CNN predicts <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) and ViT predicts <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%). Delta tags show percentage-point shifts relative to the unmodified baseline.
            </>,
            <>
              <strong>pass {cutStep} ပြီးနောက် x₀ recall ကို 0 လုပ်လိုက်တဲ့အခါ</strong> CNN က <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) နဲ့ ViT က <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%) လို့ ခန့်မှန်းပါတယ်။ Delta တန်ဖိုးတွေက မပြင်ထားတဲ့ baseline နဲ့ ယှဉ်ပြီး ပြောင်းလဲသွားတဲ့ percentage point ပမာဏကို ပြတာပါ။
            </>
          )
        ) : (
          pick(
            lang,
            <>
              At <strong>T = {steps}</strong> and <strong>γ = {gammaScale.toFixed(1)}×</strong>, CNN predicts <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) and ViT predicts <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%). Delta tags show percentage-point changes relative to the unmasked baseline.
            </>,
            <>
              <strong>T = {steps}</strong> နဲ့ <strong>γ = {gammaScale.toFixed(1)}×</strong> မှာ CNN က <strong>{cnnRes.predClass}</strong> ({(cnnRes.top3[0].prob * 100).toFixed(0)}%) နဲ့ ViT က <strong>{vitRes.predClass}</strong> ({(vitRes.top3[0].prob * 100).toFixed(0)}%) လို့ ခန့်မှန်းပါတယ်။ Delta တန်ဖိုးတွေက မဖုံးအုပ်ထားတဲ့ baseline နဲ့ ယှဉ်ပြီး ပြောင်းလဲသွားတဲ့ percentage point ပမာဏကို ပြတာပါ။
            </>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
