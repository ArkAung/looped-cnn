import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Lock, RotateCcw, Unlock } from 'lucide-react';
import { Act1CompareData, Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';
import { EditorialStage, GuidedMissions, LiveTakeaway, MathDrawerTrigger } from './EditorialChrome';
import { PALETTE, divergingRgb } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  internals: Act1InternalsData | null;
  compare: Act1CompareData | null;
}

const GRID = 48;
type InputSource = 'photo' | 'edge' | 'checker' | 'ring' | 'cross';

const PRESET_KERNELS: { id: string; label: string; k: number[][] }[] = [
  {
    id: 'edge',
    label: 'Vertical Edge',
    k: [
      [-0.5, -0.2, 0, 0.2, 0.5],
      [-0.7, -0.3, 0, 0.3, 0.7],
      [-0.9, -0.4, 0, 0.4, 0.9],
      [-0.7, -0.3, 0, 0.3, 0.7],
      [-0.5, -0.2, 0, 0.2, 0.5],
    ],
  },
  {
    id: 'blur',
    label: 'Smooth Blur',
    k: Array.from({ length: 5 }, (_, r) =>
      Array.from({ length: 5 }, (_, c) => Number((0.45 - 0.1 * Math.hypot(r - 2, c - 2)).toFixed(2)))
    ),
  },
  {
    id: 'sharpen',
    label: 'Center Sharpen',
    k: Array.from({ length: 5 }, (_, r) =>
      Array.from({ length: 5 }, (_, c) => {
        if (r === 2 && c === 2) return 1.0;
        const d = Math.abs(r - 2) + Math.abs(c - 2);
        return d === 1 ? -0.2 : d === 2 ? -0.05 : 0;
      })
    ),
  },
];

function buildPatternField(src: Exclude<InputSource, 'photo'>): Float32Array {
  const g = new Float32Array(GRID * GRID);
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) {
      let v = 0;
      if (src === 'edge') v = c < GRID / 2 ? -1 : 1;
      else if (src === 'checker') v = ((Math.floor(r / 6) + Math.floor(c / 6)) % 2 === 0 ? 1 : -1);
      else if (src === 'ring') {
        const d = Math.hypot(r - GRID / 2, c - GRID / 2);
        v = d > 10 && d < 16 ? 1.2 : -0.4;
      } else if (src === 'cross') {
        v = Math.abs(r - GRID / 2) < 4 || Math.abs(c - GRID / 2) < 4 ? 1.2 : -0.4;
      }
      g[r * GRID + c] = v;
    }
  }
  return g;
}

const MiniKernel: React.FC<{ kernel: number[][]; size?: number }> = ({ kernel, size = 32 }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = size * dpr;
    c.height = size * dpr;
    c.style.width = `${size}px`;
    c.style.height = `${size}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = kernel.length;
    const cell = size / n;
    for (let r = 0; r < n; r++) {
      for (let col = 0; col < n; col++) {
        const [rr, gg, bb] = divergingRgb(kernel[r][col]);
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(col * cell, r * cell, cell + 0.3, cell + 0.3);
      }
    }
  }, [kernel, size]);
  return <canvas ref={ref} style={{ display: 'block', margin: '0 auto' }} />;
};

const RgbTile: React.FC<{ rgb: number[][][]; size?: number }> = ({ rgb, size = 30 }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = size * dpr;
    c.height = size * dpr;
    c.style.width = `${size}px`;
    c.style.height = `${size}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const h = rgb.length;
    const w = rgb[0].length;
    const cw = size / w;
    const ch = size / h;
    for (let r = 0; r < h; r++) {
      for (let col = 0; col < w; col++) {
        const [rr, gg, bb] = rgb[r][col];
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(col * cw, r * ch, cw + 0.3, ch + 0.3);
      }
    }
  }, [rgb, size]);
  return <canvas ref={ref} style={{ display: 'block', margin: '0 auto' }} />;
};

export const ConvolutionLoupeLab: React.FC<Props> = ({ internals, compare }) => {
  const { lang, selectedSampleIdx, markExplored } = useExplainer();
  const [mode, setMode] = useState<'loupe' | 'compare'>('loupe');
  const [source, setSource] = useState<InputSource>('photo');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [kernelLabel, setKernelLabel] = useState('Loop Kernel #1');
  const [kernel, setKernel] = useState<number[][]>(() =>
    Array.from({ length: 5 }, (_, r) =>
      Array.from({ length: 5 }, (_, c) => (r === 2 && c === 2 ? 0.6 : -0.15))
    )
  );
  const [loupe, setLoupe] = useState<[number, number]>([24, 24]);
  const [draggingLoupe, setDraggingLoupe] = useState(false);
  const [steps, setSteps] = useState(4);
  const [alpha, setAlpha] = useState(0.49);
  const [gamma, setGamma] = useState(0.16);
  const [lockScale, setLockScale] = useState(true);
  const [activeMission, setActiveMission] = useState<string | undefined>(undefined);
  const [normArch, setNormArch] = useState<'cnn' | 'vit'>('cnn');
  const [normStep, setNormStep] = useState(8);
  const [activePipeStage, setActivePipeStage] = useState<number>(1);
  const [photoGray, setPhotoGray] = useState<Float32Array | null>(null);
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);

  const presetLabel = (id: string, en: string) => {
    if (id === 'edge') return pick(lang, en, 'ဒေါင်လိုက် အနား (Vertical Edge)');
    if (id === 'blur') return pick(lang, en, 'မှုန်ဝါး (Blur)');
    if (id === 'sharpen') return pick(lang, en, 'အနားထက် (Sharpen)');
    return en;
  };

  const sourceLabel = (src: InputSource) => {
    if (src === 'photo') return pick(lang, 'Photo', 'ဓာတ်ပုံ');
    if (src === 'edge') return pick(lang, 'Vertical Edge', 'ဒေါင်လိုက် အနား (Vertical Edge)');
    if (src === 'checker') return pick(lang, 'Checker', 'စစ်တုရင်ကွက်');
    if (src === 'ring') return pick(lang, 'Ring', 'အဝိုင်းကွင်း');
    return pick(lang, 'Cross', 'ကြက်ခြေခတ်');
  };

  const displayKernelLabel = (lbl: string) => {
    if (lbl === 'Custom edited') return pick(lang, lbl, 'ကိုယ်တိုင် ပြင်ထား');
    if (lbl === 'Vertical Edge') return pick(lang, lbl, 'ဒေါင်လိုက် အနား (Vertical Edge)');
    if (lbl === 'Smooth Blur') return pick(lang, lbl, 'မှုန်ဝါး (Blur)');
    if (lbl === 'Center Sharpen') return pick(lang, lbl, 'အနားထက် (Sharpen)');
    return lbl;
  };

  const dwKernels = internals?.filters.cnnLoopDw5x5 ?? [];
  const trainedAlpha = internals?.filters.cnnInjectionBalance?.x0Share ?? 0.49;
  const trainedGamma = internals?.filters.cnnInjectionBalance?.gammaMean ?? 0.16;
  const meta = internals?.microscopeMeta[selectedSampleIdx];

  useEffect(() => {
    const k = dwKernels[selectedIdx];
    if (k) {
      setKernel(k.map((row) => [...row]));
      setKernelLabel(`Loop Kernel #${selectedIdx + 1}`);
    }
  }, [selectedIdx, dwKernels.length]);

  useEffect(() => {
    if (internals?.filters.cnnInjectionBalance) {
      setAlpha(Number(trainedAlpha.toFixed(2)));
      setGamma(Number(trainedGamma.toFixed(2)));
    }
  }, [trainedAlpha, trainedGamma]);

  useEffect(() => {
    if (!meta) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      setImgObj(img);
      const off = document.createElement('canvas');
      off.width = GRID;
      off.height = GRID;
      const ctx = off.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, GRID, GRID);
      const px = ctx.getImageData(0, 0, GRID, GRID).data;
      const g = new Float32Array(GRID * GRID);
      let mean = 0;
      for (let i = 0; i < GRID * GRID; i++) {
        const lum = (0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2]) / 255.0;
        g[i] = lum;
        mean += lum;
      }
      mean /= GRID * GRID;
      let vsum = 0;
      for (let i = 0; i < g.length; i++) vsum += (g[i] - mean) ** 2;
      const std = Math.max(Math.sqrt(vsum / g.length), 1e-4);
      for (let i = 0; i < g.length; i++) g[i] = (g[i] - mean) / std;
      setPhotoGray(g);
    };
    img.src = `${import.meta.env.BASE_URL}${meta.imageUrl}`;
  }, [meta?.imageUrl]);

  const activeField = useMemo(() => {
    if (source === 'photo') return photoGray;
    return buildPatternField(source);
  }, [source, photoGray]);

  // 1-Channel Interactive Loop Simulator (clearly labeled in UI!)
  const { outField, outNormRatio, step1MaxAbs } = useMemo(() => {
    if (!activeField) return { outField: null as Float32Array | null, outNormRatio: 1, step1MaxAbs: 1 };
    const x0 = activeField;
    let h = new Float32Array(x0);
    const kSumAbs = Math.max(kernel.flat().reduce((s, v) => s + Math.abs(v), 0), 1e-3);
    const kNorm = kernel.map((row) => row.map((v) => v / kSumAbs));
    let x0Norm = 0;
    for (let i = 0; i < x0.length; i++) x0Norm += x0[i] * x0[i];
    x0Norm = Math.max(Math.sqrt(x0Norm), 1e-4);
    let s1Max = 1.0;

    for (let t = 0; t < steps; t++) {
      const mixed = new Float32Array(GRID * GRID);
      for (let i = 0; i < mixed.length; i++) mixed[i] = (1 - alpha) * h[i] + alpha * x0[i];
      const delta = new Float32Array(GRID * GRID);
      for (let r = 0; r < GRID; r++) {
        for (let c = 0; c < GRID; c++) {
          let acc = 0;
          for (let dr = -2; dr <= 2; dr++) {
            const rr = Math.min(GRID - 1, Math.max(0, r + dr));
            for (let dc = -2; dc <= 2; dc++) {
              const cc = Math.min(GRID - 1, Math.max(0, c + dc));
              acc += mixed[rr * GRID + cc] * kNorm[dr + 2][dc + 2];
            }
          }
          delta[r * GRID + c] = Math.tanh(acc * 2.2) * 2.5;
        }
      }
      const next = new Float32Array(GRID * GRID);
      for (let i = 0; i < next.length; i++) next[i] = h[i] + gamma * 2.2 * delta[i];
      h = next;
      if (t === 0) {
        let m = 0.001;
        for (let i = 0; i < h.length; i++) m = Math.max(m, Math.abs(h[i]));
        s1Max = m;
      }
    }
    let hNorm = 0;
    for (let i = 0; i < h.length; i++) hNorm += h[i] * h[i];
    return { outField: h, outNormRatio: Math.sqrt(hNorm) / x0Norm, step1MaxAbs: s1Max };
  }, [activeField, kernel, steps, alpha, gamma]);

  const photoRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = photoRef.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 224;
    c.width = S;
    c.height = S;
    ctx.clearRect(0, 0, S, S);
    const cell = S / GRID;
    if (source === 'photo' && imgObj) {
      ctx.drawImage(imgObj, 0, 0, S, S);
    } else if (activeField) {
      for (let r = 0; r < GRID; r++) {
        for (let col = 0; col < GRID; col++) {
          const lum = Math.max(0, Math.min(255, Math.round((activeField[r * GRID + col] * 0.35 + 0.5) * 255)));
          ctx.fillStyle = `rgb(${lum},${lum},${lum})`;
          ctx.fillRect(col * cell, r * cell, cell + 0.3, cell + 0.3);
        }
      }
    }
    const lx = (loupe[1] - 2) * cell;
    const ly = (loupe[0] - 2) * cell;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 3.2;
    ctx.strokeRect(lx, ly, cell * 5, cell * 5);
    ctx.strokeStyle = PALETTE.cnn;
    ctx.lineWidth = 1.8;
    ctx.strokeRect(lx, ly, cell * 5, cell * 5);
  }, [imgObj, activeField, source, loupe, mode]);

  const outRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = outRef.current;
    if (!c || !outField) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 224;
    c.width = S;
    c.height = S;
    let denom = step1MaxAbs;
    if (!lockScale) {
      denom = 0.001;
      for (let i = 0; i < outField.length; i++) denom = Math.max(denom, Math.abs(outField[i]));
    }
    const cell = S / GRID;
    for (let r = 0; r < GRID; r++) {
      for (let col = 0; col < GRID; col++) {
        const v = Math.max(-1, Math.min(1, outField[r * GRID + col] / Math.max(denom, 1e-4)));
        const [rr, gg, bb] = divergingRgb(v);
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(col * cell, r * cell, cell + 0.4, cell + 0.4);
      }
    }
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 1.6;
    ctx.strokeRect((loupe[1] - 2) * cell, (loupe[0] - 2) * cell, cell * 5, cell * 5);
  }, [outField, loupe, mode, lockScale, step1MaxAbs]);

  const patchStats = useMemo(() => {
    if (!activeField) return { vals: Array(25).fill(0), prods: Array(25).fill(0), sum: 0 };
    const vals: number[] = [];
    const prods: number[] = [];
    let sum = 0;
    for (let dr = -2; dr <= 2; dr++) {
      const rr = Math.min(GRID - 1, Math.max(0, loupe[0] + dr));
      for (let dc = -2; dc <= 2; dc++) {
        const cc = Math.min(GRID - 1, Math.max(0, loupe[1] + dc));
        const px = activeField[rr * GRID + cc];
        const w = kernel[dr + 2][dc + 2];
        const p = px * w;
        vals.push(px);
        prods.push(p);
        sum += p;
      }
    }
    return { vals, prods, sum };
  }, [activeField, loupe, kernel]);

  const moveLoupe = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.min(GRID - 3, Math.max(2, Math.floor(((e.clientX - rect.left) / rect.width) * GRID)));
    const row = Math.min(GRID - 3, Math.max(2, Math.floor(((e.clientY - rect.top) / rect.height) * GRID)));
    setLoupe([row, col]);
  };

  const editKernelCell = (r: number, c: number, startY: number, startVal: number) => {
    markExplored('sec-kernel');
    setKernelLabel('Custom edited');
    const onMove = (ev: PointerEvent) => {
      const dy = startY - ev.clientY;
      const nextVal = Math.max(-1, Math.min(1, Number((startVal + dy / 65).toFixed(2))));
      setKernel((prev) => prev.map((row, ri) => (ri === r ? row.map((v, ci) => (ci === c ? nextVal : v)) : row)));
    };
    const onUp = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  };

  const missions = [
    {
      id: 'no-anchor',
      label: pick(lang, 'Zero input recall (α = 0, t = 10)', 'Input recall သုည (α = 0, t = 10)'),
      onClick: () => {
        setMode('loupe');
        setAlpha(0);
        setGamma(0.24);
        setSteps(10);
        setLockScale(true);
        setActiveMission('no-anchor');
      },
    },
    {
      id: 'balanced',
      label: pick(lang, 'Trained α and γ', 'လေ့ကျင့်ထားတဲ့ α နဲ့ γ'),
      onClick: () => {
        setMode('loupe');
        setAlpha(Number(trainedAlpha.toFixed(2)));
        setGamma(Number(trainedGamma.toFixed(2)));
        setSteps(8);
        setLockScale(true);
        setActiveMission('balanced');
      },
    },
    {
      id: 'overdrive',
      label: pick(lang, 'High residual scale (γ = 0.55)', 'Residual scale အမြင့် (γ = 0.55)'),
      onClick: () => {
        setMode('loupe');
        setAlpha(0.25);
        setGamma(0.55);
        setSteps(10);
        setLockScale(true);
        setActiveMission('overdrive');
      },
    },
  ];

  const normKey = normArch === 'cnn' ? 'iso_cnn_looped_1x8' : 'vit_looped';
  const normsArr = internals?.models[normKey]?.substepNorms ?? [];
  const activeNorms = normsArr[Math.min(normStep - 1, Math.max(0, normsArr.length - 1))] ?? {};
  const bal = normArch === 'cnn' ? internals?.filters.cnnInjectionBalance : internals?.filters.vitInjectionBalance;
  const maxNormBar = Math.max(
    activeNorms.hIn ?? 1,
    activeNorms.afterInject ?? 1,
    activeNorms.afterSpatial ?? 1,
    activeNorms.afterMlp ?? 1,
    activeNorms.scaledDelta ?? 1,
    1
  );

  const cnnSubsteps = internals?.models['iso_cnn_looped_1x8']?.substepNorms ?? [];
  const pipeNorms = cnnSubsteps[Math.min(steps - 1, Math.max(0, cnnSubsteps.length - 1))] ?? {};
  const pipeMaxNorm = Math.max(
    pipeNorms.hIn ?? 1,
    pipeNorms.afterInject ?? 1,
    pipeNorms.afterSpatial ?? 1,
    pipeNorms.afterMlp ?? 1,
    pipeNorms.scaledDelta ?? 1,
    1
  );
  const pipeHIn = pipeNorms.hIn;
  const pipeRelStepPct =
    pipeHIn && pipeNorms.scaledDelta !== undefined
      ? ((pipeNorms.scaledDelta / Math.max(pipeHIn, 1e-4)) * 100).toFixed(1)
      : null;

  const pipelineStages = [
    {
      title: pick(lang, '1. Blend [hₜ₋₁, x₀]', '1. [hₜ₋₁, x₀] ပေါင်းစပ်'),
      shape: '(192, 16, 16)',
      normLabel: '‖uₜ‖₂',
      normVal: pipeNorms.afterInject,
      color: PALETTE.recall,
      softBg: PALETTE.recallSoft,
      detail: pick(
        lang,
        `Concatenates hₜ₋₁ (${pipeHIn !== undefined ? `‖hₜ₋₁‖ = ${pipeHIn.toFixed(1)}` : 'n/a'}) with fixed stem x₀ into (384, 16, 16), then projects via 1×1 conv to (192, 16, 16) with mean L2 norm ${pipeNorms.afterInject !== undefined ? pipeNorms.afterInject.toFixed(1) : 'n/a'}. Trained static weight share on x₀ is ${(trainedAlpha * 100).toFixed(1)}% (controlled by Input Recall α below).`,
        `hₜ₋₁ (${pipeHIn !== undefined ? `‖hₜ₋₁‖ = ${pipeHIn.toFixed(1)}` : 'n/a'}) နဲ့ ပုံသေ stem x₀ ကို (384, 16, 16) အဖြစ် တွဲပြီး 1×1 conv နဲ့ (192, 16, 16) သို့ ပြန်ချုံ့ပါတယ် (ပျမ်းမျှ L2 norm ${pipeNorms.afterInject !== undefined ? pipeNorms.afterInject.toFixed(1) : 'n/a'})။ လေ့ကျင့်ထားတဲ့ x₀ အပေါ် Static weight ဝေစုက ${(trainedAlpha * 100).toFixed(1)}% ဖြစ်ပြီး အောက်က Input Recall (α) နဲ့ စမ်းနိုင်ပါတယ်။`
      ),
    },
    {
      title: '2. 5×5 DWConv',
      shape: '(192, 16, 16)',
      normLabel: '‖dw‖₂',
      normVal: pipeNorms.afterSpatial,
      color: PALETTE.cnn,
      softBg: PALETTE.cnnSoft,
      detail: pick(
        lang,
        `Applies one 5×5 depthwise spatial kernel per channel across the 16×16 grid (mean L2 norm ${pipeNorms.afterSpatial !== undefined ? pipeNorms.afterSpatial.toFixed(1) : 'n/a'} at pass t = ${steps}). The 1-channel patch × kernel simulator below isolates this spatial filter.`,
        `16×16 grid ပေါ်မှာ channel တစ်ခုချင်းစီကို 5×5 depthwise spatial kernel တစ်ခုစီ သုံးပါတယ် (pass t = ${steps} မှာ ပျမ်းမျှ L2 norm ${pipeNorms.afterSpatial !== undefined ? pipeNorms.afterSpatial.toFixed(1) : 'n/a'})။ အောက်က 1-channel patch × kernel စမ်းသပ်စက်က ဒီ filter အပိုင်းကိုပဲ သီးသန့် ခွဲပြထားပါတယ်။`
      ),
    },
    {
      title: '3. Channel MLP',
      shape: '(192, 16, 16)',
      normLabel: '‖mlp‖₂',
      normVal: pipeNorms.afterMlp,
      color: PALETTE.ochre,
      softBg: PALETTE.ochreSoft,
      detail: pick(
        lang,
        `Runs LayerNorm and a pointwise 192 → 768 → 192 GELU MLP at every spatial cell (mean L2 norm ${pipeNorms.afterMlp !== undefined ? pipeNorms.afterMlp.toFixed(1) : 'n/a'}). Channels mix at each coordinate independently while spatial shape stays (192, 16, 16).`,
        `spatial အကွက်တိုင်းမှာ LayerNorm နဲ့ pointwise 192 → 768 → 192 GELU MLP ကို run ပါတယ် (ပျမ်းမျှ L2 norm ${pipeNorms.afterMlp !== undefined ? pipeNorms.afterMlp.toFixed(1) : 'n/a'})။ shape က (192, 16, 16) အတိုင်းပဲ ကျန်ပြီး နေရာတစ်ခုချင်းစီမှာ channel တွေ ရောစပ်ပေးပါတယ်။`
      ),
    },
    {
      title: '4. hₜ₋₁ + γ⊙Δ',
      shape: '(192, 16, 16)',
      normLabel: '‖γ⊙Δ‖₂',
      normVal: pipeNorms.scaledDelta,
      color: PALETTE.vit,
      softBg: PALETTE.vitSoft,
      detail: pick(
        lang,
        `Multiplies the MLP update by learned LayerScale gain γ ≈ ${trainedGamma.toFixed(2)} (mean L2 norm ${pipeNorms.scaledDelta !== undefined ? pipeNorms.scaledDelta.toFixed(1) : 'n/a'}${pipeRelStepPct ? `, ${pipeRelStepPct}% of incoming ‖hₜ₋₁‖` : ''}) and adds it back to hₜ₋₁ (modeled by Residual Scale γ below).`,
        `MLP update ကို သင်ယူထားတဲ့ LayerScale gain γ ≈ ${trainedGamma.toFixed(2)} နဲ့ မြှောက်ပြီး (ပျမ်းမျှ L2 norm ${pipeNorms.scaledDelta !== undefined ? pipeNorms.scaledDelta.toFixed(1) : 'n/a'}${pipeRelStepPct ? `၊ ဝင်လာတဲ့ ‖hₜ₋₁‖ ရဲ့ ${pipeRelStepPct}%` : ''}) hₜ₋₁ ဆီ ပြန်ပေါင်းပါတယ် (အောက်က Residual Scale γ နဲ့ စမ်းနိုင်ပါတယ်)။`
      ),
    },
  ];
  const selectedPipeStage = pipelineStages[activePipeStage] ?? pipelineStages[0];

  if (!internals) {
    return (
      <EditorialStage label="Figure 3" title={pick(lang, 'Iterating a 5×5 Depthwise Filter', '5×5 Depthwise Filter ကို ထပ်ခါထပ်ခါ သုံးခြင်း')}>
        <div style={{ color: PALETTE.inkMuted, fontSize: 13 }}>
          {pick(lang, 'Loading filter banks...', 'Filter တွေ တင်နေပါတယ်...')}
        </div>
      </EditorialStage>
    );
  }

  return (
    <EditorialStage
      id="fig-anatomy"
      label="Figure 3"
      title={pick(lang, 'Iterating a 5×5 Depthwise Filter', '5×5 Depthwise Filter ကို ထပ်ခါထပ်ခါ သုံးခြင်း')}
      controls={
        <div className="seg-group" role="tablist">
          <button type="button" className={`seg-btn ${mode === 'loupe' ? 'active' : ''}`} onClick={() => setMode('loupe')}>
            {pick(lang, 'Patch × Kernel Simulator', 'Patch × Kernel စမ်းသပ်စက်')}
          </button>
          <button type="button" className={`seg-btn ${mode === 'compare' ? 'active' : ''}`} onClick={() => setMode('compare')}>
            {pick(lang, 'Deep vs. Looped & Substep Norms', 'Deep vs. Looped နဲ့ Substep Norm တွေ')}
          </button>
        </div>
      }
      caption={
        <>
          {pick(
            lang,
            <>
              The 36 depthwise kernels and all substep norms come from the trained PyTorch checkpoints (Tesla T4). The right canvas runs a <strong>1-channel grayscale simulator</strong> with bounded <code>tanh</code> updates to isolate the effects of input recall <code>α</code> and residual scale <code>γ</code>; full 192-channel ONNX inference is available in Section 05.
            </>,
            <>
              ဒီ depthwise kernel 36 ခုနဲ့ substep norm အားလုံးက Tesla T4 ပေါ်မှာ လေ့ကျင့်ထားတဲ့ PyTorch checkpoint တွေကနေ တိုက်ရိုက် ယူထားတာပါ။ ညာဘက် canvas ကတော့ input recall <code>α</code> နဲ့ residual scale <code>γ</code> တို့ရဲ့ သက်ရောက်မှုကို သီးသန့် မြင်နိုင်ဖို့ <code>tanh</code> ကန့်သတ်ထားတဲ့ <strong>1-channel grayscale စမ်းသပ်စက်</strong> ဖြစ်ပါတယ်။ 192-channel ONNX inference အပြည့်အစုံကို အခန်း 05 မှာ စမ်းနိုင်ပါတယ်။
            </>
          )}
          <br />
          <MathDrawerTrigger
            label={pick(lang, 'Show block update equations', 'Block ပြောင်းလဲမှု ညီမျှခြင်းတွေ ကြည့်ရန်')}
            title={pick(lang, 'Shared Block Dataflow', 'မျှဝေသုံး Block Dataflow')}
          >
            <p>
              {pick(
                lang,
                <>Both looped architectures inject stem features <Tex tex="x_0" /> and scale residual updates with LayerScale <Tex tex="\gamma" />:</>,
                <>Looped architecture နှစ်ခုလုံးက stem feature <Tex tex="x_0" /> ကို ပြန်ထည့်ပေးပြီး residual update ကို LayerScale <Tex tex="\gamma" /> နဲ့ ချိန်ညှိပါတယ်:</>
              )}
            </p>
            <Tex display tex="u_t = W_{\text{inj}}[h_{t-1};\, x_0], \qquad h_t = h_{t-1} + \gamma \odot \text{MLP}(\text{LN}(\text{Spatial}(u_t)))" />
            <p>
              {pick(
                lang,
                <>Without normalizing <Tex tex="h_{t-1}" /> inside <Tex tex="[h_{t-1};\, x_0]" />, growth in <Tex tex="\|h_t\|_2" /> relative to fixed <Tex tex="\|x_0\|_2" /> causes the effective share of <Tex tex="x_0" /> to decay as <Tex tex="1/t" />.</>,
                <><Tex tex="[h_{t-1};\, x_0]" /> အတွင်းမှာ <Tex tex="h_{t-1}" /> ကို normalize မလုပ်ထားရင် ပုံသေ <Tex tex="\|x_0\|_2" /> နဲ့ ယှဉ်တဲ့အခါ <Tex tex="\|h_t\|_2" /> ကြီးလာတာနဲ့အမျှ <Tex tex="x_0" /> ရဲ့ လက်တွေ့ ဝေစုက <Tex tex="1/t" /> အတိုင်း လျော့ကျသွားပါတယ်။</>
              )}
            </p>
          </MathDrawerTrigger>
        </>
      }
    >
      <GuidedMissions missions={missions} activeId={activeMission} sectionId="sec-kernel" />

      {mode === 'loupe' ? (
        <div>
          {/* Always-visible 4-Stage ConvNeXt Block Pipeline Strip */}
          <div
            style={{
              paddingBottom: 14,
              marginBottom: 16,
              borderBottom: `1px solid ${PALETTE.border}`,
            }}
          >
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                justifyContent: 'space-between',
                alignItems: 'baseline',
                gap: '4px 12px',
                marginBottom: 8,
              }}
            >
              <span style={{ fontSize: 12, fontWeight: 600, color: PALETTE.ink }}>
                {pick(lang, '4-Stage ConvNeXt Block Pipeline · Tensor ', 'အဆင့် 4 ဆင့်ပါ ConvNeXt Block Pipeline · Tensor ')}
                <code style={{ fontSize: 11 }}>(192, 16, 16)</code>
              </span>
              <span
                className="tabular"
                style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, color: PALETTE.inkMuted }}
              >
                {pick(
                  lang,
                  `Measured checkpoint norms at pass t = ${steps}${pipeHIn !== undefined ? ` (incoming ‖hₜ₋₁‖ = ${pipeHIn.toFixed(1)})` : ''}`,
                  `pass t = ${steps} မှာ တိုင်းတာထားတဲ့ checkpoint norm တွေ${pipeHIn !== undefined ? ` (ဝင်လာတဲ့ ‖hₜ₋₁‖ = ${pipeHIn.toFixed(1)})` : ''}`
                )}
              </span>
            </div>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
                gap: 8,
                marginBottom: 8,
              }}
            >
              {pipelineStages.map((st, idx) => {
                const isSel = activePipeStage === idx;
                const pct = st.normVal !== undefined ? Math.min(100, (st.normVal / pipeMaxNorm) * 100) : 0;
                return (
                  <button
                    key={st.title}
                    type="button"
                    aria-pressed={isSel}
                    onClick={() => {
                      markExplored('sec-kernel');
                      setActivePipeStage(idx);
                    }}
                    style={{
                      textAlign: 'left',
                      padding: '8px 10px',
                      borderRadius: 6,
                      border: `1.5px solid ${isSel ? st.color : PALETTE.border}`,
                      background: isSel ? st.softBg : PALETTE.surface,
                      cursor: 'pointer',
                      transition: 'border-color 0.12s, background 0.12s',
                    }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: 4,
                        fontSize: 11.6,
                        fontWeight: 600,
                        color: isSel ? st.color : PALETTE.ink,
                      }}
                    >
                      <span>{st.title}</span>
                      {idx < 3 && (
                        <span style={{ color: PALETTE.inkMuted, fontWeight: 400 }} aria-hidden="true">
                          →
                        </span>
                      )}
                    </div>
                    <div
                      className="tabular"
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'baseline',
                        marginTop: 4,
                        fontFamily: 'var(--font-mono)',
                        fontSize: 10.2,
                        color: PALETTE.inkMuted,
                      }}
                    >
                      <span>{st.shape}</span>
                      <strong style={{ color: isSel ? st.color : PALETTE.ink }}>
                        {st.normLabel} = {st.normVal !== undefined ? st.normVal.toFixed(1) : 'n/a'}
                      </strong>
                    </div>
                    <div
                      style={{
                        height: 4,
                        width: '100%',
                        background: PALETTE.surfaceDeep,
                        borderRadius: 999,
                        overflow: 'hidden',
                        marginTop: 6,
                      }}
                    >
                      <div
                        style={{
                          height: '100%',
                          width: `${pct.toFixed(1)}%`,
                          background: st.color,
                          borderRadius: 999,
                          transition: 'width 0.2s ease',
                        }}
                      />
                    </div>
                  </button>
                );
              })}
            </div>

            <div
              style={{
                borderLeft: `3px solid ${selectedPipeStage.color}`,
                background: PALETTE.paperTop,
                borderRadius: '0 5px 5px 0',
                padding: '7px 11px',
                fontSize: 12,
                lineHeight: 1.5,
                color: PALETTE.inkSecondary,
              }}
            >
              <strong style={{ color: PALETTE.ink }}>{selectedPipeStage.title}:</strong> {selectedPipeStage.detail}
            </div>
          </div>

          {/* Source Switcher + Kernel Presets */}
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 14 }}>
            <div style={{ display: 'flex', gap: 5, alignItems: 'center', flexWrap: 'wrap' }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
                {pick(lang, 'Input:', 'အဝင်ပုံ:')}
              </span>
              {(['photo', 'edge', 'checker', 'ring', 'cross'] as InputSource[]).map((id) => (
                <button
                  key={id}
                  type="button"
                  className={`chip-btn ${source === id ? 'active' : ''}`}
                  style={{ padding: '3px 8px', fontSize: 11.2 }}
                  onClick={() => {
                    markExplored('sec-kernel');
                    setSource(id);
                  }}
                >
                  {sourceLabel(id)}
                </button>
              ))}
            </div>

            <div style={{ display: 'flex', gap: 5, alignItems: 'center', flexWrap: 'wrap' }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>Preset:</span>
              {PRESET_KERNELS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className="chip-btn"
                  style={{ padding: '3px 8px', fontSize: 11 }}
                  onClick={() => {
                    markExplored('sec-kernel');
                    setKernel(p.k.map((r) => [...r]));
                    setKernelLabel(p.label);
                  }}
                >
                  {presetLabel(p.id, p.label)}
                </button>
              ))}
              <button
                type="button"
                className="chip-btn"
                style={{ padding: '3px 8px', fontSize: 11 }}
                onClick={() => {
                  const k = dwKernels[selectedIdx];
                  if (k) {
                    setKernel(k.map((r) => [...r]));
                    setKernelLabel(`Loop Kernel #${selectedIdx + 1}`);
                  }
                }}
              >
                <RotateCcw size={10} /> {pick(lang, 'Reset', 'ပြန်ထားပါ')}
              </button>
            </div>
          </div>

          {/* Main 2-column Input Loupe & Output Simulator */}
          <div className="grid-2" style={{ alignItems: 'start', marginBottom: 16 }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                <span>
                  {pick(lang, 'Input', 'အဝင်ပုံ')} ({source === 'photo' ? meta?.trueClass ?? pick(lang, 'photo', 'ဓာတ်ပုံ') : sourceLabel(source)})
                </span>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, fontWeight: 400 }}>
                  5×5 loupe · ({loupe[0]}, {loupe[1]})
                </span>
              </div>
              <canvas
                ref={photoRef}
                onPointerDown={(e) => {
                  markExplored('sec-kernel');
                  setDraggingLoupe(true);
                  e.currentTarget.setPointerCapture(e.pointerId);
                  moveLoupe(e);
                }}
                onPointerMove={(e) => {
                  if (draggingLoupe) moveLoupe(e);
                }}
                onPointerUp={() => setDraggingLoupe(false)}
                onPointerCancel={() => setDraggingLoupe(false)}
                style={{ width: '100%', maxWidth: 260, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, cursor: 'grab', touchAction: 'none' }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12, fontWeight: 600, marginBottom: 6, gap: 6, flexWrap: 'wrap' }}>
                <span>{pick(lang, `1-Channel Loop Output (t = ${steps})`, `1-Channel Loop အထွက် (t = ${steps})`)}</span>
                <button
                  type="button"
                  className={`chip-btn ${lockScale ? 'recall-active' : ''}`}
                  style={{ padding: '2px 7px', fontSize: 10.4 }}
                  onClick={() => setLockScale((v) => !v)}
                  title={pick(
                    lang,
                    'Lock color brightness to pass 1 so norm growth and fading stay visible',
                    'norm တက်တာနဲ့ မှိန်သွားတာကို မြင်သာဖို့ အရောင်အလင်းကို pass 1 scale မှာ ကန့်သတ်ထားပါ'
                  )}
                >
                  {lockScale ? <Lock size={10} /> : <Unlock size={10} />}
                  {lockScale ? pick(lang, 'Scale Locked to t=1', 't=1 scale အသေ') : 'Auto-scale'}
                </button>
              </div>
              <canvas
                ref={outRef}
                onPointerDown={(e) => {
                  markExplored('sec-kernel');
                  setDraggingLoupe(true);
                  e.currentTarget.setPointerCapture(e.pointerId);
                  moveLoupe(e);
                }}
                onPointerMove={(e) => {
                  if (draggingLoupe) moveLoupe(e);
                }}
                onPointerUp={() => setDraggingLoupe(false)}
                onPointerCancel={() => setDraggingLoupe(false)}
                style={{ width: '100%', maxWidth: 260, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, cursor: 'crosshair', touchAction: 'none' }}
              />
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, color: outNormRatio > 2.5 ? PALETTE.danger : PALETTE.inkMuted, marginTop: 5, fontVariantNumeric: 'tabular-nums' }}>
                {pick(lang, 'norm ratio', 'norm အချိုး')} ‖h‖ / ‖x₀‖ = <strong>{outNormRatio.toFixed(2)}×</strong>
                {outNormRatio > 2.5 && pick(lang, ' (diverging)', ' (အဆမတန် တက်နေ)')}
              </div>
            </div>
          </div>

          {/* Visual Multiplication Bridge: Patch x Kernel = Product -> Sum */}
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 14,
              padding: '14px 16px',
              background: PALETTE.paperTop,
              border: `1px solid ${PALETTE.border}`,
              borderRadius: 8,
              marginBottom: 16,
            }}
          >
            <div>
              <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4, textAlign: 'center' }}>5×5 Patch</div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 28px)', gap: 1.5 }}>
                {patchStats.vals.map((val, i) => {
                  const lum = Math.max(0, Math.min(255, Math.round((val * 0.35 + 0.5) * 255)));
                  return (
                    <div
                      key={i}
                      style={{
                        height: 28,
                        background: `rgb(${lum},${lum},${lum})`,
                        color: lum > 135 ? PALETTE.ink : '#fff',
                        fontFamily: 'var(--font-mono)',
                        fontSize: 8.6,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        borderRadius: 2,
                      }}
                    >
                      {val.toFixed(1)}
                    </div>
                  );
                })}
              </div>
            </div>

            <span style={{ fontSize: 20, fontWeight: 700, color: PALETTE.inkMuted }}>×</span>

            <div>
              <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4, textAlign: 'center' }}>
                {displayKernelLabel(kernelLabel)}{' '}
                <span style={{ fontWeight: 400, color: PALETTE.inkMuted }}>
                  {pick(lang, '(drag cell)', '(အကွက်ကို ဆွဲပြောင်းပါ)')}
                </span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 34px)', gap: 2, userSelect: 'none' }}>
                {kernel.flatMap((row, r) =>
                  row.map((val, c) => (
                    <div
                      key={`${r}-${c}`}
                      onPointerDown={(e) => {
                        e.preventDefault();
                        editKernelCell(r, c, e.clientY, val);
                      }}
                      title={pick(lang, 'Drag vertically to change this weight', 'ဒီ weight တန်ဖိုး ပြောင်းဖို့ အပေါ်အောက် ဆွဲပါ')}
                      style={{
                        height: 30,
                        background: `rgb(${divergingRgb(val).join(',')})`,
                        color: Math.abs(val) > 0.52 ? '#fff' : PALETTE.ink,
                        border: '1px solid rgba(21,24,33,0.12)',
                        borderRadius: 3,
                        fontFamily: 'var(--font-mono)',
                        fontSize: 9.2,
                        fontVariantNumeric: 'tabular-nums',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        cursor: 'ns-resize',
                        touchAction: 'none',
                      }}
                    >
                      {val >= 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
                    </div>
                  ))
                )}
              </div>
            </div>

            <span style={{ fontSize: 20, fontWeight: 700, color: PALETTE.inkMuted }}>=</span>

            <div>
              <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4, textAlign: 'center' }}>
                {pick(lang, 'Products', 'မြှောက်လဒ်တွေ')}
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 28px)', gap: 1.5 }}>
                {patchStats.prods.map((p, i) => (
                  <div
                    key={i}
                    style={{
                      height: 28,
                      background: `rgb(${divergingRgb(Math.max(-1, Math.min(1, p * 0.8))).join(',')})`,
                      color: Math.abs(p * 0.8) > 0.55 ? '#fff' : PALETTE.ink,
                      fontFamily: 'var(--font-mono)',
                      fontSize: 8.2,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      borderRadius: 2,
                    }}
                  >
                    {p >= 0 ? `+${p.toFixed(1)}` : p.toFixed(1)}
                  </div>
                ))}
              </div>
            </div>

            <div style={{ textAlign: 'center', minWidth: 96 }}>
              <div style={{ fontSize: 10.2, fontFamily: 'var(--font-mono)', color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
                {pick(lang, 'Raw 1-pass sum', '1-pass စုစုပေါင်း')}
              </div>
              <div
                className="tabular"
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: 22,
                  fontWeight: 700,
                  color: patchStats.sum >= 0 ? PALETTE.vit : PALETTE.cnn,
                  marginTop: 2,
                }}
              >
                {patchStats.sum >= 0 ? '+' : ''}
                {patchStats.sum.toFixed(2)}
              </div>
              <div style={{ fontSize: 10.2, color: PALETTE.inkMuted }}>
                {patchStats.sum > 0.6
                  ? pick(lang, 'positive response', 'အပေါင်း တုံ့ပြန်မှု')
                  : patchStats.sum < -0.6
                    ? pick(lang, 'negative response', 'အနုတ် တုံ့ပြန်မှု')
                    : pick(lang, 'near-zero sum', 'သုညနီးပါး')}
              </div>
            </div>
          </div>

          {/* Loop Simulator Parameters */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16, padding: '12px 0', borderTop: `1px solid ${PALETTE.border}`, borderBottom: `1px solid ${PALETTE.border}`, marginBottom: 14 }}>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span>{pick(lang, 'Loops', 'Loop အကြိမ်')} <strong>t = {steps}</strong></span>
              <input type="range" min={1} max={12} value={steps} onChange={(e) => { markExplored('sec-kernel'); setSteps(Number(e.target.value)); }} style={{ width: 118 }} />
            </label>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span style={{ color: PALETTE.recall }}>Input Recall (α) = <strong>{alpha.toFixed(2)}</strong></span>
              <input type="range" min={0} max={1} step={0.01} value={alpha} onChange={(e) => { markExplored('sec-kernel'); setAlpha(Number(e.target.value)); }} style={{ width: 118, accentColor: PALETTE.recall }} />
            </label>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span style={{ color: PALETTE.vit }}>Residual Scale (γ) = <strong>{gamma.toFixed(2)}</strong></span>
              <input type="range" min={0.02} max={0.6} step={0.01} value={gamma} onChange={(e) => { markExplored('sec-kernel'); setGamma(Number(e.target.value)); }} style={{ width: 118, accentColor: PALETTE.vit }} />
            </label>
          </div>

          {/* 36 Trained 5x5 Kernels Picker */}
          <div style={{ fontSize: 11.6, fontWeight: 600, marginBottom: 6 }}>
            {pick(
              lang,
              'Trained 5×5 Depthwise Kernels (36 channels, click to load)',
              'လေ့ကျင့်ထားတဲ့ 5×5 Depthwise Kernel တွေ (channel 36 ခု၊ နှိပ်ပြီး ရွေးပါ)'
            )}
          </div>
          <div className="filter-gallery">
            {dwKernels.map((k, idx) => (
              <button
                key={idx}
                type="button"
                className={`filter-tile ${idx === selectedIdx && kernelLabel.startsWith('Loop Kernel') ? 'selected' : ''}`}
                onClick={() => {
                  markExplored('sec-kernel');
                  setSelectedIdx(idx);
                }}
                title={pick(lang, `Load kernel #${idx + 1}`, `kernel #${idx + 1} ကို ရွေးပါ`)}
              >
                <MiniKernel kernel={k} size={32} />
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div>
          {/* Live Working Substep Norms with Proportional Horizontal Bars */}
          <div className="ctrl-row" style={{ justifyContent: 'space-between', marginBottom: 14 }}>
            <div className="seg-group">
              <button type="button" className={`seg-btn ${normArch === 'cnn' ? 'active' : ''}`} onClick={() => setNormArch('cnn')}>
                Looped ConvNeXt CNN
              </button>
              <button type="button" className={`seg-btn vit ${normArch === 'vit' ? 'active' : ''}`} onClick={() => setNormArch('vit')}>
                Looped ViT
              </button>
            </div>
            <div className="slider-wrap">
              <span>Pass <strong>t = {normStep}</strong>/16{normStep > internals.trainSteps ? pick(lang, ' (extrapolated)', ' (extrapolation)') : ''}</span>
              <input type="range" min={1} max={16} value={normStep} onChange={(e) => { markExplored('sec-kernel'); setNormStep(Number(e.target.value)); }} style={{ width: 170 }} />
            </div>
          </div>

          <div className="anatomy-bars">
            {[
              { label: pick(lang, '1. Incoming state hₜ₋₁', '1. ဝင်လာတဲ့ state hₜ₋₁'), val: activeNorms.hIn, color: normArch === 'cnn' ? PALETTE.cnn : PALETTE.vit },
              { label: pick(lang, '2. After x₀ injection', '2. x₀ ပြန်ထည့်ပြီးနောက်'), val: activeNorms.afterInject, color: PALETTE.recall },
              {
                label: normArch === 'cnn'
                  ? pick(lang, '3. After 5×5 DWConv', '3. 5×5 DWConv ပြီးနောက်')
                  : pick(lang, '3. After Self-Attention', '3. Self-Attention ပြီးနောက်'),
                val: activeNorms.afterSpatial,
                color: PALETTE.deep,
              },
              { label: pick(lang, '4. After Channel MLP', '4. Channel MLP ပြီးနောက်'), val: activeNorms.afterMlp, color: PALETTE.ochre },
              { label: pick(lang, '5. Scaled update γ ⊙ Δₜ', '5. ချိန်ညှိထားတဲ့ update γ ⊙ Δₜ'), val: activeNorms.scaledDelta, color: PALETTE.vit },
            ].map((row) => (
              <div key={row.label} className="anatomy-bar-row">
                <span style={{ fontWeight: 500, color: PALETTE.inkSecondary }}>{row.label}</span>
                <div className="anatomy-bar-track">
                  <div
                    className="anatomy-bar-fill"
                    style={{
                      width: `${Math.min(100, ((row.val ?? 0) / maxNormBar) * 100)}%`,
                      background: row.color,
                    }}
                  />
                </div>
                <span className="tabular" style={{ fontFamily: 'var(--font-mono)', fontSize: 11.4, fontWeight: 600, textAlign: 'right' }}>
                  {row.val !== undefined ? row.val.toFixed(1) : 'n/a'}
                </span>
              </div>
            ))}
          </div>

          {bal && (
            <div style={{ marginBottom: 20 }}>
              <div style={{ height: 8, display: 'flex', borderRadius: 4, overflow: 'hidden', border: `1px solid ${PALETTE.borderStrong}` }}>
                <div style={{ width: `${bal.hShare * 100}%`, background: normArch === 'cnn' ? PALETTE.cnn : PALETTE.vit }} />
                <div style={{ width: `${bal.x0Share * 100}%`, background: PALETTE.recall }} />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 10.6, color: PALETTE.inkMuted, marginTop: 4 }}>
                <span>{pick(lang, 'Static weight share on state hₜ₋₁:', 'hₜ₋₁ state အပေါ် static weight ဝေစု:')} {(bal.hShare * 100).toFixed(1)}%</span>
                <span>{pick(lang, 'Static weight share on input x₀:', 'x₀ input အပေါ် static weight ဝေစု:')} {(bal.x0Share * 100).toFixed(1)}%</span>
              </div>
            </div>
          )}

          {/* Deep L1/L4/L8 (clickable) vs RGB Stem Filters */}
          <div className="grid-2" style={{ alignItems: 'start' }}>
            <div>
              <div style={{ fontSize: 12.2, fontWeight: 600, marginBottom: 6 }}>
                {pick(lang, 'Standard 8-Layer CNN Kernels (click to load)', 'သာမန် 8-Layer CNN Kernel တွေ (နှိပ်ပြီး ရွေးပါ)')}
              </div>
              {compare?.deepLayers?.filtersByLayer ? (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10 }}>
                  {Object.entries(compare.deepLayers.filtersByLayer).map(([layer, ks]) => (
                    <div key={layer}>
                      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.deep, marginBottom: 4 }}>
                        {pick(lang, `Layer ${layer} of 8`, `Layer ${layer} / 8`)}
                      </div>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 3 }}>
                        {ks.slice(0, 9).map((k, i) => (
                          <button
                            key={i}
                            type="button"
                            className="filter-tile"
                            title={pick(lang, `Load Layer ${layer} kernel #${i + 1}`, `Layer ${layer} kernel #${i + 1} ကို ရွေးပါ`)}
                            onClick={() => {
                              markExplored('sec-kernel');
                              setKernel(k.map((r) => [...r]));
                              setKernelLabel(`Deep L${layer} #${i + 1}`);
                              setMode('loupe');
                            }}
                          >
                            <MiniKernel kernel={k} size={26} />
                          </button>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 12, color: PALETTE.inkMuted, padding: '12px 0' }}>
                  {pick(
                    lang,
                    <>Deep 8-layer filter banks were not loaded from <code>act1_compare.json</code>.</>,
                    <><code>act1_compare.json</code> ကနေ 8-layer filter bank တွေကို မတင်နိုင်ပါ။</>
                  )}
                </div>
              )}
            </div>

            <div className="panel-rule-left">
              <div style={{ fontSize: 12.2, fontWeight: 600, marginBottom: 6 }}>
                {normArch === 'cnn'
                  ? pick(lang, 'RGB Stem Filters (3×3)', 'RGB Stem Filter တွေ (3×3)')
                  : pick(lang, 'ViT 8×8 RGB Patch Embedding Filters', 'ViT 8×8 RGB Patch Embedding Filter တွေ')}
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(8, 1fr)', gap: 4 }}>
                {(normArch === 'cnn' ? internals.filters.cnnStemRgb ?? [] : internals.filters.vitPatchRgb ?? []).slice(0, 24).map((rgb, i) => (
                  <div key={i} style={{ border: `1px solid ${PALETTE.border}`, borderRadius: 3, padding: 1, background: '#fff' }}>
                    <RgbTile rgb={rgb} size={28} />
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      <LiveTakeaway tone={outNormRatio > 2.5 ? 'danger' : alpha < 0.08 ? 'ochre' : 'viridian'}>
        {mode === 'compare' ? (
          pick(
            lang,
            <>
              At pass <strong>t = {normStep}</strong>, the scaled residual update <strong>γ ⊙ Δₜ</strong> (bar 5) is a small fraction of the incoming state norm <strong>hₜ₋₁</strong> (bar 1), while the <code>x₀</code> injection branch supplies fixed stem features on every iteration.
            </>,
            <>
              Pass <strong>t = {normStep}</strong> မှာ ချိန်ညှိထားတဲ့ residual update <strong>γ ⊙ Δₜ</strong> (ဘား 5) ဟာ ဝင်လာတဲ့ state norm <strong>hₜ₋₁</strong> (ဘား 1) ရဲ့ အစိတ်အပိုင်း နည်းနည်းလေးပဲ ရှိပါတယ်။ တစ်ချိန်တည်းမှာ <code>x₀</code> injection လမ်းကြောင်းက pass တိုင်း ပုံသေ stem feature တွေကို ပြန်ထည့်ပေးနေပါတယ်။
            </>
          )
        ) : outNormRatio > 2.5 ? (
          pick(
            lang,
            <>
              The state norm ratio reached <strong>{outNormRatio.toFixed(1)}×</strong> relative to <code>x₀</code>. With the color scale locked to pass 1, a high residual scale (<strong>γ = {gamma.toFixed(2)}</strong>) saturates the output grid; the trained checkpoint uses <strong>γ ≈ {trainedGamma.toFixed(2)}</strong>.
            </>,
            <>
              State norm အချိုးက <code>x₀</code> နဲ့ ယှဉ်ရင် <strong>{outNormRatio.toFixed(1)}×</strong> အထိ ရောက်သွားပါပြီ။ အရောင် scale ကို pass 1 မှာ ကန့်သတ်ထားတဲ့အခါ residual scale မြင့်တာကြောင့် (<strong>γ = {gamma.toFixed(2)}</strong>) အထွက် grid တန်ဖိုးတွေ ပြည့်လျှံကုန်ပါတယ်။ လေ့ကျင့်ထားတဲ့ checkpoint မှာတော့ <strong>γ ≈ {trainedGamma.toFixed(2)}</strong> ပဲ သုံးထားပါတယ်။
            </>
          )
        ) : alpha < 0.08 ? (
          pick(
            lang,
            <>
              At <strong>Input Recall α = {alpha.toFixed(2)}</strong>, each pass operates mainly on the previous state <code>hₜ₋₁</code>, so spatial edges blur or drift across iterations. Raising <code>α</code> toward the trained share (<strong>{trainedAlpha.toFixed(2)}</strong>) preserves contours from <code>x₀</code>.
            </>,
            <>
              <strong>Input Recall α = {alpha.toFixed(2)}</strong> ဖြစ်နေချိန်မှာ pass တိုင်းက အရင် state <code>hₜ₋₁</code> အပေါ်မှာပဲ အဓိက တွက်တာကြောင့် အနားမျဉ်းတွေ မှုန်ဝါးလာတာ ဒါမှမဟုတ် ပုံပျက်သွားတာ တွေ့ရပါတယ်။ <code>α</code> ကို လေ့ကျင့်ထားတဲ့ ဝေစု (<strong>{trainedAlpha.toFixed(2)}</strong>) နား ပြန်မြှင့်ပေးရင် <code>x₀</code> က ပုံသဏ္ဌာန်တွေကို ထိန်းထားနိုင်ပါတယ်။
            </>
          )
        ) : (
          pick(
            lang,
            <>
              At loupe position <strong>({loupe[0]}, {loupe[1]})</strong>, the 5×5 dot product sums to <strong>{patchStats.sum >= 0 ? '+' : ''}{patchStats.sum.toFixed(2)}</strong>. Under zero-mean kernels such as <strong>Vertical Edge</strong>, positive and negative products cancel on uniform regions and add constructively across boundaries.
            </>,
            <>
              Loupe နေရာ <strong>({loupe[0]}, {loupe[1]})</strong> မှာ 5×5 dot product စုစုပေါင်းက <strong>{patchStats.sum >= 0 ? '+' : ''}{patchStats.sum.toFixed(2)}</strong> ရပါတယ်။ <strong>ဒေါင်လိုက် အနား (Vertical Edge)</strong> လို ပျမ်းမျှ သုညရှိတဲ့ kernel တွေသုံးတဲ့အခါ ညီညာတဲ့ အရောင်ပြင်မှာ အပေါင်းနဲ့ အနုတ်တွေ ချေဖျက်သွားပြီး အနားမျဉ်းတွေမှာတော့ ပေါင်းစည်း အားကောင်းလာပါတယ်။
            </>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
