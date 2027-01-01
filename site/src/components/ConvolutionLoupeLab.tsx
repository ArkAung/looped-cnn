import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Lock, RotateCcw, Unlock } from 'lucide-react';
import { Act1CompareData, Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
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
  const { selectedSampleIdx, markExplored } = useExplainer();
  const [mode, setMode] = useState<'loupe' | 'compare'>('loupe');
  const [source, setSource] = useState<InputSource>('photo');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [kernelLabel, setKernelLabel] = useState('Trained Loop #1');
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
  const [photoGray, setPhotoGray] = useState<Float32Array | null>(null);
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);

  const dwKernels = internals?.filters.cnnLoopDw5x5 ?? [];
  const trainedAlpha = internals?.filters.cnnInjectionBalance?.x0Share ?? 0.49;
  const trainedGamma = internals?.filters.cnnInjectionBalance?.gammaMean ?? 0.16;
  const meta = internals?.microscopeMeta[selectedSampleIdx];

  useEffect(() => {
    const k = dwKernels[selectedIdx];
    if (k) {
      setKernel(k.map((row) => [...row]));
      setKernelLabel(`Trained Loop #${selectedIdx + 1}`);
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
      label: 'Cut photo anchor (α = 0, t = 10)',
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
      label: 'Restore trained balance',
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
      label: 'Overdrive edit strength (γ = 0.55)',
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

  if (!internals) {
    return (
      <EditorialStage label="Lab 3" title="Patch × Kernel = Pixel & Loop Simulator">
        <div style={{ color: PALETTE.inkMuted, fontSize: 13 }}>Loading trained filter banks...</div>
      </EditorialStage>
    );
  }

  return (
    <EditorialStage
      id="fig-anatomy"
      label="Lab 3"
      title="Build, Edit & Loop a Real 5×5 Filter"
      controls={
        <div className="seg-group" role="tablist">
          <button type="button" className={`seg-btn ${mode === 'loupe' ? 'active' : ''}`} onClick={() => setMode('loupe')}>
            Patch × Kernel Simulator
          </button>
          <button type="button" className={`seg-btn ${mode === 'compare' ? 'active' : ''}`} onClick={() => setMode('compare')}>
            8-Layer Deep vs. Looped &amp; Norms
          </button>
        </div>
      }
      caption={
        <>
          <strong>Transparency note:</strong> The 36 kernels below and all substep norms are real trained PyTorch weights from our Tesla T4 run. The right-hand canvas runs an <strong>interactive 1-channel grayscale simulator</strong> (with bounded <code>tanh</code> updates) so you can build intuition for recall <code>α</code> and edit strength <code>γ</code>. Real 192-channel neural network inference runs live in Chapter 05.
          <br />
          <MathDrawerTrigger label="Peek at block update equations" title="Shared Block Dataflow">
            <p>Both looped architectures inject fresh stem features <Tex tex="x_0" /> and scale residual updates with LayerScale <Tex tex="\gamma" />:</p>
            <Tex display tex="u_t = W_{\text{inj}}[h_{t-1};\, x_0], \qquad h_t = h_{t-1} + \gamma \odot \text{MLP}(\text{LN}(\text{Spatial}(u_t)))" />
            <p>
              Without normalizing <Tex tex="h_{t-1}" /> inside <Tex tex="[h_{t-1};\, x_0]" />, if <Tex tex="\|h_t\|_2" /> grows while <Tex tex="\|x_0\|_2" /> stays fixed, the effective share of fresh image evidence shrinks as <Tex tex="1/t" />.
            </p>
          </MathDrawerTrigger>
        </>
      }
    >
      <GuidedMissions missions={missions} activeId={activeMission} sectionId="sec-kernel" />

      {mode === 'loupe' ? (
        <div>
          {/* Source Switcher + Kernel Presets */}
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 14 }}>
            <div style={{ display: 'flex', gap: 5, alignItems: 'center', flexWrap: 'wrap' }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>Input:</span>
              {([
                ['photo', 'Real Photo'],
                ['edge', 'Vertical Edge'],
                ['checker', 'Checker'],
                ['ring', 'Ring'],
                ['cross', 'Cross'],
              ] as [InputSource, string][]).map(([id, lbl]) => (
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
                  {lbl}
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
                  {p.label}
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
                    setKernelLabel(`Trained Loop #${selectedIdx + 1}`);
                  }
                }}
              >
                <RotateCcw size={10} /> Reset
              </button>
            </div>
          </div>

          {/* Main 2-column Input Loupe & Output Simulator */}
          <div className="grid-2" style={{ alignItems: 'start', marginBottom: 16 }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                <span>1. Input ({source === 'photo' ? meta?.trueClass ?? 'photo' : source})</span>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, fontWeight: 400 }}>
                  drag 5×5 box · ({loupe[0]}, {loupe[1]})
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
                <span>3. 1-Channel Loop Output (t = {steps})</span>
                <button
                  type="button"
                  className={`chip-btn ${lockScale ? 'recall-active' : ''}`}
                  style={{ padding: '2px 7px', fontSize: 10.4 }}
                  onClick={() => setLockScale((v) => !v)}
                  title="Lock color brightness to pass 1 so norm growth and fading stay visible"
                >
                  {lockScale ? <Lock size={10} /> : <Unlock size={10} />}
                  {lockScale ? 'Scale Locked to t=1' : 'Auto-scale'}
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
                signal strength ‖h‖ / ‖x₀‖ = <strong>{outNormRatio.toFixed(2)}×</strong>
                {outNormRatio > 2.5 && ' (growing fast!)'}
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
                {kernelLabel} <span style={{ fontWeight: 400, color: PALETTE.inkMuted }}>(drag up/down)</span>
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
                      title="Drag vertically to change this weight"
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
              <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4, textAlign: 'center' }}>Products</div>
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
                Raw 1-pass sum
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
                {patchStats.sum > 0.6 ? 'strong positive match' : patchStats.sum < -0.6 ? 'strong negative match' : 'near-neutral cancel'}
              </div>
            </div>
          </div>

          {/* Plain-Language Physical Valves */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16, padding: '12px 0', borderTop: `1px solid ${PALETTE.border}`, borderBottom: `1px solid ${PALETTE.border}`, marginBottom: 14 }}>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span>Loops <strong>t = {steps}</strong></span>
              <input type="range" min={1} max={12} value={steps} onChange={(e) => { markExplored('sec-kernel'); setSteps(Number(e.target.value)); }} style={{ width: 118 }} />
            </label>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span style={{ color: PALETTE.recall }}>Photo Anchor (α) = <strong>{alpha.toFixed(2)}</strong></span>
              <input type="range" min={0} max={1} step={0.01} value={alpha} onChange={(e) => { markExplored('sec-kernel'); setAlpha(Number(e.target.value)); }} style={{ width: 118, accentColor: PALETTE.recall }} />
            </label>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span style={{ color: PALETTE.vit }}>Edit Strength (γ) = <strong>{gamma.toFixed(2)}</strong></span>
              <input type="range" min={0.02} max={0.6} step={0.01} value={gamma} onChange={(e) => { markExplored('sec-kernel'); setGamma(Number(e.target.value)); }} style={{ width: 118, accentColor: PALETTE.vit }} />
            </label>
          </div>

          {/* 36 Real Trained 5x5 Kernels Picker */}
          <div style={{ fontSize: 11.6, fontWeight: 600, marginBottom: 6 }}>
            36 Real Trained 5×5 Depthwise Loop Kernels (click any tile to load into the simulator)
          </div>
          <div className="filter-gallery">
            {dwKernels.map((k, idx) => (
              <button
                key={idx}
                type="button"
                className={`filter-tile ${idx === selectedIdx && kernelLabel.startsWith('Trained Loop') ? 'selected' : ''}`}
                onClick={() => {
                  markExplored('sec-kernel');
                  setSelectedIdx(idx);
                }}
                title={`Load trained loop kernel #${idx + 1}`}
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
              <span>Pass <strong>t = {normStep}</strong>/16{normStep > internals.trainSteps ? ' (beyond training)' : ''}</span>
              <input type="range" min={1} max={16} value={normStep} onChange={(e) => { markExplored('sec-kernel'); setNormStep(Number(e.target.value)); }} style={{ width: 170 }} />
            </div>
          </div>

          <div className="anatomy-bars">
            {[
              { label: '1. Incoming state hₜ₋₁', val: activeNorms.hIn, color: normArch === 'cnn' ? PALETTE.cnn : PALETTE.vit },
              { label: '2. After x₀ recall mix', val: activeNorms.afterInject, color: PALETTE.recall },
              { label: normArch === 'cnn' ? '3. After 5×5 DWConv' : '3. After Self-Attention', val: activeNorms.afterSpatial, color: PALETTE.deep },
              { label: '4. After Channel MLP', val: activeNorms.afterMlp, color: PALETTE.ochre },
              { label: '5. Scaled edit γ ⊙ Δₜ', val: activeNorms.scaledDelta, color: PALETTE.vit },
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
                <span>Static weight share on state hₜ₋₁: {(bal.hShare * 100).toFixed(1)}%</span>
                <span>Static weight share on anchor x₀: {(bal.x0Share * 100).toFixed(1)}%</span>
              </div>
            </div>
          )}

          {/* Deep L1/L4/L8 (clickable!) vs RGB Stem Filters */}
          <div className="grid-2" style={{ alignItems: 'start' }}>
            <div>
              <div style={{ fontSize: 12.2, fontWeight: 600, marginBottom: 6 }}>
                Standard 8-Layer CNN (click any filter to load into loupe)
              </div>
              {compare?.deepLayers?.filtersByLayer ? (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10 }}>
                  {Object.entries(compare.deepLayers.filtersByLayer).map(([layer, ks]) => (
                    <div key={layer}>
                      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.deep, marginBottom: 4 }}>
                        Layer {layer} of 8
                      </div>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 3 }}>
                        {ks.slice(0, 9).map((k, i) => (
                          <button
                            key={i}
                            type="button"
                            className="filter-tile"
                            title={`Load Deep Layer ${layer} kernel #${i + 1} into the simulator`}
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
                  Deep 8-layer filter banks were not loaded from <code>act1_compare.json</code>.
                </div>
              )}
            </div>

            <div className="panel-rule-left">
              <div style={{ fontSize: 12.2, fontWeight: 600, marginBottom: 6 }}>
                {normArch === 'cnn' ? 'RGB Stem Filters (3×3)' : 'ViT 8×8 RGB Patch Embedding Filters'}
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
          <>
            Notice bar <strong>1 (hₜ₋₁)</strong> versus bar <strong>5 (γ ⊙ Δₜ)</strong> at pass <strong>t = {normStep}</strong>. Each loop only nudges the existing state by a fraction of its total length, while the anchor wire keeps reminding the block what the raw photo looked like.
          </>
        ) : outNormRatio > 2.5 ? (
          <>
            Signal energy climbed to <strong>{outNormRatio.toFixed(1)}×</strong> of the original input! Because the color scale is locked to pass 1, you can see high edit strength (<strong>γ = {gamma.toFixed(2)}</strong>) saturating the grid. Try lowering γ back toward <strong>{trainedGamma.toFixed(2)}</strong>.
          </>
        ) : alpha < 0.08 ? (
          <>
            With <strong>Photo Anchor α ≈ 0</strong>, the filter keeps re-reading its own blurred or shifted output instead of the original photo. Slide α up toward <strong>{trainedAlpha.toFixed(2)}</strong> to see crisp object contours snap back.
          </>
        ) : (
          <>
            At the current loupe position, the dot product sums to <strong>{patchStats.sum >= 0 ? '+' : ''}{patchStats.sum.toFixed(2)}</strong>. Drag the loupe across a bright edge versus a flat background, or click <strong>Vertical Edge</strong> to watch the red and blue products cancel on uniform regions.
          </>
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
