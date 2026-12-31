import React, { useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import { Act1CompareData, Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { EditorialStage, MathDrawerTrigger } from './EditorialChrome';
import { PALETTE, divergingRgb } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  internals: Act1InternalsData | null;
  compare: Act1CompareData | null;
}

const GRID = 48;

const MiniKernel: React.FC<{ kernel: number[][]; size?: number }> = ({ kernel, size = 34 }) => {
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

const RgbTile: React.FC<{ rgb: number[][][]; size?: number }> = ({ rgb, size = 32 }) => {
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
  const { selectedSampleIdx } = useExplainer();
  const [mode, setMode] = useState<'loupe' | 'compare'>('loupe');
  const [selectedIdx, setSelectedIdx] = useState(0);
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
  const [normArch, setNormArch] = useState<'cnn' | 'vit'>('cnn');
  const [normStep, setNormStep] = useState(8);
  const [imgGray, setImgGray] = useState<Float32Array | null>(null);
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);

  const dwKernels = internals?.filters.cnnLoopDw5x5 ?? [];
  const trainedAlpha = internals?.filters.cnnInjectionBalance?.x0Share ?? 0.49;
  const trainedGamma = internals?.filters.cnnInjectionBalance?.gammaMean ?? 0.16;
  const meta = internals?.microscopeMeta[selectedSampleIdx];

  // Load real trained kernel when user clicks a tile or when data arrives
  useEffect(() => {
    const k = dwKernels[selectedIdx];
    if (k) {
      setKernel(k.map((row) => [...row]));
    }
  }, [selectedIdx, dwKernels.length]);

  useEffect(() => {
    if (internals?.filters.cnnInjectionBalance) {
      setAlpha(Number(trainedAlpha.toFixed(2)));
      setGamma(Number(trainedGamma.toFixed(2)));
    }
  }, [trainedAlpha, trainedGamma]);

  // Extract normalized luminance field from real Imagenette photo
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
      setImgGray(g);
    };
    img.src = `${import.meta.env.BASE_URL}${meta.imageUrl}`;
  }, [meta?.imageUrl]);

  // Real-time JS recursive convolution with recall alpha and LayerScale gamma
  const { outField, outNormRatio } = useMemo(() => {
    if (!imgGray) return { outField: null as Float32Array | null, outNormRatio: 1 };
    const x0 = imgGray;
    let h = new Float32Array(x0);
    const kSumAbs = Math.max(kernel.flat().reduce((s, v) => s + Math.abs(v), 0), 1e-3);
    const kNorm = kernel.map((row) => row.map((v) => v / kSumAbs));
    let x0Norm = 0;
    for (let i = 0; i < x0.length; i++) x0Norm += x0[i] * x0[i];
    x0Norm = Math.max(Math.sqrt(x0Norm), 1e-4);

    for (let t = 0; t < steps; t++) {
      const mixed = new Float32Array(GRID * GRID);
      for (let i = 0; i < mixed.length; i++) {
        mixed[i] = (1 - alpha) * h[i] + alpha * x0[i];
      }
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
          // Soft tanh mimics LayerNorm + GELU bounded residual edit
          delta[r * GRID + c] = Math.tanh(acc * 2.2) * 2.5;
        }
      }
      const next = new Float32Array(GRID * GRID);
      for (let i = 0; i < next.length; i++) {
        next[i] = h[i] + gamma * 2.2 * delta[i];
      }
      h = next;
    }
    let hNorm = 0;
    for (let i = 0; i < h.length; i++) hNorm += h[i] * h[i];
    return { outField: h, outNormRatio: Math.sqrt(hNorm) / x0Norm };
  }, [imgGray, kernel, steps, alpha, gamma]);

  // Draw left photo + draggable 5x5 loupe
  const photoRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = photoRef.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 220;
    c.width = S;
    c.height = S;
    ctx.clearRect(0, 0, S, S);
    if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);
    const cell = S / GRID;
    const lx = (loupe[1] - 2) * cell;
    const ly = (loupe[0] - 2) * cell;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 3.2;
    ctx.strokeRect(lx, ly, cell * 5, cell * 5);
    ctx.strokeStyle = PALETTE.cnn;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(lx, ly, cell * 5, cell * 5);
  }, [imgObj, loupe, mode]);

  // Draw right iterated convolution output
  const outRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = outRef.current;
    if (!c || !outField) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 220;
    c.width = S;
    c.height = S;
    let maxAbs = 0.001;
    for (let i = 0; i < outField.length; i++) maxAbs = Math.max(maxAbs, Math.abs(outField[i]));
    const cell = S / GRID;
    for (let r = 0; r < GRID; r++) {
      for (let col = 0; col < GRID; col++) {
        const [rr, gg, bb] = divergingRgb(outField[r * GRID + col] / maxAbs);
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(col * cell, r * cell, cell + 0.4, cell + 0.4);
      }
    }
    ctx.strokeStyle = '#18181b';
    ctx.lineWidth = 1.5;
    ctx.strokeRect((loupe[1] - 2) * cell, (loupe[0] - 2) * cell, cell * 5, cell * 5);
  }, [outField, loupe, mode]);

  // Patch dot product inside the 5x5 loupe
  const patchStats = useMemo(() => {
    if (!imgGray) return { vals: Array(25).fill(0), prods: Array(25).fill(0), sum: 0 };
    const vals: number[] = [];
    const prods: number[] = [];
    let sum = 0;
    for (let dr = -2; dr <= 2; dr++) {
      const rr = Math.min(GRID - 1, Math.max(0, loupe[0] + dr));
      for (let dc = -2; dc <= 2; dc++) {
        const cc = Math.min(GRID - 1, Math.max(0, loupe[1] + dc));
        const px = imgGray[rr * GRID + cc];
        const w = kernel[dr + 2][dc + 2];
        const p = px * w;
        vals.push(px);
        prods.push(p);
        sum += p;
      }
    }
    return { vals, prods, sum };
  }, [imgGray, loupe, kernel]);

  const moveLoupe = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.min(GRID - 3, Math.max(2, Math.floor(((e.clientX - rect.left) / rect.width) * GRID)));
    const row = Math.min(GRID - 3, Math.max(2, Math.floor(((e.clientY - rect.top) / rect.height) * GRID)));
    setLoupe([row, col]);
  };

  // Drag vertically on a kernel cell to edit its weight live
  const editKernelCell = (r: number, c: number, startY: number, startVal: number) => {
    const onMove = (ev: PointerEvent) => {
      const dy = startY - ev.clientY;
      const nextVal = Math.max(-1, Math.min(1, Number((startVal + dy / 70).toFixed(2))));
      setKernel((prev) => prev.map((row, ri) => (ri === r ? row.map((v, ci) => (ci === c ? nextVal : v)) : row)));
    };
    const onUp = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  // Real substep norms using exact exported keys: hIn, afterInject, afterSpatial, afterMlp, scaledDelta
  const normKey = normArch === 'cnn' ? 'iso_cnn_looped_1x8' : 'vit_looped';
  const normsArr = internals?.models[normKey]?.substepNorms ?? [];
  const activeNorms = normsArr[Math.min(normStep - 1, Math.max(0, normsArr.length - 1))] ?? {};
  const bal = normArch === 'cnn' ? internals?.filters.cnnInjectionBalance : internals?.filters.vitInjectionBalance;

  if (!internals) {
    return (
      <EditorialStage label="Lab 2" title="Live 5×5 Convolution Loupe & Learned Filters">
        <div style={{ color: PALETTE.inkMuted, fontSize: 13 }}>Loading trained filter banks...</div>
      </EditorialStage>
    );
  }

  return (
    <EditorialStage
      id="fig-anatomy"
      label="Lab 2"
      title="Inside One Shared Block: Live 5×5 Convolution Loupe & Substep Norms"
      controls={
        <div className="seg-group" role="tablist">
          <button type="button" className={`seg-btn ${mode === 'loupe' ? 'active' : ''}`} onClick={() => setMode('loupe')}>
            Live Convolution Loupe
          </button>
          <button type="button" className={`seg-btn ${mode === 'compare' ? 'active' : ''}`} onClick={() => setMode('compare')}>
            Deep vs. Looped Filters &amp; Norms
          </button>
        </div>
      }
      caption={
        <>
          <strong>{mode === 'loupe' ? 'Try this:' : 'What to notice:'}</strong>{' '}
          {mode === 'loupe'
            ? 'Drag the blue 5×5 loupe across the photograph, click any learned kernel below to load it, or drag vertically on any kernel cell to edit its weight live. Slide Recall (α) down toward 0 to see repeated convolution blur and drift away from the original edges.'
            : 'In the standard 8-layer CNN, early and late layers learn completely distinct filter banks. The looped CNN recycles one single 5×5 bank across every pass. Scrub t = 1..16 to inspect the real mean tensor norms (hIn, afterInject, afterSpatial, afterMlp, scaledDelta) inside the trained block.'}
          <br />
          <MathDrawerTrigger label="Read block update equations" title="Shared Block Dataflow">
            <p>Both looped architectures inject fresh stem features <Tex tex="x_0" /> and scale residual updates with LayerScale <Tex tex="\gamma" />:</p>
            <Tex display tex="u_t = W_{\text{inj}}[h_{t-1};\, x_0], \qquad h_t = h_{t-1} + \gamma \odot \text{MLP}(\text{LN}(\text{Spatial}(u_t)))" />
            <p>
              Without normalizing <Tex tex="h_{t-1}" /> inside <Tex tex="[h_{t-1};\, x_0]" />,
              if <Tex tex="\|h_t\|_2" /> grows across iterations while <Tex tex="\|x_0\|_2" /> stays
              constant, the effective share of fresh image evidence falls as <Tex tex="1/t" />.
            </p>
          </MathDrawerTrigger>
        </>
      }
    >
      {mode === 'loupe' ? (
        <div>
          <div className="grid-3" style={{ alignItems: 'start', marginBottom: 16 }}>
            {/* Left: Photo + Draggable 5x5 Loupe */}
            <div>
              <div style={{ fontSize: 11.6, fontWeight: 600, marginBottom: 6 }}>
                1. Real Photo (drag 5×5 loupe)
              </div>
              <canvas
                ref={photoRef}
                onPointerDown={(e) => {
                  setDraggingLoupe(true);
                  e.currentTarget.setPointerCapture(e.pointerId);
                  moveLoupe(e);
                }}
                onPointerMove={(e) => {
                  if (draggingLoupe) moveLoupe(e);
                }}
                onPointerUp={() => setDraggingLoupe(false)}
                style={{ width: '100%', maxWidth: 240, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, cursor: 'grab', touchAction: 'none' }}
              />
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, marginTop: 5, fontVariantNumeric: 'tabular-nums' }}>
                center pixel ({loupe[0]}, {loupe[1]}) · {meta?.trueClass ?? 'image'}
              </div>
            </div>

            {/* Center: Editable 5x5 Kernel + Live Dot Product */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                <span style={{ fontSize: 11.6, fontWeight: 600 }}>2. Kernel #{selectedIdx + 1} (drag cells)</span>
                <button
                  type="button"
                  className="chip-btn"
                  style={{ padding: '2px 6px', fontSize: 10 }}
                  onClick={() => dwKernels[selectedIdx] && setKernel(dwKernels[selectedIdx].map((r) => [...r]))}
                >
                  <RotateCcw size={10} /> Reset
                </button>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 2, maxWidth: 220, userSelect: 'none' }}>
                {kernel.flatMap((row, r) =>
                  row.map((val, c) => (
                    <div
                      key={`${r}-${c}`}
                      onPointerDown={(e) => {
                        e.preventDefault();
                        editKernelCell(r, c, e.clientY, val);
                      }}
                      title="Drag vertically to edit weight"
                      style={{
                        background: `rgb(${divergingRgb(val).join(',')})`,
                        color: Math.abs(val) > 0.55 ? '#fff' : PALETTE.ink,
                        border: `1px solid rgba(24,24,27,0.1)`,
                        fontFamily: 'var(--font-mono)',
                        fontSize: 9.8,
                        fontVariantNumeric: 'tabular-nums',
                        textAlign: 'center',
                        padding: '8px 2px',
                        cursor: 'ns-resize',
                      }}
                    >
                      {val >= 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
                    </div>
                  ))
                )}
              </div>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.4, color: PALETTE.inkSecondary, marginTop: 7, fontVariantNumeric: 'tabular-nums' }}>
                5×5 patch dot product: <strong style={{ color: patchStats.sum >= 0 ? PALETTE.vit : PALETTE.cnn }}>{patchStats.sum >= 0 ? '+' : ''}{patchStats.sum.toFixed(2)}</strong>
              </div>
            </div>

            {/* Right: Real-Time Iterated Convolution Output */}
            <div>
              <div style={{ fontSize: 11.6, fontWeight: 600, marginBottom: 6 }}>
                3. After {steps} Looped Passes
              </div>
              <canvas
                ref={outRef}
                style={{ width: '100%', maxWidth: 240, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}` }}
              />
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: outNormRatio > 2.5 ? PALETTE.danger : PALETTE.inkMuted, marginTop: 5, fontVariantNumeric: 'tabular-nums' }}>
                state norm ratio ‖h‖/‖x₀‖ = <strong>{outNormRatio.toFixed(2)}×</strong>
              </div>
            </div>
          </div>

          {/* Physical valves: Loops, Recall alpha, LayerScale gamma */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 16, padding: '12px 0', borderTop: `1px solid ${PALETTE.border}`, borderBottom: `1px solid ${PALETTE.border}`, marginBottom: 14 }}>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span>Loops <strong>t = {steps}</strong></span>
              <input type="range" min={1} max={12} value={steps} onChange={(e) => setSteps(Number(e.target.value))} style={{ width: 120 }} />
            </label>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span style={{ color: PALETTE.recall }}>Recall α = <strong>{alpha.toFixed(2)}</strong></span>
              <input type="range" min={0} max={1} step={0.01} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} style={{ width: 120, accentColor: PALETTE.recall }} />
            </label>
            <label className="slider-wrap" style={{ justifyContent: 'space-between' }}>
              <span style={{ color: PALETTE.vit }}>LayerScale γ = <strong>{gamma.toFixed(2)}</strong></span>
              <input type="range" min={0.02} max={0.6} step={0.01} value={gamma} onChange={(e) => setGamma(Number(e.target.value))} style={{ width: 120, accentColor: PALETTE.vit }} />
            </label>
            <button
              type="button"
              className="chip-btn recall-active"
              onClick={() => {
                setAlpha(Number(trainedAlpha.toFixed(2)));
                setGamma(Number(trainedGamma.toFixed(2)));
                setSteps(8);
              }}
            >
              Snap to Trained Model (α={trainedAlpha.toFixed(2)}, γ={trainedGamma.toFixed(2)})
            </button>
          </div>

          {/* 36 Real Trained 5x5 Kernels Picker */}
          <div style={{ fontSize: 11.4, fontWeight: 600, marginBottom: 6 }}>
            Real Trained 5×5 Depthwise Loop Kernels (click any to load into the loupe)
          </div>
          <div className="filter-gallery">
            {dwKernels.map((k, idx) => (
              <button
                key={idx}
                type="button"
                className={`filter-tile ${idx === selectedIdx ? 'selected' : ''}`}
                onClick={() => setSelectedIdx(idx)}
                title={`Load loop kernel #${idx + 1}`}
              >
                <MiniKernel kernel={k} size={32} />
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div>
          {/* Live Working Substep Norms Bar (Fixed keys!) */}
          <div className="ctrl-row" style={{ justifyContent: 'space-between', marginBottom: 12 }}>
            <div className="seg-group">
              <button type="button" className={`seg-btn ${normArch === 'cnn' ? 'active' : ''}`} onClick={() => setNormArch('cnn')}>
                Looped ConvNeXt CNN
              </button>
              <button type="button" className={`seg-btn vit ${normArch === 'vit' ? 'active' : ''}`} onClick={() => setNormArch('vit')}>
                Looped ViT
              </button>
            </div>
            <div className="slider-wrap">
              <span>Step <strong>t = {normStep}</strong>/16{normStep > internals.trainSteps ? ' (extrapolated)' : ''}</span>
              <input type="range" min={1} max={16} value={normStep} onChange={(e) => setNormStep(Number(e.target.value))} style={{ width: 170 }} />
            </div>
          </div>

          <div className="anatomy-row" style={{ marginBottom: 16 }}>
            <div className="anatomy-cell">
              <div className="anatomy-k">1. Incoming State</div>
              <div className="anatomy-name">hₜ₋₁</div>
              <div className="anatomy-val">{activeNorms.hIn !== undefined ? `‖h‖ = ${activeNorms.hIn.toFixed(1)}` : 'pending'}</div>
            </div>
            <div className="anatomy-cell">
              <div className="anatomy-k">2. Input Recall</div>
              <div className="anatomy-name">Concat [h, x₀]</div>
              <div className="anatomy-val" style={{ color: PALETTE.recall }}>{activeNorms.afterInject !== undefined ? `norm ${activeNorms.afterInject.toFixed(1)}` : 'pending'}</div>
            </div>
            <div className="anatomy-cell">
              <div className="anatomy-k">3. Spatial Mix</div>
              <div className="anatomy-name">{normArch === 'cnn' ? '5×5 DWConv' : 'Self-Attention'}</div>
              <div className="anatomy-val">{activeNorms.afterSpatial !== undefined ? `norm ${activeNorms.afterSpatial.toFixed(1)}` : 'pending'}</div>
            </div>
            <div className="anatomy-cell">
              <div className="anatomy-k">4. Channel MLP</div>
              <div className="anatomy-name">Expand → GELU</div>
              <div className="anatomy-val">{activeNorms.afterMlp !== undefined ? `norm ${activeNorms.afterMlp.toFixed(1)}` : 'pending'}</div>
            </div>
            <div className="anatomy-cell">
              <div className="anatomy-k">5. Scaled Residual</div>
              <div className="anatomy-name">γ ⊙ Δₜ</div>
              <div className="anatomy-val" style={{ color: PALETTE.vit }}>{activeNorms.scaledDelta !== undefined ? `norm ${activeNorms.scaledDelta.toFixed(1)}` : 'pending'}</div>
            </div>
          </div>

          {bal && (
            <div style={{ marginBottom: 20 }}>
              <div style={{ height: 7, display: 'flex', border: `1px solid ${PALETTE.borderStrong}` }}>
                <div style={{ width: `${bal.hShare * 100}%`, background: normArch === 'cnn' ? PALETTE.cnn : PALETTE.vit }} />
                <div style={{ width: `${bal.x0Share * 100}%`, background: PALETTE.recall }} />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, marginTop: 4 }}>
                <span>Static weight share on hₜ₋₁: {(bal.hShare * 100).toFixed(1)}%</span>
                <span>Static weight share on x₀: {(bal.x0Share * 100).toFixed(1)}%</span>
              </div>
            </div>
          )}

          {/* Deep L1/L4/L8 vs Looped single shared bank */}
          <div className="grid-2" style={{ alignItems: 'start' }}>
            <div>
              <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                Standard Deep 8-Layer CNN (Distinct Kernels per Depth)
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
                          <div key={i} style={{ border: `1px solid ${PALETTE.border}`, padding: 1 }}>
                            <MiniKernel kernel={k} size={26} />
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 12, color: PALETTE.inkMuted, padding: '12px 0' }}>
                  Deep 8-layer filter comparison is currently training on Tesla T4 and will populate automatically once merged.
                </div>
              )}
            </div>

            <div className="panel-rule-left">
              <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                {normArch === 'cnn' ? 'RGB Stem Filters (3×3) & Shared Loop Bank' : 'ViT 8×8 RGB Patch Embedding Filters'}
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(8, 1fr)', gap: 4 }}>
                {(normArch === 'cnn' ? internals.filters.cnnStemRgb ?? [] : internals.filters.vitPatchRgb ?? []).slice(0, 24).map((rgb, i) => (
                  <div key={i} style={{ border: `1px solid ${PALETTE.border}`, padding: 1, background: '#fff' }}>
                    <RgbTile rgb={rgb} size={28} />
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </EditorialStage>
  );
};
