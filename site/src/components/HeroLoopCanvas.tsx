import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';

const N = 24;
const MAX_T = 16;

function buildNoisyTarget(): { clean: Float32Array; noisy: Float32Array } {
  const clean = new Float32Array(N * N);
  const noisy = new Float32Array(N * N);

  // Clean geometric silhouette: ring + crossbars reminiscent of a compass/aperture
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const y = (r + 0.5) / N - 0.5;
      const x = (c + 0.5) / N - 0.5;
      const dist = Math.hypot(x, y);
      const ring = Math.exp(-Math.pow((dist - 0.3) / 0.075, 2));
      const core = Math.exp(-Math.pow(dist / 0.11, 2));
      const axis =
        Math.abs(x) < 0.045 && Math.abs(y) < 0.38
          ? 0.85
          : Math.abs(y) < 0.045 && Math.abs(x) < 0.38
            ? 0.85
            : 0;
      clean[r * N + c] = Math.min(1, Math.max(ring * 0.95, core * 0.72, axis * 0.8));
    }
  }

  // Deterministic pseudo-random perturbation to mimic noisy early feature map
  let seed = 1337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296 - 0.5;
  };
  for (let i = 0; i < N * N; i++) {
    noisy[i] = Math.min(1, Math.max(0, clean[i] * 0.58 + 0.22 + rand() * 0.62));
  }
  return { clean, noisy };
}

function precomputeTrajectory(): Float32Array[] {
  const { clean, noisy } = buildNoisyTarget();
  const frames: Float32Array[] = [noisy];

  let prev = new Float32Array(noisy);
  for (let t = 1; t <= MAX_T; t++) {
    const next = new Float32Array(N * N);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        // Shared local 3x3 smoothing + input recall toward underlying geometry
        let sum = 0;
        let wsum = 0;
        for (let dr = -1; dr <= 1; dr++) {
          for (let dc = -1; dc <= 1; dc++) {
            const rr = r + dr;
            const cc = c + dc;
            if (rr >= 0 && rr < N && cc >= 0 && cc < N) {
              const w = dr === 0 && dc === 0 ? 4 : dr === 0 || dc === 0 ? 1.5 : 0.7;
              sum += prev[rr * N + cc] * w;
              wsum += w;
            }
          }
        }
        const local = sum / wsum;
        const recalled = local * 0.72 + clean[r * N + c] * 0.28;
        // Soft contrast sharpening mimicking LayerNorm + GELU gating
        const sharp = recalled + 0.22 * (recalled - 0.45) * recalled * (1 - recalled);
        next[r * N + c] = Math.min(1, Math.max(0, sharp));
      }
    }
    frames.push(next);
    prev = next;
  }
  return frames;
}

function colorForVal(v: number): [number, number, number] {
  // Archival paper -> forest viridian -> Prussian blue
  const t = Math.min(1, Math.max(0, v));
  if (t < 0.5) {
    const u = t * 2;
    return [
      Math.round(244 + (111 - 244) * u),
      Math.round(239 + (163 - 239) * u),
      Math.round(228 + (150 - 228) * u),
    ];
  }
  const u = (t - 0.5) * 2;
  return [
    Math.round(111 + (29 - 111) * u),
    Math.round(163 + (78 - 163) * u),
    Math.round(150 + (137 - 150) * u),
  ];
}

export const HeroLoopCanvas: React.FC = () => {
  const frames = useMemo(() => precomputeTrajectory(), []);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(true);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((s) => (s >= MAX_T ? 0 : s + 1));
    }, 340);
    return () => window.clearInterval(id);
  }, [playing]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const size = 240;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    canvas.style.width = '100%';
    canvas.style.height = 'auto';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const frame = frames[step];
    const cell = size / N;
    ctx.clearRect(0, 0, size, size);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const v = frame[r * N + c];
        const [cr, cg, cb] = colorForVal(v);
        ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
        ctx.fillRect(c * cell, r * cell, cell + 0.35, cell + 0.35);
      }
    }
    // Subtle hairline grid
    ctx.strokeStyle = 'rgba(24,24,27,0.06)';
    ctx.lineWidth = 0.5;
    for (let i = 0; i <= N; i += 4) {
      ctx.beginPath();
      ctx.moveTo(i * cell, 0);
      ctx.lineTo(i * cell, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i * cell);
      ctx.lineTo(size, i * cell);
      ctx.stroke();
    }
  }, [frames, step]);

  // Delta energy vs previous frame
  const delta = useMemo(() => {
    if (step === 0) return 1;
    const a = frames[step];
    const b = frames[step - 1];
    let s = 0;
    for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
    return Math.sqrt(s / a.length);
  }, [frames, step]);

  return (
    <div className="hero-canvas-card">
      <div className="hero-canvas-head">
        <span className="hero-canvas-kicker">One shared block · 2D refinement sketch</span>
        <span className="hero-canvas-meta">
          t = {step}/{MAX_T}
        </span>
      </div>
      <div style={{ display: 'flex', justifyContent: 'center', background: '#f4efe4', border: '1px solid #dbd5c7' }}>
        <canvas
          ref={canvasRef}
          aria-label="Illustrative 2D iterative refinement animation"
          style={{ display: 'block', maxWidth: 260, aspectRatio: '1 / 1' }}
        />
      </div>
      <div className="hero-canvas-foot">
        <button
          type="button"
          className="chip-btn"
          style={{ padding: '3px 7px' }}
          onClick={() => setPlaying((p) => !p)}
          aria-label={playing ? 'Pause loop animation' : 'Play loop animation'}
        >
          {playing ? <Pause size={11} /> : <Play size={11} />}
        </button>
        <button
          type="button"
          className="chip-btn"
          style={{ padding: '3px 7px' }}
          onClick={() => {
            setPlaying(false);
            setStep(0);
          }}
          aria-label="Reset loop animation"
        >
          <RotateCcw size={11} />
        </button>
        <input
          type="range"
          min={0}
          max={MAX_T}
          value={step}
          onChange={(e) => {
            setPlaying(false);
            setStep(Number(e.target.value));
          }}
          aria-label="Loop iteration t"
        />
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, whiteSpace: 'nowrap' }}>
          Δ {delta.toFixed(3)}
        </span>
      </div>
    </div>
  );
};
