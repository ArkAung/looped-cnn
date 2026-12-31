import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play } from 'lucide-react';
import { Act1BenchmarksData, Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { EditorialStage, MathDrawerTrigger } from './EditorialChrome';
import { PALETTE, seqRgb } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  internals: Act1InternalsData | null;
  benchmarks: Act1BenchmarksData | null;
}

type FamilyKey = 'iso_cnn' | 'pyr_resnet' | 'iso_vit';

const FAMILIES: { key: FamilyKey; label: string; color: string; gridDesc: string; ruleDesc: string; benchId: string; deepId: string }[] = [
  {
    key: 'iso_cnn',
    label: 'Isotropic Looped ConvNeXt',
    color: PALETTE.cnn,
    gridDesc: '16×16 fixed grid',
    ruleDesc: '5×5 kernel (+2 cells/step)',
    benchId: 'iso_cnn_looped_1x8',
    deepId: 'iso_cnn_deep',
  },
  {
    key: 'pyr_resnet',
    label: 'Pyramidal Looped ResNet',
    color: PALETTE.recall,
    gridDesc: '32→16→8 stages',
    ruleDesc: '3×3 kernel, stage downsampling',
    benchId: 'pyr_resnet_looped',
    deepId: 'pyr_resnet_normal',
  },
  {
    key: 'iso_vit',
    label: 'Isotropic Looped ViT',
    color: PALETTE.vit,
    gridDesc: '16×16 patches (256 tokens)',
    ruleDesc: 'Global attention (all at t = 1)',
    benchId: 'vit_looped',
    deepId: 'vit_deep',
  },
];

function reachesTarget(family: FamilyKey, src: [number, number], dst: [number, number], t: number): boolean {
  const cheb = Math.max(Math.abs(src[0] - dst[0]), Math.abs(src[1] - dst[1]));
  if (family === 'iso_vit') return t >= 1;
  if (family === 'iso_cnn') {
    // True 5x5 depthwise kernel expands Chebyshev radius by +2 grid cells per step
    return cheb <= t * 2;
  }
  // Pyramidal ResNet (3 stages, 4 looped 3x3 blocks each): step 1..4 = 32x32 (r=0.5/step on 16x16),
  // step 5..8 = 16x16 (r=1/step), step 9..12 = 8x8 (r=2/step). Map t=1..8 proportionally.
  let reach = 0;
  for (let s = 1; s <= t; s++) {
    reach += s <= 2 ? 1 : s <= 5 ? 2 : 3;
  }
  return cheb <= reach;
}

function stepRadius(family: FamilyKey, t: number): number {
  if (family === 'iso_vit') return 16;
  if (family === 'iso_cnn') return t * 2;
  let reach = 0;
  for (let s = 1; s <= t; s++) reach += s <= 2 ? 1 : s <= 5 ? 2 : 3;
  return reach;
}

function firstConnectStep(family: FamilyKey, src: [number, number], dst: [number, number]): number {
  for (let t = 1; t <= 8; t++) {
    if (reachesTarget(family, src, dst, t)) return t;
  }
  return 9;
}

export const ReceptiveFieldRace: React.FC<Props> = ({ internals, benchmarks }) => {
  const { selectedSampleIdx, setSelectedSampleIdx } = useExplainer();
  const [step, setStep] = useState(2);
  const [playing, setPlaying] = useState(false);
  const [source, setSource] = useState<[number, number]>([4, 4]);
  const [target, setTarget] = useState<[number, number]>([12, 11]);
  const [dragMode, setDragMode] = useState<'none' | 'target'>('none');
  const [showErf, setShowErf] = useState(false);
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((s) => (s >= 8 ? 1 : s + 1));
    }, 650);
    return () => window.clearInterval(id);
  }, [playing]);

  const meta = internals?.microscopeMeta[selectedSampleIdx];
  useEffect(() => {
    if (!meta) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => setImgObj(img);
    img.src = `${import.meta.env.BASE_URL}${meta.imageUrl}`;
  }, [meta?.imageUrl]);

  const hasRealErf = Boolean(internals?.models['iso_cnn_looped_1x8']?.samples[selectedSampleIdx]?.erfMaps);

  const RaceCanvas: React.FC<{ fam: (typeof FAMILIES)[number] }> = ({ fam }) => {
    const ref = useRef<HTMLCanvasElement | null>(null);
    const connected = reachesTarget(fam.key, source, target, step);
    const tStar = firstConnectStep(fam.key, source, target);

    useEffect(() => {
      const c = ref.current;
      if (!c) return;
      const ctx = c.getContext('2d');
      if (!ctx) return;
      const S = 256;
      c.width = S;
      c.height = S;
      ctx.clearRect(0, 0, S, S);
      if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);
      else {
        ctx.fillStyle = PALETTE.surfaceSubtle;
        ctx.fillRect(0, 0, S, S);
      }

      const cell = S / 16;

      // Optional real PyTorch gradient ERF overlay
      if (showErf && hasRealErf && fam.key !== 'pyr_resnet' && internals) {
        const erfSteps = internals.erfSteps ?? [1, 2, 4, 6, 8];
        const nearT = erfSteps.reduce((b, k) => (Math.abs(k - step) < Math.abs(b - step) ? k : b), erfSteps[0]);
        const mk = fam.key === 'iso_vit' ? 'vit_looped' : 'iso_cnn_looped_1x8';
        const erf = internals.models[mk]?.samples[selectedSampleIdx]?.erfMaps?.[String(nearT)];
        if (erf) {
          const eh = erf.length;
          const ew = erf[0].length;
          const ecw = S / ew;
          const ech = S / eh;
          for (let r = 0; r < eh; r++) {
            for (let col = 0; col < ew; col++) {
              const v = erf[r][col];
              const [rr, gg, bb] = seqRgb(v, fam.key === 'iso_vit' ? 'terracotta' : 'blue');
              ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.72})`;
              ctx.fillRect(col * ecw, r * ech, ecw + 0.4, ech + 0.4);
            }
          }
        }
      } else {
        // Theoretical receptive wave expanding from Source Cue
        const rad = stepRadius(fam.key, step);
        for (let r = 0; r < 16; r++) {
          for (let col = 0; col < 16; col++) {
            const d = Math.max(Math.abs(r - source[0]), Math.abs(col - source[1]));
            if (d <= rad) {
              const fade = fam.key === 'iso_vit' ? 0.24 : 0.16 + 0.26 * (1 - d / Math.max(rad, 1));
              ctx.fillStyle =
                fam.key === 'iso_vit'
                  ? `rgba(200,75,49,${fade})`
                  : fam.key === 'pyr_resnet'
                    ? `rgba(30,111,92,${fade})`
                    : `rgba(29,78,137,${fade})`;
              ctx.fillRect(col * cell, r * cell, cell, cell);
            }
          }
        }
        // Subtle 16x16 grid
        ctx.strokeStyle = 'rgba(255,255,255,0.22)';
        ctx.lineWidth = 0.6;
        for (let i = 1; i < 16; i++) {
          ctx.beginPath(); ctx.moveTo(i * cell, 0); ctx.lineTo(i * cell, S); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(0, i * cell); ctx.lineTo(S, i * cell); ctx.stroke();
        }
        // Draw wave outline box for local CNNs
        if (fam.key !== 'iso_vit') {
          const r0 = Math.max(0, source[0] - rad);
          const r1 = Math.min(15, source[0] + rad);
          const c0 = Math.max(0, source[1] - rad);
          const c1 = Math.min(15, source[1] + rad);
          ctx.strokeStyle = fam.color;
          ctx.lineWidth = 2;
          ctx.strokeRect(c0 * cell + 1, r0 * cell + 1, (c1 - c0 + 1) * cell - 2, (r1 - r0 + 1) * cell - 2);
        }
      }

      // Draw link line when Cue reaches Target
      if (!showErf) {
        const sx = (source[1] + 0.5) * cell;
        const sy = (source[0] + 0.5) * cell;
        const tx = (target[1] + 0.5) * cell;
        const ty = (target[0] + 0.5) * cell;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(tx, ty);
        ctx.strokeStyle = connected ? '#ffffff' : 'rgba(255,255,255,0.45)';
        ctx.lineWidth = connected ? 2.6 : 1.2;
        ctx.setLineDash(connected ? [] : [4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Source Cue marker (blue/white dot)
        ctx.beginPath(); ctx.arc(sx, sy, 6.5, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.ochre; ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();

        // Target Sensor marker (ring)
        ctx.beginPath(); ctx.arc(tx, ty, 7.5, 0, Math.PI * 2);
        ctx.fillStyle = connected ? PALETTE.recall : '#18181b'; ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
      }
    }, [imgObj, step, source, target, showErf, connected, selectedSampleIdx]);

    const handlePointer = (e: React.PointerEvent<HTMLCanvasElement>, isDown: boolean) => {
      if (showErf) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const col = Math.min(15, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * 16)));
      const row = Math.min(15, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * 16)));
      if (isDown) {
        const distTarget = Math.hypot(row - target[0], col - target[1]);
        if (distTarget <= 1.8) {
          setDragMode('target');
          e.currentTarget.setPointerCapture(e.pointerId);
        } else {
          setSource([row, col]);
        }
      } else if (dragMode === 'target') {
        setTarget([row, col]);
      }
    };

    const mLoop = benchmarks?.models.find((m) => m.id === fam.benchId);
    const mDeep = benchmarks?.models.find((m) => m.id === fam.deepId);
    const ratio = mDeep && mLoop ? (mDeep.params / Math.max(mLoop.params, 1)).toFixed(1) : null;

    return (
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 5 }}>
          <strong style={{ fontSize: 12.6, color: fam.color }}>{fam.label}</strong>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted }}>
            {showErf && fam.key === 'pyr_resnet'
              ? 'theoretical only'
              : showErf
                ? 'real |∂h/∂x|'
                : connected
                  ? `connected (t* = ${tStar})`
                  : `not yet (t* = ${tStar > 8 ? '>8' : tStar})`}
          </span>
        </div>
        <canvas
          ref={ref}
          onPointerDown={(e) => handlePointer(e, true)}
          onPointerMove={(e) => handlePointer(e, false)}
          onPointerUp={() => setDragMode('none')}
          style={{
            display: 'block',
            width: '100%',
            aspectRatio: '1 / 1',
            border: `1px solid ${PALETTE.borderStrong}`,
            cursor: showErf ? 'default' : 'crosshair',
            touchAction: 'none',
          }}
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 6, fontSize: 10.8, color: PALETTE.inkSecondary, fontFamily: 'var(--font-mono)', fontVariantNumeric: 'tabular-nums' }}>
          <span>{fam.gridDesc}</span>
          {ratio && <span>{ratio}× fewer params</span>}
        </div>
        <div style={{ fontSize: 10.8, color: PALETTE.inkMuted, marginTop: 1 }}>{fam.ruleDesc}</div>
      </div>
    );
  };

  return (
    <EditorialStage
      id="fig-rf-race"
      label="Lab 1"
      title="Receptive Field Race: Local Ripples vs. Global Attention"
      controls={
        <>
          <button type="button" className="chip-btn primary" onClick={() => setPlaying((p) => !p)}>
            {playing ? <Pause size={11} /> : <Play size={11} />} {playing ? 'Pause' : 'Play'}
          </button>
          <div className="slider-wrap">
            <span>t = <strong>{step}</strong>/8</span>
            <input
              type="range"
              min={1}
              max={8}
              value={step}
              onChange={(e) => {
                setPlaying(false);
                setStep(Number(e.target.value));
              }}
              style={{ width: 120 }}
            />
          </div>
          {hasRealErf && (
            <button
              type="button"
              className={`chip-btn ${showErf ? 'recall-active' : ''}`}
              onClick={() => setShowErf((v) => !v)}
            >
              {showErf ? 'Showing Real ERF' : 'Overlay Real ERF'}
            </button>
          )}
        </>
      }
      caption={
        <>
          <strong>Try this:</strong> Click anywhere on any photograph to drop the amber{' '}
          <strong>Source Cue</strong>, then drag the dark <strong>Target Sensor</strong> ring to a
          distant part of the object. Scrub <code>t = 1..8</code> to compare when each architecture
          connects them.{' '}
          {hasRealErf && 'Toggle Overlay Real ERF to see actual PyTorch gradient sensitivity |∂h_t[8,8]/∂x|.'}
          <br />
          <MathDrawerTrigger label="Read exact receptive-field math" title="Receptive Field Growth Formulas">
            <p>
              For an isotropic CNN repeating a depthwise kernel of size <Tex tex="k" /> on a fixed
              grid, the Chebyshev reach grows linearly with loop count <Tex tex="t" />:
            </p>
            <Tex display tex="r_{\text{iso}}(t) = t \cdot \frac{k - 1}{2}" />
            <p>
              With our <Tex tex="k = 5" /> ConvNeXt kernel, each pass adds 2 grid cells on every side
              (<Tex tex="5 \times 5 \to 9 \times 9 \to 13 \times 13 \dots" />). In a Vision
              Transformer, every token attends to every other token on pass 1, giving global reach
              immediately (<Tex tex="t^* = 1" />).
            </p>
          </MathDrawerTrigger>
        </>
      }
    >
      {internals && (
        <div style={{ display: 'flex', gap: 6, marginBottom: 12, alignItems: 'center', overflowX: 'auto' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, textTransform: 'uppercase', marginRight: 4 }}>
            Photo:
          </span>
          {internals.microscopeMeta.slice(0, 6).map((m, i) => (
            <button
              key={m.id}
              type="button"
              className={`thumb-btn ${i === selectedSampleIdx ? 'active' : ''}`}
              onClick={() => setSelectedSampleIdx(i)}
            >
              <img src={`${import.meta.env.BASE_URL}${m.imageUrl}`} alt={m.trueClass} style={{ width: 34, height: 34 }} />
            </button>
          ))}
        </div>
      )}
      <div className="grid-3">
        {FAMILIES.map((f) => (
          <RaceCanvas key={f.key} fam={f} />
        ))}
      </div>
    </EditorialStage>
  );
};
