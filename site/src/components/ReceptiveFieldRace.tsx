import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play, Plus } from 'lucide-react';
import { Act1BenchmarksData, Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { EditorialStage, GuidedMissions, LiveTakeaway, MathDrawerTrigger } from './EditorialChrome';
import { PALETTE, seqRgb } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  internals: Act1InternalsData | null;
  benchmarks: Act1BenchmarksData | null;
}

type FamilyKey = 'iso_cnn' | 'iso_vit' | 'pyr_resnet';

const FAMILIES: {
  key: FamilyKey;
  label: string;
  color: string;
  gridDesc: string;
  ruleDesc: string;
  benchId: string;
  deepId: string;
}[] = [
  {
    key: 'iso_cnn',
    label: 'Looped ConvNeXt CNN',
    color: PALETTE.cnn,
    gridDesc: '16×16×192 isotropic grid',
    ruleDesc: '5×5 kernel (+2 cells each pass)',
    benchId: 'iso_cnn_looped_1x8',
    deepId: 'iso_cnn_deep',
  },
  {
    key: 'iso_vit',
    label: 'Looped Vision Transformer',
    color: PALETTE.vit,
    gridDesc: '16×16 patches (256 tokens)',
    ruleDesc: 'Global attention (all at pass 1)',
    benchId: 'vit_looped',
    deepId: 'vit_deep',
  },
  {
    key: 'pyr_resnet',
    label: 'Pyramidal Looped ResNet',
    color: PALETTE.recall,
    gridDesc: '32→16→8 per-stage loops',
    ruleDesc: '3×3 kernel + stage downsampling',
    benchId: 'pyr_resnet_looped',
    deepId: 'pyr_resnet_normal',
  },
];

function stepRadius(family: FamilyKey, t: number): number {
  if (family === 'iso_vit') return 16;
  if (family === 'iso_cnn') return t * 2;
  let reach = 0;
  for (let s = 1; s <= t; s++) reach += s <= 2 ? 1 : s <= 5 ? 2 : 3;
  return reach;
}

function reachesTarget(family: FamilyKey, src: [number, number], dst: [number, number], t: number): boolean {
  const cheb = Math.max(Math.abs(src[0] - dst[0]), Math.abs(src[1] - dst[1]));
  if (family === 'iso_vit') return t >= 1;
  return cheb <= stepRadius(family, t);
}

function firstConnectStep(family: FamilyKey, src: [number, number], dst: [number, number]): number {
  for (let t = 1; t <= 8; t++) {
    if (reachesTarget(family, src, dst, t)) return t;
  }
  return 9;
}

export const ReceptiveFieldRace: React.FC<Props> = ({ internals, benchmarks }) => {
  const { selectedSampleIdx, setSelectedSampleIdx, markExplored } = useExplainer();
  const [step, setStep] = useState(2);
  const [playing, setPlaying] = useState(false);
  const [source, setSource] = useState<[number, number]>([4, 4]);
  const [target, setTarget] = useState<[number, number]>([12, 11]);
  const [dragPin, setDragPin] = useState<'none' | 'source' | 'target'>('none');
  const [showErf, setShowErf] = useState(false);
  const [showPyramid, setShowPyramid] = useState(false);
  const [activeMission, setActiveMission] = useState<string | undefined>(undefined);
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
  const visibleFamilies = showPyramid ? FAMILIES : FAMILIES.slice(0, 2);
  const chebDist = Math.max(Math.abs(source[0] - target[0]), Math.abs(source[1] - target[1]));
  const cnnTStar = firstConnectStep('iso_cnn', source, target);
  const cnnConnected = reachesTarget('iso_cnn', source, target, step);

  const missions = [
    {
      id: 'far',
      label: 'Opposite corners',
      onClick: () => {
        setPlaying(false);
        setShowErf(false);
        setSource([2, 2]);
        setTarget([13, 13]);
        setStep(2);
        setActiveMission('far');
      },
    },
    {
      id: 'near',
      label: 'Adjacent neighbors',
      onClick: () => {
        setPlaying(false);
        setShowErf(false);
        setSource([7, 7]);
        setTarget([8, 9]);
        setStep(1);
        setActiveMission('near');
      },
    },
    {
      id: 'erf',
      label: 'Theoretical grid vs. gradient ERF',
      onClick: () => {
        setPlaying(false);
        setShowErf(true);
        setStep(4);
        setActiveMission('erf');
      },
    },
  ];

  const RaceCanvas: React.FC<{ fam: (typeof FAMILIES)[number] }> = ({ fam }) => {
    const ref = useRef<HTMLCanvasElement | null>(null);
    const connected = reachesTarget(fam.key, source, target, step);
    const tStar = firstConnectStep(fam.key, source, target);

    useEffect(() => {
      const c = ref.current;
      if (!c) return;
      const ctx = c.getContext('2d');
      if (!ctx) return;
      const S = 320;
      c.width = S;
      c.height = S;
      ctx.clearRect(0, 0, S, S);
      if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);
      else {
        ctx.fillStyle = PALETTE.surfaceSubtle;
        ctx.fillRect(0, 0, S, S);
      }

      const cell = S / 16;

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
              ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.78})`;
              ctx.fillRect(col * ecw, r * ech, ecw + 0.4, ech + 0.4);
            }
          }
        }
        // Label exact center cell [8, 8] where PyTorch measured |dh_t[8,8]/dx|
        const cx = 8.5 * cell;
        const cy = 8.5 * cell;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(cx - 10, cy); ctx.lineTo(cx + 10, cy);
        ctx.moveTo(cx, cy - 10); ctx.lineTo(cx, cy + 10);
        ctx.stroke();
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(cx - 10, cy); ctx.lineTo(cx + 10, cy);
        ctx.moveTo(cx, cy - 10); ctx.lineTo(cx, cy + 10);
        ctx.stroke();

        ctx.fillStyle = 'rgba(21,24,33,0.82)';
        ctx.fillRect(6, 6, 128, 20);
        ctx.fillStyle = '#ffffff';
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.fillText(`center [8,8] · t=${nearT}`, 12, 19);
      } else {
        const rad = stepRadius(fam.key, step);
        for (let r = 0; r < 16; r++) {
          for (let col = 0; col < 16; col++) {
            const d = Math.max(Math.abs(r - source[0]), Math.abs(col - source[1]));
            if (d <= rad) {
              const fade = fam.key === 'iso_vit' ? 0.24 : 0.16 + 0.28 * (1 - d / Math.max(rad, 1));
              ctx.fillStyle =
                fam.key === 'iso_vit'
                  ? `rgba(217,72,43,${fade})`
                  : fam.key === 'pyr_resnet'
                    ? `rgba(21,128,61,${fade})`
                    : `rgba(29,78,216,${fade})`;
              ctx.fillRect(col * cell, r * cell, cell, cell);
            }
          }
        }
        ctx.strokeStyle = 'rgba(255,255,255,0.22)';
        ctx.lineWidth = 0.6;
        for (let i = 1; i < 16; i++) {
          ctx.beginPath(); ctx.moveTo(i * cell, 0); ctx.lineTo(i * cell, S); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(0, i * cell); ctx.lineTo(S, i * cell); ctx.stroke();
        }
        if (fam.key !== 'iso_vit') {
          const r0 = Math.max(0, source[0] - rad);
          const r1 = Math.min(15, source[0] + rad);
          const c0 = Math.max(0, source[1] - rad);
          const c1 = Math.min(15, source[1] + rad);
          ctx.strokeStyle = fam.color;
          ctx.lineWidth = 2.4;
          ctx.strokeRect(c0 * cell + 1, r0 * cell + 1, (c1 - c0 + 1) * cell - 2, (r1 - r0 + 1) * cell - 2);
        }

        // Link line between A and B
        const sx = (source[1] + 0.5) * cell;
        const sy = (source[0] + 0.5) * cell;
        const tx = (target[1] + 0.5) * cell;
        const ty = (target[0] + 0.5) * cell;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(tx, ty);
        ctx.strokeStyle = connected ? '#ffffff' : 'rgba(255,255,255,0.5)';
        ctx.lineWidth = connected ? 2.8 : 1.4;
        ctx.setLineDash(connected ? [] : [5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Pin A (amber Source)
        ctx.beginPath(); ctx.arc(sx, sy, 10, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.ochre; ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2.2; ctx.stroke();
        ctx.fillStyle = '#fff';
        ctx.font = '700 10px "Inter Variable", sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('A', sx, sy + 0.5);

        // Pin B (Target)
        ctx.beginPath(); ctx.arc(tx, ty, 10, 0, Math.PI * 2);
        ctx.fillStyle = connected ? PALETTE.recall : '#151821'; ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2.2; ctx.stroke();
        ctx.fillStyle = '#fff';
        ctx.fillText('B', tx, ty + 0.5);
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
      }
    }, [imgObj, step, source, target, showErf, connected, selectedSampleIdx]);

    const handlePointer = (e: React.PointerEvent<HTMLCanvasElement>, isDown: boolean) => {
      if (showErf) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const col = Math.min(15, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * 16)));
      const row = Math.min(15, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * 16)));
      if (isDown) {
        markExplored('sec-rf');
        const distA = Math.hypot(row - source[0], col - source[1]);
        const distB = Math.hypot(row - target[0], col - target[1]);
        if (distA <= 1.8 && distA <= distB) {
          setDragPin('source');
          e.currentTarget.setPointerCapture(e.pointerId);
        } else if (distB <= 1.8) {
          setDragPin('target');
          e.currentTarget.setPointerCapture(e.pointerId);
        } else {
          setSource([row, col]);
        }
      } else if (dragPin === 'source') {
        setSource([row, col]);
      } else if (dragPin === 'target') {
        setTarget([row, col]);
      }
    };

    const mLoop = benchmarks?.models.find((m) => m.id === fam.benchId);
    const mDeep = benchmarks?.models.find((m) => m.id === fam.deepId);
    const ratio = mDeep && mLoop ? (mDeep.params / Math.max(mLoop.params, 1)).toFixed(1) : null;

    return (
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6 }}>
          <strong style={{ fontSize: 13.2, color: fam.color }}>{fam.label}</strong>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: 10.6,
              fontWeight: 600,
              color: showErf ? PALETTE.inkMuted : connected ? PALETTE.recall : PALETTE.danger,
            }}
          >
            {showErf && fam.key === 'pyr_resnet'
              ? 'theoretical grid only'
              : showErf
                ? 'measured |∂h/∂x|'
                : connected
                  ? `connected at t = ${tStar} ✓`
                  : `unreached (needs t = ${tStar > 8 ? '>8' : tStar})`}
          </span>
        </div>
        <canvas
          ref={ref}
          onPointerDown={(e) => handlePointer(e, true)}
          onPointerMove={(e) => handlePointer(e, false)}
          onPointerUp={() => setDragPin('none')}
          onPointerCancel={() => setDragPin('none')}
          style={{
            display: 'block',
            width: '100%',
            maxWidth: showPyramid ? 320 : 380,
            aspectRatio: '1 / 1',
            border: `1px solid ${PALETTE.borderStrong}`,
            borderRadius: 6,
            cursor: showErf ? 'default' : 'grab',
            touchAction: 'none',
          }}
        />
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            marginTop: 7,
            fontSize: 11,
            color: PALETTE.inkSecondary,
            fontFamily: 'var(--font-mono)',
            fontVariantNumeric: 'tabular-nums',
            maxWidth: showPyramid ? 320 : 380,
          }}
        >
          <span>{fam.gridDesc}</span>
          {ratio && <span>{ratio}× fewer params</span>}
        </div>
        <div style={{ fontSize: 11.4, color: PALETTE.inkMuted, marginTop: 1 }}>{fam.ruleDesc}</div>
      </div>
    );
  };

  return (
    <EditorialStage
      id="fig-rf-race"
      label="Figure 2"
      title="Receptive Field Growth Across Passes"
      controls={
        <div className="ctrl-row">
          <button
            type="button"
            className="chip-btn primary"
            onClick={() => {
              markExplored('sec-rf');
              setPlaying((p) => !p);
            }}
          >
            {playing ? <Pause size={11} /> : <Play size={11} />} {playing ? 'Pause' : 'Play'}
          </button>
          {hasRealErf && (
            <button
              type="button"
              className={`chip-btn ${showErf ? 'recall-active' : ''}`}
              onClick={() => {
                markExplored('sec-rf');
                setShowErf((v) => !v);
              }}
            >
              {showErf ? 'Gradient ERF: On' : 'Show Gradient ERF'}
            </button>
          )}
          <button
            type="button"
            className={`chip-btn ${showPyramid ? 'active' : ''}`}
            onClick={() => setShowPyramid((v) => !v)}
          >
            <Plus size={11} /> {showPyramid ? 'Hide Pyramidal ResNet' : 'Add Pyramidal ResNet'}
          </button>
        </div>
      }
      caption={
        <>
          Amber pin <strong>A</strong> and dark/green pin <strong>B</strong> are draggable on either grid. The shaded region shows the cells reachable from A at pass <code>t</code> on the shared 16×16 isotropic grid; use <strong>Add Pyramidal ResNet</strong> to compare per-stage 32→16→8 looping.
          <br />
          <MathDrawerTrigger label="Show receptive field equations" title="Receptive Field Growth Formulas">
            <p>
              For an isotropic CNN repeating a depthwise kernel of size <Tex tex="k" /> on a fixed grid, the Chebyshev radius grows linearly with pass count <Tex tex="t" />:
            </p>
            <Tex display tex="r_{\text{iso}}(t) = t \cdot \frac{k - 1}{2}" />
            <p>
              With <Tex tex="k = 5" />, each pass adds 2 grid cells on every side (<Tex tex="5 \times 5 \to 9 \times 9 \to 13 \times 13 \dots" />). A Vision Transformer lets every patch attend to every other patch on pass 1 (<Tex tex="t^* = 1" />).
            </p>
          </MathDrawerTrigger>
        </>
      }
    >
      <GuidedMissions missions={missions} activeId={activeMission} sectionId="sec-rf" />

      {/* Photo Strip + Step Pills */}
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 14 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
            Pass t:
          </span>
          <div className="step-pills">
            {[1, 2, 3, 4, 5, 6, 7, 8].map((t) => (
              <button
                key={t}
                type="button"
                className={`step-pill ${step === t ? 'active' : ''}`}
                onClick={() => {
                  markExplored('sec-rf');
                  setPlaying(false);
                  setStep(t);
                }}
              >
                {t}
              </button>
            ))}
          </div>
        </div>

        {internals && (
          <div style={{ display: 'flex', gap: 5, alignItems: 'center', overflowX: 'auto' }}>
            {internals.microscopeMeta.slice(0, 6).map((m, i) => (
              <button
                key={m.id}
                type="button"
                className={`thumb-btn ${i === selectedSampleIdx ? 'active' : ''}`}
                onClick={() => setSelectedSampleIdx(i)}
                title={m.trueClass}
              >
                <img src={`${import.meta.env.BASE_URL}${m.imageUrl}`} alt={m.trueClass} style={{ width: 32, height: 32 }} />
              </button>
            ))}
          </div>
        )}
      </div>

      <div className={showPyramid ? 'grid-3' : 'grid-2'}>
        {visibleFamilies.map((f) => (
          <RaceCanvas key={f.key} fam={f} />
        ))}
      </div>

      <LiveTakeaway tone={showErf ? 'viridian' : cnnConnected ? 'blue' : 'terracotta'}>
        {showErf ? (
          <>
            Measured PyTorch gradient magnitude <strong>|∂hₜ[8,8]/∂x|</strong> with respect to center cell [8, 8]. Although the theoretical receptive field expands across the grid, gradient sensitivity remains concentrated on the object and central neighborhood.
          </>
        ) : (
          <>
            Pins <strong>A</strong> and <strong>B</strong> are <strong>{chebDist} grid cells apart</strong> (Chebyshev distance). Looped ViT connects them on <strong>pass 1</strong> through global self-attention. Looped CNN expands by 2 cells per pass and reaches pin B at <strong>pass {cnnTStar > 8 ? '>8' : cnnTStar}</strong> ({cnnConnected ? 'connected' : `unreached at t = ${step}`}).
          </>
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
