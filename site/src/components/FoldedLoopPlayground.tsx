import React, { useEffect, useRef, useState } from 'react';
import { Layers, MoveHorizontal, Pause, Play, Repeat, StepForward } from 'lucide-react';
import { Act1BenchmarksData, Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import {
  EditorialStage,
  GuidedMissions,
  LiveTakeaway,
  MathDrawerTrigger,
  ProbMeters,
} from './EditorialChrome';
import { PALETTE, seqRgb } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  internals: Act1InternalsData | null;
  benchmarks: Act1BenchmarksData | null;
}

const LAYER_COLORS = [
  '#93c5fd',
  '#7bb4fa',
  '#60a5fa',
  '#4592f6',
  '#3b82f6',
  '#2563eb',
  '#1d4ed8',
  '#1e3a8a',
];

export const FoldedLoopPlayground: React.FC<Props> = ({ internals, benchmarks }) => {
  const { selectedSampleIdx, setSelectedSampleIdx, markExplored } = useExplainer();
  const [folded, setFolded] = useState(true);
  const [step, setStep] = useState(8);
  const [playing, setPlaying] = useState(false);
  const [modelKey, setModelKey] = useState<'iso_cnn_looped_1x8' | 'vit_looped'>('iso_cnn_looped_1x8');
  const [photoView, setPhotoView] = useState<'step' | 'curtain'>('curtain');
  const [curtain, setCurtain] = useState(0.48);
  const [dragging, setDragging] = useState(false);
  const [activeMission, setActiveMission] = useState<string | undefined>(undefined);
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);

  const boxRef = useRef<HTMLDivElement | null>(null);
  const stepCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const leftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rightCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((s) => (s >= 8 ? 1 : s + 1));
    }, 620);
    return () => window.clearInterval(id);
  }, [playing]);

  const meta = internals?.microscopeMeta[selectedSampleIdx];
  const entry = internals?.models[modelKey]?.samples[selectedSampleIdx];

  useEffect(() => {
    if (!meta) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => setImgObj(img);
    img.src = `${import.meta.env.BASE_URL}${meta.imageUrl}`;
  }, [meta?.imageUrl]);

  const drawOverlay = (canvas: HTMLCanvasElement | null, stepIdx: number, tone: 'blue' | 'terracotta' | 'viridian') => {
    if (!canvas || !entry) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const S = 296;
    canvas.width = S;
    canvas.height = S;
    ctx.clearRect(0, 0, S, S);
    if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);

    const map =
      entry.spatialLogitTrue?.[stepIdx] ??
      entry.energyMaps[Math.min(stepIdx, entry.energyMaps.length - 1)];
    if (!map) return;
    const h = map.length;
    const w = map[0].length;
    const cw = S / w;
    const ch = S / h;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const v = Math.max(0, Math.min(1, map[r][c]));
        const [rr, gg, bb] = seqRgb(v, tone);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.56})`;
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }
    }
  };

  useEffect(() => {
    if (photoView === 'step') {
      drawOverlay(stepCanvasRef.current, Math.min(step - 1, 7), modelKey === 'vit_looped' ? 'terracotta' : 'viridian');
    } else {
      drawOverlay(leftCanvasRef.current, 0, 'terracotta');
      drawOverlay(rightCanvasRef.current, 7, 'viridian');
    }
  }, [imgObj, entry, step, photoView, modelKey]);

  const updateCurtain = (clientX: number) => {
    const el = boxRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    setCurtain(Math.min(0.95, Math.max(0.05, (clientX - rect.left) / rect.width)));
  };

  const mDeep = benchmarks?.models.find((m) => m.id === (modelKey === 'vit_looped' ? 'vit_deep' : 'iso_cnn_deep'));
  const mLoop = benchmarks?.models.find((m) => m.id === modelKey);
  const deepParamsM = mDeep ? mDeep.params / 1e6 : modelKey === 'vit_looped' ? 3.01 : 2.92;
  const loopParamsM = mLoop ? mLoop.params / 1e6 : modelKey === 'vit_looped' ? 0.48 : 0.81;
  const savedRatio = (deepParamsM / Math.max(loopParamsM, 0.01)).toFixed(1);
  const accent = modelKey === 'vit_looped' ? PALETTE.vit : PALETTE.cnn;

  const sMeta = entry?.stepsMeta[Math.min(step - 1, Math.max(0, (entry?.stepsMeta.length ?? 1) - 1))];
  const m1 = entry?.stepsMeta[0];
  const m8 = entry?.stepsMeta[7] ?? entry?.stepsMeta[entry.stepsMeta.length - 1];
  const ok1 = m1 && meta ? m1.predIdx === meta.trueLabel : false;
  const ok8 = m8 && meta ? m8.predIdx === meta.trueLabel : false;
  const okCur = sMeta && meta ? sMeta.predIdx === meta.trueLabel : false;
  const isFlipped = !ok1 && ok8;

  const missions = [
    {
      id: 'fold',
      label: 'Fold 8 layers into 1 shared block',
      onClick: () => {
        setFolded(true);
        setPhotoView('step');
        setStep(1);
        setPlaying(true);
        setActiveMission('fold');
      },
    },
    {
      id: 'curtain',
      label: 'Compare pass 1 vs. pass 8 flip',
      onClick: () => {
        setPlaying(false);
        setSelectedSampleIdx(1);
        setModelKey('iso_cnn_looped_1x8');
        setFolded(true);
        setPhotoView('curtain');
        setCurtain(0.5);
        setStep(8);
        setActiveMission('curtain');
      },
    },
    {
      id: 'vit',
      label: 'Try Looped ViT on the same photo',
      onClick: () => {
        setPlaying(false);
        setSelectedSampleIdx(1);
        setModelKey('vit_looped');
        setFolded(true);
        setPhotoView('curtain');
        setStep(8);
        setActiveMission('vit');
      },
    },
  ];

  const takeawayText = (() => {
    if (!meta || !m1 || !m8 || !sMeta) return 'Loading trained model predictions on real Imagenette photographs...';
    if (!folded) {
      return (
        <>
          In <strong>unrolled mode</strong>, each of the 8 passes uses its own separate box of learned weights
          ({deepParamsM.toFixed(2)}M parameters total). Click <strong>Fold into 1 Block</strong> to reuse a single set of weights 8 times.
        </>
      );
    }
    if (isFlipped) {
      return (
        <>
          On <strong>{meta.trueClass}</strong>, one shared {modelKey === 'vit_looped' ? 'ViT' : 'CNN'} block starts off wrong at pass 1 (
          <strong>{m1.predClass}</strong> {(m1.top3[0].prob * 100).toFixed(0)}%) and revises its own features into the right answer by pass 8 (
          <strong>{m8.predClass}</strong> {(m8.top3[0].prob * 100).toFixed(0)}%) using{' '}
          <strong>{savedRatio}× fewer stored weights</strong>.
        </>
      );
    }
    return (
      <>
        At pass <strong>t = {step}</strong>, the single shared block predicts{' '}
        <strong>{sMeta.predClass}</strong> ({(sMeta.top3[0].prob * 100).toFixed(0)}%) on{' '}
        <strong>{meta.trueClass}</strong>. Pick a photo marked <strong>flip</strong> below to watch pass 1 and pass 8 disagree.
      </>
    );
  })();

  return (
    <EditorialStage
      id="fig-fold"
      label="Lab 1"
      title="Fold 8 Layers Into 1 Shared Block & Watch a Prediction Evolve"
      controls={
        <div className="ctrl-row">
          <div className="seg-group" role="tablist" aria-label="Architecture mode">
            <button
              type="button"
              className={`seg-btn ${!folded ? 'active' : ''}`}
              onClick={() => {
                markExplored('sec-fold');
                setFolded(false);
              }}
            >
              <Layers size={11} style={{ marginRight: 4, verticalAlign: -1 }} />
              8 Separate Layers
            </button>
            <button
              type="button"
              className={`seg-btn ${folded ? 'active' : ''}`}
              onClick={() => {
                markExplored('sec-fold');
                setFolded(true);
              }}
            >
              <Repeat size={11} style={{ marginRight: 4, verticalAlign: -1 }} />
              1 Shared Block × 8
            </button>
          </div>
          <button
            type="button"
            className="chip-btn primary"
            onClick={() => {
              markExplored('sec-fold');
              setPhotoView('step');
              setPlaying(false);
              setStep((s) => (s >= 8 ? 1 : s + 1));
            }}
          >
            <StepForward size={12} /> Step +1
          </button>
          <button
            type="button"
            className="chip-btn"
            onClick={() => {
              markExplored('sec-fold');
              setPhotoView('step');
              setPlaying((p) => !p);
            }}
          >
            {playing ? <Pause size={11} /> : <Play size={11} />} {playing ? 'Pause' : 'Auto-play'}
          </button>
        </div>
      }
      caption={
        <>
          Green patches show where the model already finds evidence for <strong>{meta?.trueClass ?? 'the true class'}</strong> before pooling into one final answer.
          Notice that folding changes <strong>stored memory</strong> ({deepParamsM.toFixed(2)}M → {loopParamsM.toFixed(2)}M), not the number of passes (8).
          <br />
          <MathDrawerTrigger label="Peek at the loop equation" title="Unrolled vs. Looped Update">
            <p>
              A standard 8-layer network applies eight different weight sets{' '}
              <Tex tex="\theta_1, \theta_2, \dots, \theta_8" />:
            </p>
            <Tex display tex="h_t = f_{\theta_t}(h_{t-1})" />
            <p>
              A looped network reuses one shared weight set <Tex tex="\theta" /> and anchors every pass back to the entry features{' '}
              <Tex tex="x_0" /> from the stem:
            </p>
            <Tex display tex="h_t = f_{\theta}(h_{t-1},\, x_0), \qquad t = 1, \dots, 8" />
          </MathDrawerTrigger>
        </>
      }
    >
      <GuidedMissions missions={missions} activeId={activeMission} sectionId="sec-fold" />

      <div className="grid-aside" style={{ alignItems: 'start', gap: 28 }}>
        {/* Left: Interactive Fold Diagram + Step Pills + Memory vs Time Bars */}
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 8 }}>
            <strong style={{ fontSize: 13 }}>
              {folded ? 'Looped Architecture (1 reusable block)' : 'Standard Deep Network (8 distinct blocks)'}
            </strong>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: folded ? accent : PALETTE.deep }}>
              {folded ? `${savedRatio}× fewer weights` : 'full unique depth'}
            </span>
          </div>

          <div
            style={{
              background: PALETTE.paperTop,
              border: `1px solid ${PALETTE.border}`,
              borderRadius: 8,
              padding: '14px 12px 10px',
            }}
          >
            <svg viewBox="0 0 560 210" style={{ width: '100%', height: 'auto', display: 'block' }} aria-label="Architecture diagram">
              <defs>
                <marker id="fold-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill={accent} />
                </marker>
                <marker id="fold-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill={PALETTE.recall} />
                </marker>
                <marker id="fold-arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
                </marker>
              </defs>

              {/* Entry Photo Stem */}
              <rect x="14" y="76" width="66" height="54" rx="7" fill="#ecfdf5" stroke={PALETTE.recall} strokeWidth="1.6" />
              <text x="47" y="99" textAnchor="middle" fontSize="11" fontWeight="700" fill={PALETTE.recall}>Stem</text>
              <text x="47" y="115" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="#166534">x₀ grid</text>

              {!folded ? (
                /* Unrolled 8 separate layers */
                <>
                  <line x1="80" y1="103" x2="100" y2="103" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#fold-arr-gray)" />
                  {Array.from({ length: 8 }, (_, i) => {
                    const bx = 104 + i * 47;
                    const isCur = i + 1 === step;
                    const isPast = i + 1 < step;
                    return (
                      <g
                        key={i}
                        onClick={() => {
                          markExplored('sec-fold');
                          setPlaying(false);
                          setStep(i + 1);
                        }}
                        style={{ cursor: 'pointer' }}
                      >
                        <rect
                          x={bx}
                          y={isCur ? 68 : 76}
                          width={38}
                          height={isCur ? 70 : 54}
                          rx="6"
                          fill={isCur ? accent : isPast ? LAYER_COLORS[i] : '#e2e8f0'}
                          stroke={isCur ? PALETTE.ink : '#94a3b8'}
                          strokeWidth={isCur ? 2 : 1}
                        />
                        <text
                          x={bx + 19}
                          y={102}
                          textAnchor="middle"
                          fontSize="10.5"
                          fontWeight="700"
                          fontFamily="var(--font-mono)"
                          fill={isCur || (isPast && i >= 3) ? '#ffffff' : PALETTE.ink}
                        >
                          L{i + 1}
                        </text>
                        <text
                          x={bx + 19}
                          y={116}
                          textAnchor="middle"
                          fontSize="8.6"
                          fontFamily="var(--font-mono)"
                          fill={isCur || (isPast && i >= 3) ? '#eff6ff' : '#475569'}
                        >
                          θ{i + 1}
                        </text>
                        {i < 7 && (
                          <line x1={bx + 38} y1="103" x2={bx + 45} y2="103" stroke="#64748b" strokeWidth="1.3" />
                        )}
                      </g>
                    );
                  })}
                  <line x1="472" y1="103" x2="492" y2="103" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#fold-arr-gray)" />
                  <text x="288" y="34" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={PALETTE.deep}>
                    8 different weight matrices (θ₁ ... θ₈) stored in memory
                  </text>
                  <text x="288" y="172" textAnchor="middle" fontSize="10.5" fill={PALETTE.inkMuted}>
                    Each box sees the signal once, then passes it to the next distinct box.
                  </text>
                </>
              ) : (
                /* Folded 1 Shared Block with Feedback Loop + x0 Anchor Wire */
                <>
                  {/* Main entry arrow to shared block */}
                  <line x1="80" y1="103" x2="206" y2="103" stroke={PALETTE.recall} strokeWidth="2" markerEnd="url(#fold-arr-green)" />
                  <text x="143" y="94" textAnchor="middle" fontSize="9.8" fontFamily="var(--font-mono)" fill={PALETTE.recall} fontWeight="600">
                    initial h₀ = x₀
                  </text>

                  {/* Green x0 anchor wire under the block */}
                  <path
                    d="M 47 130 L 47 174 L 285 174 L 285 144"
                    fill="none"
                    stroke={PALETTE.recall}
                    strokeWidth="2"
                    strokeDasharray="5 3"
                    markerEnd="url(#fold-arr-green)"
                  />
                  <rect x="116" y="162" width="136" height="22" rx="11" fill="#ecfdf5" stroke="#86efac" />
                  <text x="184" y="176.5" textAnchor="middle" fontSize="9.8" fontWeight="600" fill={PALETTE.recall}>
                    x₀ photo anchor (every pass)
                  </text>

                  {/* The single shared block */}
                  <rect
                    x="212"
                    y="68"
                    width="146"
                    height="70"
                    rx="11"
                    fill={modelKey === 'vit_looped' ? '#fff4f1' : '#eff6ff'}
                    stroke={accent}
                    strokeWidth="2.4"
                  />
                  <text x="285" y="96" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={accent}>
                    Shared Block fθ
                  </text>
                  <text x="285" y="114" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill={PALETTE.inkSecondary}>
                    {modelKey === 'vit_looped' ? 'Self-Attention + MLP' : '5×5 ConvNeXt + MLP'}
                  </text>
                  <text x="285" y="129" textAnchor="middle" fontSize="9.6" fontFamily="var(--font-mono)" fill={accent} fontWeight="600">
                    Pass {step} of 8 active
                  </text>

                  {/* Feedback loop arc over the top */}
                  <path
                    d="M 358 90 C 402 90, 404 26, 285 26 C 166 26, 168 90, 206 90"
                    fill="none"
                    stroke={accent}
                    strokeWidth="2.4"
                    markerEnd="url(#fold-arr)"
                  />
                  <rect x="217" y="14" width="136" height="23" rx="11.5" fill={accent} />
                  <text x="285" y="29.5" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fontWeight="600" fill="#ffffff">
                    recycle hₜ₋₁ → hₜ
                  </text>

                  {/* Exit arrow to Head */}
                  <line x1="358" y1="108" x2="492" y2="108" stroke="#64748b" strokeWidth="1.8" markerEnd="url(#fold-arr-gray)" />
                  <text x="427" y="99" textAnchor="middle" fontSize="9.8" fontFamily="var(--font-mono)" fill={PALETTE.inkSecondary}>
                    read guess at t={step}
                  </text>
                </>
              )}

              {/* Classifier Head */}
              <rect x="496" y="76" width="52" height="54" rx="7" fill="#f8fafc" stroke={PALETTE.ink} strokeWidth="1.5" />
              <text x="522" y="99" textAnchor="middle" fontSize="10.5" fontWeight="700" fill={PALETTE.ink}>Head</text>
              <text x="522" y="114" textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill={PALETTE.inkMuted}>10 cls</text>
            </svg>
          </div>

          {/* Clickable Step Pills */}
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginTop: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
                Jump to pass:
              </span>
              <div className="step-pills">
                {[1, 2, 3, 4, 5, 6, 7, 8].map((t) => (
                  <button
                    key={t}
                    type="button"
                    className={`step-pill ${modelKey === 'vit_looped' ? 'vit' : ''} ${step === t ? 'active' : ''}`}
                    onClick={() => {
                      markExplored('sec-fold');
                      setPlaying(false);
                      setPhotoView('step');
                      setStep(t);
                    }}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Memory vs Thinking Time Visual Bars */}
          <div className="grid-2" style={{ gap: 16, marginTop: 16, paddingTop: 14, borderTop: `1px solid ${PALETTE.border}` }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                <span style={{ color: PALETTE.inkSecondary, fontWeight: 500 }}>Memory (stored weights)</span>
                <strong className="tabular" style={{ fontFamily: 'var(--font-mono)', color: folded ? accent : PALETTE.deep }}>
                  {(folded ? loopParamsM : deepParamsM).toFixed(2)}M
                </strong>
              </div>
              <div className="prob-track" style={{ height: 9 }}>
                <div
                  className="prob-fill"
                  style={{
                    width: `${Math.min(100, ((folded ? loopParamsM : deepParamsM) / Math.max(deepParamsM, 0.1)) * 100)}%`,
                    background: folded ? accent : PALETTE.deep,
                  }}
                />
              </div>
              <div style={{ fontSize: 10.8, color: PALETTE.inkMuted, marginTop: 3 }}>
                {folded ? `${savedRatio}× smaller than unrolled 8-layer model` : 'Stores 8 separate copies of the block weights'}
              </div>
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                <span style={{ color: PALETTE.inkSecondary, fontWeight: 500 }}>Thinking time (passes run)</span>
                <strong className="tabular" style={{ fontFamily: 'var(--font-mono)', color: PALETTE.ink }}>
                  {step} / 8 passes
                </strong>
              </div>
              <div className="prob-track" style={{ height: 9 }}>
                <div
                  className="prob-fill"
                  style={{
                    width: `${(step / 8) * 100}%`,
                    background: PALETTE.ochre,
                  }}
                />
              </div>
              <div style={{ fontSize: 10.8, color: PALETTE.inkMuted, marginTop: 3 }}>
                Looping saves weights in memory, not compute steps
              </div>
            </div>
          </div>
        </div>

        {/* Right: Real Photo Output (Step View OR Draggable Split Curtain) + Live Top-3 Probability Bars */}
        <div className="panel-rule-left">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, gap: 8, flexWrap: 'wrap' }}>
            <div className="seg-group" role="tablist" aria-label="Choose model">
              <button
                type="button"
                className={`seg-btn ${modelKey === 'iso_cnn_looped_1x8' ? 'active' : ''}`}
                style={{ fontSize: 11, padding: '2px 7px 4px' }}
                onClick={() => {
                  markExplored('sec-fold');
                  setModelKey('iso_cnn_looped_1x8');
                }}
              >
                Looped CNN
              </button>
              <button
                type="button"
                className={`seg-btn vit ${modelKey === 'vit_looped' ? 'active' : ''}`}
                style={{ fontSize: 11, padding: '2px 7px 4px' }}
                onClick={() => {
                  markExplored('sec-fold');
                  setModelKey('vit_looped');
                }}
              >
                Looped ViT
              </button>
            </div>
            <div className="seg-group" role="tablist" aria-label="Overlay view">
              <button
                type="button"
                className={`seg-btn ${photoView === 'curtain' ? 'active' : ''}`}
                style={{ fontSize: 10.8, padding: '2px 6px 4px' }}
                onClick={() => setPhotoView('curtain')}
              >
                Curtain 1 vs 8
              </button>
              <button
                type="button"
                className={`seg-btn ${photoView === 'step' ? 'active' : ''}`}
                style={{ fontSize: 10.8, padding: '2px 6px 4px' }}
                onClick={() => setPhotoView('step')}
              >
                Pass t={step}
              </button>
            </div>
          </div>

          {!internals || !meta || !entry || !sMeta || !m1 || !m8 ? (
            <div style={{ padding: 24, fontSize: 12.5, color: PALETTE.inkMuted }}>Loading real model predictions...</div>
          ) : (
            <>
              {photoView === 'curtain' ? (
                <div
                  ref={boxRef}
                  onPointerDown={(e) => {
                    markExplored('sec-fold');
                    setDragging(true);
                    e.currentTarget.setPointerCapture(e.pointerId);
                    updateCurtain(e.clientX);
                  }}
                  onPointerMove={(e) => {
                    if (dragging) updateCurtain(e.clientX);
                  }}
                  onPointerUp={() => setDragging(false)}
                  onPointerCancel={() => setDragging(false)}
                  style={{
                    position: 'relative',
                    width: '100%',
                    maxWidth: 310,
                    aspectRatio: '1 / 1',
                    margin: '0 auto',
                    cursor: 'ew-resize',
                    userSelect: 'none',
                    touchAction: 'none',
                    border: `1px solid ${PALETTE.borderStrong}`,
                    borderRadius: 6,
                    overflow: 'hidden',
                  }}
                  aria-label="Drag curtain to compare pass 1 and pass 8"
                >
                  <canvas ref={rightCanvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block' }} />
                  <div style={{ position: 'absolute', inset: 0, clipPath: `inset(0 ${(1 - curtain) * 100}% 0 0)` }}>
                    <canvas ref={leftCanvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block' }} />
                  </div>
                  <div
                    style={{
                      position: 'absolute',
                      top: 0,
                      bottom: 0,
                      left: `${curtain * 100}%`,
                      width: 2,
                      background: '#ffffff',
                      boxShadow: '0 0 0 1px rgba(21,24,33,0.45)',
                      transform: 'translateX(-1px)',
                      pointerEvents: 'none',
                    }}
                  >
                    <div
                      style={{
                        position: 'absolute',
                        top: '50%',
                        left: '50%',
                        transform: 'translate(-50%, -50%)',
                        width: 28,
                        height: 28,
                        borderRadius: '50%',
                        background: '#ffffff',
                        border: `1.5px solid ${PALETTE.ink}`,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                      }}
                    >
                      <MoveHorizontal size={13} color={PALETTE.ink} />
                    </div>
                  </div>
                  <span style={{ position: 'absolute', top: 6, left: 6, background: 'rgba(21,24,33,0.82)', color: '#fff', fontFamily: 'var(--font-mono)', fontSize: 9.8, padding: '2px 6px', borderRadius: 4 }}>
                    t = 1
                  </span>
                  <span style={{ position: 'absolute', top: 6, right: 6, background: 'rgba(21,128,61,0.9)', color: '#fff', fontFamily: 'var(--font-mono)', fontSize: 9.8, padding: '2px 6px', borderRadius: 4 }}>
                    t = 8
                  </span>
                </div>
              ) : (
                <div style={{ position: 'relative', width: '100%', maxWidth: 310, aspectRatio: '1 / 1', margin: '0 auto', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, overflow: 'hidden' }}>
                  <canvas ref={stepCanvasRef} style={{ width: '100%', height: '100%', display: 'block' }} />
                  <span style={{ position: 'absolute', top: 6, left: 6, background: okCur ? 'rgba(21,128,61,0.9)' : 'rgba(185,28,28,0.88)', color: '#fff', fontFamily: 'var(--font-mono)', fontSize: 10, padding: '2px 7px', borderRadius: 4 }}>
                    Pass t = {step} {okCur ? '✓' : '✗'}
                  </span>
                </div>
              )}

              {/* Live Top-3 Probability Bars */}
              <div style={{ marginTop: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10.6, fontFamily: 'var(--font-mono)', color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
                  <span>True: {meta.trueClass}</span>
                  <span>{photoView === 'curtain' ? 'Pass 8 Probabilities' : `Pass ${step} Probabilities`}</span>
                </div>
                {photoView === 'curtain' && (
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.4, marginTop: 4, paddingBottom: 5, borderBottom: `1px solid ${PALETTE.border}`, fontVariantNumeric: 'tabular-nums' }}>
                    <span style={{ color: ok1 ? PALETTE.recall : PALETTE.danger, fontWeight: 600 }}>
                      t=1: {m1.predClass} {(m1.top3[0].prob * 100).toFixed(0)}% {ok1 ? '✓' : '✗'}
                    </span>
                    <span style={{ color: ok8 ? PALETTE.recall : PALETTE.danger, fontWeight: 600 }}>
                      t=8: {m8.predClass} {(m8.top3[0].prob * 100).toFixed(0)}% {ok8 ? '✓' : '✗'}
                    </span>
                  </div>
                )}
                <ProbMeters
                  compact
                  accent={accent}
                  entries={(photoView === 'curtain' ? m8 : sMeta).top3.map((item) => ({
                    label: item.className,
                    prob: item.prob,
                    isTrue: item.classIdx === meta.trueLabel,
                  }))}
                />
              </div>

              {/* Synced photo strip */}
              <div style={{ display: 'flex', gap: 5, marginTop: 10, overflowX: 'auto', paddingBottom: 2 }}>
                {internals.microscopeMeta.slice(0, 6).map((m, i) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`thumb-btn ${i === selectedSampleIdx ? 'active' : ''}`}
                    onClick={() => {
                      markExplored('sec-fold');
                      setSelectedSampleIdx(i);
                    }}
                    title={`Select ${m.trueClass} across the whole guide`}
                  >
                    <img src={`${import.meta.env.BASE_URL}${m.imageUrl}`} alt={m.trueClass} style={{ width: 38, height: 38 }} />
                    {m.isFlipCandidate && <span className="flip-pip">flip</span>}
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
      </div>

      <LiveTakeaway tone={isFlipped ? 'viridian' : modelKey === 'vit_looped' ? 'terracotta' : 'blue'}>
        {takeawayText}
      </LiveTakeaway>
    </EditorialStage>
  );
};
