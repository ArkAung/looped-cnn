import React, { useMemo, useRef, useState } from 'react';
import { Eye, PenLine } from 'lucide-react';
import { Act1BenchmarksData, Act1CompareData, Act1InternalsData, LoopingTransitions } from '../types/data';
import { EditorialStage, MathDrawerTrigger } from './EditorialChrome';
import { PALETTE } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  internals: Act1InternalsData | null;
  benchmarks: Act1BenchmarksData | null;
  compare: Act1CompareData | null;
}

type XrayTab = 'illusion' | 'reality';

export const ExtrapolationForensicsLab: React.FC<Props> = ({ internals, benchmarks, compare }) => {
  const [revealed, setRevealed] = useState(false);
  const [sketchPts, setSketchPts] = useState<[number, number][]>([]);
  const [drawing, setDrawing] = useState(false);
  const [calA, setCalA] = useState(1);
  const [calB, setCalB] = useState(8);
  const [transModel, setTransModel] = useState<'iso_cnn_looped_1x8' | 'vit_looped' | 'stabilized'>('iso_cnn_looped_1x8');
  const [xray, setXray] = useState<XrayTab>('reality');
  const [showStabilized, setShowStabilized] = useState(true);
  const [hoverCka, setHoverCka] = useState<[number, number] | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const cnn = internals?.loopingMore['iso_cnn_looped_1x8'];
  const vit = internals?.loopingMore['vit_looped'];
  const stab = compare?.stabilizedSweep;
  const steps = cnn?.steps ?? vit?.steps ?? [];

  const W = 720;
  const H = 290;
  const pad = { l: 54, r: 24, t: 32, b: 44 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const maxT = steps.length > 0 ? steps[steps.length - 1] : 24;
  const trainT = internals?.trainSteps ?? 8;

  const yMin = 0.52;
  const yMax = 0.92;
  const sx = (t: number) => pad.l + ((t - 1) / Math.max(maxT - 1, 1)) * plotW;
  const sy = (v: number) => pad.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const linePath = (arr: number[], limit = arr.length) =>
    arr
      .slice(0, limit)
      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${sx(i + 1).toFixed(1)} ${sy(v).toFixed(1)}`)
      .join(' ');

  const addSketchPoint = (e: React.PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * W;
    const y = ((e.clientY - rect.top) / rect.height) * H;
    if (x < sx(trainT) || x > W - pad.r || y < pad.t || y > H - pad.b) return;
    setSketchPts((prev) => {
      const next = [...prev.filter((p) => p[0] < x - 4 || p[0] > x + 4), [x, y] as [number, number]];
      return next.sort((a, b) => a[0] - b[0]);
    });
  };

  // Caliper transition lookup
  const calSteps = cnn?.caliperSteps ?? [1, 8, 16, 24];
  const activeSweep = transModel === 'stabilized' && stab ? stab : transModel === 'vit_looped' ? vit : cnn;
  const nearestCal = (t: number) =>
    calSteps.reduce((b, k) => (Math.abs(k - t) < Math.abs(b - t) ? k : b), calSteps[0]);
  const sA = nearestCal(Math.min(calA, calB - 1));
  const sB = nearestCal(Math.max(calB, sA + 1));

  const trans: LoopingTransitions | undefined = useMemo(() => {
    if (!activeSweep) return undefined;
    if (activeSweep.transitionsGrid?.[`${sA}->${sB}`]) {
      return activeSweep.transitionsGrid[`${sA}->${sB}`];
    }
    if (sA === 1 && sB === 8) return activeSweep.transitions_1_to_8;
    if (sA === 8 && sB === 16) return activeSweep.transitions_8_to_16;
    return activeSweep.transitions_8_to_24 ?? activeSweep.transitions_1_to_8;
  }, [activeSweep, sA, sB]);

  // Real honest dynamics arrays (fall back cleanly to v1 substepNorms if v2 pending)
  const cnnNorms = cnn?.stateNorm ?? internals?.models['iso_cnn_looped_1x8']?.substepNorms.map((s) => s.hIn);
  const cnnDelta = cnn?.absDelta ?? internals?.models['iso_cnn_looped_1x8']?.substepNorms.map((s) => s.scaledDelta);
  const cnnRel = cnn?.relResidual ?? benchmarks?.models.find((m) => m.id === 'iso_cnn_looped_1x8')?.dynamics.relResiduals;
  const vitRel = vit?.relResidual ?? benchmarks?.models.find((m) => m.id === 'vit_looped')?.dynamics.relResiduals;
  const cnnEffX0 = cnn?.effectiveX0Share;
  const stabEffX0 = stab?.effectiveX0Share;
  const cka = benchmarks?.models.find((m) => m.id === 'iso_cnn_looped_1x8')?.dynamics.ckaMatrix ?? [];

  if (!internals || !cnn || !vit) {
    return (
      <EditorialStage label="Lab 5" title="Extrapolation Forensics & the Fixed-Point Illusion">
        <div style={{ color: PALETTE.inkMuted, fontSize: 13 }}>Loading full validation sweep...</div>
      </EditorialStage>
    );
  }

  return (
    <EditorialStage
      id="fig-extrapolation"
      label="Lab 5"
      title="Extrapolation Forensics: Sketch Your Prediction, Then Uncover Linear Ray Drift"
      controls={
        <div className="ctrl-row">
          {!revealed ? (
            <button type="button" className="chip-btn primary" onClick={() => setRevealed(true)}>
              <Eye size={11} /> Reveal Real t = 9..{maxT} Data
            </button>
          ) : (
            <button
              type="button"
              className="chip-btn"
              onClick={() => {
                setRevealed(false);
                setSketchPts([]);
              }}
            >
              <PenLine size={11} /> Reset Sketch
            </button>
          )}
          {stab && (
            <button
              type="button"
              className={`chip-btn ${showStabilized ? 'recall-active' : ''}`}
              onClick={() => setShowStabilized((v) => !v)}
            >
              {showStabilized ? 'Showing Stabilized Fix' : 'Overlay Stabilized Fix'}
            </button>
          )}
        </div>
      }
      caption={
        <>
          <strong>Why the crash happens:</strong> In standard unrolled training without pre-normalizing{' '}
          <code>h</code> before recall concatenation, <code>‖hₜ‖₂</code> grows linearly every pass
          while <code>‖Δhₜ‖₂</code> stays flat. The ratio <code>‖Δhₜ‖ / ‖hₜ‖</code> still drops as{' '}
          <code>1/t</code>, creating the illusion of fixed-point convergence even as fresh{' '}
          <code>x₀</code> recall gets drowned out.
          <br />
          <MathDrawerTrigger label="Why 1/t mimics convergence" title="The Fixed-Point Illusion Proof">
            <p>Suppose every loop step adds a nearly constant nonzero residual vector of length <Tex tex="c" />:</p>
            <Tex display tex="\|h_t - h_{t-1}\|_2 \approx c, \qquad \|h_t\|_2 \approx t \cdot c" />
            <p>Then the relative residual falls to zero even though the state never stops moving:</p>
            <Tex display tex="\frac{\|h_t - h_{t-1}\|_2}{\|h_t\|_2} \approx \frac{1}{t} \to 0" />
            <p>
              Simultaneously, the effective weight on fixed-norm stem recall <Tex tex="x_0" /> inside
              unnormalized <Tex tex="[h_{t-1};\, x_0]" /> shrinks as <Tex tex="1/t" />. Normalizing both
              branches (<Tex tex="[\mathrm{LN}(h_{t-1});\, \mathrm{LN}(x_0)]" />) and adding detached
              random warm-up directly targets both causes.
            </p>
          </MathDrawerTrigger>
        </>
      }
    >
      {/* Part 1: Sketch-Before-Reveal Accuracy Curve + Dual Calipers */}
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 8 }}>
        <div style={{ fontSize: 11.6, color: PALETTE.inkSecondary }}>
          {revealed
            ? `Real validation accuracy across all ${cnn.numVal.toLocaleString()} images. Use the calipers below to inspect any t_A → t_B mind-change window.`
            : `Both models trained only up to T = ${trainT}. Sketch your prediction inside the amber zone (t = 9..${maxT}), then click Reveal.`}
        </div>
        <div style={{ display: 'flex', gap: 14, fontSize: 11, fontWeight: 600 }}>
          <span><span className="legend-dot" style={{ background: PALETTE.cnn }} />Looped CNN</span>
          <span><span className="legend-dot" style={{ background: PALETTE.vit }} />Looped ViT</span>
          {stab && showStabilized && <span><span className="legend-dot" style={{ background: PALETTE.recall }} />Stabilized CNN</span>}
        </div>
      </div>

      <div className="grid-aside" style={{ alignItems: 'start', marginBottom: 22 }}>
        <div>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${W} ${H}`}
            style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.surface, cursor: revealed ? 'default' : 'crosshair', touchAction: 'none' }}
            onPointerDown={(e) => {
              if (!revealed) {
                setDrawing(true);
                addSketchPoint(e);
              }
            }}
            onPointerMove={(e) => {
              if (drawing && !revealed) addSketchPoint(e);
            }}
            onPointerUp={() => setDrawing(false)}
          >
            {/* Extrapolation zone */}
            <rect x={sx(trainT)} y={pad.t} width={W - pad.r - sx(trainT)} height={plotH} fill={revealed ? 'rgba(179,116,22,0.06)' : 'rgba(179,116,22,0.12)'} />
            <line x1={sx(trainT)} y1={pad.t} x2={sx(trainT)} y2={H - pad.b} stroke={PALETTE.ochre} strokeDasharray="4 4" strokeWidth={1.3} />
            <text x={sx(trainT) - 6} y={pad.t - 9} textAnchor="end" fontSize={10} fontWeight={600} fill="#8f5b0d" fontFamily="var(--font-mono)">
              T_train = {trainT}
            </text>
            <text x={sx(trainT) + 8} y={pad.t - 9} textAnchor="start" fontSize={10} fill="#8f5b0d" fontFamily="var(--font-mono)">
              {revealed ? `Extrapolated (t > ${trainT})` : 'Sketch prediction here'}
            </text>

            {/* Y Grid */}
            {[0.55, 0.65, 0.75, 0.85].map((yv) => (
              <g key={yv}>
                <line x1={pad.l} y1={sy(yv)} x2={W - pad.r} y2={sy(yv)} stroke="#e5e0d4" />
                <text x={pad.l - 8} y={sy(yv) + 3.5} textAnchor="end" fontSize={10} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                  {(yv * 100).toFixed(0)}%
                </text>
              </g>
            ))}
            {[1, 4, 8, 12, 16, 20, 24].filter((t) => t <= maxT).map((t) => (
              <text key={t} x={sx(t)} y={H - pad.b + 18} textAnchor="middle" fontSize={10} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                {t}
              </text>
            ))}
            <text x={pad.l + plotW / 2} y={H - 8} textAnchor="middle" fontSize={11} fill={PALETTE.inkSecondary}>
              Loop iteration count (t)
            </text>

            {/* Caliper highlights when revealed */}
            {revealed && (
              <>
                <rect x={sx(sA)} y={pad.t} width={Math.max(2, sx(sB) - sx(sA))} height={plotH} fill="rgba(29,78,137,0.06)" />
                <line x1={sx(sA)} y1={pad.t} x2={sx(sA)} y2={H - pad.b} stroke={PALETTE.ink} strokeWidth={1.3} strokeDasharray="2 2" />
                <line x1={sx(sB)} y1={pad.t} x2={sx(sB)} y2={H - pad.b} stroke={PALETTE.ink} strokeWidth={1.3} strokeDasharray="2 2" />
              </>
            )}

            {/* User Sketch Line */}
            {sketchPts.length > 1 && (
              <path
                d={sketchPts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ')}
                fill="none"
                stroke="#8f5b0d"
                strokeWidth={2}
                strokeDasharray="5 4"
              />
            )}

            {/* Real Curves (clipped at T_train until revealed!) */}
            <path d={linePath(cnn.accuracy, revealed ? cnn.accuracy.length : trainT)} fill="none" stroke={PALETTE.cnn} strokeWidth={2.5} />
            <path d={linePath(vit.accuracy, revealed ? vit.accuracy.length : trainT)} fill="none" stroke={PALETTE.vit} strokeWidth={2.5} />
            {stab && showStabilized && revealed && (
              <path d={linePath(stab.accuracy)} fill="none" stroke={PALETTE.recall} strokeWidth={2.5} strokeDasharray="6 3" />
            )}

            {!revealed && (
              <text x={(sx(trainT) + W - pad.r) / 2} y={pad.t + plotH / 2} textAnchor="middle" fontSize={12} fill="#8f5b0d" opacity={0.8}>
                Click &amp; drag here to sketch your guess
              </text>
            )}
          </svg>
        </div>

        {/* Caliper Transition Panel */}
        <div className="panel-rule-left">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <span style={{ fontSize: 12, fontWeight: 600 }}>Caliper Mind-Change Flow</span>
            <div className="seg-group">
              <button type="button" className={`seg-btn ${transModel === 'iso_cnn_looped_1x8' ? 'active' : ''}`} style={{ fontSize: 10.2, padding: '2px 6px' }} onClick={() => setTransModel('iso_cnn_looped_1x8')}>CNN</button>
              <button type="button" className={`seg-btn vit ${transModel === 'vit_looped' ? 'active' : ''}`} style={{ fontSize: 10.2, padding: '2px 6px' }} onClick={() => setTransModel('vit_looped')}>ViT</button>
              {stab && <button type="button" className={`seg-btn viridian ${transModel === 'stabilized' ? 'active' : ''}`} style={{ fontSize: 10.2, padding: '2px 6px' }} onClick={() => setTransModel('stabilized')}>Fix</button>}
            </div>
          </div>
          <label className="slider-wrap" style={{ width: '100%', justifyContent: 'space-between', marginBottom: 6 }}>
            <span>From t_A = <strong>{sA}</strong></span>
            <input type="range" min={1} max={maxT - 1} value={calA} onChange={(e) => { setRevealed(true); setCalA(Number(e.target.value)); }} style={{ width: 120 }} />
          </label>
          <label className="slider-wrap" style={{ width: '100%', justifyContent: 'space-between', marginBottom: 12 }}>
            <span>To t_B = <strong>{sB}</strong></span>
            <input type="range" min={2} max={maxT} value={calB} onChange={(e) => { setRevealed(true); setCalB(Number(e.target.value)); }} style={{ width: 120 }} />
          </label>

          {revealed && trans ? (
            <div style={{ fontVariantNumeric: 'tabular-nums' }}>
              <div style={{ display: 'flex', height: 16, border: `1px solid ${PALETTE.borderStrong}`, marginBottom: 10 }}>
                {[
                  { v: trans.stayedRight, c: PALETTE.recall },
                  { v: trans.wrongToRight, c: PALETTE.cnn },
                  { v: trans.rightToWrong, c: PALETTE.vit },
                  { v: trans.stayedWrong, c: '#d4cfc2' },
                ].map((s, i) => (
                  <div key={i} style={{ width: `${(s.v / Math.max(activeSweep?.numVal ?? 1, 1)) * 100}%`, background: s.c }} />
                ))}
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px 10px', fontSize: 11.4 }}>
                <span><span className="legend-dot" style={{ background: PALETTE.cnn }} />Fixed: <strong>+{trans.wrongToRight}</strong></span>
                <span><span className="legend-dot" style={{ background: PALETTE.vit }} />Broken: <strong>−{trans.rightToWrong}</strong></span>
                <span><span className="legend-dot" style={{ background: PALETTE.recall }} />Stayed ✓: <strong>{trans.stayedRight}</strong></span>
                <span><span className="legend-dot" style={{ background: '#d4cfc2' }} />Stayed ✗: <strong>{trans.stayedWrong}</strong></span>
              </div>
            </div>
          ) : (
            <div style={{ fontSize: 11.6, color: PALETTE.inkMuted }}>
              Reveal the curve to inspect exact fixed vs. broken image counts between any two steps.
            </div>
          )}
        </div>
      </div>

      {/* Part 2: The Fixed-Point Illusion X-Ray */}
      <div style={{ borderTop: `1px solid ${PALETTE.borderStrong}`, paddingTop: 18 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <div style={{ fontSize: 13, fontWeight: 600 }}>
            Dynamical Systems X-Ray: Convergence Illusion vs. Linear Ray Drift
          </div>
          <div className="seg-group">
            <button type="button" className={`seg-btn ${xray === 'illusion' ? 'active' : ''}`} onClick={() => setXray('illusion')}>
              What Looks Like Convergence (‖Δh‖/‖h‖)
            </button>
            <button type="button" className={`seg-btn vit ${xray === 'reality' ? 'active' : ''}`} onClick={() => setXray('reality')}>
              What Actually Happens (‖h‖, ‖Δh‖, x₀%)
            </button>
          </div>
        </div>

        <div className="grid-aside" style={{ alignItems: 'start' }}>
          <div>
            {xray === 'illusion' ? (
              <svg viewBox="0 0 560 200" style={{ width: '100%', height: 'auto', display: 'block' }}>
                {[0, 0.25, 0.5].map((yv) => {
                  const y = 22 + (1 - yv / 0.55) * 145;
                  return (
                    <g key={yv}>
                      <line x1={48} y1={y} x2={540} y2={y} stroke="#e5e0d4" />
                      <text x={42} y={y + 3} textAnchor="end" fontSize={10} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">{yv.toFixed(2)}</text>
                    </g>
                  );
                })}
                {cnnRel && (
                  <path
                    d={cnnRel.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(48 + (i / Math.max(cnnRel.length - 1, 1)) * 492).toFixed(1)} ${(22 + (1 - Math.min(0.55, v) / 0.55) * 145).toFixed(1)}`).join(' ')}
                    fill="none"
                    stroke={PALETTE.cnn}
                    strokeWidth={2.4}
                  />
                )}
                {vitRel && (
                  <path
                    d={vitRel.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(48 + (i / Math.max(vitRel.length - 1, 1)) * 492).toFixed(1)} ${(22 + (1 - Math.min(0.55, v) / 0.55) * 145).toFixed(1)}`).join(' ')}
                    fill="none"
                    stroke={PALETTE.vit}
                    strokeWidth={2.4}
                  />
                )}
                {hoverCka && [hoverCka[0], hoverCka[1]].map((hi, k) => (
                  <line
                    key={k}
                    x1={48 + (hi / 15) * 492}
                    y1={22}
                    x2={48 + (hi / 15) * 492}
                    y2={167}
                    stroke={PALETTE.ink}
                    strokeDasharray="3 3"
                    strokeWidth={1.1}
                  />
                ))}
                <text x={294} y={190} textAnchor="middle" fontSize={10.5} fill={PALETTE.inkSecondary}>
                  Relative residual ‖hₜ − hₜ₋₁‖₂ / ‖hₜ‖₂ decays as 1/t even while states diverge
                </text>
              </svg>
            ) : (
              <div className="grid-2" style={{ gap: 16 }}>
                {/* Norm Growth & Flat Delta */}
                <svg viewBox="0 0 320 190" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <text x={160} y={13} textAnchor="middle" fontSize={10.5} fontWeight={600} fill={PALETTE.ink}>
                    Linear State Growth ‖hₜ‖₂ vs. Flat ‖Δhₜ‖₂
                  </text>
                  {cnnNorms && cnnDelta && (() => {
                    const maxV = Math.max(...cnnNorms, 10) * 1.1;
                    const len = cnnNorms.length;
                    const px = (i: number) => 42 + (i / Math.max(len - 1, 1)) * 265;
                    const py = (v: number) => 28 + (1 - v / maxV) * 132;
                    return (
                      <>
                        {[0, 0.5, 1].map((u) => (
                          <g key={u}>
                            <line x1={42} y1={py(u * maxV)} x2={307} y2={py(u * maxV)} stroke="#e5e0d4" />
                            <text x={37} y={py(u * maxV) + 3} textAnchor="end" fontSize={9} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                              {(u * maxV).toFixed(0)}
                            </text>
                          </g>
                        ))}
                        <path d={cnnNorms.map((v, i) => `${i === 0 ? 'M' : 'L'} ${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.cnn} strokeWidth={2.2} />
                        <path d={cnnDelta.map((v, i) => `${i === 0 ? 'M' : 'L'} ${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.ochre} strokeWidth={2.2} />
                        <text x={px(len - 1)} y={py(cnnNorms[len - 1]) - 5} textAnchor="end" fontSize={9.2} fill={PALETTE.cnn} fontFamily="var(--font-mono)">‖hₜ‖₂</text>
                        <text x={px(len - 1)} y={py(cnnDelta[len - 1]) - 5} textAnchor="end" fontSize={9.2} fill={PALETTE.ochre} fontFamily="var(--font-mono)">‖Δhₜ‖₂</text>
                      </>
                    );
                  })()}
                  <text x={174} y={182} textAnchor="middle" fontSize={9.5} fill={PALETTE.inkSecondary}>Loop step (t)</text>
                </svg>

                {/* Effective x0 Recall Share Drowning */}
                <svg viewBox="0 0 320 190" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <text x={160} y={13} textAnchor="middle" fontSize={10.5} fontWeight={600} fill={PALETTE.ink}>
                    Effective x₀ Recall Share Over Time
                  </text>
                  {[0, 0.25, 0.5, 0.75].map((u) => {
                    const y = 28 + (1 - u / 0.75) * 132;
                    return (
                      <g key={u}>
                        <line x1={42} y1={y} x2={307} y2={y} stroke="#e5e0d4" />
                        <text x={37} y={y + 3} textAnchor="end" fontSize={9} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                          {(u * 100).toFixed(0)}%
                        </text>
                      </g>
                    );
                  })}
                  {cnnEffX0 ? (
                    <path
                      d={cnnEffX0.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(42 + (i / Math.max(cnnEffX0.length - 1, 1)) * 265).toFixed(1)} ${(28 + (1 - v / 0.75) * 132).toFixed(1)}`).join(' ')}
                      fill="none"
                      stroke={PALETTE.vit}
                      strokeWidth={2.2}
                    />
                  ) : (
                    <text x={174} y={96} textAnchor="middle" fontSize={9.5} fill={PALETTE.inkMuted}>Pending v2 telemetry</text>
                  )}
                  {stabEffX0 && (
                    <path
                      d={stabEffX0.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(42 + (i / Math.max(stabEffX0.length - 1, 1)) * 265).toFixed(1)} ${(28 + (1 - v / 0.75) * 132).toFixed(1)}`).join(' ')}
                      fill="none"
                      stroke={PALETTE.recall}
                      strokeWidth={2.2}
                      strokeDasharray="5 3"
                    />
                  )}
                  <text x={174} y={182} textAnchor="middle" fontSize={9.5} fill={PALETTE.inkSecondary}>
                    Red: unnormalized [h, x₀] · Green: pre-norm [LN(h), LN(x₀)]
                  </text>
                </svg>
              </div>
            )}
          </div>

          {/* Cross-linked Linear CKA Matrix */}
          <div className="panel-rule-left">
            <div style={{ fontSize: 11.4, fontWeight: 600, marginBottom: 4 }}>
              Linear CKA Matrix (hover to link tᵢ, tⱼ)
            </div>
            {cka.length > 0 ? (
              <div
                style={{ display: 'grid', gridTemplateColumns: `repeat(${cka.length}, 1fr)`, gap: 1, maxWidth: 200 }}
                onMouseLeave={() => setHoverCka(null)}
              >
                {cka.flatMap((row, i) =>
                  row.map((val, j) => (
                    <div
                      key={`${i}-${j}`}
                      onMouseEnter={() => setHoverCka([i, j])}
                      style={{
                        aspectRatio: '1/1',
                        background: `rgba(29,78,137,${Math.max(0.06, val)})`,
                      }}
                      title={`CKA(t=${i + 1}, t=${j + 1}) = ${val.toFixed(3)}`}
                    />
                  ))
                )}
              </div>
            ) : null}
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginTop: 6, fontVariantNumeric: 'tabular-nums' }}>
              {hoverCka
                ? `CKA(t=${hoverCka[0] + 1}, t=${hoverCka[1] + 1}) = ${cka[hoverCka[0]]?.[hoverCka[1]]?.toFixed(3)}`
                : 'Hover any cell to compare two steps'}
            </div>
          </div>
        </div>
      </div>
    </EditorialStage>
  );
};
