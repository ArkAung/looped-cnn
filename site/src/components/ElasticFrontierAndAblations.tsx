import React, { useMemo, useState } from 'react';
import { Act1AblationsData, Act1BenchmarksData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';
import { EditorialStage, LiveTakeaway, MathDrawerTrigger } from './EditorialChrome';
import { PALETTE } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  benchmarks: Act1BenchmarksData | null;
  ablations: Act1AblationsData | null;
}

function modelColor(id: string): string {
  if (id.includes('vit_looped')) return PALETTE.vit;
  if (id.includes('vit_deep')) return PALETTE.vitDeep;
  if (id.includes('pyr_resnet_looped')) return PALETTE.recall;
  if (id.includes('pyr_resnet_normal')) return PALETTE.pyrNormal;
  if (id.includes('iso_cnn_looped')) return PALETTE.cnn;
  if (id.includes('shallow')) return PALETTE.shallow;
  return PALETTE.deep;
}

export const ElasticFrontierAndAblations: React.FC<Props> = ({ benchmarks, ablations }) => {
  const { markExplored, lang } = useExplainer();
  const [axis, setAxis] = useState<'params' | 'flops'>('params');
  const [tTest, setTTest] = useState(8);
  const [hoveredModel, setHoveredModel] = useState<string | null>(null);
  const [ablTab, setAblTab] = useState<'norm' | 'injection' | 'supervision'>('norm');
  const [hoveredAbl, setHoveredAbl] = useState<string | null>(null);
  const [bnStep, setBnStep] = useState(8);
  const [showLnRef, setShowLnRef] = useState(true);
  const [exitStep, setExitStep] = useState(4);

  const models = benchmarks?.models ?? [];

  const W = 640;
  const H = 265;
  const pad = { l: 56, r: 28, t: 24, b: 44 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const xMax = axis === 'params' ? 7.2 : 4.2;
  const yMin = 0.72;
  const yMax = 0.88;
  const sx = (v: number) => pad.l + (Math.min(xMax, Math.max(0, v)) / xMax) * plotW;
  const sy = (v: number) => pad.t + plotH - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * plotH;

  const scaledPoint = (m: Act1BenchmarksData['models'][number], t: number) => {
    const baseFlopsG = m.flops / 1e9;
    const isLooped = m.kind === 'looped' && m.family !== 'Pyramidal ResNet';
    const xVal = axis === 'params' ? m.params / 1e6 : isLooped ? baseFlopsG * (0.28 + 0.72 * (t / 8)) : baseFlopsG;
    const accArr = m.dynamics.stepAccuracies;
    const yVal = isLooped && accArr.length > 0 ? accArr[Math.min(t - 1, accArr.length - 1)] : m.bestValAcc;
    return { xVal, yVal };
  };

  const ablBase = ablations?.ablations.find((a) => a.id === 'abl_baseline_ln_inj_prog');
  const ablBn = ablations?.ablations.find((a) => a.id === 'abl_batchnorm_trap');
  const ablNoInj = ablations?.ablations.find((a) => a.id === 'abl_no_input_injection');
  const ablFinal = ablations?.ablations.find((a) => a.id === 'abl_final_loss_only');
  const ablStep = ablations?.ablations.find((a) => a.id === 'abl_step_embed');

  const activeAblFocus = useMemo(() => {
    if (ablTab === 'norm') return [ablBase, ablBn].filter(Boolean);
    if (ablTab === 'injection') return [ablBase, ablNoInj].filter(Boolean);
    return [ablBase, ablFinal, ablStep].filter(Boolean);
  }, [ablTab, ablBase, ablBn, ablNoInj, ablFinal, ablStep]);

  const bnMeans = ablBn?.dynamics.actMeans ?? [];
  const bnStds = ablBn?.dynamics.actStds ?? [];
  const meanOfMeans = bnMeans.length ? bnMeans.slice(0, 8).reduce((a, b) => a + b, 0) / Math.min(8, bnMeans.length) : 0;
  const meanOfStds = bnStds.length ? bnStds.slice(0, 8).reduce((a, b) => a + b, 0) / Math.min(8, bnStds.length) : 1;

  const gaussianPath = (mu: number, sigma: number, xMinG: number, xMaxG: number, gw: number, gh: number) => {
    const s = Math.max(sigma, 0.08);
    const pts: string[] = [];
    const peak = 1 / (Math.sqrt(2 * Math.PI) * Math.max(meanOfStds, 0.15));
    for (let i = 0; i <= 60; i++) {
      const x = xMinG + (i / 60) * (xMaxG - xMinG);
      const y = Math.exp(-0.5 * ((x - mu) / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
      const px = (i / 60) * gw;
      const py = gh - 16 - Math.min(1, y / (peak * 1.45)) * (gh - 28);
      pts.push(`${i === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`);
    }
    return pts.join(' ');
  };

  // Unclipped Y-axis (20% to 90%) so final-step-only collapse to 24.8% is honestly visible!
  const ablYMin = 0.20;
  const ablYMax = 0.90;
  const ablSy = (v: number) => 20 + (1 - (Math.max(ablYMin, Math.min(ablYMax, v)) - ablYMin) / (ablYMax - ablYMin)) * 148;
  const ablColors = [PALETTE.cnn, PALETTE.vit, PALETTE.ochre];

  const hoveredRec = models.find((m) => m.id === hoveredModel);
  const hoveredPt = hoveredRec ? scaledPoint(hoveredRec, tTest) : null;

  return (
    <EditorialStage
      id="fig-frontier"
      label="Figure 7"
      title={pick(lang, 'Efficiency Frontier and Training Ablations', 'Efficiency Frontier နဲ့ Training Ablations')}
      controls={
        <div className="ctrl-row">
          <div className="seg-group">
            <button type="button" className={`seg-btn ${axis === 'params' ? 'active' : ''}`} onClick={() => setAxis('params')}>
              X: Params (M)
            </button>
            <button type="button" className={`seg-btn ${axis === 'flops' ? 'active' : ''}`} onClick={() => setAxis('flops')}>
              X: FLOPs (G)
            </button>
          </div>
          <label className="slider-wrap">
            <span>Test loops T = <strong>{tTest}</strong></span>
            <input type="range" min={1} max={12} value={tTest} onChange={(e) => { markExplored('sec-traps'); setTTest(Number(e.target.value)); }} style={{ width: 100 }} />
          </label>
        </div>
      }
      caption={
        <>
          {pick(
            lang,
            <>
              <strong>Stem parameter share:</strong> The isotropic ConvNeXt CNN places <strong>62.3%</strong> of its parameters (502K of 805K) in its 3-layer strided stem, so the 1-block shallow baseline already reaches 83.5% accuracy. The looped ViT places <strong>7.6%</strong> (37K of 485K) in its patch embedding; the remaining 91.9% resides in the shared block.
            </>,
            <>
              <strong>Stem parameter ပါဝင်နှုန်း:</strong> Isotropic ConvNeXt CNN ရဲ့ parameter တွေထဲက <strong>62.3%</strong> (805K ထဲက 502K) ဟာ layer 3 ခုပါတဲ့ strided stem ထဲမှာ ရှိနေတာကြောင့် block 1 ခုတည်းပါတဲ့ shallow baseline တောင် 83.5% accuracy ရနေပါတယ်။ Looped ViT ကတော့ patch embedding ထဲမှာ <strong>7.6%</strong> (485K ထဲက 37K) ပဲ ရှိပြီး ကျန်တဲ့ 91.9% က မျှဝေသုံးတဲ့ block ထဲမှာ ရှိပါတယ်။
            </>
          )}
          <br />
          <MathDrawerTrigger
            label={pick(lang, 'Show progressive loss & FLOPs formula', 'Progressive loss နဲ့ FLOPs ပုံသေနည်း ပြပါ')}
            title={pick(lang, 'Progressive Supervision & FLOPs', 'Progressive Supervision နဲ့ FLOPs')}
          >
            <Tex display tex="\mathcal{L}_{\text{Act1}} = 0.65\,\mathrm{CE}(g(h_T), y) + 0.35 \sum_{t=1}^{T-1} \frac{t}{\sum_{j=1}^{T-1} j}\,\mathrm{CE}(g(h_t), y)" />
            <p>
              {pick(
                lang,
                'Applying the classifier head at every intermediate step keeps early representations decodable for anytime exiting. Without intermediate loss terms, pass-4 accuracy falls from 84.2% to 67.4%, and pass-1 accuracy drops to 24.8%.',
                'ကြားခံ step တိုင်းမှာ classifier head ကို သုံးပေးထားလို့ အစောပိုင်း pass တွေကနေ ကြိုက်တဲ့အချိန် ရပ်ထုတ်လို့ ရနေတာပါ။ ကြားခံ loss မပါရင် pass 4 accuracy က 84.2% ကနေ 67.4% ကို ကျသွားပြီး pass 1 accuracy က 24.8% အထိ ကျသွားပါတယ်။'
              )}
            </p>
            <p>
              {pick(
                lang,
                <>
                  On the FLOPs axis, test-time compute for looped isotropic models is estimated as <code>28% stem + 72% loop × (T / 8)</code> relative to their measured 8-pass GFLOPs.
                </>,
                <>
                  FLOPs ဝင်ရိုးပေါ်မှာ looped isotropic model တွေရဲ့ test-time compute ကို တိုင်းတာထားတဲ့ 8-pass GFLOPs နဲ့ ယှဉ်ပြီး <code>28% stem + 72% loop × (T / 8)</code> လို့ ခန့်မှန်းတွက်ထားပါတယ်။
                </>
              )}
            </p>
          </MathDrawerTrigger>
        </>
      }
    >
      {/* Top: Elastic Frontier Scatter */}
      <div className="grid-aside" style={{ alignItems: 'start', marginBottom: 24 }}>
        <div style={{ position: 'relative' }}>
          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.surface }}>
            {[0.74, 0.78, 0.82, 0.86].map((yv) => (
              <g key={yv}>
                <line x1={pad.l} y1={sy(yv)} x2={W - pad.r} y2={sy(yv)} stroke="#e2e5ee" />
                <text x={pad.l - 8} y={sy(yv) + 3.5} textAnchor="end" fontSize={10} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                  {(yv * 100).toFixed(0)}%
                </text>
              </g>
            ))}
            {(axis === 'params' ? [0, 2, 4, 6] : [0, 1, 2, 3, 4]).map((xv) => (
              <g key={xv}>
                <line x1={sx(xv)} y1={pad.t} x2={sx(xv)} y2={H - pad.b} stroke="#eef1f6" />
                <text x={sx(xv)} y={H - pad.b + 18} textAnchor="middle" fontSize={10} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                  {axis === 'params' ? `${xv}M` : `${xv}G`}
                </text>
              </g>
            ))}
            <text x={pad.l + plotW / 2} y={H - 8} textAnchor="middle" fontSize={11} fill={PALETTE.inkSecondary}>
              {axis === 'params'
                ? pick(lang, 'Stored Parameters (Millions)', 'Params (M)')
                : pick(lang, 'Inference Compute (GFLOPs at selected loop count)', 'FLOPs (G) at selected T')}
            </text>

            {axis === 'flops' &&
              models
                .filter((m) => m.kind === 'looped' && m.family !== 'Pyramidal ResNet')
                .map((m) => {
                  const pts = Array.from({ length: 12 }, (_, i) => {
                    const p = scaledPoint(m, i + 1);
                    return `${i === 0 ? 'M' : 'L'} ${sx(p.xVal).toFixed(1)} ${sy(p.yVal).toFixed(1)}`;
                  }).join(' ');
                  return <path key={`traj-${m.id}`} d={pts} fill="none" stroke={modelColor(m.id)} strokeWidth={1.6} opacity={0.42} strokeDasharray="3 3" />;
                })}

            {(() => {
              const placed = models.map((m) => {
                const { xVal, yVal } = scaledPoint(m, tTest);
                const cx = sx(xVal);
                const cy = sy(yVal);
                const short = m.id
                  .replace('iso_cnn_looped_1x8', 'Loop CNN 1×8')
                  .replace('iso_cnn_looped_2x4', 'Cell CNN 2×4')
                  .replace('iso_cnn_shallow', 'Shallow CNN')
                  .replace('iso_cnn_deep', 'Deep CNN 8×')
                  .replace('pyr_resnet_normal', 'ResNet Normal')
                  .replace('pyr_resnet_looped', 'ResNet Loop')
                  .replace('vit_deep', 'Deep ViT 8×')
                  .replace('vit_looped', 'Loop ViT');
                const w = short.length * 5.7 + 8;
                const h = 13;
                const anchorLeft = cx > W - pad.r - 92;
                return { m, cx, cy, short, col: modelColor(m.id), lx: anchorLeft ? cx - 9 : cx + 9, ly: cy + 3.5, anchor: anchorLeft ? ('end' as const) : ('start' as const), w, h };
              });
              const boxOf = (p: (typeof placed)[number]) => ({
                x0: p.anchor === 'start' ? p.lx - 2 : p.lx - p.w + 2,
                x1: p.anchor === 'start' ? p.lx + p.w - 2 : p.lx + 2,
                y0: p.ly - p.h + 2,
                y1: p.ly + 2,
              });
              for (let iter = 0; iter < 50; iter++) {
                for (let i = 0; i < placed.length; i++) {
                  for (let j = i + 1; j < placed.length; j++) {
                    const a = boxOf(placed[i]);
                    const b = boxOf(placed[j]);
                    const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
                    const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
                    if (ox > -2 && oy > -2) {
                      const pushY = (oy + 3.5) / 2;
                      if (placed[i].ly <= placed[j].ly) {
                        placed[i].ly -= pushY;
                        placed[j].ly += pushY;
                      } else {
                        placed[i].ly += pushY;
                        placed[j].ly -= pushY;
                      }
                      if (ox > 18 && iter === 0 && placed[i].cx < pad.l + plotW * 0.72) {
                        const pick = placed[i].cx <= placed[j].cx ? placed[i] : placed[j];
                        if (pick.cx - pick.w > pad.l + 4) {
                          pick.anchor = 'end';
                          pick.lx = pick.cx - 10;
                        }
                      }
                    }
                  }
                }
                for (const p of placed) p.ly = Math.max(pad.t + 11, Math.min(H - pad.b - 5, p.ly));
              }
              return placed.map((p) => {
                const dist = Math.hypot(p.lx - p.cx, p.ly - 3.5 - p.cy);
                const isHov = hoveredModel === p.m.id;
                return (
                  <g
                    key={p.m.id}
                    onMouseEnter={() => setHoveredModel(p.m.id)}
                    onMouseLeave={() => setHoveredModel(null)}
                    style={{ cursor: 'pointer' }}
                  >
                    {dist > 14 && (
                      <line x1={p.cx} y1={p.cy} x2={p.anchor === 'start' ? p.lx - 2 : p.lx + 2} y2={p.ly - 3.5} stroke={p.col} strokeWidth={0.9} opacity={0.55} />
                    )}
                    <circle cx={p.cx} cy={p.cy} r={isHov ? 8 : p.m.kind === 'looped' ? 6.2 : 4.8} fill={p.col} stroke="#ffffff" strokeWidth={1.8} />
                    <text x={p.lx} y={p.ly} textAnchor={p.anchor} fontSize={9.6} fontWeight={p.m.kind === 'looped' || isHov ? 700 : 500} fill={PALETTE.ink} stroke="#ffffff" strokeWidth={3.2} strokeLinejoin="round" style={{ paintOrder: 'stroke' }}>
                      {p.short}
                    </text>
                  </g>
                );
              });
            })()}
          </svg>
          {hoveredRec && hoveredPt && (
            <div style={{ marginTop: 6, fontSize: 11.6, fontFamily: 'var(--font-mono)', color: PALETTE.inkSecondary, background: PALETTE.paperTop, border: `1px solid ${PALETTE.border}`, borderRadius: 5, padding: '5px 10px' }}>
              <strong>{hoveredRec.label}</strong> · {(hoveredRec.params / 1e6).toFixed(2)}M params · {(hoveredRec.flops / 1e9).toFixed(2)}G base FLOPs · {(hoveredPt.yVal * 100).toFixed(1)}% val acc
            </div>
          )}
        </div>

        <div className="panel-rule-left">
          <div style={{ fontSize: 12.2, fontWeight: 600, marginBottom: 10 }}>
            {pick(lang, 'Stem vs. Shared Block Parameters', 'Stem နဲ့ မျှဝေ block parameter အချိုး')}
          </div>
          {[
            { label: 'Looped ConvNeXt (805K)', stem: 62.3, block: 37.4, col: PALETTE.cnn },
            { label: 'Looped ViT (485K)', stem: 7.6, block: 91.9, col: PALETTE.vit },
          ].map((row) => (
            <div key={row.label} style={{ marginBottom: 14 }}>
              <div style={{ fontSize: 11.4, fontWeight: 600, marginBottom: 4 }}>{row.label}</div>
              <div style={{ display: 'flex', height: 14, borderRadius: 4, overflow: 'hidden', border: `1px solid ${PALETTE.borderStrong}` }}>
                <div style={{ width: `${row.stem}%`, background: PALETTE.shallow }} />
                <div style={{ width: `${row.block}%`, background: row.col }} />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginTop: 3 }}>
                <span>Stem {row.stem}%</span>
                <span>Shared block {row.block}%</span>
              </div>
            </div>
          ))}
          <div style={{ fontSize: 12, color: PALETTE.inkSecondary, lineHeight: 1.54, marginTop: 10 }}>
            {pick(
              lang,
              <>
                Hover any point to inspect parameter count, compute, and validation accuracy. Switching X to <strong>FLOPs (G)</strong> and adjusting <strong>Test loops T</strong> traces accuracy across loop counts.
              </>,
              <>
                အစက်တစ်ခုချင်းစီပေါ် mouse တင်ပြီး parameter အရေအတွက်၊ တွက်ချက်မှုပမာဏနဲ့ validation accuracy ကို စစ်ကြည့်ပါ။ X ဝင်ရိုးကို <strong>FLOPs (G)</strong> ကို ပြောင်းပြီး <strong>Test loops T</strong> ကို ရွှေ့ကြည့်ရင် loop အရေအတွက်အလိုက် accuracy လမ်းကြောင်းကို တွေ့ရပါမယ်။
              </>
            )}
          </div>
        </div>
      </div>

      {/* Bottom: Unclipped Ablations + Contextual Diagnostic Panel */}
      <div style={{ borderTop: `1px solid ${PALETTE.borderStrong}`, paddingTop: 18 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <div style={{ fontSize: 13.4, fontWeight: 600 }}>
            {pick(lang, 'Training Ablations (20% to 90% Scale)', 'Training Ablations (20% ကနေ 90% စကေး)')}
          </div>
          <div className="seg-group">
            <button type="button" className={`seg-btn ${ablTab === 'norm' ? 'active' : ''}`} onClick={() => { setHoveredAbl(null); setAblTab('norm'); }}>
              1. Shared BatchNorm
            </button>
            <button type="button" className={`seg-btn ${ablTab === 'injection' ? 'active' : ''}`} onClick={() => { setHoveredAbl(null); setAblTab('injection'); }}>
              {pick(lang, '2. No x₀ Injection', '2. x₀ Injection မပါ')}
            </button>
            <button type="button" className={`seg-btn ${ablTab === 'supervision' ? 'active' : ''}`} onClick={() => { setHoveredAbl(null); setAblTab('supervision'); }}>
              {pick(lang, '3. Final-Step Loss Only', '3. နောက်ဆုံး pass loss သီးသန့်')}
            </button>
          </div>
        </div>

        <div className="grid-2" style={{ alignItems: 'start' }}>
          {/* Left: Unclipped Accuracy Chart + Interactive Hover Legend Directly Underneath */}
          <div>
            <svg viewBox="0 0 420 202" style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.surface }}>
              {[0.25, 0.45, 0.65, 0.85].map((yv) => {
                const y = ablSy(yv);
                return (
                  <g key={yv}>
                    <line x1={42} y1={y} x2={404} y2={y} stroke="#e2e5ee" />
                    <text x={36} y={y + 3} textAnchor="end" fontSize={9.6} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                      {(yv * 100).toFixed(0)}%
                    </text>
                  </g>
                );
              })}
              {[1, 4, 8, 12, 16].map((t) => (
                <text key={t} x={42 + ((t - 1) / 15) * 362} y={184} textAnchor="middle" fontSize={9.6} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                  {t}
                </text>
              ))}
              {activeAblFocus.map((rec, idx) => {
                if (!rec) return null;
                const accs = rec.dynamics.stepAccuracies;
                const isFocused = hoveredAbl === null || hoveredAbl === rec.id;
                const d = accs
                  .map((v, i) => `${i === 0 ? 'M' : 'L'} ${(42 + (i / Math.max(accs.length - 1, 1)) * 362).toFixed(1)} ${ablSy(v).toFixed(1)}`)
                  .join(' ');
                return (
                  <path
                    key={rec.id}
                    d={d}
                    fill="none"
                    stroke={ablColors[idx % ablColors.length]}
                    strokeWidth={hoveredAbl === rec.id ? 3.4 : 2.3}
                    opacity={isFocused ? 1 : 0.22}
                  />
                );
              })}
              <text x={223} y={197} textAnchor="middle" fontSize={10} fill={PALETTE.inkSecondary}>
                {pick(lang, 'Validation accuracy across passes t = 1..16', 'Validation accuracy (t = 1..16)')}
              </text>
            </svg>

            {/* Interactive Hover Legend Placed Directly Under Accuracy Chart */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 8 }}>
              {activeAblFocus.map((rec, idx) => {
                if (!rec) return null;
                return (
                  <button
                    key={rec.id}
                    type="button"
                    className={`legend-chip ${hoveredAbl === rec.id ? 'active' : ''}`}
                    onMouseEnter={() => setHoveredAbl(rec.id)}
                    onMouseLeave={() => setHoveredAbl(null)}
                    onClick={() => setHoveredAbl((cur) => (cur === rec.id ? null : rec.id))}
                  >
                    <span className="legend-dot" style={{ background: ablColors[idx % ablColors.length] }} />
                    {rec.label} ({(rec.bestValAcc * 100).toFixed(1)}%)
                  </button>
                );
              })}
            </div>
          </div>

          {/* Right: Contextual Diagnostic Panel Matching the Selected Tab */}
          <div className="panel-rule-left">
            {ablTab === 'norm' && (
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 6 }}>
                  <span style={{ fontSize: 12, fontWeight: 600 }}>
                    {pick(
                      lang,
                      `Shared BatchNorm Statistics at t = ${bnStep}`,
                      `pass t = ${bnStep} မှာရှိတဲ့ Shared BatchNorm stats`
                    )}
                  </span>
                  <input type="range" min={1} max={Math.max(1, bnStds.length)} value={bnStep} onChange={(e) => { markExplored('sec-traps'); setBnStep(Number(e.target.value)); }} style={{ width: 110, accentColor: PALETTE.vit }} />
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6, marginBottom: 8 }}>
                  <label
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 6,
                      fontSize: 11.4,
                      color: showLnRef ? PALETTE.recall : PALETTE.inkSecondary,
                      fontWeight: showLnRef ? 600 : 500,
                      cursor: 'pointer',
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={showLnRef}
                      onChange={(e) => {
                        markExplored('sec-traps');
                        setShowLnRef(e.target.checked);
                      }}
                      style={{ accentColor: PALETTE.recall, cursor: 'pointer' }}
                    />
                    <span>{pick(lang, 'Show LayerNorm reference', 'LayerNorm ရည်ညွှန်းမျဉ်း ပြပါ')}</span>
                  </label>
                  {showLnRef && (
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: 9.8, color: PALETTE.recall }}>
                      LN: μ = 0.0, σ = 1.0
                    </span>
                  )}
                </div>
                <svg viewBox="0 0 360 158" style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.paperTop, border: `1px solid ${PALETTE.border}`, borderRadius: 6 }}>
                  <line x1={180} y1={24} x2={180} y2={142} stroke={PALETTE.borderStrong} strokeWidth={0.9} strokeDasharray="2 3" />
                  <path d={gaussianPath(meanOfMeans, meanOfStds, -4, 4, 360, 158)} fill="rgba(185,28,28,0.08)" stroke={PALETTE.danger} strokeWidth={1.8} strokeDasharray="4 3" />
                  {bnStds.length > 0 && (
                    <path d={gaussianPath(bnMeans[bnStep - 1] ?? 0, bnStds[bnStep - 1] ?? 1, -4, 4, 360, 158)} fill="rgba(29,78,216,0.16)" stroke={PALETTE.cnn} strokeWidth={2.2} />
                  )}
                  {showLnRef && (
                    <path d={gaussianPath(0.0, 1.0, -4, 4, 360, 158)} fill="none" stroke={PALETTE.recall} strokeWidth={2.1} strokeDasharray="6 3" />
                  )}
                  <text x={10} y={16} fontSize={9.4} fill={PALETTE.danger} fontFamily="var(--font-mono)">-- Frozen BN (σ={meanOfStds.toFixed(2)})</text>
                  <text x={350} y={16} textAnchor="end" fontSize={9.4} fill={PALETTE.cnn} fontFamily="var(--font-mono)">Pass {bnStep} BN (σ={(bnStds[bnStep - 1] ?? 1).toFixed(2)})</text>
                  {showLnRef && (
                    <text x={180} y={152} textAnchor="middle" fontSize={9.2} fontWeight={600} fill={PALETTE.recall} fontFamily="var(--font-mono)">
                      -- LayerNorm unit normal (μ=0.0, σ=1.0 at every pass)
                    </text>
                  )}
                </svg>
                <p style={{ fontSize: 12, color: PALETTE.inkSecondary, margin: '8px 0 0' }}>
                  {pick(
                    lang,
                    'A single shared BatchNorm averages statistics across all 8 passes into one set of running estimates. At pass 4, accuracy drops from 84.2% to 73.1% (−11.1 pts). LayerNorm re-normalizes each sample independently at every pass, so μ stays at 0.0 and σ stays at 1.0.',
                    'Shared BatchNorm တစ်ခုတည်းက pass 8 ခုလုံးရဲ့ stats တွေကို running estimate တစ်ခုတည်းအဖြစ် ပျမ်းမျှယူလိုက်ပါတယ်။ pass 4 မှာ accuracy က 84.2% ကနေ 73.1% (−11.1 pts) အထိ ကျသွားပါတယ်။ LayerNorm ကတော့ pass တိုင်းမှာ sample တစ်ခုချင်းစီကို သီးခြားစီ ပြန် normalize လုပ်ပေးလို့ μ = 0.0 နဲ့ σ = 1.0 မှာပဲ ဆက်ရှိနေပါတယ်။'
                  )}
                </p>
              </div>
            )}

            {ablTab === 'injection' && ablBase && ablNoInj && (
              <div>
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 10 }}>
                  {pick(
                    lang,
                    'x₀ Injection Impact at Passes 1, 8, and 16',
                    'pass 1၊ 8 နဲ့ 16 မှာ x₀ Injection ရဲ့ သက်ရောက်မှု'
                  )}
                </div>
                {[0, 7, 15].map((i) => {
                  const b = (ablBase.dynamics.stepAccuracies[i] ?? 0) * 100;
                  const n = (ablNoInj.dynamics.stepAccuracies[i] ?? 0) * 100;
                  return (
                    <div key={i} style={{ marginBottom: 12 }}>
                      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, color: PALETTE.inkMuted, marginBottom: 3 }}>
                        Pass t = {i + 1}
                      </div>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                        <div style={{ display: 'grid', gridTemplateColumns: '88px 1fr 44px', alignItems: 'center', gap: 8, fontSize: 11.4 }}>
                          <span style={{ color: PALETTE.cnn, fontWeight: 600 }}>{pick(lang, 'With x₀', 'x₀ ပါ')}</span>
                          <div className="prob-track" style={{ height: 8 }}><div className="prob-fill" style={{ width: `${b}%`, background: PALETTE.cnn }} /></div>
                          <strong className="tabular" style={{ fontFamily: 'var(--font-mono)', textAlign: 'right' }}>{b.toFixed(1)}%</strong>
                        </div>
                        <div style={{ display: 'grid', gridTemplateColumns: '88px 1fr 44px', alignItems: 'center', gap: 8, fontSize: 11.4 }}>
                          <span style={{ color: PALETTE.vit, fontWeight: 600 }}>{pick(lang, 'No x₀', 'x₀ မပါ')}</span>
                          <div className="prob-track" style={{ height: 8 }}><div className="prob-fill" style={{ width: `${n}%`, background: PALETTE.vit }} /></div>
                          <strong className="tabular" style={{ fontFamily: 'var(--font-mono)', textAlign: 'right' }}>{n.toFixed(1)}%</strong>
                        </div>
                      </div>
                    </div>
                  );
                })}
                <p style={{ fontSize: 12, color: PALETTE.inkSecondary, margin: '6px 0 0' }}>
                  {pick(
                    lang,
                    'On 128×128 Imagenette images the accuracy difference is small (−0.5 pts at peak). On 2D mazes in Section 08, removing x₀ causes path tracing to fail.',
                    '128×128 Imagenette ပုံတွေမှာတော့ accuracy ကွာခြားချက်က နည်းပါတယ် (အမြင့်ဆုံးမှာ −0.5 pts)။ အခန်း 08 က 2D maze တွေမှာတော့ x₀ ကို ဖြုတ်လိုက်ရင် လမ်းကြောင်းရှာဖွေမှု ပျက်သွားပါတယ်။'
                  )}
                </p>
              </div>
            )}

            {ablTab === 'supervision' && ablBase && ablFinal && (
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                  <span style={{ fontSize: 12, fontWeight: 600 }}>
                    {pick(
                      lang,
                      `Early-Exit Accuracy (exit at t = ${exitStep})`,
                      `Early-Exit Accuracy (pass t = ${exitStep} မှာ ရပ်ခြင်း)`
                    )}
                  </span>
                  <input type="range" min={1} max={8} value={exitStep} onChange={(e) => { markExplored('sec-traps'); setExitStep(Number(e.target.value)); }} style={{ width: 110 }} />
                </div>
                {(() => {
                  const pProg = (ablBase.dynamics.stepAccuracies[exitStep - 1] ?? 0) * 100;
                  const pFinal = (ablFinal.dynamics.stepAccuracies[exitStep - 1] ?? 0) * 100;
                  return (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 10, padding: '12px 14px', background: PALETTE.paperTop, border: `1px solid ${PALETTE.border}`, borderRadius: 6 }}>
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 3 }}>
                          <strong style={{ color: PALETTE.cnn }}>
                            {pick(lang, 'Progressive Loss (all passes)', 'Progressive Loss (pass အားလုံး)')}
                          </strong>
                          <strong className="tabular" style={{ fontFamily: 'var(--font-mono)' }}>{pProg.toFixed(1)}%</strong>
                        </div>
                        <div className="prob-track" style={{ height: 10 }}><div className="prob-fill" style={{ width: `${pProg}%`, background: PALETTE.cnn }} /></div>
                      </div>
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 3 }}>
                          <strong style={{ color: PALETTE.vit }}>
                            {pick(lang, 'Final-Step Loss Only', 'နောက်ဆုံး pass loss သီးသန့်')}
                          </strong>
                          <strong className="tabular" style={{ fontFamily: 'var(--font-mono)' }}>{pFinal.toFixed(1)}%</strong>
                        </div>
                        <div className="prob-track" style={{ height: 10 }}><div className="prob-fill" style={{ width: `${pFinal}%`, background: PALETTE.vit }} /></div>
                      </div>
                      <div style={{ fontSize: 11.6, color: PALETTE.inkSecondary }}>
                        {pick(lang, `Difference at pass ${exitStep}:`, `pass ${exitStep} မှာ ကွာခြားချက်:`)} <strong>{(pProg - pFinal >= 0 ? '+' : '')}{(pProg - pFinal).toFixed(1)} pts</strong>
                      </div>
                    </div>
                  );
                })()}
              </div>
            )}
          </div>
        </div>
      </div>

      <LiveTakeaway tone={ablTab === 'norm' ? 'danger' : ablTab === 'supervision' ? 'ochre' : 'blue'}>
        {ablTab === 'norm' ? (
          pick(
            lang,
            <>At pass <strong>t = {bnStep}</strong>, the activation spread (σ = <strong>{(bnStds[bnStep - 1] ?? 1).toFixed(2)}</strong>) differs from the shared running estimate (σ = <strong>{meanOfStds.toFixed(2)}</strong>). Per-sample normalization such as LayerNorm avoids this cross-step mismatch.</>,
            <>pass <strong>t = {bnStep}</strong> မှာ activation ပျံ့နှံ့မှု (σ = <strong>{(bnStds[bnStep - 1] ?? 1).toFixed(2)}</strong>) က မျှဝေထားတဲ့ running estimate (σ = <strong>{meanOfStds.toFixed(2)}</strong>) နဲ့ မတူတော့ပါဘူး။ LayerNorm လို sample တစ်ခုချင်း normalize လုပ်တဲ့နည်းက ဒီလို step အချင်းချင်း မကိုက်ညီတဲ့ပြဿနာကို ရှောင်ရှားပေးပါတယ်။</>
          )
        ) : ablTab === 'supervision' ? (
          pick(
            lang,
            <>Without progressive supervision, pass-1 accuracy is <strong>24.8%</strong> on 10 classes vs. <strong>76.7%</strong> with intermediate loss terms. At exit pass <strong>t = {exitStep}</strong>, progressive supervision scores <strong>{((ablBase?.dynamics.stepAccuracies[exitStep - 1] ?? 0) * 100).toFixed(1)}%</strong> vs. <strong>{((ablFinal?.dynamics.stepAccuracies[exitStep - 1] ?? 0) * 100).toFixed(1)}%</strong>.</>,
            <>progressive supervision မပါရင် class 10 ခုမှာ pass 1 accuracy က <strong>24.8%</strong> ပဲ ရှိပြီး ကြားခံ loss ထည့်ထားတဲ့အခါ <strong>76.7%</strong> ရပါတယ်။ exit pass <strong>t = {exitStep}</strong> မှာ progressive supervision က <strong>{((ablBase?.dynamics.stepAccuracies[exitStep - 1] ?? 0) * 100).toFixed(1)}%</strong> ရပြီး နောက်ဆုံး step သီးသန့်က <strong>{((ablFinal?.dynamics.stepAccuracies[exitStep - 1] ?? 0) * 100).toFixed(1)}%</strong> ပဲ ရပါတယ်။</>
          )
        ) : (
          pick(
            lang,
            <>Removing <code>x₀</code> reduces peak Imagenette accuracy by 0.5 pts over 8 passes, because 128×128 classification does not require preserving fine spatial layout across dozens of iterations. Section 08 tests the same ablation on 2D mazes, where repeated boundary access is required.</>,
            <>128×128 အမျိုးအစားခွဲခြားမှုမှာ pass 8 ခုအတွင်း သေးငယ်တဲ့ spatial ဖွဲ့စည်းပုံကို ဆက်ထိန်းထားဖို့ မလိုတာကြောင့် <code>x₀</code> ကို ဖြုတ်လိုက်ရင် အမြင့်ဆုံး Imagenette accuracy က 0.5 pts ပဲ ကျပါတယ်။ အခန်း 08 မှာတော့ ပုံသေ boundary ကို ထပ်ခါတလဲလဲ ပြန်ကြည့်ဖို့ လိုတဲ့ 2D maze တွေပေါ်မှာ ဒီ ablation ကိုပဲ စမ်းသပ်ထားပါတယ်။</>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
