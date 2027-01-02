import React, { useMemo, useRef, useState } from 'react';
import { Eye, PenLine } from 'lucide-react';
import { Act1BenchmarksData, Act1CompareData, Act1InternalsData, LoopingTransitions } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';
import { EditorialStage, LiveTakeaway, MathDrawerTrigger } from './EditorialChrome';
import { PALETTE } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  internals: Act1InternalsData | null;
  benchmarks: Act1BenchmarksData | null;
  compare: Act1CompareData | null;
}

type XrayTab = 'illusion' | 'reality';
type ModelChoice = 'iso_cnn_looped_1x8' | 'vit_looped' | 'stabilized';

export const ExtrapolationForensicsLab: React.FC<Props> = ({ internals, benchmarks, compare }) => {
  const { markExplored, lang } = useExplainer();
  const [revealed, setRevealed] = useState(false);
  const [sketchPts, setSketchPts] = useState<[number, number][]>([]);
  const [drawing, setDrawing] = useState(false);
  const [calIdxA, setCalIdxA] = useState(0);
  const [calIdxB, setCalIdxB] = useState(3);
  const [transModel, setTransModel] = useState<ModelChoice>('iso_cnn_looped_1x8');
  const [tugStep, setTugStep] = useState(8);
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
  const invSy = (y: number) => yMin + ((pad.t + plotH - y) / plotH) * (yMax - yMin);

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

  // Discrete caliper steps (every slider notch maps to a real exported transition!)
  const calSteps = cnn?.caliperSteps ?? [1, 2, 4, 6, 8, 12, 16, 20, 24];
  const safeIdxA = Math.min(calIdxA, Math.max(0, calSteps.length - 2));
  const safeIdxB = Math.max(safeIdxA + 1, Math.min(calIdxB, calSteps.length - 1));
  const sA = calSteps[safeIdxA] ?? 1;
  const sB = calSteps[safeIdxB] ?? 8;

  const activeSweep = transModel === 'stabilized' && stab ? stab : transModel === 'vit_looped' ? vit : cnn;
  const trans: LoopingTransitions | undefined = useMemo(() => {
    if (!activeSweep) return undefined;
    if (activeSweep.transitionsGrid?.[`${sA}->${sB}`]) {
      return activeSweep.transitionsGrid[`${sA}->${sB}`];
    }
    if (sA === 1 && sB === 8) return activeSweep.transitions_1_to_8;
    if (sA === 8 && sB === 16) return activeSweep.transitions_8_to_16;
    return activeSweep.transitions_8_to_24 ?? activeSweep.transitions_1_to_8;
  }, [activeSweep, sA, sB]);

  const cnnNorms = cnn?.stateNorm;
  const cnnDelta = cnn?.absDelta;
  const vitNorms = vit?.stateNorm;
  const stabNorms = stab?.stateNorm;
  const cnnRel = cnn?.relResidual ?? benchmarks?.models.find((m) => m.id === 'iso_cnn_looped_1x8')?.dynamics.relResiduals;
  const vitRel = vit?.relResidual ?? benchmarks?.models.find((m) => m.id === 'vit_looped')?.dynamics.relResiduals;
  const maxRel = Math.max(0.72, ...(cnnRel ?? [0]), ...(vitRel ?? [0])) * 1.06;
  const cnnEffX0 = cnn?.effectiveX0Share;
  const vitEffX0 = vit?.effectiveX0Share;
  const stabEffX0 = stab?.effectiveX0Share;
  const cka = benchmarks?.models.find((m) => m.id === 'iso_cnn_looped_1x8')?.dynamics.ckaMatrix ?? [];

  if (!internals || !cnn || !vit) {
    return (
      <EditorialStage
        label="Figure 6"
        title={pick(lang, 'Extrapolating Past Training Depth (t = 1..24)', 'လေ့ကျင့်ထားတဲ့ depth ထက် ကျော်ပြီး loop ထပ်ပတ်ခြင်း (t = 1..24)')}
      >
        <div style={{ color: PALETTE.inkMuted, fontSize: 13 }}>
          {pick(lang, 'Loading validation sweep...', 'validation sweep ကို တင်နေပါတယ်...')}
        </div>
      </EditorialStage>
    );
  }

  // Sketch vs real comparison at t=24
  const sketchEnd = sketchPts.length > 1 ? Math.max(0, Math.min(1, invSy(sketchPts[sketchPts.length - 1][1]))) : null;
  const cnnEndAcc = cnn.accuracy[cnn.accuracy.length - 1];
  const vitEndAcc = vit.accuracy[vit.accuracy.length - 1];
  const stabEndAcc = stab ? stab.accuracy[stab.accuracy.length - 1] : null;

  // State norm vs. input share readout
  const tugSweep = transModel === 'stabilized' && stab ? stab : transModel === 'vit_looped' ? vit : cnn;
  const tugNormArr = tugSweep.stateNorm ?? [];
  const tugMaxNorm = Math.max(...tugNormArr, 100);
  const tugCurNorm = tugNormArr[Math.min(tugStep - 1, Math.max(0, tugNormArr.length - 1))] ?? 0;
  const tugShareArr = tugSweep.effectiveX0Share ?? [];
  const tugCurShare = tugShareArr[Math.min(tugStep - 1, Math.max(0, tugShareArr.length - 1))] ?? 0.5;

  return (
    <EditorialStage
      id="fig-extrapolation"
      label="Figure 6"
      title={pick(lang, 'Extrapolating Past Training Depth (t = 1..24)', 'လေ့ကျင့်ထားတဲ့ depth ထက် ကျော်ပြီး loop ထပ်ပတ်ခြင်း (t = 1..24)')}
      controls={
        <div className="ctrl-row">
          {!revealed ? (
            <button
              type="button"
              className="chip-btn primary"
              onClick={() => {
                markExplored('sec-extrapolation');
                setRevealed(true);
              }}
            >
              <Eye size={11} />{' '}
              {pick(
                lang,
                `Reveal Measured t = 9..${maxT} Data`,
                `တိုင်းတာထားတဲ့ t = 9..${maxT} ဒေတာကို ဖွင့်ကြည့်ပါ`
              )}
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
              <PenLine size={11} /> {pick(lang, 'Reset Sketch', 'ဆွဲထားတာ ပြန်ဖျက်ပါ')}
            </button>
          )}
          {stab && revealed && (
            <button
              type="button"
              className={`chip-btn ${showStabilized ? 'recall-active' : ''}`}
              onClick={() => setShowStabilized((v) => !v)}
            >
              {showStabilized
                ? pick(lang, 'Stabilized Model: On', 'Stabilized Model: ဖွင့်ထား')
                : pick(lang, 'Show Stabilized Model', 'Stabilized Model ပြပါ')}
            </button>
          )}
        </div>
      }
      caption={
        <>
          {pick(
            lang,
            <>
              <strong>Why accuracy degrades:</strong> Without normalizing <code>h</code> before recall concatenation, <code>‖hₜ‖₂</code> grows linearly with each pass while <code>‖Δhₜ‖₂</code> stays roughly constant. The ratio <code>‖Δhₜ‖ / ‖hₜ‖</code> falls as <code>1/t</code> even though updates remain nonzero, and the fixed-norm <code>x₀</code> recall branch is progressively diluted.
            </>,
            <>
              <strong>accuracy ဘာလို့ ကျသွားလဲ:</strong> recall concatenation မလုပ်ခင် <code>h</code> ကို normalize မလုပ်ထားရင် pass တိုင်းမှာ <code>‖hₜ‖₂</code> က linear ပုံစံနဲ့ ကြီးလာပြီး <code>‖Δhₜ‖₂</code> ကတော့ ကိန်းသေနီးပါး ငြိမ်နေပါတယ်။ update တွေက 0 မဟုတ်သေးပေမဲ့ <code>‖Δhₜ‖ / ‖hₜ‖</code> အချိုးက <code>1/t</code> အတိုင်း ကျဆင်းသွားပြီး norm ပုံသေဖြစ်တဲ့ <code>x₀</code> recall လမ်းကြောင်းရဲ့ အားကို တဖြည်းဖြည်း မှေးမှိန်စေပါတယ်။
            </>
          )}
          <br />
          <MathDrawerTrigger
            label={pick(lang, 'Show 1/t norm-growth derivation', '1/t norm ကြီးထွားပုံ တွက်ချက်မှု ပြပါ')}
            title={pick(lang, '1/t Relative Residual Derivation', '1/t Relative Residual တွက်ချက်မှု')}
          >
            <p>
              {pick(
                lang,
                <>Suppose each loop step adds a roughly constant nonzero residual vector of norm <Tex tex="c" />:</>,
                <>loop step တိုင်းက norm <Tex tex="c" /> ရှိတဲ့ 0 မဟုတ်တဲ့ residual vector တစ်ခုကို ပုံသေနီးပါး ပေါင်းထည့်နေတယ်လို့ ယူဆကြည့်ပါ:</>
              )}
            </p>
            <Tex display tex="\|h_t - h_{t-1}\|_2 \approx c, \qquad \|h_t\|_2 \approx t \cdot c" />
            <p>
              {pick(
                lang,
                'Then the relative residual approaches zero even though the per-step update remains nonzero:',
                'အဲဒီအခါ step တစ်ခုချင်းစီရဲ့ update က 0 မဟုတ်သေးပေမဲ့ relative residual က 0 ဆီကို ချဉ်းကပ်သွားပါတယ်:'
              )}
            </p>
            <Tex display tex="\frac{\|h_t - h_{t-1}\|_2}{\|h_t\|_2} \approx \frac{1}{t} \to 0" />
            <p>
              {pick(
                lang,
                <>
                  At the same time, the effective weight on the fixed-norm stem input <Tex tex="x_0" /> inside unnormalized <Tex tex="[h_{t-1};\, x_0]" /> shrinks as <Tex tex="1/t" />. Normalizing both branches (<Tex tex="[\mathrm{LN}(h_{t-1});\, \mathrm{LN}(x_0)]" />) and adding detached random warm-up addresses both effects.
                </>,
                <>
                  တစ်ပြိုင်နက်တည်းမှာ normalize မလုပ်ထားတဲ့ <Tex tex="[h_{t-1};\, x_0]" /> ထဲက norm ပုံသေဖြစ်တဲ့ stem input <Tex tex="x_0" /> ရဲ့ သက်ရောက်မှု weight ကလည်း <Tex tex="1/t" /> အတိုင်း လျော့နည်းသွားပါတယ်။ လမ်းကြောင်းနှစ်ခုလုံးကို normalize လုပ်ပြီး (<Tex tex="[\mathrm{LN}(h_{t-1});\, \mathrm{LN}(x_0)]" />) detached random warm-up ထည့်ပေးလိုက်တာက ဒီပြဿနာနှစ်ခုလုံးကို ဖြေရှင်းပေးပါတယ်။
                </>
              )}
            </p>
          </MathDrawerTrigger>
        </>
      }
    >
      {/* Top Sketch vs Reveal + Prediction Flips */}
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 8 }}>
        <div style={{ fontSize: 12.2, color: PALETTE.inkSecondary }}>
          {revealed
            ? pick(
                lang,
                `Validation accuracy across all ${cnn.numVal.toLocaleString()} Imagenette images.`,
                `Imagenette validation ${cnn.numVal.toLocaleString()} ပုံလုံးပေါ်က accuracy ရလဒ်။`
              )
            : pick(
                lang,
                `Both models were trained up to pass ${trainT}. Sketch an extrapolation curve across passes 9 to ${maxT}, then reveal the measured data.`,
                `model နှစ်ခုလုံးကို pass ${trainT} အထိပဲ လေ့ကျင့်ထားပါတယ်။ pass 9 ကနေ ${maxT} အတွင်း ဘယ်လို ဆက်ဖြစ်မလဲ ခန့်မှန်းပြီး ဆွဲကြည့်ပါ၊ ပြီးမှ တကယ်တိုင်းတာထားတဲ့ ဒေတာကို ဖွင့်ကြည့်ပါ။`
              )}
        </div>
        <div style={{ display: 'flex', gap: 14, fontSize: 11.4, fontWeight: 600 }}>
          <span><span className="legend-dot" style={{ background: PALETTE.cnn }} />Looped CNN</span>
          <span><span className="legend-dot" style={{ background: PALETTE.vit }} />Looped ViT</span>
          {stab && showStabilized && revealed && <span><span className="legend-dot" style={{ background: PALETTE.recall }} />Stabilized Model</span>}
        </div>
      </div>

      {revealed && sketchEnd !== null && (
        <div
          style={{
            padding: '8px 12px',
            background: PALETTE.paperTop,
            border: `1px solid ${PALETTE.border}`,
            borderRadius: 6,
            fontSize: 12,
            marginBottom: 12,
            fontVariantNumeric: 'tabular-nums',
          }}
        >
          {pick(
            lang,
            <>
              <strong>Sketch vs. measurement at t = {maxT}:</strong> Sketched curve ended at{' '}
              <strong>{(sketchEnd * 100).toFixed(0)}%</strong>. Measured Looped CNN dropped to{' '}
              <strong style={{ color: PALETTE.cnn }}>{(cnnEndAcc * 100).toFixed(1)}%</strong> (
              {((cnnEndAcc - cnn.accuracy[7]) * 100).toFixed(1)} pts), Looped ViT dropped to{' '}
              <strong style={{ color: PALETTE.vit }}>{(vitEndAcc * 100).toFixed(1)}%</strong> (
              {((vitEndAcc - vit.accuracy[7]) * 100).toFixed(1)} pts)
              {stabEndAcc !== null && (
                <>
                  , and Stabilized Model scored{' '}
                  <strong style={{ color: PALETTE.recall }}>{(stabEndAcc * 100).toFixed(1)}%</strong> (
                  {((stabEndAcc - stab!.accuracy[7]) * 100).toFixed(1)} pts)
                </>
              )}.
            </>,
            <>
              <strong>t = {maxT} မှာ ခန့်မှန်းဆွဲချက်နဲ့ တကယ့်တိုင်းတာချက် နှိုင်းယှဉ်ချက်:</strong> ဆွဲထားတဲ့မျဉ်းက{' '}
              <strong>{(sketchEnd * 100).toFixed(0)}%</strong> မှာ ဆုံးပါတယ်။ တိုင်းတာချက်အရ Looped CNN က{' '}
              <strong style={{ color: PALETTE.cnn }}>{(cnnEndAcc * 100).toFixed(1)}%</strong> (
              {((cnnEndAcc - cnn.accuracy[7]) * 100).toFixed(1)} pts) ကို ကျသွားပြီး Looped ViT က{' '}
              <strong style={{ color: PALETTE.vit }}>{(vitEndAcc * 100).toFixed(1)}%</strong> (
              {((vitEndAcc - vit.accuracy[7]) * 100).toFixed(1)} pts) ကို ကျသွားပါတယ်
              {stabEndAcc !== null && (
                <>
                  ၊ Stabilized Model ကတော့{' '}
                  <strong style={{ color: PALETTE.recall }}>{(stabEndAcc * 100).toFixed(1)}%</strong> (
                  {((stabEndAcc - stab!.accuracy[7]) * 100).toFixed(1)} pts) ရရှိပါတယ်
                </>
              )}။
            </>
          )}
        </div>
      )}

      <div className="grid-aside" style={{ alignItems: 'start', marginBottom: 22 }}>
        <div>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${W} ${H}`}
            style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.surface, cursor: revealed ? 'default' : 'crosshair', touchAction: 'none' }}
            onPointerDown={(e) => {
              if (!revealed) {
                markExplored('sec-extrapolation');
                setDrawing(true);
                e.currentTarget.setPointerCapture(e.pointerId);
                addSketchPoint(e);
              }
            }}
            onPointerMove={(e) => {
              if (drawing && !revealed) addSketchPoint(e);
            }}
            onPointerUp={() => setDrawing(false)}
            onPointerCancel={() => setDrawing(false)}
          >
            <rect x={sx(trainT)} y={pad.t} width={W - pad.r - sx(trainT)} height={plotH} fill={revealed ? 'rgba(180,83,9,0.05)' : 'rgba(180,83,9,0.11)'} />
            <line x1={sx(trainT)} y1={pad.t} x2={sx(trainT)} y2={H - pad.b} stroke={PALETTE.ochre} strokeDasharray="4 4" strokeWidth={1.4} />
            <text x={sx(trainT) - 6} y={pad.t - 9} textAnchor="end" fontSize={10} fontWeight={600} fill={PALETTE.ochre} fontFamily="var(--font-mono)">
              Trained to {trainT}
            </text>
            <text x={sx(trainT) + 8} y={pad.t - 9} textAnchor="start" fontSize={10} fill={PALETTE.ochre} fontFamily="var(--font-mono)">
              {revealed ? `Unseen depth (t > ${trainT})` : 'Sketch area'}
            </text>

            {[0.55, 0.65, 0.75, 0.85].map((yv) => (
              <g key={yv}>
                <line x1={pad.l} y1={sy(yv)} x2={W - pad.r} y2={sy(yv)} stroke="#e2e5ee" />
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
              Loop pass count (t)
            </text>

            {revealed && (
              <>
                <rect x={sx(sA)} y={pad.t} width={Math.max(2, sx(sB) - sx(sA))} height={plotH} fill="rgba(29,78,216,0.06)" />
                <line x1={sx(sA)} y1={pad.t} x2={sx(sA)} y2={H - pad.b} stroke={PALETTE.ink} strokeWidth={1.3} strokeDasharray="2 2" />
                <line x1={sx(sB)} y1={pad.t} x2={sx(sB)} y2={H - pad.b} stroke={PALETTE.ink} strokeWidth={1.3} strokeDasharray="2 2" />
              </>
            )}

            {sketchPts.length > 1 && (
              <path
                d={sketchPts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ')}
                fill="none"
                stroke={PALETTE.ochre}
                strokeWidth={2.2}
                strokeDasharray="5 4"
              />
            )}

            <path d={linePath(cnn.accuracy, revealed ? cnn.accuracy.length : trainT)} fill="none" stroke={PALETTE.cnn} strokeWidth={2.6} />
            <path d={linePath(vit.accuracy, revealed ? vit.accuracy.length : trainT)} fill="none" stroke={PALETTE.vit} strokeWidth={2.6} />
            {stab && showStabilized && revealed && (
              <path d={linePath(stab.accuracy)} fill="none" stroke={PALETTE.recall} strokeWidth={2.6} strokeDasharray="6 3" />
            )}

            {!revealed && sketchPts.length <= 1 && (
              <text x={(sx(trainT) + W - pad.r) / 2} y={pad.t + plotH / 2} textAnchor="middle" fontSize={12.5} fontWeight={500} fill={PALETTE.ochre} opacity={0.85}>
                {pick(lang, 'Drag across this region to sketch a prediction', 'ဒီနေရာမှာ ခန့်မှန်းမျဉ်း ဆွဲကြည့်ပါ')}
              </text>
            )}
          </svg>
        </div>

        {/* Right: State Norm vs. Input Share + Prediction Flips */}
        <div className="panel-rule-left">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <span style={{ fontSize: 12.2, fontWeight: 600 }}>
              {pick(lang, 'State Norm vs. Input Share', 'State Norm နဲ့ Input ပါဝင်နှုန်း')}
            </span>
            <div className="seg-group">
              <button type="button" className={`seg-btn ${transModel === 'iso_cnn_looped_1x8' ? 'active' : ''}`} style={{ fontSize: 10.2, padding: '2px 6px' }} onClick={() => setTransModel('iso_cnn_looped_1x8')}>CNN</button>
              <button type="button" className={`seg-btn vit ${transModel === 'vit_looped' ? 'active' : ''}`} style={{ fontSize: 10.2, padding: '2px 6px' }} onClick={() => setTransModel('vit_looped')}>ViT</button>
              {stab && <button type="button" className={`seg-btn viridian ${transModel === 'stabilized' ? 'active' : ''}`} style={{ fontSize: 10.2, padding: '2px 6px' }} onClick={() => setTransModel('stabilized')}>Stab.</button>}
            </div>
          </div>

          <label className="slider-wrap" style={{ width: '100%', justifyContent: 'space-between', marginBottom: 8 }}>
            <span>Pass <strong>t = {tugStep}</strong></span>
            <input type="range" min={1} max={maxT} value={tugStep} onChange={(e) => { markExplored('sec-extrapolation'); setTugStep(Number(e.target.value)); }} style={{ width: 125 }} />
          </label>

          <div style={{ marginBottom: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, marginBottom: 2 }}>
              <span style={{ color: PALETTE.inkSecondary }}>State norm ‖hₜ‖₂</span>
              <strong className="tabular" style={{ fontFamily: 'var(--font-mono)', color: transModel === 'stabilized' ? PALETTE.recall : PALETTE.cnn }}>{tugCurNorm.toFixed(0)}</strong>
            </div>
            <div className="prob-track" style={{ height: 8 }}>
              <div className="prob-fill" style={{ width: `${Math.min(100, (tugCurNorm / tugMaxNorm) * 100)}%`, background: transModel === 'stabilized' ? PALETTE.recall : transModel === 'vit_looped' ? PALETTE.vit : PALETTE.cnn }} />
            </div>
          </div>

          <div style={{ marginBottom: 14, paddingBottom: 14, borderBottom: `1px solid ${PALETTE.border}` }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, marginBottom: 2 }}>
              <span style={{ color: PALETTE.inkSecondary }}>
                {pick(lang, 'Effective x₀ input share', 'x₀ input ပါဝင်နှုန်း')}
              </span>
              <strong className="tabular" style={{ fontFamily: 'var(--font-mono)', color: tugCurShare < 0.2 ? PALETTE.danger : PALETTE.recall }}>
                {(tugCurShare * 100).toFixed(1)}%
              </strong>
            </div>
            <div className="prob-track" style={{ height: 8 }}>
              <div className="prob-fill" style={{ width: `${Math.min(100, tugCurShare * 100)}%`, background: tugCurShare < 0.2 ? PALETTE.danger : PALETTE.recall }} />
            </div>
          </div>

          <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
            {pick(lang, 'Prediction Flips Between Passes', 'Pass နှစ်ခုကြား ခန့်မှန်းချက် ပြောင်းလဲမှု')}
          </div>
          <label className="slider-wrap" style={{ width: '100%', justifyContent: 'space-between', marginBottom: 5 }}>
            <span>{pick(lang, 'From t =', 'စမှတ် t =')} <strong>{sA}</strong></span>
            <input
              type="range"
              min={0}
              max={Math.max(0, calSteps.length - 2)}
              step={1}
              value={safeIdxA}
              onChange={(e) => {
                setRevealed(true);
                const na = Number(e.target.value);
                setCalIdxA(na);
                if (calIdxB <= na) setCalIdxB(Math.min(calSteps.length - 1, na + 1));
              }}
              style={{ width: 125 }}
            />
          </label>
          <label className="slider-wrap" style={{ width: '100%', justifyContent: 'space-between', marginBottom: 10 }}>
            <span>{pick(lang, 'To t =', 'ဆုံးမှတ် t =')} <strong>{sB}</strong></span>
            <input
              type="range"
              min={1}
              max={Math.max(1, calSteps.length - 1)}
              step={1}
              value={safeIdxB}
              onChange={(e) => {
                setRevealed(true);
                const nb = Number(e.target.value);
                setCalIdxB(nb);
                if (calIdxA >= nb) setCalIdxA(Math.max(0, nb - 1));
              }}
              style={{ width: 125 }}
            />
          </label>

          {revealed && trans ? (
            <div style={{ fontVariantNumeric: 'tabular-nums' }}>
              <div style={{ display: 'flex', height: 12, borderRadius: 3, overflow: 'hidden', border: `1px solid ${PALETTE.borderStrong}`, marginBottom: 8 }}>
                {[
                  { v: trans.stayedRight, c: PALETTE.recall },
                  { v: trans.wrongToRight, c: PALETTE.cnn },
                  { v: trans.rightToWrong, c: PALETTE.vit },
                  { v: trans.stayedWrong, c: '#cbd5e1' },
                ].map((s, i) => (
                  <div key={i} style={{ width: `${(s.v / Math.max(activeSweep?.numVal ?? 1, 1)) * 100}%`, background: s.c }} />
                ))}
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px 10px', fontSize: 11.4 }}>
                <span><span className="legend-dot" style={{ background: PALETTE.cnn }} />{pick(lang, 'Corrected:', 'မှားရာကမှန်:')} <strong>+{trans.wrongToRight}</strong></span>
                <span><span className="legend-dot" style={{ background: PALETTE.vit }} />{pick(lang, 'Regressed:', 'မှန်ရာကမှား:')} <strong>−{trans.rightToWrong}</strong></span>
                <span><span className="legend-dot" style={{ background: PALETTE.recall }} />{pick(lang, 'Stayed ✓:', 'ဆက်မှန်:')} <strong>{trans.stayedRight}</strong></span>
                <span><span className="legend-dot" style={{ background: '#cbd5e1' }} />{pick(lang, 'Stayed ✗:', 'ဆက်မှား:')} <strong>{trans.stayedWrong}</strong></span>
              </div>
            </div>
          ) : (
            <div style={{ fontSize: 11.4, color: PALETTE.inkMuted }}>
              {pick(
                lang,
                'Reveal the measured curve to inspect corrected vs. regressed counts between any two passes.',
                'တိုင်းတာထားတဲ့ မျဉ်းကို ဖွင့်ကြည့်ပြီး ကြိုက်တဲ့ pass နှစ်ခုကြား မှားရာကမှန်နဲ့ မှန်ရာကမှား အရေအတွက်ကို စစ်ကြည့်ပါ။'
              )}
            </div>
          )}
        </div>
      </div>

      {/* Diagnostic Charts + Cross-Linked CKA */}
      <div style={{ borderTop: `1px solid ${PALETTE.borderStrong}`, paddingTop: 18 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <div style={{ fontSize: 13.2, fontWeight: 600 }}>
            {pick(lang, 'Relative Residual vs. Raw State Norm', 'Relative Residual နဲ့ State Norm အစစ်')}
          </div>
          <div className="seg-group">
            <button type="button" className={`seg-btn ${xray === 'illusion' ? 'active' : ''}`} onClick={() => setXray('illusion')}>
              {pick(lang, 'Relative Ratio (‖Δh‖/‖h‖)', 'Relative အချိုး (‖Δh‖/‖h‖)')}
            </button>
            <button type="button" className={`seg-btn vit ${xray === 'reality' ? 'active' : ''}`} onClick={() => setXray('reality')}>
              {pick(lang, 'State Norm & x₀ Share', 'State Norm နဲ့ x₀ ပါဝင်နှုန်း')}
            </button>
          </div>
        </div>

        <div className="grid-aside" style={{ alignItems: 'start' }}>
          <div>
            {xray === 'illusion' ? (
              <svg viewBox="0 0 560 205" style={{ width: '100%', height: 'auto', display: 'block' }}>
                {[0, 0.25, 0.5, 0.7].filter((v) => v <= maxRel).map((yv) => {
                  const y = 20 + (1 - yv / maxRel) * 145;
                  return (
                    <g key={yv}>
                      <line x1={48} y1={y} x2={540} y2={y} stroke="#e2e5ee" />
                      <text x={42} y={y + 3} textAnchor="end" fontSize={10} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">{yv.toFixed(2)}</text>
                    </g>
                  );
                })}
                {[1, 8, 16, 24].filter((t) => t <= maxT).map((t) => (
                  <text key={t} x={48 + ((t - 1) / Math.max(maxT - 1, 1)) * 492} y={180} textAnchor="middle" fontSize={9.6} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                    t={t}
                  </text>
                ))}
                {cnnRel && (
                  <path
                    d={cnnRel.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(48 + (i / Math.max(cnnRel.length - 1, 1)) * 492).toFixed(1)} ${(20 + (1 - Math.min(maxRel, v) / maxRel) * 145).toFixed(1)}`).join(' ')}
                    fill="none"
                    stroke={PALETTE.cnn}
                    strokeWidth={2.4}
                  />
                )}
                {vitRel && (
                  <path
                    d={vitRel.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(48 + (i / Math.max(vitRel.length - 1, 1)) * 492).toFixed(1)} ${(20 + (1 - Math.min(maxRel, v) / maxRel) * 145).toFixed(1)}`).join(' ')}
                    fill="none"
                    stroke={PALETTE.vit}
                    strokeWidth={2.4}
                  />
                )}
                {hoverCka && [hoverCka[0], hoverCka[1]].map((hi, k) => (
                  <line
                    key={k}
                    x1={48 + (hi / Math.max(maxT - 1, 1)) * 492}
                    y1={20}
                    x2={48 + (hi / Math.max(maxT - 1, 1)) * 492}
                    y2={165}
                    stroke={PALETTE.ink}
                    strokeDasharray="3 3"
                    strokeWidth={1.2}
                  />
                ))}
                <text x={294} y={196} textAnchor="middle" fontSize={10.2} fill={PALETTE.inkSecondary}>
                  {pick(
                    lang,
                    'Ratio ‖Δhₜ‖₂ / ‖hₜ‖₂ decreases as 1/t even as validation accuracy falls',
                    'Ratio ‖Δhₜ‖₂ / ‖hₜ‖₂ ~ 1/t'
                  )}
                </text>
              </svg>
            ) : (
              <div className="grid-2" style={{ gap: 16 }}>
                {/* Raw State Growth: CNN, ViT, Stabilized */}
                <svg viewBox="0 0 320 206" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <text x={160} y={13} textAnchor="middle" fontSize={10.5} fontWeight={600} fill={PALETTE.ink}>
                    {pick(lang, 'State Norm ‖hₜ‖₂ Across Passes', 'State Norm ‖hₜ‖₂')}
                  </text>
                  {cnnNorms && (() => {
                    const allMax = Math.max(
                      ...cnnNorms,
                      ...(vitNorms ?? [0]),
                      ...(stabNorms ?? [0]),
                      10
                    ) * 1.08;
                    const len = cnnNorms.length;
                    const px = (i: number) => 44 + (i / Math.max(len - 1, 1)) * 262;
                    const py = (v: number) => 26 + (1 - v / allMax) * 132;
                    return (
                      <>
                        {[0, 0.5, 1].map((u) => (
                          <g key={u}>
                            <line x1={44} y1={py(u * allMax)} x2={306} y2={py(u * allMax)} stroke="#e2e5ee" />
                            <text x={39} y={py(u * allMax) + 3} textAnchor="end" fontSize={9} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                              {(u * allMax).toFixed(0)}
                            </text>
                          </g>
                        ))}
                        {[1, 8, 16, 24].filter((t) => t <= maxT).map((t) => (
                          <text key={t} x={px(t - 1)} y={174} textAnchor="middle" fontSize={9} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                            {t}
                          </text>
                        ))}
                        <path d={cnnNorms.map((v, i) => `${i === 0 ? 'M' : 'L'} ${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.cnn} strokeWidth={2.2} />
                        {vitNorms && (
                          <path d={vitNorms.map((v, i) => `${i === 0 ? 'M' : 'L'} ${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.vit} strokeWidth={2.2} />
                        )}
                        {stabNorms && (
                          <path d={stabNorms.map((v, i) => `${i === 0 ? 'M' : 'L'} ${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.recall} strokeWidth={2.2} strokeDasharray="5 3" />
                        )}
                        {cnnDelta && (
                          <path d={cnnDelta.map((v, i) => `${i === 0 ? 'M' : 'L'} ${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.ochre} strokeWidth={1.6} strokeDasharray="2 2" />
                        )}
                        {hoverCka && [hoverCka[0], hoverCka[1]].map((hi, k) => (
                          <line key={k} x1={px(hi)} y1={26} x2={px(hi)} y2={158} stroke={PALETTE.ink} strokeDasharray="3 3" strokeWidth={1.1} />
                        ))}
                      </>
                    );
                  })()}
                  <text x={175} y={196} textAnchor="middle" fontSize={9.2} fill={PALETTE.inkSecondary}>
                    Red: ViT · Blue: CNN · Green: Stabilized · Gold: CNN ‖Δhₜ‖₂
                  </text>
                </svg>

                {/* Effective x0 Recall Share: CNN, ViT, Stabilized */}
                <svg viewBox="0 0 320 206" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <text x={160} y={13} textAnchor="middle" fontSize={10.5} fontWeight={600} fill={PALETTE.ink}>
                    {pick(lang, 'Effective x₀ Input Share (%)', 'x₀ Input Share (%)')}
                  </text>
                  {[0, 0.25, 0.5, 0.75].map((u) => {
                    const y = 26 + (1 - u / 0.75) * 132;
                    return (
                      <g key={u}>
                        <line x1={44} y1={y} x2={306} y2={y} stroke="#e2e5ee" />
                        <text x={39} y={y + 3} textAnchor="end" fontSize={9} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                          {(u * 100).toFixed(0)}%
                        </text>
                      </g>
                    );
                  })}
                  {[1, 8, 16, 24].filter((t) => t <= maxT).map((t) => (
                    <text key={t} x={44 + ((t - 1) / Math.max(maxT - 1, 1)) * 262} y={174} textAnchor="middle" fontSize={9} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                      {t}
                    </text>
                  ))}
                  {cnnEffX0 && (
                    <path d={cnnEffX0.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(44 + (i / Math.max(cnnEffX0.length - 1, 1)) * 262).toFixed(1)} ${(26 + (1 - v / 0.75) * 132).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.cnn} strokeWidth={2.2} />
                  )}
                  {vitEffX0 && (
                    <path d={vitEffX0.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(44 + (i / Math.max(vitEffX0.length - 1, 1)) * 262).toFixed(1)} ${(26 + (1 - v / 0.75) * 132).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.vit} strokeWidth={2.2} />
                  )}
                  {stabEffX0 && (
                    <path d={stabEffX0.map((v, i) => `${i === 0 ? 'M' : 'L'} ${(44 + (i / Math.max(stabEffX0.length - 1, 1)) * 262).toFixed(1)} ${(26 + (1 - v / 0.75) * 132).toFixed(1)}`).join(' ')} fill="none" stroke={PALETTE.recall} strokeWidth={2.2} strokeDasharray="5 3" />
                  )}
                  {hoverCka && [hoverCka[0], hoverCka[1]].map((hi, k) => (
                    <line key={k} x1={44 + (hi / Math.max(maxT - 1, 1)) * 262} y1={26} x2={44 + (hi / Math.max(maxT - 1, 1)) * 262} y2={158} stroke={PALETTE.ink} strokeDasharray="3 3" strokeWidth={1.1} />
                  ))}
                  <text x={175} y={196} textAnchor="middle" fontSize={9.2} fill={PALETTE.inkSecondary}>
                    {pick(
                      lang,
                      'Pre-norm recall holds x₀ share near 46.3% across all 24 passes',
                      'Pre-norm recall: x₀ share ≈ 46.3% (t = 1..24)'
                    )}
                  </text>
                </svg>
              </div>
            )}
          </div>

          <div className="panel-rule-left">
            <div style={{ fontSize: 11.8, fontWeight: 600, marginBottom: 5 }}>
              {pick(lang, 'Linear CKA Similarity (hover cells)', 'Linear CKA ဆင်တူမှု (cell တွေပေါ် mouse တင်ကြည့်ပါ)')}
            </div>
            {cka.length > 0 && (
              <>
                <div
                  style={{ display: 'grid', gridTemplateColumns: `repeat(${cka.length}, 1fr)`, gap: 1, maxWidth: 196 }}
                  onMouseLeave={() => setHoverCka(null)}
                >
                  {cka.flatMap((row, i) =>
                    row.map((val, j) => (
                      <div
                        key={`${i}-${j}`}
                        onMouseEnter={() => setHoverCka([i, j])}
                        style={{ aspectRatio: '1/1', background: `rgba(29,78,216,${Math.max(0.06, val)})` }}
                        title={`CKA(t=${i + 1}, t=${j + 1}) = ${val.toFixed(3)}`}
                      />
                    ))
                  )}
                </div>
                <div style={{ maxWidth: 224, marginTop: 7 }}>
                  <div
                    style={{
                      height: 7,
                      borderRadius: 3,
                      border: `1px solid ${PALETTE.border}`,
                      background: 'linear-gradient(90deg, rgba(29,78,216,0.06) 0%, rgba(29,78,216,1) 100%)',
                    }}
                    aria-hidden="true"
                  />
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      gap: 6,
                      fontFamily: 'var(--font-mono)',
                      fontSize: 8.9,
                      color: PALETTE.inkMuted,
                      marginTop: 3,
                    }}
                  >
                    <span>{pick(lang, '0.0 orthogonal', '0.0 သီးခြားစီ')}</span>
                    <span>{pick(lang, '→ 1.0 identical geometry', '→ 1.0 တူညီ')}</span>
                  </div>
                </div>
              </>
            )}
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginTop: 6, fontVariantNumeric: 'tabular-nums' }}>
              {hoverCka
                ? `CKA(t=${hoverCka[0] + 1}, t=${hoverCka[1] + 1}) = ${cka[hoverCka[0]]?.[hoverCka[1]]?.toFixed(3)}`
                : pick(
                    lang,
                    'Hover a cell to mark tᵢ and tⱼ on the norm plots',
                    'norm ဂရပ်ပေါ်မှာ tᵢ နဲ့ tⱼ ကို မှတ်ကြည့်ရန် cell တစ်ခုပေါ် mouse တင်ပါ'
                  )}
            </div>
          </div>
        </div>
      </div>

      <LiveTakeaway tone={transModel === 'stabilized' ? 'viridian' : 'ochre'}>
        {transModel === 'stabilized' ? (
          pick(
            lang,
            <>
              With <strong>pre-normalized recall and detached warm-up</strong>, the effective <code>x₀</code> share stays near <strong>46.3%</strong> through pass 24, reducing the extrapolation drop from <strong>−12.1 pts</strong> to <strong>−1.8 pts</strong>.
            </>,
            <>
              <strong>pre-normalized recall နဲ့ detached warm-up</strong> ကို သုံးလိုက်တဲ့အခါ pass 24 အထိ <code>x₀</code> ပါဝင်နှုန်းက <strong>46.3%</strong> အနီးမှာ ဆက်ရှိနေပြီး extrapolation ကျဆင်းမှုကို <strong>−12.1 pts</strong> ကနေ <strong>−1.8 pts</strong> အထိ လျှော့ချနိုင်ပါတယ်။
            </>
          )
        ) : (
          pick(
            lang,
            <>
              At pass <strong>t = {tugStep}</strong>, state norm <code>‖hₜ‖₂</code> reaches <strong>{tugCurNorm.toFixed(0)}</strong> and the effective <code>x₀</code> input share falls to <strong>{(tugCurShare * 100).toFixed(1)}%</strong>. Switching to <strong>Stab.</strong> shows the pre-normalized model holding the input share constant.
            </>,
            <>
              pass <strong>t = {tugStep}</strong> မှာ state norm <code>‖hₜ‖₂</code> က <strong>{tugCurNorm.toFixed(0)}</strong> အထိ ရောက်နေပြီး <code>x₀</code> input ပါဝင်နှုန်းက <strong>{(tugCurShare * 100).toFixed(1)}%</strong> ကို ကျဆင်းသွားပါတယ်။ <strong>Stab.</strong> ကို ပြောင်းနှိပ်ကြည့်ရင် pre-normalized model က input ပါဝင်နှုန်းကို တည်ငြိမ်အောင် ထိန်းထားတာ တွေ့ရပါမယ်။
            </>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
