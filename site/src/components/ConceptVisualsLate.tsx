import React, { useEffect, useMemo, useState } from 'react';
import { Pause, Play, RotateCcw, Shuffle } from 'lucide-react';
import { EditorialStage, LiveTakeaway } from './EditorialChrome';
import { PALETTE } from '../styles/palette';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';

interface Vec2 {
  x: number;
  y: number;
}

interface TrajectoryStep {
  t: number;
  pt: Vec2;
  prev: Vec2;
  norm: number;
  deltaNorm: number;
  ratio: number;
}

function buildTrajectories(maxT = 24): {
  fixed: TrajectoryStep[];
  ray: TrajectoryStep[];
  hStar: Vec2;
  h0: Vec2;
} {
  const h0: Vec2 = { x: 1.5, y: 1.5 };
  const hStar: Vec2 = { x: 8.5, y: 6.2 };

  const fixed: TrajectoryStep[] = [];
  let prevF = h0;
  for (let t = 1; t <= maxT; t++) {
    const r = Math.pow(0.74, t);
    const theta = 0.42 * t;
    const dx0 = h0.x - hStar.x;
    const dy0 = h0.y - hStar.y;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const pt: Vec2 = {
      x: hStar.x + r * (dx0 * cosT - dy0 * sinT),
      y: hStar.y + r * (dx0 * sinT + dy0 * cosT),
    };
    const norm = Math.hypot(pt.x, pt.y);
    const deltaNorm = Math.hypot(pt.x - prevF.x, pt.y - prevF.y);
    fixed.push({
      t,
      pt,
      prev: prevF,
      norm,
      deltaNorm,
      ratio: deltaNorm / Math.max(norm, 1e-6),
    });
    prevF = pt;
  }

  const ray: TrajectoryStep[] = [];
  let prevR = h0;
  for (let t = 1; t <= maxT; t++) {
    const stepX = 0.94 + 0.05 * Math.cos(0.65 * t);
    const stepY = 0.45 + 0.05 * Math.sin(0.65 * t);
    const pt: Vec2 = {
      x: prevR.x + stepX,
      y: prevR.y + stepY,
    };
    const norm = Math.hypot(pt.x, pt.y);
    const deltaNorm = Math.hypot(pt.x - prevR.x, pt.y - prevR.y);
    ray.push({
      t,
      pt,
      prev: prevR,
      norm,
      deltaNorm,
      ratio: deltaNorm / Math.max(norm, 1e-6),
    });
    prevR = pt;
  }

  return { fixed, ray, hStar, h0 };
}

export const RayDriftVectorVisual: React.FC<{}> = () => {
  const { lang } = useExplainer();
  const [step, setStep] = useState(12);
  const [playing, setPlaying] = useState(false);

  const { fixed, ray, hStar, h0 } = useMemo(() => buildTrajectories(24), []);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((cur) => {
        if (cur >= 24) {
          setPlaying(false);
          return 24;
        }
        return cur + 1;
      });
    }, 340);
    return () => window.clearInterval(id);
  }, [playing]);

  const curFixed = fixed[step - 1];
  const curRay = ray[step - 1];

  const W = 400;
  const H = 228;
  const pad = { l: 38, r: 18, t: 22, b: 30 };
  const xMax = 26;
  const yMax = 14;
  const sx = (x: number) => pad.l + (x / xMax) * (W - pad.l - pad.r);
  const sy = (y: number) => H - pad.b - (y / yMax) * (H - pad.t - pad.b);
  const scaleX = (W - pad.l - pad.r) / xMax;
  const scaleY = (H - pad.t - pad.b) / yMax;

  const renderStatePlane = (
    title: string,
    subtitle: string,
    traj: TrajectoryStep[],
    cur: TrajectoryStep,
    accent: string,
    deltaAccent: string,
    markerId: string,
    showFixedStar: boolean
  ) => {
    const visible = traj.slice(0, step);
    const polyPts = [h0, ...visible.map((s) => s.pt)]
      .map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
      .join(' ');
    const pt8 = traj[7].pt;

    return (
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 4 }}>
          <strong style={{ fontSize: 12.6, color: accent }}>{title}</strong>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted }}>{subtitle}</span>
        </div>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.surface }}
          role="img"
          aria-label={title}
        >
          <defs>
            <marker id={`${markerId}-vec`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill={accent} />
            </marker>
            <marker id={`${markerId}-delta`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 9 5 L 0 9 z" fill={deltaAccent} />
            </marker>
            <clipPath id={`${markerId}-clip`}>
              <rect x={pad.l} y={pad.t} width={W - pad.l - pad.r} height={H - pad.t - pad.b} />
            </clipPath>
          </defs>

          {/* Axes */}
          <line x1={pad.l} y1={H - pad.b} x2={W - pad.r} y2={H - pad.b} stroke={PALETTE.borderStrong} strokeWidth={1.2} />
          <line x1={pad.l} y1={pad.t} x2={pad.l} y2={H - pad.b} stroke={PALETTE.borderStrong} strokeWidth={1.2} />

          {/* Concentric constant-norm ellipses (circles in state coordinates) */}
          <g clipPath={`url(#${markerId}-clip)`}>
            {[5, 10, 15, 20, 25].map((r) => (
              <ellipse
                key={r}
                cx={sx(0)}
                cy={sy(0)}
                rx={r * scaleX}
                ry={r * scaleY}
                fill="none"
                stroke={r === 10 ? PALETTE.borderStrong : PALETTE.border}
                strokeDasharray={r === 10 ? '4 3' : '2 3'}
                strokeWidth={r === 10 ? 1.1 : 0.9}
              />
            ))}
          </g>

          {/* Norm ring labels on X axis */}
          {[5, 10, 15, 20, 25].map((r) => (
            <text
              key={`lbl-${r}`}
              x={sx(r)}
              y={H - pad.b + 14}
              textAnchor="middle"
              fontSize={9.2}
              fill={PALETTE.inkMuted}
              fontFamily="var(--font-mono)"
            >
              {r}
            </text>
          ))}
          <text x={pad.l - 6} y={H - pad.b + 14} textAnchor="end" fontSize={9.2} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
            0
          </text>
          <text
            x={pad.l + (W - pad.l - pad.r) / 2}
            y={H - 4}
            textAnchor="middle"
            fontFamily={lang === 'my' ? 'var(--font-my)' : undefined}
            fontSize={9.8}
            fill={PALETTE.inkSecondary}
          >
            {pick(lang, 'State coordinate h₁ (dashed rings mark constant ‖h‖₂)', 'h₁ (စက်ဝိုင်း = ‖h‖₂ ကိန်းသေ)')}
          </text>

          {/* Origin marker */}
          <circle cx={sx(0)} cy={sy(0)} r={2.8} fill={PALETTE.inkMuted} />

          {/* Fixed-point target marker */}
          {showFixedStar && (
            <g>
              <circle cx={sx(hStar.x)} cy={sy(hStar.y)} r={5.5} fill="none" stroke={PALETTE.recall} strokeWidth={1.3} strokeDasharray="2 2" />
              <circle cx={sx(hStar.x)} cy={sy(hStar.y)} r={2.2} fill={PALETTE.recall} />
              <text x={sx(hStar.x) + 8} y={sy(hStar.y) - 6} fontSize={10.2} fontWeight={600} fill={PALETTE.recall} fontFamily="var(--font-mono)">
                h*
              </text>
            </g>
          )}

          {/* Training depth reference at t = 8 */}
          {step >= 8 && (
            <g>
              <circle cx={sx(pt8.x)} cy={sy(pt8.y)} r={3.8} fill={PALETTE.surface} stroke={PALETTE.ochre} strokeWidth={1.5} />
              <text
                x={sx(pt8.x)}
                y={sy(pt8.y) + 15}
                textAnchor="middle"
                fontSize={9.2}
                fontWeight={600}
                fill={PALETTE.ochre}
                fontFamily="var(--font-mono)"
              >
                t=8
              </text>
            </g>
          )}

          {/* Path trail up to step t */}
          <polyline points={polyPts} fill="none" stroke={accent} strokeWidth={1.5} opacity={0.45} />
          {visible.map((s) => (
            <circle
              key={s.t}
              cx={sx(s.pt.x)}
              cy={sy(s.pt.y)}
              r={s.t === step ? 4.2 : 2.1}
              fill={s.t === step ? accent : PALETTE.surface}
              stroke={accent}
              strokeWidth={1.3}
            />
          ))}

          {/* Position vector h_t from origin */}
          <line
            x1={sx(0)}
            y1={sy(0)}
            x2={sx(cur.pt.x)}
            y2={sy(cur.pt.y)}
            stroke={accent}
            strokeWidth={1.9}
            strokeDasharray="5 3"
            markerEnd={`url(#${markerId}-vec)`}
          />
          <text
            x={sx(cur.pt.x * 0.46) - 4}
            y={sy(cur.pt.y * 0.46) - 8}
            fontSize={10}
            fontWeight={600}
            fill={accent}
            fontFamily="var(--font-mono)"
          >
            hₜ
          </text>

          {/* Current step displacement arrow Delta h_t */}
          {Math.hypot(sx(cur.pt.x) - sx(cur.prev.x), sy(cur.pt.y) - sy(cur.prev.y)) > 2.2 && (
            <line
              x1={sx(cur.prev.x)}
              y1={sy(cur.prev.y)}
              x2={sx(cur.pt.x)}
              y2={sy(cur.pt.y)}
              stroke={deltaAccent}
              strokeWidth={2.8}
              markerEnd={`url(#${markerId}-delta)`}
            />
          )}

          {/* Current step label */}
          <text
            x={(showFixedStar && step >= 8) || sx(cur.pt.x) > W - pad.r - 46 ? sx(cur.pt.x) - 10 : sx(cur.pt.x) + 8}
            y={Math.max(pad.t + 12, sy(cur.pt.y) - 6)}
            textAnchor={(showFixedStar && step >= 8) || sx(cur.pt.x) > W - pad.r - 46 ? 'end' : 'start'}
            fontSize={10}
            fontWeight={600}
            fill={deltaAccent}
            fontFamily="var(--font-mono)"
          >
            Δh_{step}
          </text>

          {/* Start h0 label */}
          <circle cx={sx(h0.x)} cy={sy(h0.y)} r={2.8} fill={PALETTE.inkSecondary} />
          <text x={sx(h0.x) + 6} y={sy(h0.y) + 12} fontSize={9.2} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
            h₀
          </text>
        </svg>

        {/* Live vector norms readout */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
            gap: 8,
            marginTop: 8,
            paddingTop: 8,
            borderTop: `1px solid ${PALETTE.border}`,
            fontVariantNumeric: 'tabular-nums',
          }}
        >
          <div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.5, color: PALETTE.inkMuted }}>‖hₜ‖₂</div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 13.5, fontWeight: 600, color: accent }}>
              {cur.norm.toFixed(2)}
            </div>
          </div>
          <div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.5, color: PALETTE.inkMuted }}>‖Δhₜ‖₂</div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 13.5, fontWeight: 600, color: deltaAccent }}>
              {cur.deltaNorm.toFixed(3)}
            </div>
          </div>
          <div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.5, color: PALETTE.inkMuted }}>‖Δhₜ‖ / ‖hₜ‖</div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 13.5, fontWeight: 600, color: PALETTE.ink }}>
              {cur.ratio.toFixed(3)}
            </div>
          </div>
        </div>
      </div>
    );
  };

  return (
    <EditorialStage
      id="fig-ray-drift"
      label={pick(lang, 'Concept 6A', 'Concept 6A')}
      title={pick(
        lang,
        'Geometry of the 1/t Illusion: Fixed-Point Contraction vs. Linear Ray Drift',
        '1/t အထင်မှားစေတဲ့ သဘောတရား: Fixed-Point Contraction နဲ့ Linear Ray Drift'
      )}
      controls={
        <div className="ctrl-row">
          <button
            type="button"
            className={`chip-btn ${playing ? 'primary' : ''}`}
            onClick={() => {
              if (step >= 24) setStep(1);
              setPlaying((p) => !p);
            }}
          >
            {playing ? <Pause size={11} /> : <Play size={11} />}
            {playing ? pick(lang, 'Pause', 'ရပ်ပါ') : pick(lang, 'Play', 'ဖွင့်ပါ')}
          </button>
          <label className="slider-wrap">
            <span>Pass <strong>t = {step}</strong> / 24</span>
            <input
              type="range"
              min={1}
              max={24}
              value={step}
              onChange={(e) => {
                setPlaying(false);
                setStep(Number(e.target.value));
              }}
              style={{ width: 120 }}
            />
          </label>
          <div className="step-pills">
            {[1, 8, 16, 24].map((k) => (
              <button
                key={k}
                type="button"
                className={`step-pill ${step === k ? 'active' : ''}`}
                onClick={() => {
                  setPlaying(false);
                  setStep(k);
                }}
              >
                t={k}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="chip-btn"
            onClick={() => {
              setPlaying(false);
              setStep(8);
            }}
          >
            <RotateCcw size={11} /> {pick(lang, 'Reset', 'ပြန်စပါ')}
          </button>
        </div>
      }
      caption={pick(
        lang,
        <>
          <strong>Same declining ratio, opposite trajectories:</strong> Both panels start at the same initial state <code>h₀</code> and reach <code>‖h₈‖₂ ≈ 10.2</code> at training depth <code>t = 8</code>. Past pass 8, contraction shrinks the step vector <code>Δhₜ</code> toward zero around <code>h*</code>, whereas linear ray drift keeps adding a constant vector <code>‖Δhₜ‖₂ ≈ 1.04</code> while the growing denominator <code>‖hₜ‖₂ ≈ t·c</code> forces the ratio <code>‖Δhₜ‖ / ‖hₜ‖</code> down as <code>1/t</code>.
        </>,
        <>
          <strong>အချိုးတူတူ ကျဆင်းပေမဲ့ လမ်းကြောင်းဆန့်ကျင်ဘက်:</strong> ပုံနှစ်ခုလုံးဟာ <code>h₀</code> ကနေ စတင်ပြီး လေ့ကျင့်မှုအဆင့် <code>t = 8</code> မှာ <code>‖h₈‖₂ ≈ 10.2</code> ဆီ ရောက်ပါတယ်။ pass 8 ကို ကျော်တဲ့အခါ contraction ဘက်မှာ <code>Δhₜ</code> ဟာ <code>h*</code> ပတ်လည်မှာ သုညဆီ ကျုံ့သွားပါတယ်။ linear ray drift ဘက်မှာတော့ <code>‖Δhₜ‖₂ ≈ 1.04</code> ကိန်းသေအတိုင်း ဆက်တိုးနေပြီး ပိုင်းခြေ <code>‖hₜ‖₂ ≈ t·c</code> ကြီးလာတာကြောင့် အချိုး <code>‖Δhₜ‖ / ‖hₜ‖</code> က <code>1/t</code> ပုံစံနဲ့ ကျသွားတာပါ။
        </>
      )}
    >
      <div className="grid-2" style={{ alignItems: 'start' }}>
        {renderStatePlane(
          pick(lang, 'True Fixed-Point Contraction', 'Fixed-Point Contraction အစစ်'),
          'hₜ → h*, ‖Δhₜ‖ → 0',
          fixed,
          curFixed,
          PALETTE.recall,
          PALETTE.cnn,
          'fp',
          true
        )}
        <div className="panel-rule-left">
          {renderStatePlane(
            pick(lang, 'Linear Ray Drift', 'Linear Ray Drift'),
            '‖Δhₜ‖ ≈ c, ‖hₜ‖ ≈ t·c',
            ray,
            curRay,
            PALETTE.vit,
            PALETTE.ochre,
            'ray',
            false
          )}
        </div>
      </div>

      <LiveTakeaway tone={step > 8 ? 'ochre' : 'viridian'}>
        {step <= 8 ? (
          pick(
            lang,
            <>
              At pass <strong>t = {step}</strong> (inside the 8-pass training window), both states remain near the same norm ring (<strong>{curFixed.norm.toFixed(1)}</strong> vs. <strong>{curRay.norm.toFixed(1)}</strong>). Scrub past <strong>t = 8</strong> to separate bounded contraction from unbounded ray drift.
            </>,
            <>
              Pass <strong>t = {step}</strong> (8 passes လေ့ကျင့်မှုဘောင်အတွင်း) မှာ state နှစ်ခုလုံးဟာ norm စက်ဝိုင်းအတူတူနားမှာပဲ ရှိနေပါတယ် (<strong>{curFixed.norm.toFixed(1)}</strong> နဲ့ <strong>{curRay.norm.toFixed(1)}</strong>)။ <strong>t = 8</strong> ကျော်အောင် ရွှေ့ကြည့်ရင် contraction နဲ့ ray drift ကွာခြားချက်ကို တွေ့ရပါမယ်။
            </>
          )
        ) : (
          pick(
            lang,
            <>
              At pass <strong>t = {step}</strong>, both models report a small relative residual (<strong>{curFixed.ratio.toFixed(3)}</strong> vs. <strong>{curRay.ratio.toFixed(3)}</strong>). The fixed-point trajectory moved only <strong>{curFixed.deltaNorm.toFixed(3)}</strong> units near <code>h*</code>, whereas linear ray drift still moved <strong>{curRay.deltaNorm.toFixed(2)}</strong> units out to norm <strong>{curRay.norm.toFixed(1)}</strong>.
            </>,
            <>
              Pass <strong>t = {step}</strong> မှာ model နှစ်ခုလုံးရဲ့ relative residual ဟာ သေးငယ်နေပါတယ် (<strong>{curFixed.ratio.toFixed(3)}</strong> နဲ့ <strong>{curRay.ratio.toFixed(3)}</strong>)။ ဒါပေမဲ့ fixed-point လမ်းကြောင်းက <code>h*</code> နားမှာ <strong>{curFixed.deltaNorm.toFixed(3)}</strong> ယူနစ်ပဲ ရွေ့ပြီး linear ray drift က norm <strong>{curRay.norm.toFixed(1)}</strong> အထိ <strong>{curRay.deltaNorm.toFixed(2)}</strong> ယူနစ် ဆက်ရွေ့နေပါတယ်။
            </>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};

export const DetachedWarmupVisual: React.FC<{}> = () => {
  const { lang } = useExplainer();
  const [mode, setMode] = useState<'detached' | 'standard'>('detached');
  const [warmupK, setWarmupK] = useState(5);
  const gradWindowM = 4;

  const sampleRandomK = () => {
    setMode('detached');
    setWarmupK((prev) => {
      let next = Math.floor(Math.random() * 13);
      if (next === prev) next = (next + 3) % 13;
      return next;
    });
  };

  const totalBlocks = mode === 'standard' ? 8 : warmupK + gradWindowM;
  const gradStartIdx = mode === 'standard' ? 0 : warmupK;

  const W = 880;
  const H = 196;
  const xStem = 16;
  const stemW = 62;
  const lossW = 62;
  const xLoss = W - lossW - 14;
  const areaLeft = xStem + stemW + 26;
  const areaRight = xLoss - 22;
  const areaW = areaRight - areaLeft;

  const gap = totalBlocks > 12 ? 7 : 10;
  const cutExtra = mode === 'detached' ? 18 : 0;
  const blockW = Math.min(46, Math.max(26, (areaW - cutExtra - Math.max(0, totalBlocks - 1) * gap) / Math.max(totalBlocks, 1)));
  const totalChainW = totalBlocks * blockW + Math.max(0, totalBlocks - 1) * gap + cutExtra;
  const startX = areaLeft + Math.max(0, (areaW - totalChainW) / 2);

  const blockX = (i: number) => {
    const extra = mode === 'detached' && i >= warmupK ? cutExtra : 0;
    return startX + i * (blockW + gap) + extra;
  };

  const blockY = 66;
  const blockH = 44;
  const midY = blockY + blockH / 2;
  const cutX =
    mode === 'detached'
      ? warmupK === 0
        ? blockX(0) - cutExtra / 2 - 2
        : blockX(warmupK - 1) + blockW + (gap + cutExtra) / 2
      : 0;

  const gradFirstX = blockX(gradStartIdx);
  const gradLastX = blockX(totalBlocks - 1) + blockW;

  return (
    <EditorialStage
      id="fig-detached-warmup"
      label="Concept 6B"
      title={pick(
        lang,
        'Removing the Step-Count Clock: Standard Backprop vs. Detached Random Warm-Up',
        'Pass အရေအတွက် မှတ်မိနေတာကို ဖြုတ်ခြင်း: ပုံမှန် Backprop နဲ့ Detached Random Warm-Up'
      )}
      controls={
        <div className="ctrl-row">
          <div className="seg-group">
            <button
              type="button"
              className={`seg-btn ${mode === 'standard' ? 'active' : ''}`}
              onClick={() => setMode('standard')}
            >
              {pick(lang, 'Standard Backprop (1..8)', 'ပုံမှန် Backprop (1..8)')}
            </button>
            <button
              type="button"
              className={`seg-btn ${mode === 'detached' ? 'active' : ''}`}
              onClick={() => setMode('detached')}
            >
              Detached Warm-Up (Bansal et al., 2022)
            </button>
          </div>
          <button type="button" className="chip-btn primary" onClick={sampleRandomK}>
            <Shuffle size={11} /> {pick(lang, 'Sample random k', 'k ကျပန်းရွေးပါ')}
          </button>
          {mode === 'detached' && (
            <label className="slider-wrap">
              <span>k = <strong>{warmupK}</strong></span>
              <input
                type="range"
                min={0}
                max={12}
                value={warmupK}
                onChange={(e) => setWarmupK(Number(e.target.value))}
                style={{ width: 92 }}
              />
            </label>
          )}
        </div>
      }
      caption={pick(
        lang,
        <>
          <strong>Why detaching breaks the fixed-depth clock:</strong> Standard unrolled training always backpropagates from pass 8 back to <code>x₀</code>, so the weights can rely on a fixed pass count. Detached random warm-up runs <code>k ∈ {'{0..12}'}</code> passes under <code>torch.no_grad()</code>, cuts the autograd tape with <code>h_k.detach()</code>, and updates weights across only <code>m = 4</code> gradient-tracked passes from a moving starting depth.
        </>,
        <>
          <strong>detach လုပ်လိုက်ရင် pass အသေကို မမှီခိုတော့တဲ့ အကြောင်းရင်း:</strong> ပုံမှန် unrolled လေ့ကျင့်မှုမှာ pass 8 ကနေ <code>x₀</code> အထိ အမြဲ gradient ပြန်ပို့တာကြောင့် weight တွေဟာ pass အရေအတွက် အသေကို မှီခိုသွားနိုင်ပါတယ်။ Detached random warm-up ကတော့ <code>torch.no_grad()</code> အောက်မှာ <code>k ∈ {'{0..12}'}</code> passes အရင်လည်ပြီး <code>h_k.detach()</code> နဲ့ gradient ဖြတ်ကာ <code>m = 4</code> passes အတွင်းပဲ weight တွေကို ပြင်ဆင်ပေးပါတယ်။
        </>
      )}
    >
      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.surface }}
        role="img"
        aria-label={
          mode === 'standard'
            ? pick(lang, 'Standard unrolled backpropagation graph', 'ပုံမှန် unrolled backpropagation ပုံ')
            : pick(lang, 'Detached random warm-up backpropagation graph', 'Detached random warm-up backpropagation ပုံ')
        }
      >
        <defs>
          <marker id="dw-fwd" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill={PALETTE.inkSecondary} />
          </marker>
          <marker id="dw-bwd" viewBox="0 0 10 10" refX="2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M 10 1.5 L 1.5 5 L 10 8.5 z" fill={PALETTE.cnn} />
          </marker>
        </defs>

        {/* Top phase brackets */}
        {mode === 'detached' && warmupK > 0 && (
          <g>
            <line x1={blockX(0)} y1={42} x2={blockX(warmupK - 1) + blockW} y2={42} stroke={PALETTE.shallow} strokeWidth={1.6} />
            <line x1={blockX(0)} y1={42} x2={blockX(0)} y2={49} stroke={PALETTE.shallow} strokeWidth={1.6} />
            <line x1={blockX(warmupK - 1) + blockW} y1={42} x2={blockX(warmupK - 1) + blockW} y2={49} stroke={PALETTE.shallow} strokeWidth={1.6} />
            <text
              x={(blockX(0) + blockX(warmupK - 1) + blockW) / 2}
              y={34}
              textAnchor="middle"
              fontSize={10.2}
              fontWeight={600}
              fill={PALETTE.inkMuted}
              fontFamily="var(--font-mono)"
            >
              no_grad warm-up (k = {warmupK})
            </text>
          </g>
        )}

        <g>
          <line x1={gradFirstX} y1={42} x2={gradLastX} y2={42} stroke={PALETTE.cnn} strokeWidth={1.8} />
          <line x1={gradFirstX} y1={42} x2={gradFirstX} y2={49} stroke={PALETTE.cnn} strokeWidth={1.8} />
          <line x1={gradLastX} y1={42} x2={gradLastX} y2={49} stroke={PALETTE.cnn} strokeWidth={1.8} />
          <text
            x={(gradFirstX + gradLastX) / 2}
            y={34}
            textAnchor="middle"
            fontSize={10.2}
            fontWeight={600}
            fill={PALETTE.cnn}
            fontFamily="var(--font-mono)"
          >
            {mode === 'standard' ? 'Gradient-tracked unroll (T = 8)' : `Gradient window (m = ${gradWindowM})`}
          </text>
        </g>

        {/* Stem x0 node */}
        <rect
          x={xStem}
          y={blockY}
          width={stemW}
          height={blockH}
          rx={6}
          fill={PALETTE.paperTop}
          stroke={PALETTE.recall}
          strokeWidth={1.6}
        />
        <text x={xStem + stemW / 2} y={midY - 3} textAnchor="middle" fontSize={11} fontWeight={700} fill={PALETTE.recall} fontFamily="var(--font-mono)">
          x₀
        </text>
        <text x={xStem + stemW / 2} y={midY + 11} textAnchor="middle" fontSize={9.2} fill={PALETTE.inkMuted}>
          stem
        </text>

        {/* Arrow from x0 to first block */}
        <line
          x1={xStem + stemW}
          y1={midY}
          x2={blockX(0) - 3}
          y2={midY}
          stroke={PALETTE.inkSecondary}
          strokeWidth={1.5}
          markerEnd="url(#dw-fwd)"
        />

        {/* Shared recall rail along bottom of blocks */}
        <path
          d={`M ${xStem + stemW / 2} ${blockY + blockH} L ${xStem + stemW / 2} ${blockY + blockH + 18} L ${blockX(totalBlocks - 1) + blockW / 2} ${blockY + blockH + 18}`}
          fill="none"
          stroke={PALETTE.recall}
          strokeWidth={1.2}
          strokeDasharray="3 3"
          opacity={0.7}
        />

        {/* Loop blocks */}
        {Array.from({ length: totalBlocks }, (_, i) => {
          const x = blockX(i);
          const isGrad = i >= gradStartIdx;
          const fill = isGrad ? 'rgba(29, 78, 216, 0.10)' : '#f1f5f9';
          const stroke = isGrad ? PALETTE.cnn : PALETTE.shallow;
          const txtCol = isGrad ? PALETTE.cnn : PALETTE.inkMuted;
          return (
            <g key={i}>
              <line
                x1={x + blockW / 2}
                y1={blockY + blockH + 18}
                x2={x + blockW / 2}
                y2={blockY + blockH + 1}
                stroke={PALETTE.recall}
                strokeWidth={1.1}
                opacity={0.65}
              />
              <rect x={x} y={blockY} width={blockW} height={blockH} rx={5} fill={fill} stroke={stroke} strokeWidth={isGrad ? 1.7 : 1.2} />
              <text x={x + blockW / 2} y={midY - 3} textAnchor="middle" fontSize={10.2} fontWeight={700} fill={txtCol} fontFamily="var(--font-mono)">
                f_θ
              </text>
              <text x={x + blockW / 2} y={midY + 11} textAnchor="middle" fontSize={9.2} fill={txtCol} fontFamily="var(--font-mono)">
                t={i + 1}
              </text>
              {i < totalBlocks - 1 && (
                <line
                  x1={x + blockW}
                  y1={midY}
                  x2={blockX(i + 1) - 3}
                  y2={midY}
                  stroke={PALETTE.inkSecondary}
                  strokeWidth={1.3}
                  markerEnd="url(#dw-fwd)"
                />
              )}
            </g>
          );
        })}

        {/* Arrow from last block to Loss */}
        <line
          x1={blockX(totalBlocks - 1) + blockW}
          y1={midY}
          x2={xLoss - 3}
          y2={midY}
          stroke={PALETTE.inkSecondary}
          strokeWidth={1.5}
          markerEnd="url(#dw-fwd)"
        />

        {/* Loss node */}
        <rect
          x={xLoss}
          y={blockY}
          width={lossW}
          height={blockH}
          rx={6}
          fill="rgba(217, 72, 43, 0.09)"
          stroke={PALETTE.vit}
          strokeWidth={1.6}
        />
        <text x={xLoss + lossW / 2} y={midY - 3} textAnchor="middle" fontSize={10.8} fontWeight={700} fill={PALETTE.vit} fontFamily="var(--font-mono)">
          Loss
        </text>
        <text x={xLoss + lossW / 2} y={midY + 11} textAnchor="middle" fontSize={9.2} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
          t={totalBlocks}
        </text>

        {/* Crisp red stop_grad cut */}
        {mode === 'detached' && (
          <g>
            <line
              x1={cutX}
              y1={20}
              x2={cutX}
              y2={176}
              stroke={PALETTE.danger}
              strokeWidth={2}
              strokeDasharray="4 3"
            />
            <rect
              x={cutX - 38}
              y={119}
              width={76}
              height={18}
              rx={4}
              fill="#fef2f2"
              stroke={PALETTE.danger}
              strokeWidth={1.2}
            />
            <text
              x={cutX}
              y={131.5}
              textAnchor="middle"
              fontSize={9.6}
              fontWeight={700}
              fill={PALETTE.danger}
              fontFamily="var(--font-mono)"
            >
              stop_grad
            </text>
          </g>
        )}

        {/* Backward gradient flow rail */}
        <path
          d={`M ${xLoss + lossW / 2} ${blockY + blockH + 4} L ${xLoss + lossW / 2} ${156} L ${gradFirstX + 6} ${156}`}
          fill="none"
          stroke={PALETTE.cnn}
          strokeWidth={2}
          strokeDasharray="5 3"
          markerEnd="url(#dw-bwd)"
        />
        <text
          x={(xLoss + lossW / 2 + gradFirstX) / 2}
          y={173}
          textAnchor="middle"
          fontSize={10.2}
          fontWeight={600}
          fill={PALETTE.cnn}
          fontFamily="var(--font-mono)"
        >
          {mode === 'standard'
            ? '∇θ backpropagates through all 8 passes to x₀'
            : `∇θ stops at detach (only passes ${warmupK + 1}..${warmupK + gradWindowM})`}
        </text>

        {/* Label for x0 rail */}
        <text x={xStem + stemW / 2} y={blockY + blockH + 34} textAnchor="middle" fontSize={9.2} fill={PALETTE.recall} fontFamily="var(--font-mono)">
          x₀ recall
        </text>
      </svg>

      <div className="stat-strip" style={{ margin: '12px 0 0' }}>
        <div className="stat-cell">
          <div className="stat-k">{pick(lang, 'Warm-Up Passes (no_grad)', 'Warm-Up pass တွေ (no_grad)')}</div>
          <div className="stat-v" style={{ color: mode === 'detached' ? PALETTE.inkSecondary : PALETTE.inkMuted }}>
            {mode === 'standard' ? '0' : `${warmupK}`}
          </div>
          <div className="stat-sub">
            {mode === 'standard'
              ? pick(lang, 'Every pass is tracked in autograd', 'pass တိုင်းကို autograd နဲ့ မှတ်ထား')
              : pick(lang, 'Sampled uniformly from 0 to 12', '0 ကနေ 12 အတွင်း ကျပန်းရွေးထား')}
          </div>
        </div>
        <div className="stat-cell">
          <div className="stat-k">{pick(lang, 'Gradient Window', 'Gradient ဘောင်')}</div>
          <div className="stat-v" style={{ color: PALETTE.cnn }}>
            {mode === 'standard' ? '8 passes' : `m = ${gradWindowM} passes`}
          </div>
          <div className="stat-sub">
            {mode === 'standard'
              ? pick(lang, 'Fixed backward distance to stem', 'stem ဆီ ပြန်သွားတဲ့ အကွာအဝေး အသေ')
              : pick(lang, 'Constant memory cost at any depth', 'depth ဘယ်လောက်များများ memory ကိန်းသေ')}
          </div>
        </div>
        <div className="stat-cell">
          <div className="stat-k">{pick(lang, 'Depth Seen in Batch', 'Batch ထဲ မြင်ရတဲ့ Depth')}</div>
          <div className="stat-v" style={{ color: mode === 'detached' ? PALETTE.recall : PALETTE.ochre }}>
            t = {totalBlocks}
          </div>
          <div className="stat-sub">
            {mode === 'standard'
              ? pick(lang, 'Always stops at t = 8', 't = 8 မှာ အမြဲ ရပ်')
              : pick(
                  lang,
                  `Spans passes ${warmupK + 1} to ${warmupK + gradWindowM}`,
                  `pass ${warmupK + 1} ကနေ ${warmupK + gradWindowM} အထိ`
                )}
          </div>
        </div>
      </div>

      <LiveTakeaway tone={mode === 'detached' ? 'viridian' : 'ochre'}>
        {mode === 'standard' ? (
          pick(
            lang,
            <>
              Under standard 8-pass unrolling, gradients always flow across the fixed window <strong>t = 1..8</strong>. The shared block can specialize to terminate right at pass 8, and running past pass 8 pushes states out of distribution.
            </>,
            <>
              ပုံမှန် 8-pass unrolling မှာ gradient တွေဟာ <strong>t = 1..8</strong> ဘောင်အသေအတွင်းပဲ စီးဆင်းပါတယ်။ ဒါကြောင့် shared block က pass 8 မှာ အဆုံးသတ်ဖို့ အလေ့အကျင့်ရသွားပြီး pass 8 ကျော်ရင် state တွေ ပုံပျက်သွားပါတယ်။
            </>
          )
        ) : (
          pick(
            lang,
            <>
              With <strong>k = {warmupK}</strong> detached warm-up passes and <strong>stop_grad</strong> before pass <strong>{warmupK + 1}</strong>, the optimizer trains <code>f_θ</code> to produce an accurate state at <strong>t = {warmupK + gradWindowM}</strong> from an arbitrary upstream state <code>h_{warmupK}</code>. Memory stays bounded at <strong>m = {gradWindowM}</strong> passes.
            </>,
            <>
              Warm-up <strong>k = {warmupK}</strong> passes လည်ပြီး pass <strong>{warmupK + 1}</strong> မတိုင်ခင် <strong>stop_grad</strong> ဖြတ်ထားတာကြောင့် optimizer ဟာ ဘယ် <code>h_{warmupK}</code> ကနေမဆို <strong>t = {warmupK + gradWindowM}</strong> မှာ တိကျတဲ့ state ထွက်အောင် <code>f_θ</code> ကို လေ့ကျင့်ပေးပါတယ်။ Memory သုံးစွဲမှုကလည်း <strong>m = {gradWindowM}</strong> passes မှာပဲ ရှိနေပါတယ်။
            </>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};

interface GridConfig {
  size: 13 | 19 | 25;
  label: string;
  tag: string;
  tagMy: string;
  cnnAcc: number;
  vitAcc: number;
  meanPathLen: number;
}

const GRID_CONFIGS: GridConfig[] = [
  { size: 13, label: '13×13', tag: 'Train size', tagMy: 'လေ့ကျင့်အရွယ်', cnnAcc: 100.0, vitAcc: 2.0, meanPathLen: 55.7 },
  { size: 19, label: '19×19', tag: '2.1× cells', tagMy: 'အကွက် 2.1×', cnnAcc: 92.5, vitAcc: 0.0, meanPathLen: 113.8 },
  { size: 25, label: '25×25', tag: '3.7× cells', tagMy: 'အကွက် 3.7×', cnnAcc: 66.5, vitAcc: 0.0, meanPathLen: 187.7 },
];

export const GridScalingEquivarianceVisual: React.FC<{}> = () => {
  const { lang } = useExplainer();
  const [gridIdx, setGridIdx] = useState<0 | 1 | 2>(1);
  const cfg = GRID_CONFIGS[gridIdx];
  const n = cfg.size;
  const [focusCell, setFocusCell] = useState<{ r: number; c: number }>({ r: 6, c: 6 });

  const clampedR = Math.max(1, Math.min(n - 2, focusCell.r));
  const clampedC = Math.max(1, Math.min(n - 2, focusCell.c));

  const tokens = n * n;
  const attnPairs = tokens * tokens;
  const scaleRatio = tokens / (13 * 13);

  const S = 260;
  const pad = 10;
  const cell = (S - pad * 2) / n;

  // Deterministic stylized corridor pattern so each grid clearly reads as a maze
  const isWall = (r: number, c: number) => {
    if (r === 0 || c === 0 || r === n - 1 || c === n - 1) return true;
    if (r === 1 && c === 1) return false;
    if (r === n - 2 && c === n - 2) return false;
    if (r % 2 === 0 && c % 2 === 0) return true;
    if (r % 2 === 0 && (r * 7 + c * 11) % 5 === 0) return true;
    if (c % 2 === 0 && (r * 13 + c * 5) % 4 === 0) return true;
    return false;
  };

  // Pick a few global attention targets for the ViT panel
  const vitTargets = useMemo(() => {
    const coords = [
      { r: 2, c: 2 },
      { r: 2, c: n - 3 },
      { r: n - 3, c: 2 },
      { r: n - 3, c: n - 3 },
      { r: Math.floor(n / 2), c: 1 },
      { r: 1, c: Math.floor(n / 2) },
      { r: n - 2, c: Math.floor(n / 2) },
      { r: Math.floor(n / 2), c: n - 2 },
    ];
    return coords;
  }, [n]);

  const handleCellSelect = (r: number, c: number) => {
    setFocusCell({ r: Math.max(1, Math.min(n - 2, r)), c: Math.max(1, Math.min(n - 2, c)) });
  };

  return (
    <EditorialStage
      id="fig-grid-equivariance"
      label="Concept 8A"
      title={pick(
        lang,
        'Grid Scaling: Translation Equivariance (3×3 CNN) vs. Fixed Token Grid (ViT)',
        'Grid ချဲ့ခြင်း: Translation Equivariance (3×3 CNN) နဲ့ Fixed Token Grid (ViT)'
      )}
      controls={
        <div className="ctrl-row">
          <div className="seg-group">
            {GRID_CONFIGS.map((g, idx) => (
              <button
                key={g.size}
                type="button"
                className={`seg-btn ${gridIdx === idx ? 'active' : ''}`}
                onClick={() => {
                  setGridIdx(idx as 0 | 1 | 2);
                  const mid = Math.floor(g.size / 2);
                  setFocusCell({ r: mid, c: mid });
                }}
              >
                {g.label} ({pick(lang, g.tag, g.tagMy)})
              </button>
            ))}
          </div>
        </div>
      }
      caption={pick(
        lang,
        <>
          <strong>Why the CNN transfers across grid sizes:</strong> Click or hover any cell in either grid to move the highlighted site. A <code>3×3</code> convolutional kernel reuses the same 9 relative offsets at every coordinate, so changing the board from <code>13×13</code> to <code>25×25</code> leaves its local update rule intact. A Vision Transformer ties spatial coordinates to a <code>13×13</code> learned positional table and scales global attention pairs quadratically with token count (<code>N² × N²</code>).
        </>,
        <>
          <strong>CNN က grid အရွယ်အစား ပြောင်းလည်း ကောင်းကောင်း အလုပ်လုပ်နိုင်တဲ့ အကြောင်းရင်း:</strong> ဘယ် grid ပေါ်က အကွက်ကိုမဆို နှိပ်ကြည့်ပါ။ <code>3×3</code> convolutional kernel ဟာ နေရာတိုင်းမှာ အနီးပတ်လည် 9 ကွက်ရဲ့ စည်းမျဉ်းကိုပဲ ပြန်သုံးတာကြောင့် <code>13×13</code> ကနေ <code>25×25</code> ကို ချဲ့လည်း လုပ်ဆောင်ပုံ မပျက်ပါဘူး။ ViT ကတော့ တည်နေရာတွေကို <code>13×13</code> positional table အသေနဲ့ ချိတ်ထားပြီး global attention အတွဲတွေဟာ token အရေအတွက်အလိုက် နှစ်ထပ်ကိန်းအတိုင်း (<code>N² × N²</code>) များလာပါတယ်။
        </>
      )}
    >
      <div className="grid-2" style={{ alignItems: 'start' }}>
        {/* Left: Looped 3x3 CNN */}
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6 }}>
            <strong style={{ fontSize: 12.8, color: PALETTE.cnn }}>
              {pick(lang, 'Looped 3×3 CNN (Local Kernel)', 'Looped 3×3 CNN (Local Kernel)')}
            </strong>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 600, color: PALETTE.recall }}>
              {pick(lang, 'Exact solve:', 'တိကျမှု:')} {cfg.cnnAcc.toFixed(1)}%
            </span>
          </div>

          <div style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
            <svg
              viewBox={`0 0 ${S} ${S}`}
              style={{ width: '100%', maxWidth: 260, height: 'auto', display: 'block', background: PALETTE.surface, cursor: 'pointer' }}
              role="img"
              aria-label={pick(
                lang,
                `CNN 3x3 kernel sliding over ${n} by ${n} maze grid`,
                `${n}×${n} maze grid ပေါ်က CNN 3×3 kernel`
              )}
            >
              {Array.from({ length: n }, (_, r) =>
                Array.from({ length: n }, (_, c) => {
                  const wall = isWall(r, c);
                  const inKernel = Math.abs(r - clampedR) <= 1 && Math.abs(c - clampedC) <= 1;
                  const isCenter = r === clampedR && c === clampedC;
                  return (
                    <rect
                      key={`${r}-${c}`}
                      x={pad + c * cell}
                      y={pad + r * cell}
                      width={cell - 0.5}
                      height={cell - 0.5}
                      fill={
                        isCenter
                          ? PALETTE.cnn
                          : inKernel
                            ? 'rgba(29, 78, 216, 0.24)'
                            : wall
                              ? '#cbd5e1'
                              : '#f8fafc'
                      }
                      stroke={inKernel ? PALETTE.cnn : PALETTE.border}
                      strokeWidth={inKernel ? 0.9 : 0.35}
                      onMouseEnter={() => handleCellSelect(r, c)}
                      onClick={() => handleCellSelect(r, c)}
                    />
                  );
                })
              )}
              {/* Crisp 3x3 kernel outline */}
              <rect
                x={pad + (clampedC - 1) * cell}
                y={pad + (clampedR - 1) * cell}
                width={cell * 3}
                height={cell * 3}
                fill="none"
                stroke={PALETTE.cnn}
                strokeWidth={2.2}
                pointerEvents="none"
              />
            </svg>

            <div style={{ flex: '1 1 150px', fontSize: 12, color: PALETTE.inkSecondary }}>
              <div style={{ fontFamily: lang === 'my' ? 'var(--font-my)' : 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, textTransform: lang === 'my' ? 'none' : 'uppercase', marginBottom: 4 }}>
                {pick(lang, `Local operator at (${clampedR}, ${clampedC})`, `(${clampedR}, ${clampedC}) မှာရှိတဲ့ operator`)}
              </div>
              <div style={{ marginBottom: 10, lineHeight: 1.5 }}>
                {pick(
                  lang,
                  <>
                    Reads <strong>9 adjacent cells</strong> via relative offsets <code>(Δr, Δc) ∈ {'{-1, 0, +1}²'}</code>.
                  </>,
                  <>
                    <code>(Δr, Δc) ∈ {'{-1, 0, +1}²'}</code> အလိုက် <strong>အနီးအနား 9 ကွက်</strong> ကိုပဲ ဖတ်ပါတယ်။
                  </>
                )}
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>{pick(lang, 'Kernel weights', 'Kernel weight')}</span>
                  <strong style={{ color: PALETTE.cnn }}>{pick(lang, '3×3 (fixed)', '3×3 (အသေ)')}</strong>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>{pick(lang, 'Positional table', 'Positional ဇယား')}</span>
                  <strong style={{ color: PALETTE.recall }}>{pick(lang, 'None', 'မရှိ')}</strong>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>{pick(lang, 'Cells evaluated', 'စစ်ဆေးတဲ့ အကွက်')}</span>
                  <strong>{tokens}</strong>
                </div>
              </div>
              <div style={{ marginTop: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, marginBottom: 3 }}>
                  <span>{pick(lang, `Measured ${cfg.label} solve rate`, `${cfg.label} လက်တွေ့ ဖြေရှင်းနှုန်း`)}</span>
                  <strong className="tabular" style={{ fontFamily: 'var(--font-mono)', color: PALETTE.cnn }}>{cfg.cnnAcc.toFixed(1)}%</strong>
                </div>
                <div className="prob-track" style={{ height: 8 }}>
                  <div className="prob-fill" style={{ width: `${cfg.cnnAcc}%`, background: PALETTE.cnn }} />
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right: Looped ViT */}
        <div className="panel-rule-left">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6 }}>
            <strong style={{ fontSize: 12.8, color: PALETTE.vit }}>
              {pick(lang, 'Looped ViT (Global Tokens + Pos. Embed)', 'Looped ViT (Global Tokens + Pos. Embed)')}
            </strong>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 600, color: PALETTE.danger }}>
              {pick(lang, 'Exact solve:', 'တိကျမှု:')} {cfg.vitAcc.toFixed(1)}%
            </span>
          </div>

          <div style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
            <svg
              viewBox={`0 0 ${S} ${S}`}
              style={{ width: '100%', maxWidth: 260, height: 'auto', display: 'block', background: PALETTE.surface, cursor: 'pointer' }}
              role="img"
              aria-label={pick(
                lang,
                `ViT global attention and positional embedding grid over ${n} by ${n} maze`,
                `${n}×${n} maze ပေါ်က ViT global attention နဲ့ positional embedding grid`
              )}
            >
              {Array.from({ length: n }, (_, r) =>
                Array.from({ length: n }, (_, c) => {
                  const wall = isWall(r, c);
                  const isCenter = r === clampedR && c === clampedC;
                  const outOfTrainExtent = n > 13 && (r >= 13 || c >= 13);
                  return (
                    <rect
                      key={`${r}-${c}`}
                      x={pad + c * cell}
                      y={pad + r * cell}
                      width={cell - 0.5}
                      height={cell - 0.5}
                      fill={
                        isCenter
                          ? PALETTE.vit
                          : outOfTrainExtent
                            ? wall
                              ? 'rgba(217, 72, 43, 0.24)'
                              : 'rgba(217, 72, 43, 0.08)'
                            : wall
                              ? '#cbd5e1'
                              : '#f8fafc'
                      }
                      stroke={PALETTE.border}
                      strokeWidth={0.35}
                      onMouseEnter={() => handleCellSelect(r, c)}
                      onClick={() => handleCellSelect(r, c)}
                    />
                  );
                })
              )}

              {/* Global attention fan from selected token */}
              {vitTargets.map((tgt, idx) => (
                <line
                  key={idx}
                  x1={pad + (clampedC + 0.5) * cell}
                  y1={pad + (clampedR + 0.5) * cell}
                  x2={pad + (tgt.c + 0.5) * cell}
                  y2={pad + (tgt.r + 0.5) * cell}
                  stroke={PALETTE.vit}
                  strokeWidth={1.1}
                  opacity={0.55}
                  strokeDasharray="3 2"
                  pointerEvents="none"
                />
              ))}

              {/* Original 13x13 learned positional extent when scaled up */}
              {n > 13 && (
                <g pointerEvents="none">
                  <rect
                    x={pad}
                    y={pad}
                    width={13 * cell}
                    height={13 * cell}
                    fill="none"
                    stroke={PALETTE.danger}
                    strokeWidth={1.7}
                    strokeDasharray="4 3"
                  />
                  <rect x={pad + 3} y={pad + 3} width={86} height={15} rx={3} fill="rgba(255,255,255,0.9)" />
                  <text x={pad + 6} y={pad + 13.5} fontSize={8.8} fontWeight={600} fill={PALETTE.danger} fontFamily="var(--font-mono)">
                    13×13 train grid
                  </text>
                </g>
              )}

              <circle
                cx={pad + (clampedC + 0.5) * cell}
                cy={pad + (clampedR + 0.5) * cell}
                r={Math.max(3, cell * 0.36)}
                fill={PALETTE.vit}
                stroke="#ffffff"
                strokeWidth={1.2}
                pointerEvents="none"
              />
            </svg>

            <div style={{ flex: '1 1 150px', fontSize: 12, color: PALETTE.inkSecondary }}>
              <div style={{ fontFamily: lang === 'my' ? 'var(--font-my)' : 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, textTransform: lang === 'my' ? 'none' : 'uppercase', marginBottom: 4 }}>
                {pick(lang, `Token scaling at ${cfg.label}`, `${cfg.label} မှာရှိတဲ့ token ပမာဏ`)}
              </div>
              <div style={{ marginBottom: 10, lineHeight: 1.5 }}>
                {n === 13
                  ? pick(
                      lang,
                      'Matches the 169-token table used during training, yet global attention still struggles with step-by-step path tracing.',
                      'လေ့ကျင့်ချိန်က 169-token table နဲ့ အတိအကျ ကိုက်ပေမဲ့ global attention က တစ်ဆင့်ချင်း လမ်းကြောင်းလိုက်ရာမှာ အခက်တွေ့ပါတယ်။'
                    )
                  : pick(
                      lang,
                      `Interpolates 169 learned positions across ${tokens} tokens (${scaleRatio.toFixed(1)}× denser). Attention distributes mass across ${(attnPairs / 1000).toFixed(1)}K pairs.`,
                      `လေ့ကျင့်ထားတဲ့ 169 position တွေကို token ${tokens} ခုပေါ် ပြန်ဖြန့် (interpolate) ထားပါတယ် (${scaleRatio.toFixed(1)}× ပိုသိပ်သည်း)။ Attention ကို အတွဲပေါင်း ${(attnPairs / 1000).toFixed(1)}K မှာ ခွဲဝေရပါတယ်။`
                    )}
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>{pick(lang, 'Tokens (N²)', 'Tokens (N²)')}</span>
                  <strong style={{ color: PALETTE.vit }}>{tokens}</strong>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>{pick(lang, 'Attention pairs', 'Attention အတွဲတွေ')}</span>
                  <strong style={{ color: n > 13 ? PALETTE.danger : PALETTE.ink }}>{(attnPairs / 1000).toFixed(1)}K</strong>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>{pick(lang, 'Pos. embedding', 'Pos. embedding')}</span>
                  <strong style={{ color: n > 13 ? PALETTE.danger : PALETTE.inkSecondary }}>
                    {n === 13 ? pick(lang, 'Native 13×13', 'မူရင်း 13×13') : pick(lang, 'Stretched', 'ပြန်ဖြန့်ထား')}
                  </strong>
                </div>
              </div>
              <div style={{ marginTop: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, marginBottom: 3 }}>
                  <span>{pick(lang, `Measured ${cfg.label} solve rate`, `${cfg.label} လက်တွေ့ ဖြေရှင်းနှုန်း`)}</span>
                  <strong className="tabular" style={{ fontFamily: 'var(--font-mono)', color: PALETTE.danger }}>{cfg.vitAcc.toFixed(1)}%</strong>
                </div>
                <div className="prob-track" style={{ height: 8 }}>
                  <div className="prob-fill" style={{ width: `${cfg.vitAcc}%`, background: PALETTE.vit }} />
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <LiveTakeaway tone={n > 13 ? 'blue' : 'viridian'}>
        {pick(
          lang,
          <>
            On <strong>{cfg.label}</strong> boards (mean solution length <strong>{cfg.meanPathLen.toFixed(1)} cells</strong>), the looped 3×3 CNN applies the same 9-neighbor rule across all <strong>{tokens}</strong> cells and reaches <strong>{cfg.cnnAcc.toFixed(1)}%</strong> exact solve rate. The looped ViT faces <strong>{(attnPairs / 1000).toFixed(1)}K</strong> pairwise token interactions and scores <strong>{cfg.vitAcc.toFixed(1)}%</strong>.
          </>,
          <>
            <strong>{cfg.label}</strong> maze တွေမှာ (ပျမ်းမျှ လမ်းကြောင်းအရှည် <strong>{cfg.meanPathLen.toFixed(1)} ကွက်</strong>) looped 3×3 CNN ဟာ 9-neighbor စည်းမျဉ်းတစ်မျိုးတည်းကို <strong>{tokens}</strong> ကွက်လုံးမှာ အသုံးချပြီး <strong>{cfg.cnnAcc.toFixed(1)}%</strong> တိကျစွာ ဖြေရှင်းနိုင်ပါတယ်။ looped ViT ကတော့ token အတွဲပေါင်း <strong>{(attnPairs / 1000).toFixed(1)}K</strong> ကို ကိုင်တွယ်ရပြီး <strong>{cfg.vitAcc.toFixed(1)}%</strong> ပဲ ရပါတယ်။
          </>
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
