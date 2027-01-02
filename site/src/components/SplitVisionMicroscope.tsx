import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play } from 'lucide-react';
import { Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';
import {
  EditorialStage,
  GuidedMissions,
  LiveTakeaway,
  MathDrawerTrigger,
  ProbMeters,
} from './EditorialChrome';
import { PALETTE, RampTone, seqRgb } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  data: Act1InternalsData | null;
}

type Lens = 'rays' | 'logit' | 'features';

const HEAD_COLORS = [PALETTE.vit, '#64748b', PALETTE.cnn, '#a855f7', PALETTE.ochre, PALETTE.recall];

function nearestKey(target: number, keys: number[]): number {
  let best = keys[0];
  let d = Math.abs(target - best);
  for (const k of keys) {
    const nd = Math.abs(target - k);
    if (nd < d) {
      best = k;
      d = nd;
    }
  }
  return best;
}

const RegisteredOverlay: React.FC<{
  imgObj: HTMLImageElement | null;
  map: number[][];
  tone: RampTone;
  opacity?: number;
  ghostBg?: boolean;
  size?: number;
}> = ({ imgObj, map, tone, opacity = 0.65, ghostBg = false, size = 128 }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    c.width = size;
    c.height = size;
    ctx.clearRect(0, 0, size, size);
    if (imgObj) {
      if (ghostBg) ctx.filter = 'grayscale(100%) opacity(0.32)';
      ctx.drawImage(imgObj, 0, 0, size, size);
      ctx.filter = 'none';
    }
    const h = map.length;
    const w = map[0].length;
    const cw = size / w;
    const ch = size / h;
    for (let r = 0; r < h; r++) {
      for (let col = 0; col < w; col++) {
        const v = Math.max(0, Math.min(1, map[r][col]));
        const [rr, gg, bb] = seqRgb(v, tone);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * opacity})`;
        ctx.fillRect(col * cw, r * ch, cw + 0.4, ch + 0.4);
      }
    }
  }, [imgObj, map, tone, opacity, ghostBg, size]);
  return (
    <canvas
      ref={ref}
      style={{ display: 'block', width: '100%', aspectRatio: '1/1', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 4 }}
    />
  );
};

export const SplitVisionMicroscope: React.FC<Props> = ({ data }) => {
  const { lang, selectedSampleIdx, setSelectedSampleIdx, markExplored } = useExplainer();
  const [lens, setLens] = useState<Lens>('rays');
  const [step, setStep] = useState(8);
  const [playing, setPlaying] = useState(false);
  const [attnMode, setAttnMode] = useState<'single' | 'rollout' | 'diff'>('single');
  const [probe, setProbe] = useState<[number, number]>([3, 3]);
  const [spotlightCh, setSpotlightCh] = useState<{ arch: 'cnn' | 'vit'; idx: number } | null>(null);
  const [activeHead, setActiveHead] = useState<number | null>(null);
  const [activeMission, setActiveMission] = useState<string | undefined>(undefined);
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => setStep((s) => (s >= 16 ? 1 : s + 1)), 420);
    return () => window.clearInterval(id);
  }, [playing]);

  const meta = data?.microscopeMeta[selectedSampleIdx];
  const cnnEntry = data?.models['iso_cnn_looped_1x8']?.samples[selectedSampleIdx];
  const vitEntry = data?.models['vit_looped']?.samples[selectedSampleIdx];
  const headStats = data?.models['vit_looped']?.headStats;

  useEffect(() => {
    if (!meta) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => setImgObj(img);
    img.src = `${import.meta.env.BASE_URL}${meta.imageUrl}`;
  }, [meta?.imageUrl]);

  useEffect(() => {
    if (vitEntry?.peakPatch) {
      setProbe([Math.min(7, Math.floor(vitEntry.peakPatch[0] / 2)), Math.min(7, Math.floor(vitEntry.peakPatch[1] / 2))]);
    }
  }, [selectedSampleIdx, vitEntry?.peakPatch]);

  const chKey = String(data ? nearestKey(step, data.channelSteps) : 1);
  const attnKey = String(data ? nearestKey(step, data.attnSteps) : 1);
  const headKey = String(data ? nearestKey(step, data.headSteps) : 1);

  const cnnCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const vitCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const vitAttnVec = useMemo(() => {
    const q = probe[0] * 8 + probe[1];
    const baseMat = vitEntry?.attnGrid8x8?.[attnKey];
    const rollMat = vitEntry?.rolloutGrid8x8?.[attnKey];
    const mat1 = vitEntry?.attnGrid8x8?.['1'];
    const mat8 = vitEntry?.attnGrid8x8?.['8'];
    if (attnMode === 'rollout' && rollMat) {
      const row = rollMat[q] ?? rollMat[0];
      const maxv = Math.max(...row, 1e-6);
      return row.map((v) => v / maxv);
    }
    if (attnMode === 'diff' && mat1 && mat8) {
      const d = mat8[q].map((v, i) => v - mat1[q][i]);
      const maxAbs = Math.max(...d.map((x) => Math.abs(x)), 1e-6);
      return d.map((v) => v / maxAbs);
    }
    if (!baseMat) return Array(64).fill(0);
    const row = baseMat[q] ?? baseMat[0];
    const maxv = Math.max(...row, 1e-6);
    return row.map((v) => v / maxv);
  }, [vitEntry, attnKey, attnMode, probe]);

  useEffect(() => {
    const c = cnnCanvasRef.current;
    if (!c || !cnnEntry) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 300;
    c.width = S;
    c.height = S;
    ctx.clearRect(0, 0, S, S);
    if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);

    const sIdx = Math.min(step - 1, cnnEntry.deltaMaps.length - 1);
    const map = lens === 'logit' ? cnnEntry.spatialLogitTrue?.[sIdx] ?? cnnEntry.energyMaps[sIdx] : cnnEntry.deltaMaps[sIdx];
    const tone: RampTone = lens === 'logit' ? 'viridian' : 'ochre';
    const cw = S / map[0].length;
    const ch = S / map.length;
    for (let r = 0; r < map.length; r++) {
      for (let col = 0; col < map[0].length; col++) {
        const v = Math.max(0, Math.min(1, map[r][col]));
        const [rr, gg, bb] = seqRgb(v, tone);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.56})`;
        ctx.fillRect(col * cw, r * ch, cw + 0.5, ch + 0.5);
      }
    }
    const cell8 = S / 8;
    const px = (probe[1] + 0.5) * cell8;
    const py = (probe[0] + 0.5) * cell8;
    if (lens === 'rays') {
      const boxRad = Math.min(4, 1 + Math.floor(step / 3));
      const x0 = Math.max(0, (probe[1] - boxRad) * cell8);
      const y0 = Math.max(0, (probe[0] - boxRad) * cell8);
      const bw = Math.min(S - x0, (boxRad * 2 + 1) * cell8);
      const bh = Math.min(S - y0, (boxRad * 2 + 1) * cell8);
      ctx.strokeStyle = PALETTE.cnn;
      ctx.lineWidth = 2.2;
      ctx.strokeRect(x0, y0, bw, bh);
    }
    ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = PALETTE.cnn; ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
  }, [imgObj, cnnEntry, step, lens, probe]);

  useEffect(() => {
    const c = vitCanvasRef.current;
    if (!c || !vitEntry) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 300;
    c.width = S;
    c.height = S;
    ctx.clearRect(0, 0, S, S);
    if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);

    const sIdx = Math.min(step - 1, vitEntry.energyMaps.length - 1);
    const cell8 = S / 8;

    if (lens === 'logit') {
      const map = vitEntry.spatialLogitTrue?.[sIdx] ?? vitEntry.energyMaps[sIdx];
      const cw = S / map[0].length;
      const ch = S / map.length;
      for (let r = 0; r < map.length; r++) {
        for (let col = 0; col < map[0].length; col++) {
          const v = Math.max(0, Math.min(1, map[r][col]));
          const [rr, gg, bb] = seqRgb(v, 'viridian');
          ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.56})`;
          ctx.fillRect(col * cw, r * ch, cw + 0.5, ch + 0.5);
        }
      }
    } else {
      for (let r = 0; r < 8; r++) {
        for (let col = 0; col < 8; col++) {
          const raw = vitAttnVec[r * 8 + col];
          if (attnMode === 'diff') {
            ctx.fillStyle = raw >= 0 ? `rgba(217,72,43,${raw * 0.6})` : `rgba(29,78,216,${-raw * 0.55})`;
          } else {
            const [rr, gg, bb] = seqRgb(Math.max(0, raw), 'terracotta');
            ctx.fillStyle = `rgba(${rr},${gg},${bb},${Math.max(0, raw) * 0.5})`;
          }
          ctx.fillRect(col * cell8, r * cell8, cell8 + 0.4, cell8 + 0.4);
        }
      }

      const sx = (probe[1] + 0.5) * cell8;
      const sy = (probe[0] + 0.5) * cell8;
      const ranked = vitAttnVec
        .map((v, i) => ({ v, i, score: attnMode === 'diff' ? Math.abs(v) : v }))
        .filter((o) => o.i !== probe[0] * 8 + probe[1])
        .sort((a, b) => b.score - a.score)
        .slice(0, 8);

      for (const item of ranked) {
        if (item.score < 0.22) continue;
        const tr = Math.floor(item.i / 8);
        const tc = item.i % 8;
        const tx = (tc + 0.5) * cell8;
        const ty = (tr + 0.5) * cell8;
        const mx = (sx + tx) / 2;
        const my = (sy + ty) / 2 - Math.min(36, Math.hypot(tx - sx, ty - sy) * 0.22);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.quadraticCurveTo(mx, my, tx, ty);
        ctx.strokeStyle =
          attnMode === 'diff' && item.v < 0
            ? `rgba(29,78,216,${0.3 + item.score * 0.65})`
            : `rgba(255,255,255,${0.38 + item.score * 0.58})`;
        ctx.lineWidth = 1.1 + item.score * 2.4;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(tx, ty, 2.2 + item.score * 2.6, 0, Math.PI * 2);
        ctx.fillStyle = attnMode === 'diff' && item.v < 0 ? PALETTE.cnn : PALETTE.vit;
        ctx.fill();
      }
    }

    const px = (probe[1] + 0.5) * cell8;
    const py = (probe[0] + 0.5) * cell8;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2.6;
    ctx.strokeRect(probe[1] * cell8 + 1, probe[0] * cell8 + 1, cell8 - 2, cell8 - 2);
    ctx.strokeStyle = PALETTE.vit;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(probe[1] * cell8 + 1, probe[0] * cell8 + 1, cell8 - 2, cell8 - 2);
    ctx.beginPath(); ctx.arc(px, py, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = '#fff'; ctx.fill();
  }, [imgObj, vitEntry, step, lens, probe, vitAttnVec, attnMode]);

  const handlePointerProbe = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.min(7, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * 8)));
    const row = Math.min(7, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * 8)));
    setProbe([row, col]);
  };

  if (!data || !meta || !cnnEntry || !vitEntry) {
    return (
      <EditorialStage
        label="Figure 4"
        title={pick(lang, 'Internal Activations: Looped CNN vs. Looped ViT', 'အတွင်းပိုင်း Activation တွေ: Looped CNN vs. Looped ViT')}
      >
        <div style={{ color: PALETTE.inkMuted, fontSize: 13 }}>
          {pick(lang, 'Loading activation data...', 'Activation ဒေတာ တင်နေပါတယ်...')}
        </div>
      </EditorialStage>
    );
  }

  const cMeta = cnnEntry.stepsMeta[Math.min(step - 1, cnnEntry.stepsMeta.length - 1)];
  const vMeta = vitEntry.stepsMeta[Math.min(step - 1, vitEntry.stepsMeta.length - 1)];
  const cDeltaSeries = cnnEntry.deltaMaps.map((m) => m[probe[0] * 2]?.[probe[1] * 2] ?? 0);
  const cFlip = cnnEntry.stepsMeta[0].predIdx !== meta.trueLabel && cnnEntry.stepsMeta[7]?.predIdx === meta.trueLabel;
  const vFlip = vitEntry.stepsMeta[0].predIdx !== meta.trueLabel && vitEntry.stepsMeta[7]?.predIdx === meta.trueLabel;

  const missions = [
    {
      id: 'flip',
      label: pick(lang, 'Compare pass 1 and pass 8', 'pass 1 နဲ့ pass 8 နှိုင်းယှဉ်ပါ'),
      onClick: () => {
        setPlaying(false);
        setLens('logit');
        setStep((s) => (s === 1 ? 8 : 1));
        setActiveMission('flip');
      },
    },
    {
      id: 'rollout',
      label: pick(lang, 'Multi-hop ViT rollout', 'ViT Multi-hop rollout'),
      onClick: () => {
        setPlaying(false);
        setLens('rays');
        setAttnMode('rollout');
        setStep(8);
        setActiveMission('rollout');
      },
    },
    {
      id: 'heads',
      label: pick(lang, 'Inspect attention head distances', 'attention head အကွာအဝေးတွေ ကြည့်ပါ'),
      onClick: () => {
        setPlaying(false);
        setLens('features');
        setActiveHead(0);
        setStep(8);
        setActiveMission('heads');
      },
    },
  ];

  const spotMap =
    spotlightCh?.arch === 'cnn'
      ? cnnEntry.channelsByStep[chKey]?.[spotlightCh.idx]
      : spotlightCh?.arch === 'vit'
        ? vitEntry.channelsByStep[chKey]?.[spotlightCh.idx]
        : null;

  return (
    <EditorialStage
      id="fig-microscope"
      label="Figure 4"
      title={pick(lang, 'Internal Activations: Looped CNN vs. Looped ViT', 'အတွင်းပိုင်း Activation တွေ: Looped CNN vs. Looped ViT')}
      controls={
        <div className="seg-group" role="tablist">
          <button type="button" className={`seg-btn ${lens === 'rays' ? 'active' : ''}`} onClick={() => setLens('rays')}>
            {pick(lang, 'Spatial Focus', 'နေရာအလိုက် Focus')}
          </button>
          <button type="button" className={`seg-btn ${lens === 'logit' ? 'active' : ''}`} onClick={() => setLens('logit')}>
            {pick(lang, 'Patch Logits', 'Patch Logit တွေ')}
          </button>
          <button type="button" className={`seg-btn vit ${lens === 'features' ? 'active' : ''}`} onClick={() => setLens('features')}>
            {pick(lang, 'Channels & Attention Heads', 'Channel နဲ့ Attention Head တွေ')}
          </button>
        </div>
      }
      caption={
        <>
          {pick(
            lang,
            <>
              Pointer position sets the queried 8×8 patch for both models, showing the CNN local neighborhood box on the left and the top ViT attention links on the right. Clicking the <strong>Update Δ</strong> sparkline selects pass <code>t</code>.
            </>,
            <>
              Pointer တင်ထားတဲ့ နေရာက model နှစ်ခုလုံးအတွက် စစ်ဆေးမယ့် 8×8 patch ကို သတ်မှတ်ပေးပါတယ်။ ဘယ်ဘက်မှာ CNN အနီးနား အကွက်ဘောင်၊ ညာဘက်မှာ ViT ထိပ်တန်း attention ချိတ်ဆက်မျဉ်းတွေကို ပြပါတယ်။ <strong>Update Δ</strong> မျဉ်းကွေးကို နှိပ်ပြီး pass <code>t</code> ကို ပြောင်းနိုင်ပါတယ်။
            </>
          )}
          <br />
          <MathDrawerTrigger
            label={pick(lang, 'Show Logit Lens & Rollout equations', 'Logit Lens နဲ့ Rollout ညီမျှခြင်းတွေ ကြည့်ရန်')}
            title={pick(lang, 'Mechanistic Lenses', 'အတွင်းပိုင်း စစ်ဆေးကြည့်ရှုနည်းတွေ')}
          >
            <p>
              {pick(
                lang,
                'Because both classifiers apply LayerNorm and a linear projection after global average pooling, evaluating that head at each spatial position gives the per-patch class logits.',
                'classifier နှစ်ခုလုံးက global average pooling ပြီးရင် LayerNorm နဲ့ linear projection သုံးတာကြောင့် အဲဒီ head ကို နေရာတစ်ခုချင်းစီမှာ တိုက်ရိုက် တွက်ကြည့်ရင် patch အလိုက် class logit တွေကို ရရှိပါတယ်။'
              )}
            </p>
            <p>
              {pick(
                lang,
                'Multi-hop Attention Rollout tracks cumulative token mixing across loops:',
                'Multi-hop Attention Rollout က loop တွေတစ်လျှောက် token တွေ အဆင့်ဆင့် ရောနှောပုံကို ခြေရာခံပေးပါတယ်:'
              )}
            </p>
            <Tex display tex="\tilde{A}_t = \prod_{k=1}^{t} \big(0.5\, A_k + 0.5\, I\big)" />
          </MathDrawerTrigger>
        </>
      }
    >
      <GuidedMissions missions={missions} activeId={activeMission} sectionId="sec-microscope" />

      {/* Photo Strip + Flip Jump */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
        <div className="thumb-strip" style={{ paddingBottom: 2 }}>
          {data.microscopeMeta.map((m, i) => (
            <button
              key={m.id}
              type="button"
              className={`thumb-btn ${i === selectedSampleIdx ? 'active' : ''}`}
              onClick={() => {
                markExplored('sec-microscope');
                setSelectedSampleIdx(i);
              }}
              title={m.trueClass}
            >
              <img src={`${import.meta.env.BASE_URL}${m.imageUrl}`} alt={m.trueClass} style={{ width: 40, height: 40 }} />
              {m.isFlipCandidate && <span className="flip-pip">flip</span>}
            </button>
          ))}
        </div>
        {(cFlip || vFlip) && (
          <button
            type="button"
            className="chip-btn recall-active"
            onClick={() => {
              markExplored('sec-microscope');
              setPlaying(false);
              setStep(step === 1 ? 8 : 1);
            }}
          >
            {pick(lang, 'Toggle pass 1 / pass 8', 'pass 1 / pass 8 ပြောင်းကြည့်ပါ')}
          </button>
        )}
      </div>

      {/* Synchronized Timeline Scrubber + Step Pills */}
      <div className="ctrl-row" style={{ justifyContent: 'space-between', marginBottom: 14, paddingBottom: 10, borderBottom: `1px solid ${PALETTE.border}` }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="chip-btn primary"
            onClick={() => {
              markExplored('sec-microscope');
              setPlaying((p) => !p);
            }}
          >
            {playing ? <Pause size={11} /> : <Play size={11} />} {playing ? pick(lang, 'Pause', 'ရပ်ပါ') : pick(lang, 'Play 1..16', 'ဖွင့်ပါ 1..16')}
          </button>
          <div className="step-pills">
            {[1, 2, 4, 6, 8, 12, 16].map((t) => (
              <button
                key={t}
                type="button"
                className={`step-pill ${t === 8 ? 'mark' : ''} ${step === t ? 'active' : ''}`}
                onClick={() => {
                  markExplored('sec-microscope');
                  setPlaying(false);
                  setStep(t);
                }}
              >
                {t}
              </button>
            ))}
          </div>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11.6, color: PALETTE.inkSecondary, fontVariantNumeric: 'tabular-nums' }}>
            t = <strong>{step}</strong>/16{step > 8 ? pick(lang, ' (extrapolated)', ' (extrapolation)') : ''}
          </span>
        </div>

        {lens === 'rays' && (
          <div className="seg-group">
            <button type="button" className={`seg-btn vit ${attnMode === 'single' ? 'active' : ''}`} onClick={() => setAttnMode('single')}>
              {pick(lang, 'Direct Aₜ', 'တိုက်ရိုက် Aₜ')}
            </button>
            <button type="button" className={`seg-btn vit ${attnMode === 'rollout' ? 'active' : ''}`} onClick={() => setAttnMode('rollout')}>
              Multi-Hop Ãₜ
            </button>
            <button type="button" className={`seg-btn vit ${attnMode === 'diff' ? 'active' : ''}`} onClick={() => setAttnMode('diff')}>
              {pick(lang, 'Shift A₈−A₁', 'ပြောင်းလဲမှု A₈−A₁')}
            </button>
          </div>
        )}
      </div>

      {(lens === 'rays' || lens === 'logit') && (
        <div className="grid-2" style={{ alignItems: 'start' }}>
          {/* CNN Panel */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 12.6 }}>
              <strong style={{ color: PALETTE.cnn }}>Looped ConvNeXt CNN</strong>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 600, color: cMeta.predIdx === meta.trueLabel ? PALETTE.recall : PALETTE.danger }}>
                {cMeta.predIdx === meta.trueLabel ? pick(lang, 'Correct ✓', 'မှန် ✓') : pick(lang, 'Wrong ✗', 'မှား ✗')}
              </span>
            </div>
            <canvas
              ref={cnnCanvasRef}
              onPointerDown={(e) => { markExplored('sec-microscope'); handlePointerProbe(e); }}
              onPointerMove={handlePointerProbe}
              style={{ width: '100%', maxWidth: 340, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, cursor: 'crosshair', touchAction: 'none' }}
            />
            <div style={{ maxWidth: 340 }}>
              <ProbMeters
                compact
                accent={PALETTE.cnn}
                entries={cMeta.top3.map((item) => ({
                  label: item.className,
                  prob: item.prob,
                  isTrue: item.classIdx === meta.trueLabel,
                }))}
              />
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 10 }}>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 9.8, color: PALETTE.inkMuted, whiteSpace: 'nowrap' }}>
                  Update Δ (t):
                </span>
                <svg
                  viewBox="0 0 160 28"
                  style={{ width: '100%', height: 28, background: PALETTE.paperTop, borderRadius: 4, border: `1px solid ${PALETTE.border}`, cursor: 'pointer' }}
                  onClick={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
                    setPlaying(false);
                    setStep(Math.min(16, Math.max(1, Math.round(frac * 15) + 1)));
                  }}
                >
                  <path
                    d={cDeltaSeries
                      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${((i / 15) * 154 + 3).toFixed(1)} ${(25 - v * 20).toFixed(1)}`)
                      .join(' ')}
                    fill="none"
                    stroke={PALETTE.ochre}
                    strokeWidth={1.8}
                  />
                  <circle cx={((step - 1) / 15) * 154 + 3} cy={25 - (cDeltaSeries[step - 1] ?? 0) * 20} r={3.4} fill={PALETTE.cnn} />
                </svg>
              </div>
            </div>
          </div>

          {/* ViT Panel */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 12.6 }}>
              <strong style={{ color: PALETTE.vit }}>Looped Vision Transformer</strong>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 600, color: vMeta.predIdx === meta.trueLabel ? PALETTE.recall : PALETTE.danger }}>
                {vMeta.predIdx === meta.trueLabel ? pick(lang, 'Correct ✓', 'မှန် ✓') : pick(lang, 'Wrong ✗', 'မှား ✗')}
              </span>
            </div>
            <canvas
              ref={vitCanvasRef}
              onPointerDown={(e) => { markExplored('sec-microscope'); handlePointerProbe(e); }}
              onPointerMove={handlePointerProbe}
              style={{ width: '100%', maxWidth: 340, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6, cursor: 'crosshair', touchAction: 'none' }}
            />
            <div style={{ maxWidth: 340 }}>
              <ProbMeters
                compact
                accent={PALETTE.vit}
                entries={vMeta.top3.map((item) => ({
                  label: item.className,
                  prob: item.prob,
                  isTrue: item.classIdx === meta.trueLabel,
                }))}
              />
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, marginTop: 9 }}>
                {lens === 'logit'
                  ? pick(lang, `Green = pre-pooling logit for "${meta.trueClass}"`, `အစိမ်းရောင် = "${meta.trueClass}" အတွက် pre-pooling logit`)
                  : pick(
                      lang,
                      `Patch (${probe[0] + 1}, ${probe[1] + 1}) · ${attnMode === 'diff' ? 'red = higher at t=8, blue = lower' : `pass t = ${attnKey}`}`,
                      `Patch (${probe[0] + 1}, ${probe[1] + 1}) · ${attnMode === 'diff' ? 'အနီ = t=8 မှာ ပိုမြင့်၊ အပြာ = ပိုနိမ့်' : `pass t = ${attnKey}`}`
                    )}
              </div>
            </div>
          </div>
        </div>
      )}

      {lens === 'features' && (
        <div>
          {/* Spotlight view when any channel thumbnail is clicked */}
          {spotlightCh && spotMap && (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 16,
                padding: '12px 14px',
                background: PALETTE.paperTop,
                border: `1px solid ${PALETTE.border}`,
                borderRadius: 8,
                marginBottom: 16,
                flexWrap: 'wrap',
              }}
            >
              <div style={{ width: 148 }}>
                <RegisteredOverlay
                  imgObj={imgObj}
                  map={spotMap}
                  tone={spotlightCh.arch === 'cnn' ? 'blue' : 'terracotta'}
                  ghostBg
                  opacity={0.78}
                  size={148}
                />
              </div>
              <div style={{ flex: '1 1 240px' }}>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
                  {pick(lang, 'Channel Detail:', 'Channel အသေးစိတ်:')} {spotlightCh.arch === 'cnn' ? 'Looped CNN' : 'Looped ViT'} #{
                    (spotlightCh.arch === 'cnn' ? cnnEntry.channelIds : vitEntry.channelIds)[spotlightCh.idx]
                  } at t = {chKey}
                </div>
                <p style={{ margin: '6px 0 8px', fontSize: 13, color: PALETTE.inkSecondary }}>
                  {pick(
                    lang,
                    'Each channel is normalized globally across all 16 passes, so dim regions indicate low activation at this pass and saturated regions indicate high activation.',
                    'Channel တစ်ခုချင်းစီကို pass 16 ခုလုံးအပေါ် တစ်ပြေးညီ normalize လုပ်ထားတာကြောင့် အရောင်မှိန်တဲ့ နေရာတွေက activation နည်းပြီး အရောင်တောက်တဲ့ နေရာတွေက activation မြင့်တာကို ပြပါတယ်။'
                  )}
                </p>
                <button type="button" className="chip-btn" onClick={() => setSpotlightCh(null)}>
                  {pick(lang, 'Close', 'ပိတ်ပါ')}
                </button>
              </div>
            </div>
          )}

          {/* Channels Row */}
          <div className="grid-2" style={{ marginBottom: 22 }}>
            <div>
              <div style={{ fontSize: 12, fontWeight: 600, color: PALETTE.cnn, marginBottom: 7 }}>
                {pick(
                  lang,
                  `CNN Top 8 Channels (click to enlarge · t = ${chKey})`,
                  `CNN ထိပ်တန်း Channel 8 ခု (ချဲ့ကြည့်ရန် နှိပ်ပါ · t = ${chKey})`
                )}
              </div>
              <div className="channel-grid">
                {(cnnEntry.channelsByStep[chKey] ?? []).map((m, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => setSpotlightCh({ arch: 'cnn', idx: i })}
                    style={{
                      border: spotlightCh?.arch === 'cnn' && spotlightCh.idx === i ? `2px solid ${PALETTE.cnn}` : '1px solid transparent',
                      padding: 1,
                      background: 'transparent',
                      cursor: 'pointer',
                      borderRadius: 5,
                    }}
                  >
                    <RegisteredOverlay imgObj={imgObj} map={m} tone="blue" ghostBg opacity={0.72} size={112} />
                    <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.5, color: PALETTE.inkMuted, textAlign: 'center', marginTop: 2 }}>
                      ch {cnnEntry.channelIds[i]}
                    </div>
                  </button>
                ))}
              </div>
            </div>
            <div className="panel-rule-left">
              <div style={{ fontSize: 12, fontWeight: 600, color: PALETTE.vit, marginBottom: 7 }}>
                {pick(
                  lang,
                  `ViT Top 8 Channels (click to enlarge · t = ${chKey})`,
                  `ViT ထိပ်တန်း Channel 8 ခု (ချဲ့ကြည့်ရန် နှိပ်ပါ · t = ${chKey})`
                )}
              </div>
              <div className="channel-grid">
                {(vitEntry.channelsByStep[chKey] ?? []).map((m, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => setSpotlightCh({ arch: 'vit', idx: i })}
                    style={{
                      border: spotlightCh?.arch === 'vit' && spotlightCh.idx === i ? `2px solid ${PALETTE.vit}` : '1px solid transparent',
                      padding: 1,
                      background: 'transparent',
                      cursor: 'pointer',
                      borderRadius: 5,
                    }}
                  >
                    <RegisteredOverlay imgObj={imgObj} map={m} tone="terracotta" ghostBg opacity={0.72} size={112} />
                    <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.5, color: PALETTE.inkMuted, textAlign: 'center', marginTop: 2 }}>
                      ch {vitEntry.channelIds[i]}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* ViT Shared Heads + Interactive All-6-Head Legend */}
          <div style={{ paddingTop: 18, borderTop: `1px solid ${PALETTE.border}` }}>
            <div className="grid-aside" style={{ alignItems: 'start' }}>
              <div>
                <div style={{ fontSize: 12.2, fontWeight: 600, color: PALETTE.vit, marginBottom: 8 }}>
                  {pick(
                    lang,
                    `ViT 6 Shared Attention Heads from Peak Patch (t = ${headKey})`,
                    `Peak Patch မှ ViT မျှဝေသုံး Attention Head 6 ခု (t = ${headKey})`
                  )}
                </div>
                <div className="heads-grid">
                  {(vitEntry.headMapsByStep?.[headKey] ?? []).map((hm, hi) => (
                    <button
                      key={hi}
                      type="button"
                      onClick={() => setActiveHead((cur) => (cur === hi ? null : hi))}
                      style={{
                        border: activeHead === hi ? `2px solid ${HEAD_COLORS[hi]}` : `1px solid ${PALETTE.border}`,
                        borderRadius: 5,
                        padding: 3,
                        background: activeHead === hi ? PALETTE.paperTop : '#fff',
                        cursor: 'pointer',
                      }}
                    >
                      <RegisteredOverlay imgObj={imgObj} map={hm} tone={hi % 2 === 0 ? 'terracotta' : 'blue'} ghostBg opacity={0.76} size={116} />
                      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, fontWeight: activeHead === hi ? 700 : 500, color: HEAD_COLORS[hi], textAlign: 'center', marginTop: 3 }}>
                        Head {hi + 1}
                      </div>
                    </button>
                  ))}
                </div>
              </div>

              <div className="panel-rule-left">
                <div style={{ fontSize: 12.2, fontWeight: 600, marginBottom: 6 }}>
                  {pick(
                    lang,
                    'Mean Attention Distance Across Loops (t = 1..16)',
                    'Loop တွေအလိုက် ပျမ်းမျှ Attention အကွာအဝေး (t = 1..16)'
                  )}
                </div>
                {headStats && headStats.length > 0 ? (() => {
                  const allD = headStats.flatMap((hs) => hs.meanDist);
                  const dMin = Math.floor((Math.min(...allD) - 0.25) * 2) / 2;
                  const dMax = Math.ceil((Math.max(...allD) + 0.25) * 2) / 2;
                  const span = Math.max(dMax - dMin, 0.5);
                  const py = (v: number) => 18 + (1 - (v - dMin) / span) * 155;
                  return (
                    <svg viewBox="0 0 320 206" style={{ width: '100%', height: 'auto', display: 'block' }}>
                      {[0, 0.5, 1].map((u) => {
                        const val = dMin + u * span;
                        const y = py(val);
                        return (
                          <g key={u}>
                            <line x1={38} y1={y} x2={308} y2={y} stroke="#e2e5ee" />
                            <text x={33} y={y + 3} textAnchor="end" fontSize={9.5} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                              {val.toFixed(1)}
                            </text>
                          </g>
                        );
                      })}
                      {[1, 4, 8, 12, 16].map((t) => (
                        <text key={t} x={38 + ((t - 1) / 15) * 270} y={189} textAnchor="middle" fontSize={9.5} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                          {t}
                        </text>
                      ))}
                      <text x={173} y={203} textAnchor="middle" fontSize={10} fill={PALETTE.inkSecondary}>Loop pass (t)</text>
                      {headStats.map((hs, idx) => {
                        const d = hs.meanDist
                          .map((v, i) => `${i === 0 ? 'M' : 'L'} ${(38 + (i / 15) * 270).toFixed(1)} ${py(v).toFixed(1)}`)
                          .join(' ');
                        const isFocused = activeHead === null || activeHead === idx;
                        return (
                          <path
                            key={idx}
                            d={d}
                            fill="none"
                            stroke={HEAD_COLORS[idx % HEAD_COLORS.length]}
                            strokeWidth={activeHead === idx ? 3 : isFocused ? 2 : 1.1}
                            opacity={isFocused ? 1 : 0.22}
                          />
                        );
                      })}
                      <line x1={38 + ((step - 1) / 15) * 270} y1={18} x2={38 + ((step - 1) / 15) * 270} y2={173} stroke={PALETTE.ink} strokeDasharray="3 3" strokeWidth={1.1} />
                    </svg>
                  );
                })() : (
                  <div style={{ fontSize: 12, color: PALETTE.inkMuted }}>
                    {pick(lang, 'Head distance statistics unavailable.', 'Head အကွာအဝေး စာရင်းအင်း မရရှိနိုင်ပါ။')}
                  </div>
                )}

                {/* Head selector chips */}
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, marginTop: 8 }}>
                  {Array.from({ length: headStats?.length || 6 }, (_, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`legend-chip ${activeHead === idx ? 'active' : ''}`}
                      onClick={() => setActiveHead((cur) => (cur === idx ? null : idx))}
                    >
                      <span className="legend-dot" style={{ background: HEAD_COLORS[idx % HEAD_COLORS.length] }} />
                      H{idx + 1}
                    </button>
                  ))}
                  {activeHead !== null && (
                    <button type="button" className="legend-chip" onClick={() => setActiveHead(null)}>
                      {pick(lang, 'All', 'အားလုံး')}
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      <LiveTakeaway tone={lens === 'features' ? 'terracotta' : 'blue'}>
        {lens === 'features' ? (
          pick(
            lang,
            <>
              Although the ViT reuses the same Q/K/V projections on every pass, the mean attention distance of each head varies with <code>t</code> as the token representations change. Selecting any head (H1 to H6) isolates its distance curve across passes 1 to 16.
            </>,
            <>
              ViT က pass တိုင်းမှာ Q/K/V projection အတူတူပဲ ပြန်သုံးပေမဲ့ token ကိုယ်စားပြုချက်တွေ ပြောင်းလဲလာတာနဲ့အမျှ head တစ်ခုချင်းစီရဲ့ ပျမ်းမျှ attention အကွာအဝေးက <code>t</code> အလိုက် ပြောင်းနေပါတယ်။ H1 ကနေ H6 အထိ ဘယ် head ကိုမဆို နှိပ်ပြီး pass 1 ကနေ 16 အတွင်း မျဉ်းကွေးကို သီးသန့် ကြည့်နိုင်ပါတယ်။
            </>
          )
        ) : lens === 'logit' ? (
          pick(
            lang,
            <>
              At pass <strong>t = {step}</strong>, the CNN assigns <strong>{meta.trueClass}</strong>{' '}
              <strong>{(cMeta.top3.find((x) => x.classIdx === meta.trueLabel)?.prob ?? 0) * 100 >= 1 ? `${((cMeta.top3.find((x) => x.classIdx === meta.trueLabel)?.prob ?? 0) * 100).toFixed(0)}%` : '<1%'}</strong>{' '}
              probability, while the ViT top class is <strong>{vMeta.predClass}</strong> ({(vMeta.top3[0].prob * 100).toFixed(0)}%). Green patches indicate positive pre-pooling logits for the target class.
            </>,
            <>
              Pass <strong>t = {step}</strong> မှာ CNN က <strong>{meta.trueClass}</strong> အတွက် ဖြစ်နိုင်ခြေ{' '}
              <strong>{(cMeta.top3.find((x) => x.classIdx === meta.trueLabel)?.prob ?? 0) * 100 >= 1 ? `${((cMeta.top3.find((x) => x.classIdx === meta.trueLabel)?.prob ?? 0) * 100).toFixed(0)}%` : '<1%'}</strong>{' '}
              ပေးထားပြီး၊ ViT ရဲ့ ထိပ်ဆုံးခန့်မှန်းချက်က <strong>{vMeta.predClass}</strong> ({(vMeta.top3[0].prob * 100).toFixed(0)}%) ဖြစ်ပါတယ်။ အစိမ်းရောင် patch တွေက အဖြေမှန် class အတွက် pre-pooling logit အပေါင်းတန်ဖိုး ရှိတဲ့ နေရာတွေပါ။
            </>
          )
        ) : (
          pick(
            lang,
            <>
              At patch <strong>({probe[0] + 1}, {probe[1] + 1})</strong>, the CNN aggregates features within its local receptive box (expanding with <code>t</code>), whereas the ViT links directly to distant patches along the highest-weight attention arcs.
            </>,
            <>
              Patch <strong>({probe[0] + 1}, {probe[1] + 1})</strong> မှာ CNN က <code>t</code> တိုးတာနဲ့အမျှ ကျယ်လာတဲ့ အနီးနား receptive field အတွင်းက feature တွေကို စုစည်းပြီး၊ ViT ကတော့ weight အမြင့်ဆုံး attention မျဉ်းကွေးတွေအတိုင်း ဝေးတဲ့ patch တွေဆီ တိုက်ရိုက် ချိတ်ဆက်ပါတယ်။
            </>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
