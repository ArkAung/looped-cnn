import React, { useEffect, useState } from 'react';
import { Play, Pause } from 'lucide-react';
import { Act1SamplesData } from '../types/data';
import { FigurePlate } from './Layout';

function heatColor(v: number): string {
  // Warm editorial Viridis-inspired ramp for activation energy overlays
  const c = Math.max(0, Math.min(1, v));
  const r = Math.round(30 + c * 220);
  const g = Math.round(58 + Math.sin(c * Math.PI) * 145 - c * 25);
  const b = Math.round(145 - c * 115);
  const a = 0.08 + c * 0.62;
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(2)})`;
}

export const Act1StepScrubber: React.FC<{ data: Act1SamplesData | null }> = ({ data }) => {
  const [sampleIdx, setSampleIdx] = useState(0);
  const [step, setStep] = useState(8);
  const [showOverlay, setShowOverlay] = useState(true);
  const [playing, setPlaying] = useState(false);

  const cnnModel = data?.models['iso_cnn_looped_1x8'];
  const vitModel = data?.models['vit_looped'];
  const maxStep = Math.max(cnnModel?.steps ?? 8, vitModel?.steps ?? 8);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((s) => (s >= maxStep ? 1 : s + 1));
    }, 520);
    return () => window.clearInterval(id);
  }, [playing, maxStep]);

  if (!data || !data.samples.length) return null;

  const sample = data.samples[Math.min(sampleIdx, data.samples.length - 1)];
  const baseUrl = import.meta.env.BASE_URL;
  const imgUrl = `${baseUrl}${sample.imageUrl}`;

  const renderPanel = (title: string, modelId: string, accent: string) => {
    const mData = data.models[modelId];
    if (!mData) return null;
    const traj = mData.samples[sampleIdx];
    const entry = traj[Math.min(step - 1, traj.length - 1)];
    const correct = entry.predIdx === sample.trueLabel;
    const emap = entry.energyMap;
    const gridN = emap.length;

    return (
      <div
        style={{
          border: '1px solid var(--border)',
          borderRadius: 6,
          padding: 14,
          background: '#fcfcfa',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
          <strong style={{ fontSize: 13.5, color: accent }}>{title}</strong>
          <span
            style={{
              fontSize: 10.5,
              fontWeight: 600,
              padding: '2px 8px',
              borderRadius: 999,
              background: correct ? 'rgba(25, 122, 110, 0.12)' : 'rgba(180, 35, 24, 0.1)',
              color: correct ? '#197a6e' : '#b42318',
            }}
          >
            t={entry.step}: {entry.predClass} ({(entry.predProb * 100).toFixed(0)}%)
          </span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '148px 1fr', gap: 14, alignItems: 'start' }}>
          <div
            style={{
              position: 'relative',
              width: 148,
              height: 148,
              borderRadius: 5,
              overflow: 'hidden',
              border: '1px solid var(--border)',
              background: '#111',
            }}
          >
            <img
              src={imgUrl}
              alt={sample.trueClass}
              style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
            />
            {showOverlay && (
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  display: 'grid',
                  gridTemplateColumns: `repeat(${gridN}, 1fr)`,
                  gridTemplateRows: `repeat(${gridN}, 1fr)`,
                  pointerEvents: 'none',
                }}
              >
                {emap.flatMap((row, r) =>
                  row.map((val, c) => (
                    <div key={`${r}-${c}`} style={{ background: heatColor(val) }} />
                  ))
                )}
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
            <div style={{ fontSize: 10.5, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--ink-muted)' }}>
              Top-5 Probabilities at t = {entry.step}
            </div>
            {entry.top5.map((p) => {
              const isTrue = p.classIdx === sample.trueLabel;
              return (
                <div key={p.classIdx} style={{ fontSize: 11.5 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }}>
                    <span style={{ fontWeight: isTrue ? 700 : 400, color: isTrue ? '#197a6e' : 'var(--ink)' }}>
                      {p.className} {isTrue ? '✓' : ''}
                    </span>
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--ink-muted)' }}>
                      {(p.prob * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div style={{ height: 5, background: '#eae8e1', borderRadius: 3, overflow: 'hidden' }}>
                    <div
                      style={{
                        height: '100%',
                        width: `${Math.max(1.5, p.prob * 100)}%`,
                        background: isTrue ? '#197a6e' : accent,
                        transition: 'width 0.25s ease',
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    );
  };

  return (
    <FigurePlate
      id="fig-act1-scrubber"
      label="Figure 3"
      title="Anytime Vision: Watching Predictions & Attention Maps Evolve Over Loop Steps"
      controls={
        <>
          <button
            type="button"
            className="chip-btn primary"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <label className="slider-wrap">
            <span>
              Step <strong>t = {step}</strong> / {maxStep}
            </span>
            <input
              type="range"
              min={1}
              max={maxStep}
              value={step}
              onChange={(e) => {
                setPlaying(false);
                setStep(Number(e.target.value));
              }}
            />
          </label>
          <button
            type="button"
            className={`chip-btn ${showOverlay ? 'active' : ''}`}
            onClick={() => setShowOverlay((v) => !v)}
          >
            Energy Map: {showOverlay ? 'ON' : 'OFF'}
          </button>
        </>
      }
      caption={
        <>
          <strong>True label: {sample.trueClass}.</strong> Move the slider across loop steps to see
          how the predicted class probabilities change when the shared block runs more times,
          including past the training length of <code>T = 8</code>. The colored overlay shows the
          spatial activation magnitude <code>‖hₜ[y, x]‖₂</code> (how strongly each region of the
          16×16 feature grid responds) for the local <strong>Looped CNN</strong> beside the global{' '}
          <strong>Looped ViT</strong>.
        </>
      }
    >
      {/* Thumbnail selector strip */}
      <div
        style={{
          display: 'flex',
          gap: 8,
          overflowX: 'auto',
          paddingBottom: 12,
          marginBottom: 14,
          borderBottom: '1px solid var(--border)',
        }}
      >
        {data.samples.map((s, idx) => (
          <button
            key={s.id}
            type="button"
            onClick={() => setSampleIdx(idx)}
            style={{
              flex: '0 0 auto',
              padding: 2,
              borderRadius: 6,
              border: idx === sampleIdx ? '2px solid var(--c-looped)' : '1px solid var(--border)',
              background: '#fff',
              cursor: 'pointer',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: 3,
            }}
          >
            <img
              src={`${baseUrl}${s.imageUrl}`}
              alt={s.trueClass}
              style={{ width: 52, height: 52, objectFit: 'cover', borderRadius: 4, display: 'block' }}
            />
            <span style={{ fontSize: 9.5, color: 'var(--ink-secondary)', maxWidth: 58, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {s.trueClass}
            </span>
          </button>
        ))}
      </div>

      <div className="grid-2">
        {renderPanel('Looped CNN (1×8)', 'iso_cnn_looped_1x8', '#1d5fa7')}
        {renderPanel('Looped ViT (1×8)', 'vit_looped', '#c24d2c')}
      </div>
    </FigurePlate>
  );
};
