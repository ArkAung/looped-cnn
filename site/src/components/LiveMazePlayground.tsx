import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Play, Pause, RefreshCw, Sparkles, Eraser, Pencil, Flag, MapPin } from 'lucide-react';
import * as ort from 'onnxruntime-web';
import { bfsShortestPath, generateMazeJS, MazeState, mazeToTensor } from '../utils/mazeGen';
import { FigurePlate } from './Layout';

type ToolMode = 'wall' | 'erase' | 'start' | 'goal';
type VizMode = 'prob' | 'mask' | 'delta';

interface RunOutput {
  probsByStep: Float32Array[]; // each length H*W, p(path)
  deltasByStep: Float32Array[]; // each length H*W, normalized |h_t - h_{t-1}|
  residuals: number[]; // relative ||dh||/||h|| per step
  normalProbs: Float32Array; // length H*W
  inferenceMs: number;
  size: number;
}

function softmaxPathProb(logits: Float32Array, hw: number): Float32Array {
  const out = new Float32Array(hw);
  for (let i = 0; i < hw; i++) {
    const l0 = logits[i];
    const l1 = logits[hw + i];
    const m = Math.max(l0, l1);
    const e0 = Math.exp(l0 - m);
    const e1 = Math.exp(l1 - m);
    out[i] = e1 / (e0 + e1);
  }
  return out;
}

export const LiveMazePlayground: React.FC = () => {
  const [gridSize, setGridSize] = useState<number>(17);
  const [maze, setMaze] = useState<MazeState>(() => generateMazeJS(17));
  const [maxSteps, setMaxSteps] = useState<number>(40);
  const [currentStep, setCurrentStep] = useState<number>(40);
  const [tool, setTool] = useState<ToolMode>('wall');
  const [vizMode, setVizMode] = useState<VizMode>('prob');
  const [playing, setPlaying] = useState<boolean>(false);
  const [drawing, setDrawing] = useState<boolean>(false);

  const [ortStatus, setOrtStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [ortError, setOrtError] = useState<string>('');
  const [running, setRunning] = useState<boolean>(false);
  const [result, setResult] = useState<RunOutput | null>(null);

  const sessionsRef = useRef<{
    stem: ort.InferenceSession;
    step: ort.InferenceSession;
    head: ort.InferenceSession;
    normal: ort.InferenceSession;
  } | null>(null);

  const loopedCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const normalCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Load ONNX models from site/public/data/onnx/ using self-hosted WASM runtime
  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        setOrtStatus('loading');
        const base = import.meta.env.BASE_URL;
        ort.env.wasm.wasmPaths = `${base}ort/`;
        ort.env.wasm.numThreads = 1;
        const opts: ort.InferenceSession.SessionOptions = { executionProviders: ['wasm'] };
        const [stem, step, head, normal] = await Promise.all([
          ort.InferenceSession.create(`${base}data/onnx/maze_looped_stem.onnx`, opts),
          ort.InferenceSession.create(`${base}data/onnx/maze_looped_step.onnx`, opts),
          ort.InferenceSession.create(`${base}data/onnx/maze_looped_head.onnx`, opts),
          ort.InferenceSession.create(`${base}data/onnx/maze_normal.onnx`, opts),
        ]);
        if (!cancelled) {
          sessionsRef.current = { stem, step, head, normal };
          setOrtStatus('ready');
        }
      } catch (err) {
        if (!cancelled) {
          setOrtError(err instanceof Error ? err.message : String(err));
          setOrtStatus('error');
        }
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, []);

  const runInference = useCallback(
    async (targetMaze: MazeState, stepsToRun: number, autoAnimate = false) => {
      const sess = sessionsRef.current;
      if (!sess) return;
      setRunning(true);
      setPlaying(false);
      try {
        const t0 = performance.now();
        const sz = targetMaze.size;
        const hw = sz * sz;
        const xData = mazeToTensor(targetMaze);
        const xTensor = new ort.Tensor('float32', xData, [1, 3, sz, sz]);

        // 1. Run Normal Deep CNN baseline once
        const normOut = await sess.normal.run({ x: xTensor });
        const normLogits = normOut.logits.data as Float32Array;
        const normalProbs = softmaxPathProb(normLogits, hw);

        // 2. Run Looped Recall CNN step-by-step
        const stemOut = await sess.stem.run({ x: xTensor });
        let hTensor = stemOut.h as ort.Tensor;
        const probsByStep: Float32Array[] = [];
        const deltasByStep: Float32Array[] = [];
        const residuals: number[] = [];

        for (let t = 0; t < stepsToRun; t++) {
          const prevData = hTensor.data as Float32Array;
          const stepOut = await sess.step.run({ h: hTensor, x: xTensor });
          const nextTensor = stepOut.h_next as ort.Tensor;
          const nextData = nextTensor.data as Float32Array;

          const channels = Math.round(nextData.length / hw);
          const cellDelta = new Float32Array(hw);
          let diffSq = 0;
          let normSq = 0;
          let maxDelta = 1e-6;
          for (let i = 0; i < hw; i++) {
            let dSq = 0;
            for (let c = 0; c < channels; c++) {
              const idx = c * hw + i;
              const d = nextData[idx] - prevData[idx];
              dSq += d * d;
              normSq += nextData[idx] * nextData[idx];
            }
            diffSq += dSq;
            const dMag = Math.sqrt(dSq);
            cellDelta[i] = dMag;
            if (dMag > maxDelta) maxDelta = dMag;
          }
          for (let i = 0; i < hw; i++) {
            cellDelta[i] /= maxDelta;
          }
          residuals.push(Math.sqrt(diffSq) / Math.max(Math.sqrt(normSq), 1e-6));
          deltasByStep.push(cellDelta);

          const headOut = await sess.head.run({ h: nextTensor });
          const logitsData = headOut.logits.data as Float32Array;
          probsByStep.push(softmaxPathProb(logitsData, hw));
          hTensor = nextTensor;
        }

        const elapsed = performance.now() - t0;
        setResult({
          probsByStep,
          deltasByStep,
          residuals,
          normalProbs,
          inferenceMs: elapsed,
          size: sz,
        });
        if (autoAnimate) {
          setCurrentStep(1);
          setPlaying(true);
        } else {
          setCurrentStep(stepsToRun);
        }
      } catch (err) {
        setOrtError(err instanceof Error ? err.message : String(err));
      } finally {
        setRunning(false);
      }
    },
    []
  );

  // Auto-run once when ONNX sessions finish loading
  useEffect(() => {
    if (ortStatus === 'ready' && !result) {
      runInference(maze, maxSteps, false);
    }
  }, [ortStatus, result, maze, maxSteps, runInference]);

  // Playback timer
  useEffect(() => {
    if (!playing || !result) return;
    const id = window.setInterval(() => {
      setCurrentStep((s) => {
        if (s >= result.probsByStep.length) {
          setPlaying(false);
          return s;
        }
        return s + 1;
      });
    }, 95);
    return () => window.clearInterval(id);
  }, [playing, result]);

  // Draw canvases
  const paintCanvas = useCallback(
    (
      canvas: HTMLCanvasElement | null,
      values: Float32Array | null,
      isDelta: boolean,
      accentRGB: [number, number, number]
    ) => {
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const sz = maze.size;
      const px = canvas.width;
      const cell = px / sz;

      ctx.clearRect(0, 0, px, px);
      for (let r = 0; r < sz; r++) {
        for (let c = 0; c < sz; c++) {
          const i = r * sz + c;
          const isOpen = maze.open[i] === 1;
          const isStart = maze.start[0] === r && maze.start[1] === c;
          const isGoal = maze.goal[0] === r && maze.goal[1] === c;

          if (!isOpen) {
            ctx.fillStyle = '#25272b';
          } else if (values && result?.size === sz) {
            const v = values[i];
            if (isDelta) {
              const rr = Math.round(252 - v * 62);
              const gg = Math.round(248 - v * 170);
              const bb = Math.round(240 - v * 205);
              ctx.fillStyle = `rgb(${rr}, ${gg}, ${bb})`;
            } else if (vizMode === 'mask') {
              ctx.fillStyle =
                v >= 0.5 ? `rgb(${accentRGB[0]}, ${accentRGB[1]}, ${accentRGB[2]})` : '#ffffff';
            } else {
              const a = Math.min(1, Math.max(0, v));
              ctx.fillStyle =
                a > 0.04
                  ? `rgba(${accentRGB[0]}, ${accentRGB[1]}, ${accentRGB[2]}, ${a.toFixed(3)})`
                  : '#ffffff';
            }
          } else {
            ctx.fillStyle = '#ffffff';
          }

          ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));

          // Ground truth subtle center dot on open corridors for easy visual verification
          if (isOpen && maze.solution[i] === 1 && !isStart && !isGoal) {
            ctx.fillStyle = 'rgba(20, 20, 18, 0.22)';
            ctx.beginPath();
            ctx.arc((c + 0.5) * cell, (r + 0.5) * cell, Math.max(1.4, cell * 0.12), 0, Math.PI * 2);
            ctx.fill();
          }

          if (isStart) {
            ctx.fillStyle = '#197a6e';
            ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
          } else if (isGoal) {
            ctx.fillStyle = '#d9381e';
            ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
          }
        }
      }
    },
    [maze, result, vizMode]
  );

  useEffect(() => {
    const idx = Math.max(0, Math.min(currentStep - 1, (result?.probsByStep.length ?? 1) - 1));
    const loopVals =
      result && result.size === maze.size
        ? vizMode === 'delta'
          ? result.deltasByStep[idx]
          : result.probsByStep[idx]
        : null;
    paintCanvas(loopedCanvasRef.current, loopVals, vizMode === 'delta', [29, 95, 167]);
    paintCanvas(
      normalCanvasRef.current,
      result && result.size === maze.size ? result.normalProbs : null,
      false,
      [82, 88, 102]
    );
  }, [maze, result, currentStep, vizMode, paintCanvas]);

  const applyEdit = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = loopedCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const c = Math.floor((x / rect.width) * maze.size);
    const r = Math.floor((y / rect.height) * maze.size);
    if (r < 0 || r >= maze.size || c < 0 || c >= maze.size) return;

    const i = r * maze.size + c;
    const nextOpen = new Uint8Array(maze.open);
    let nextStart: [number, number] = [...maze.start];
    let nextGoal: [number, number] = [...maze.goal];

    if (tool === 'wall') {
      if ((r === maze.start[0] && c === maze.start[1]) || (r === maze.goal[0] && c === maze.goal[1])) return;
      nextOpen[i] = 0;
    } else if (tool === 'erase') {
      nextOpen[i] = 1;
    } else if (tool === 'start') {
      nextOpen[i] = 1;
      nextStart = [r, c];
    } else if (tool === 'goal') {
      nextOpen[i] = 1;
      nextGoal = [r, c];
    }

    const bfs = bfsShortestPath(maze.size, nextOpen, nextStart, nextGoal);
    setMaze({
      size: maze.size,
      open: nextOpen,
      start: nextStart,
      goal: nextGoal,
      solution: bfs.pathMask,
      pathLen: bfs.pathLen,
    });
  };

  const handleNewMaze = (sz: number) => {
    const m = generateMazeJS(sz);
    setGridSize(sz);
    setMaze(m);
    if (ortStatus === 'ready') {
      runInference(m, maxSteps, true);
    }
  };

  // Compute live exact-match check for current step vs ground truth
  const stepIdx = Math.max(0, Math.min(currentStep - 1, (result?.probsByStep.length ?? 1) - 1));
  const checkExact = (probs: Float32Array | null): boolean | null => {
    if (!probs || !result || result.size !== maze.size || maze.pathLen === 0) return null;
    for (let i = 0; i < maze.size * maze.size; i++) {
      const pred = maze.open[i] === 1 && probs[i] >= 0.5 ? 1 : 0;
      if (pred !== maze.solution[i]) return false;
    }
    return true;
  };
  const loopExact = result ? checkExact(result.probsByStep[stepIdx]) : null;
  const normExact = result ? checkExact(result.normalProbs) : null;

  return (
    <FigurePlate
      id="fig-live-maze"
      label="Figure 7 · Live In-Browser ONNX"
      title="Interactive Maze Playground: Real Trained Weights Running in Your Browser"
      controls={
        <>
          <div className="seg-group">
            {[9, 13, 17, 21, 25].map((sz) => (
              <button
                key={sz}
                type="button"
                className={`seg-btn ${gridSize === sz ? 'active' : ''}`}
                onClick={() => handleNewMaze(sz)}
              >
                {sz}×{sz}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="chip-btn"
            onClick={() => handleNewMaze(gridSize)}
          >
            <RefreshCw size={13} /> New Maze
          </button>
          <button
            type="button"
            className="chip-btn primary"
            disabled={ortStatus !== 'ready' || running}
            onClick={() => runInference(maze, maxSteps, true)}
          >
            <Sparkles size={13} /> {running ? 'Running...' : 'Solve Live'}
          </button>
        </>
      }
      caption={
        <>
          <strong>Real neural network inference via <code>onnxruntime-web</code> (WASM).</strong>{' '}
          Draw or erase walls on the left maze, move <span style={{ color: '#197a6e', fontWeight: 600 }}>Start</span> or{' '}
          <span style={{ color: '#d9381e', fontWeight: 600 }}>Goal</span>, and click <strong>Solve Live</strong>.
          Faint dots mark the true BFS shortest path. Switch to <strong>Latent Delta</strong> to watch
          the wave of state updates <code>‖h_t − h_{'{t−1}'}‖</code> travel down corridors in real time!
          {result && (
            <>
              {' '}({maxSteps} loop steps executed in <strong>{result.inferenceMs.toFixed(0)} ms</strong> on your device.)
            </>
          )}
        </>
      }
    >
      {ortStatus === 'error' && (
        <div style={{ padding: 12, marginBottom: 12, borderRadius: 6, background: '#fef3f2', border: '1px solid #fecdca', color: '#b42318', fontSize: 12.5 }}>
          ONNX Runtime failed to load: <code>{ortError}</code>. You can still inspect the precomputed rollouts in Figure 6 above.
        </div>
      )}

      {/* Editing & visualization toolbar */}
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 16, paddingBottom: 12, borderBottom: '1px solid var(--border)' }}>
        <div className="ctrl-row">
          <span style={{ fontSize: 11, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--ink-muted)' }}>
            Draw Tool:
          </span>
          <div className="seg-group">
            <button type="button" className={`seg-btn ${tool === 'wall' ? 'active' : ''}`} onClick={() => setTool('wall')}>
              <Pencil size={11} style={{ marginRight: 4, verticalAlign: -1 }} /> Wall
            </button>
            <button type="button" className={`seg-btn ${tool === 'erase' ? 'active' : ''}`} onClick={() => setTool('erase')}>
              <Eraser size={11} style={{ marginRight: 4, verticalAlign: -1 }} /> Open
            </button>
            <button type="button" className={`seg-btn ${tool === 'start' ? 'active' : ''}`} onClick={() => setTool('start')}>
              <MapPin size={11} style={{ marginRight: 4, verticalAlign: -1 }} /> Start
            </button>
            <button type="button" className={`seg-btn ${tool === 'goal' ? 'active' : ''}`} onClick={() => setTool('goal')}>
              <Flag size={11} style={{ marginRight: 4, verticalAlign: -1 }} /> Goal
            </button>
          </div>
        </div>

        <div className="ctrl-row">
          <span style={{ fontSize: 11, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--ink-muted)' }}>
            Overlay:
          </span>
          <div className="seg-group">
            <button type="button" className={`seg-btn ${vizMode === 'prob' ? 'active' : ''}`} onClick={() => setVizMode('prob')}>
              Path Prob
            </button>
            <button type="button" className={`seg-btn ${vizMode === 'mask' ? 'active' : ''}`} onClick={() => setVizMode('mask')}>
              Thresholded
            </button>
            <button type="button" className={`seg-btn ${vizMode === 'delta' ? 'active' : ''}`} onClick={() => setVizMode('delta')}>
              Latent Delta
            </button>
          </div>
        </div>
      </div>

      {/* Side-by-side live canvases */}
      <div className="grid-2" style={{ alignItems: 'start' }}>
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
            <strong style={{ fontSize: 13, color: '#1d5fa7' }}>
              Looped Recall CNN (t = {currentStep} / {result?.probsByStep.length ?? maxSteps})
            </strong>
            {loopExact !== null && (
              <span style={{ fontSize: 11, fontWeight: 600, padding: '2px 8px', borderRadius: 999, background: loopExact ? 'rgba(25,122,110,0.12)' : 'rgba(82,88,102,0.1)', color: loopExact ? '#197a6e' : '#525866' }}>
                {loopExact ? 'Exact Match ✓' : maze.pathLen === 0 ? 'Unsolvable' : 'Refining / Partial'}
              </span>
            )}
          </div>
          <canvas
            ref={loopedCanvasRef}
            width={420}
            height={420}
            style={{
              width: '100%',
              maxWidth: 420,
              aspectRatio: '1 / 1',
              borderRadius: 6,
              border: '1.5px solid #1d5fa7',
              cursor: 'crosshair',
              touchAction: 'none',
              display: 'block',
            }}
            onPointerDown={(e) => {
              setDrawing(true);
              applyEdit(e);
            }}
            onPointerMove={(e) => {
              if (drawing) applyEdit(e);
            }}
            onPointerUp={() => setDrawing(false)}
            onPointerLeave={() => setDrawing(false)}
          />
        </div>

        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
            <strong style={{ fontSize: 13, color: '#525866' }}>
              Deep Normal CNN (Fixed depth)
            </strong>
            {normExact !== null && (
              <span style={{ fontSize: 11, fontWeight: 600, padding: '2px 8px', borderRadius: 999, background: normExact ? 'rgba(25,122,110,0.12)' : 'rgba(180,35,24,0.1)', color: normExact ? '#197a6e' : '#b42318' }}>
                {normExact ? 'Exact Match ✓' : maze.pathLen === 0 ? 'Unsolvable' : 'Missed Cells'}
              </span>
            )}
          </div>
          <canvas
            ref={normalCanvasRef}
            width={420}
            height={420}
            style={{
              width: '100%',
              maxWidth: 420,
              aspectRatio: '1 / 1',
              borderRadius: 6,
              border: '1px solid var(--border-strong)',
              display: 'block',
            }}
          />
        </div>
      </div>

      {/* Step scrubber + budget + residual sparkline */}
      <div
        style={{
          marginTop: 16,
          padding: 12,
          borderRadius: 6,
          background: '#faf9f6',
          border: '1px solid var(--border)',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 14,
        }}
      >
        <div className="ctrl-row" style={{ flex: '1 1 320px' }}>
          <button
            type="button"
            className="chip-btn"
            disabled={!result}
            onClick={() => {
              if (!result) return;
              if (currentStep >= result.probsByStep.length) setCurrentStep(1);
              setPlaying((p) => !p);
            }}
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
            {playing ? 'Pause' : 'Replay'}
          </button>
          <label className="slider-wrap" style={{ flex: 1 }}>
            <span>Step <strong>t={currentStep}</strong></span>
            <input
              type="range"
              min={1}
              max={result?.probsByStep.length ?? maxSteps}
              value={currentStep}
              style={{ flex: 1, minWidth: 120 }}
              onChange={(e) => {
                setPlaying(false);
                setCurrentStep(Number(e.target.value));
              }}
            />
          </label>
          <label className="slider-wrap">
            <span>Max T</span>
            <select
              value={maxSteps}
              onChange={(e) => {
                const v = Number(e.target.value);
                setMaxSteps(v);
                if (ortStatus === 'ready') runInference(maze, v, false);
              }}
              style={{ fontFamily: 'var(--font-mono)', fontSize: 12, padding: '3px 6px', borderRadius: 4, border: '1px solid var(--border)' }}
            >
              {[16, 24, 32, 40, 56, 72].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        </div>

        {/* Live fixed-point residual sparkline */}
        {result && result.residuals.length > 1 && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div style={{ fontSize: 10.5, color: 'var(--ink-muted)', lineHeight: 1.25 }}>
              <div>State Delta</div>
              <div style={{ fontFamily: 'var(--font-mono)', color: 'var(--c-looped)', fontWeight: 600 }}>
                {result.residuals[stepIdx].toFixed(3)}
              </div>
            </div>
            <svg width={130} height={36} style={{ background: '#fff', border: '1px solid var(--border)', borderRadius: 4 }}>
              {(() => {
                const maxR = Math.max(0.05, ...result.residuals);
                const pts = result.residuals
                  .map((r, i) => {
                    const x = 4 + (i / (result.residuals.length - 1)) * 122;
                    const y = 32 - (r / maxR) * 26;
                    return `${i === 0 ? 'M' : 'L'} ${x} ${y}`;
                  })
                  .join(' ');
                const cx = 4 + (stepIdx / (result.residuals.length - 1)) * 122;
                const cy = 32 - (result.residuals[stepIdx] / maxR) * 26;
                return (
                  <>
                    <path d={pts} fill="none" stroke="#1d5fa7" strokeWidth={1.6} />
                    <circle cx={cx} cy={cy} r={3} fill="#c24d2c" />
                  </>
                );
              })()}
            </svg>
          </div>
        )}
      </div>
    </FigurePlate>
  );
};
