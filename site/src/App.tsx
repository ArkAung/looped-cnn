import React, { useEffect, useState } from 'react';
import { ExternalLink, Github } from 'lucide-react';
import {
  Act1AblationsData,
  Act1BenchmarksData,
  Act1CompareData,
  Act1InternalsData,
  Act2MazesData,
  MetaData,
} from './types/data';
import { ExplainerProvider, useExplainer } from './context/ExplainerContext';
import {
  GlossaryDrawer,
  MathDrawerPanel,
  NavItem,
  PredictGate,
  Term,
  TopNavBar,
} from './components/EditorialChrome';
import { Tex } from './components/Math';
import { HeroRealFlipCanvas } from './components/HeroRealFlipCanvas';
import { ReceptiveFieldRace } from './components/ReceptiveFieldRace';
import { ConvolutionLoupeLab } from './components/ConvolutionLoupeLab';
import { SplitVisionMicroscope } from './components/SplitVisionMicroscope';
import { LiveVisionSurgeryLab } from './components/LiveVisionSurgeryLab';
import { ExtrapolationForensicsLab } from './components/ExtrapolationForensicsLab';
import { ElasticFrontierAndAblations } from './components/ElasticFrontierAndAblations';
import { LiveMazeSurgeryLab } from './components/LiveMazeSurgeryLab';

const NAV_ITEMS: NavItem[] = [
  { id: 'sec-intro', short: '01', label: 'Receptive Field Race' },
  { id: 'sec-anatomy', short: '02', label: 'Kernels & Recall Loupe' },
  { id: 'sec-microscope', short: '03', label: 'CNN vs. ViT Microscope' },
  { id: 'sec-surgery', short: '04', label: 'Live ONNX Surgery' },
  { id: 'sec-extrapolation', short: '05', label: 'Extrapolation Forensics' },
  { id: 'sec-frontier', short: '06', label: 'Frontier & Ablations' },
  { id: 'sec-mazes', short: '07', label: '2D Maze Case Study' },
  { id: 'sec-guide', short: '08', label: 'When to Loop' },
];

const REPO_URL = 'https://github.com/ArkAung/looped-cnn';
const COLAB_BASE = 'https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks';

function ExplainerApp() {
  const { setActiveSection } = useExplainer();
  const [meta, setMeta] = useState<MetaData | null>(null);
  const [act1, setAct1] = useState<Act1BenchmarksData | null>(null);
  const [internals, setInternals] = useState<Act1InternalsData | null>(null);
  const [compare, setCompare] = useState<Act1CompareData | null>(null);
  const [ablations, setAblations] = useState<Act1AblationsData | null>(null);
  const [act2, setAct2] = useState<Act2MazesData | null>(null);

  useEffect(() => {
    const base = `${import.meta.env.BASE_URL}data/`;
    const loadJson = async <T,>(name: string, setter: (v: T) => void) => {
      try {
        const res = await fetch(`${base}${name}`, { cache: 'no-cache' });
        if (res.ok) setter(await res.json());
      } catch {
        // Optional upgraded artifacts activate automatically once present.
      }
    };
    loadJson<MetaData>('meta.json', setMeta);
    loadJson<Act1BenchmarksData>('act1_benchmarks.json', setAct1);
    loadJson<Act1InternalsData>('act1_internals.json', setInternals);
    loadJson<Act1CompareData>('act1_compare.json', setCompare);
    loadJson<Act1AblationsData>('act1_ablations.json', setAblations);
    loadJson<Act2MazesData>('act2_mazes.json', setAct2);
  }, []);

  useEffect(() => {
    const onScroll = () => {
      const threshold = 140;
      let current = NAV_ITEMS[0].id;
      for (const item of NAV_ITEMS) {
        const el = document.getElementById(item.id);
        if (el && el.getBoundingClientRect().top <= threshold) current = item.id;
      }
      setActiveSection(current);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, [setActiveSection]);

  const cnnSweep = internals?.loopingMore['iso_cnn_looped_1x8'];
  const vitSweep = internals?.loopingMore['vit_looped'];
  const mShallow = act1?.models.find((m) => m.id === 'iso_cnn_shallow');
  const mDeep = act1?.models.find((m) => m.id === 'iso_cnn_deep');
  const mLoop = act1?.models.find((m) => m.id === 'iso_cnn_looped_1x8');
  const mVitDeep = act1?.models.find((m) => m.id === 'vit_deep');
  const mVitLoop = act1?.models.find((m) => m.id === 'vit_looped');
  const mazeNorm = act2?.models.find((m) => m.id === 'maze_cnn_normal');
  const mazeLoop = act2?.models.find((m) => m.id === 'maze_cnn_looped');
  const mazeVit = act2?.models.find((m) => m.id === 'maze_vit_looped');

  return (
    <div id="top">
      <TopNavBar items={NAV_ITEMS} />
      <GlossaryDrawer />
      <MathDrawerPanel />

      {/* Monograph Masthead with Real Split-Curtain Flip Photo */}
      <header className="article-header">
        <div className="header-inner">
          <div className="masthead-grid">
            <div>
              <div className="eyebrow">Interactive Visual Field Guide · Looped Vision</div>
              <h1 className="article-title">
                Depth Through Time: Inside Looped Vision Models
              </h1>
              <p className="article-subtitle">
                Drag the curtain on the right to see one shared Vision Transformer block revise a
                wrong guess at pass 1 into the right answer at pass 8. Every lab below opens up the
                actual learned weights, receptive waves, attention arcs, and failure modes of{' '}
                <strong>looped CNNs</strong> and <strong>looped ViTs</strong> on real photographs.
              </p>
              <div className="byline-bar">
                <div>
                  <div className="byline-label">Code &amp; Telemetry</div>
                  <div className="byline-value">
                    <a href={REPO_URL} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                      <Github size={13} /> ArkAung/looped-cnn
                    </a>
                  </div>
                </div>
                <div>
                  <div className="byline-label">Reproduce</div>
                  <div className="colab-pills">
                    <a className="pill-link" href={`${COLAB_BASE}/01_act1_imagenette.ipynb`} target="_blank" rel="noreferrer">
                      Act 1 <ExternalLink size={10} />
                    </a>
                    <a className="pill-link" href={`${COLAB_BASE}/03_ablations_and_dynamics.ipynb`} target="_blank" rel="noreferrer">
                      Ablations <ExternalLink size={10} />
                    </a>
                    <a className="pill-link" href={`${COLAB_BASE}/02_act2_maze_reasoning.ipynb`} target="_blank" rel="noreferrer">
                      Mazes <ExternalLink size={10} />
                    </a>
                  </div>
                </div>
                <div>
                  <div className="byline-label">Hardware</div>
                  <div className="byline-value">{meta?.act1Hardware ?? 'Tesla T4'} · Real Weights</div>
                </div>
              </div>
            </div>
            <HeroRealFlipCanvas data={internals} />
          </div>
        </div>
      </header>

      <main className="page-shell">
        <div className="article-body">
          {/* 01 · Receptive Field Race */}
          <section className="prose">
            <h2 id="sec-intro" className="first-section">
              <span className="section-index">01 · Spatial Mechanics</span>
              <br />
              How does one shared block see across an entire photograph?
            </h2>
            <p>
              A standard deep network stacks <Tex tex="L" /> distinct layers with separate weights.
              A <Term id="looped-architecture">looped architecture</Term> trains one reusable block{' '}
              <Tex tex="f_\theta" /> and feeds its output back into itself <Tex tex="T" /> times,
              always anchored by the entry <Term id="stem">stem</Term> features <Tex tex="x_0" />.
            </p>
            <p>
              To loop cleanly, a block must return the same tensor shape it receives. Vision
              Transformers are naturally <Term id="isotropic">isotropic</Term>, while classical CNNs
              shrink spatially across stages. Below you can race all three families side by side on
              your chosen photograph: drop a cue on one part of the object, drag the target ring to
              another, and watch which step <Tex tex="t^*" /> first lets the two pixels talk.
            </p>
          </section>

          <ReceptiveFieldRace internals={internals} benchmarks={act1} />

          {/* 02 · Live 5x5 Convolution & Recall Loupe */}
          <section className="prose">
            <h2 id="sec-anatomy">
              <span className="section-index terracotta">02 · Kernels &amp; Recall</span>
              <br />
              What does one recycled 5×5 filter actually do to a photo?
            </h2>
            <p>
              In an 8-layer CNN, early layers learn crisp edge detectors and late layers combine
              those edges into object parts. Inside a looped <Term id="convnext">ConvNeXt block</Term>,
              the exact same <Term id="depthwise-conv">depthwise convolution</Term> kernels run on
              every single pass. To keep repeated edits from erasing the original photograph, the
              block uses <Term id="input-injection">input recall</Term> and a small{' '}
              <Term id="layerscale">LayerScale</Term> multiplier <Tex tex="\gamma" />.
            </p>
            <p>
              Inspect those real weights directly below. Drag the 5×5 loupe across the image, edit
              any weight vertically to perturb the kernel in real time, and pull the{' '}
              <strong>Recall α</strong> valve down toward zero to see what happens when a looped
              filter stops looking back at <Tex tex="x_0" />.
            </p>
          </section>

          <ConvolutionLoupeLab internals={internals} compare={compare} />

          {/* 03 · Side-by-Side Microscope */}
          <section className="prose">
            <h2 id="sec-microscope">
              <span className="section-index terracotta">03 · Inside One Forward Pass</span>
              <br />
              How do looped CNNs and ViTs change their minds?
            </h2>
            <p>
              Move your cursor across either photograph below to inspect both trained models at the
              exact same step. On the looped ViT, curved arcs show where the hovered patch pulls
              information via <Term id="self-attention">self-attention</Term> (or multi-hop{' '}
              <Term id="attention-rollout">attention rollout</Term>). On the looped CNN, the box
              tracks its local neighborhood alongside the live step-change sparkline. Switch to{' '}
              <Term id="spatial-logit-lens">Spatial Logit Lens</Term> to see which individual
              patches already vote for the true class before pooling.
            </p>
          </section>

          <SplitVisionMicroscope data={internals} />

          {/* 04 · Live In-Browser ONNX Causal Surgery */}
          <section className="prose">
            <h2 id="sec-surgery">
              <span className="section-index viridian">04 · Live Causal Interventions</span>
              <br />
              What happens if you occlude the photo or cut the recall wire mid-loop?
            </h2>
            <p>
              Static heatmaps can show correlation without proving cause. Below, both trained looped
              models run live inside your browser via WebAssembly (<code>cnn_stem/step/head.onnx</code>{' '}
              and <code>vit_stem/step/head.onnx</code>). Paint a gray cutout or Gaussian static over
              the subject, cut the <Tex tex="x_0" /> recall signal after step 1 or step 4, or turn{' '}
              <Tex tex="\gamma" /> up and down to test how each architecture reacts in real time.
            </p>
          </section>

          <LiveVisionSurgeryLab data={internals} />

          {/* 05 · Extrapolation Forensics & Fixed-Point Illusion */}
          <section className="prose">
            <h2 id="sec-extrapolation">
              <span className="section-index ochre">05 · Extrapolation &amp; Geometry</span>
              <br />
              What happens when you keep looping past training depth?
            </h2>
            <p>
              Both models trained strictly to <Tex tex="T_{\text{train}} = 8" /> iterations. Because
              the weights do not depend on the step number, we can keep running the exact same block
              to <Tex tex="t = 24" />. Before looking at the result, make a quick guess below, then
              sketch your own prediction directly inside the amber zone of Lab 5.
            </p>
          </section>

          <PredictGate
            prompt="When you run the trained T=8 looped ViT and CNN out to t=24 on Imagenette, what happens to validation accuracy?"
            options={[
              {
                id: 'climb',
                label: 'Keeps climbing past T=8',
                feedback:
                  'That happens on algorithmic puzzles like mazes when trained with detached random warm-up, not here. On Imagenette, unnormalized states drift linearly past step 8.',
              },
              {
                id: 'plateau',
                label: 'Settles on a flat plateau',
                feedback:
                  'The relative residual chart looks like a plateau because ‖Δh‖/‖h‖ drops as 1/t, yet accuracy actually falls by more than 12 percentage points.',
              },
              {
                id: 'crash',
                label: 'Drops steeply below T=8',
                isRight: true,
                feedback:
                  'Correct. Linear growth in ‖hₜ‖₂ drowns out the fixed-norm x₀ recall branch, pulling both models down more than 12 points by t = 24.',
              },
            ]}
          />

          <ExtrapolationForensicsLab internals={internals} benchmarks={act1} compare={compare} />

          {cnnSweep && vitSweep && (
            <div className="stat-strip">
              <div className="stat-cell">
                <div className="stat-k">CNN (t=1 → 8 → 24)</div>
                <div className="stat-v">
                  {(cnnSweep.accuracy[0] * 100).toFixed(1)} → {(cnnSweep.accuracy[7] * 100).toFixed(1)} → {(cnnSweep.accuracy[cnnSweep.accuracy.length - 1] * 100).toFixed(1)}%
                </div>
                <div className="stat-sub">
                  1→8: +{cnnSweep.transitions_1_to_8?.wrongToRight ?? 0} / −{cnnSweep.transitions_1_to_8?.rightToWrong ?? 0}
                </div>
              </div>
              <div className="stat-cell">
                <div className="stat-k">ViT (t=1 → 8 → 24)</div>
                <div className="stat-v">
                  {(vitSweep.accuracy[0] * 100).toFixed(1)} → {(vitSweep.accuracy[7] * 100).toFixed(1)} → {(vitSweep.accuracy[vitSweep.accuracy.length - 1] * 100).toFixed(1)}%
                </div>
                <div className="stat-sub">
                  1→8: +{vitSweep.transitions_1_to_8?.wrongToRight ?? 0} / −{vitSweep.transitions_1_to_8?.rightToWrong ?? 0}
                </div>
              </div>
              <div className="stat-cell">
                <div className="stat-k">Root Cause Found</div>
                <div className="stat-v" style={{ color: '#a62626' }}>1/t drift</div>
                <div className="stat-sub">Unnormalized h grows linearly</div>
              </div>
              <div className="stat-cell">
                <div className="stat-k">Stabilized Fix</div>
                <div className="stat-v" style={{ color: '#1e6f5c' }}>
                  {compare?.stabilizedSweep
                    ? `${(compare.stabilizedSweep.accuracy[compare.stabilizedSweep.accuracy.length - 1] * 100).toFixed(1)}%`
                    : 'Running'}
                </div>
                <div className="stat-sub">
                  <Term id="pre-norm-inject">Pre-norm recall</Term> + <Term id="detached-warmup">warm-up</Term>
                </div>
              </div>
            </div>
          )}

          {/* 06 · Elastic Frontier & Ablations */}
          <section className="prose">
            <h2 id="sec-frontier">
              <span className="section-index">06 · Benchmarks &amp; Ablations</span>
              <br />
              How much does weight sharing save, and which design flaw breaks it fastest?
            </h2>
            <p>
              Toggle the horizontal axis from stored parameters to <Term id="flops">FLOPs</Term>{' '}
              and slide <strong>Compute T_test</strong> to watch looped models glide along a live
              accuracy curve while deep unrolled models stay bolted to one fixed depth. Before
              checking the ablation chart underneath, predict which single mistake hurts a looped
              CNN most during intermediate steps.
            </p>
          </section>

          <PredictGate
            prompt="Starting from our baseline looped ConvNeXt (LayerNorm + x₀ recall + progressive loss), which single change hurts step-4 accuracy most?"
            options={[
              {
                id: 'bn',
                label: 'Swapping in shared BatchNorm2d',
                feedback:
                  'Close second! The shared BatchNorm trap drops step-4 accuracy from 84.2% to 73.0% (-11.2 points) and cuts peak accuracy to 81.5%.',
              },
              {
                id: 'noinj',
                label: 'Removing x₀ input injection',
                feedback:
                  'Removing x₀ hurts mildly on natural photos (-0.5% peak) but becomes severe when looping far past training depth or tracing long mazes.',
              },
              {
                id: 'final',
                label: 'Supervising final step only',
                isRight: true,
                feedback:
                  'Correct for step 4: without progressive supervision, intermediate states are never trained to be readable, dropping step-4 accuracy from 84.2% down to 67.4%.',
              },
            ]}
          />

          <ElasticFrontierAndAblations benchmarks={act1} ablations={ablations} />

          {mShallow && mDeep && mLoop && mVitDeep && mVitLoop && (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Family</th>
                    <th className="num">Params</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Best Val Acc</th>
                  </tr>
                </thead>
                <tbody>
                  {act1!.models.map((m) => (
                    <tr key={m.id} className={m.kind === 'looped' ? 'highlight' : undefined}>
                      <td><strong>{m.label}</strong></td>
                      <td>{m.family}</td>
                      <td className="num">{(m.params / 1e6).toFixed(2)}M</td>
                      <td className="num">{(m.flops / 1e9).toFixed(2)}G</td>
                      <td className="num"><strong>{(m.bestValAcc * 100).toFixed(1)}%</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* 07 · Compact Closing Case Study: 2D Mazes */}
          <section className="prose">
            <h2 id="sec-mazes">
              <span className="section-index ochre">07 · Closing Case Study</span>
              <br />
              When do extra loops solve problems a fixed-depth model cannot?
            </h2>
            <p>
              On <code>128×128</code> photos, 8 loops already cover the canvas. On long winding
              mazes trained only at sizes <code>9×9</code> and <code>13×13</code> (
              <Tex tex="T_{\text{train}} = 20" />) with{' '}
              <Term id="detached-warmup">detached random warm-up</Term>, a fixed 20-layer CNN hits
              a hard distance wall, while a <Term id="translation-equivariance">translation-equivariant</Term>{' '}
              looped recall CNN can simply run more iterations. Test both live below, including
              corrupting <Tex tex="h_t" /> mid-loop to verify self-healing.
            </p>
          </section>

          <LiveMazeSurgeryLab data={act2} />

          {mazeNorm && mazeLoop && mazeVit && (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Maze Model (T_train = 20)</th>
                    <th className="num">Params</th>
                    <th className="num">13×13 (ID)</th>
                    <th className="num">19×19 (OOD)</th>
                    <th className="num">25×25 (OOD)</th>
                    <th className="num">31×31 (OOD)</th>
                  </tr>
                </thead>
                <tbody>
                  {[mazeNorm, mazeLoop, mazeVit].map((m) => {
                    const peak = (k: string) =>
                      m.ood[k]
                        ? `${(Math.max(...m.ood[k].results.map((r) => r.exactAcc)) * 100).toFixed(1)}%`
                        : 'N/A';
                    return (
                      <tr key={m.id} className={m.id === 'maze_cnn_looped' ? 'highlight' : undefined}>
                        <td><strong>{m.label}</strong></td>
                        <td className="num">{(m.params / 1000).toFixed(0)}K</td>
                        <td className="num">{peak('13x13')}</td>
                        <td className="num">{peak('19x19')}</td>
                        <td className="num">{peak('25x25')}</td>
                        <td className="num">{peak('31x31')}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* 08 · Decision Matrix */}
          <section className="prose">
            <h2 id="sec-guide">
              <span className="section-index">08 · Field Guide</span>
              <br />
              When should you loop a vision model, and when should you not?
            </h2>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Goal</th>
                    <th>Recommended Choice</th>
                    <th>Why (Evidence From This Study)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr className="highlight">
                    <td><strong>Shrink parameters at fixed FLOPs</strong></td>
                    <td>Looped ConvNeXt or ViT</td>
                    <td>3.6× to 6.2× fewer stored weights near unrolled accuracy.</td>
                  </tr>
                  <tr>
                    <td><strong>Anytime early exit</strong></td>
                    <td>Add progressive supervision</td>
                    <td>Without it, step-4 accuracy drops from 84.2% to 67.4%.</td>
                  </tr>
                  <tr className="highlight">
                    <td><strong>Extrapolate past T_train</strong></td>
                    <td>Pre-norm recall + detached warm-up</td>
                    <td>Fixes 1/t recall drowning and prevents the −12% to −15% crash.</td>
                  </tr>
                  <tr>
                    <td><strong>Out-of-distribution grid scaling</strong></td>
                    <td>Local looped Recall CNN</td>
                    <td>Reaches 92.5% on 19×19 mazes vs. 68.5% fixed-depth and 0.0% ViT.</td>
                  </tr>
                  <tr>
                    <td><strong>Fastest raw inference speed</strong></td>
                    <td>Standard shallow / distilled CNN</td>
                    <td>Looping reuses weights in memory, not FLOPs in time.</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </main>

      <footer className="article-footer">
        <div className="footer-inner">
          <div>
            <h4>About This Guide</h4>
            <p style={{ margin: 0 }}>
              An open, reproducible visual exploration of looped vision models using real PyTorch
              weights, exported tensors, and client-side ONNX Runtime WebAssembly.
            </p>
          </div>
          <div>
            <h4>Key References</h4>
            <ul style={{ margin: 0, paddingLeft: 16 }}>
              <li>Dehghani et al. (2019), <em>Universal Transformers</em></li>
              <li>Bai et al. (2019), <em>Deep Equilibrium Models</em></li>
              <li>Schwarzschild et al. (2021), <em>Can You Learn an Algorithm?</em></li>
              <li>Bansal et al. (2022), <em>End-to-end Algorithm Synthesis with Recurrent Networks</em></li>
              <li>Geiping et al. (2025), <em>Huginn (Scaling Up Test-Time Compute with Latent Reasoning)</em></li>
            </ul>
          </div>
          <div>
            <h4>Open Source</h4>
            <p style={{ margin: 0 }}>
              Code, Colab Pro notebooks, Kaggle 2-GPU scripts, and split ONNX weights:{' '}
              <a href={REPO_URL}>{REPO_URL.replace('https://', '')}</a>
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default function App() {
  return (
    <ExplainerProvider>
      <ExplainerApp />
    </ExplainerProvider>
  );
}
