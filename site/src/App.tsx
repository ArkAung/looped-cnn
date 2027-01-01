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
  SidebarNav,
  Term,
  TopNavBar,
} from './components/EditorialChrome';
import { Tex } from './components/Math';
import { FoldedLoopPlayground } from './components/FoldedLoopPlayground';
import { ReceptiveFieldRace } from './components/ReceptiveFieldRace';
import { ConvolutionLoupeLab } from './components/ConvolutionLoupeLab';
import { SplitVisionMicroscope } from './components/SplitVisionMicroscope';
import { LiveVisionSurgeryLab } from './components/LiveVisionSurgeryLab';
import { ExtrapolationForensicsLab } from './components/ExtrapolationForensicsLab';
import { ElasticFrontierAndAblations } from './components/ElasticFrontierAndAblations';
import { LiveMazeSurgeryLab } from './components/LiveMazeSurgeryLab';

const NAV_ITEMS: NavItem[] = [
  { id: 'sec-fold', short: '01', label: 'One Block, Repeated' },
  { id: 'sec-rf', short: '02', label: 'Seeing Further Each Loop' },
  { id: 'sec-kernel', short: '03', label: 'Build & Loop a Filter' },
  { id: 'sec-microscope', short: '04', label: 'CNN vs. ViT Side by Side' },
  { id: 'sec-surgery', short: '05', label: 'Break the Model Live' },
  { id: 'sec-extrapolation', short: '06', label: 'Looping Too Far' },
  { id: 'sec-traps', short: '07', label: 'Three Hidden Traps' },
  { id: 'sec-mazes', short: '08', label: 'Live 2D Maze Test' },
  { id: 'sec-guide', short: '09', label: 'When to Loop' },
];

const REPO_URL = 'https://github.com/ArkAung/looped-cnn';
const COLAB_BASE = 'https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks';

function ExplainerApp() {
  const { setActiveSection } = useExplainer();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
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
        // Optional data artifacts populate once present.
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
      const threshold = 150;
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
    <div id="top" className="textbook-shell">
      <SidebarNav
        items={NAV_ITEMS}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="textbook-main">
        <TopNavBar
          items={NAV_ITEMS}
          onOpenMobileSidebar={() => setMobileMenuOpen(true)}
        />
        <GlossaryDrawer />
        <MathDrawerPanel />

        {/* Clean Spacious Textbook Masthead */}
        <header className="article-header">
          <div className="header-inner">
            <div className="eyebrow">Interactive Playbook · Looped Vision</div>
            <h1 className="article-title">
              Depth Through Time: Inside Looped Vision Models
            </h1>
            <p className="article-subtitle">
              Learn how neural networks trade extra depth for repeated passes through one shared block. Every chapter puts the real trained weights, filters, attention rays, and live browser models directly in your hands so you can poke them first and read the math whenever you want.
            </p>
            <div className="byline-bar">
              <div>
                <div className="byline-label">Code &amp; Weights</div>
                <div className="byline-value">
                  <a href={REPO_URL} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <Github size={13} /> ArkAung/looped-cnn
                  </a>
                </div>
              </div>
              <div>
                <div className="byline-label">Run It Yourself</div>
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
                <div className="byline-label">Real Training Data</div>
                <div className="byline-value">Imagenette + 2D Mazes ({meta?.act1Hardware ?? 'Tesla T4'})</div>
              </div>
            </div>
          </div>
        </header>

        <main className="page-shell">
          <div className="article-body">
            {/* 01 · One Block, Repeated */}
            <section className="prose">
              <h2 id="sec-fold" className="first-section">
                <span className="section-index">01 · Start Here</span>
                <br />
                What happens when you fold 8 layers into 1 shared block?
              </h2>
              <p>
                A regular deep network stacks separate blocks, each with its own learned weights. A <Term id="looped-architecture">looped architecture</Term> keeps only one reusable block and runs the exact same weights over and over, feeding each output right back into its own input while keeping a connection to the entry <Term id="stem">stem</Term> features <Tex tex="x_0" />.
              </p>
              <p>
                Try folding the diagram below from 8 separate layers down to 1 shared block, then drag the curtain on the photo of an <strong>English springer</strong> to watch both the Looped CNN and the Looped ViT turn a wrong pass-1 guess into the right answer by pass 8.
              </p>
            </section>

            <FoldedLoopPlayground internals={internals} benchmarks={act1} />

            {/* 02 · Seeing Further Each Loop */}
            <section className="prose">
              <h2 id="sec-rf">
                <span className="section-index">02 · Reach</span>
                <br />
                How does one small block see across an entire photograph?
              </h2>
              <p>
                To loop cleanly, a block has to return the exact same shape it received. Vision Transformers keep one fixed grid of patches from start to finish (<Term id="isotropic">isotropic</Term>), while classic CNNs shrink the grid at each stage.
              </p>
              <p>
                Play with the race below by dragging pins <strong>A</strong> and <strong>B</strong> to opposite corners of the photo. Step through passes 1 to 8 to compare how a local 5×5 filter grows outward versus how global <Term id="self-attention">self-attention</Term> connects every patch at once.
              </p>
            </section>

            <ReceptiveFieldRace internals={internals} benchmarks={act1} />

            {/* 03 · Build & Loop a Filter */}
            <section className="prose">
              <h2 id="sec-kernel">
                <span className="section-index terracotta">03 · Kernels &amp; Memory</span>
                <br />
                What does one recycled 5×5 filter do when it runs again and again?
              </h2>
              <p>
                Inside a looped <Term id="convnext">ConvNeXt block</Term>, the same <Term id="depthwise-conv">depthwise convolution</Term> weights slide over the grid on every single pass. If the block never looked back at the original photo via <Term id="input-injection">input recall</Term>, or if its <Term id="layerscale">LayerScale</Term> step size <Tex tex="\gamma" /> were too aggressive, repeated passes would blur or overwhelm the original edges.
              </p>
              <p>
                Test that intuition directly below. Try switching to a clean <strong>Vertical Edge</strong> pattern, drag the blue box over the line, edit individual numbers inside the 5×5 kernel by dragging up and down, and turn the <strong>Photo Anchor (α)</strong> slider down to zero.
              </p>
            </section>

            <ConvolutionLoupeLab internals={internals} compare={compare} />

            {/* 04 · CNN vs. ViT Side by Side */}
            <section className="prose">
              <h2 id="sec-microscope">
                <span className="section-index terracotta">04 · Inside a Forward Pass</span>
                <br />
                How do looped CNNs and looped ViTs change their minds?
              </h2>
              <p>
                Slide your cursor or finger across either photo below to probe both real trained models at the same location and pass. On the ViT, curved white arcs show where that patch pulls cues via <Term id="self-attention">self-attention</Term> or multi-hop <Term id="attention-rollout">attention rollout</Term>. Switch to <strong>Patch Votes</strong> to run the <Term id="spatial-logit-lens">Spatial Logit Lens</Term> and watch green object votes appear before pooling.
              </p>
            </section>

            <SplitVisionMicroscope data={internals} />

            {/* 05 · Break the Model Live */}
            <section className="prose">
              <h2 id="sec-surgery">
                <span className="section-index viridian">05 · Live Experiments</span>
                <br />
                What breaks if you hide the object or cut the recall wire mid-loop?
              </h2>
              <p>
                Heatmaps show where a model looks, not what it depends on. In the lab below, both looped models run live inside your browser using WebAssembly. Paint straight onto any of the three images, upload your own photo, or click a wire switch to cut <Tex tex="x_0" /> recall after pass 1 or pass 4 and watch the probability bars react in real time.
              </p>
            </section>

            <LiveVisionSurgeryLab data={internals} />

            {/* 06 · Looping Too Far (UNSPOILED!) */}
            <section className="prose">
              <h2 id="sec-extrapolation">
                <span className="section-index ochre">06 · Extrapolation</span>
                <br />
                What happens when you keep looping past training depth?
              </h2>
              <p>
                Both models trained strictly up to 8 passes. Because the shared block does not take a fixed layer number as input, we can keep running it all the way to 24 passes on unseen validation images. Before peeking at the answer, draw your guess directly inside the amber zone of Lab 6, then click <strong>Reveal Real Data</strong>.
              </p>
            </section>

            <ExtrapolationForensicsLab internals={internals} benchmarks={act1} compare={compare} />

            {cnnSweep && vitSweep && (
              <div className="stat-strip">
                <div className="stat-cell">
                  <div className="stat-k">CNN (pass 1 → 8 → 24)</div>
                  <div className="stat-v">
                    {(cnnSweep.accuracy[0] * 100).toFixed(1)} → {(cnnSweep.accuracy[7] * 100).toFixed(1)} → {(cnnSweep.accuracy[cnnSweep.accuracy.length - 1] * 100).toFixed(1)}%
                  </div>
                  <div className="stat-sub">
                    1→8: +{cnnSweep.transitions_1_to_8?.wrongToRight ?? 0} / −{cnnSweep.transitions_1_to_8?.rightToWrong ?? 0} images
                  </div>
                </div>
                <div className="stat-cell">
                  <div className="stat-k">ViT (pass 1 → 8 → 24)</div>
                  <div className="stat-v">
                    {(vitSweep.accuracy[0] * 100).toFixed(1)} → {(vitSweep.accuracy[7] * 100).toFixed(1)} → {(vitSweep.accuracy[vitSweep.accuracy.length - 1] * 100).toFixed(1)}%
                  </div>
                  <div className="stat-sub">
                    1→8: +{vitSweep.transitions_1_to_8?.wrongToRight ?? 0} / −{vitSweep.transitions_1_to_8?.rightToWrong ?? 0} images
                  </div>
                </div>
                <div className="stat-cell">
                  <div className="stat-k">Root Cause</div>
                  <div className="stat-v" style={{ color: '#b91c1c' }}>1/t drift</div>
                  <div className="stat-sub">Unnormalized h grows linearly</div>
                </div>
                <div className="stat-cell">
                  <div className="stat-k">Stabilized Fix (pass 24)</div>
                  <div className="stat-v" style={{ color: '#15803d' }}>
                    {compare?.stabilizedSweep
                      ? `${(compare.stabilizedSweep.accuracy[compare.stabilizedSweep.accuracy.length - 1] * 100).toFixed(1)}%`
                      : 'N/A'}
                  </div>
                  <div className="stat-sub">
                    <Term id="pre-norm-inject">Pre-norm recall</Term> + <Term id="detached-warmup">warm-up</Term>
                  </div>
                </div>
              </div>
            )}

            {/* 07 · Three Hidden Traps */}
            <section className="prose">
              <h2 id="sec-traps">
                <span className="section-index">07 · Benchmarks &amp; Traps</span>
                <br />
                How much memory do loops save, and which mistakes break them fastest?
              </h2>
              <p>
                Switch the scatter plot below between stored parameters and <Term id="flops">FLOPs</Term> to see the real cost trade-off across all eight trained vision models. Before scrolling to the trap switchboard underneath, make a quick prediction about which single training mistake damages early-exit guesses most.
              </p>
            </section>

            <PredictGate
              prompt="Starting from our baseline looped ConvNeXt (LayerNorm + x₀ recall + progressive loss), which single change hurts pass-4 accuracy most?"
              options={[
                {
                  id: 'bn',
                  label: 'Swapping in shared BatchNorm2d',
                  feedback:
                    'Close second! The shared BatchNorm trap drops pass-4 accuracy from 84.2% to 73.1% (−11.1 pts) and pulls peak accuracy down to 81.5%.',
                },
                {
                  id: 'noinj',
                  label: 'Removing x₀ input injection',
                  feedback:
                    'Removing x₀ hurts mildly on 128×128 photos (−0.5 pts peak) but becomes far more damaging on tasks that require looping across long distances.',
                },
                {
                  id: 'final',
                  label: 'Supervising final pass only',
                  isRight: true,
                  feedback:
                    'Correct for pass 4: without progressive supervision, intermediate passes are never trained to be readable, dropping pass-4 accuracy from 84.2% down to 67.4% (and pass 1 down to 24.8%).',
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

            {/* 08 · Live 2D Maze Test (Unspoiled!) */}
            <section className="prose">
              <h2 id="sec-mazes">
                <span className="section-index ochre">08 · Stress Test</span>
                <br />
                Can extra loops solve harder puzzles than a fixed-depth model?
              </h2>
              <p>
                On compact photos, 8 passes already cover the image from edge to edge. To test whether looping unlocks harder problem sizes, we trained a tiny 133K-param <Term id="translation-equivariance">translation-equivariant</Term> looped CNN (with <Term id="detached-warmup">detached random warm-up</Term>) and a 2.28M-param fixed 20-layer CNN on <code>9×9</code> and <code>13×13</code> mazes only. Draw walls, try a larger <code>21×21</code> grid, or shock the hidden state mid-loop to see how both behave.
              </p>
            </section>

            <LiveMazeSurgeryLab data={act2} />

            {mazeNorm && mazeLoop && mazeVit && (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Maze Model (trained on 9×9 &amp; 13×13, 20 passes)</th>
                      <th className="num">Params</th>
                      <th className="num">13×13 (seen)</th>
                      <th className="num">19×19 (unseen)</th>
                      <th className="num">25×25 (unseen)</th>
                      <th className="num">31×31 (unseen)</th>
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

            {/* 09 · Full-Width Decision Matrix */}
            <section className="prose">
              <h2 id="sec-guide">
                <span className="section-index">09 · Field Guide</span>
                <br />
                When should you loop a vision model, and when should you not?
              </h2>
              <p>
                Use this quick reference table to match each engineering goal with the pattern that held up in our experiments.
              </p>
            </section>

            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th style={{ width: '24%' }}>Goal</th>
                    <th style={{ width: '24%' }}>Recommended Choice</th>
                    <th>Why (Evidence From Our Experiments)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr className="highlight">
                    <td><strong>Shrink parameters at fixed compute</strong></td>
                    <td>Looped ConvNeXt or ViT</td>
                    <td>Uses 3.6× to 6.2× fewer stored weights while landing near the unrolled 8-layer accuracy (84.1% vs. 84.4% CNN, 77.4% vs. 79.5% ViT).</td>
                  </tr>
                  <tr>
                    <td><strong>Stop early under a tight budget</strong></td>
                    <td>Add progressive supervision</td>
                    <td>Without grading intermediate passes, pass-4 accuracy drops from 84.2% to 67.4% and pass-1 accuracy drops to 24.8%.</td>
                  </tr>
                  <tr className="highlight">
                    <td><strong>Run past training loop depth</strong></td>
                    <td>Pre-norm recall + detached warm-up</td>
                    <td>Prevents the 1/t recall drowning effect and reduces the pass-24 crash from −12.1 pts (CNN) and −16.6 pts (ViT) down to −1.8 pts.</td>
                  </tr>
                  <tr>
                    <td><strong>Scale to larger unseen spatial grids</strong></td>
                    <td>Local looped Recall CNN</td>
                    <td>Reaches 92.5% exact match on unseen 19×19 mazes versus 68.5% for the 20-layer fixed CNN and 0.0% for the looped ViT.</td>
                  </tr>
                  <tr>
                    <td><strong>Fastest raw inference latency</strong></td>
                    <td>Standard shallow or distilled CNN</td>
                    <td>Looping reuses weights in memory, not operations in time, so an 8-pass loop still runs 8 passes sequentially.</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </main>

        <footer className="article-footer">
          <div className="footer-inner">
            <div>
              <h4>About This Playbook</h4>
              <p style={{ margin: 0 }}>
                An open, reproducible interactive guide to looped vision models driven by real PyTorch weights, exported tensors, and live ONNX Runtime WebAssembly execution in your browser.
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
