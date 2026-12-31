import React, { useEffect, useState } from 'react';
import { ExternalLink, Github } from 'lucide-react';
import {
  Act1AblationsData,
  Act1BenchmarksData,
  Act1SamplesData,
  Act2MazesData,
  Act2SamplesData,
  MetaData,
} from './types/data';
import { Callout, DeepDive, Sidenote } from './components/Layout';
import { Tex } from './components/Math';
import { InteractiveUnroller } from './components/InteractiveUnroller';
import { Act1ParetoExplorer } from './components/Act1ParetoExplorer';
import { Act1StepScrubber } from './components/Act1StepScrubber';
import { AblationLab } from './components/AblationLab';
import { FixedPointDynamics } from './components/FixedPointDynamics';
import { Act2OodScalingChart } from './components/Act2OodScalingChart';
import { LiveMazePlayground } from './components/LiveMazePlayground';

const TOC_ITEMS = [
  { id: 'sec-intro', label: 'Why Loop Vision?' },
  { id: 'sec-arch', label: 'Architecture & Shapes' },
  { id: 'sec-act1', label: 'Act 1 · Natural Vision' },
  { id: 'sec-ablations', label: 'What Breaks Loops' },
  { id: 'sec-dynamics', label: 'Fixed-Point Dynamics' },
  { id: 'sec-act2', label: 'Act 2 · Maze Reasoning' },
  { id: 'sec-playground', label: 'Live ONNX Playground' },
  { id: 'sec-takeaways', label: 'Key Takeaways' },
];

const REPO_URL = 'https://github.com/ArkAung/looped-cnn';
const COLAB_BASE = 'https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks';

export default function App() {
  const [meta, setMeta] = useState<MetaData | null>(null);
  const [act1, setAct1] = useState<Act1BenchmarksData | null>(null);
  const [act1Samples, setAct1Samples] = useState<Act1SamplesData | null>(null);
  const [ablations, setAblations] = useState<Act1AblationsData | null>(null);
  const [act2, setAct2] = useState<Act2MazesData | null>(null);
  const [act2Samples, setAct2Samples] = useState<Act2SamplesData | null>(null);
  const [activeSection, setActiveSection] = useState<string>('sec-intro');

  useEffect(() => {
    const base = `${import.meta.env.BASE_URL}data/`;
    const loadJson = async <T,>(name: string, setter: (v: T) => void) => {
      try {
        const res = await fetch(`${base}${name}`, { cache: 'no-cache' });
        if (res.ok) setter(await res.json());
      } catch {
        // Silently degrade if an artifact is still being produced
      }
    };
    loadJson<MetaData>('meta.json', setMeta);
    loadJson<Act1BenchmarksData>('act1_benchmarks.json', setAct1);
    loadJson<Act1SamplesData>('act1_samples.json', setAct1Samples);
    loadJson<Act1AblationsData>('act1_ablations.json', setAblations);
    loadJson<Act2MazesData>('act2_mazes.json', setAct2);
    loadJson<Act2SamplesData>('act2_samples.json', setAct2Samples);
  }, []);

  useEffect(() => {
    const onScroll = () => {
      const threshold = 160;
      let current = TOC_ITEMS[0].id;
      for (const item of TOC_ITEMS) {
        const el = document.getElementById(item.id);
        if (el && el.getBoundingClientRect().top <= threshold) {
          current = item.id;
        }
      }
      setActiveSection(current);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const isSmoke =
    meta?.act1Status === 'smoke' ||
    meta?.act2Status === 'smoke' ||
    meta?.act1AblationsStatus === 'smoke';

  // Helper getters for live prose metrics
  const findAct1 = (id: string) => act1?.models.find((m) => m.id === id);
  const mShallow = findAct1('iso_cnn_shallow');
  const mDeep = findAct1('iso_cnn_deep');
  const mLoop = findAct1('iso_cnn_looped_1x8');
  const mPyrNorm = findAct1('pyr_resnet_normal');
  const mPyrLoop = findAct1('pyr_resnet_looped');
  const mVitDeep = findAct1('vit_deep');
  const mVitLoop = findAct1('vit_looped');

  const mazeNorm = act2?.models.find((m) => m.id === 'maze_cnn_normal');
  const mazeLoop = act2?.models.find((m) => m.id === 'maze_cnn_looped');
  const mazeVit = act2?.models.find((m) => m.id === 'maze_vit_looped');

  return (
    <div>
      {isSmoke && (
        <div className="smoke-banner">
          <strong>Live Preview Mode:</strong> Currently displaying fast CPU smoke-test telemetry
          while full NVIDIA GPU training runs complete. Figures update automatically once GPU
          artifacts land on <code>main</code>.
        </div>
      )}

      {/* Editorial Header */}
      <header className="article-header">
        <div className="header-inner">
          <div className="eyebrow">Interactive Research Explainer · Looped Vision</div>
          <h1 className="article-title">
            Depth Through Time: What Happens When You Loop a Vision Model?
          </h1>
          <p className="article-subtitle">
            Looped Transformers dominate the conversation on latent reasoning and test-time compute.
            Here we bring the same idea to <strong>Convolutional Networks and ViTs</strong>—comparing
            standard versus weight-shared architectures across natural photos (Imagenette) and
            out-of-distribution 2D maze solving, complete with live in-browser inference.
          </p>

          <div className="byline-bar">
            <div>
              <div className="byline-label">Experiments & Code</div>
              <div className="byline-value">
                <a href={REPO_URL} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Github size={13} /> ArkAung/looped-cnn
                </a>
              </div>
            </div>
            <div>
              <div className="byline-label">Datasets</div>
              <div className="byline-value">Imagenette (128×128) &amp; 2D Mazes (9×9→31×31)</div>
            </div>
            <div>
              <div className="byline-label">Reproduce on Colab</div>
              <div className="colab-pills">
                <a className="pill-link" href={`${COLAB_BASE}/01_act1_imagenette.ipynb`} target="_blank" rel="noreferrer">
                  Act 1 <ExternalLink size={10} />
                </a>
                <a className="pill-link" href={`${COLAB_BASE}/02_act2_maze_reasoning.ipynb`} target="_blank" rel="noreferrer">
                  Act 2 <ExternalLink size={10} />
                </a>
                <a className="pill-link" href={`${COLAB_BASE}/03_ablations_and_dynamics.ipynb`} target="_blank" rel="noreferrer">
                  Ablations <ExternalLink size={10} />
                </a>
              </div>
            </div>
            <div>
              <div className="byline-label">Data Status</div>
              <div className="byline-value">
                {meta?.act1Status === 'gpu_trained' && meta?.act2Status === 'gpu_trained'
                  ? `GPU-Trained (${meta.act1Hardware ?? 'CUDA'})`
                  : isSmoke
                    ? 'Smoke Preview'
                    : 'Loading…'}
              </div>
            </div>
          </div>
        </div>
      </header>

      <div className="page-shell">
        {/* Sticky Left Table of Contents */}
        <nav className="toc-sidebar" aria-label="Table of contents">
          <div className="toc-title">Contents</div>
          <ul className="toc-list">
            {TOC_ITEMS.map((item) => (
              <li key={item.id}>
                <a
                  href={`#${item.id}`}
                  className={activeSection === item.id ? 'active' : undefined}
                >
                  {item.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>

        <main className="article-body">
          {/* Section 1: Introduction */}
          <section className="prose">
            <h2 id="sec-intro" className="first-section">
              Why Loop a Vision Model?
            </h2>
            <p className="sidenote-anchor">
              Most recent excitement around <em>looped architectures</em>—Universal Transformers,
              Ouro, Huginn—lives in language modeling. The promise is disarmingly simple: instead
              of stacking <Tex tex="L" /> distinct layers with separate parameter matrices, learn{' '}
              <strong>one</strong> versatile block <Tex tex="f_\theta" /> and apply it iteratively in
              latent space:
              <Sidenote title="Student intuition">
                Think of a normal deep network like an assembly line of 8 different specialists. A
                looped network is one generalist who inspects the canvas 8 times in a row, refining
                their answer on every pass.
              </Sidenote>
            </p>
            <Tex display tex="h_t = f_\theta(h_{t-1},\; x_0), \qquad t = 1, 2, \dots, T" />
            <p>
              Vision gives us a lens that text cannot: <strong>2D space</strong>. When you loop a
              convolutional block over a spatial feature grid, every extra iteration expands the
              receptive field like ripples across a pond. You can literally <em>watch</em> iterative
              computation travel along corridors, prune dead ends, and sharpen object activations.
            </p>
            <p>
              Yet looping introduces a subtle evaluation trap. If you compare a looped model only
              against a shallow 1-layer network, looping wins unfairly because it spends{' '}
              <Tex tex="T\times" /> more FLOPs. To measure what weight sharing actually buys us, we
              always frame the comparison as a <strong>three-way triangle</strong>:
            </p>
            <ul>
              <li>
                <strong>Shallow Normal</strong> — parameter-matched to the looped model (1 block,
                1× FLOPs).
              </li>
              <li>
                <strong>Deep Unrolled</strong> — FLOPs- and depth-matched to the looped model (
                <Tex tex="T" /> distinct blocks, <Tex tex="T\times" /> block parameters).
              </li>
              <li>
                <strong>Looped Model</strong> — shallow parameter budget, deep effective depth, and
                a unique capability neither baseline has: you can dial <Tex tex="T_{\text{test}}" />{' '}
                <em>higher at inference time</em>.
              </li>
            </ul>
          </section>

          {/* Section 2: Architecture & Shapes */}
          <section className="prose">
            <h2 id="sec-arch">The Shape Problem: Pyramids vs. Loops</h2>
            <p className="sidenote-anchor">
              In a Transformer, every block preserves the tensor shape{' '}
              <code>(B, N, D)</code>, so feeding outputs back as inputs is trivial. Classic CNNs
              (ResNet, ConvNeXt) are <em>pyramids</em>: spatial resolution shrinks while channel
              width doubles across stages. You cannot naively feed a <code>(256, 8, 8)</code> tensor
              back into a layer expecting <code>(64, 32, 32)</code>.
              <Sidenote title="Input injection (x₀ recall)">
                Passing the initial stem features <Tex tex="x_0" /> back into every loop step keeps
                the model anchored to the raw image evidence, preventing deep recurrence from
                “forgetting” what it is looking at.
              </Sidenote>
            </p>
            <p>
              We resolve this cleanly by testing <strong>all three architectural families</strong>{' '}
              side by side: (1) an <strong>Isotropic ConvNeXt CNN</strong> operating on a fixed{' '}
              <code>16×16</code> grid (the purest 1:1 CNN analogue to a Looped Transformer), (2) a{' '}
              <strong>Pyramidal Per-Stage ResNet</strong> that shares weights <em>within</em> each
              spatial stage, and (3) an <strong>Isotropic ViT</strong> using patch size 8 so it
              operates on the exact same <code>16×16 = 256</code> spatial positions.
            </p>
          </section>

          <InteractiveUnroller />

          {/* Section 3: Act 1 */}
          <section className="prose">
            <h2 id="sec-act1">
              <span className="act-badge">Act 1 · Natural Image Classification</span>
              <br />
              Weight Compression vs. True Compute Scaling
            </h2>
            <p className="sidenote-anchor">
              We first test our full model matrix on <strong>Imagenette</strong> (10 recognizable
              ImageNet classes resized to <code>128×128</code>). Every looped model is trained with
              a weighted progressive supervision loss over iterations <Tex tex="t = 1 \dots 8" /> so
              intermediate states remain linearly readable at any step.
              <Sidenote title="Why Imagenette?">
                Unlike blurry 32×32 CIFAR thumbnails, 128×128 real photographs let us inspect crisp
                spatial activation maps while staying fast enough to run all ablations reproducibly
                on Colab Pro GPUs.
              </Sidenote>
            </p>
          </section>

          <Act1ParetoExplorer data={act1} />

          {/* Compact Act 1 Summary Table */}
          {act1 && (
            <section className="prose">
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
                    {act1.models.map((m) => (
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

              {mShallow && mDeep && mLoop && (
                <Callout title="Empirical Observation · Act 1">
                  In the isotropic CNN family, looping a single shared block 8 times cuts parameters
                  from <strong>{(mDeep.params / 1e6).toFixed(2)}M</strong> down to{' '}
                  <strong>{(mLoop.params / 1e6).toFixed(2)}M</strong> while matching FLOPs and
                  achieving <strong>{(mLoop.bestValAcc * 100).toFixed(1)}%</strong> vs.{' '}
                  <strong>{(mDeep.bestValAcc * 100).toFixed(1)}%</strong> for the deep unrolled
                  baseline (and <strong>{(mShallow.bestValAcc * 100).toFixed(1)}%</strong> for the
                  shallow 1-block model).
                  {mPyrNorm && mPyrLoop && (
                    <>
                      {' '}Within pyramidal ResNets, per-stage weight sharing shrinks parameters
                      from <strong>{(mPyrNorm.params / 1e6).toFixed(2)}M</strong> to{' '}
                      <strong>{(mPyrLoop.params / 1e6).toFixed(2)}M</strong> (
                      {(mPyrLoop.bestValAcc * 100).toFixed(1)}% vs.{' '}
                      {(mPyrNorm.bestValAcc * 100).toFixed(1)}%).
                    </>
                  )}
                  {mVitDeep && mVitLoop && (
                    <>
                      {' '}In ViTs, the looped model reaches{' '}
                      <strong>{(mVitLoop.bestValAcc * 100).toFixed(1)}%</strong> vs.{' '}
                      <strong>{(mVitDeep.bestValAcc * 100).toFixed(1)}%</strong> with{' '}
                      {(mVitDeep.params / Math.max(mVitLoop.params, 1)).toFixed(1)}× fewer parameters.
                    </>
                  )}
                </Callout>
              )}
            </section>
          )}

          <Act1StepScrubber data={act1Samples} />

          {/* Section 4: Ablations */}
          <section className="prose">
            <h2 id="sec-ablations">What Breaks When You Naively Loop a CNN?</h2>
            <p className="sidenote-anchor">
              Taking an off-the-shelf ResNet block and putting a Python <code>for</code> loop around
              it usually disappoints. Three distinct failure modes dominate in practice—and each
              teaches something fundamental about iterative computation:
              <Sidenote title="Why BatchNorm fails">
                In a looped block, the same <code>BatchNorm2d</code> layer sees step-1 edge maps and
                step-8 semantic features. A single shared running mean/variance cannot normalize
                both distributions simultaneously.
              </Sidenote>
            </p>
            <ol>
              <li>
                <strong>The BatchNorm Trap:</strong> Shared running statistics drift across loop
                iterations, destabilizing inference whenever activation scales shift with{' '}
                <Tex tex="t" />. Switching to <code>LayerNorm2d</code> or <code>GroupNorm</code>{' '}
                normalizes each sample independently of iteration history.
              </li>
              <li>
                <strong>Representation Forgetting (No Input Injection):</strong> Without concatenating
                the stem tensor <Tex tex="x_0" /> into every loop step, the repeated update rule is
                purely Markovian and gradually erodes high-frequency input cues.
              </li>
              <li>
                <strong>Supervision &amp; Step Conditioning:</strong> Supervising only{' '}
                <Tex tex="t = T" /> prevents anytime early exits, while learned step embeddings{' '}
                <Tex tex="e_t" /> tie the block to the training horizon—hurting extrapolation when{' '}
                <Tex tex="T_{\text{test}} > T_{\text{train}}" />.
              </li>
            </ol>

            <DeepDive title="Exact Progressive Loss Formulation (Act 1)">
              <p>
                For isotropic looped models, we evaluate the shared classification head{' '}
                <Tex tex="g" /> at every step <Tex tex="t = 1 \dots T" /> and combine the final loss
                with a linearly weighted average over intermediate iterations:
              </p>
              <Tex
                display
                tex="\mathcal{L}_{\text{Act1}} = 0.65\,\mathrm{CE}(g(h_T), y) + 0.35 \sum_{t=1}^{T-1} \frac{t}{\sum_{j=1}^{T-1} j}\,\mathrm{CE}(g(h_t), y)"
              />
              <p>
                This lets early steps contribute gentler gradients toward coarse global semantics
                while allowing the final step to focus on fine discrimination.
              </p>
            </DeepDive>
          </section>

          <AblationLab data={ablations} />

          {/* Section 5: Fixed-Point Dynamics */}
          <section className="prose">
            <h2 id="sec-dynamics">Do Looped Vision Models Converge to a Fixed Point?</h2>
            <p className="sidenote-anchor">
              Deep Equilibrium Models (DEQs) treat weight-tied iteration as solving{' '}
              <Tex tex="h^* = f_\theta(h^*, x_0)" />. Even without an explicit implicit-gradient
              solver, we can inspect whether a looped CNN naturally behaves like a contractive map
              by measuring the relative update norm{' '}
              <Tex tex="\|h_t - h_{t-1}\|_2 / \|h_t\|_2" />, cosine alignment to the final state,
              and pairwise <strong>Linear CKA</strong> across iterations.
              <Sidenote title="What is Linear CKA?">
                Centered Kernel Alignment (0 to 1) measures whether two layers organize images into
                similar geometric clusters—invariant to rotations and uniform rescaling. A bright
                lower-right block means the representation has stabilized.
              </Sidenote>
            </p>
          </section>

          <FixedPointDynamics data={act1} />

          {/* Section 6: Act 2 */}
          <section className="prose">
            <h2 id="sec-act2">
              <span className="act-badge">Act 2 · Algorithmic Visual Reasoning</span>
              <br />
              Where Looping Truly Shines: Test-Time Compute Scaling
            </h2>
            <p className="sidenote-anchor">
              If Act 1 was the sober reality check—on natural classification, looping looks largely
              like parameter compression—Act 2 is the <strong>payoff</strong>. Inspired by{' '}
              <em>Deep Thinking</em> (Schwarzschild et al., 2021; Bansal et al., 2022), we train
              three models solely on small <strong>9×9 and 13×13 2D mazes</strong> with a fixed
              training budget of <Tex tex={`T_{\\text{train}} = ${act2?.trainSteps ?? 20}`} /> iterations:
              <Sidenote title="Why mazes defeat fixed CNNs">
                A fixed-depth CNN has a rigid receptive-field radius. When a winding corridor is
                longer than its receptive field, no amount of extra parameters lets it trace start
                to goal in a single forward pass.
              </Sidenote>
            </p>
            <ul>
              <li>
                <strong>Deep Normal CNN:</strong> {act2?.trainSteps ?? 20} distinct residual recall
                blocks—identical FLOPs at <Tex tex="T = T_{\text{train}}" />, ~14× more parameters,
                and a hard depth ceiling at inference.
              </li>
              <li>
                <strong>Looped Recall CNN:</strong> 1 tiny shared residual block (~34K–120K params)
                with raw input concatenation <code>[h_t, x]</code> and <code>GroupNorm</code>,
                trained with <strong>progressive recall loss</strong> so it can be iterated to{' '}
                <code>T = 40, 60, 80, 100</code> at test time.
              </li>
              <li>
                <strong>Looped ViT:</strong> Global self-attention with dynamic 2D sinusoidal
                positional embeddings—contrasting global communication against local
                translation-equivariant convolutions when extrapolating to unseen grid sizes.
              </li>
            </ul>

            <DeepDive title="Why Progressive Recall Training Unlocks OOD Extrapolation">
              <p>
                If you always unroll exactly <Tex tex="T_{\text{train}}" /> steps from{' '}
                <Tex tex="h_0" />, a looped CNN often learns a fragile finite-horizon algorithm
                (“emit the path on step 20”). Following Bansal et al. (2022), on half of all training
                batches we run <Tex tex="n \sim \mathrm{Uniform}(0, T-2)" /> warm-up steps{' '}
                <strong>without gradients</strong>, detach <Tex tex="h_n" />, and backpropagate
                through <Tex tex="k \sim \mathrm{Uniform}(1, 8)" /> additional steps:
              </p>
              <Tex
                display
                tex="h_n = \mathrm{stop\_grad}\!\big(f_\theta^{(n)}(x_0, x)\big), \qquad \mathcal{L}_{\text{prog}} = \mathrm{CE}\!\big(g(f_\theta^{(k)}(h_n, x)),\, y\big)"
              />
              <p>
                This forces every step <Tex tex="f_\theta" /> to make valid local progress (pruning
                dead ends and reinforcing the true path) regardless of how many iterations preceded
                it—turning the network into a scalable fixed-point algorithm.
              </p>
            </DeepDive>
          </section>

          <Act2OodScalingChart data={act2} samplesData={act2Samples} />

          {/* Section 7: Live ONNX Playground */}
          <section className="prose">
            <h2 id="sec-playground">Try It Yourself: Live In-Browser Maze Solver</h2>
            <p className="sidenote-anchor">
              Because our entire looped recall block fits in roughly <strong>~0.4 MB</strong> (or
              even smaller), we split it into three dynamic-spatial-size ONNX graphs (
              <code>stem</code>, <code>step</code>, and <code>head</code>) and run them right inside
              your browser via <code>onnxruntime-web</code>. Edit walls, drag the start/goal cells,
              and compare the looped wave against the fixed-depth CNN in real time.
              <Sidenote title="Try this experiment">
                Generate a <strong>21×21</strong> or <strong>25×25</strong> maze, switch the overlay
                to <strong>Latent Delta</strong>, and watch the update wave crawl down corridors as
                <code>t</code> increases—then raise <strong>Max T</strong> from 16 to 56!
              </Sidenote>
            </p>
          </section>

          <LiveMazePlayground />

          {/* Section 8: Takeaways */}
          <section className="prose">
            <h2 id="sec-takeaways">Practical Takeaways for Builders &amp; Researchers</h2>
            <p>
              Stepping back across both acts, looping a vision architecture is neither magic nor
              mere weight tying—its value depends sharply on the <strong>structure of the task</strong>:
            </p>
            <ul>
              <li>
                <strong>On static recognition (Act 1):</strong> Weight sharing works remarkably well
                as <em>structured compression</em>—preserving accuracy close to a deep unrolled
                baseline with a fraction of the parameters—while offering anytime early exits when
                trained with progressive supervision.
              </li>
              <li>
                <strong>On iterative spatial algorithms (Act 2):</strong> Looping unlocks a genuine
                capability fixed-depth CNNs lack: <strong>test-time compute scaling</strong>. A
                tiny recurrent conv block trained on <code>9×9</code>–<code>13×13</code> mazes
                solves unseen larger grids simply by running more steps—provided you pair it with{' '}
                <code>GroupNorm/LayerNorm</code>, raw-input recall, and progressive detached
                training.
              </li>
              <li>
                <strong>CNN vs. ViT inductive bias flips between acts:</strong> Global attention
                excels when every token should see the whole image immediately, whereas local
                translation-equivariant convolutions excel at length/size extrapolation across
                unseen spatial domains.
              </li>
            </ul>

            {mazeLoop && mazeNorm && mazeVit && (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Act 2 Model</th>
                      <th className="num">Params</th>
                      <th className="num">13×13 (ID) Exact</th>
                      <th className="num">19×19 (OOD) Exact</th>
                      <th className="num">25×25 (OOD) Exact</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[mazeNorm, mazeLoop, mazeVit].map((m) => {
                      const peak = (k: string) => {
                        const e = m.ood[k];
                        if (!e) return '—';
                        return `${(Math.max(...e.results.map((r) => r.exactAcc)) * 100).toFixed(1)}%`;
                      };
                      return (
                        <tr key={m.id} className={m.id === 'maze_cnn_looped' ? 'highlight' : undefined}>
                          <td><strong>{m.label}</strong></td>
                          <td className="num">{(m.params / 1000).toFixed(0)}K</td>
                          <td className="num">{peak('13x13')}</td>
                          <td className="num">{peak('19x19')}</td>
                          <td className="num">{peak('25x25')}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </main>
      </div>

      <footer className="article-footer">
        <div className="footer-inner">
          <div>
            <h4>About This Project</h4>
            <p style={{ margin: 0 }}>
              Built as an open, reproducible educational research study exploring looped vision
              architectures across natural image classification and algorithmic spatial reasoning.
            </p>
          </div>
          <div>
            <h4>Key References</h4>
            <ul style={{ margin: 0, paddingLeft: 16 }}>
              <li>Dehghani et al. (2019), <em>Universal Transformers</em></li>
              <li>Bai et al. (2019), <em>Deep Equilibrium Models</em></li>
              <li>Schwarzschild et al. (2021), <em>Can You Learn an Algorithm?</em></li>
              <li>Bansal et al. (2022), <em>End-to-end Algorithm Synthesis with Recurrent Networks</em></li>
            </ul>
          </div>
          <div>
            <h4>Open Source</h4>
            <p style={{ margin: 0 }}>
              Code, Colab Pro notebooks, Kaggle GPU scripts, and exported ONNX models:{' '}
              <a href={REPO_URL}>{REPO_URL.replace('https://', '')}</a>
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}
