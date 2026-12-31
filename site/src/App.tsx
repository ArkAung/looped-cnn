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
  { id: 'sec-arch', label: 'Architecture and Shapes' },
  { id: 'sec-act1', label: 'Act 1: Natural Vision' },
  { id: 'sec-ablations', label: 'What Breaks Loops' },
  { id: 'sec-dynamics', label: 'Fixed-Point Dynamics' },
  { id: 'sec-act2', label: 'Act 2: Maze Reasoning' },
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
        // Leave section empty if an artifact has not been generated yet.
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
          <strong>Live Preview Mode:</strong> This page is currently displaying short CPU
          smoke-test outputs while full NVIDIA GPU training runs finish. All charts and weights will
          update once the GPU artifacts are committed to <code>main</code>.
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
            Recent research on looped architectures focuses mostly on language models. Here we test
            the same idea on <strong>convolutional networks and vision transformers</strong>,
            comparing standard and weight-shared models on natural photographs (Imagenette) and
            larger-than-training 2D mazes, with live model inference right in the browser.
          </p>

          <div className="byline-bar">
            <div>
              <div className="byline-label">Experiments and Code</div>
              <div className="byline-value">
                <a href={REPO_URL} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Github size={13} /> ArkAung/looped-cnn
                </a>
              </div>
            </div>
            <div>
              <div className="byline-label">Datasets</div>
              <div className="byline-value">Imagenette (128×128) &amp; 2D Mazes (9×9 to 31×31)</div>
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
                {meta?.act1Status === 'gpu_trained' &&
                meta?.act2Status === 'gpu_trained' &&
                meta?.act1AblationsStatus === 'gpu_trained'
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
              A standard deep neural network builds expressive representations by stacking{' '}
              <Tex tex="L" /> separate layers, each with its own learned weights. A{' '}
              <em>looped architecture</em> takes a different approach: it learns a single reusable
              block <Tex tex="f_\theta" /> and feeds the block&apos;s output back into itself{' '}
              <Tex tex="T" /> times in a row. Models such as the Universal Transformer, Huginn, and
              Ouro popularized this idea for language modeling, because reusing one block lets a
              model spend more computation on harder inputs without storing extra parameter matrices.
              <Sidenote title="A quick analogy">
                Picture a normal 8-layer network as an assembly line of 8 different workers, each
                doing one step. A looped network is a single worker who examines the same canvas 8
                times, improving the draft on each pass.
              </Sidenote>
            </p>
            <Tex display tex="h_t = f_\theta(h_{t-1},\; x_0), \qquad t = 1, 2, \dots, T" />
            <p>
              In this equation, <Tex tex="x_0" /> is the initial feature map produced from the input
              image by a small entry network called the <em>stem</em>, and <Tex tex="h_t" /> is the
              hidden representation after <Tex tex="t" /> passes through the shared block. Studying
              this setup in computer vision makes the mechanism unusually concrete because hidden
              states live on a 2D grid. Each convolutional pass combines information from neighboring
              cells, so every extra iteration expands the spatial region that influences a given
              output pixel (its <em>receptive field</em>). On tasks such as tracing a maze, we can
              observe the model&apos;s predicted path and update magnitudes move cell by cell down
              the corridors.
            </p>
            <p>
              Before looking at results, it helps to set up a fair comparison. Comparing a looped
              model only against a shallow 1-layer network can be misleading, because running the
              shared block <Tex tex="T" /> times performs roughly <Tex tex="T" /> times as many
              floating-point operations (FLOPs). Whenever we evaluate a family of models below, we
              include three baselines:
            </p>
            <ul>
              <li>
                <strong>Shallow Normal:</strong> one unique block run once, matching the looped
                model&apos;s small parameter count while using much less compute.
              </li>
              <li>
                <strong>Deep Unrolled:</strong> <Tex tex="T" /> distinct blocks run sequentially,
                matching the looped model&apos;s effective depth and total FLOPs while storing far
                more parameters.
              </li>
              <li>
                <strong>Looped Model:</strong> one shared block (or small shared cell) iterated{' '}
                <Tex tex="T" /> times. It keeps the shallow parameter count, matches the deep
                model&apos;s compute during training, and allows us to run extra iterations{' '}
                <Tex tex="T_{\text{test}} > T_{\text{train}}" /> at inference time.
              </li>
            </ul>
          </section>

          {/* Section 2: Architecture and Shapes */}
          <section className="prose">
            <h2 id="sec-arch">The Shape Problem: Pyramids vs. Loops</h2>
            <p className="sidenote-anchor">
              Looping a Transformer is straightforward because every layer maps a token sequence of
              shape <code>(batch, tokens, channels)</code> back to the exact same shape. Traditional
              convolutional networks such as ResNet and ConvNeXt are built as <em>pyramids</em>: as
              data moves forward through stages, spatial height and width shrink while the number of
              channels doubles. That shape mismatch prevents you from feeding the output of a late
              stage directly back into an early stage.
              <Sidenote title="What is input injection?">
                Input injection (sometimes called <em>recall</em>) concatenates the initial stem
                features <Tex tex="x_0" /> with the current hidden state <Tex tex="h_{t-1}" /> at
                every iteration. This gives the shared block a fresh copy of the original image
                evidence so repeated updates do not drift away from what is actually on screen.
              </Sidenote>
            </p>
            <p>
              To cover the main ways practitioners resolve this shape constraint in vision, we
              compare three architectural families on the same images and resolution:
            </p>
            <ul>
              <li>
                <strong>Isotropic ConvNeXt CNN:</strong> the stem immediately downsamples a{' '}
                <code>128×128</code> image to a fixed <code>16×16</code> grid with 192 channels.
                Every block keeps that exact shape, making it the closest convolutional counterpart
                to a looped Transformer. We test a 1-block shallow model, an 8-block deep model, a
                1-block looped model run 8 times (<code>1×8</code>), and a 2-block cell looped 4
                times (<code>2×4</code>).
              </li>
              <li>
                <strong>Pyramidal Per-Stage ResNet:</strong> keeps three shrinking spatial stages
                (<code>32×32</code>, <code>16×16</code>, and <code>8×8</code>). The normal model
                uses 4 distinct residual blocks per stage (12 blocks total), while the looped model
                learns 1 shared block per stage and applies it 4 times inside that stage.
              </li>
              <li>
                <strong>Isotropic Vision Transformer (ViT):</strong> splits the{' '}
                <code>128×128</code> image into <code>8×8</code> patches, giving a sequence of{' '}
                <code>16×16 = 256</code> tokens with global self-attention. Using the same{' '}
                <code>16×16</code> layout lets us compare local convolutions and global attention on
                equal footing.
              </li>
            </ul>
          </section>

          <InteractiveUnroller />

          {/* Section 3: Act 1 */}
          <section className="prose">
            <h2 id="sec-act1">
              <span className="act-badge">Act 1 · Natural Image Classification</span>
              <br />
              How Much Does Weight Sharing Save on Real Photos?
            </h2>
            <p className="sidenote-anchor">
              Our first set of experiments tests all eight models on <strong>Imagenette</strong>, a
              subset of 10 distinct ImageNet classes (such as tench, church, parachute, and garbage
              truck) resized to <code>128×128</code> pixels. Every looped isotropic model is trained
              with <em>progressive supervision</em>, which means we attach the shared classifier head
              to every loop step <Tex tex="t = 1 \dots 8" /> during training so intermediate states
              learn to represent meaningful class scores rather than arbitrary scratchpad values.
              <Sidenote title="Why Imagenette?">
                Small 32×32 datasets like CIFAR are fast to train, but their thumbnails make spatial
                activation overlays hard to read. Using 128×128 photographs keeps training fast on a
                single GPU while leaving enough spatial detail to inspect what each model focuses on.
              </Sidenote>
            </p>
          </section>

          <Act1ParetoExplorer data={act1} />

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
                <Callout title="Empirical Summary for Act 1">
                  Within the isotropic CNN family, looping a single shared block 8 times lowers the
                  parameter count from <strong>{(mDeep.params / 1e6).toFixed(2)}M</strong> to{' '}
                  <strong>{(mLoop.params / 1e6).toFixed(2)}M</strong> while keeping FLOPs equal. The
                  looped CNN achieves <strong>{(mLoop.bestValAcc * 100).toFixed(1)}%</strong>{' '}
                  validation accuracy, compared with{' '}
                  <strong>{(mDeep.bestValAcc * 100).toFixed(1)}%</strong> for the deep unrolled
                  baseline and <strong>{(mShallow.bestValAcc * 100).toFixed(1)}%</strong> for the
                  shallow 1-block model.
                  {mPyrNorm && mPyrLoop && (
                    <>
                      {' '}In the pyramidal ResNet family, per-stage weight sharing shrinks
                      parameters from <strong>{(mPyrNorm.params / 1e6).toFixed(2)}M</strong> to{' '}
                      <strong>{(mPyrLoop.params / 1e6).toFixed(2)}M</strong>, reaching{' '}
                      <strong>{(mPyrLoop.bestValAcc * 100).toFixed(1)}%</strong> versus{' '}
                      <strong>{(mPyrNorm.bestValAcc * 100).toFixed(1)}%</strong> for the unshared
                      ResNet.
                    </>
                  )}
                  {mVitDeep && mVitLoop && (
                    <>
                      {' '}For Vision Transformers, the looped ViT reaches{' '}
                      <strong>{(mVitLoop.bestValAcc * 100).toFixed(1)}%</strong> versus{' '}
                      <strong>{(mVitDeep.bestValAcc * 100).toFixed(1)}%</strong> for the deep ViT
                      with {(mVitDeep.params / Math.max(mVitLoop.params, 1)).toFixed(1)}× fewer
                      parameters.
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
              If you take a conventional CNN block and wrap it in a loop, performance often drops
              for reasons that have little to do with parameter capacity. We isolated three common
              design choices in our ablation suite, changing one component at a time while holding
              the rest of the isotropic ConvNeXt architecture fixed.
              <Sidenote title="Why BatchNorm struggles">
                <code>BatchNorm2d</code> keeps a single running average of channel mean and variance
                to normalize features at evaluation time. Inside a loop, step 1 may contain mostly
                low-level edge detectors while step 8 contains higher-level object features, so one
                shared set of statistics cannot fit both distributions well.
              </Sidenote>
            </p>
            <ol>
              <li>
                <strong>Normalization choice (BatchNorm vs. LayerNorm):</strong> Because shared{' '}
                <code>BatchNorm2d</code> merges statistics across every loop step, activation scales
                can shift across iterations and hurt validation accuracy. Replacing it with{' '}
                <code>LayerNorm2d</code> or <code>GroupNorm</code> normalizes each sample
                independently without maintaining running averages across time.
              </li>
              <li>
                <strong>Input injection (with vs. without <Tex tex="x_0" />):</strong> If a looped
                block receives only its previous hidden state <Tex tex="h_{t-1}" />, fine details
                from the original image have to survive every single residual update. Concatenating
                the stem tensor <Tex tex="x_0" /> at each step gives the block persistent access to
                the input, which helps stabilize deeper iterations.
              </li>
              <li>
                <strong>Supervision and step embeddings:</strong> Applying the training loss only at
                the final iteration <Tex tex="t = T" /> means earlier steps are never encouraged to
                produce readable class predictions, which prevents early exiting. Conversely, adding
                a learned step vector <Tex tex="e_t" /> lets the block specialize for each iteration
                index, though it binds the model to step indices seen during training and can reduce
                reliability when evaluating past <Tex tex="T_{\text{train}}" />.
              </li>
            </ol>

            <DeepDive title="Exact Progressive Loss Formulation (Act 1)">
              <p>
                For isotropic looped models, we pass the intermediate hidden state{' '}
                <Tex tex="h_t" /> through the shared classification head <Tex tex="g" /> at every
                step <Tex tex="t = 1 \dots T" />. We weight the final step most heavily and give
                earlier steps linearly increasing weights so later steps contribute stronger
                gradients while early steps still learn useful representations:
              </p>
              <Tex
                display
                tex="\mathcal{L}_{\text{Act1}} = 0.65\,\mathrm{CE}(g(h_T), y) + 0.35 \sum_{t=1}^{T-1} \frac{t}{\sum_{j=1}^{T-1} j}\,\mathrm{CE}(g(h_t), y)"
              />
              <p>
                Here <Tex tex="\mathrm{CE}" /> denotes cross-entropy loss with label smoothing of
                0.1.
              </p>
            </DeepDive>
          </section>

          <AblationLab data={ablations} />

          {/* Section 5: Fixed-Point Dynamics */}
          <section className="prose">
            <h2 id="sec-dynamics">Do Looped Vision Models Settle Into a Fixed Point?</h2>
            <p className="sidenote-anchor">
              A natural way to understand repeated application of a single function{' '}
              <Tex tex="h_t = f_\theta(h_{t-1}, x_0)" /> is to borrow tools from dynamical systems.
              In Deep Equilibrium Models, iteration aims to reach a <em>fixed point</em>{' '}
              <Tex tex="h^* = f_\theta(h^*, x_0)" /> where running another pass leaves the state
              almost unchanged. Even without an explicit equilibrium solver, we can check whether a
              standard looped CNN or ViT approaches a steady state by plotting three diagnostics
              across iterations: the relative step difference{' '}
              <Tex tex="\|h_t - h_{t-1}\|_2 / \|h_t\|_2" />, cosine similarity to the final state,
              and pairwise <strong>Linear CKA</strong> across steps.
              <Sidenote title="What is Linear CKA?">
                Centered Kernel Alignment (CKA) compares two layers by asking whether they group a
                batch of images in similar geometric relationships. It ranges from 0 (unrelated) to
                1 (identical up to rotation and uniform scaling). A bright square in the bottom
                right means later iterations are producing very similar representations.
              </Sidenote>
            </p>
          </section>

          <FixedPointDynamics data={act1} />

          {/* Section 6: Act 2 */}
          <section className="prose">
            <h2 id="sec-act2">
              <span className="act-badge">Act 2 · Algorithmic Visual Reasoning</span>
              <br />
              Scaling Compute at Test Time on 2D Mazes
            </h2>
            <p className="sidenote-anchor">
              On static image recognition in Act 1, looping mainly serves as parameter compression
              with early-exit flexibility. To see why researchers are excited about looped models
              for <em>test-time compute scaling</em>, we need a task where extra iterations solve
              harder problems that a fixed-depth network cannot finish in one pass. Following the{' '}
              <em>Deep Thinking</em> line of work (Schwarzschild et al., 2021; Bansal et al., 2022),
              we train three models strictly on small <strong>9×9 and 13×13 2D mazes</strong> with a
              training depth of <Tex tex={`T_{\\text{train}} = ${act2?.trainSteps ?? 20}`} /> steps,
              and then evaluate them on larger <strong>19×19, 25×25, and 31×31 mazes</strong>.
              <Sidenote title="Why maze size exposes fixed depth">
                In a convolutional network, every 3×3 layer shifts information by at most one grid
                cell in each direction. A fixed-depth CNN therefore has a maximum communication
                distance. When a winding maze path exceeds that distance, extra parameters in the
                same fixed number of layers cannot bridge the gap from start to goal.
              </Sidenote>
            </p>
            <p>
              Every maze is represented as a 3-channel grid: channel 0 marks open corridors versus
              walls, channel 1 marks the start cell, and channel 2 marks the goal cell. The target
              is a binary mask over the grid indicating the unique shortest path. We measure both{' '}
              <em>exact-match accuracy</em> (every single cell in the maze must be classified
              correctly) and <em>path F1 score</em> (cell-level overlap between predicted and true
              path pixels). All three architectures are trained on the same mazes:
            </p>
            <ul>
              <li>
                <strong>Deep Normal CNN:</strong> {act2?.trainSteps ?? 20} distinct residual recall
                blocks. It matches the looped CNN&apos;s FLOPs at{' '}
                <Tex tex={`T = ${act2?.trainSteps ?? 20}`} />, stores many more parameters, and
                cannot run additional layers at test time.
              </li>
              <li>
                <strong>Looped Recall CNN:</strong> a single shared residual block using{' '}
                <code>GroupNorm</code> and raw-input concatenation <code>[hₜ, x]</code> at every
                step. At evaluation time, we can iterate it up to <code>T = 100</code> times so
                information propagates farther down longer corridors.
              </li>
              <li>
                <strong>Looped ViT:</strong> a single shared Transformer block with dynamic 2D
                sinusoidal positional embeddings, allowing it to run on arbitrary grid sizes. Because
                self-attention connects every cell to every other cell in one step, this comparison
                shows how global attention behaves versus local convolutions when grid sizes grow
                past training.
              </li>
            </ul>

            <DeepDive title="Why Progressive Recall Training Helps Extrapolation">
              <p>
                When a looped network always trains by running exactly{' '}
                <Tex tex="T_{\text{train}}" /> steps from start to finish, it can learn a procedure
                tied to that exact step count (such as waiting until step 20 to emit the path).
                Following Bansal et al. (2022), on half of all training batches we first run a
                random number of warm-up iterations <Tex tex="n \sim \mathrm{Uniform}(0, T-2)" />{' '}
                with gradients turned off, detach <Tex tex="h_n" />, and backpropagate only through{' '}
                <Tex tex="k \sim \mathrm{Uniform}(1, 8)" /> subsequent steps:
              </p>
              <Tex
                display
                tex="h_n = \mathrm{stop\_grad}\!\big(f_\theta^{(n)}(x_0, x)\big), \qquad \mathcal{L}_{\text{prog}} = \mathrm{CE}\!\big(g(f_\theta^{(k)}(h_n, x)),\, y\big)"
              />
              <p>
                Training from arbitrary intermediate states encourages the shared block to learn a
                consistent local update rule, pruning dead ends and reinforcing the true corridor
                regardless of how many steps have already run. That makes running additional steps
                at test time much more effective.
              </p>
            </DeepDive>
          </section>

          <Act2OodScalingChart data={act2} samplesData={act2Samples} />

          {mazeLoop && mazeNorm && mazeVit && (
            <section className="prose">
              <Callout title="Empirical Summary for Act 2 (Tesla T4)">
                Both convolutional models reach <strong>100.0% exact match</strong> on the training
                grid sizes (<code>9×9</code> and <code>13×13</code>), even though the looped recall
                CNN stores <strong>133K parameters</strong> versus <strong>2.28M parameters</strong>{' '}
                for the fixed-depth 20-layer CNN (about 17 times fewer weights). On unseen larger
                mazes, the fixed-depth CNN falls to <strong>68.5%</strong> on <code>19×19</code>,{' '}
                <strong>27.0%</strong> on <code>25×25</code>, and <strong>7.0%</strong> on{' '}
                <code>31×31</code>. Running the looped CNN for more iterations pushes exact-match
                accuracy up to <strong>92.5%</strong> on <code>19×19</code> (<code>T = 40</code>),{' '}
                <strong>66.5%</strong> on <code>25×25</code> (<code>T = 80</code>), and{' '}
                <strong>31.0%</strong> on <code>31×31</code> (<code>T = 100</code>). Notice two
                useful caveats visible in Figure 6: first, accuracy can soften slightly after
                passing the peak iteration count (for example, <code>19×19</code> moves from 92.5%
                at <code>T = 40</code> to 89.0% at <code>T = 100</code>); second, the compact looped
                ViT (52K parameters) reaches 30.5% on <code>9×9</code>, 2.0% on <code>13×13</code>,
                and 0.0% on larger grids, showing how strongly local convolutional bias matters when
                learning a grid-traversal algorithm.
              </Callout>
            </section>
          )}

          {/* Section 7: Live ONNX Playground */}
          <section className="prose">
            <h2 id="sec-playground">Try It Yourself: Live In-Browser Maze Solver</h2>
            <p className="sidenote-anchor">
              Because the looped recall CNN reuses one compact block, we can export it as three
              small ONNX files (<code>stem</code>, <code>step</code>, and <code>head</code>) with
              dynamic height and width dimensions, and execute them directly in your browser using{' '}
              <code>onnxruntime-web</code> (WebAssembly). Nothing is sent to a server. You can
              generate a new maze, draw or erase walls, move the start or goal cell, and compare the
              looped model step by step against the fixed-depth baseline.
              <Sidenote title="Suggested experiment">
                Select a <strong>21×21</strong> or <strong>25×25</strong> maze, switch the overlay
                to <strong>Latent Delta</strong>, and press <strong>Solve Live</strong>. Watch how
                the regions of active change travel along corridors, then increase{' '}
                <strong>Max T</strong> from 16 to 56 to observe whether extra iterations improve the
                predicted path.
              </Sidenote>
            </p>
          </section>

          <LiveMazePlayground />

          {/* Section 8: Takeaways */}
          <section className="prose">
            <h2 id="sec-takeaways">Practical Takeaways for Builders and Researchers</h2>
            <p>
              Taken together, the two sets of experiments show that looped vision architectures are
              most useful when their inductive bias matches the computation the task requires:
            </p>
            <ul>
              <li>
                <strong>For natural image recognition (Act 1):</strong> Weight sharing works well as
                a way to shrink parameter storage while keeping accuracy near a deeper unrolled
                model at equal FLOPs. Pairing looping with progressive supervision also gives you
                usable early predictions at smaller step counts when compute budgets vary.
              </li>
              <li>
                <strong>For iterative spatial reasoning (Act 2):</strong> Looping enables genuine
                test-time compute scaling. Unlike a fixed-depth network whose spatial reach is
                locked during training, a looped recall CNN trained on small mazes can run extra
                iterations on larger mazes at inference time, provided it uses sample-independent
                normalization (<code>GroupNorm</code> or <code>LayerNorm</code>), input injection,
                and progressive detached training.
              </li>
              <li>
                <strong>Convolutions and attention trade off differently across tasks:</strong>{' '}
                Global self-attention lets a ViT gather distant context in fewer iterations on a
                fixed image grid, while local translation-equivariant convolutions naturally handle
                unseen spatial sizes when algorithms must generalize beyond the training grid.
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
                        if (!e) return 'N/A';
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
              An open, reproducible study comparing standard and looped vision architectures on
              natural image classification and algorithmic spatial reasoning.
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
