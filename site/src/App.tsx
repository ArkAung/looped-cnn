import React, { useEffect, useState } from 'react';
import { ExternalLink, Github } from 'lucide-react';
import {
  Act1AblationsData,
  Act1BenchmarksData,
  Act1InternalsData,
  Act2MazesData,
  Act2SamplesData,
  MetaData,
} from './types/data';
import { Callout, DeepDive, Sidenote } from './components/Layout';
import { Tex } from './components/Math';
import { HeroLoopCanvas } from './components/HeroLoopCanvas';
import { InteractiveUnroller } from './components/InteractiveUnroller';
import { LoopAnatomyAndFilters } from './components/LoopAnatomyAndFilters';
import { InternalsMicroscope } from './components/InternalsMicroscope';
import { LoopingMoreExplorer } from './components/LoopingMoreExplorer';
import { Act1ParetoExplorer } from './components/Act1ParetoExplorer';
import { AblationLab } from './components/AblationLab';
import { FixedPointDynamics } from './components/FixedPointDynamics';
import { Act2OodScalingChart } from './components/Act2OodScalingChart';
import { LiveMazePlayground } from './components/LiveMazePlayground';

const TOC_ITEMS = [
  { id: 'sec-intro', label: '01 · Why Loop Vision?' },
  { id: 'sec-anatomy', label: '02 · Anatomy & Filters' },
  { id: 'sec-microscope', label: '03 · Activation Microscope' },
  { id: 'sec-looping-more', label: '04 · Looping More (t=1..24)' },
  { id: 'sec-families', label: '05 · Vision Family Benchmarks' },
  { id: 'sec-ablations', label: '06 · Ablations & Dynamics' },
  { id: 'sec-mazes', label: '07 · Case Study: 2D Mazes' },
  { id: 'sec-takeaways', label: '08 · Practical Takeaways' },
];

const REPO_URL = 'https://github.com/ArkAung/looped-cnn';
const COLAB_BASE = 'https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks';

export default function App() {
  const [meta, setMeta] = useState<MetaData | null>(null);
  const [act1, setAct1] = useState<Act1BenchmarksData | null>(null);
  const [internals, setInternals] = useState<Act1InternalsData | null>(null);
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
        // Leave section in loading state if artifact is not committed yet.
      }
    };
    loadJson<MetaData>('meta.json', setMeta);
    loadJson<Act1BenchmarksData>('act1_benchmarks.json', setAct1);
    loadJson<Act1InternalsData>('act1_internals.json', setInternals);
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

  const allGpu =
    meta?.act1Status === 'gpu_trained' &&
    meta?.act1AblationsStatus === 'gpu_trained' &&
    meta?.act1InternalsStatus === 'gpu_trained' &&
    meta?.act2Status === 'gpu_trained';

  const anySmoke =
    meta?.act1Status === 'smoke' ||
    meta?.act1AblationsStatus === 'smoke' ||
    meta?.act1InternalsStatus === 'smoke' ||
    meta?.act2Status === 'smoke';

  const findAct1 = (id: string) => act1?.models.find((m) => m.id === id);
  const mShallow = findAct1('iso_cnn_shallow');
  const mDeep = findAct1('iso_cnn_deep');
  const mLoop = findAct1('iso_cnn_looped_1x8');
  const mPyrNorm = findAct1('pyr_resnet_normal');
  const mPyrLoop = findAct1('pyr_resnet_looped');
  const mVitDeep = findAct1('vit_deep');
  const mVitLoop = findAct1('vit_looped');

  const findAbl = (id: string) => ablations?.ablations.find((a) => a.id === id);
  const ablBase = findAbl('abl_baseline_ln_inj_prog');
  const ablBn = findAbl('abl_batchnorm_trap');
  const ablNoInj = findAbl('abl_no_input_injection');
  const ablFinal = findAbl('abl_final_loss_only');
  const ablStep = findAbl('abl_step_embed');

  const mazeNorm = act2?.models.find((m) => m.id === 'maze_cnn_normal');
  const mazeLoop = act2?.models.find((m) => m.id === 'maze_cnn_looped');
  const mazeVit = act2?.models.find((m) => m.id === 'maze_vit_looped');

  const intCnn = internals?.loopingMore['iso_cnn_looped_1x8'];
  const intVit = internals?.loopingMore['vit_looped'];
  const cnnBal = internals?.filters.cnnInjectionBalance;
  const vitBal = internals?.filters.vitInjectionBalance;

  return (
    <div>
      {!allGpu && meta && (
        <div className="smoke-banner">
          <strong>Training Status:</strong>{' '}
          {anySmoke
            ? 'Some figures currently display short CPU smoke-test outputs while full Tesla T4 GPU runs finish and commit to main.'
            : 'Full Tesla T4 GPU artifacts are actively finishing for the remaining Act 1 internals and benchmark sections.'}
        </div>
      )}

      {/* Archival Monograph Masthead */}
      <header className="article-header">
        <div className="header-inner">
          <div className="masthead-grid">
            <div>
              <div className="eyebrow">Visual Field Guide · Looped Architectures</div>
              <h1 className="article-title">
                Depth Through Time: Inside Looped Vision Models
              </h1>
              <p className="article-subtitle">
                Recent interest in looped Transformers has centered on language models. This
                interactive guide opens up the internals of <strong>looped Vision Transformers</strong>{' '}
                and <strong>looped Convolutional Networks</strong>: what their learned filters look
                like, how individual feature channels and attention maps change on every pass, and
                what actually happens when you keep looping past training depth.
              </p>
            </div>
            <HeroLoopCanvas />
          </div>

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
              <div className="byline-label">Primary Dataset</div>
              <div className="byline-value">Imagenette (128×128, 10 classes)</div>
            </div>
            <div>
              <div className="byline-label">Colab Pro Notebooks</div>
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
              <div className="byline-label">Experiment Status</div>
              <div className="byline-value">
                {allGpu
                  ? `All GPU-Trained (${meta?.act1Hardware ?? 'Tesla T4'})`
                  : meta?.act1AblationsStatus === 'gpu_trained' && meta?.act2Status === 'gpu_trained'
                    ? 'Ablations & Act 2 on T4; Act 1 finalizing'
                    : 'Loading telemetry...'}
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
          {/* 01 · Introduction */}
          <section className="prose">
            <h2 id="sec-intro" className="first-section">
              <span className="section-index">Section 01</span>
              <br />
              Why Loop a Vision Model?
            </h2>
            <p className="sidenote-anchor">
              A standard deep neural network builds expressive representations by stacking{' '}
              <Tex tex="L" /> distinct layers, each with its own learned weights. A{' '}
              <em>looped architecture</em> trains a single reusable block <Tex tex="f_\theta" /> and
              applies that same block <Tex tex="T" /> times in sequence. Work such as Universal
              Transformers, Huginn, and Ouro revived this idea for language modeling because reusing
              one parameter matrix lets a network spend additional computation on harder inputs
              without increasing checkpoint size.
              <Sidenote title="A plain analogy">
                Picture an 8-layer network as an assembly line of 8 specialists, each inspecting an
                image once. A looped network is a single specialist who returns to the same canvas
                8 times, refining the draft with each pass.
              </Sidenote>
            </p>
            <Tex display tex="h_t = f_\theta(h_{t-1},\; x_0), \qquad t = 1, 2, \dots, T" />
            <p>
              Here <Tex tex="x_0" /> is the initial 2D feature grid produced from the raw photograph
              by a small entry layer called the <em>stem</em>, and <Tex tex="h_t" /> is the hidden
              state after <Tex tex="t" /> passes through the shared block. Vision gives us a clear
              window into how this recursion works because every hidden state keeps its spatial
              height and width. We can render the learned filters directly, follow individual
              channels as they sharpen across iterations, and click any image patch in a looped
              Vision Transformer to watch its attention weights reorganize from step 1 to step 16.
            </p>
            <p>
              Whenever you test a looped model against a standard network, the comparison needs to
              control for compute. Running one shared block 8 times executes roughly 8 times as many
              floating-point operations (FLOPs) as running it once. Across every family in this
              guide, we compare three designs side by side:
            </p>
            <ul>
              <li>
                <strong>Shallow Normal:</strong> one unique block executed once, matching the looped
                model&apos;s compact parameter count while using far fewer FLOPs.
              </li>
              <li>
                <strong>Deep Unrolled:</strong> <Tex tex="T" /> distinct blocks executed in sequence,
                matching the looped model&apos;s effective depth and total compute while storing far
                more parameters.
              </li>
              <li>
                <strong>Looped Model:</strong> one shared block (or small shared cell) iterated{' '}
                <Tex tex="T" /> times. It keeps the shallow parameter count, matches the deep
                baseline&apos;s FLOPs during training, and lets us vary the loop budget{' '}
                <Tex tex="T_{\text{test}}" /> freely at inference time.
              </li>
            </ul>
            <p>
              One small structural constraint separates Transformers from classical convolutional
              networks. A Vision Transformer keeps the same sequence shape from its first layer to
              its last, so feeding a block&apos;s output back into its input requires no resizing.
              Traditional CNNs such as ResNet shrink spatial height and width across stages while
              doubling channels, so a late stage cannot feed directly back into an early stage. In
              Figure 1, you can unroll three ways researchers make looping work in vision: an{' '}
              <strong>isotropic ConvNeXt CNN</strong> that keeps a fixed <code>16×16</code> grid, a{' '}
              <strong>pyramidal ResNet</strong> that loops inside each spatial stage, and an{' '}
              <strong>isotropic Vision Transformer</strong> over 256 patches.
            </p>
          </section>

          <InteractiveUnroller />

          {/* 02 · Anatomy & Learned Filters */}
          <section className="prose">
            <h2 id="sec-anatomy">
              <span className="section-index terracotta">Section 02 · Internals</span>
              <br />
              Inside One Loop: Block Anatomy and Learned Filters
            </h2>
            <p className="sidenote-anchor">
              Before watching a full photograph evolve over 16 iterations, it helps to open the
              single block that performs every update. Both our looped ConvNeXt CNN and our looped
              Vision Transformer share two stabilizing mechanisms. First, they use{' '}
              <em>input injection</em> (sometimes called recall): at every step, the block
              concatenates the previous hidden state <Tex tex="h_{t-1}" /> with the original stem
              features <Tex tex="x_0" /> before projecting back down. That prevents repeated residual
              updates from losing fine details of the raw photograph. Second, they apply{' '}
              <em>LayerScale</em>, a learned vector <Tex tex="\gamma" /> initialized to a small value
              that scales each residual update before adding it back to the state.
              <Sidenote title="Why LayerScale matters">
                When the same block runs 8 or 16 times in a row, even a slightly oversized update
                compounds across steps. Small learned <Tex tex="\gamma" /> values keep each pass
                closer to a smooth incremental correction.
              </Sidenote>
            </p>
            <p>
              What happens inside the filter weights themselves when one block has to play the role
              of both an early layer and a late layer? In a standard 8-layer CNN, early layers
              learn oriented edge detectors and late layers combine those edges into object parts.
              In a looped CNN, the exact same <code>5×5</code> depthwise kernels apply at step 1,
              step 4, and step 8. Inspecting the real learned weights below lets you see the exact
              spatial patterns the optimizer settled on, as well as the learned norm ratio between
              recycled memory (<Tex tex="h_{t-1}" />) and fresh input recall (<Tex tex="x_0" />).
            </p>
          </section>

          <LoopAnatomyAndFilters data={internals} />

          {/* 03 · Deep Activation Microscope */}
          <section className="prose">
            <h2 id="sec-microscope">
              <span className="section-index terracotta">Section 03 · Internals</span>
              <br />
              Watching the Internals Loop: Activations, Channels, and Attention
            </h2>
            <p className="sidenote-anchor">
              A common question about looped networks is whether repeated passes actually change the
              representation in structured ways, or whether the model solves the image on step 1 and
              spends steps 2 through 8 coasting. Figure 3 places both trained looped models under a
              four-lens microscope on 8 real validation photographs from Imagenette. Any tile
              labeled <code>flip</code> marks an actual image where the model guessed the wrong
              class on step 1 and switched to the correct class by step 8.
              <Sidenote title="Four ways to look inside">
                <strong>Spatial Map</strong> overlays activation energy or step-to-step change onto
                the image. <strong>Feature Channels</strong> shows 8 individual hidden channels
                changing shape across time. <strong>Click-to-Attend</strong> and{' '}
                <strong>Per-Head Maps</strong> expose how the looped ViT routes global context.
              </Sidenote>
            </p>
            <p>
              Try switching to <strong>Edit Delta</strong> inside the Spatial Map lens first: this
              plots <Tex tex="\|h_t - h_{t-1}\|_2" />, which highlights the exact image regions the
              shared block is actively rewriting on iteration <Tex tex="t" />. Then switch to{' '}
              <strong>Feature Channels</strong> to watch individual channels brighten over the
              subject and fade over flat background sky. Finally, select the{' '}
              <strong>Looped ViT</strong> and click different patches on the photo under{' '}
              <strong>Click-to-Attend</strong>. Because self-attention connects every token to every
              other token on every step, clicking a patch on the object&apos;s edge lets you see
              whether attention gathers global context immediately at step 1 or sharpens onto the
              same object as the loop progresses.
            </p>
          </section>

          <InternalsMicroscope data={internals} />

          {/* 04 · What Looping More Means */}
          <section className="prose">
            <h2 id="sec-looping-more">
              <span className="section-index ochre">Section 04 · Extrapolation</span>
              <br />
              What Does &ldquo;Looping More&rdquo; Actually Mean?
            </h2>
            <p className="sidenote-anchor">
              During training, both looped models always stop at <Tex tex="T_{\text{train}} = 8" />{' '}
              iterations. Because no weights depend on the step number, nothing stops us from
              unrolling the exact same block for 12, 16, or 24 steps at evaluation time. Readers
              often expect extra loops to either keep improving accuracy forever or crash right
              after step 8. Real behavior on natural photos sits between those extremes.
              <Sidenote title="Accuracy can hide churn">
                Even if overall accuracy moves by only 0.2% between step 8 and step 16, individual
                images can still trade places. The Mind-Change Breakdown counts both newly fixed
                images and newly broken ones.
              </Sidenote>
            </p>
            <p>
              To separate genuine refinement from wishful thinking, Figure 4 tracks three full
              validation curves from <code>t = 1</code> to <code>t = 24</code>: top-1 accuracy,
              average prediction entropy (how uncertain the softmax probabilities remain), and the
              class flip rate (how many images change their top-1 label from one step to the next).
              The shaded amber band marks iterations past <code>T_train = 8</code> that the model
              never encountered during optimization.
            </p>
          </section>

          <LoopingMoreExplorer data={internals} />

          {intCnn && intVit && (
            <section className="prose">
              <Callout title={`Empirical Summary: Looping From t = 1 to ${intCnn.steps[intCnn.steps.length - 1]}`}>
                Across all <strong>{intCnn.numVal.toLocaleString()}</strong> validation images, the
                looped ConvNeXt CNN improves from{' '}
                <strong>{(intCnn.accuracy[0] * 100).toFixed(1)}%</strong> at <code>t = 1</code> to{' '}
                <strong>{(intCnn.accuracy[7] * 100).toFixed(1)}%</strong> at <code>t = 8</code>{' '}
                (fixing <strong>{intCnn.transitions_1_to_8.wrongToRight}</strong> early mistakes
                while breaking <strong>{intCnn.transitions_1_to_8.rightToWrong}</strong>), then
                reaches <strong>{(intCnn.accuracy[intCnn.accuracy.length - 1] * 100).toFixed(1)}%</strong>{' '}
                at <code>t = {intCnn.steps[intCnn.steps.length - 1]}</code> (
                <strong>+{intCnn.transitions_8_to_24.wrongToRight}</strong> fixed and{' '}
                <strong>-{intCnn.transitions_8_to_24.rightToWrong}</strong> broken past training
                depth). The looped ViT climbs from{' '}
                <strong>{(intVit.accuracy[0] * 100).toFixed(1)}%</strong> at <code>t = 1</code> to{' '}
                <strong>{(intVit.accuracy[7] * 100).toFixed(1)}%</strong> at <code>t = 8</code>{' '}
                (<strong>+{intVit.transitions_1_to_8.wrongToRight}</strong> fixed and{' '}
                <strong>-{intVit.transitions_1_to_8.rightToWrong}</strong> broken) and finishes at{' '}
                <strong>{(intVit.accuracy[intVit.accuracy.length - 1] * 100).toFixed(1)}%</strong>{' '}
                at <code>t = {intVit.steps[intVit.steps.length - 1]}</code> (
                <strong>+{intVit.transitions_8_to_24.wrongToRight}</strong> fixed and{' '}
                <strong>-{intVit.transitions_8_to_24.rightToWrong}</strong> broken).
                {cnnBal && vitBal && (
                  <>
                    {' '}Inside the trained input-injection layer, the looped CNN assigns{' '}
                    <strong>{(cnnBal.x0Share * 100).toFixed(1)}%</strong> of its weight norm to the
                    fresh stem features <Tex tex="x_0" />, while the looped ViT assigns{' '}
                    <strong>{(vitBal.x0Share * 100).toFixed(1)}%</strong> to fresh patch embeddings.
                  </>
                )}
              </Callout>
            </section>
          )}

          {/* 05 · Vision Family Benchmarks */}
          <section className="prose">
            <h2 id="sec-families">
              <span className="section-index">Section 05 · Act 1 Benchmarks</span>
              <br />
              How Looped Models Compare Across Three Vision Families
            </h2>
            <p>
              With the internal mechanics visible, we can step back and ask how much weight sharing
              costs or saves across complete model families on <strong>Imagenette</strong> (10
              distinct ImageNet classes at <code>128×128</code> resolution). Every isotropic looped
              model uses <em>progressive supervision</em>, meaning the shared classification head is
              applied at every iteration <Tex tex="t = 1 \dots 8" /> during training so intermediate
              states learn calibrated class scores. That lets you exit early at step 3 or step 4 if
              you need lower latency, or run all 8 steps for full accuracy.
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
                <Callout title={`Empirical Summary for Act 1 (${act1.hardware}, ${act1.epochs} epochs)`}>
                  In the isotropic ConvNeXt family, looping one shared block 8 times cuts parameters
                  from <strong>{(mDeep.params / 1e6).toFixed(2)}M</strong> to{' '}
                  <strong>{(mLoop.params / 1e6).toFixed(2)}M</strong> (
                  {(mDeep.params / Math.max(mLoop.params, 1)).toFixed(1)}× smaller) while matching
                  FLOPs. It reaches <strong>{(mLoop.bestValAcc * 100).toFixed(1)}%</strong> best
                  validation accuracy, compared with{' '}
                  <strong>{(mDeep.bestValAcc * 100).toFixed(1)}%</strong> for the 8-block unrolled
                  model and <strong>{(mShallow.bestValAcc * 100).toFixed(1)}%</strong> for the
                  1-block shallow baseline.
                  {mPyrNorm && mPyrLoop && (
                    <>
                      {' '}In the pyramidal ResNet family, per-stage weight sharing lowers
                      parameters from <strong>{(mPyrNorm.params / 1e6).toFixed(2)}M</strong> to{' '}
                      <strong>{(mPyrLoop.params / 1e6).toFixed(2)}M</strong>, reaching{' '}
                      <strong>{(mPyrLoop.bestValAcc * 100).toFixed(1)}%</strong> versus{' '}
                      <strong>{(mPyrNorm.bestValAcc * 100).toFixed(1)}%</strong> for the unshared
                      ResNet.
                    </>
                  )}
                  {mVitDeep && mVitLoop && (
                    <>
                      {' '}Among Vision Transformers, the looped ViT achieves{' '}
                      <strong>{(mVitLoop.bestValAcc * 100).toFixed(1)}%</strong> with{' '}
                      <strong>{(mVitLoop.params / 1e6).toFixed(2)}M</strong> parameters, compared
                      with <strong>{(mVitDeep.bestValAcc * 100).toFixed(1)}%</strong> at{' '}
                      <strong>{(mVitDeep.params / 1e6).toFixed(2)}M</strong> parameters for the
                      8-block deep ViT.
                    </>
                  )}
                </Callout>
              )}
            </section>
          )}

          {/* 06 · Ablations & Fixed-Point Dynamics */}
          <section className="prose">
            <h2 id="sec-ablations">
              <span className="section-index viridian">Section 06 · Stability &amp; Geometry</span>
              <br />
              What Breaks Naive Loops, and Do States Settle Into a Fixed Point?
            </h2>
            <p className="sidenote-anchor">
              Wrapping an existing CNN block in a loop often underperforms for reasons unrelated to
              parameter count. We isolated four common design choices while holding the rest of the
              isotropic ConvNeXt model constant: normalization type, input injection, progressive
              supervision, and learned step embeddings.
              <Sidenote title="Why BatchNorm breaks">
                <code>BatchNorm2d</code> tracks one running mean and variance across all steps.
                Because step 1 holds low-level edge patterns while step 8 holds high-level class
                features, a single averaged statistic fits neither iteration cleanly.
              </Sidenote>
            </p>
            {ablBase && ablBn && ablNoInj && ablFinal && ablStep && (
              <Callout title={`Measured Ablation Impact (${ablations?.hardware ?? 'GPU'}, ${ablations?.epochs ?? 40} epochs)`}>
                Relative to our baseline looped ConvNeXt (
                <strong>{(ablBase.bestValAcc * 100).toFixed(1)}%</strong> best,{' '}
                <strong>{(ablBase.finalValAcc * 100).toFixed(1)}%</strong> final), swapping{' '}
                <code>LayerNorm2d</code> for shared <code>BatchNorm2d</code> causes the largest drop,
                falling to <strong>{(ablBn.bestValAcc * 100).toFixed(1)}%</strong> best and{' '}
                <strong>{(ablBn.finalValAcc * 100).toFixed(1)}%</strong> final. Removing{' '}
                <Tex tex="x_0" /> input injection lowers accuracy to{' '}
                <strong>{(ablNoInj.bestValAcc * 100).toFixed(1)}%</strong> best (
                <strong>{(ablNoInj.finalValAcc * 100).toFixed(1)}%</strong> final). Training with
                final-step loss only finishes near{' '}
                <strong>{(ablFinal.bestValAcc * 100).toFixed(1)}%</strong> best while losing usable
                early-exit predictions at intermediate steps. Adding learned step embeddings matches
                the baseline at <strong>{(ablStep.bestValAcc * 100).toFixed(1)}%</strong> inside{' '}
                <code>T = 8</code>, at the cost of binding the weights to training-time step indices.
              </Callout>
            )}

            <DeepDive title="Exact Progressive Loss Formulation (Act 1)">
              <p>
                We apply the shared classifier <Tex tex="g" /> at every step{' '}
                <Tex tex="t = 1 \dots T" />, weighting the final step most heavily while assigning
                linearly increasing weight to earlier steps:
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

          <section className="prose">
            <p className="sidenote-anchor">
              A helpful geometric lens on repeated updates <Tex tex="h_t = f_\theta(h_{t-1}, x_0)" />{' '}
              comes from dynamical systems. In Deep Equilibrium Models, iteration seeks a{' '}
              <em>fixed point</em> <Tex tex="h^* = f_\theta(h^*, x_0)" /> where extra passes stop
              moving the state. Figure 7 checks whether standard looped CNNs and ViTs settle near a
              steady state by measuring the relative step difference{' '}
              <Tex tex="\|h_t - h_{t-1}\|_2 / \|h_t\|_2" />, cosine similarity to the final state,
              and pairwise <strong>Linear CKA</strong> across iterations.
              <Sidenote title="Reading Linear CKA">
                Centered Kernel Alignment compares two representations by checking whether they
                place images in similar relative geometry. Values near 1.0 in the lower-right
                triangle mean late steps are producing nearly identical internal layouts.
              </Sidenote>
            </p>
          </section>

          <FixedPointDynamics data={act1} />

          {/* 07 · Compact Closing Case Study: 2D Mazes */}
          <section className="prose">
            <h2 id="sec-mazes">
              <span className="section-index ochre">Section 07 · Closing Case Study</span>
              <br />
              When Extra Loops Solve Larger Problems: 2D Mazes
            </h2>
            <p>
              On natural photographs, looping primarily compresses parameters and enables early
              exiting because 8 passes already cover most of a <code>128×128</code> image. To verify
              when extra iterations unlock capabilities a fixed-depth model lacks completely, we
              include a compact closing experiment following Bansal et al. (2022). We train three
              models exclusively on small <strong>9×9 and 13×13 mazes</strong> with{' '}
              <Tex tex={`T_{\\text{train}} = ${act2?.trainSteps ?? 20}`} /> steps, then evaluate
              them on larger unseen grids up to <strong>31×31</strong>.
            </p>
            {mazeLoop && mazeNorm && mazeVit && (
              <p>
                On the training grid sizes, both convolutional models reach{' '}
                <strong>100.0% exact match</strong>, even though the looped recall CNN stores{' '}
                <strong>133K parameters</strong> versus <strong>2.28M parameters</strong> for the
                fixed-depth 20-layer CNN. On larger unseen mazes, fixed depth runs out of spatial
                reach: exact match drops to <strong>68.5%</strong> on <code>19×19</code>,{' '}
                <strong>27.0%</strong> on <code>25×25</code>, and <strong>7.0%</strong> on{' '}
                <code>31×31</code>. Running the looped CNN for more steps raises exact match to{' '}
                <strong>92.5%</strong> on <code>19×19</code> (<code>T = 40</code>),{' '}
                <strong>66.5%</strong> on <code>25×25</code> (<code>T = 80</code>), and{' '}
                <strong>31.0%</strong> on <code>31×31</code> (<code>T = 100</code>). By contrast,
                our compact looped ViT (52K parameters) reaches 30.5% on <code>9×9</code> and 0.0% on
                larger grids, highlighting how strongly local convolutional bias aids grid traversal.
              </p>
            )}
          </section>

          <Act2OodScalingChart data={act2} samplesData={act2Samples} />

          <section className="prose">
            <p>
              Because the looped recall CNN reuses one tiny block, it exports cleanly as three
              dynamic-shape ONNX files (<code>stem</code> 8.8 KB, <code>step</code> 444 KB,{' '}
              <code>head</code> 73 KB) that execute directly in your browser via WebAssembly. Try
              drawing a winding <code>21×21</code> maze below and watching how the delta overlay
              walks step by step down the corridors.
            </p>
          </section>

          <LiveMazePlayground />

          {/* 08 · Practical Takeaways */}
          <section className="prose">
            <h2 id="sec-takeaways">
              <span className="section-index">Section 08 · Summary</span>
              <br />
              Practical Takeaways for Builders and Researchers
            </h2>
            <ul>
              <li>
                <strong>On natural images, looping trades depth-in-weights for depth-in-time:</strong>{' '}
                A single shared block with input injection and <code>LayerNorm</code> can approach
                the accuracy of an 8-layer unrolled stack at equal FLOPs while cutting parameters by
                roughly 3× to 6× and supporting early exits via progressive supervision.
              </li>
              <li>
                <strong>Inspect internals before trusting headline numbers:</strong> Two models
                with identical accuracy at step 8 can behave very differently across steps 1 through
                24. Checking edit-delta maps, feature channel evolution, attention routing, and
                mind-change flip counts reveals whether iterations are actively refining evidence or
                coasting near a fixed point.
              </li>
              <li>
                <strong>Looping stability depends on a small recipe:</strong> Avoid shared{' '}
                <code>BatchNorm2d</code> inside loops, keep <Tex tex="x_0" /> input recall connected
                at every iteration, pair updates with LayerScale, and use progressive detached
                training whenever you want extrapolation past <Tex tex="T_{\text{train}}" />.
              </li>
              <li>
                <strong>Local bias and global attention shine on different tasks:</strong> Global
                self-attention lets a looped ViT gather far-apart image cues in fewer passes on a
                fixed grid, while translation-equivariant convolutions extrapolate much more
                reliably when spatial algorithms face larger grids at test time.
              </li>
            </ul>

            {mazeLoop && mazeNorm && mazeVit && (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Case Study Model (Mazes)</th>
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
            <h4>About This Guide</h4>
            <p style={{ margin: 0 }}>
              An open, reproducible visual exploration of looped vision architectures, built with
              PyTorch, real exported activation tensors, and client-side ONNX Runtime WebAssembly.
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
            <h4>Reproduce Everything</h4>
            <p style={{ margin: 0 }}>
              Source code, Colab Pro notebooks, Kaggle GPU scripts, and exported weights:{' '}
              <a href={REPO_URL}>{REPO_URL.replace('https://', '')}</a>
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}
