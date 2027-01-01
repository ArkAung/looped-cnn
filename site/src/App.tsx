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
  Cite,
  GlossaryDrawer,
  LabPrompt,
  MathDrawerPanel,
  NavItem,
  PredictGate,
  ReferencesList,
  SidebarNav,
  Term,
  TopNavBar,
} from './components/EditorialChrome';
import { Tex } from './components/Math';
import { StudyOverviewDiagram, TensorShapeLoopVisual } from './components/ConceptVisualsEarly';
import {
  DetachedWarmupVisual,
  GridScalingEquivarianceVisual,
  RayDriftVectorVisual,
} from './components/ConceptVisualsLate';
import { FoldedLoopPlayground } from './components/FoldedLoopPlayground';
import { ReceptiveFieldRace } from './components/ReceptiveFieldRace';
import { ConvolutionLoupeLab } from './components/ConvolutionLoupeLab';
import { SplitVisionMicroscope } from './components/SplitVisionMicroscope';
import { LiveVisionSurgeryLab } from './components/LiveVisionSurgeryLab';
import { ExtrapolationForensicsLab } from './components/ExtrapolationForensicsLab';
import { ElasticFrontierAndAblations } from './components/ElasticFrontierAndAblations';
import { LiveMazeSurgeryLab } from './components/LiveMazeSurgeryLab';

const NAV_ITEMS: NavItem[] = [
  { id: 'sec-fold', short: '01', label: 'Shared Weights' },
  { id: 'sec-rf', short: '02', label: 'Receptive Field' },
  { id: 'sec-kernel', short: '03', label: 'Repeated Filters' },
  { id: 'sec-microscope', short: '04', label: 'CNN vs. ViT' },
  { id: 'sec-surgery', short: '05', label: 'Live Interventions' },
  { id: 'sec-extrapolation', short: '06', label: 'Depth Extrapolation' },
  { id: 'sec-traps', short: '07', label: 'Efficiency & Ablations' },
  { id: 'sec-mazes', short: '08', label: '2D Maze Solver' },
  { id: 'sec-guide', short: '09', label: 'Design Summary' },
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

        {/* Masthead */}
        <header className="article-header">
          <div className="header-inner">
            <div className="eyebrow">Interactive Explainer · Looped Vision</div>
            <h1 className="article-title">
              Depth Through Time: Inside Looped Vision Models
            </h1>
            <p className="article-subtitle">
              An empirical study of weight-tied convolutional networks and Vision Transformers trained on Imagenette and 2D mazes. The interactive figures below inspect exported PyTorch activations, attention maps, depth-extrapolation curves, and client-side WebAssembly models.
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
                <div className="byline-label">Notebooks</div>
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
                <div className="byline-label">Datasets &amp; Hardware</div>
                <div className="byline-value">Imagenette + 2D Mazes ({meta?.act1Hardware ?? 'Tesla T4'})</div>
              </div>
            </div>
          </div>
        </header>

        <main className="page-shell">
          <div className="article-body">
            {/* Opening Prologue */}
            <section className="prose" style={{ marginTop: 8 }}>
              <p>
                Standard vision networks gain accuracy by stacking distinct layers, each with its own learned weights. Making a network four times deeper requires roughly four times as many parameters, which quickly multiplies memory cost when weights sit inside large blocks.
              </p>
              <p>
                Looped language models, including Universal Transformers <Cite id="dehghani2019" />, Deep Equilibrium Models <Cite id="bai2019" />, and Huginn <Cite id="geiping2025" />, explore an alternative: train one reusable block and apply it repeatedly to a hidden state. Testing that same idea in 2D vision raises two practical questions. First, when we fold an image network into one shared block, how much accuracy remains and how do its activations evolve from pass to pass? Second, does a local convolutional block behave differently inside a loop than a global <Term id="vision-transformer">Vision Transformer</Term> <Cite id="dosovitskiy2020" /> block?
              </p>
              <p>
                To answer both questions with measured data, we trained paired unrolled and looped CNNs and ViTs on <Term id="imagenette">Imagenette</Term> <Cite id="imagenette" /> (10 classes at 128×128, 8 passes), exported their weights and intermediate activations, and built a 2D shortest-path maze test where problem size can grow past training depth. The sections below walk from the basic parameter trade-off to spatial reach, single-filter mechanics, internal trajectories, causal interventions, extrapolation past pass 8, training ablations, and grid scaling.
              </p>
            </section>

            <StudyOverviewDiagram benchmarks={act1} mazes={act2} />

            {/* 01 · Shared Weights */}
            <section className="prose">
              <h2 id="sec-fold">
                <span className="section-index">01 · Shared Weights</span>
                <br />
                Folding eight layers into one shared block
              </h2>
              <p>
                An unrolled 8-layer network stores eight separate weight sets (<Tex tex="\theta_1 \dots \theta_8" />), so each layer specializes for one depth. A <Term id="looped-architecture">looped architecture</Term> replaces that stack with one block <Tex tex="f_\theta" /> and feeds each output back into the block input for 8 passes: <Tex tex="h_t = f_\theta(h_{t-1}, x_0)" />.
              </p>
              <p>
                The second argument, <Tex tex="x_0" />, plays a distinct role. The entry <Term id="stem">stem</Term> produces those initial spatial features from the raw photograph once, and a <Term id="skip-connection">skip connection</Term> <Cite id="he2016" /> supplies <Tex tex="x_0" /> on every iteration as a steady reference. Without it, repeated updates drift away from fine spatial structure.
              </p>
            </section>

            <LabPrompt label="Lab 1">
              Switch between the 8-layer stack and the folded block to compare parameter storage against sequential compute passes, then step across passes 1 through 8 on the <strong>English springer</strong> photo.
            </LabPrompt>

            <FoldedLoopPlayground internals={internals} benchmarks={act1} />

            <section className="prose">
              <p>
                On the <strong>English springer</strong> example, pass 1 produces the wrong class in both models: the CNN predicts <em>cassette player</em> at 34%, and the ViT predicts <em>cassette player</em> at 33%. By pass 8, with the same weights and the same photograph, the CNN predicts <em>English springer</em> at 93% and the ViT reaches 54%. Across all 3,925 validation images, the single-block looped CNN reaches 84.1%, close to the 8-layer unrolled CNN (84.4%) while using 3.6× fewer parameters. The looped ViT reaches 77.4% versus 79.5% for the 8-layer unrolled ViT, using 6.2× fewer parameters.
              </p>
              <p>
                That result leads to a geometric question. Between pass 1 and pass 8, neither the weights nor the input image changed. What moved inside the feature grid so an early wrong prediction turned into the true class? For any spatial model, the first constraint is reach: how far across the image a single cell can draw information after <Tex tex="t" /> passes.
              </p>
            </section>

            {/* 02 · Receptive Field */}
            <section className="prose">
              <h2 id="sec-rf">
                <span className="section-index">02 · Receptive Field</span>
                <br />
                How does a local 5×5 block cover an entire image?
              </h2>
              <p>
                Feeding a block output back into its own input requires matching tensor shapes in height, width, and channels. Vision Transformers preserve a uniform 16×16 grid of patches throughout the network (<Term id="isotropic">isotropic</Term>), whereas <Term id="pyramidal-cnn">pyramidal CNNs</Term> downsample spatial dimensions across stages (32→16→8). Our primary looped CNN uses an isotropic 16×16 grid with a 5×5 depthwise kernel so both models operate on identical grid geometry.
              </p>
            </section>

            <TensorShapeLoopVisual />

            <section className="prose">
              <p>
                The <Term id="receptive-field">receptive field</Term> behaves differently across the two blocks. On pass 1, a 5×5 convolutional cell only combines neighbors within 2 cells in each direction. Each extra loop widens that square outward by 2 cells per side. By contrast, <Term id="self-attention">self-attention</Term> computes scores across every pair of patches on pass 1.
              </p>
            </section>

            <LabPrompt label="Lab 2">
              Place pins <strong>A</strong> and <strong>B</strong> on opposite corners, step from pass 1 to pass 8, and toggle the measured gradient ERF to compare theoretical bounds with trained sensitivity.
            </LabPrompt>

            <ReceptiveFieldRace internals={internals} benchmarks={act1} />

            <section className="prose">
              <p>
                Lab 2 highlights two facts about spatial reach inside a loop. First, extra passes perform different jobs in the two families. When pins <strong>A</strong> and <strong>B</strong> sit 11 grid cells apart (<Term id="chebyshev-distance">Chebyshev distance</Term>) at opposite corners, the looped CNN needs 6 passes before information from one corner can reach the other. The looped ViT links them on pass 1 and uses passes 2 through 8 to refine pairwise weights across the grid. Second, switching on the measured gradient <Term id="erf">ERF</Term> <Cite id="luo2016" /> (<Tex tex="|\partial h_t[8,8]/\partial x|" />) shows that even when the theoretical square covers the whole canvas, trained sensitivity stays concentrated on the object and central neighborhood.
              </p>
              <p>
                Spatial reach tells us how far signals travel across passes, yet it leaves an implementation question open. In an unrolled 8-layer CNN, layer 1 learns low-level edge detectors while layer 8 learns broader part detectors. When a looped CNN must apply one bank of 5×5 filters on every pass, how do those weights look, and what stops repeated filtering from blurring the image or blowing up activation magnitudes?
              </p>
            </section>

            {/* 03 · Repeated Filters */}
            <section className="prose">
              <h2 id="sec-kernel">
                <span className="section-index terracotta">03 · Repeated Filters</span>
                <br />
                Iterating a single 5×5 depthwise filter
              </h2>
              <p>
                Each pass of our looped <Term id="convnext">ConvNeXt block</Term> <Cite id="liu2022" /> follows four operations. It blends the previous hidden state <Tex tex="h_{t-1}" /> with stem features <Tex tex="x_0" /> through <Term id="input-injection">input recall</Term> (parameterized here by <strong>Input Recall (α)</strong>), applies a per-channel 5×5 <Term id="depthwise-conv">depthwise convolution</Term>, mixes channels inside a <Term id="channel-mlp">channel MLP</Term>, and adds the result back scaled by a small learned <Term id="layerscale">LayerScale</Term> <Cite id="touvron2021" /> gain <Tex tex="\gamma" /> (<strong>Residual Scale (γ)</strong>).
              </p>
              <p>
                The interactive figure below strips that block down to one grayscale channel so the mechanics stay legible.
              </p>
            </section>

            <LabPrompt label="Lab 3">
              Load the <strong>Vertical Edge</strong> pattern and place the 5×5 box across the boundary to inspect the elementwise products. Lower <strong>Input Recall (α)</strong> toward zero to observe edge drift without <Tex tex="x_0" />, then raise <strong>Residual Scale (γ)</strong> to observe state amplification.
            </LabPrompt>

            <ConvolutionLoupeLab internals={internals} compare={compare} />

            <section className="prose">
              <p>
                The trained checkpoints settle on a conservative balance. Mean LayerScale <Tex tex="\gamma" /> lands near 0.16, so each loop adds a small residual update relative to the existing state <Tex tex="h_{t-1}" />. Inside the injection layer, nearly half of the static weight magnitude (48.6%) sits on <Tex tex="x_0" />. Opening the <strong>8-Layer Deep vs. Looped</strong> tab illustrates the structural difference between unrolled and shared depth: the unrolled CNN learns distinct spatial filters at layers 1, 4, and 8, whereas the looped CNN reuses one 5×5 bank and relies on its evolving state and channel MLP to change features across passes.
              </p>
              <p>
                A single grayscale kernel isolates local updates, yet full inference runs 192 CNN channels or 6 ViT attention heads together on RGB images. To compare how both trained models refine a whole photograph from pass 1 through pass 16, we place their internal trajectories side by side next.
              </p>
            </section>

            {/* 04 · CNN vs. ViT */}
            <section className="prose">
              <h2 id="sec-microscope">
                <span className="section-index terracotta">04 · CNN vs. ViT</span>
                <br />
                Comparing looped CNN and ViT trajectories
              </h2>
              <p>
                Lab 4 locks both trained models to the same input photograph, patch coordinate, and pass index. The <strong>Spatial Focus</strong> view overlays the CNN&apos;s local neighborhood and per-step change sparkline beside the ViT&apos;s single-step <Term id="self-attention">self-attention</Term> <Tex tex="A_t" />, multi-hop <Term id="attention-rollout">attention rollout</Term> <Cite id="abnar2020" /> <Tex tex="\tilde{A}_t" />, and shift <Tex tex="A_8 - A_1" />.
              </p>
              <p>
                Two additional views expose what the representations carry. <strong>Patch Logits</strong> applies the <Term id="spatial-logit-lens">Spatial Logit Lens</Term> <Cite id="nostalgebraist2020" /> before <Term id="global-avg-pool">global pooling</Term> to map which locations already favor the true class. <strong>Channels &amp; Attention Heads</strong> shows globally normalized channel maps and tracks each ViT head&apos;s mean attention distance across passes 1 to 16.
              </p>
            </section>

            <LabPrompt label="Lab 4">
              Move the pointer across either photo to compare the CNN neighborhood with ViT attention arcs, toggle <strong>Patch Logits</strong> between pass 1 and pass 8, then inspect per-head distances under <strong>Channels &amp; Attention Heads</strong>.
            </LabPrompt>

            <SplitVisionMicroscope data={internals} />

            <section className="prose">
              <p>
                Comparing both models side by side clarifies how their <Term id="inductive-bias">inductive biases</Term> shape iterative refinement. In the looped CNN, early updates cluster along local edges and positive patch logits spread outward as the receptive field widens. In the looped ViT, all 6 attention heads reuse one set of Q, K, and V projection matrices on every pass. Even so, the head-distance chart indicates that individual heads shift between tighter local focus and broader global mixing as the token representations change with <Tex tex="t" />.
              </p>
              <p>
                Internal activations and attention arcs still measure correlation inside an undisturbed forward pass. They cannot verify whether a bright patch or the <Tex tex="x_0" /> recall branch is causally necessary for the final prediction. To test dependency directly, we need to alter the pixels or zero internal pathways mid-loop and observe how class probabilities respond.
              </p>
            </section>

            {/* 05 · Live Interventions */}
            <section className="prose">
              <h2 id="sec-surgery">
                <span className="section-index viridian">05 · Live Interventions</span>
                <br />
                What happens when input regions or recall pathways are ablated?
              </h2>
              <p>
                Both looped models are exported as three separate <Term id="onnx-wasm">ONNX graphs</Term> (<code>stem</code>, <code>step</code>, and <code>head</code>) and executed locally in the browser via WebAssembly <Cite id="onnxruntime" />. Because the browser runs the loop one pass at a time, we can intervene between iterations without retraining.
              </p>
            </section>

            <LabPrompt label="Lab 5">
              Paint over any region of the image, upload a custom photo, disable <Tex tex="x_0" /> recall after pass 1 or pass 4, or rescale <Tex tex="\gamma" />. Delta numbers next to each probability bar show the percentage-point change relative to the clean 8-pass baseline.
            </LabPrompt>

            <LiveVisionSurgeryLab data={internals} />

            <section className="prose">
              <p>
                On <strong>English springer</strong>, occluding the center foreground sharply reduces true-class probability in both models (by 66 points on the CNN and 41 points on the ViT). That confirms the highlighted central logits correspond to causal reliance on the subject. Zeroing the <Tex tex="x_0" /> recall branch after pass 1 also degrades predictions (dropping CNN probability by 57 points) because the shared block was trained to receive stem features at every step.
              </p>
              <p>
                If you push the <strong>Passes (T)</strong> slider in Lab 5 past the training depth of 8 toward 16, confidence often stops improving and begins to drift. Because the shared block receives no explicit step counter, we can iterate it past pass 8 across the full 3,925-image validation set. That raises a central test for iterative networks: does looping longer keep refining accuracy, settle onto a stable solution, or degrade?
              </p>
            </section>

            {/* 06 · Depth Extrapolation */}
            <section className="prose">
              <h2 id="sec-extrapolation">
                <span className="section-index ochre">06 · Depth Extrapolation</span>
                <br />
                Iterating past the training depth
              </h2>
              <p>
                Both Imagenette models were trained up to 8 passes (<Tex tex="t = 1 \dots 8" />). To test whether the shared block learned a repeatable update rule that holds beyond its training horizon, we evaluated both checkpoints from pass 1 to pass 24 on the full validation set.
              </p>
            </section>

            <LabPrompt label="Lab 6">
              Sketch an expected accuracy trajectory across passes 9 to 24 in the amber region, then reveal the validation run and inspect the norm diagnostics beneath the main plot.
            </LabPrompt>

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

            <section className="prose">
              <p>
                Past pass 8, validation accuracy drops 12.1 points on the looped CNN (84.1% to 72.0%) and 16.6 points on the looped ViT (77.4% to 60.8%), while prediction <Term id="entropy">entropy</Term> climbs and cross-pass <Term id="linear-cka">Linear CKA</Term> <Cite id="kornblith2019" /> drops below its pass-8 alignment. At first glance, the <strong>Relative Residual</strong> plot (<Tex tex="\|\Delta h_t\|_2 / \|h_t\|_2" />) can mislead: it decays smoothly toward zero, which resembles convergence to a <Term id="fixed-point">fixed point</Term>.
              </p>
              <p>
                Switching to <strong>Raw State Norm</strong> reveals <Term id="linear-ray-drift">linear ray drift</Term>. The per-step update norm <Tex tex="\|\Delta h_t\|_2" /> remains roughly constant (around 30 on the CNN), while the cumulative state norm <Tex tex="\|h_t\|_2" /> grows linearly from 65 at pass 1 to 549 at pass 24. A constant numerator divided by a linearly growing denominator falls like <Tex tex="1/t" /> even as the state keeps moving. Meanwhile, concatenating an expanding <Tex tex="h_{t-1}" /> with fixed-norm <Tex tex="x_0" /> dilutes the effective share of <Tex tex="x_0" /> from 51.6% down to 10.6%.
              </p>
            </section>

            <RayDriftVectorVisual />

            <section className="prose">
              <p>
                To test that diagnosis, we retrained the looped CNN with <Term id="pre-norm-inject">pre-normalized recall</Term> (<Tex tex="[\mathrm{LN}(h_{t-1}),\, \mathrm{LN}(x_0)]" />) and <Term id="detached-warmup">detached random warm-up</Term> <Cite id="bansal2022" />. Effective <Tex tex="x_0" /> share holds near 46.3% through pass 24, and the extrapolation drop shrinks from −12.1 points to −1.8 points (82.5% to 80.7%).
              </p>
            </section>

            <DetachedWarmupVisual />

            <section className="prose">
              <p>
                Extrapolation stability covers passes 9 through 24, yet we still need to compare parameter savings against compute across all eight vision models and check which training choices break looped models within their 8-pass budget.
              </p>
            </section>

            {/* 07 · Efficiency & Ablations */}
            <section className="prose">
              <h2 id="sec-traps">
                <span className="section-index">07 · Efficiency &amp; Ablations</span>
                <br />
                Parameter savings and training failure modes
              </h2>
              <p>
                The scatter plot in Lab 7 compares all eight Imagenette models by parameter count and <Term id="flops">FLOPs</Term>, alongside a breakdown of how many parameters sit inside each model&apos;s stem versus its shared block. Underneath the frontier plot, an ablation suite isolates three core choices on the looped ConvNeXt baseline: <Term id="layernorm">LayerNorm</Term> <Cite id="ba2016" /> versus <Term id="batchnorm-trap">shared BatchNorm2d</Term> <Cite id="ioffe2015" />, <Tex tex="x_0" /> input injection, and <Term id="progressive-supervision">progressive supervision</Term> on intermediate passes.
              </p>
            </section>

            <PredictGate
              prompt="Starting from the baseline looped ConvNeXt (LayerNorm + x₀ recall + progressive loss), which single change reduces pass-4 accuracy most?"
              options={[
                {
                  id: 'bn',
                  label: 'Swapping in shared BatchNorm2d',
                  feedback:
                    'Shared BatchNorm2d is the second largest drop, lowering pass-4 accuracy from 84.2% to 73.1% (−11.1 pts) and peak accuracy to 81.5%.',
                },
                {
                  id: 'noinj',
                  label: 'Removing x₀ input injection',
                  feedback:
                    'Removing x₀ has a small effect on 128×128 photos (−0.5 pts peak) and becomes much more consequential on tasks requiring long-range spatial propagation.',
                },
                {
                  id: 'final',
                  label: 'Supervising final pass only',
                  isRight: true,
                  feedback:
                    'Without progressive supervision, intermediate passes are never trained against the classifier head, dropping pass-4 accuracy from 84.2% to 67.4% (and pass-1 accuracy to 24.8%).',
                },
              ]}
            />

            <LabPrompt label="Lab 7">
              Switch the scatter axis between <strong>Params (M)</strong> and <strong>FLOPs (G)</strong>, adjust <strong>Test loops T</strong>, and step through the three ablation tabs to compare LayerNorm with shared BatchNorm2d, <Tex tex="x_0" /> removal, and final-step-only supervision.
            </LabPrompt>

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

            <section className="prose">
              <p>
                Three patterns stand out in the benchmarks and ablations. First, the stem breakdown explains why the 1-block shallow CNN already scores 83.5%: the looped ConvNeXt places 62.3% of its weights in its 3-layer strided stem, whereas the looped ViT places 91.9% inside its shared block. Second, reusing one BatchNorm2d layer across all 8 passes costs 11.1 points at pass 4 (84.2% to 73.1%) because a single running mean and variance cannot match both early and late activation spreads. Third, supervising only pass 8 retains peak accuracy (85.6%) yet breaks early exiting, pulling pass 4 down to 67.4% and pass 1 to 24.8%.
              </p>
              <p>
                One ablation result looks surprisingly mild: removing <Tex tex="x_0" /> input recall lowers Imagenette peak accuracy by only 0.5 points. On 128×128 photographs, 8 passes already span the entire image, so weight sharing primarily compresses parameters rather than expanding solvable problem sizes. To test where iteration and <Tex tex="x_0" /> recall matter most, we need a task whose required depth grows past any fixed training budget.
              </p>
            </section>

            {/* 08 · 2D Maze Solver */}
            <section className="prose">
              <h2 id="sec-mazes">
                <span className="section-index ochre">08 · 2D Maze Solver</span>
                <br />
                Do extra passes generalize to larger unseen grids?
              </h2>
              <p>
                Finding the shortest path through a 2D maze <Cite id="schwarzschild2021" /> requires propagating connectivity along winding corridors whose lengths grow with grid size. A fixed-depth network has a rigid ceiling on how far information can travel in one forward pass, whereas a recurrent <Term id="translation-equivariance">translation-equivariant</Term> block can run additional passes at test time.
              </p>
              <p>
                We trained three models exclusively on small <code>9×9</code> and <code>13×13</code> mazes (20 passes): a 2.28M-parameter fixed 20-layer CNN, a 133K-parameter looped Recall CNN with <Term id="detached-warmup">detached random warm-up</Term>, and a 52K-parameter looped ViT.
              </p>
            </section>

            <LabPrompt label="Lab 8">
              Switch to an unseen <code>21×21</code> grid, draw detour walls, and compare perturbing the hidden state <Tex tex="h_t" /> at step 15 against zeroing the <Tex tex="x_0" /> maze input at step 12.
            </LabPrompt>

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

            <section className="prose">
              <p>
                On seen <code>13×13</code> mazes, both CNNs reach 100% exact match. On larger unseen grids, the fixed 20-layer CNN drops to 68.5% on <code>19×19</code> and 27.0% on <code>25×25</code> because its layer count cannot cover longer corridor paths. By running 40 to 80 passes, the 17× smaller looped Recall CNN reaches 92.5% on <code>19×19</code> and 66.5% on <code>25×25</code>. The looped ViT stops at 2.0% on <code>13×13</code> and 0.0% on larger grids because global patch attention lacks convolutional translation equivariance.
              </p>
            </section>

            <GridScalingEquivarianceVisual />

            <section className="prose">
              <p>
                The mid-loop interventions also resolve the open question about <Tex tex="x_0" /> recall from Section 07. Injecting heavy Gaussian noise into <Tex tex="h_t" /> at step 15 produces a brief spike on the delta curve, yet the looped CNN recovers the exact path because the clean maze walls stay accessible through <Tex tex="x_0" />. Zeroing <Tex tex="x_0" /> at step 12 removes the layout and degrades the path. Taken together, the natural-image benchmarks, norm diagnostics, and maze evaluations define clear boundaries for when weight-tied iteration helps.
              </p>
            </section>

            {/* 09 · Design Summary */}
            <section className="prose">
              <h2 id="sec-guide">
                <span className="section-index">09 · Design Summary</span>
                <br />
                Trade-offs of weight-tied vision models
              </h2>
              <p>
                Returning to the two questions from the introduction: weight sharing works well for compressing parameters on fixed-size images and for extending propagation depth on algorithmic grids, provided normalization and input recall stay balanced. The table below maps each engineering goal to the setup supported by these experiments.
              </p>
            </section>

            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th style={{ width: '24%' }}>Goal</th>
                    <th style={{ width: '24%' }}>Recommended Choice</th>
                    <th>Evidence From Experiments</th>
                  </tr>
                </thead>
                <tbody>
                  <tr className="highlight">
                    <td><strong>Reduce parameters at fixed compute</strong></td>
                    <td>Looped ConvNeXt or ViT</td>
                    <td>Uses 3.6× to 6.2× fewer stored weights while approaching unrolled 8-layer accuracy (84.1% vs. 84.4% CNN, 77.4% vs. 79.5% ViT).</td>
                  </tr>
                  <tr>
                    <td><strong>Support early exit under a compute budget</strong></td>
                    <td>Progressive supervision</td>
                    <td>Without loss on intermediate passes, pass-4 accuracy drops from 84.2% to 67.4% and pass-1 accuracy drops to 24.8%.</td>
                  </tr>
                  <tr className="highlight">
                    <td><strong>Extrapolate past training depth</strong></td>
                    <td>Pre-norm recall + detached warm-up</td>
                    <td>Prevents 1/t recall dilution and cuts the pass-24 accuracy drop from −12.1 pts (CNN) and −16.6 pts (ViT) to −1.8 pts.</td>
                  </tr>
                  <tr>
                    <td><strong>Generalize to larger unseen grids</strong></td>
                    <td>Local looped Recall CNN</td>
                    <td>Reaches 92.5% exact match on unseen 19×19 mazes, compared with 68.5% for the 20-layer fixed CNN and 0.0% for the looped ViT.</td>
                  </tr>
                  <tr>
                    <td><strong>Minimize inference latency</strong></td>
                    <td>Shallow or distilled CNN</td>
                    <td>Weight tying reduces stored parameter count while still executing all 8 sequential passes at inference time.</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </main>

        <footer className="article-footer">
          <div className="footer-inner">
            <div>
              <h4>About</h4>
              <p style={{ margin: 0 }}>
                An interactive explainer for looped vision architectures backed by PyTorch checkpoints, exported validation tensors, and client-side ONNX Runtime WebAssembly inference.
              </p>
            </div>
            <div>
              <h4>Open Source</h4>
              <p style={{ margin: 0 }}>
                Code, Colab Pro notebooks, Kaggle 2-GPU scripts, and split ONNX weights:{' '}
                <a href={REPO_URL}>{REPO_URL.replace('https://', '')}</a>
              </p>
            </div>
          </div>
          <div id="references" className="footer-refs">
            <h4>References</h4>
            <ReferencesList />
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
