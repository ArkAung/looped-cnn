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
import { pick } from './i18n/helpers';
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

const NAV_ITEMS_MY: NavItem[] = [
  { id: 'sec-fold', short: '01', label: 'Weight မျှဝေသုံးခြင်း' },
  { id: 'sec-rf', short: '02', label: 'Receptive Field' },
  { id: 'sec-kernel', short: '03', label: 'Filter ထပ်သုံးခြင်း' },
  { id: 'sec-microscope', short: '04', label: 'CNN နဲ့ ViT' },
  { id: 'sec-surgery', short: '05', label: 'လက်တွေ့ ဝင်ရောက်စမ်းခြင်း' },
  { id: 'sec-extrapolation', short: '06', label: 'Depth Extrapolation' },
  { id: 'sec-traps', short: '07', label: 'Efficiency နဲ့ Ablations' },
  { id: 'sec-mazes', short: '08', label: '2D Maze ဖြေရှင်းခြင်း' },
  { id: 'sec-guide', short: '09', label: 'ဒီဇိုင်း အနှစ်ချုပ်' },
];

const REPO_URL = 'https://github.com/ArkAung/looped-cnn';
const COLAB_BASE = 'https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks';

function ExplainerApp() {
  const { lang, setActiveSection } = useExplainer();
  const navItems = pick(lang, NAV_ITEMS, NAV_ITEMS_MY);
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
        items={navItems}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="textbook-main">
        <TopNavBar
          items={navItems}
          onOpenMobileSidebar={() => setMobileMenuOpen(true)}
        />
        <GlossaryDrawer />
        <MathDrawerPanel />

        {/* Masthead */}
        <header className="article-header">
          <div className="header-inner">
            <div className="eyebrow">
              {pick(lang, 'Interactive Explainer · Looped Vision', 'လက်တွေ့စမ်းသပ် ရှင်းလင်းချက် · Looped Vision')}
            </div>
            <h1 className="article-title">
              {pick(
                lang,
                'Depth Through Time: Inside Looped Vision Models',
                'အချိန်နဲ့အတူ ပိုနက်လာခြင်း (Depth Through Time): Looped Vision Model တွေရဲ့ အတွင်းပိုင်း',
              )}
            </h1>
            <p className="article-subtitle">
              {pick(
                lang,
                'An empirical study of weight-tied convolutional networks and Vision Transformers trained on Imagenette and 2D mazes. The interactive figures below inspect exported PyTorch activations, attention maps, depth-extrapolation curves, and client-side WebAssembly models.',
                'Imagenette နဲ့ 2D maze တွေပေါ်မှာ လေ့ကျင့်ထားတဲ့ weight-tied CNN နဲ့ Vision Transformer model တွေရဲ့ လက်တွေ့စမ်းသပ် လေ့လာချက် ဖြစ်ပါတယ်။ အောက်က figure တွေမှာ PyTorch activation တွေ၊ attention map တွေ၊ depth-extrapolation ဂရပ်တွေနဲ့ browser တွင်း WebAssembly model တွေကို ကိုယ်တိုင် စမ်းကြည့်နိုင်ပါတယ်။',
              )}
            </p>
            <div className="byline-bar">
              <div>
                <div className="byline-label">{pick(lang, 'Code & Weights', 'Code နဲ့ Weight တွေ')}</div>
                <div className="byline-value">
                  <a href={REPO_URL} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <Github size={13} /> ArkAung/looped-cnn
                  </a>
                </div>
              </div>
              <div>
                <div className="byline-label">{pick(lang, 'Notebooks', 'Notebook တွေ')}</div>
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
                <div className="byline-label">{pick(lang, 'Datasets & Hardware', 'Dataset နဲ့ Hardware')}</div>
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
                {pick(
                  lang,
                  'Standard vision networks gain accuracy by stacking distinct layers, each with its own learned weights. Making a network four times deeper requires roughly four times as many parameters, which quickly multiplies memory cost when weights sit inside large blocks.',
                  'ပုံမှန် vision network တွေမှာ တိကျမှု (accuracy) တက်အောင် မတူညီတဲ့ layer တွေကို အထပ်ထပ် စီထားရပြီး layer တိုင်းမှာ ကိုယ်ပိုင် weight တွေ ရှိကြပါတယ်။ Network ကို လေးဆ ပိုနက်အောင် လုပ်ချင်ရင် parameter အရေအတွက်လည်း လေးဆနီးပါး ပိုများလာပြီး weight တွေက block ကြီးကြီးတွေထဲမှာ ရှိနေရင် memory ကုန်ကျစရိတ်လည်း မြန်မြန် တက်သွားပါတယ်။',
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    Looped language models, including Universal Transformers <Cite id="dehghani2019" />, Deep Equilibrium Models <Cite id="bai2019" />, and Huginn <Cite id="geiping2025" />, explore an alternative: train one reusable block and apply it repeatedly to a hidden state. Testing that same idea in 2D vision raises two practical questions. First, when we fold an image network into one shared block, how much accuracy remains and how do its activations evolve from pass to pass? Second, does a local convolutional block behave differently inside a loop than a global <Term id="vision-transformer">Vision Transformer</Term> <Cite id="dosovitskiy2020" /> block?
                  </>,
                  <>
                    Universal Transformers <Cite id="dehghani2019" />၊ Deep Equilibrium Models <Cite id="bai2019" /> နဲ့ Huginn <Cite id="geiping2025" /> လို looped language model တွေမှာ နည်းလမ်းတစ်မျိုးကို စမ်းသပ်ထားပါတယ်။ ပြန်သုံးလို့ရတဲ့ block တစ်ခုတည်းကို လေ့ကျင့်ပြီး hidden state ပေါ်မှာ အကြိမ်ကြိမ် ထပ် run တာ ဖြစ်ပါတယ်။ အဲဒီ အိုင်ဒီယာကို 2D vision မှာ စမ်းကြည့်ရင် လက်တွေ့ကျတဲ့ မေးခွန်းနှစ်ခု ထွက်လာပါတယ်။ ပထမမေးခွန်းက image network တစ်ခုကို shared block တစ်ခုတည်းအဖြစ် ခေါက်လိုက်ရင် accuracy ဘယ်လောက် ကျန်မလဲ၊ pass တစ်ခုကနေ နောက်တစ်ခု အကူးမှာ activation တွေ ဘယ်လို ပြောင်းသွားသလဲဆိုတာပါ။ ဒုတိယမေးခွန်းကတော့ loop ထဲမှာ local convolution block တစ်ခု အလုပ်လုပ်ပုံနဲ့ global <Term id="vision-transformer">Vision Transformer</Term> <Cite id="dosovitskiy2020" /> block အလုပ်လုပ်ပုံ ဘယ်လို ကွာသလဲဆိုတာ ဖြစ်ပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    To answer both questions with measured data, we trained paired unrolled and looped CNNs and ViTs on <Term id="imagenette">Imagenette</Term> <Cite id="imagenette" /> (10 classes at 128×128, 8 passes), exported their weights and intermediate activations, and built a 2D shortest-path maze test where problem size can grow past training depth. The sections below walk from the basic parameter trade-off to spatial reach, single-filter mechanics, internal trajectories, causal interventions, extrapolation past pass 8, training ablations, and grid scaling.
                  </>,
                  <>
                    မေးခွန်းနှစ်ခုစလုံးကို လက်တွေ့ တိုင်းတာချက်တွေနဲ့ ဖြေဖို့ unrolled နဲ့ looped CNN၊ ViT model အတွဲတွေကို <Term id="imagenette">Imagenette</Term> <Cite id="imagenette" /> (10 classes, 128×128, 8 passes) ပေါ်မှာ လေ့ကျင့်ပြီး weight တွေနဲ့ ကြားအဆင့် activation တွေကို ထုတ်ယူထားပါတယ်။ ဒါ့အပြင် ပြဿနာအရွယ်အစားက လေ့ကျင့်ထားတဲ့ အနက်ထက် ကျော်ကြီးလာနိုင်တဲ့ 2D maze အတိုဆုံးလမ်းကြောင်း ရှာတဲ့ စမ်းသပ်ချက်ကိုလည်း တည်ဆောက်ထားပါတယ်။ အောက်က အခန်းတွေမှာ အခြေခံ parameter ချွေတာမှုကနေ စပြီး receptive field၊ filter တစ်ခုချင်းစီရဲ့ အလုပ်လုပ်ပုံ၊ အတွင်းပိုင်း ပြောင်းလဲမှု၊ လက်တွေ့ ဝင်ရောက်စမ်းသပ်မှု၊ pass 8 ကျော် extrapolation၊ ablation နဲ့ grid အကြီးတွေအထိ ချဲ့ထွင်စမ်းသပ်မှုတို့ကို အဆင့်ဆင့် ရှင်းပြသွားပါမယ်။
                  </>,
                )}
              </p>
            </section>

            <StudyOverviewDiagram benchmarks={act1} mazes={act2} />

            {/* 01 · Shared Weights */}
            <section className="prose">
              <h2 id="sec-fold">
                <span className="section-index">{pick(lang, '01 · Shared Weights', '01 · Weight မျှဝေသုံးခြင်း')}</span>
                <br />
                {pick(
                  lang,
                  'Folding eight layers into one shared block',
                  'အလွှာရှစ်လွှာကို block တစ်ခုတည်းအဖြစ် ခေါက်သိမ်းခြင်း',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  <>
                    An unrolled 8-layer network stores eight separate weight sets (<Tex tex="\theta_1 \dots \theta_8" />), so each layer specializes for one depth. A <Term id="looped-architecture">looped architecture</Term> replaces that stack with one block <Tex tex="f_\theta" /> and feeds each output back into the block input for 8 passes: <Tex tex="h_t = f_\theta(h_{t-1}, x_0)" />.
                  </>,
                  <>
                    Unrolled 8-layer network တစ်ခုက သီးခြား weight အစုံ ရှစ်စုံ (<Tex tex="\theta_1 \dots \theta_8" />) သိမ်းထားတာမို့ layer တိုင်းဟာ သူ့အဆင့်တစ်ခုအတွက်ပဲ အထူးပြု သင်ယူပါတယ်။ <Term id="looped-architecture">Looped architecture</Term> ကတော့ အဲဒီ အထပ်ရှစ်ထပ်ကို block တစ်ခုတည်း <Tex tex="f_\theta" /> နဲ့ အစားထိုးပြီး output ကို input ဆီ ပြန်ပို့ရင်း 8 pass ဆက်တိုက် run ပါတယ်: <Tex tex="h_t = f_\theta(h_{t-1}, x_0)" />။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    The second argument, <Tex tex="x_0" />, plays a distinct role. The entry <Term id="stem">stem</Term> produces those initial spatial features from the raw photograph once, and a <Term id="skip-connection">skip connection</Term> <Cite id="he2016" /> supplies <Tex tex="x_0" /> on every iteration as a steady reference. Without it, repeated updates drift away from fine spatial structure.
                  </>,
                  <>
                    ဒုတိယ အဝင်ဖြစ်တဲ့ <Tex tex="x_0" /> က အရေးကြီးတဲ့ တာဝန်တစ်ခုကို ယူထားပါတယ်။ အဝင်ပိုင်း <Term id="stem">stem</Term> က မူရင်းဓာတ်ပုံကနေ အစ spatial feature တွေကို တစ်ကြိမ် ထုတ်ပေးပြီး <Term id="skip-connection">skip connection</Term> <Cite id="he2016" /> က <Tex tex="x_0" /> ကို loop တိုင်းမှာ မူလကိုးကားချက်အဖြစ် ပြန်ထည့်ပေးပါတယ်။ သူမပါရင် ထပ်ခါထပ်ခါ ပြုပြင်ရင်း အသေးစိတ် နေရာဖွဲ့စည်းပုံတွေ ပျောက်သွားတတ်ပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <LabPrompt>
              {pick(
                lang,
                <>
                  Switch between the 8-layer stack and the folded block to compare parameter storage against sequential compute passes, then step across passes 1 through 8 on the <strong>English springer</strong> photo.
                </>,
                <>
                  Parameter သိမ်းဆည်းမှုနဲ့ အဆင့်ဆင့် compute pass တွေကို နှိုင်းယှဉ်ဖို့ <strong>သီးခြား layer 8 ခု</strong> နဲ့ <strong>မျှဝေသုံး block 1 ခု × 8</strong> ကြား ပြောင်းကြည့်ပါ။ အဲဒီနောက် <strong>English springer</strong> ဓာတ်ပုံပေါ်မှာ pass 1 ကနေ pass 8 အထိ တစ်ဆင့်ချင်း တိုးကြည့်ပါ။
                </>,
              )}
            </LabPrompt>

            <FoldedLoopPlayground internals={internals} benchmarks={act1} />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    On the <strong>English springer</strong> example, pass 1 produces the wrong class in both models: the CNN predicts <em>cassette player</em> at 34%, and the ViT predicts <em>cassette player</em> at 33%. By pass 8, with the same weights and the same photograph, the CNN predicts <em>English springer</em> at 93% and the ViT reaches 54%. Across all 3,925 validation images, the single-block looped CNN reaches 84.1%, close to the 8-layer unrolled CNN (84.4%) while using 3.6× fewer parameters. The looped ViT reaches 77.4% versus 79.5% for the 8-layer unrolled ViT, using 6.2× fewer parameters.
                  </>,
                  <>
                    <strong>English springer</strong> ဥပမာမှာ pass 1 တုန်းက model နှစ်ခုစလုံး မှားဖြေပါတယ်။ CNN က <em>cassette player</em> လို့ 34% နဲ့ ခန့်မှန်းပြီး ViT ကလည်း <em>cassette player</em> လို့ 33% နဲ့ ခန့်မှန်းပါတယ်။ Weight လည်း အတူတူ၊ ဓာတ်ပုံလည်း အတူတူပဲဖြစ်ပေမဲ့ pass 8 ရောက်တဲ့အခါ CNN က <em>English springer</em> လို့ 93% နဲ့ မှန်အောင် ဖြေနိုင်ပြီး ViT က 54% ရောက်လာပါတယ်။ Validation ပုံပေါင်း 3,925 ပုံလုံးမှာတော့ single-block looped CNN က 84.1% ရပြီး parameter 3.6× ပိုနည်းပေမဲ့ 8-layer unrolled CNN (84.4%) နဲ့ အတော်နီးစပ်ပါတယ်။ Looped ViT ကတော့ parameter 6.2× ပိုနည်းပြီး 8-layer unrolled ViT ရဲ့ 79.5% နဲ့ယှဉ်ရင် 77.4% ရပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    That result leads to a geometric question. Between pass 1 and pass 8, neither the weights nor the input image changed. What moved inside the feature grid so an early wrong prediction turned into the true class? For any spatial model, the first constraint is reach: how far across the image a single cell can draw information after <Tex tex="t" /> passes.
                  </>,
                  <>
                    ဒီရလဒ်ကနေ spatial ဖွဲ့စည်းပုံနဲ့ ပတ်သက်တဲ့ မေးခွန်းတစ်ခု ပေါ်လာပါတယ်။ Pass 1 နဲ့ pass 8 ကြားမှာ weight လည်း မပြောင်းသလို အဝင်ဓာတ်ပုံလည်း မပြောင်းပါဘူး။ ဒါဆို feature grid ထဲမှာ ဘာတွေ ရွေ့သွားလို့ အစက အမှားခန့်မှန်းချက်က အဖြေမှန်အဖြစ် ပြောင်းသွားသလဲ။ ဘယ် spatial model မှာမဆို ပထမဆုံး အကန့်အသတ်က အချက်အလက် လှမ်းရောက်နိုင်တဲ့ အကွာအဝေး (reach) ပါပဲ: <Tex tex="t" /> passes ပြီးတဲ့အခါ cell တစ်ခုက ပုံထဲမှာ ဘယ်လောက်ဝေးဝေးက အချက်အလက်တွေကို ဆွဲယူနိုင်သလဲဆိုတာ ကြည့်ရပါမယ်။
                  </>,
                )}
              </p>
            </section>

            {/* 02 · Receptive Field */}
            <section className="prose">
              <h2 id="sec-rf">
                <span className="section-index">{pick(lang, '02 · Receptive Field', '02 · Receptive Field')}</span>
                <br />
                {pick(
                  lang,
                  'How does a local 5×5 block cover an entire image?',
                  '5×5 block အသေးလေးက ပုံတစ်ပုံလုံးကို ဘယ်လို ဖုံးနိုင်သလဲ',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  <>
                    Feeding a block output back into its own input requires matching tensor shapes in height, width, and channels. Vision Transformers preserve a uniform 16×16 grid of patches throughout the network (<Term id="isotropic">isotropic</Term>), whereas <Term id="pyramidal-cnn">pyramidal CNNs</Term> downsample spatial dimensions across stages (32→16→8). Our primary looped CNN uses an isotropic 16×16 grid with a 5×5 depthwise kernel so both models operate on identical grid geometry.
                  </>,
                  <>
                    Block တစ်ခုရဲ့ အထွက်ကို သူ့အဝင်ဆီ ပြန်ပို့ဖို့ အမြင့်၊ အကျယ်နဲ့ channel အရွယ်အစားတွေ ထပ်တူကျဖို့ လိုပါတယ်။ Vision Transformer တွေက network တစ်ခုလုံးမှာ 16×16 patch grid တစ်မျိုးတည်းကိုပဲ ထိန်းထားပါတယ် (<Term id="isotropic">isotropic</Term>)။ <Term id="pyramidal-cnn">Pyramidal CNN</Term> တွေကတော့ အဆင့်တိုင်းမှာ အရွယ်အစားကို လျှော့ချသွားပါတယ် (32→16→8)။ ကျွန်တော်တို့ရဲ့ အဓိက looped CNN မှာတော့ model နှစ်ခုစလုံး တူညီတဲ့ grid ပေါ်မှာ အလုပ်လုပ်အောင် isotropic 16×16 grid နဲ့ 5×5 depthwise kernel ကို သုံးထားပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <TensorShapeLoopVisual />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    The <Term id="receptive-field">receptive field</Term> behaves differently across the two blocks. On pass 1, a 5×5 convolutional cell only combines neighbors within 2 cells in each direction. Each extra loop widens that square outward by 2 cells per side. By contrast, <Term id="self-attention">self-attention</Term> computes scores across every pair of patches on pass 1.
                  </>,
                  <>
                    Block နှစ်မျိုးကြားမှာ <Term id="receptive-field">receptive field</Term> အလုပ်လုပ်ပုံ ကွာခြားပါတယ်။ Pass 1 မှာ 5×5 convolution cell တစ်ခုက အရပ်လေးမျက်နှာ 2 cells အတွင်းက အနီးအနားတွေကိုပဲ ပေါင်းစပ်နိုင်ပါတယ်။ Loop တစ်ခါ ထပ်ပတ်တိုင်း အဲဒီလေးထောင့်က တစ်ဖက်ကို 2 cells စီ ကျယ်လာပါတယ်။ ဆန့်ကျင်ဘက်အနေနဲ့ <Term id="self-attention">self-attention</Term> ကတော့ pass 1 မှာတင် patch အတွဲတိုင်းကြားက ဆက်စပ်မှုကို တွက်ချက်နိုင်ပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <LabPrompt>
              {pick(
                lang,
                <>
                  Place pins <strong>A</strong> and <strong>B</strong> on opposite corners, step from pass 1 to pass 8, and toggle the measured gradient ERF to compare theoretical bounds with trained sensitivity.
                </>,
                <>
                  Pin <strong>A</strong> နဲ့ <strong>B</strong> ကို ဆန့်ကျင်ဘက် ထောင့်တွေမှာ ထားပြီး pass 1 ကနေ pass 8 အထိ တစ်ဆင့်ချင်း တိုးကြည့်ပါ။ အဲဒီနောက် သီအိုရီအရ ရောက်နိုင်တဲ့ နယ်ပယ်နဲ့ လက်တွေ့ လေ့ကျင့်ထားတဲ့ အာရုံခံနိုင်မှုကို နှိုင်းယှဉ်ဖို့ <strong>Gradient ERF ပြပါ</strong> ကို နှိပ်ကြည့်ပါ။
                </>,
              )}
            </LabPrompt>

            <ReceptiveFieldRace internals={internals} benchmarks={act1} />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    Figure 2 highlights two facts about spatial reach inside a loop. First, extra passes perform different jobs in the two families. When pins <strong>A</strong> and <strong>B</strong> sit 11 grid cells apart (<Term id="chebyshev-distance">Chebyshev distance</Term>) at opposite corners, the looped CNN needs 6 passes before information from one corner can reach the other. The looped ViT links them on pass 1 and uses passes 2 through 8 to refine pairwise weights across the grid. Second, switching on the measured gradient <Term id="erf">ERF</Term> <Cite id="luo2016" /> (<Tex tex="|\partial h_t[8,8]/\partial x|" />) shows that even when the theoretical square covers the whole canvas, trained sensitivity stays concentrated on the object and central neighborhood.
                  </>,
                  <>
                    Figure 2 က loop အတွင်းက spatial reach အကြောင်း အချက်နှစ်ချက်ကို ရှင်းပြပါတယ်။ ပထမတစ်ချက်အနေနဲ့ pass ပိုပတ်တာက model နှစ်မျိုးမှာ အလုပ်ချင်း မတူပါဘူး။ Pin <strong>A</strong> နဲ့ <strong>B</strong> က ထောင့်စွန်းနှစ်ဖက်မှာ 11 grid cells ကွာနေရင် (<Term id="chebyshev-distance">Chebyshev distance</Term>) looped CNN မှာ တစ်ဖက်က အချက်အလက် နောက်တစ်ဖက် ရောက်ဖို့ 6 passes လိုပါတယ်။ Looped ViT ကတော့ pass 1 မှာတင် ချိတ်ဆက်ပြီးသားမို့ pass 2 ကနေ 8 အထိကို grid တစ်ခုလုံးက အတွဲလိုက် weight တွေ ပြန်ချိန်ညှိဖို့ပဲ သုံးပါတယ်။ ဒုတိယအချက်က တိုင်းတာထားတဲ့ gradient <Term id="erf">ERF</Term> <Cite id="luo2016" /> (<Tex tex="|\partial h_t[8,8]/\partial x|" />) ကို ဖွင့်ကြည့်ရင် သီအိုရီ လေးထောင့်က ပုံတစ်ပုံလုံး ဖုံးသွားရင်တောင် လက်တွေ့ အာရုံခံနိုင်မှုက အရာဝတ္ထုနဲ့ အလယ်ပိုင်းနားမှာပဲ စုနေတာကို တွေ့ရပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  'Spatial reach tells us how far signals travel across passes, yet it leaves an implementation question open. In an unrolled 8-layer CNN, layer 1 learns low-level edge detectors while layer 8 learns broader part detectors. When a looped CNN must apply one bank of 5×5 filters on every pass, how do those weights look, and what stops repeated filtering from blurring the image or blowing up activation magnitudes?',
                  'Signal တွေ ဘယ်လောက်ဝေးဝေး ရောက်သလဲဆိုတာတော့ သိရပြီ၊ ဒါပေမဲ့ လက်တွေ့ အလုပ်လုပ်ပုံ မေးခွန်းတစ်ခု ကျန်နေပါသေးတယ်။ Unrolled 8-layer CNN မှာ layer 1 က အနားသတ် (edge) တွေကို သင်ယူပြီး layer 8 က ပိုကြီးတဲ့ အစိတ်အပိုင်းတွေကို သင်ယူပါတယ်။ Looped CNN ကတော့ pass တိုင်းမှာ 5×5 filter တစ်စုံတည်းကိုပဲ ပြန်သုံးရတာဆိုတော့ အဲဒီ weight တွေက ဘယ်လိုပုံစံ ရှိသလဲ၊ ထပ်ခါထပ်ခါ filter ဖြတ်လိုက်ရင် ပုံဝါးသွားတာ ဒါမှမဟုတ် activation တန်ဖိုးတွေ အဆမတန် ထိုးတက်သွားတာကို ဘယ်အရာက ထိန်းထားသလဲ။',
                )}
              </p>
            </section>

            {/* 03 · Repeated Filters */}
            <section className="prose">
              <h2 id="sec-kernel">
                <span className="section-index terracotta">{pick(lang, '03 · Repeated Filters', '03 · Filter ထပ်သုံးခြင်း')}</span>
                <br />
                {pick(
                  lang,
                  'Iterating a single 5×5 depthwise filter',
                  '5×5 depthwise filter တစ်ခုတည်းကို အကြိမ်ကြိမ် ပြန်သုံးခြင်း',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  <>
                    Each pass of our looped <Term id="convnext">ConvNeXt block</Term> <Cite id="liu2022" /> follows four operations. It blends the previous hidden state <Tex tex="h_{t-1}" /> with stem features <Tex tex="x_0" /> through <Term id="input-injection">input recall</Term> (parameterized here by <strong>Input Recall (α)</strong>), applies a per-channel 5×5 <Term id="depthwise-conv">depthwise convolution</Term>, mixes channels inside a <Term id="channel-mlp">channel MLP</Term>, and adds the result back scaled by a small learned <Term id="layerscale">LayerScale</Term> <Cite id="touvron2021" /> gain <Tex tex="\gamma" /> (<strong>Residual Scale (γ)</strong>).
                  </>,
                  <>
                    Looped <Term id="convnext">ConvNeXt block</Term> <Cite id="liu2022" /> ရဲ့ pass တိုင်းမှာ အဆင့်လေးဆင့် လုပ်ပါတယ်။ အရင် hidden state <Tex tex="h_{t-1}" /> နဲ့ stem feature <Tex tex="x_0" /> ကို <Term id="input-injection">input recall</Term> (ဒီမှာ <strong>Input Recall (α)</strong> လို့ နာမည်ပေးထားပါတယ်) ကနေ ပေါင်းစပ်ပါတယ်။ အဲဒီနောက် channel တစ်ခုချင်းစီအပေါ် 5×5 <Term id="depthwise-conv">depthwise convolution</Term> လုပ်ပါတယ်၊ <Term id="channel-mlp">channel MLP</Term> ထဲမှာ channel တွေ ရောစပ်ပါတယ်၊ ပြီးရင် သင်ယူထားတဲ့ <Term id="layerscale">LayerScale</Term> <Cite id="touvron2021" /> ကိန်းသေး <Tex tex="\gamma" /> (<strong>Residual Scale (γ)</strong>) နဲ့ မြှောက်ပြီး ပြန်ပေါင်းထည့်ပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  'The interactive figure below strips that block down to one grayscale channel so the mechanics stay legible.',
                  'အလုပ်လုပ်ပုံကို ရှင်းရှင်းလင်းလင်း မြင်ရအောင် အောက်က Figure 3 မှာ အဲဒီ block ကို grayscale channel တစ်ခုတည်းအဖြစ် လျှော့ချပြထားပါတယ်။',
                )}
              </p>
            </section>

            <LabPrompt>
              {pick(
                lang,
                <>
                  Load the <strong>Vertical Edge</strong> pattern and place the 5×5 box across the boundary to inspect the elementwise products. Lower <strong>Input Recall (α)</strong> toward zero to observe edge drift without <Tex tex="x_0" />, then raise <strong>Residual Scale (γ)</strong> to observe state amplification.
                </>,
                <>
                  <strong>ဒေါင်လိုက် အနား (Vertical Edge)</strong> pattern ကို ရွေးပြီး 5×5 အကွက်ကို အနားသတ်မျဉ်းပေါ် တင်ကြည့်ရင်း တစ်ကွက်ချင်း မြှောက်လဒ်တွေကို စစ်ကြည့်ပါ။ <Tex tex="x_0" /> မပါတဲ့အခါ အနားသတ် ဘယ်လို ပျက်သွားလဲဆိုတာ ကြည့်ဖို့ <strong>Input Recall (α)</strong> ကို သုညဘက် လျှော့ကြည့်ပါ၊ ပြီးရင် <strong>Residual Scale (γ)</strong> ကို တိုးပြီး state တန်ဖိုး ဘယ်လို ကြီးလာလဲဆိုတာ ကြည့်ပါ။
                </>,
              )}
            </LabPrompt>

            <ConvolutionLoupeLab internals={internals} compare={compare} />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    The trained checkpoints settle on a conservative balance. Mean LayerScale <Tex tex="\gamma" /> lands near 0.16, so each loop adds a small residual update relative to the existing state <Tex tex="h_{t-1}" />. Inside the injection layer, nearly half of the static weight magnitude (48.6%) sits on <Tex tex="x_0" />. Opening the <strong>8-Layer Deep vs. Looped</strong> tab illustrates the structural difference between unrolled and shared depth: the unrolled CNN learns distinct spatial filters at layers 1, 4, and 8, whereas the looped CNN reuses one 5×5 bank and relies on its evolving state and channel MLP to change features across passes.
                  </>,
                  <>
                    လေ့ကျင့်ထားတဲ့ checkpoint တွေက ထိန်းထိန်းသိမ်းသိမ်း အချိုးအစားတစ်ခုဆီ ရောက်နေတာကို တွေ့ရပါတယ်။ ပျမ်းမျှ LayerScale <Tex tex="\gamma" /> က 0.16 ဝန်းကျင်ပဲ ရှိတာမို့ loop တစ်ခါပတ်တိုင်း ရှိပြီးသား state <Tex tex="h_{t-1}" /> အပေါ် နည်းနည်းလေးပဲ ပြင်ထည့်ပေးပါတယ်။ Input injection layer ထဲမှာလည်း weight ပမာဏရဲ့ တစ်ဝက်နီးပါး (48.6%) က <Tex tex="x_0" /> ဘက်မှာ ရှိနေပါတယ်။ <strong>Deep vs. Looped နဲ့ Substep Norm တွေ</strong> tab ကို ဖွင့်ကြည့်ရင် ကွာခြားချက်ကို မြင်နိုင်ပါတယ်။ Unrolled CNN က layer 1၊ 4 နဲ့ 8 မှာ filter မတူတာတွေ သင်ယူပါတယ်။ Looped CNN ကတော့ 5×5 filter တစ်စုံတည်းကိုပဲ ပြန်သုံးရင်း ပြောင်းလဲနေတဲ့ state နဲ့ channel MLP အပေါ် မူတည်ပြီး pass တိုင်းမှာ feature တွေ ပြောင်းသွားပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  'A single grayscale kernel isolates local updates, yet full inference runs 192 CNN channels or 6 ViT attention heads together on RGB images. To compare how both trained models refine a whole photograph from pass 1 through pass 16, we place their internal trajectories side by side next.',
                  'Grayscale kernel တစ်ခုတည်းနဲ့ local ပြုပြင်မှုကို မြင်ရပေမဲ့ လက်တွေ့ RGB ဓာတ်ပုံတွေပေါ်မှာတော့ CNN channel 192 ခု ဒါမှမဟုတ် ViT attention head 6 ခု အတူတကွ အလုပ်လုပ်ကြပါတယ်။ လေ့ကျင့်ထားတဲ့ model နှစ်ခုစလုံး pass 1 ကနေ pass 16 အထိ ဓာတ်ပုံတစ်ပုံလုံးကို ဘယ်လို ပြင်သွားသလဲဆိုတာ ယှဉ်ကြည့်ဖို့ နောက်အခန်းမှာ ဘေးချင်းယှဉ် ပြထားပါတယ်။',
                )}
              </p>
            </section>

            {/* 04 · CNN vs. ViT */}
            <section className="prose">
              <h2 id="sec-microscope">
                <span className="section-index terracotta">{pick(lang, '04 · CNN vs. ViT', '04 · CNN နဲ့ ViT')}</span>
                <br />
                {pick(
                  lang,
                  'Comparing looped CNN and ViT trajectories',
                  'Looped CNN နဲ့ ViT ရဲ့ အတွင်းပိုင်း ပြောင်းလဲမှု နှိုင်းယှဉ်ချက်',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  <>
                    Figure 4 locks both trained models to the same input photograph, patch coordinate, and pass index. The <strong>Spatial Focus</strong> view overlays the CNN&apos;s local neighborhood and per-step change sparkline beside the ViT&apos;s single-step <Term id="self-attention">self-attention</Term> <Tex tex="A_t" />, multi-hop <Term id="attention-rollout">attention rollout</Term> <Cite id="abnar2020" /> <Tex tex="\tilde{A}_t" />, and shift <Tex tex="A_8 - A_1" />.
                  </>,
                  <>
                    Figure 4 မှာ model နှစ်ခုစလုံးကို တူညီတဲ့ ဓာတ်ပုံ၊ patch တည်နေရာနဲ့ pass အဆင့်ပေါ်မှာ ချိန်ကိုက်ထားပါတယ်။ <strong>နေရာအလိုက် Focus</strong> view မှာ CNN ရဲ့ အနီးအနား အကွက်နဲ့ pass အလိုက် ပြောင်းလဲမှု sparkline ကို ပြသထားပြီး ဘေးမှာတော့ ViT ရဲ့ single-step <Term id="self-attention">self-attention</Term> <Tex tex="A_t" />၊ multi-hop <Term id="attention-rollout">attention rollout</Term> <Cite id="abnar2020" /> <Tex tex="\tilde{A}_t" /> နဲ့ ပြောင်းလဲမှု <Tex tex="A_8 - A_1" /> တို့ကို ပြထားပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    Two additional views expose what the representations carry. <strong>Patch Logits</strong> applies the <Term id="spatial-logit-lens">Spatial Logit Lens</Term> <Cite id="nostalgebraist2020" /> before <Term id="global-avg-pool">global pooling</Term> to map which locations already favor the true class. <strong>Channels &amp; Attention Heads</strong> shows globally normalized channel maps and tracks each ViT head&apos;s mean attention distance across passes 1 to 16.
                  </>,
                  <>
                    နောက်ထပ် view နှစ်ခုကတော့ အတွင်းပိုင်း representation ထဲ ဘာတွေ ပါနေလဲဆိုတာ ဖော်ပြပါတယ်။ <strong>Patch Logit တွေ</strong> က <Term id="global-avg-pool">global pooling</Term> မလုပ်ခင် <Term id="spatial-logit-lens">Spatial Logit Lens</Term> <Cite id="nostalgebraist2020" /> ကို သုံးပြီး ဘယ်နေရာတွေက class အမှန်ဘက် အားသာနေပြီလဲဆိုတာ ပြပါတယ်။ <strong>Channel နဲ့ Attention Head တွေ</strong> ကတော့ normalize လုပ်ထားတဲ့ channel map တွေနဲ့ pass 1 ကနေ 16 အတွင်း ViT head တစ်ခုချင်းစီရဲ့ ပျမ်းမျှ attention အကွာအဝေးကို ပြထားပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <LabPrompt>
              {pick(
                lang,
                <>
                  Move the pointer across either photo to compare the CNN neighborhood with ViT attention arcs, toggle <strong>Patch Logits</strong> between pass 1 and pass 8, then inspect per-head distances under <strong>Channels &amp; Attention Heads</strong>.
                </>,
                <>
                  ပုံတစ်ပုံခုပေါ်မှာ mouse တင်ရွှေ့ပြီး CNN ရဲ့ အနီးအနား အကွက်နဲ့ ViT ရဲ့ attention မျဉ်းကွေးတွေကို နှိုင်းယှဉ်ကြည့်ပါ။ ပြီးရင် <strong>Patch Logit တွေ</strong> ကို pass 1 နဲ့ pass 8 ကြား ပြောင်းကြည့်ပြီး <strong>Channel နဲ့ Attention Head တွေ</strong> ထဲက head အလိုက် အကွာအဝေးကို စစ်ကြည့်ပါ။
                </>,
              )}
            </LabPrompt>

            <SplitVisionMicroscope data={internals} />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    Comparing both models side by side clarifies how their <Term id="inductive-bias">inductive biases</Term> shape iterative refinement. In the looped CNN, early updates cluster along local edges and positive patch logits spread outward as the receptive field widens. In the looped ViT, all 6 attention heads reuse one set of Q, K, and V projection matrices on every pass. Even so, the head-distance chart indicates that individual heads shift between tighter local focus and broader global mixing as the token representations change with <Tex tex="t" />.
                  </>,
                  <>
                    Model နှစ်ခုကို ဘေးချင်းယှဉ်ကြည့်ရင် သူတို့ရဲ့ <Term id="inductive-bias">inductive bias</Term> တွေက အကြိမ်ကြိမ် ပြင်ဆင်မှုအပေါ် ဘယ်လို သက်ရောက်သလဲဆိုတာ ပိုရှင်းသွားပါတယ်။ Looped CNN မှာ အစောပိုင်း ပြောင်းလဲမှုတွေက local အနားသတ်တွေနားမှာ စုနေပြီး receptive field ကျယ်လာတာနဲ့အမျှ positive patch logit တွေ အပြင်ဘက်ကို ပျံ့သွားပါတယ်။ Looped ViT မှာတော့ attention head 6 ခုစလုံးက pass တိုင်းမှာ Q, K, V projection matrix တစ်စုံတည်းကိုပဲ ပြန်သုံးပါတယ်။ ဒါပေမဲ့ token representation တွေ <Tex tex="t" /> နဲ့အတူ ပြောင်းလာတဲ့အခါ head တစ်ခုချင်းစီက အနီးအနားကို ကျဉ်းကျဉ်း အာရုံစိုက်တာနဲ့ ပုံတစ်ပုံလုံးကို ကျယ်ကျယ် ရောစပ်ကြည့်တာကြားမှာ ပြောင်းလဲနေတာကို head-distance ဂရပ်မှာ တွေ့ရပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    Internal activations and attention arcs still measure correlation inside an undisturbed forward pass. They cannot verify whether a bright patch or the <Tex tex="x_0" /> recall branch is causally necessary for the final prediction. To test dependency directly, we need to alter the pixels or zero internal pathways mid-loop and observe how class probabilities respond.
                  </>,
                  <>
                    အတွင်းပိုင်း activation နဲ့ attention မျဉ်းတွေဟာ ပုံမှန် forward pass ထဲက ဆက်စပ်မှုကိုပဲ တိုင်းတာတာပါ။ လင်းနေတဲ့ patch တစ်ခု ဒါမှမဟုတ် <Tex tex="x_0" /> recall လမ်းကြောင်းဟာ နောက်ဆုံး ခန့်မှန်းချက်အတွက် တကယ် မရှိမဖြစ် လိုအပ်သလားဆိုတာ အတည်မပြုနိုင်ပါဘူး။ မှီခိုမှုကို တိုက်ရိုက်စမ်းဖို့ pixel တွေကို ပြောင်းကြည့်တာ ဒါမှမဟုတ် loop အလယ်မှာ လမ်းကြောင်းတွေကို zero ဖြတ်ချကြည့်ပြီး ခန့်မှန်းချက် ဘယ်လို ပြောင်းသွားလဲ စောင့်ကြည့်ဖို့ လိုပါတယ်။
                  </>,
                )}
              </p>
            </section>

            {/* 05 · Live Interventions */}
            <section className="prose">
              <h2 id="sec-surgery">
                <span className="section-index viridian">{pick(lang, '05 · Live Interventions', '05 · လက်တွေ့ ဝင်ရောက်စမ်းခြင်း')}</span>
                <br />
                {pick(
                  lang,
                  'What happens when input regions or recall pathways are ablated?',
                  'ပုံအစိတ်အပိုင်း ဒါမှမဟုတ် recall လမ်းကြောင်းကို ဖြတ်တောက်လိုက်ရင် ဘာဖြစ်မလဲ',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  <>
                    Both looped models are exported as three separate <Term id="onnx-wasm">ONNX graphs</Term> (<code>stem</code>, <code>step</code>, and <code>head</code>) and executed locally in the browser via WebAssembly <Cite id="onnxruntime" />. Because the browser runs the loop one pass at a time, we can intervene between iterations without retraining.
                  </>,
                  <>
                    Looped model နှစ်ခုစလုံးကို <Term id="onnx-wasm">ONNX graph</Term> သုံးခု (<code>stem</code>၊ <code>step</code>၊ <code>head</code>) ခွဲပြီး ထုတ်ထားကာ browser ထဲမှာ WebAssembly <Cite id="onnxruntime" /> နဲ့ တိုက်ရိုက် run ထားပါတယ်။ Browser က loop ကို pass တစ်ခုချင်းစီ run ပေးနေတာမို့ ပြန်လေ့ကျင့်စရာ မလိုဘဲ pass တွေကြားမှာ ဝင်ရောက် ပြင်ဆင်စမ်းသပ်နိုင်ပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <LabPrompt>
              {pick(
                lang,
                <>
                  Paint over any region of the image, upload a custom photo, disable <Tex tex="x_0" /> recall after pass 1 or pass 4, or rescale <Tex tex="\gamma" />. Delta numbers next to each probability bar show the percentage-point change relative to the clean 8-pass baseline.
                </>,
                <>
                  ပုံပေါ်က ကြိုက်တဲ့နေရာကို ဖုံးအုပ် (occlusion) ကြည့်ပါ၊ ကိုယ့်ဓာတ်ပုံ တင်ကြည့်ပါ၊ <strong>t &gt; 1 မှာ 0</strong> ဒါမှမဟုတ် <strong>t &gt; 4 မှာ 0</strong> နဲ့ pass 1 သို့မဟုတ် pass 4 ပြီးနောက် <Tex tex="x_0" /> recall ကို ပိတ်ကြည့်ပါ၊ ဒါမှမဟုတ် <Tex tex="\gamma" /> တန်ဖိုးကို ချိန်ကြည့်ပါ။ Probability bar တစ်ခုချင်းစီဘေးက delta ဂဏန်းတွေက မူလ 8-pass ရလဒ်ထက် ဘယ်နှ point ပြောင်းသွားလဲဆိုတာ ပြပါတယ်။
                </>,
              )}
            </LabPrompt>

            <LiveVisionSurgeryLab data={internals} />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    On <strong>English springer</strong>, occluding the center foreground sharply reduces true-class probability in both models (by 66 points on the CNN and 41 points on the ViT). That confirms the highlighted central logits correspond to causal reliance on the subject. Zeroing the <Tex tex="x_0" /> recall branch after pass 1 also degrades predictions (dropping CNN probability by 57 points) because the shared block was trained to receive stem features at every step.
                  </>,
                  <>
                    <strong>English springer</strong> ပုံမှာ အလယ်က ခွေးနေရာကို ဖုံးလိုက်ရင် model နှစ်ခုစလုံးရဲ့ အမှန်ဖြေနိုင်မှု probability ဟာ သိသိသာသာ ကျသွားပါတယ် (CNN မှာ 66 points နဲ့ ViT မှာ 41 points)။ အဲဒါက အလယ်ပိုင်း logit တွေ လင်းနေတာဟာ အရာဝတ္ထုအပေါ် တကယ် မှီခိုနေတာကြောင့်ဆိုတာ အတည်ပြုပေးပါတယ်။ Pass 1 ပြီးနောက် <Tex tex="x_0" /> recall လမ်းကြောင်းကို zero ဖြတ်ချလိုက်ရင်လည်း shared block က pass တိုင်းမှာ stem feature လက်ခံဖို့ လေ့ကျင့်ထားတာမို့ CNN probability 57 points ကျဆင်းသွားပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    If you push the <strong>Passes (T)</strong> slider in Figure 5 past the training depth of 8 toward 16, confidence often stops improving and begins to drift. Because the shared block receives no explicit step counter, we can iterate it past pass 8 across the full 3,925-image validation set. That raises a central test for iterative networks: does looping longer keep refining accuracy, settle onto a stable solution, or degrade?
                  </>,
                  <>
                    Figure 5 က <strong>Pass အရေအတွက် T</strong> slider ကို လေ့ကျင့်ထားတဲ့ 8 ကျော်ပြီး 16 ဘက် ဆွဲလိုက်ရင် ယုံကြည်မှု (confidence) က ဆက်မတက်တော့ဘဲ ရွေ့သွားတာမျိုး တွေ့ရတတ်ပါတယ်။ Shared block ထဲမှာ pass အရေအတွက် ပြောပြတဲ့ counter မပါတဲ့အတွက် 3,925 ပုံရှိတဲ့ validation set တစ်ခုလုံးပေါ်မှာ pass 8 ကျော်အထိ ဆက် run စမ်းနိုင်ပါတယ်။ ဒီကနေ အရေးကြီးတဲ့ မေးခွန်းတစ်ခု ထွက်လာပါတယ်။ Loop ပိုပတ်ရင် accuracy ဆက်တက်မလား၊ တည်ငြိမ်တဲ့ အဖြေတစ်ခုမှာ ရပ်သွားမလား၊ ဒါမှမဟုတ် ပြန်ကျသွားမလား။
                  </>,
                )}
              </p>
            </section>

            {/* 06 · Depth Extrapolation */}
            <section className="prose">
              <h2 id="sec-extrapolation">
                <span className="section-index ochre">{pick(lang, '06 · Depth Extrapolation', '06 · Depth Extrapolation')}</span>
                <br />
                {pick(
                  lang,
                  'Iterating past the training depth',
                  'လေ့ကျင့်ထားတဲ့အဆင့်ထက် ကျော်ပြီး loop ထပ်ပတ်ခြင်း',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  <>
                    Both Imagenette models were trained up to 8 passes (<Tex tex="t = 1 \dots 8" />). To test whether the shared block learned a repeatable update rule that holds beyond its training horizon, we evaluated both checkpoints from pass 1 to pass 24 on the full validation set.
                  </>,
                  <>
                    Imagenette model နှစ်ခုစလုံးကို 8 passes (<Tex tex="t = 1 \dots 8" />) အထိပဲ လေ့ကျင့်ပေးထားပါတယ်။ မျှဝေသုံးတဲ့ block က လေ့ကျင့်ထားတဲ့ အဆင့်ထက် ကျော်သွားရင်လည်း တည်ငြိမ်တဲ့ ပြုပြင်မှုစည်းမျဉ်းတစ်ခုကို သင်ယူမိရဲ့လားလို့ စမ်းသပ်ဖို့ checkpoint နှစ်ခုစလုံးကို validation set အပြည့်ပေါ်မှာ pass 1 ကနေ pass 24 အထိ တိုင်းတာကြည့်ထားပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <LabPrompt>
              {pick(
                lang,
                'Sketch an expected accuracy trajectory across passes 9 to 24 in the amber region, then reveal the validation run and inspect the norm diagnostics beneath the main plot.',
                'ပယင်းရောင် အကွက်ထဲက pass 9 ကနေ 24 အထိမှာ သင်ထင်တဲ့ accuracy မျဉ်းကြောင်းကို အရင်ဆွဲကြည့်ပါ။ အဲဒီနောက် validation ရလဒ်ကို ဖော်ကြည့်ပြီး အဓိက ဂရပ်အောက်က norm တိုင်းတာချက်တွေကို ဆက်စစ်ကြည့်ပါ။',
              )}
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
                    1→8: +{cnnSweep.transitions_1_to_8?.wrongToRight ?? 0} / −{cnnSweep.transitions_1_to_8?.rightToWrong ?? 0} {pick(lang, 'images', 'ပုံ')}
                  </div>
                </div>
                <div className="stat-cell">
                  <div className="stat-k">ViT (pass 1 → 8 → 24)</div>
                  <div className="stat-v">
                    {(vitSweep.accuracy[0] * 100).toFixed(1)} → {(vitSweep.accuracy[7] * 100).toFixed(1)} → {(vitSweep.accuracy[vitSweep.accuracy.length - 1] * 100).toFixed(1)}%
                  </div>
                  <div className="stat-sub">
                    1→8: +{vitSweep.transitions_1_to_8?.wrongToRight ?? 0} / −{vitSweep.transitions_1_to_8?.rightToWrong ?? 0} {pick(lang, 'images', 'ပုံ')}
                  </div>
                </div>
                <div className="stat-cell">
                  <div className="stat-k">{pick(lang, 'Root Cause', 'အဓိက အကြောင်းရင်း')}</div>
                  <div className="stat-v" style={{ color: '#b91c1c' }}>1/t drift</div>
                  <div className="stat-sub">{pick(lang, 'Unnormalized h grows linearly', 'Normalize မလုပ်တဲ့ h က မျဉ်းဖြောင့်အတိုင်း ဆက်တိုက်တက်')}</div>
                </div>
                <div className="stat-cell">
                  <div className="stat-k">{pick(lang, 'Stabilized Fix (pass 24)', 'တည်ငြိမ်အောင် ပြင်ထား (pass 24)')}</div>
                  <div className="stat-v" style={{ color: '#15803d' }}>
                    {compare?.stabilizedSweep
                      ? `${(compare.stabilizedSweep.accuracy[compare.stabilizedSweep.accuracy.length - 1] * 100).toFixed(1)}%`
                      : 'N/A'}
                  </div>
                  <div className="stat-sub">
                    <Term id="pre-norm-inject">{pick(lang, 'Pre-norm recall', 'Pre-norm recall')}</Term> + <Term id="detached-warmup">{pick(lang, 'warm-up', 'warm-up')}</Term>
                  </div>
                </div>
              </div>
            )}

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    Past pass 8, validation accuracy drops 12.1 points on the looped CNN (84.1% to 72.0%) and 16.6 points on the looped ViT (77.4% to 60.8%), while prediction <Term id="entropy">entropy</Term> climbs and cross-pass <Term id="linear-cka">Linear CKA</Term> <Cite id="kornblith2019" /> drops below its pass-8 alignment. At first glance, the <strong>Relative Residual</strong> plot (<Tex tex="\|\Delta h_t\|_2 / \|h_t\|_2" />) can mislead: it decays smoothly toward zero, which resembles convergence to a <Term id="fixed-point">fixed point</Term>.
                  </>,
                  <>
                    Pass 8 ကျော်သွားတာနဲ့ validation accuracy ဟာ looped CNN မှာ 12.1 points (84.1% ကနေ 72.0%)၊ looped ViT မှာ 16.6 points (77.4% ကနေ 60.8%) ကျသွားပါတယ်။ တစ်ချိန်တည်းမှာပဲ ခန့်မှန်းချက်ရဲ့ <Term id="entropy">entropy</Term> တက်လာပြီး pass အချင်းချင်း တူညီမှုကို တိုင်းတဲ့ <Term id="linear-cka">Linear CKA</Term> <Cite id="kornblith2019" /> က pass 8 အဆင့်အောက်ကို ကျဆင်းသွားပါတယ်။ အပေါ်ယံကြည့်ရင် <strong>Relative အချိုး (‖Δh‖/‖h‖)</strong> ဂရပ် (<Tex tex="\|\Delta h_t\|_2 / \|h_t\|_2" />) က အထင်မှားစရာ ဖြစ်နိုင်ပါတယ်။ သုညဆီ ချောချောမွေ့မွေ့ ဆင်းသွားတာမို့ <Term id="fixed-point">fixed point</Term> တစ်ခုဆီ ရောက်ပြီး ရပ်သွားပြီလို့ ထင်စရာပါ။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    Switching to <strong>Raw State Norm</strong> reveals <Term id="linear-ray-drift">linear ray drift</Term>. The per-step update norm <Tex tex="\|\Delta h_t\|_2" /> remains roughly constant (around 30 on the CNN), while the cumulative state norm <Tex tex="\|h_t\|_2" /> grows linearly from 65 at pass 1 to 549 at pass 24. A constant numerator divided by a linearly growing denominator falls like <Tex tex="1/t" /> even as the state keeps moving. Meanwhile, concatenating an expanding <Tex tex="h_{t-1}" /> with fixed-norm <Tex tex="x_0" /> dilutes the effective share of <Tex tex="x_0" /> from 51.6% down to 10.6%.
                  </>,
                  <>
                    <strong>State Norm နဲ့ x₀ ပါဝင်နှုန်း</strong> ကို ပြောင်းကြည့်လိုက်မှ <Term id="linear-ray-drift">linear ray drift</Term> ဖြစ်နေတာကို မြင်ရပါတယ်။ Pass တစ်ခုချင်းစီရဲ့ ပြောင်းလဲမှု norm <Tex tex="\|\Delta h_t\|_2" /> က မပြောင်းဘဲ (CNN မှာ 30 ဝန်းကျင်) ရှိနေပေမဲ့ စုပေါင်း hidden state norm <Tex tex="\|h_t\|_2" /> က pass 1 မှာ 65 ကနေ pass 24 မှာ 549 အထိ မျဉ်းဖြောင့်အတိုင်း ဆက်တိုက် တက်သွားပါတယ်။ ပိုင်းဝေက ကိန်းသေဖြစ်ပြီး ပိုင်းခြေက မျဉ်းဖြောင့်အတိုင်း ကြီးလာတာကြောင့် state က ဆက်ရွေ့နေတာတောင် အချိုးက <Tex tex="1/t" /> အတိုင်း ကျနေတာပါ။ တစ်ချိန်တည်းမှာပဲ ပမာဏကြီးလာတဲ့ <Tex tex="h_{t-1}" /> နဲ့ norm ပုံသေဖြစ်တဲ့ <Tex tex="x_0" /> ကို ပေါင်းဆက်လိုက်တဲ့အတွက် <Tex tex="x_0" /> ရဲ့ လွှမ်းမိုးမှုအချိုးက 51.6% ကနေ 10.6% အထိ လျော့ကျသွားပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <RayDriftVectorVisual />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    To test that diagnosis, we retrained the looped CNN with <Term id="pre-norm-inject">pre-normalized recall</Term> (<Tex tex="[\mathrm{LN}(h_{t-1}),\, \mathrm{LN}(x_0)]" />) and <Term id="detached-warmup">detached random warm-up</Term> <Cite id="bansal2022" />. Effective <Tex tex="x_0" /> share holds near 46.3% through pass 24, and the extrapolation drop shrinks from −12.1 points to −1.8 points (82.5% to 80.7%).
                  </>,
                  <>
                    အဲဒီသုံးသပ်ချက်ကို အတည်ပြုဖို့ looped CNN ကို <Term id="pre-norm-inject">pre-normalized recall</Term> (<Tex tex="[\mathrm{LN}(h_{t-1}),\, \mathrm{LN}(x_0)]" />) နဲ့ <Term id="detached-warmup">detached random warm-up</Term> <Cite id="bansal2022" /> သုံးပြီး ပြန်လေ့ကျင့်ကြည့်ပါတယ်။ အဲဒီအခါ pass 24 အထိ <Tex tex="x_0" /> ရဲ့ အချိုးက 46.3% ဝန်းကျင်မှာ ငြိမ်နေပြီး extrapolation ကျဆင်းမှုက −12.1 points ကနေ −1.8 points (82.5% ကနေ 80.7%) အထိ သိသိသာသာ နည်းသွားပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <DetachedWarmupVisual />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  'Extrapolation stability covers passes 9 through 24, yet we still need to compare parameter savings against compute across all eight vision models and check which training choices break looped models within their 8-pass budget.',
                  'Pass 9 ကနေ 24 အထိ တည်ငြိမ်မှုကို ကြည့်ပြီးပြီဆိုတော့၊ vision model ရှစ်ခုစလုံးရဲ့ parameter ချွေတာမှုနဲ့ compute ကုန်ကျစရိတ်ကို နှိုင်းယှဉ်ဖို့နဲ့ 8-pass အတွင်းမှာ ဘယ်လို လေ့ကျင့်မှု ရွေးချယ်ချက်တွေက looped model ကို ပျက်စေသလဲဆိုတာ ဆက်စစ်ကြည့်ရအောင်။',
                )}
              </p>
            </section>

            {/* 07 · Efficiency & Ablations */}
            <section className="prose">
              <h2 id="sec-traps">
                <span className="section-index">{pick(lang, '07 · Efficiency & Ablations', '07 · Efficiency နဲ့ Ablations')}</span>
                <br />
                {pick(
                  lang,
                  'Parameter savings and training failure modes',
                  'Parameter ချွေတာမှုနဲ့ လေ့ကျင့်မှုဆိုင်ရာ ပြဿနာများ',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  <>
                    The scatter plot in Figure 7 compares all eight Imagenette models by parameter count and <Term id="flops">FLOPs</Term>, alongside a breakdown of how many parameters sit inside each model&apos;s stem versus its shared block. Underneath the frontier plot, an ablation suite isolates three core choices on the looped ConvNeXt baseline: <Term id="layernorm">LayerNorm</Term> <Cite id="ba2016" /> versus <Term id="batchnorm-trap">shared BatchNorm2d</Term> <Cite id="ioffe2015" />, <Tex tex="x_0" /> input injection, and <Term id="progressive-supervision">progressive supervision</Term> on intermediate passes.
                  </>,
                  <>
                    Figure 7 က scatter plot မှာ Imagenette model ရှစ်ခုစလုံးကို parameter အရေအတွက်နဲ့ <Term id="flops">FLOPs</Term> အလိုက် နှိုင်းယှဉ်ထားပြီး၊ model တစ်ခုချင်းစီရဲ့ stem နဲ့ shared block ထဲမှာ parameter ဘယ်လောက်စီ ရှိသလဲဆိုတာလည်း ခွဲပြထားပါတယ်။ အောက်ဘက်မှာတော့ looped ConvNeXt baseline ပေါ်မှာ အဓိက ရွေးချယ်မှု သုံးခုကို တစ်ချက်ချင်း ဖြုတ်စမ်းခြင်း (ablation) လုပ်ထားပါတယ်။ <Term id="layernorm">LayerNorm</Term> <Cite id="ba2016" /> အစား <Term id="batchnorm-trap">shared BatchNorm2d</Term> <Cite id="ioffe2015" /> သုံးတာ၊ <Tex tex="x_0" /> input injection ဖြုတ်တာ နဲ့ အလယ် pass တွေပေါ်မှာ <Term id="progressive-supervision">progressive supervision</Term> ဖြုတ်ပြီး နောက်ဆုံး pass တစ်ခုတည်းကိုပဲ loss တွက်တာတို့ ဖြစ်ပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <PredictGate
              prompt={pick(
                lang,
                'Starting from the baseline looped ConvNeXt (LayerNorm + x₀ recall + progressive loss), which single change reduces pass-4 accuracy most?',
                'Baseline looped ConvNeXt (LayerNorm + x₀ recall + progressive loss) ကနေ စရင် ဘယ်ပြောင်းလဲမှု တစ်ခုက pass-4 accuracy ကို အများဆုံး ကျစေသလဲ',
              )}
              options={[
                {
                  id: 'bn',
                  label: pick(lang, 'Swapping in shared BatchNorm2d', 'Shared BatchNorm2d နဲ့ အစားထိုးခြင်း'),
                  feedback: pick(
                    lang,
                    'Shared BatchNorm2d is the second largest drop, lowering pass-4 accuracy from 84.2% to 73.1% (−11.1 pts) and peak accuracy to 81.5%.',
                    'Shared BatchNorm2d က ဒုတိယ အများဆုံး ကျစေပါတယ်။ Pass-4 accuracy ကို 84.2% ကနေ 73.1% (−11.1 pts) နဲ့ အမြင့်ဆုံး accuracy ကို 81.5% အထိ လျှော့ချပါတယ်။',
                  ),
                },
                {
                  id: 'noinj',
                  label: pick(lang, 'Removing x₀ input injection', 'x₀ input injection ကို ဖြုတ်ခြင်း'),
                  feedback: pick(
                    lang,
                    'Removing x₀ has a small effect on 128×128 photos (−0.5 pts peak) and becomes much more consequential on tasks requiring long-range spatial propagation.',
                    '128×128 ဓာတ်ပုံတွေမှာ x₀ ဖြုတ်တာက သက်ရောက်မှု နည်းပါတယ် (အမြင့်ဆုံး accuracy −0.5 pts)။ ဒါပေမဲ့ အကွာအဝေး ရှည်ရှည် ချိတ်ဆက်ရတဲ့ task တွေမှာတော့ ပိုပြီး အရေးပါလာပါတယ်။',
                  ),
                },
                {
                  id: 'final',
                  label: pick(lang, 'Supervising final pass only', 'နောက်ဆုံး pass တစ်ခုတည်းကိုပဲ loss တွက်ခြင်း'),
                  isRight: true,
                  feedback: pick(
                    lang,
                    'Without progressive supervision, intermediate passes are never trained against the classifier head, dropping pass-4 accuracy from 84.2% to 67.4% (and pass-1 accuracy to 24.8%).',
                    'Progressive supervision မပါရင် အလယ် pass တွေကို classifier head နဲ့ မလေ့ကျင့်မိတဲ့အတွက် pass-4 accuracy ဟာ 84.2% ကနေ 67.4% (နဲ့ pass-1 accuracy က 24.8%) အထိ ကျသွားပါတယ်။',
                  ),
                },
              ]}
            />

            <LabPrompt>
              {pick(
                lang,
                <>
                  Switch the scatter axis between <strong>Params (M)</strong> and <strong>FLOPs (G)</strong>, adjust <strong>Test loops T</strong>, and step through the three ablation tabs to compare LayerNorm with shared BatchNorm2d, <Tex tex="x_0" /> removal, and final-step-only supervision.
                </>,
                <>
                  Scatter axis ကို <strong>Params (M)</strong> နဲ့ <strong>FLOPs (G)</strong> ကြား ပြောင်းကြည့်ပါ၊ <strong>Test loops T</strong> ကို ချိန်ညှိပြီး ablation tab သုံးခုဖြစ်တဲ့ <strong>1. Shared BatchNorm</strong>၊ <strong>2. x₀ Injection မပါ</strong> နဲ့ <strong>3. နောက်ဆုံး pass loss သီးသန့်</strong> တို့ကို တစ်ခုချင်း ဖွင့်ကြည့်ပါ။
                </>,
              )}
            </LabPrompt>

            <ElasticFrontierAndAblations benchmarks={act1} ablations={ablations} />

            {mShallow && mDeep && mLoop && mVitDeep && mVitLoop && (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>{pick(lang, 'Family', 'အမျိုးအစား')}</th>
                      <th className="num">Params</th>
                      <th className="num">FLOPs</th>
                      <th className="num">{pick(lang, 'Best Val Acc', 'အမြင့်ဆုံး Val Acc')}</th>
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
                {pick(
                  lang,
                  'Three patterns stand out in the benchmarks and ablations. First, the stem breakdown explains why the 1-block shallow CNN already scores 83.5%: the looped ConvNeXt places 62.3% of its weights in its 3-layer strided stem, whereas the looped ViT places 91.9% inside its shared block. Second, reusing one BatchNorm2d layer across all 8 passes costs 11.1 points at pass 4 (84.2% to 73.1%) because a single running mean and variance cannot match both early and late activation spreads. Third, supervising only pass 8 retains peak accuracy (85.6%) yet breaks early exiting, pulling pass 4 down to 67.4% and pass 1 to 24.8%.',
                  'Benchmark နဲ့ ablation ရလဒ်တွေမှာ အချက်သုံးချက် ထင်ရှားပါတယ်။ ပထမတစ်ချက်က 1-block shallow CNN က 83.5% ရနေတာကို stem ခွဲခြမ်းချက်က ရှင်းပြပါတယ်။ Looped ConvNeXt က သူ့ရဲ့ weight 62.3% ကို 3-layer strided stem ထဲ ထည့်ထားပြီး looped ViT ကတော့ 91.9% ကို shared block ထဲ ထည့်ထားပါတယ်။ ဒုတိယအချက်က BatchNorm2d layer တစ်ခုတည်းကို 8 passes စလုံး မျှသုံးတာကြောင့် running mean နဲ့ variance တစ်ခုတည်းက အစောပိုင်းနဲ့ နောက်ပိုင်း activation ဖြန့်ဝေမှုတွေနဲ့ မကိုက်ဘဲ pass 4 မှာ 11.1 points (84.2% ကနေ 73.1%) ကျသွားပါတယ်။ တတိယအချက်က pass 8 တစ်ခုတည်းကိုပဲ loss တွက်ရင် အမြင့်ဆုံး accuracy (85.6%) တော့ ထိန်းထားနိုင်ပေမဲ့ စောစောထွက်တာ (early exit) ပျက်သွားပြီး pass 4 က 67.4% နဲ့ pass 1 က 24.8% အထိ ကျသွားပါတယ်။',
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    One ablation result looks surprisingly mild: removing <Tex tex="x_0" /> input recall lowers Imagenette peak accuracy by only 0.5 points. On 128×128 photographs, 8 passes already span the entire image, so weight sharing primarily compresses parameters rather than expanding solvable problem sizes. To test where iteration and <Tex tex="x_0" /> recall matter most, we need a task whose required depth grows past any fixed training budget.
                  </>,
                  <>
                    Ablation ရလဒ်တစ်ခုကတော့ ထင်ထားတာလောက် သိသိသာသာ မကျပါဘူး။ <Tex tex="x_0" /> input recall ကို ဖြုတ်လိုက်တာ Imagenette ရဲ့ အမြင့်ဆုံး accuracy ကို 0.5 points ပဲ လျော့စေပါတယ်။ 128×128 ဓာတ်ပုံတွေမှာ 8 passes နဲ့တင် ပုံတစ်ပုံလုံးကို ရောက်ပြီးသားမို့ weight မျှဝေသုံးခြင်းက ပြဿနာအရွယ်အစား ပိုကြီးတာကို ဖြေရှင်းပေးတာထက် parameter လျှော့ချပေးဖို့ အဓိက ဖြစ်နေပါတယ်။ ဒီတော့ loop ထပ်ပတ်တာနဲ့ <Tex tex="x_0" /> recall က ဘယ်နေရာမှာ အရေးကြီးဆုံးလဲဆိုတာ စမ်းဖို့ လိုအပ်တဲ့ အနက်က လေ့ကျင့်ထားတဲ့ အကန့်အသတ်ထက် ပိုကြီးလာနိုင်တဲ့ task တစ်ခု လိုပါတယ်။
                  </>,
                )}
              </p>
            </section>

            {/* 08 · 2D Maze Solver */}
            <section className="prose">
              <h2 id="sec-mazes">
                <span className="section-index ochre">{pick(lang, '08 · 2D Maze Solver', '08 · 2D Maze ဖြေရှင်းခြင်း')}</span>
                <br />
                {pick(
                  lang,
                  'Do extra passes generalize to larger unseen grids?',
                  'Loop ပိုပတ်ရင် မမြင်ဖူးသေးတဲ့ grid အကြီးတွေအထိ ဖြေရှင်းနိုင်သလား',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  <>
                    Finding the shortest path through a 2D maze <Cite id="schwarzschild2021" /> requires propagating connectivity along winding corridors whose lengths grow with grid size. A fixed-depth network has a rigid ceiling on how far information can travel in one forward pass, whereas a recurrent <Term id="translation-equivariance">translation-equivariant</Term> block can run additional passes at test time.
                  </>,
                  <>
                    2D maze <Cite id="schwarzschild2021" /> တစ်ခုထဲက အတိုဆုံးလမ်းကြောင်းကို ရှာဖို့ grid အရွယ်အစား ကြီးလာတာနဲ့အမျှ ရှည်လာတဲ့ လမ်းကြားတွေတစ်လျှောက် ချိတ်ဆက်မှု အချက်အလက်ကို ပို့ဆောင်ပေးရပါတယ်။ အလွှာအရေအတွက် ပုံသေ network တွေမှာ တစ်ကြိမ် forward pass နဲ့ အချက်အလက် ရောက်နိုင်တဲ့ အကွာအဝေးက ကန့်သတ်ထားပါတယ်။ ပြန်ပတ်နိုင်တဲ့ <Term id="translation-equivariance">translation-equivariant</Term> block ကတော့ စမ်းသပ်ချိန်မှာ pass အရေအတွက် ပိုပြီး run နိုင်ပါတယ်။
                  </>,
                )}
              </p>
              <p>
                {pick(
                  lang,
                  <>
                    We trained three models exclusively on small <code>9×9</code> and <code>13×13</code> mazes (20 passes): a 2.28M-parameter fixed 20-layer CNN, a 133K-parameter looped Recall CNN with <Term id="detached-warmup">detached random warm-up</Term>, and a 52K-parameter looped ViT.
                  </>,
                  <>
                    Model သုံးခုစလုံးကို <code>9×9</code> နဲ့ <code>13×13</code> maze အသေးလေးတွေပေါ်မှာပဲ (20 passes) လေ့ကျင့်ပေးထားပါတယ်။ 2.28M parameter ရှိတဲ့ ပုံသေ 20-layer CNN၊ <Term id="detached-warmup">detached random warm-up</Term> ပါတဲ့ 133K parameter looped Recall CNN နဲ့ 52K parameter looped ViT တို့ ဖြစ်ပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <LabPrompt>
              {pick(
                lang,
                <>
                  Switch to an unseen <code>21×21</code> grid, draw detour walls, and compare perturbing the hidden state <Tex tex="h_t" /> at step 15 against zeroing the <Tex tex="x_0" /> maze input at step 12.
                </>,
                <>
                  မမြင်ဖူးသေးတဲ့ <code>21×21</code> grid ကို ပြောင်းပြီး လမ်းလွှဲနံရံတွေ ဆွဲကြည့်ပါ။ အဲဒီနောက် <strong>t=15 မှာ hₜ နှောင့်ယှက်</strong> နဲ့ hidden state <Tex tex="h_t" /> ကို နှောင့်ယှက်တာနဲ့ <strong>t=12 မှာ x₀ ဖြတ်</strong> နဲ့ <Tex tex="x_0" /> maze input ကို zero ဖြတ်ချတာကို နှိုင်းယှဉ်ကြည့်ပါ။
                </>,
              )}
            </LabPrompt>

            <LiveMazeSurgeryLab data={act2} />

            {mazeNorm && mazeLoop && mazeVit && (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>
                        {pick(
                          lang,
                          'Maze Model (trained on 9×9 & 13×13, 20 passes)',
                          'Maze Model (9×9 နဲ့ 13×13 မှာ 20 passes လေ့ကျင့်ထား)',
                        )}
                      </th>
                      <th className="num">Params</th>
                      <th className="num">{pick(lang, '13×13 (seen)', '13×13 (မြင်ဖူး)')}</th>
                      <th className="num">{pick(lang, '19×19 (unseen)', '19×19 (မမြင်ဖူး)')}</th>
                      <th className="num">{pick(lang, '25×25 (unseen)', '25×25 (မမြင်ဖူး)')}</th>
                      <th className="num">{pick(lang, '31×31 (unseen)', '31×31 (မမြင်ဖူး)')}</th>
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
                {pick(
                  lang,
                  <>
                    On seen <code>13×13</code> mazes, both CNNs reach 100% exact match. On larger unseen grids, the fixed 20-layer CNN drops to 68.5% on <code>19×19</code> and 27.0% on <code>25×25</code> because its layer count cannot cover longer corridor paths. By running 40 to 80 passes, the 17× smaller looped Recall CNN reaches 92.5% on <code>19×19</code> and 66.5% on <code>25×25</code>. The looped ViT stops at 2.0% on <code>13×13</code> and 0.0% on larger grids because global patch attention lacks convolutional translation equivariance.
                  </>,
                  <>
                    မြင်ဖူးပြီးသား <code>13×13</code> maze တွေမှာ CNN နှစ်ခုစလုံး 100% အတိအကျ မှန်ပါတယ်။ မမြင်ဖူးသေးတဲ့ grid အကြီးတွေပေါ်မှာတော့ ပုံသေ 20-layer CNN ဟာ <code>19×19</code> မှာ 68.5% နဲ့ <code>25×25</code> မှာ 27.0% အထိ ကျသွားပါတယ်။ သူ့ရဲ့ layer အရေအတွက်က ပိုရှည်တဲ့ လမ်းကြောင်းတွေကို မရောက်နိုင်တော့လို့ပါ။ အရွယ်အစား 17× ပိုသေးတဲ့ looped Recall CNN ကတော့ 40 ကနေ 80 passes အထိ ပိုပတ်ပြီး <code>19×19</code> မှာ 92.5%၊ <code>25×25</code> မှာ 66.5% အထိ ရပါတယ်။ Looped ViT ကတော့ global patch attention မှာ convolution လို translation equivariance မပါတဲ့အတွက် <code>13×13</code> မှာ 2.0% နဲ့ ပိုကြီးတဲ့ grid တွေမှာ 0.0% ပဲ ရပါတယ်။
                  </>,
                )}
              </p>
            </section>

            <GridScalingEquivarianceVisual />

            <section className="prose">
              <p>
                {pick(
                  lang,
                  <>
                    The mid-loop interventions also resolve the open question about <Tex tex="x_0" /> recall from Section 07. Injecting heavy Gaussian noise into <Tex tex="h_t" /> at step 15 produces a brief spike on the delta curve, yet the looped CNN recovers the exact path because the clean maze walls stay accessible through <Tex tex="x_0" />. Zeroing <Tex tex="x_0" /> at step 12 removes the layout and degrades the path. Taken together, the natural-image benchmarks, norm diagnostics, and maze evaluations define clear boundaries for when weight-tied iteration helps.
                  </>,
                  <>
                    Loop အလယ်မှာ ဝင်ရောက်စမ်းသပ်တဲ့ ရလဒ်တွေက အခန်း 07 တုန်းက ကျန်ခဲ့တဲ့ <Tex tex="x_0" /> recall မေးခွန်းကိုလည်း အဖြေပေးပါတယ်။ Step 15 မှာ <Tex tex="h_t" /> ထဲကို Gaussian noise အများကြီး ထည့်လိုက်ရင် delta curve ပေါ်မှာ ခဏတာ တက်သွားပေမဲ့ နံရံပုံကြမ်း အစစ်က <Tex tex="x_0" /> ကနေ အမြဲပြန်ရနေတဲ့အတွက် looped CNN က လမ်းကြောင်းအမှန်ကို ပြန်ရှာနိုင်ပါတယ်။ Step 12 မှာ <Tex tex="x_0" /> ကို zero ဖြတ်ချလိုက်ရင်တော့ maze ပုံကြမ်း ပျောက်သွားပြီး လမ်းကြောင်း ပျက်သွားပါတယ်။ ဒီတော့ ဓာတ်ပုံ benchmark တွေ၊ norm တိုင်းတာချက်တွေ၊ maze စမ်းသပ်ချက်တွေအားလုံးကို ပေါင်းကြည့်ရင် weight-tied iteration ကို ဘယ်လိုအခြေအနေတွေမှာ သုံးသင့်လဲဆိုတာ ရှင်းရှင်းလင်းလင်း တွေ့ရပါတယ်။
                  </>,
                )}
              </p>
            </section>

            {/* 09 · Design Summary */}
            <section className="prose">
              <h2 id="sec-guide">
                <span className="section-index">{pick(lang, '09 · Design Summary', '09 · ဒီဇိုင်း အနှစ်ချုပ်')}</span>
                <br />
                {pick(
                  lang,
                  'Trade-offs of weight-tied vision models',
                  'Weight-tied vision model တွေရဲ့ အားသာချက်နဲ့ ကန့်သတ်ချက်များ',
                )}
              </h2>
              <p>
                {pick(
                  lang,
                  'Returning to the two questions from the introduction: weight sharing works well for compressing parameters on fixed-size images and for extending propagation depth on algorithmic grids, provided normalization and input recall stay balanced. The table below maps each engineering goal to the setup supported by these experiments.',
                  'နိဒါန်းက မေးခွန်းနှစ်ခုဆီ ပြန်ကြည့်ရင် normalization နဲ့ input recall သာ မျှတနေရင် weight မျှဝေသုံးခြင်းဟာ အရွယ်အစား ပုံသေဓာတ်ပုံတွေမှာ parameter လျှော့ချဖို့ရော၊ grid အကြီးတွေပေါ်မှာ လမ်းကြောင်းပို့ဆောင်မှု အနက်ကို တိုးချဲ့ဖို့ပါ အလုပ်ဖြစ်ပါတယ်။ အောက်က ဇယားမှာ စမ်းသပ်ချက်တွေကနေ ထောက်ခံတဲ့ ရွေးချယ်မှုတွေကို ရည်မှန်းချက်အလိုက် ဖော်ပြထားပါတယ်။',
                )}
              </p>
            </section>

            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th style={{ width: '24%' }}>{pick(lang, 'Goal', 'ရည်မှန်းချက်')}</th>
                    <th style={{ width: '24%' }}>{pick(lang, 'Recommended Choice', 'သင့်တော်တဲ့ ရွေးချယ်မှု')}</th>
                    <th>{pick(lang, 'Evidence From Experiments', 'စမ်းသပ်ချက် သက်သေ')}</th>
                  </tr>
                </thead>
                <tbody>
                  <tr className="highlight">
                    <td><strong>{pick(lang, 'Reduce parameters at fixed compute', 'Compute ပုံသေနဲ့ parameter လျှော့ချရန်')}</strong></td>
                    <td>{pick(lang, 'Looped ConvNeXt or ViT', 'Looped ConvNeXt သို့မဟုတ် ViT')}</td>
                    <td>
                      {pick(
                        lang,
                        'Uses 3.6× to 6.2× fewer stored weights while approaching unrolled 8-layer accuracy (84.1% vs. 84.4% CNN, 77.4% vs. 79.5% ViT).',
                        'Weight 3.6× ကနေ 6.2× အထိ ပိုနည်းပေမဲ့ 8-layer unrolled accuracy နဲ့ နီးစပ်ပါတယ် (CNN: 84.1% vs. 84.4%, ViT: 77.4% vs. 79.5%)။',
                      )}
                    </td>
                  </tr>
                  <tr>
                    <td><strong>{pick(lang, 'Support early exit under a compute budget', 'Compute ကန့်သတ်ချက်နဲ့ စောစောထွက် (early exit) နိုင်ရန်')}</strong></td>
                    <td>{pick(lang, 'Progressive supervision', 'Progressive supervision')}</td>
                    <td>
                      {pick(
                        lang,
                        'Without loss on intermediate passes, pass-4 accuracy drops from 84.2% to 67.4% and pass-1 accuracy drops to 24.8%.',
                        'အလယ် pass တွေမှာ loss မပါရင် pass-4 accuracy ဟာ 84.2% ကနေ 67.4% အထိ၊ pass-1 accuracy က 24.8% အထိ ကျသွားပါတယ်။',
                      )}
                    </td>
                  </tr>
                  <tr className="highlight">
                    <td><strong>{pick(lang, 'Extrapolate past training depth', 'လေ့ကျင့်ထားတဲ့အဆင့်ထက် ကျော်ပြီး loop ထပ်ပတ်ရန်')}</strong></td>
                    <td>{pick(lang, 'Pre-norm recall + detached warm-up', 'Pre-norm recall + detached warm-up')}</td>
                    <td>
                      {pick(
                        lang,
                        'Prevents 1/t recall dilution and cuts the pass-24 accuracy drop from −12.1 pts (CNN) and −16.6 pts (ViT) to −1.8 pts.',
                        '1/t recall လျော့နည်းမှုကို တားပေးပြီး pass-24 accuracy ကျဆင်းမှုကို −12.1 pts (CNN) နဲ့ −16.6 pts (ViT) ကနေ −1.8 pts အထိ လျှော့ချပေးပါတယ်။',
                      )}
                    </td>
                  </tr>
                  <tr>
                    <td><strong>{pick(lang, 'Generalize to larger unseen grids', 'မမြင်ဖူးသေးတဲ့ grid အကြီးတွေအထိ သုံးနိုင်ရန်')}</strong></td>
                    <td>{pick(lang, 'Local looped Recall CNN', 'Local looped Recall CNN')}</td>
                    <td>
                      {pick(
                        lang,
                        'Reaches 92.5% exact match on unseen 19×19 mazes, compared with 68.5% for the 20-layer fixed CNN and 0.0% for the looped ViT.',
                        'မမြင်ဖူးသေးတဲ့ 19×19 maze တွေမှာ 92.5% exact match ရပါတယ်။ ပုံသေ 20-layer CNN က 68.5% နဲ့ looped ViT က 0.0% ပဲ ရပါတယ်။',
                      )}
                    </td>
                  </tr>
                  <tr>
                    <td><strong>{pick(lang, 'Minimize inference latency', 'Inference latency လျှော့ချရန်')}</strong></td>
                    <td>{pick(lang, 'Shallow or distilled CNN', 'Shallow သို့မဟုတ် distilled CNN')}</td>
                    <td>
                      {pick(
                        lang,
                        'Weight tying reduces stored parameter count while still executing all 8 sequential passes at inference time.',
                        'Weight tying ဟာ သိမ်းထားတဲ့ parameter အရေအတွက်ကို လျှော့ချပေးပေမဲ့ inference အချိန်မှာတော့ sequential pass 8 ခုစလုံး ဆက် run ရပါသေးတယ်။',
                      )}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </main>

        <footer className="article-footer">
          <div className="footer-inner">
            <div>
              <h4>{pick(lang, 'About', 'အကြောင်းအရာ')}</h4>
              <p style={{ margin: 0 }}>
                {pick(
                  lang,
                  'An interactive explainer for looped vision architectures backed by PyTorch checkpoints, exported validation tensors, and client-side ONNX Runtime WebAssembly inference.',
                  'PyTorch checkpoint တွေ၊ validation tensor တွေနဲ့ browser တွင်း ONNX Runtime WebAssembly inference တို့ကို အခြေခံထားတဲ့ looped vision architecture ရှင်းလင်းချက် ဖြစ်ပါတယ်။',
                )}
              </p>
            </div>
            <div>
              <h4>{pick(lang, 'Open Source', 'Open Source')}</h4>
              <p style={{ margin: 0 }}>
                {pick(
                  lang,
                  'Code, Colab Pro notebooks, Kaggle 2-GPU scripts, and split ONNX weights: ',
                  'Code၊ Colab Pro notebook တွေ၊ Kaggle 2-GPU script တွေနဲ့ split ONNX weight တွေ: ',
                )}
                <a href={REPO_URL}>{REPO_URL.replace('https://', '')}</a>
              </p>
            </div>
          </div>
          <div id="references" className="footer-refs">
            <h4>{pick(lang, 'References', 'ကိုးကားချက်များ')}</h4>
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
