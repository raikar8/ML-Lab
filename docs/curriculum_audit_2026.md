# Give every ML-Lab lesson a beginner floor

**The ML-Lab content is accurate and, at the advanced end, current to about July 2026, but almost every day is written as a revision sheet for someone who already knows the topic, so it cannot yet take a reader from zero to advanced.** Eight independent audits of F0, W01–W27 and the electives reached the same verdict. Line by line the material is mostly correct and often interview-sharp. But it uses vocabulary it never teaches: entropy, KL divergence, Lagrange duality, cross-entropy as a language-model loss, MDPs, two's complement. It skips the worked numeric examples that the standard from-zero textbooks build every chapter around. Making the app scratch-to-advanced needs four kinds of work. First, add a beginner layer to every day: a picture, a tiny worked example with numbers, a minimal runnable snippet and a predict-the-output check. Second, fill two missing foundation topics and fix four ordering problems. Third, build three new tracks: a from-zero Python course on Python 3.15, a reinforcement-learning course from bandits to agentic RL, and an object-oriented "build a transformer" track with a test for every increment and a matching inference engine. Fourth, apply roughly 25 corrections. Only a handful of those are outright errors, such as the claim that Muon uses power iteration, the DataLoader seeding claim, GLM-5's token count and the ExecuTorch MPS delegate. The rest are outdated framings or claims with no source. The August–December 2026 releases matter most, because three of them reverse lessons the app currently teaches: MiniMax went back to sparse attention, DeepSeek-V4.1 is a causal encoder–decoder, and looped transformers now ship in open models. One caution applies throughout: several late-2026 models are documented only by aggregators or the press, and the report marks those so the app does not repeat the assumptions the user asked it to avoid.

## Accurate revision notes are not yet a course

Every audit found the same pattern. F0 D1 defines the dot product in one sentence and then jumps to the four views of matrix multiplication, without span, basis, elimination or a single worked example. The W02 front matter says the reader "already know[s] MLE/MAP from SSP". W05 opens with "a program that computes a loss is a directed acyclic graph of primitive ops". Across W10–W15, "cross-entropy" appears zero times and "perplexity" once. W17 teaches PPO, DPO and GRPO without ever defining an MDP, a return, the policy-gradient estimator or an importance ratio. These are gaps in depth, not errors. The authoritative from-zero sources show what is missing. *Mathematics for Machine Learning* introduces the maths "with a minimum of prerequisites", and "every chapter includes worked examples and exercises" ([Cambridge University Press](https://www.cambridge.org/9781108470049)). Prince's *Understanding Deep Learning* teaches shallow networks, the universal approximation theorem, losses as maximum likelihood and model fitting before backpropagation, and introduces backprop through a toy example ([MIT Press TOC](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/15055/prince_toc_.pdf)). Stanford CS336 (Spring 2026) pairs every topic with an implementation assignment, from a tokenizer to a Triton FlashAttention-2 kernel ([CS336](https://cs336.stanford.edu/)).

The fix that follows from these sources is a fixed six-part template for every day. Each day should open with a plain-language "what and why" with a picture. Then a tiny worked example done by hand with numbers. Then a minimal runnable snippet, given *before* any discussion of internals. Then a predict-the-output check that triggers the classic mistake. The existing dense text then serves as the interview angle. Each day closes with a "Sources" footer of two to four primary references. This template is a synthesis of how MML, UDL, CMU 11-785 and CS336 are built, not a published standard. The existing content can mostly stay as the advanced tier of each day.

Four ordering problems need fixing, and two topics are missing outright. **Information theory and decision theory** (entropy, cross-entropy, KL, mutual information, Bayes risk) are absent from F0, yet W02 D2, W03 D1 and W04 D2 depend on them. **Constrained optimisation** (Lagrange multipliers, duality, KKT) is also absent, yet the W03 D4 SVM dual and a proper PCA derivation need it. Murphy's PML1 gives decision theory and information theory their own foundation chapters (5 and 6) ([PML1 TOC](https://probml.github.io/pml-book/toc1.pdf)), and MML Ch. 7 covers continuous and constrained optimisation before its SVM chapter ([mml-book.github.io](https://mml-book.github.io/)). The ordering fixes are these:

- **W05** should open with the MLP-as-a-function and model-fitting material that UDL places before backprop.
- **The GPU and roofline material** should come before W12 D5 and W14. CS336 teaches GPUs, kernels and resource accounting before scaling laws and inference ([CS336](https://cs336.stanford.edu/)), but the app's FlashAttention and estimation days assume knowledge that only arrives in W15 D1.
- **The RL course** (designed below) should come before W17.
- **W21** needs an on-ramp on binary, fixed-point and floating-point representation and computer architecture. MIT 6.5940 lists computation structures as a prerequisite for its efficiency course ([MIT 6.5940 Fall 2026](https://hanlab.mit.edu/courses/2026-fall-65940)).

MIT teaches pruning before quantization, while the app does the reverse. Both orders are defensible, but the app should state why it chose its order.

### Phase 0–1: two maths topics are missing, and tabular ML is frozen in 2022

| Section | Beginner floor to add | Advanced ceiling to add |
|---|---|---|
| F0 D1 Linear algebra | Vector spaces, span, independence, basis, Gaussian elimination by hand, inverse and transpose with numbers, determinant as volume, null space and the four subspaces, Gram–Schmidt/QR, 2×2 eigenvector and SVD worked examples (MML Ch. 2–4) | Matrix norms, Moore–Penrose pseudo-inverse and min-norm least squares (double-descent link), Cholesky, PD tests, randomized SVD, Kronecker/vec trick, einsum |
| F0 D2 Probability & statistics | Axioms, counting, PMF/PDF/CDF pictures, joint/marginal/conditional, conditional independence (for Naive Bayes), covariance, multivariate Gaussian geometry, LLN, likelihood vs probability, worked Bernoulli and Gaussian MLE, confidence intervals, t-distribution, Type I/II errors and power | **New day: information theory and decision theory** (PML1 Ch. 5–6); conjugate priors; Hoeffding; Benjamini–Hochberg FDR; rejection and importance sampling, which later weeks need |
| F0 D3 Calculus & optimisation | Derivative as slope, partials, gradients on contour plots, Jacobian/Hessian with small numeric cases, deriving each row of the gradient table, a worked computational graph | **Lagrange multipliers, duality, KKT** (MML Ch. 7); Newton/IRLS; strong convexity and smoothness; line search; subgradients; proximal soft-thresholding; coordinate descent |
| F0 D4–D5 Python & NumPy | Replaced by the Python course below. For NumPy: indexing, boolean masks, axis diagrams, `reshape`/`newaxis`, `np.random.default_rng` | einsum, strides and `as_strided` (audio framing), C/F order, Welford variance, float32 vs float64 effects |
| W01 D5 ML mindset | Supervised/unsupervised/RL with a toy dataset, polynomial over/underfitting, a derivation of bias–variance, learning curves | **Cross-validation procedure**: stratified, GroupKFold (by speaker), TimeSeriesSplit, nested CV, fitting the whole pipeline inside each fold. Hyper-parameter search (grid/random/Bayesian/successive halving), train–serve skew, test-set peeking |
| W02 Linear models & metrics | Fit a line to five points by hand, R², odds and log-odds, a one-step logistic gradient update with numbers, a worked confusion matrix, a ROC curve built point by point | GLMs/exponential family (CS229 gives it a full lecture), Newton/IRLS, weighted least squares, Bayesian linear regression, coordinate-descent lasso, proper scoring rules, **conformal prediction**, cost-sensitive thresholds, MCC |
| W03 Trees, boosting, SVMs | Gini/entropy on a 10-row table, AdaBoost as the intuitive entry to boosting, two worked rounds of gradient boosting, a numeric g/h/gain walk-through before the XGBoost formula, a worked Naive Bayes spam example, LDA from Bayes | **Tabular foundation models and TabArena**; monotone constraints; SHAP correlated-feature caveat; Mercer/RKHS; random Fourier features; Gaussian processes |
| W04 Unsupervised & messy data | Two Lloyd iterations on six points, a 1-D two-component EM with numbers, PCA via Lagrange on a 2-D ellipse, KDE bandwidth, Mahalanobis by hand, MCAR/MAR/MNAR examples | Hierarchical clustering, DBSCAN/HDBSCAN, spectral clustering, ARI/NMI (used in the project but never taught), probabilistic PCA, ICA, NMF, LOF, MICE, label-shift estimation, conformal prediction under covariate shift |

The advanced gaps change interview answers, not just add trivia. On tabular data, TabPFN in *Nature* "outperforms all previous methods on datasets with up to 10,000 samples by a wide margin" ([PubMed](https://pubmed.ncbi.nlm.nih.gov/39780007/)). TabArena (NeurIPS 2025) found that **gradient-boosted trees "are still strong contenders" while deep learning "caught up under larger time budgets with ensembling" and "foundation models excel on smaller datasets"** ([NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html)). On calibration, conformal prediction gives sets "guaranteed to contain the ground truth with a user-specified probability", with no distributional assumptions ([Angelopoulos & Bates](https://arxiv.org/abs/2107.07511v6)). It should follow directly after calibration, because a calibrated probability is not a coverage guarantee. The labs also need API updates:

- scikit-learn 1.8 ships `CalibratedClassifierCV(method="temperature")` ([1.8 highlights](https://scikit-learn.org/stable/auto_examples/release_highlights/plot_release_highlights_1_8_0.html)).
- In 1.10, trees and forests split categorical features natively.
- In 1.10, **`LogisticRegression` uses `alpha = 1/C`, with `C` deprecated for removal in 1.14** ([1.10 highlights](https://scikit-learn.org/1.10/auto_examples/release_highlights/plot_release_highlights_1_10_0.html)). The release dates of 1.9 and 1.10 could not be confirmed.

Recommended spine: MML for maths, ISLP for gentle ML with Python labs ([statlearning.com](https://www.statlearning.com/)), PML1 for depth, and Huyen's free interview book as the question bank ([huyenchip.com](https://huyenchip.com/ml-interviews-book/)).

### Phase 2: deep learning starts at backprop, without the network that backprop trains

| Week | Beginner floor to add | Advanced ceiling to add (Dec 2026) |
|---|---|---|
| W05 Backprop & tensors | What a neuron/layer/MLP is; why a linear stack collapses; f=(x·y+z)·w forward and backward with numbers; a scalar 2-2-1 net with every number shown; derive softmax+CE gradient = P−Y; a "PyTorch from zero" primer (create, dtype, device, index, reshape, reduce with `dim`) *before* strides; minimal autograd use before internals | Fine as is. Follow CMU 11-785's "MyTorch" sequence: MLP → autograd engine → CNN → RNN/GRU/CTC ([11-785](https://deeplearning.cs.cmu.edu/F24/)) |
| W06 Training dynamics | GD on a 1-D/2-D bowl with LR too small/right/too large; momentum as a rolling ball; EMA with numbers; **AdaGrad → RMSProp → Adam** progression (absent); BatchNorm on a 4×3 batch by hand; float bits worked in FP16; **bias–variance and double descent** (UDL Ch. 8) | `torch.optim.Muon` in core (docs from 2.9); controlled Muon evidence; DeepSeek-V4's Muon/AdamW split; PyTorch 2.12 MX dtypes in export; 2.13 `linear_cross_entropy` |
| W07 CNNs | **1-D convolution first** as a sliding dot product. This is an FIR filter, which ties the lesson to DSP. Then cross-correlation vs convolution, channels, pooling, padding/stride pictures, then 2-D (UDL 10.2 → 10.3) | Mostly current |
| W08 Sequence & audio | Unrolled RNN with a 3-step numeric BPTT; beam search on a 3-token vocabulary; **a hand-computed CTC trellis** (3 frames, 2 labels); STFT/mel with numbers; T-F masks; SI-SDR by hand | TDT transducers; LLM-decoder ASR; FSQ and 12.5 Hz codecs; URGENT 2025/2026 findings; torchaudio wind-down |
| W09 PyTorch engineering | A complete ~40-line first training script before the "robust loop"; **how `nn.Module` uses Python classes** (`__init__`, `forward`, `super().__init__()`, attribute registration), which links the OOP course to PyTorch | `torch.compile` debugging (`error_on_graph_break`, tlparse/TORCH_TRACE, DebugMode), determinism under compile, `varlen_attn`/FlexAttention, `@dynamic_spec`, native safetensors load, TorchScript deprecation, ExecuTorch in core |
| W16 Generative & SSL | Gaussian sampling, 1-D KL with numbers, ELBO via Jensen step by step, 1-D change of variables, forward noising on a 1-D mixture, ODE vs SDE in plain words, InfoNCE on a batch of 3 | Flow matching as the main frame, with diffusion as one Gaussian path (MIT 6.S184, Meta FM guide); MeanFlow one-step; flow-matching TTS step counts; FSQ |

PyTorch moved to a two-month release cadence in 2026, so W09 is stale wherever it lacks the 2.9–2.15 changes. **TorchScript was deprecated in 2.10 in favour of `torch.export`** ([PyTorch 2.10 blog](https://pytorch.org/blog/pytorch-2-10-release-blog/)). **ExecuTorch was folded into PyTorch core in 2.13** ([2.13 blog](https://pytorch.org/blog/pytorch-2-13-release-blog/)). **2.15 (28 Oct 2026) supports Python 3.11–3.15 and dropped 3.10** ([2.15 blog](https://pytorch.org/blog/pytorch-2-15-release-blog/)). For audio, the Open ASR Leaderboard paper ranks **Canary-Qwen 2.5B first (5.63% average WER) and Granite Speech 3.3 8B second (5.74%)**. Both are LLM-decoder models, not Whisper ([arXiv 2510.06961](https://arxiv.org/pdf/2510.06961v2)). TorchAudio 2.10 "should be the last major release in the foreseeable future" ([PyTorch Q&A](https://pytorch.org/event/pytorch-2-10-release-live-qa/)). In speech enhancement, the Interspeech 2025 URGENT challenge found that "the best system uses a discriminative model", while "some generative or hybrid approaches are preferred in subjective evaluations" ([ISCA archive](https://www.isca-archive.org/interspeech_2025/saijo25_interspeech.html)). On the generative side, **MeanFlow reaches FID 3.43 with one function evaluation on ImageNet 256×256** without distillation ([arXiv 2505.13447](https://arxiv.org/abs/2505.13447v1)). The free MIT 6.S184 notes and labs build flow and diffusion models from ODEs and SDEs up, which makes them the right beginner path ([6.S184 2026](https://diffusion.csail.mit.edu/2026/)).

### Phase 3: transformers are covered to July 2026, but there is no language-model objective and no decoding lesson

| Week | Beginner floor to add | Advanced ceiling to add (Aug–Dec 2026) |
|---|---|---|
| W10 Tokens, attention, PE | A hand-worked BPE merge table (minbpe style); pre-tokenisation regex; special tokens and chat templates; vocab → embedding-parameter arithmetic; a 3-token Q/K/V numeric attention example; `[B,T,H,d_h]` shapes with einops; the causal mask built step by step; the variance argument for 1/√d; **a new LM-objective day** (next-token prediction → softmax → cross-entropy → perplexity → teacher forcing → shifted batches); **a new decoding day** (greedy, temperature, top-k, top-p, min-p, beam) | The build track below covers RoPE layout pitfalls and the NoPE comeback |
| W11 Modern block | LayerNorm vs RMSNorm formulas; the plain residual and pre-norm view before hyper-connections; AdamW, weight decay, warmup/cosine/WSD, clipping; the Muon update itself (named five times, never taught) | Qwen "Gated Residual", cmHC (Nov 2026), Engram conditional memory, looped layers; a 2026-H2 timeline |
| W12 Scaling & MoE | A worked IsoFLOP fit (CS336 A3), the Kaplan-vs-Chinchilla discrepancy, a roofline primer before D5 | LatentMoE (Nemotron 3), Kimi K3 Stable LatentMoE, the Engram memory-vs-compute U-curve, hash routing |
| W13 Efficient attention | A numeric associative-recall example, the chunkwise-parallel algorithm written out | QSA (Qwen), CSA2 with cross-layer KV/index sharing (V4.1), MiniMax Sparse Attention, precise IndexShare |
| W14 Inference | A step-by-step two-block online-softmax example | **FlashAttention-4**, DSpark/DFlash, EAGLE-3.1, suffix decoding, encoder disaggregation, hybrid-model prefix caching, FP4 KV |
| W15 GPUs & parallelism | A hardware table and roofline (How to Scale Your Model ch. 1) | Blackwell (B200/GB200/B300), NVFP4/MXFP4, NVFP4 pretraining, FA-4 on CuTe-DSL, PyTorch 2.15's rewritten NCCL backend |

The advanced content checks out against primary sources almost line by line. That includes mHC, mHC-lite, sHC, Attention Residuals, the Qwen3.5 layout, the Kimi K3 configuration, GLM-5/5.2 IndexShare and DeepSeek-V4's CSA/HCA/mHC/Muon/FP4 design ([DeepSeek-V4 report](https://arxiv.org/abs/2606.19348); [Kimi-K3 README](https://raw.githubusercontent.com/MoonshotAI/Kimi-K3/HEAD/README.md); [Qwen3.5 card](https://dell.huggingface.co/models/Qwen/Qwen3.5-397B-A17B)). What is missing is the second half of 2026, which brought four themes.

The first theme is hybrid linear-plus-sparse attention as the default. **Qwen3.8-Flash-Next (26 Aug 2026)**, the Qwen4 preview, pairs Gated DeltaNet with Qwen Sparse Attention in a 36 + 12 layer stack, alongside a 51B N-gram embedding ([LMSYS](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next)).

The second is cross-layer KV and index sharing. **DeepSeek-V4.1-Flash (10 Sep 2026)** is a 20 + 20-layer causal encoder–decoder. Its CSA2 attention runs each layer in Full, Reindex or Reuse mode, and it caches its main KV in **FP4 at about 890 bytes per token of global KV** ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)).

The third is conditional-memory sparsity. **DeepSeek's Engram** adds O(1) N-gram lookup as "a new axis of sparsity". Its 27B model beats an iso-FLOPs MoE, including Multi-Query NIAH 84.2 → 97.0 ([arXiv 2601.07372](https://arxiv.org/abs/2601.07372)).

The fourth is looping, covered in the build-track section. For kernels, **FlashAttention-4 reaches 1,613 TFLOPs/s (71% utilisation) on B200**, up to 1.3× faster than cuDNN 9.13, and is written in CuTe-DSL ([arXiv 2603.05451](https://arxiv.org/abs/2603.05451)). For speculative decoding, DeepSeek's **DSpark** adds a confidence head that sets a load-aware verification length per request ([HF papers](https://huggingface.co/papers/2607.05147)). vLLM, meanwhile, shipped encoder disaggregation and prefix caching for hybrid KDA models ([vLLM blog archive](https://vllm.ai/blog/archive)).

### Phase 4: post-training lacks its RL foundations, and the Chinese-lab story stops before most of the year's releases

W17 names DAPO, Dr. GRPO, GSPO, CISPO and on-policy distillation correctly, but it rests on RL concepts the app never teaches. The RL course below fills that gap. W17 should then add the vocabulary people actually work with in 2026. In TRL's current `GRPOTrainer`, **`beta` defaults to 0.0 (no KL term)**, `loss_type` chooses between dapo, dr_grpo, sapo, cispo and vespo, and vLLM importance-sampling correction is on by default ([TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)). Thinking Machines' "LoRA Without Regret" found that LoRA matches full fine-tuning when applied to all layers with roughly a 10× higher learning rate, and that **rank-1 LoRA suffices for policy-gradient RL** ([Thinking Machines](https://thinkingmachines.ai/blog/)). A December 2025 comparison found that **DAPO's dynamic sampling did not help** ([arXiv 2512.07611](https://www.arxiv.org/abs/2512.07611)). DPO should be presented as less central for frontier reasoning: the 2026 Chinese reports converge on SFT → GRPO/PPO-family RL → on-policy distillation that merges domain specialists (DeepSeek-V4, GLM-5.2).

W18 needs a "V4 → V4.1" sub-section: the dated checkpoints, the causal encoder–decoder, native vision and the API retirement policy ([DeepSeek API news](https://api-docs.deepseek.com/news/news260910.md)). W19 has four omissions:

- **Kimi K2.6** (20 Apr 2026, 1T/32B, the #1 open-weights model on the Artificial Analysis index at 54) ([Artificial Analysis](https://artificialanalysis.ai/de/articles/kimi-k2-6-the-new-leading-open-weights-model)).
- **Qwen's closed flagships.** Qwen3.7-Max is API-only ([MarkTechPost](https://www.marktechpost.com/2026/05/21/qwen-introduces-qwen3-7-max-a-reasoning-agent-model-with-a-1m-token-context-window/)), which changes the "open Chinese models" narrative.
- **MiniMax M3** (June 2026, about 428B/23B, MiniMax Sparse Attention) ([MarkTechPost](https://www.marktechpost.com/2026/06/01/minimax-releases-minimax-m3-with-msa-architecture-supporting-1m-token-context-native-multimodality-and-agentic-coding/)).
- **GLM-5.3** and the looped GLM-5.4.

The MiniMax arc is now a better interview story in three acts. The Lightning hybrid came first (01/M1). Then MiniMax went back to full attention because efficient attention "still has some way to go" ([MiniMax](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model)). Then it adopted sparse attention once kernels and evaluation had matured.

W20 has three gaps. First, it should cite **Kalai et al. (2025)** for the hallucination incentive argument it already makes: hallucinations "originate simply as errors in binary classification" and persist because "guessing when uncertain improves test performance" ([arXiv 2509.04664](https://arxiv.org/abs/2509.04664)). Second, it covers tool calling without **MCP**. MCP's 2026-07-28 specification made the protocol core stateless, moved Tasks into an official extension and deprecated Dynamic Client Registration in favour of CIMD ([MCP blog](https://blog.modelcontextprotocol.io/posts/2026-07-28/)). Third, it needs a dated benchmark map. Artificial Analysis v4 dropped MMLU-Pro, AIME 2025 and LiveCodeBench as saturated ([VentureBeat](https://venturebeat.com/technology/artificial-analysis-overhauls-its-ai-intelligence-index-replacing-popular)). v4.3 weights agents at 30% and moved Terminal-Bench to a different harness ([AA v4.3](https://artificialanalysis.ai/es/articles/artificial-analysis-intelligence-index-v4-3)). That is a concrete lesson that harnesses drive scores. The beginner floor for W17–W20 is:

- an LLM as an MDP (state = prefix, action = token, reward at the end);
- Bradley–Terry as logistic regression;
- a worked example of a masked response log-prob;
- `apply_chat_template`;
- JSON Schema;
- an end-to-end function call in one SDK;
- a reliability diagram for calibration.

### Phases 5–6: embedded deployment needs a number-representation on-ramp and a 2026 runtime refresh

| Week | Beginner floor to add | Advanced ceiling to add (Dec 2026) |
|---|---|---|
| W21 Hardware | CPU/GPU/DSP/NPU (SIMD vs VLIW vs systolic), memory hierarchy, MAC/OPS/TOPS units; GEMM vs GEMV arithmetic intensity worked out; binary, two's complement, saturation, Qm.n, rounding modes, an IEEE-754 refresher | Snapdragon 8 Elite Gen 5 NPU with INT2–FP16; Ethos-U85 (transformer ops, 2/4 sparsity, up to 4 TOPS); Cockpit/Ride Elite mixed criticality; DRIVE Thor FP4; hierarchical rooflines |
| W22 Quantization I | Quantize [−1.2, 0.3, 2.5] to int8 by hand; dynamic vs static vs weight-only | LSQ/learnable scales, **A16W8 for audio**, A8W4/16a2w NPU schemes, quantization-aware distillation |
| W23 Quantization II | Weight vs activation histograms; a perplexity definition | OCP MX v1.1 naming, MXFP4 → NVFP4 bit-exact transcoding, FP4 KV, KIVI with a citation, 2-bit production evidence |
| W24 Compression | What "structured" means in tensor shapes; why sparsity needs kernels | Ethos-U85 2/4 sparsity, on-policy distillation, Gemma 4 E2B/E4B and Qwen3.5 small models as design case studies |
| W25 Deployment | What a graph, trace, opset and `.pte`/flatbuffer are | ExecuTorch 1.x backends, LiteRT CompiledModel/NPU, ORT plugin EPs, Apple Core AI, MLPerf Mobile/Tiny |
| W26–W27 Design & sprint | Precision/recall, FA/hour, WER, PESQ/POLQA, latency percentiles defined; requirements → budget arithmetic | ISO 26262/ASIL and mixed criticality, hypervisors, Android Automotive/QNX, StaffML and Huyen's 30 questions as banks |

The runtime landscape moved quickly in 2026:

- **ExecuTorch** went GA on 22 Oct 2025 ([PyTorch blog](https://pytorch.org/blog/introducing-executorch-1-0/)). By v1.5 it had Silero VAD, Parakeet, Sortformer and Voxtral Realtime examples, Cortex-M as a first-class target, and **a deprecated MPS backend** (since v1.2.0) ([ExecuTorch releases](https://github.com/pytorch/executorch/releases)).
- **LiteRT** moved its GPU/NPU acceleration into production, and LiteRT-LM lists Tensor, Qualcomm, MediaTek and Intel NPUs ([Google Developers Blog](https://developers.googleblog.com/en/litert-the-universal-framework-for-on-device-ai/)).
- **Qualcomm** shipped the first ONNX Runtime plugin execution provider as a separate repository ([Qualcomm](https://www.qualcomm.com/developer/blog/2026/05/qualcomm-launches-the-first-onnx-runtime-plugin-execution-provider)).
- **Gemma 4 E2B/E4B** (2 Apr 2026) have native audio input on-device ([Google](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)). That makes them a design option for an in-car assistant, and W24/W25 currently list only Gemma 3n.
- **OCP MX v1.1** (Oct 2026) renamed E8M0 to UE8M0 and added no new formats ([OCP MX v1.1](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf)).
- **NVFP4** uses one FP8 E4M3 scale per 16 values plus an FP32 tensor scale ([NVIDIA](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)). Kimi K3 ships natively in MXFP4 and was **converted bit-exactly to NVFP4**, because a power-of-two scale is representable in E4M3 ([nvidia/Kimi-K3-NVFP4](https://huggingface.co/nvidia/Kimi-K3-NVFP4)).

For an automotive audio engineer, three additions would add the most to W26: functional safety and mixed criticality, A16W8 quantization with DSP deployment through ExecuTorch's Cadence operators, and audio-input on-device LLMs.

## Twenty-five claims to correct, and three narratives that late 2026 reversed

The ledger below collects every claim the audits found wrong, outdated, imprecise or unsourced. "Error" means the statement is false. "Outdated" means it was true when written. "Unsourced" means no primary source was found, so the app should either cite one or remove the claim.

| # | Where | App currently says | Dec 2026 correction | Type | Source |
|---|---|---|---|---|---|
| 1 | F0 D1 | Power iteration is "the idea behind… Muon" | Muon orthogonalises with **Newton–Schulz iteration**; this contradicts the app's own W06 | Error | [NVIDIA NeMo](https://docs.nvidia.com/nemo/emerging-optimizers/0.2.0/apidocs/orthogonalized-optimizers.html) |
| 2 | W09 D1 | DataLoader workers don't seed NumPy/`random` | PyTorch seeds `random`, `torch` and NumPy's global RNG per worker; the real pitfall is an RNG object created in `__init__` | Error | [worker.py](https://raw.githubusercontent.com/pytorch/pytorch/main/torch/utils/data/_utils/worker.py) |
| 3 | W19 D3 | GLM-5 "27T-token pre-training" | 28.5T tokens on the model card (pre- plus mid-training) | Error | [HF card](https://huggingface.co/zai-org/GLM-5) |
| 4 | W25 D2 | MPS is an ExecuTorch delegate | MPS deprecated in v1.2.0; use Metal or Core ML | Outdated | [ExecuTorch releases](https://github.com/pytorch/executorch/releases) |
| 5 | W13 D5 | V4 "32T-token pre-training" | Flash 32T, Pro 33T | Imprecise | [V4 report](https://arxiv.org/abs/2606.19348) |
| 6 | W11 D3, W14 D5 | "MiniMax M2 ships MTP heads" | Not found in M2 notes; the gallery says M3's MTP weights "were omitted" | Unsourced | [Raschka M2 notes](https://www.sebastianraschka.com/blog/2026/minimax-m2-technical-report.html) |
| 7 | W11 D5, W13 D2 | MiniMax moral: efficient attention lost to full attention | M3 adopted MiniMax Sparse Attention | Outdated | [MarkTechPost](https://www.marktechpost.com/2026/06/01/minimax-releases-minimax-m3-with-msa-architecture-supporting-1m-token-context-native-multimodality-and-agentic-coding/) |
| 8 | W02 D4 | PR/AUPRC "shows imbalance honestly"; ROC misleading under imbalance | NeurIPS 2024 refutes the general rule; choose by operating region | Outdated | [McDermott et al.](https://arxiv.org/abs/2401.06091v4) |
| 9 | W03 D3 + reading | "Well-tuned GBDTs still match or beat deep nets in most benchmarks" | GBDTs strong; tuned/ensembled DL at parity; foundation models best at ≤10k rows | Outdated | [TabArena](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html) |
| 10 | W06 D1 | Muon ~1.5–2× token efficiency at scale | Controlled study: **1.4× at 0.1B falling to 1.1× at 1.2B**; also in core as `torch.optim.Muon` | Needs nuance | [arXiv 2509.02046](https://arxiv.org/abs/2509.02046); [docs](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Muon.html) |
| 11 | W09 D4, W25 | No TorchScript deprecation | Deprecated in 2.10; warnings visible from 2.14 | Outdated | [2.10 blog](https://pytorch.org/blog/pytorch-2-10/) |
| 12 | W08 D4 | Whisper as the reference robust ASR | LLM-decoder ASR leads the Open ASR Leaderboard paper | Outdated | [arXiv 2510.06961](https://arxiv.org/pdf/2510.06961v2) |
| 13 | W19 D1 | "Qwen3.6 continues the recipe" (implied open) | 3.6-Plus and 3.7-Max are API-only; only mid/small sizes are open | Incomplete | [Alibaba Cloud](https://www.alibabacloud.com/en/press-room/alibaba-unveils-qwen3-6-plus-to-accelerate-agentic) |
| 14 | W18 D5, W19 D4 | V4-Flash ≈ $0.14/M input | Superseded by V4.1-Flash: $0.15 in / $0.6 out off-peak | Outdated | [API news 260910](https://api-docs.deepseek.com/news/news260910) |
| 15 | W19 D2 | Kimi K3 is the latest; K3 trails Fable 5 on HLE-Full (43.5 vs 53.3) | K3.1 Pro (Nov 2026, gallery only); the HLE figure appears only in a LinkedIn post | Outdated / unsourced | [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/) |
| 16 | W24 D4, W25 D3 | Gemma 3/3n as Google's on-device family | Gemma 4 E2B/E4B (Apr 2026) with audio input | Outdated | [Google](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/) |
| 17 | W25 D3 | "Qualcomm GenieX"; "2026 measurements found NPUs not always faster" | No primary source found for either | Unsourced | — |
| 18 | W23 D4 | E8M0 scale; "V4 trains experts with FP4 QAT" | UE8M0 (MX v1.1); V4 uses **MXFP4 QAT in post-training** on experts and the indexer QK path | Imprecise | [OCP MX v1.1](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf); [V4 report](https://arxiv.org/pdf/2606.19348) |
| 19 | W01, E2 | Forkserver default "on Linux"; free-threading status | "Unix other than macOS"; free-threading still optional in 3.15; 3.14's incremental GC was reverted in 3.14.5 | Imprecise | [What's New 3.14](https://docs.python.org/3/whatsnew/3.14.html) |
| 20 | W11 D4 | AttnRes "<2% inference overhead" | Add ~4% training cost and "modest" gains; the released Kimi Linear checkpoint uses ordinary residuals | Incomplete | [arXiv 2603.15031](https://arxiv.org/abs/2603.15031); [Raschka](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) |
| 21 | W20 D1 | Hallucination incentive argument, uncited | Cite Kalai et al. 2025 | Unsourced | [arXiv 2509.04664](https://arxiv.org/abs/2509.04664) |
| 22 | W02 front matter | "You already know MLE/MAP from SSP" | Teach MLE/MAP with derivations in F0 D2 | Assumption | — |
| 23 | W02 D3 | Early stopping "equivalent to L2" | Only approximately equivalent under a quadratic approximation; primary source not fetched | Over-strong | — |
| 24 | F0 D3, W02 D3 | SGD finds good minima because of over-parameterisation, symmetry and noise | An active-research hypothesis; label it as one | Over-strong | — |
| 25 | W12 D4, W15 D5 | V4 TileLang, batch-invariant kernels, "wave" overlap | TileLang and batch-invariant deterministic kernels confirmed in the V4 report; "wave" overlap not confirmed | Partly unsourced | [HF papers](https://huggingface.co/papers/2606.19348.md) |

Three narratives need rewriting, not just patching. MiniMax's attention arc (row 7) is one. The tabular "GBDTs win" rule (row 9) is another. The third is DeepSeek's architecture. The app frames DeepSeek as the decoder-only MLA → DSA → CSA/HCA lineage. V4.1-Flash, however, has a causal encoder–decoder, Engram memory and FP4 KV, and DeepSeek's own Chinese announcement cites a **cumulative 437× KV-cache reduction** relative to its first model ([DeepSeek news](https://deepseek.com/en/news/deepseek-v4-1-flash/)). The parameter figures disagree, but the disagreement resolves itself: the HF card lists a 552B backbone plus a 196B Engram table, while one outlet reported about 748B in total ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)).

Evidence quality matters here because the user asked that nothing rest on assumptions. The following have **primary sources**: DeepSeek-V4 and V4.1-Flash, Qwen3.5, Kimi K3, GLM-5 and GLM-5.2, Nemotron 3 Super and Ultra, NVIDIA Dory1.0-4B, Thinking Machines Inkling 2 Mini, Gemma 4 and Engram. The following rest **only on Raschka's gallery or the press**: Qwen4's final configurations, Kimi K3.1 Pro, MiniMax M3's speedups (which come from an X post), MiniMax M4, GLM-5.4, Meta Muse, and Mistral Large 4 and Mistral 5. GPT-6 Astra's use of recurrent depth is a press report that OpenAI reportedly called "confused", and its system card does not mention it ([system card](https://deploymentsafety.openai.com/gpt-6-astra)). Lessons should either label these as "reported" or wait for model cards. Many canonical pre-2026 arXiv IDs in the notes (PagedAttention, GQA, MLA, YaRN and others) were given from reference knowledge and not reopened. They should be batch-checked before they go into per-day Sources footers.

## A from-zero Python course on Python 3.15, in twenty lessons

None of the app's Python material (F0 D4, W01 D1–D4, E2 D1–D5) teaches the language from zero. It never covers running a file, variables, `if`/`for`, defining functions, files, exceptions or virtual environments. That is the core gap the user reported. The beginner sources all teach in the same order. The official tutorial goes interpreter → control flow → data structures → modules → I/O → errors → classes → venv ([Python tutorial](https://docs.python.org/3/tutorial/index.html)). MIT 6.100L teaches mutability and aliasing right after lists (lectures 10–11) ([MIT OCW](https://ocw.mit.edu/courses/6-100l-introduction-to-cs-and-programming-using-python-fall-2022/pages/material-by-lecture)). CS50P teaches unit tests before files and OOP ([CS50P](https://cs50.harvard.edu/python/)). Fluent Python's five parts are the standard map of advanced Python ([O'Reilly](https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/)).

The course should target **Python 3.15**, flagging 3.15-only features as such. 3.15 was released on 9 Oct 2026, and 3.15.3 followed on 8 Dec 2026 ([PEP 790](https://peps.python.org/pep-0790/)). 3.10 reached end of life on 1 Oct 2026, and 3.16 is due in Oct 2027 ([devguide](https://devguide.python.org/versions/)). Because PyTorch 2.15 now supports 3.11–3.15, the ML weeks can use the same interpreter.

| Module | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| **P1 Core syntax** | Running Python: install (python.org or `uv python install`), REPL vs script, `print`, comments, **indentation and blocks**, reading a traceback, `SyntaxError`/`IndentationError`/`TabError` | Values, names, types: `int`/`float`/`str`/`bool`/`None`, `type()`, names bind to objects, `is` vs `==`, `id()`, first look at mutability | Numbers and strings: `/` vs `//` vs `%` (−22 // 10 == −3), float representation, `math.isclose`, `decimal`/`fractions`, slicing, f-strings with `{x=}`, `input()` | Control flow: `if`/`elif`/`else`, truthiness, short-circuit, `while`, `for` + `range`, `break`/`continue`/loop-`else`, `match` | Functions and collections (split into two sessions): `/` and `*` parameters, defaults and the mutable-default trap, LEGB and `UnboundLocalError`, recursion; list/tuple/dict/set, comprehensions, aliasing and copying, the `[[0]*n]*m` trap |
| **P2 Working Python** | Files, text, JSON, CSV with `pathlib` and `with`; **UTF-8 is the default encoding in 3.15** | Exceptions: hierarchy, `try/except/else/finally`, custom exceptions, chaining, `ExceptionGroup`/`except*`, `add_note`, EAFP vs LBYL | Modules, packages, `__name__ == "__main__"`, venv + pip, then uv and `pyproject.toml`; **`lazy import` (3.15)** | Iteration protocol, generators, `yield from`, `itertools` incl. `batched` | Functional tools: first-class functions, lambda, `sorted(key=)`, `partial`, `lru_cache`, closures and late binding; plus a regex/logging/argparse lab |
| **P3 Object-oriented programming** | Classes and objects: `self`, `__init__`, class vs instance attributes, methods, `__repr__` | Encapsulation: `_x`, name mangling, `@property`, then how `property` works as a descriptor | Inheritance, polymorphism, `super()`, C3 MRO, mixins, ABCs vs `typing.Protocol`, `@typing.override` | Special methods: operators, containers, the `__eq__`/`__hash__` contract, `__iter__`, `__enter__`/`__exit__`; `@dataclass` (frozen, slots, `default_factory`), `Enum`, `NamedTuple`, **`frozendict` (3.15)** | Design: composition over inheritance, SOLID in Python terms, Strategy/Registry/Factory/Template Method with first-class functions, repository/unit of work; **capstone: a mini `Module`/`Parameter` framework** that the transformer track reuses |
| **P4 Advanced** | Data model and memory: references, refcounting + generational GC, `sys.getsizeof`, `__slots__`, descriptors | Decorators (`functools.wraps`, parametrised, class decorators) and context managers (`contextlib`) | Typing: PEP 695 generics, `Protocol`, `TypedDict`, `TypeIs`, lazy annotations (3.14), `TypeForm` (3.15); mypy/pyright/ty | Concurrency: GIL, threads vs processes vs asyncio, `concurrent.futures`, forkserver default, free-threaded build, subinterpreters | Performance and tooling: pytest fixtures/parametrize, `timeit`, **Tachyon sampling profiler (3.15)**, Ruff, uv, pre-commit, packaging |

Most of the course's version-sensitive facts come from the official "What's New" documents. In 3.15, PEP 810 adds explicit `lazy import` (module scope only), PEP 686 makes UTF-8 the default encoding, PEP 814 adds a built-in `frozendict`, PEP 798 allows unpacking in comprehensions, and PEP 799 adds the `profiling` package with the **Tachyon sampling profiler**. The `profile` module is deprecated, with removal planned for 3.17. The JIT remains experimental ([What's New 3.15](https://docs.python.org/3/whatsnew/3.15.html)). In 3.14, **free-threaded Python became officially supported** (PEP 779), template strings arrived, and annotations stopped being evaluated eagerly. Forkserver became the default multiprocessing start method on Unix other than macOS. The incremental GC shipped in 3.14.0–3.14.4 and was then **reverted to the generational GC from 3.14.5** ([What's New 3.14](https://docs.python.org/3/whatsnew/3.14.html)). Free-threading is still optional in 3.15, with a pyperformance overhead of "about 1% on macOS aarch64 to 8% on x86-64 Linux" ([free-threading HOWTO](https://docs.python.org/3/howto/free-threading-python.html)). No PEP was found that makes it the default.

The descriptor guide gives P3 L2 and P4 L1 a concrete hook. Functions are non-data descriptors that return bound methods, and `__slots__` cut a two-attribute object from **152 to 48 bytes** in the guide's example ([Descriptor Guide](https://docs.python.org/3/howto/descriptor.html)). For tooling, teach the tutorial's `venv` + `pip` first, then **uv** ([uv docs](https://docs.astral.sh/uv/)), Ruff, pytest (Python 3.10+) and mypy 2.5.0 ([mypy](https://mypy.readthedocs.io/en/stable/)). Present ty as a fast newcomer, not the consensus. Learners should also know that OpenAI announced on 19 Mar 2026 that it would acquire Astral, the maker of uv, Ruff and ty, and pledged to keep the tools open source ([OpenAI](https://openai.com/index/openai-to-acquire-astral)).

Every lesson should end with a predict-the-output drill tied to an official FAQ entry: mutable defaults "are created exactly once", `y = x` doesn't copy, `[[None]*2]*3` shares rows, late-binding lambdas, `UnboundLocalError`, and `0.1+0.1+0.1 == 0.3` being False ([Programming FAQ](https://docs.python.org/3/faq/programming.html#why-are-default-values-shared-between-objects); [floating-point tutorial](https://docs.python.org/3/tutorial/floatingpoint.html)). The user's editor complaint is about a real language rule, not a matter of taste. Python raises `TabError` when tabs and spaces are mixed in a way that makes meaning depend on tab width ([Lexical analysis](https://docs.python.org/3/reference/lexical_analysis.html)), and PEP 8 prescribes four spaces per level ([PEP 8](https://peps.python.org/pep-0008/)). The app's code editor should therefore insert four spaces on Tab, dedent on Shift-Tab and never write a literal tab character. That conclusion is an inference from the specification, not a sourced UX recommendation. Once P3–P4 exist, the existing W01 D1–D4 and E2 D1–D5 should become interview-angle summaries that link back to them, not the first place a concept appears. No official Python document endorses SOLID by name, so the SOLID material should cite software-engineering sources.

## A twenty-lesson RL course that ends where W17 begins

Every authoritative RL source shares a spine: bandits → MDPs and Bellman equations → dynamic programming → Monte Carlo and TD → function approximation → policy gradients and actor–critic → model-based and exploration. Sutton & Barto's second edition is the free canonical text ([incompleteideas.net](http://incompleteideas.net/book/the-book-2nd.html)), and David Silver's ten UCL lectures follow the same order ([Silver teaching page](https://davidstarsilver.wordpress.com/teaching/)). The flagship courses now treat RL for LLMs as core. **Berkeley CS285 has an "LLM RL" lecture and a matching homework** ([CS285](https://rail.eecs.berkeley.edu/deeprlcourse/)), and Stanford CS234 Winter 2026 teaches offline RL, RLHF and alignment ([CS234](https://web.stanford.edu/class/cs234/)). Murphy's "Reinforcement Learning: An Overview" (v5, 1 Dec 2025) is the most current single reference and includes code for training LLMs with RL ([arXiv 2412.05265](https://arxiv.org/abs/2412.05265)). An interview-prep RL course without an LLM module would therefore be behind the academic standard. The course below covers the classical foundations that W17 currently assumes, then links forward to W17 and W18 instead of duplicating them.

| Lesson | Core ideas (worked from scratch) | Lab | Primary source |
|---|---|---|---|
| 1.1 Bandits | Agent–environment loop; incremental mean; ε-greedy, optimistic init, UCB, Thompson; regret | 10-armed testbed: ε-greedy vs UCB vs Thompson | S&B Ch. 2 |
| 1.2 MDPs | Markov property; returns and discounting; v and q; Bellman expectation and optimality; POMDPs; an LLM response as an MDP | Gridworld solved in closed form, v=(I−γP)⁻¹r | S&B Ch. 3; Silver L2 |
| 1.3 Dynamic programming | Policy evaluation and improvement; policy vs value iteration; γ-contraction; GPI | FrozenLake with `env.unwrapped.P` | S&B Ch. 4 |
| 1.4 Monte Carlo & importance sampling | First- vs every-visit; ε-soft control; **ordinary vs weighted IS** (the ancestor of PPO/GRPO ratios) | Blackjack control and off-policy evaluation | S&B Ch. 5 |
| 1.5 TD learning | TD(0), SARSA, Q-learning, Expected SARSA; maximisation bias and Double Q; n-step; TD(λ); `terminated` vs `truncated` | CliffWalking: why SARSA and Q-learning take different paths | S&B Ch. 6–7, 12 |
| 2.1 Function approximation | Semi-gradient TD; Baird's counterexample; **the deadly triad** | Tile-coded SARSA on MountainCar | S&B Ch. 9–11 |
| 2.2 DQN | Replay, target network, Huber loss, evaluation protocol | CleanRL `dqn.py` on CartPole | [Mnih 2015](https://doi.org/10.1038/nature14236) |
| 2.3 DQN family | Double, Dueling, PER with IS correction, n-step, C51/QR-DQN, Rainbow ablation | Ablate on MinAtar | [Rainbow](https://arxiv.org/abs/1710.02298) |
| 2.4 Exploration | Count bonuses, ICM, RND, noisy-TV problem; LLM entropy collapse and clip-higher | RND on sparse MiniGrid | [RND](https://arxiv.org/abs/1810.12894) |
| 2.5 Imitation & RL engineering | Behavioural cloning and compounding error, DAgger, GAIL; seeds, confidence intervals, normalisation | BC vs DAgger on LunarLander; SFT ≈ BC; on-policy distillation ≈ DAgger | [DAgger](https://arxiv.org/abs/1011.0686); [Henderson](https://arxiv.org/abs/1709.06560) |
| 3.1 Policy gradients | Log-derivative trick; reward-to-go; why a baseline adds no bias; GRPO's group mean as a baseline | REINFORCE from scratch on CartPole | [Williams 1992](https://doi.org/10.1007/BF00992696) |
| 3.2 Actor–critic & GAE | Advantage, A2C/A3C, GAE λ trading bias for variance; why LLM RL dropped the critic | A2C + GAE on LunarLander | [GAE](https://arxiv.org/abs/1506.02438) |
| 3.3 TRPO & PPO | Surrogate objective, natural gradient, PPO-clip, implementation details, approx-KL | CleanRL `ppo.py`; reproduce 3–4 of the "37 details" | [PPO](https://arxiv.org/abs/1707.06347); [37 details](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) |
| 3.4 Continuous control | DPG, DDPG, TD3's three tricks, SAC's maximum-entropy objective with tanh correction | SAC vs TD3 vs PPO on MuJoCo | [TD3](https://arxiv.org/abs/1802.09477); [SAC](https://arxiv.org/abs/1801.01290) |
| 3.5 Model-based & planning | Dyna-Q, MPC, MBPO, MCTS/PUCT, AlphaZero, MuZero, DreamerV3; link to test-time search | Tiny AlphaZero on tic-tac-toe | [DreamerV3, *Nature* 2025](https://www.nature.com/articles/s41586-025-08744-2) |
| 4.1 Offline RL | OOD-action overestimation, BCQ, CQL, IQL, Decision Transformer; DPO as offline | IQL/CQL on a Minari dataset | [Levine et al.](https://arxiv.org/abs/2005.01643) |
| 4.2 Multi-agent | Markov games, self-play, CTDE, QMIX, MAPPO | PettingZoo independent vs shared-critic PPO | [MAPPO](https://arxiv.org/abs/2103.01955) |
| 4.3 RLHF ↔ DPO | Bradley–Terry; KL-regularised objective and closed-form optimum; PPO for LLMs; reward hacking; DPO derivation | TRL `RewardTrainer` + `DPOTrainer` | [InstructGPT](https://arxiv.org/abs/2203.02155); [DPO](https://arxiv.org/abs/2305.18290) |
| 4.4 RLVR | RLOO, GRPO, REINFORCE++, Dr. GRPO, DAPO, GSPO, CISPO; ORM vs PRM; pass@k debate; ScaleRL; train–infer mismatch; on-policy distillation | Extend W17's GRPO project with RLOO/Dr. GRPO and pass@1 vs pass@k plots | [DeepSeekMath](https://arxiv.org/abs/2402.03300); [Yue et al.](https://arxiv.org/abs/2504.13837) |
| 4.5 Agentic RL | Single-step MDP vs temporally extended POMDP; multi-turn tool rollouts; masking tool tokens; turn-level credit; async rollouts | Search-R1-style toy with a local retriever, TRL + LoRA on a sub-1B model | [Agentic RL survey](https://arxiv.org/abs/2509.02547); [Search-R1](https://arxiv.org/abs/2503.09516) |

Lessons 4.4 and 4.5 should teach the ideas that keep recurring in the 2025–2026 literature rather than a list of acronyms. Each idea maps back to an earlier lesson:

- importance ratios and clipping at token vs sequence level (1.4, 3.3);
- baselines and advantage normalisation (3.1);
- entropy dynamics (2.4);
- on-policy distillation as DAgger with a dense teacher signal (2.5);
- POMDP credit assignment (1.2).

Four pieces of evidence belong in 4.4. Yue et al. (ICML 2025) found that RLVR models beat their base models at small k, but **base models achieve higher pass@k at large k**, and the RLVR reasoning paths were already in the base model's distribution ([arXiv 2504.13837](https://arxiv.org/abs/2504.13837)). ScaleRL, an ICLR 2026 oral based on more than 400,000 GPU-hours, fits sigmoidal compute–performance curves. It finds that most design choices change compute efficiency rather than the asymptote ([arXiv 2510.13786](https://arxiv.org/abs/2510.13786v1); [ICLR 2026](https://iclr.cc/virtual/2026/oral/10010608)). Thinking Machines frames on-policy distillation as on-policy *and* dense, in contrast to SFT (off-policy, dense) and RL (on-policy, sparse) ([Thinking Machines](https://www.thinkingmachines.ai/blog/on-policy-distillation/)). Finally, DeepSeek-R1, now published in *Nature*, should be cited by its DOI ([*Nature* 645](https://doi.org/10.1038/s41586-025-09422-z)).

On tooling, TRL v1.20 lists `AsyncGRPOTrainer`, `RLOOTrainer` and `DistillationTrainer`, but PPO does not appear on its index page ([TRL](https://huggingface.co/docs/trl/index)). The course should still teach PPO, because CS285, Spinning Up, SB3, CleanRL, verl and OpenRLHF all keep it ([verl](https://github.com/volcengine/verl); [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)). The lab stack keeps Modules 1–3 runnable on a laptop CPU or a single GPU:

- NumPy and Gymnasium Toy Text for Module 1 ([Gymnasium](https://gymnasium.farama.org/));
- CleanRL single-file implementations for reading algorithms ([CleanRL](https://github.com/vwxyzjn/cleanrl));
- SB3 for reliable experts ([SB3](https://stable-baselines3.readthedocs.io/en/master/));
- TRL with LoRA on a sub-1B model for the LLM labs, with verl and OpenRLHF taught conceptually.

Lesson 4.5's capstone should design an RL environment and reward for a voice or booking agent. Suggested visuals:

- bandit regret curves;
- value-iteration heatmaps that converge sweep by sweep;
- the two CliffWalking paths overlaid;
- the PPO clipped objective plotted against the ratio, for positive and negative advantage;
- GRPO group-advantage bars;
- base vs RLVR pass@k curves crossing.

## The transformer track: one class per increment, one test per claim

All the authoritative from-scratch resources build in the same order, and the modern ones then swap parts in the order the industry adopted them. **CS336's Spring 2026 Assignment 1** goes linear → embedding → RMSNorm → SwiGLU → RoPE → softmax → SDPA → causal MHA → block → LM. Students may use only `nn.Parameter`, containers and the `Optimizer` base class, and each piece is checked by `uv run pytest -k test_<name>` through an adapters file ([CS336 handout](https://raw.githubusercontent.com/stanford-cs336/assignment1-basics/main/cs336_assignment1_basics.pdf)). Raschka's repository adds drop-in variant folders: KV cache, GQA, MLA, SWA, MoE, Gated DeltaNet, DSA and cross-layer KV sharing. These are a ready-made reference to diff against ([LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)). Hugging Face's "modular transformers" convention defines new models by inheriting from existing ones, for example Qwen3 from Llama ([HF docs](https://huggingface.co/docs/transformers/main/en/modular_transformers)). That is exactly the code-reuse pattern the user asked for.

The design rule is **composition at the block level and inheritance within a family**. A `Block` accepts any `Attention`, any `FeedForward`, any `Norm` and any `Residual` strategy. MHA → GQA → MLA, and linear attention → DeltaNet → Gated DeltaNet → KDA, are subclass chains that override only projections, state updates and caches. A frozen `@dataclass ModelConfig` together with a Registry/Factory (`ATTENTION["gqa"]`) builds any architecture from a layer pattern string. This puts P3 L5's patterns to work directly. The package layout is `config.py`, `norm.py`, `pos.py`, `ffn.py`, `attention.py`, `cache.py` (`KVCache`, `RollingKVCache`, `LatentCache`, `RecurrentState`), `block.py` (`Block`, `HybridStack`), `model.py` (`DecoderLM`, `LoopedLM`, `MTPHead`) and `tests/` with one file per step. This layout synthesises CS336, nanoGPT and the HF files.

### The increment ladder, its proofs and its pictures

The core proof technique is the **special-case reduction**: every new class must reproduce an already-trusted parent when its new parameter is switched off. Invariance and shape tests sit alongside the reductions.

| # | Increment (class ← parent) | What changes | Shipped in | Test that proves it | Visual that shows the gain |
|---|---|---|---|---|---|
| 0 | `BPETokenizer`, `Embedding`, `BigramLM` | Merge table; lookup table | All | encode→decode is identity; initial loss ≈ ln V | Merge-by-merge animation on a toy corpus |
| 1 | `sdpa()` + causal mask | softmax(QKᵀ/√d + M)V | [Vaswani](https://arxiv.org/abs/1706.03762) | Matches `F.scaled_dot_product_attention(is_causal=True)`; rows sum to 1; editing a future token leaves past outputs unchanged | Masked attention heatmap |
| 2 | `MultiHeadAttention(Attention)` | Split heads, concat, W_O | All | h=1 equals step 1; permuting heads with W_O columns is invariant | Per-head heatmaps side by side |
| 3 | `Sinusoidal`/`Learned(PositionalEncoding)` | Absolute positions | GPT-2 | Closed-form values; learned params = max_len·d | Sinusoid frequency bands |
| 4 | `LayerNorm`, `GELUMLP`, post-norm `Block` → `GPT2` | The 2017–2019 block | GPT-2 | Tiny model overfits one batch; param count matches a formula | Loss curve |
| 5 | `Block(prenorm=True)` | x + F(N(x)) | Modern LLMs | Zero-weight pre-norm block is the identity | Gradient norm by depth, post- vs pre-norm |
| 6 | `RMSNorm(Norm)`, `SwiGLU(FeedForward)` | No mean-centering; gated FFN, d_ff ≈ 8/3·d | Llama, Qwen | RMSNorm = LayerNorm for zero-mean input with β=0; scale invariance | Params/FLOPs bars per sublayer |
| 7 | `RoPE(PositionalEncoding)` + PI/NTK/YaRN | Rotate (q,k) pairs by m·θ | Nearly all | Score invariant to a common position shift; norm preserved; a test pinning `rotate_half` vs interleaved layout | Rotating-dial animation; perplexity vs length beyond training context |
| 8 | `KVCache` + `generate()` (greedy, temperature, top-k, top-p) | Reuse past K/V | All | Token-by-token logits equal the full forward pass (fp32, atol ~1e-5) | Decode time per token, recompute vs cached, as T grows |
| 9 | `GQA(MHA)` | n_kv groups; MQA at n_kv=1 | Llama 3, Qwen3 | n_kv=h equals MHA; n_kv=1 equals MQA; cache ∝ n_kv | **KV-bytes-per-token ladder** (below) |
| 10 | `+QKNorm` | Norm q,k per head | Qwen3, OLMo 2 | Gate-off equals parent | Max attention logit vs training step |
| 11 | `SlidingWindow` + `RollingKVCache` + local:global pattern | Band mask | Gemma 3 (5:1), gpt-oss | W ≥ T equals full attention | KV memory vs context: flat local layers |
| 12 | `+SinkLogit` | Learned per-head sink | gpt-oss | Sink → −∞ equals parent; row sums < 1 | Attention mass on token 0 |
| 13 | `+OutputGate` | Y ⊙ σ(XW_g) | Qwen3-Next/3.5 | Gate ≈ 1 equals parent | Massive-activation histogram |
| 14 | `TopKMoE(FeedForward)` + aux loss + capacity | Sparse experts | Switch, Mixtral | 1 expert, k=1 equals dense; identical experts equal one expert; weights sum to 1; uniform router gives aux = α | Expert-load histogram; active vs total params |
| 15 | `SharedExpertMoE` (fine-grained) | Always-on shared experts | DeepSeekMoE, Kimi, Qwen | Routed experts zeroed equals the shared expert | — |
| 16 | `AuxFreeRouter` | Selection bias only | DeepSeek-V3 | Bias update drives load to uniform; gate weights independent of bias | Load imbalance over steps, aux vs aux-free |
| 17 | `MLA(Attention)` + `LatentCache` | Cache c_KV + decoupled RoPE key | DeepSeek-V2–V4, GLM-5, Kimi K2 | Cache holds d_c+d_R per token; absorbed path equals naive path | KV ladder |
| 18 | `MTPHead` | Predict t+k sequentially | DeepSeek-V3, GLM-5, Nemotron 3 Super | Dropping it leaves main logits unchanged | Draft acceptance rate |
| 19 | `LinearAttention` (recurrent and parallel) → Lightning hybrid | State S += φ(k)vᵀ | MiniMax-01 | Recurrent form equals parallel form | Constant state vs growing KV |
| 20 | `DeltaNet` → `GatedDeltaNet` → `HybridStack("LLLA")` | Delta rule (≈ NLMS) + decay | Qwen3-Next/3.5/4 | α=1 equals DeltaNet; β=0 leaves state unchanged | Associative-recall accuracy vs memory |
| 21 | `KDA(GatedDeltaNet)` | Channel-wise gate | Kimi Linear, K3 | Equal channel gates equal GDN | — |
| 22 | `DSAIndexer` + top-k → CSA/HCA sketch, `IndexShare` | Learned sparse selection | V3.2, V4, GLM-5/5.2 | top-k ≥ T equals dense; mask stays causal | FLOPs/token vs context |
| 23 | `LoopedLM(DecoderLM)` + exit gate | Weight-tied core, input injection | Ouro, Huginn, Dory, Inkling 2 Mini | 1 loop without injection equals a plain stack; params independent of n_loops; exit probs sum to 1; per-loop-cache decode equals full forward | Dory's loops-vs-score chart (below) |
| 24 | `HyperConnections`/`mHC`, `AttnRes(Residual)` | n residual streams; doubly stochastic mixing | DeepSeek-V4 (4 streams) | n=1 with identity mixing equals a plain residual; Sinkhorn output rows and columns sum to 1 | Signal-gain-by-depth plot, HC vs mHC |

The test list is adapted from the reductions that follow from each paper's definitions and from CS336's testing pattern. The per-step references for the Chinese-lab components are DeepSeek-V2/V3 for MLA and MTP ([arXiv 2405.04434](https://arxiv.org/abs/2405.04434); [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)), Gated DeltaNet ([arXiv 2412.06464](https://arxiv.org/abs/2412.06464)), Kimi Linear ([arXiv 2510.26692](https://arxiv.org/abs/2510.26692)), Qwen's gated attention ([arXiv 2505.06708](https://arxiv.org/abs/2505.06708)) and mHC ([arXiv 2512.24880](https://arxiv.org/abs/2512.24880)). DeepSeek-V4's hash routing in its first MoE layers and its 4-stream mHC are documented in NVIDIA's Megatron-Bridge pages ([NVIDIA docs](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/deepseek/deepseek-v4.html)).

The visual centrepiece should be an **increment scoreboard**. It is one chart, recomputed live from each step's `ModelConfig`, with one row per step. The columns are total and active parameters, KV bytes per token, FLOPs per token at 32K context, tiny-corpus validation loss and measured decode tokens per second. The learner then sees what each class buys and what it costs. The KV ladder shows why. My own arithmetic for a reference model (d=4096, 32 layers, 32 heads of 128, BF16) gives these KV-cache sizes:

| Variant | KV per token | At 128K context |
|---|---|---|
| MHA | 512 KiB | 64 GiB |
| GQA with 8 KV heads | 128 KiB | 16 GiB |
| MQA | 16 KiB | 2 GiB |
| MLA with d_c=512 and d_R=64 | 36 KiB | 4.5 GiB |

Shipped models give anchor points for the same chart:

- Qwen3.5 caches about 30 KiB per token by interleaving Gated DeltaNet layers ([Qwen3.5 card](https://dell.huggingface.co/models/Qwen/Qwen3.5-397B-A17B)).
- **DeepSeek-V4-Pro at 1M context uses about 27% of V3.2's per-token FLOPs and 10% of its KV cache** ([V4 report](https://arxiv.org/abs/2606.19348)).
- V4.1-Flash reaches about 890 bytes per token of global KV in FP4 ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)).
- GLM-5.2's IndexShare reuses one indexer across four sparse layers and cuts per-token FLOPs **2.9× at 1M**, without a proportional KV saving ([GLM-5.2 card](https://huggingface.co/zai-org/GLM-5.2)).

### Looped transformers moved from papers to shipped models in October–November 2026

Looping has the most new content, because the app has **none**. A grep of W10–W14 for "loop", "Ouro", "Huginn" and "recursion" returned nothing. The research lineage runs as follows:

- The Universal Transformer (2018) introduced one shared block applied repeatedly with halting ([arXiv 1807.03819](https://arxiv.org/abs/1807.03819)).
- Huginn (Feb 2025) introduced the prelude/recurrent-core/coda design with input injection and a randomly sampled recurrence count during training ([arXiv 2502.05171](https://arxiv.org/abs/2502.05171)).
- Ouro (Oct 2025) trained 1.4B and 2.6B LoopLMs on 7.7T tokens with an entropy-regularised learned exit ([arXiv 2510.25741](https://arxiv.org/abs/2510.25741)).

Ouro's released code is the cleanest teaching reference. It runs the layer stack `total_ut_steps` times and gets an exit logit from `nn.Linear(hidden, 1)` after each pass. It weights each pass's logits by p_i = λ_i·∏(1−λ_j), with the remainder going to the last pass. It keeps one KV slot per (loop, layer) ([modeling_ouro.py](https://huggingface.co/ByteDance/Ouro-1.4B/blob/main/modeling_ouro.py)).

Shipped models show three granularities of looping, and the track should teach all three. **NVIDIA's Dory1.0-4B** (16 Oct 2026) loops a prelude/core/coda: 8 input layers, a 20-layer shared core re-injected every loop, and 8 output layers, configurable from 1 to 4 loops. Its card gives the most instructive chart in the whole track. **SWE-bench Verified rises from 50.3 (1 loop) to 59.5 (2) to 61.8 (4), while AA-Omniscience stays flat at 10.03/10.08/10.03**: loops add reasoning, not knowledge ([Dory card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)). **Thinking Machines' Inkling 2 Mini** (20 Nov 2026) loops only its middle layers (7–18 run three times) through a gate initialised closed. Middle-layer looping beat final-layer looping on 27 of 28 evals, and five passes shortened chain-of-thought from **3,703 to 1,661 tokens** ([Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/)). Z.ai's GLM-5.4 reportedly runs 28 layers twice at about 750B scale and reuses pass-1 sparse indices in pass 2. Those details come only from the press ([MarkTechPost](https://www.marktechpost.com/2026/11/23/zai-glm-5-4-loop-transformer/)) and should be labelled as such.

The interview takeaway is that loops cost latency and KV memory in proportion to the number of passes, unless the cache is shared (Dory's last-loop option, GLM-5.4's index reuse).

### The inference engine is a second ladder built on the same model

Inference engineering should get its own incremental build on top of the step-8 model, with a single plot per increment:

| # | Increment | Proof test | Visual |
|---|---|---|---|
| E1 | Naive generate vs KV cache; prefill vs decode split | Cached = full forward | Roofline with prefill (compute-bound) and decode (bandwidth-bound) as two dots ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/)) |
| E2 | Sampling suite (greedy, temperature, top-k, top-p, min-p) | Seeded outputs reproducible; top-k=1 equals greedy | Token-probability bars before and after each filter |
| E3 | Paged KV cache with a block table ([PagedAttention](https://arxiv.org/abs/2309.06180)) | Same logits as a contiguous cache | Memory-fragmentation strip, contiguous vs paged |
| E4 | Prefix sharing / radix tree ([SGLang](https://arxiv.org/abs/2312.07104)) | Shared-prefix requests reuse blocks; refcounts drop to 0 on free | Cache-hit rate vs shared-prompt length |
| E5 | Continuous batching + chunked prefill scheduler ([Sarathi-Serve](https://arxiv.org/abs/2403.02310)) | No request starves; per-step token budget respected | TTFT and TPOT vs batch size |
| E6 | KV quantisation (int8/FP8, then FP4 like V4.1) | Error bound vs FP32 cache | Bytes/token vs logit error |
| E7 | Speculative decoding with rejection sampling ([Leviathan et al.](https://arxiv.org/abs/2211.17192)), then the step-18 MTP head as drafter, then n-gram/suffix drafting | Output distribution matches the target model's (statistical test with fixed seeds) | Acceptance rate and speedup vs batch size, showing why speculation fades at high load (DSpark's motivation) |
| E8 | Tiled online-softmax attention, then split-K FlashDecoding | Equals SDPA | HBM bytes moved, naive vs tiled |
| E9 | Hybrid-model prefix caching (snapshot recurrent state at block boundaries) | Resumed state equals recomputed state | Memory: KV layers vs constant-state layers |
| E10 | Disaggregation simulator: prefill/decode and encoder ([DistServe](https://arxiv.org/abs/2401.09670); [Mooncake](https://arxiv.org/abs/2407.00079); vLLM EPD) | Conservation of requests | Goodput vs SLO, co-located vs disaggregated |

The kernel step should note that CuTe-DSL, TileLang and Triton are the 2026 kernel languages, and that FA-4 skips online-softmax rescaling unless the running maximum threatens stability. The speculative-decoding step should present the 2026 taxonomy:

1. separate draft models;
2. feature-level heads (Medusa, EAGLE-1/2/3/3.1);
3. built-in MTP modules;
4. block-parallel drafters (DFlash, DSpark), which vLLM serves through Speculators ([vLLM docs](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/));
5. draft-free suffix decoding.

Interview coverage should follow the candidate-reported questions, which come from aggregators, not company sources:

- **Code from memory:** causal SDPA, MHA, KV-cache decode, GQA, RoPE, RMSNorm, SwiGLU, a pre-norm block, a tiny GPT forward and generate, and as a stretch a manual MHA backward. Reports from Meta, Amazon, Google, Apple, Tesla and Mistral loops ask for these ([PracHub, Amazon](https://prachub.com/interview-questions/implement-multi-head-attention-with-a-kv-cache-and-cached-grouped-query-attention); [PracHub, Google](https://prachub.com/interview-questions/implement-a-transformer-block-with-swiglu)).
- **Likely follow-ups:** a sliding-window mask, a top-k MoE with aux loss, QK-norm or gating, and MLA projections.
- **Explain and sketch, as 10-minute drills:** DeltaNet/KDA, the DSA indexer, MTP, a looped core with an exit gate.

## The order of work: twelve corrections to make first

The priority order follows two rules: fix what blocks learning or teaches false facts first, and add breadth after that.

1. **Fix the code editor and ship Python P1 together.** Tab should insert four spaces and Shift-Tab should dedent. Without that, no exercise is usable, and every later track assumes P1.
2. **Correct the outright errors and imprecisions**: ledger rows 1–6 (Muon/power iteration, DataLoader seeding, GLM-5 tokens, ExecuTorch MPS, V4 token split, MiniMax M2 MTP), plus row 18. Each takes about an hour.
3. **Add the missing foundation days**: information and decision theory, and constrained optimisation, in F0. Then the LM-objective and decoding days in W10, the MLP-and-fitting opener in W05, and the number-representation on-ramp in W21.
4. **Fix the order**: move the GPU, roofline and resource-accounting material ahead of W12 D5 and W14, and run the RL course before W17.
5. **Rewrite the three reversed narratives**: MiniMax's three acts, DeepSeek's V4.1 encoder–decoder and Engram, and tabular ML after TabPFN and TabArena. At the same time, re-frame AUPRC, Muon's speedup, the ASR landscape and the runtime tables (rows 7–12, 16).
6. **Build transformer-track steps 0–10 with their tests**. This is the must-code interview tier.
7. **Build inference-engine steps E1–E5 and E7**, the ones interviews and the user's on-device goals hit hardest.
8. **Ship Python P2–P4**, and convert W01 D1–D4 and E2 into interview summaries that link back to them.
9. **Ship the RL course**, Modules 1–3 first, then Module 4 linked to W17/W18.
10. **Apply the Aug–Dec 2026 updates**: W11 D5 timeline, W13 (QSA, CSA2, MSA), W14 (FA-4, DSpark, EPD), W15 (Blackwell, NVFP4), W17 (TRL defaults, LoRA for RL, DAPO evidence), W18/W19 post-V4 releases, W20 (MCP 2026-07-28, Kalai, a dated benchmark map), W25 runtimes. Label secondary-only facts as "reported".
11. **Build transformer-track steps 11–24 and engine steps E6 and E8–E10**, including looping with the Dory and Inkling 2 Mini charts.
12. **Add a per-day Sources footer**, and batch-verify the reference-knowledge arXiv IDs before publishing them.

Within each week, apply the six-part lesson template as each day is touched.

## Conclusion

The audit changes what "making the course deeper" means. The app does not need more frontier facts. It is already current to mid-2026 and right on almost every claim checked. It needs a **floor**. What a from-zero learner lacks are the concepts the app uses without teaching (entropy, KKT, the LM loss, the MDP, two's complement) and the numeric examples that turn formulas into intuition. That makes the work bounded and parallel. One template applied to about 135 days, two inserted foundation days and three new tracks would convert accurate revision notes into a course without discarding them. Because the same OOP skeleton runs through Python P3 L5, W09's `nn.Module`, the transformer track and the inference engine, the user learns software design once and then reuses it four times, which is the code-reuse discipline he asked for.

Two cautions apply. First, late 2026 moved faster than primary documentation. Looped models, Qwen4, MiniMax M4 and GLM-5.4 are real trends, but several of their details exist only in aggregators. An app that promises "nothing assumed" must label them, not smooth them over. Second, the audits did not cover Elective E1 (recommender systems) at all, and they covered W26–W27 only lightly. Those sections still need the same pass, as does the user's requested "My notes" feature, which is a product decision outside this research.
