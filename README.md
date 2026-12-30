# ML Interview Lab

A 27-week, day-by-day study app for **ML Engineer / Deep Learning / Embedded AI** interviews — from Python and
classical ML to transformers, LLM post-training, the techniques behind DeepSeek, Qwen, Kimi, GLM and MiniMax, and
model optimisation for on-device deployment (quantization, pruning, distillation, runtimes, real-time audio).

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## What's inside

| Page | What it does |
|---|---|
| **Today** | Your tasks for today (theory section, coding exercise, interview coding problem, interview questions; lab day; review day), coding re-solves due, this week's reading, catch-up list, streak |
| **Diagnostic & Week 0** | A 24-question, 10-minute diagnostic (linear algebra, probability, calculus, Python, NumPy, algorithms) that tells you which days of the optional **Week 0 — Foundations** to do before week 1 |
| **6-month roadmap** | All 27 weeks in 6 phases with progress and card mastery per week |
| **My notes** | Under every lesson, exercise and coding problem: what you understood, what's still unclear, and a 1–5 confidence rating, saved as Markdown in `my_notes/` (tracked by git so they can be reviewed). The My notes page filters them (low confidence, open questions) and exports them |
| **Review** | Spaced-repetition deck of 282 interview questions from the weekly plan (★ = high-yield), unlocked as you go; optionally plus the Python and RL courses, Week 0 and the four electives |
| **Mock interview** | Timed question rounds with follow-up probes and self-scoring; weak answers go back into review |
| **Python course** | From zero to advanced in 4 modules × 5 lessons (Python 3.15): running code and indentation, numbers/strings, control flow, functions, collections → files/JSON/CSV, exceptions, modules/venv/uv, generators, closures/functools → OOP in depth (classes, `self`, properties, inheritance, ABCs/Protocols, dunder methods, dataclasses/enums, composition, reading `nn.Module`) → data model and memory, decorators/context managers, typing, threads/processes/asyncio and free-threaded Python, profiling/vectorising/pytest. Worked examples with output, 18 exercises with tests, 68 questions |
| **Build an LLM** | Five code-it-yourself tracks on one small package (`tiny_tf/`), reusing code through inheritance and composition. **Transformer** (12 steps): attention → MHA → RoPE → pre-norm/RMSNorm/SwiGLU → LM + sampling → KV cache → GQA/MQA → sliding window → MoE (aux-loss and DeepSeek's aux-free routing) → MLA → looped/recurrent-depth models. **Train a small LLM** (8 steps): byte tokens, a contiguous validation split and random-window batches → GPT-2 initialisation and the three sanity checks (ln V at init, overfit one batch, gradients everywhere) → AdamW with weight-decay groups, warmup + cosine and clipping → a resumable loop with accumulation and mixed precision (bit-identical resume) → perplexity and bits per byte → fair comparisons of the variants above (same tokens, three seeds) → a small scaling law and Chinchilla sizing → debugging spikes and divergence (QK-norm, warmup, clipping). Its charts are real CPU training runs, and `python -m tiny_tf.train --data your.txt` trains any variant on your own GPU. **State space models** (8 steps): linear recurrence and parallel scan → ZOH discretisation → S4D's recurrence/convolution duality → Mamba's selective scan with a streaming cache → Mamba-2's duality with linear attention (+ Mamba-3) → linear attention, DeltaNet, Gated DeltaNet, KDA → hybrid stacks. **Inference** (7 steps): roofline (prefill vs decode) → paged KV with prefix sharing and copy-on-write → continuous batching → KV quantisation → speculative sampling → tiled online-softmax attention → an engine step. **Compression & efficient fine-tuning** (12 steps): number formats from bits up (two's complement, Q15, FP16/BF16/FP8/FP4) → affine quantisation, granularity, calibration → integer-only int8 layer with fixed-point requantisation → QAT with the STE → SmoothQuant, AWQ, Hadamard rotation, GPTQ → MXFP4/NVFP4 → magnitude/structured/2:4/Wanda pruning → distillation → SVD → LoRA → QLoRA (NF4, double quantisation) and DoRA → a size-vs-quality scoreboard. Each step: the paper, the key equation mapped to the reference code, a live chart of what it buys, an exercise whose tests prove it reduces to the previous step, and My notes. 33 exercises |
| **Reinforcement learning course** | From zero to RL for LLMs and agents: R0 · Start here (no prior knowledge; a click-to-step Q-learning agent), then 4 modules × 5 lessons in the order of Sutton & Barto, Silver's UCL course, CS285 and CS234: bandits, MDPs and Bellman equations, dynamic programming, Monte Carlo and importance sampling, TD/SARSA/Q-learning → function approximation and the deadly triad, DQN and its family, exploration, imitation (BC, DAgger ↔ SFT and on-policy distillation) → policy gradients, actor–critic and GAE, TRPO/PPO, DDPG/TD3/SAC, model-based (AlphaZero, MuZero, DreamerV3) → offline RL, multi-agent, RLHF ↔ DPO derived from one objective, RLVR with GRPO, RLOO, Dr. GRPO, DAPO, GSPO, CISPO and the 2025–26 evidence (pass@k, ScaleRL), agentic RL. Live charts (regret, value iteration, cliff paths, PPO clipping, GRPO advantages, pass@k), 6 from-scratch exercises on dependency-free environments (`tiny_rl/`), 50 questions |
| **Theory by week** | 5 theory sections per week with equations, interview angles, questions and a mini-project |
| **Coding exercises** | 151 Python / NumPy / PyTorch implementation exercises (18 in the Python course, 6 in the RL course, 33 in Build an LLM, 81 in the weekly plan, 5 in Week 0, 8 in the electives) with pytest tests and reference solutions; edit & run in the app's code editor (Tab indents 4 spaces, auto-indent, line numbers, Ctrl+Enter runs) |
| **Coding interview** | 68 interview problems across 20 patterns (hashing, two pointers, sliding window, stacks, binary search, linked lists, trees, tries, heaps, intervals, graphs, backtracking, DP, greedy, bits, matrix, design, randomised, ML from scratch, and **practical multi-level builds**: the 2025–26 frontier-lab format where one problem grows over 3–4 levels, e.g. an in-memory DB with TTL and backup, a bank ledger with scheduled payments, a snapshot store, a resumable data loader, a spreadsheet engine, `cd` with symlinks, a concurrent crawler, profiler trace events and an expiring credit ledger). Each has my own problem statement, hints, follow-ups and a target complexity, plus tests that cross-check random inputs against a brute force. Two are scheduled each week; solve with a timer, and clean solves climb a re-solve ladder (3 → 10 → 30 → 90 days). Also: timed two-problem mocks, a pattern guide with templates, and the 36 ML coding questions interviewers ask most (led by the 2026 "fix the planted bugs in a GPT, then add a KV cache" round), with what each interviewer checks |
| **C/C++ track** | 15 embedded/real-time C++ exercises (fixed point, FIR/biquad, SPSC ring buffer, memory pool, int8 GEMM + requantization, streaming conv, im2col, tiled GEMM…) with tests; compile & run from the app or with CMake |
| **Papers** | The whole reading list (167 primary sources across all 27 weeks + the electives): search, filter by week/topic/source, tick off what you've read, write five-line notes (changed · why · evidence · cost · question), export them as Markdown. Every link goes to arXiv, a DOI or the official page |
| **Week 0 & electives** | Optional sections on their own page, same format as the weeks. **E1 Recommender systems.** **E2 Python internals, OOP & software engineering**: the GIL and why threads don't speed up CPU-bound Python (and what to use instead: processes, asyncio, vectorisation, free-threaded 3.14t), the object model (descriptors, MRO, memory), OOP done well (composition, ABCs vs Protocols), SOLID and the patterns ML code uses (registry, strategy, callbacks, adapter), and testing/config/logging practice — 5 exercises, 21 questions. **E3 LangChain & LangGraph**: the agent loop by hand, LangChain 1.x `create_agent` and middleware, LangGraph state graphs, reducers, checkpoints, human-in-the-loop, multi-agent, testing and evals — 2 exercises rebuilding LangGraph's core. **E4 Behavioural, values, safety & research rounds**: a STAR story bank mapped to published frameworks (Amazon's Leadership Principles, Google's attributes, AI-lab values), AI-lab values rounds and per-round AI-use rules, safety and alignment theory (Constitutional AI, reward hacking, prompt injection, judge bias, interpretability), paper defence, and the ITU-T/AEC domain deep dive for audio and automotive roles — 18 questions |
| **Transformer hub** | Evolution 2017→2026, block anatomy then vs now, attention/positional/MoE cheat sheets, primary sources per tab |
| **Chinese model atlas** | DeepSeek, Qwen, Kimi, GLM, MiniMax models and their signature techniques, with the primary source for each model |
| **Frontier watch** | Ongoing topics worth tracking, where to start reading for each, and how to keep current |
| **Answer grader** | Type your answer; a model (local llama.cpp/Ollama server or the Claude API) grades it against the reference — covered, missed, wrong, vague, plus a follow-up. Offline key-concept fallback |
| **Error log** | Bugs you made and questions you fumbled become review cards |
| **System design bank** | 25 designs with clarify → numbers → design → trade-offs → follow-ups, timer and notes: 14 embedded/audio/edge designs plus the LLM-era prompts reported in 2025–26 loops (LLM batching and serving, a ChatGPT-style chat service, enterprise RAG with permissions, a tool-using support agent, an LLM eval platform, a cloud voice agent with a latency budget and barge-in, a code assistant, a fine-tuning platform, feed ranking, content moderation, and a design-review drill) |
| **GPU notebooks** | 7 Colab/Kaggle notebooks: Triton fused kernels, FlashAttention, tiled & int8 matmul, torch.compile/profiler, CUDA graphs, DDP vs FSDP2, FP8 |
| **Hardware capstone** | KWS from training → distillation → pruning → QAT → integer-only engine → device benchmark → C header for an MCU |
| **Interview in a week** | Enter your interview date and role → a 7-day crash plan with must-code drills, daily coding-round problems, top questions and checklists |
| **Labs** | 14 interactive labs: bias–variance, metrics, k-means/GMM, optimisers, CNN cost, attention/RoPE, KV cache & sampling, MoE routing, efficient attention, diffusion, GRPO/CISPO, roofline & Q15, quantization, pruning |

## The plan

| Phase | Weeks | Focus |
|---|---|---|
| 1 Foundations | 1–4 | Python for interviews, linear models & metrics, trees/boosting/SVM, unsupervised & messy data |
| 2 Deep learning & PyTorch | 5–9 | backprop & autograd, optimisers (incl. Muon) & mixed precision, CNNs, sequence/audio models, PyTorch engineering |
| 3 Transformers & LLMs | 10–16 | attention & positional encodings, the evolved block (GQA/MLA, mHC, AttnRes), MoE & scaling, efficient attention (DeltaNet, DSA, CSA/HCA), inference optimisation, multi-GPU & GPU kernels, generative models |
| 4 Post-training, Chinese playbook & LLM behaviour | 17–20 | SFT/LoRA/RLHF/DPO/GRPO family, the DeepSeek lineage, Qwen/Kimi/GLM/MiniMax, hallucination, tokenisation failures, tool use, LLM evaluation, on-device RAG & agents |
| 5 Embedded AI & optimisation | 21–25 | hardware & roofline & fixed point, quantization I & II (GPTQ, AWQ, SmoothQuant, rotations, MXFP4), pruning & distillation, deployment (ExecuTorch, LiteRT, TFLite Micro, on-device LLMs, streaming audio) |
| 6 System design & sprint | 26–27 | embedded ML system design, timed coding, debugging round, stories, full mock loops |

Each week: **days 1–5** theory + code + questions (days 2 and 4, and sometimes 5, also carry one interview coding problem), **day 6** lab/mini-project, **day 7** review + timed mock + teach-back.

**Week 0 (optional)** comes before week 1: linear algebra, probability & statistics, calculus & gradients, Python for interviews, NumPy & complexity, each with a from-scratch exercise. Take the diagnostic to see which days you need.

## Exercises

```bash
pytest tests/exercises/test_w10_mha.py      # test your implementation in exercises/
pytest tests/exercises/test_c25_min_window.py  # an interview coding problem
MLPREP_TARGET=solutions pytest tests/exercises   # check the reference solutions
pytest tests/test_app.py                   # every page renders
python tools/verify_app.py                 # deep check: every lesson day, exercise, problem, design and C++ exercise (~3 min)
```

Progress is saved to `progress.json` (git-ignored). Set `MLPREP_PROGRESS=/path/progress.json` to keep it elsewhere.

Content reflects public information up to November 2026; model details come from the labs' technical reports and model cards.

## Repository layout

```
streamlit_app.py        entry point (navigation)
app_pages/              Today, diagnostic, roadmap, review, mock, theory, exercises, coding, papers, sprint, hub, atlas, frontier, settings
app_pages/labs/         the 14 interactive labs
content/weeks/wNN.md    theory (days 1–5), mini-project and question bank for each week (★ = high-yield)
content/foundations/    Week 0 (f0.md) · content/coding/patterns.md (interview method + pattern guide)
exercises/              stubs you edit (generated from solutions/ by tools/make_stubs.py): f0_* Week 0, wNN_* weekly, e1_*/e2_* electives, cNN_* interview problems
solutions/              reference solutions
tests/exercises/        pytest tests for every exercise; tests/test_app.py renders every page
content/reading.md      primary sources per week (## W<n>) and per elective (## E<n>) — parsed by mlprep/papers.py · content/system_design.md · content/electives/ (E1 recommender systems · E2 Python internals, OOP & software engineering · E3 LangChain & LangGraph)
cpp/                    C++ track: exercises/, solutions/, tests/ (dependency-free harness), CMakeLists.txt
gpu/                    from-scratch Triton kernels, FlashAttention, static-KV decoder, DDP/FSDP2 script (used by notebooks/)
notebooks/              GPU notebooks (generated by tools/make_notebooks.py)
capstone/               keyword-spotting pipeline: distil, prune, QAT, integer-only engine, C export
```

```bash
cmake -S cpp -B build && cmake --build build -j && ctest --test-dir build      # C++ track (your code)
TRITON_INTERPRET=1 pytest tests/test_gpu_kernels.py                            # Triton kernels on CPU
python -m capstone.pipeline --data synthetic --fast                            # capstone smoke test
```
