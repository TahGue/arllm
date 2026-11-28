# Small-group / single-GPU training-efficiency tricks (2023–2026), for arllm

Context for the reader: arllm uses a 25M-param transformer (RoPE, SwiGLU, RMSNorm, AdamW lr 1.5e-3, WSD, bf16) on one RTX 4090, trained on 20M words / ~147M chars of diacritized classical Arabic for ~4 epochs. A word-slot model sees roughly 20M positions per epoch, about 1 token per parameter per epoch. The char model sees about 147M per epoch. Both are well inside the **data-limited, multi-epoch** regime. Most speedrun tricks were tuned for the opposite regime: single-epoch on effectively unlimited FineWeb, 124M params, 8xH100. Each trick below is tagged with how well it should transfer.

Research date: 2026-11-28. Line counts are my estimates, not measured.

## modded-nanogpt / NanoGPT speedrun record history: which tricks help most per line of code?

### Takeaway
On the 124M track, a short list of architecture and optimizer changes, each under 30 LOC, gave most of the early wall-clock gain from 45 min to about 3 min. These are Muon, ReLU², QK-norm, zero-init output projections, untied head, logit softcap, U-net skips, value embeddings, and sliding-window/window warmup. From 2025 on, most records are kernel, FP8 or distributed-systems work that does not matter for a 25M model on one GPU. The exceptions are a few cheap modelling tricks: smear, backout, cautious weight decay, multi-token prediction, and bigram hash embeddings. Record deltas are confounded, because each record bundles several changes and is timed on 8xH100.

### Cited Findings
**Record history (124M track, target 3.28 val loss on FineWeb, 8xH100)** — all from [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)
- #1 llm.c baseline 45 min (05/28/24). #2 tuned LR + rotary 31.4 min (06/06/24).
- #3 Muon 24.9 min (10/04/24). #4 Muon improvements 22.3 min.
- #5 (10/14/24): padded embeddings, **ReLU²**, **zero-init projections**, and **QK-norm** together took 22.3 to 15.2 min. This was the biggest single architecture jump.
- #8 **Untied embedding and head** (11/03/24): 12.0 to 10.8 min.
- #9 (11/06/24): **value and embedding skip connections, momentum warmup, logit softcap (30)**, 10.8 to 8.2 min.
- #10 bf16 activations: 8.2 to 7.8 min.
- #11 **U-net pattern skip connections + double LR** (11/10/24): 7.8 to 7.2 min.
- #12 1024-ctx dense attention replaced by 64K-ctx **FlexAttention** with sliding window (11/19/24): 7.2 to 5.03 min. #13 **attention window warmup**: 5.03 to 4.66 min.
- #14 **Value embeddings** (12/04/24): 4.66 to 4.41 min. #15–17 refinements (U-net value embeds, sparsified value embeds, dropping an attention layer) reached 3.57 min.
- #18 **Lower logit softcap from 30 to 15** (01/04/25): 3.57 to 3.4 min. This was a one-constant change.
- #19 **FP8 head**, offset logits, LR decay to 0.1x instead of 0: 3.4 to 3.142 min.
- #20 merged QKV, long-short attention (Gemma-2 style), attention scale, lower Adam eps: 2.992 min. #21 reduced batch size: 2.933 min.
- 2025 records include: #26 EoS-aligned batch starts + cooldown fraction 0.45 (2.863); #28 sparse attention gate; #31 dynamic YaRN; #34 **smear token embeddings one position forward** (2.565 to 2.547); #38 **Polar Express** replacing Newton-Schulz (2.483 to 2.476); #40 **Backout** + hyperparameter tuning (2.447 to 2.358); #41 **NorMuon** (2.358 to 2.345) and #42 its LR fix (2.313); #43 **Cautious Weight Decay with schedule** (2.313 to 2.284); #46 **batch size schedule** (2.248 to 2.203); #53 **multi-token prediction** plus untying embed/head at 2/3 of training (2.037 to 1.988); #54 asymmetric logit rescale (1.988 to 1.940); #55 gates on value embeds and skips (1.94 to 1.918).
- 2026 records include: #58 paired-head attention (1.878 to 1.820); #62 **bigram hash embedding** (1.748 to 1.655, one of the largest late modelling gains); #72 higher minimum LR + max_seq_len schedule (1.496); #73/#77 partitioned hyperconnections, later replaced by a single saved activation; #81/#85 MUDD skip connections (1.363 / 1.271); #82 learnable XSA; #88 prefix-token-prediction auxiliary loss (1.243). #92 (08/30/26) reached 0.665 min using sampled softmax, an 84.6M-row hashed n-gram table, the ANVIL optimizer, full FP8 MLP, and CUDA graphs.
- Medium track (350M, target 2.92): #3 **standard weight decay** 29.3 to 28.1 min; #5 longer LR cooldown; #6 **2x MLP weight decay**, QKV norm; #8 cubic sliding-window schedule; #9 two value embeddings; #10 second input embedding; #12 Snoo outer optimizer; #13 **EMA wrapper on Muon**; #15 Backout; #16 Smear-MTP.
- README headline: under 40 s and under 330M tokens, versus 45 min and 10B tokens for llm.c. A 1.5B scale-up reached GPT-2-XL HellaSwag for $233 versus $576 (~2.5x). The README also lists "tail weight averaging (EMA) with a raised LR floor" without tying it to a record.

**Muon details** — [Keller Jordan, "Muon" blog, 2024-12-08](https://kellerjordan.github.io/posts/muon/)
- Muon orthogonalizes the SGD-Nesterov momentum update with 5 Newton-Schulz steps in bf16, coefficients (3.4445, −4.7750, 2.0315). It is applied only to 2D hidden weights. Embeddings, the output head, and scalar/vector params stay on AdamW. Q, K and V work better orthogonalized separately.
- Reported gains: ~1.35x faster on the speedrun; CIFAR-10 94% in 3.3 to 2.6 A100-s; 1.5B to GPT-2-XL level in 10 vs 13.3 8xH100-hours. FLOP overhead is ~0.7% at speedrun scale. The core Newton-Schulz function is ~15 lines.

### Inferences
Ranked for arllm by expected gain per LOC. "Transfer" means how likely the trick is to help a 25M, multi-epoch, single-GPU run.
1. **Muon for 2D hidden weights, AdamW for embeddings/head/norm scalars** (~40–60 LOC, or `torch.optim.Muon` if the torch version has it). Evidence is strong at small scale: 1.35x speedrun, ~1.3–1.4x at 0.1–0.5B in the fair benchmark below. Transfer is high. Add weight decay (see the data-limited section).
2. **QK-norm + zero-init output projections (attn-out, MLP-down) + logit softcap ~15–30** (~10 LOC total). These are stability tricks that let the LR go higher, and transfer is high. Softcap is `logits = c*tanh(logits/c)`, 2 LOC.
3. **Value embeddings** (~15 LOC). Extra embedding tables are added to V in some layers, inspired by Zhou et al. 2024. They are cheap in FLOPs but add parameters, which may raise the capacity-to-data ratio in a data-limited setting. Transfer is medium; worth an A/B. For the word-slot model, a factored root/pattern value embedding is a natural fit.
4. **U-net skips (layer i to layer L−i, learned scalar weights) + embedding skip / "x0" mixing** (~15 LOC). Transfer is medium-high.
5. **ReLU² MLP vs SwiGLU** (~3 LOC). The speedrun uses ReLU², but arllm already uses SwiGLU and there is no matched A/B in the README. Transfer is uncertain; test it, since ReLU² can be faster at equal params.
6. **Untied head** (1 LOC). This adds params, so in a data-limited setting test tied vs untied. The speedrun re-tied (#51) and then untied at 2/3 of training (#53).
7. **Smear** (#34, ~10 LOC). Gated mixing of the previous token's embedding gives a cheap bigram feature. **Bigram hash embedding** (#62, ~20 LOC) is the large late gain and is very relevant for a char-level model, which would get character n-gram features. For the word-slot model it could hash the previous word or root.
8. **Multi-token prediction auxiliary loss** (#53, ~20 LOC). It plausibly acts as a regularizer under data repetition; the 2026 augmentation paper below finds target-offset prediction delays overfitting.
9. **Cautious weight decay** (#43, ~5 LOC): decay only coordinates where the update sign agrees with the parameter sign. **Backout** (#40, ~5 LOC).
10. **Sliding-window attention + window warmup / seq-len warmup** (~20 LOC with FlexAttention). This mainly buys wall-clock at long context. arllm's word-slot sequences are short, so the gain is low. For a char-level model with long context it is medium.
11. **Low-value for arllm**: FP8 head (the char vocab is tiny; Ada sm_89 supports FP8 but gains are kernel-bound), distributed comms records, Triton fusions, and CUDA graphs. CUDA graphs via `torch.compile(mode="max-autotune")` may help small models on a 4090 because launch overhead dominates at 25M params; that is my inference, not from a source.
12. Speedrun "reduce batch size" and batch-size schedule results reflect token efficiency in a single-epoch regime. In multi-epoch, smaller batches also help (see Kim et al. CPT below).

### Gaps
- The README gives no isolated ablations; every per-trick gain is a confounded wall-clock delta at 124M/8xH100.
- I found no published ablation of these tricks at ~25M params or in a multi-epoch setting.
- The README does not describe embedding-LR settings as a separate item. The values in `train_gpt.py` were not checked.

## Speedrun-culture lessons and Muon follow-ups (Moonlight, AdaMuon, NorMuon, PolarGrad, Dion)

### Takeaway
Muon's successors make small but consistent improvements: NorMuon (per-neuron second moment) and Polar Express (better polar iteration) both made it into speedrun records. Moonlight's lesson for transfer is to add weight decay and match the update RMS so Adam-tuned LRs carry over. The general lesson from the speedrun culture is to tune the AdamW baseline hard before believing any optimizer claim.

### Cited Findings
- **NorMuon** (Li, Liu, Liang, Chen, Zhao; arXiv 2510.05491, Oct 2025) pairs Muon orthogonalization with neuron-wise adaptive learning rates. It reports 21.74% better training efficiency than Adam and 11.31% over Muon at 1.1B, with Muon-like memory — [arXiv](https://arxiv.org/html/2510.05491v1). In the speedrun it gave 2.358 to 2.345 min (#41), then 2.313 after an LR fix (#42) — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).
- **AdaMuon** (Si, Zhang, Shen; arXiv 2507.11005, Jul 2025) adds per-parameter second-moment modulation and RMS-aligned rescaling. It claims faster convergence than Muon across scales — [arXiv](https://arxiv.org/html/2507.11005v1). NVIDIA's Emerging Optimizers library implements adamuon / normuon / namo as modes of a single `adaptive_muon` class — [NVIDIA docs](https://docs.nvidia.com/nemo/emerging-optimizers/latest/_modules/emerging_optimizers/orthogonalized_optimizers/adaptive_muon.html).
- **Polar Express** replaced Newton-Schulz in speedrun #38 (2.483 to 2.476 min), a small gain. The medium track earlier gained from tuned NS coefficients (#4, 28.1 to 27.7 min) — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).
- nanochat (Karpathy, Oct 2025) uses Muon (Polar Express, with NorMuon-style variance reduction per secondary summaries) on 2D matrices and AdamW on embeddings and scalars. The Muon LR is scaled by max(1, rows/cols)^0.5 — [nanochat repo](https://github.com/karpathy/nanochat); [secondary summary](https://www.mintlify.com/karpathy/nanochat/architecture/optimizer). Its d20 "best ChatGPT $100 can buy" speedrun is ~4 h on 8xH100 — [nanochat discussion #1](https://github.com/karpathy/nanochat/discussions/1).
- Medium-track speedrun: an **EMA wrapper on Muon** (#13) and the **Snoo** outer optimizer (#12) each gave small gains (23.45 to 23.28 to 23.14 min) — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).
- Speedrun lesson: Keller Jordan argues that many prior optimizer claims rested on under-tuned AdamW baselines — [Muon blog](https://kellerjordan.github.io/posts/muon/).

### Inferences
- For arllm, the recommended order is plain Muon first, then the NorMuon modification (~10 extra LOC: a row-wise second-moment EMA on the orthogonalized update). Polar Express coefficients are a drop-in coefficient swap, ~10 LOC.
- Use a Moonlight-style update-RMS match (scale the Muon update to ~0.2·sqrt(max(m,n)) RMS) so the existing AdamW lr 1.5e-3 / wd can be reused, and apply decoupled weight decay to Muon params. This comes from my knowledge of the Moonlight paper (Liu et al., Moonshot AI, arXiv 2502.16982, Feb 2025, ~2x compute efficiency vs AdamW claimed); it was **not re-verified in this session**.

### Gaps
- I did not fetch PolarGrad or Dion (Microsoft, distributed orthonormal updates). Dion targets large-scale sharded training and is likely irrelevant on one GPU.
- No AdaMuon/NorMuon numbers below ~100M params were found.
- Moonlight's numbers were not verified this session.

## Optimizer alternatives under fair tuning (SOAP, Shampoo, Schedule-Free, AdEMAMix, Lion, Sophia)

### Takeaway
Wen et al. (Sep 2025, ICLR 2026) found that well-tuned AdamW is a hard baseline. The best matrix optimizers (Muon, SOAP) give ~1.3–1.4x at 0.1–0.5B params, falling to ~1.1x at 1.2B. Lion and Sophia do not beat tuned AdamW. Rankings can flip during LR decay, so compare final checkpoints only. At 25M params arllm is in the regime where Muon/SOAP gains are largest.

### Cited Findings
- Wen, Hall, Ma, Liang, "Fantastic Pretraining Optimizers and Where to Find Them" (arXiv 2509.02046, 2025-09-02; ICLR 2026). They benchmark 10 optimizers at 0.1B–1.2B params and 1–8x Chinchilla data, with careful per-optimizer tuning — [arXiv](https://arxiv.org/abs/2509.02046), [ICLR](https://iclr.cc/virtual/2026/poster/10011758).
- The maximum speedup over tuned AdamW is ~1.4x (0.1–0.5B). Scalar optimizers average under 1.2x; matrix optimizers reach ~1.3x up to 520M. At 1.2B, NAdamW, Muon and SOAP are all ~1.1x, and Muon/SOAP no longer significantly beat NAdamW — [arXiv HTML](https://arxiv.org/html/2509.02046v2).
- Muon is best at 1–4x Chinchilla and is overtaken by **SOAP** at 16x Chinchilla on 300M. Data-rich-per-param regimes favour SOAP — [arXiv HTML](https://arxiv.org/html/2509.02046v2).
- **Lion** is within ~5% of AdamW, its gap widens with size, and its optimal wd is ~0.6 vs ~0.1 for AdamW. **Sophia** gave no significant speedup under 0.5B; the earlier 2x claim used an under-tuned AdamW with a non-shuffled loader. **Kron (PSGD)** only matches or beats AdamW with large wd (~0.5). **NAdamW, Mars, and Cautious** consistently beat AdamW slightly — [arXiv HTML](https://arxiv.org/html/2509.02046v2).
- AdamW tuning matters more than the choice of optimizer: tuning only LR in the GPT-3 recipe gave up to ~2x at 100M. Coordinate-descent tuning at 130M cut loss 3.298 to 3.263 (warmup 1000 to 2000, batch 256 to 128, grad clip 1 to 2, lr 8e-3, wd 0.1). The 520M sweeps preferred peak lr 4e-3 to 8e-3. Nonzero wd and decay to a small LR are essential — [arXiv HTML](https://arxiv.org/html/2509.02046v2).

### Inferences
- arllm's lr 1.5e-3 is probably **too low** for a 25M model. Wen et al. found optimal AdamW LRs of 4e-3 to 8e-3 even at 130M–520M, and smaller models usually tolerate higher LR. A quick LR sweep (3e-3, 6e-3) with QK-norm/softcap in place is likely the single cheapest gain (0 LOC).
- Cheapest ranking for arllm: (a) tune AdamW LR/warmup/wd/batch (0 LOC); (b) Muon (~50 LOC); (c) NAdamW or Cautious-AdamW (~5 LOC each, small consistent gain); (d) SOAP (~200 LOC or a pip package) only if many epochs push the run into a high tokens-per-param regime. The char model at 4 epochs is ~600M tokens for 25M params, ~24 tokens/param, about 1.2x Chinchilla, so Muon should be preferred. Skip Lion and Sophia.
- Since the WSD schedule is already in place, Schedule-Free AdamW is unlikely to add much.

### Gaps
- Wen et al.'s per-size speedup figures are only in plots (Fig. 3). I could not extract exact per-optimizer numbers at 130M.
- Schedule-Free AdamW and AdEMAMix were not covered in the text I retrieved, and I did not find a fair-tuning small-scale comparison for them this session.

## Data-limited / multi-epoch regime (repetition, heavy weight decay, ensembling, distillation, dropout)

### Takeaway
This section matters most for arllm. Under data constraints: (1) up to ~4 epochs is nearly as good as fresh data; (2) optimal weight decay is far above 0.1, about 0.8 for 150M models in Kim et al., and it allows doubling the useful epochs; (3) dropout, especially MLP dropout ~0.1, and input token masking/replacement return as useful regularizers once training runs many epochs; (4) ensembles of independently trained models, distilled into one student, beat any single regularized model. Self-distillation (same-size student) also beats its teacher.

### Cited Findings
- **Muennighoff et al., "Scaling Data-Constrained Language Models"** (arXiv 2305.16264, May 2023, NeurIPS 2023): for a fixed compute budget, up to ~4 epochs of repeated data gives negligible loss change vs unique data, and the value of extra compute decays toward zero with much more repetition. They also fit a data-constrained scaling law and study code augmentation and filtering — [arXiv](https://arxiv.org/abs/2305.16264). (Recalled from the abstract; not re-fetched this session.)
- **Xue et al., "To Repeat or Not To Repeat: Insights from Scaling LLM under Token-Crisis"** (arXiv 2305.13230, May 2023, NeurIPS 2023): repetition causes overfitting. Dataset size, parameter count and objective matter most. Most regularizers did not help, but **dropout was effective**, though it needs tuning as model size grows — [arXiv](https://arxiv.org/abs/2305.13230).
- **Kim, Kotha, Liang, Hashimoto, "Pre-training under infinite compute"** (Stanford, arXiv 2509.14786, Sep 2025; ICLR 2026 oral) — [arXiv](https://arxiv.org/abs/2509.14786), [HTML](https://arxiv.org/html/2509.14786v1):
  - Setup: 200M tokens of DCLM, Llama-style models at 150M/300M/600M/1.4B, AdamW + cosine schedule, ctx 4096.
  - Standard recipe: optimal epochs are 8 (150M, lr 3e-3) and 8 (300M, lr 1e-3). Scaling 150M to 1.4B improves loss by less than 0.1, and 1.4B is worse than 600M.
  - **Tuned weight decay: 0.8 (150M), 1.6 (300M), 3.2 (600M/1.4B)**, versus the default 0.1. Heavy WD **doubles the optimal epochs to 16** (150M/300M at lr 3e-3). Loss then follows a clean power law in N (asymptote 3.43).
  - **Ensembling** (average logits of K independently trained models) reaches an asymptote of 3.34, or 3.27 with members retuned. Even K=3 beats the regularized single-model asymptote. Member heuristic: **2x the locally optimal epochs, 0.5x the WD**.
  - Joint best estimate: 3.17, vs 3.43 regularized and 3.75 standard. Data efficiency: 2.29x (regularized) and 5.17x (joint) relative to standard.
  - **Distillation**: an 8x300M ensemble (3.32) distilled into a single 300M student scores 3.36, keeping 83% of the ensemble gain. **Self-distillation** of a 300M teacher into a fresh 300M student beats the teacher; mixing real and synthetic tokens avoids collapse. Downstream gains are +9% (best ensemble) and +7% (distilled student).
  - Continued pretraining: lower batch size plus epoching added +5.23%, while weight decay did not help in CPT. Dropout was not tuned.
- **Gao et al. (Ubiquant), "What Makes Diffusion Language Models Super Data Learners?"** (arXiv 2510.04071, 2025-10-05): 0.6B AR model, 3B tokens, 120 epochs — [arXiv HTML](https://arxiv.org/html/2510.04071v1).
  - Vanilla AR val loss starts rising at ~10k steps.
  - Input **token dropout** at 0.3–0.5 prevents overfitting; 0.1 does not.
  - **MLP dropout 0.1–0.3 clearly beats baseline** (0.5 too high). Attention dropout 0.1 stops the val-loss rise but gives no downstream gain.
  - WD gains are monotonic over 0.1–0.5.
  - Downstream averages: AR 46.83, DLM 48.08, WD 0.5 49.95, **MLP dropout 0.1 51.30**. A plain dropout beat the diffusion model.
- **"Drop Dropout on Single-Epoch Language Model Pretraining"** (arXiv 2505.24788, May 2025) found dropout off is better for **single-epoch** BERT/Pythia. This is consistent with dropout's value appearing only under repetition — [arXiv](https://export.arxiv.org/abs/2505.24788) (snippet only).
- **Chen et al., "Demystifying Training-Time Augmentation for Data-Constrained LM Pretraining"** (arXiv 2606.16246, Jun 2026, rev. Aug 2026) tested token-level noise (masking, random token replacement), sequence permutations (R2L, FIM) and target-offset prediction for AR training over hundreds of epochs. All of them delay overfitting. **Random token replacement** gave the lowest minimum loss of the single methods, and combining categories helped further — [arXiv](https://arxiv.org/abs/2606.16246) (abstract only; sizes not given).
- **EntroDrop** (arXiv 2512.23422, Dec 2025) applies entropy-guided token dropout for multi-epoch continual pretraining on limited domain data (0.6B–8B). It reports beating standard regularizers — [arXiv](https://arxiv.org/html/2512.23422v1) (snippet only).

### Inferences
These are the highest-priority items for arllm. The word-slot model (~1 position per param per epoch) is severely data-limited.
1. **Raise weight decay sharply** (0 LOC). Kim et al. used 0.8 at 150M with lr 3e-3. Sweep wd ∈ {0.1, 0.4, 0.8, 1.6} with PyTorch-coupled AdamW (effective decay = lr·wd). Exclude norms, biases and probably embeddings, per common practice.
2. **Then raise epochs** (e.g. 4 to 8 to 16), since heavy WD shifts the optimal epoch count up about 2x. Use WSD's decay phase at the end. With the 10-min-to-hours budget, 8–16 epochs of a 25M model on 147M chars is feasible.
3. **Add MLP dropout ~0.1** (2–3 LOC), and possibly residual dropout. Use it only because training is multi-epoch.
4. **Input token corruption** (5–10 LOC): random token replacement or masking at 10–30% on inputs while keeping targets clean. For the char model, replace chars; for the word-slot model, corrupt factored root/pattern ids. A clean-input cooldown at the end may be needed; that last point is my speculation.
5. **Ensemble K=3–5 small models** (trivial LOC, K x compute). Use 2x epochs and 0.5x WD per member, average logits, then **distill** into one 25M student by sequence-level distillation or soft-target KL on the real data (~40 LOC). Self-distillation, even K=1, reportedly beats the teacher. Both fit a few-hours single-4090 budget at 25M params.
6. Multi-token prediction and other target-offset objectives double as data-limited regularizers (2026 augmentation paper), so this speedrun trick probably transfers better than most.

### Gaps
- Kim et al.'s weight decay convention (coupled vs decoupled, and whether embeddings are excluded) was not confirmed. The remaining ~66k chars of the HTML were not read.
- No source tested these recipes at ~25M params or on morphologically rich or diacritized text.
- I did not verify specific numeric results of Muennighoff et al. (e.g. the R* half-life constant) this session.

## BabyLM challenge winners (2023, 2024, 2025): what worked with 10M–100M words?

### Takeaway
At 10M–100M words, the winners changed the **architecture/objective** (LTG-BERT/ELC-BERT in 2023, the hybrid masked+causal GPT-BERT in 2024; diffusion, MoE and teacher-interaction entries in 2025) or used **teacher distillation**. Curriculum learning, the most common submission idea, mostly failed. arllm's 20M words sit between Strict-Small (10M) and Strict (100M).

### Cited Findings
- 2023 (first challenge): the best models overall used the **LTG-BERT** architecture (Charpentier & Samuel); the ELC-BERT variant won — [Findings of the BabyLM Challenge, arXiv 2504.08165](https://arxiv.org/abs/2504.08165v1) (as described in later findings).
- 2024 (second): 31 submissions from 17 countries. The best constructed their own data, new architectures, or new objectives. **Curriculum learning attempts were largely unsuccessful.** Strong results also came from **shorter input sequences** and **student training from a pretrained teacher** — [Findings of the Second BabyLM Challenge, arXiv 2412.05149](https://arxiv.org/pdf/2412.05149).
- The 2024 winner **GPT-BERT** (Charpentier & Samuel 2024) builds on LTG-BERT and trains with **both masked and autoregressive objectives**. It became the 2025 baseline — [2025 findings PDF](https://preview.aclanthology.org/ingest-emnlp/2025.babylm-main.28.pdf).
- 2025 (third): the winners included a diffusion LM (Kosmopoulou et al.), an MoE model (Tapaninaho), and an RL-based interactive approach (Martins et al.). Conclusions: new objectives and architectures win, and interaction with teacher models can yield high-quality LMs — [Findings of the Third BabyLM Challenge, ACL Anthology 2025.babylm-main.28](https://aclanthology.org/2025.babylm-main.28).

### Inferences
- The GPT-BERT result (mixing masked and causal LM objectives on the same backbone) agrees with the diffusion-and-masking data-efficiency results above. A cheap version for arllm is to add a masked-token auxiliary loss on a fraction of batches (~30 LOC).
- Skip curriculum learning.
- Distillation from a larger teacher trained on the same 20M words is a realistic BabyLM-style win; it matches Kim et al.'s ensemble-to-student result.
- Shorter training sequences helped in 2024, which supports sequence-length warmup.

### Gaps
- I did not obtain the per-track leaderboards or exact scores for 2024/2025, or GPT-BERT's ablation numbers.
- BabyLM evaluation (BLiMP, (Super)GLUE, EWoK) differs from the perplexity objective, so the transfer to val loss is not established.

## Other small-group results (SmolLM, TinyStories, Pythia/OLMo, HF Ultra-scale playbook, nanochat)

### Takeaway
nanochat (Oct 2025) packages the speedrun recipe (Muon/NorMuon on matrices, AdamW on embeddings/scalars, aspect-ratio LR scaling) into a full single-node pipeline, which confirms these tricks travel outside the speedrun. I did not research SmolLM, TinyStories, Pythia/OLMo or the Ultra-scale playbook in depth this session.

### Cited Findings
- nanochat speedrun: the d20 model costs ~$100, ~4 h on 8xH100 — [nanochat discussion #1](https://github.com/karpathy/nanochat/discussions/1). It uses a Muon + AdamW hybrid with Muon LR scaled by max(1, rows/cols)^0.5 — [nanochat repo](https://github.com/karpathy/nanochat). A third-party blog says later versions train a 24-layer model with value embeddings and FP8; this conflicts with the d20 naming, and the README leaderboard lists d24 entries — [Dong Wang blog, 2026-03-25](https://dongwang218.github.io/2026/03/25/nanochat/) (unverified).
- In the speedrun, the nanochat-era trick set was folded back into the GPT-2 Medium track (#18, 22.98 to 17.35 min, 12/31/25) — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).

### Inferences
- nanochat's `gpt.py` and `optim.py` are likely the cleanest reference for a single-file Muon + value-embedding + QK-norm + softcap backbone to port into arllm.

### Gaps
- SmolLM (HF, 2024–2025) recipes, TinyStories (Eldan & Li 2023), Pythia/OLMo ablations, and HF's Ultra-scale playbook (2025) were not fetched within the tool budget. The Ultra-scale playbook is about multi-GPU parallelism and is likely of low relevance on one 4090.
- I did not verify exact nanochat d20/d24 hyperparameters.
