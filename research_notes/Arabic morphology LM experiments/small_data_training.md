# Training Techniques for Small LMs on Small/Medium Data (10M–200M words), 2022–2026: catalogue for a single-GPU from-scratch Arabic LM

## BabyLM Challenge (2023, 2024, 2025): what won, what didn't

### Takeaway
LTG-BERT-derived encoders won 2023 (ELC-BERT), and in 2024 the GPT-BERT hybrid (masked + causal next-token objective, shared weights) won both text tracks. Across both years, new objectives, more training compute or epochs, and distillation helped. Curriculum learning and explicit "linguistic bias" did not help on average. In 2025 the best entries again came from new objectives and architectures (diffusion LM, MoE, RL-style interaction), under a 10-epoch cap.

### Cited Findings
**2023 (first challenge)**
- Winning submissions used the LTG-BERT architecture. Training on shorter input sequences and student–teacher distillation helped. Curriculum learning, which accounted for many submissions, was "largely unsuccessful", with only modest gains in some cases. There were more than 30 submissions — [Findings of the BabyLM Challenge (arXiv 2504.08165)](https://arxiv.org/abs/2504.08165v1)
- ELC-BERT ("Every Layer Counts": each layer learns a weighting over all previous layers' outputs, generalizing the residual connection) won both the strict and strict-small tracks. On strict-small it averaged 65.9 across BLiMP, GLUE and MSGS, against 60.8 for the next-best system, with BLiMP 75.8 — [ELC-BERT, arXiv 2311.02265](https://arxiv.org/pdf/2311.02265)
- In ELC-BERT's own base-model ablation, plain LTG-BERT scored 74.5 against 75.3 for ELC-BERT on strict-small. The gain is small relative to variance — [ELC-BERT ar5iv](https://ar5iv.labs.arxiv.org/html/2311.02265)
- BabyLlama (2023): a GPT-2 and a small LLaMA were trained on 10M words, then distilled into a 58M LLaMA student. The student beat both teachers and an identical model trained without distillation — [BabyLlama, arXiv 2308.02019](https://arxiv.org/abs/2308.02019)

**2024 (second challenge)**
- Winner of both Strict and Strict-Small: GPT-BERT. Strict: text average 75.7 (BLiMP 86.1, GLUE 81.5, EWoK 58.4). Strict-Small: 70.4 (BLiMP 81.2, GLUE 76.5, EWoK 54.6). Baselines: LTG-BERT at 64.8 on Strict and BabyLlama at 61.6 on Strict-Small. 31 submissions; the best Strict model was within 2.5 points of human performance on BLiMP — [Findings of the Second BabyLM Challenge, arXiv 2412.05149](https://arxiv.org/html/2412.05149v1)
- The organizers' regression of text score on submission features:

  | Feature | β | p |
  |---|---|---|
  | Training-objective innovation | +4.5 | <0.001 |
  | Dataset creation | +4.8 | <0.05 |
  | Architectural innovation | +3.5 | <0.05 |
  | log training FLOPs | +2.7 | <0.01 |
  | Curriculum learning | −3.6 | 0.055 (n.s.) |
  | "Linguistic bias" | −7.3 | <0.001 |

  Phoneme- and grapheme-aware tokenization did not beat BPE on the base text tasks — [Second BabyLM Findings](https://arxiv.org/html/2412.05149v1)
- The top two systems (GPT-BERT and AntLM) both combined CLM and MLM. AntLM alternated the objective by epoch. No backbone was significant at α=0.05. DeBERTa and HGRN had the highest mean scores; LTG-BERT produced the best single models but also the most variance. Top submissions often trained for many epochs, which makes it hard to separate architecture from compute — [Second BabyLM Findings](https://arxiv.org/html/2412.05149v1)
- BabyLlama-2: a 345M student distilled from the averaged logits of two same-size teachers, trained on 9.5M words. It beat baselines trained on 10M and 100M words with the same data mix, and it beat its own teachers on BLiMP and SuperGLUE. BLiMP correlated with test loss — [BabyLlama-2, arXiv 2409.17312](https://arxiv.org/abs/2409.17312)

**GPT-BERT details (most relevant recipe to copy)**
- **Objective:** masked next-token prediction. Masked-LM outputs are shifted one position right, so both objectives predict the next token. All parameters are shared and nothing is added. The data is duplicated per objective, and a causal:masked ratio sets the batch mix. The final model used 1:15 (CLM:MLM) — [GPT-BERT, arXiv 2410.24159](https://arxiv.org/html/2410.24159v1)
- **Architecture:** LTG-BERT plus an attention-output gate (GEGLU-like), learnable layer weighting, batch-size schedule from 1M to 4M tokens, and a mask-rate schedule from 30% down to 15%.
- **Model and training config:**

  | Track | Params | Layers × hidden | Vocab | Steps | Optimizer |
  |---|---|---|---|---|---|
  | Strict-small | 30M | 12 × 384 | 8,192 | 7,812 | LAMB |
  | Strict | 119M | 12 × 768 | 16,384 | 15,625 | LAMB |

- **Strict-small ablation (Δ when the component is removed; PPL / BLiMP / MNLI / EWoK):**

  | Removed | ΔPPL | ΔBLiMP | ΔMNLI | ΔEWoK | Note |
  |---|---|---|---|---|---|
  | Layer weights | +0.4 | −1.3 | +0.2 | +0.6 | costs ~1.5× training time |
  | Attention gate | +0.3 | −0.3 | +0.3 | −0.9 | |
  | Mask scheduling | +0.1 | −0.1 | −0.7 | −0.6 | |
  | Batch scheduling | +0.7 | −1.1 | 0.0 | +0.8 | ~2× more efficient training |

  Corpus ablation: Cosmopedia-only (synthetic) data cost −7.1 BLiMP — [GPT-BERT](https://arxiv.org/html/2410.24159v1)
- Strict-small comparison (BLiMP / GLUE): GPT-BERT 81.2 / 76.5, ELC-BERT 80.5 / 75.3, LTG-BERT 80.6 / 74.5, decoder baseline 69.8 / 63.3 — [GPT-BERT](https://arxiv.org/html/2410.24159v1)

**2025 (third challenge)**
- Tracks were Strict, Strict-Small, Multimodal and a new Interaction track (a student learns from a teacher's feedback). The organizers capped total compute and evaluated intermediate checkpoints. New objectives and architectures produced the best approaches, and teacher interaction "can yield high-quality LMs". Training FLOPs and performance were "not completely correlated". GPT-BERT was the Strict and Strict-Small baseline — [Findings of the Third BabyLM Challenge](https://aclanthology.org/2025.babylm-main.28)
- Named winners include a diffusion LM (Kosmopoulou et al.), an MoE (Tapaninaho) and an RL-based interactive approach (Martins et al.) — [ACL Anthology search summary of 2025 findings](https://aclanthology.org/2025.babylm-main.28)
- Strict track rule: at most 10 epochs over the 100M words. The masked diffusion LM with frequency-informed masking (up-weighting rare tokens) was "competitive with hybrid AR-masked baselines" — [Kosmopoulou et al., arXiv 2509.05056](https://arxiv.org/abs/2509.05056v1)

### Inferences
- The highest-expected-value architecture for a 10M–100M-word Arabic run is GPT-BERT: an LTG-BERT backbone with the MNTP hybrid objective. It gives a model that both generates (CLM) and scores minimal pairs well (MLM/bidirectional). It is also small enough (30M–120M) for one consumer GPU.
- Curriculum learning is a low-priority ablation: it was the most-tried idea in two challenges and had a non-significant negative effect on average.
- Report gains in multi-seed form. Effects such as layer weighting (~1 BLiMP point) are within the cross-system variance BabyLM reports.

### Gaps
- I could not read the 2025 full results tables (PDF not parsed), so per-track 2025 scores and exact winner rankings are unverified.
- The AntLM numbers, and quantified "dataset creation" gains such as variation sets (Haga et al.), were not extracted.

## Data repetition, ordering/curriculum, synthetic data

### Takeaway
Up to about 4 epochs of repetition is nearly as good as fresh data, and returns decay to roughly zero by about 40 epochs (Muennighoff). BabyLM winners nonetheless trained many epochs on 10M–100M words, where compute is the binding constraint. Curriculum ordering has not reliably helped. Synthetic data helps only as a mixture component.

### Cited Findings
- With fixed compute and constrained data, up to 4 epochs of repeated data gives negligible loss change versus unique data, with no downstream difference. Value decays with more repetition and is "worthless" around 40 epochs. The study covers 400+ models from 10M to 9B parameters, trained for up to 1,500 epochs. In the data-constrained regime, extra compute should go to both more parameters and more epochs — [Muennighoff et al., arXiv 2305.16264](https://arxiv.org/abs/2305.16264); [JMLR version](https://jmlr.org/papers/volume26/24-1000/24-1000.pdf)
- BabyLM 2024: log FLOPs correlated positively with score (β=2.7), and top entries trained many epochs. In 2025 the organizers capped Strict at 10 epochs — [2nd Findings](https://arxiv.org/html/2412.05149v1); [Kosmopoulou et al.](https://arxiv.org/abs/2509.05056v1)
- Curriculum learning: largely unsuccessful in 2023, and β=−3.6 (n.s.) in 2024 — [1st Findings](https://arxiv.org/abs/2504.08165v1); [2nd Findings](https://arxiv.org/html/2412.05149v1)
- Synthetic data: GPT-BERT trained on a 1:1:1 mix of BabyLM, FineWeb-Edu and Cosmopedia (synthetic). Cosmopedia alone cost 7.1 BLiMP points, while the mixture was best — [GPT-BERT](https://arxiv.org/html/2410.24159v1). Haga et al.'s synthetic "variation sets" won an outstanding-paper award in 2024 — [2nd Findings](https://arxiv.org/html/2412.05149v1)

### Inferences
- **Epoch sweep.** For a 50M-word Arabic corpus, test 4, 10 and 20–40 epochs at fixed model size. Muennighoff predicts diminishing returns past ~4 epochs for loss, but BabyLM practice suggests BLiMP-style scores keep improving with more epochs at tiny scale. This is a cheap and informative ablation.
- **Synthetic Arabic text.** Text generated by a bigger Arabic LLM should be tested as a fraction of the mix (e.g. 0/25/50%), never as the sole source.

### Gaps
- I did not find Arabic-specific data-repetition or curriculum studies.
- I did not find quantified gains for Haga et al.'s variation sets.

## Optimizers and recipes (Muon, Lion, schedule-free, WSD, modded-nanoGPT, µP)

### Takeaway
Muon gives a real speedup over well-tuned AdamW at small scale (~1.3–1.4× for models under 0.5B), shrinking at larger scale. WSD matches cosine when the decay phase is about 20%, and it allows continuing from stable-phase checkpoints. The modded-nanoGPT speedrun is a catalogue of architecture tweaks, each with a measured wall-clock gain. µP lets you tune on a tiny model and transfer.

### Cited Findings
- **Muon vs AdamW.** Under rigorous tuning across scales, many claimed 1.4–2× speedups over AdamW come from weak baselines. Matrix optimizers (Muon, Soap) consistently beat scalar ones on small models: about 1.3× for models under 520M parameters, falling to about 1.1× at 1.2B — [Wen et al., "Fantastic Pretraining Optimizers", arXiv 2509.02046](https://arxiv.org/html/2509.02046v1)
- Muon has its largest gain at 1× the Chinchilla tokens-per-parameter ratio. Soap pulls ahead at 8× or higher, which is relevant to multi-epoch small-data runs with high token/param ratios — [Marin W&B report](https://wandb.ai/marin-community/marin/reports/Fantastic-Optimizers-and-Where-to-Find-Them--VmlldzoxMjgzMzQ2NQ)
- **modded-nanoGPT speedrun** (124M GPT-2, target 3.28 FineWeb val loss, 8×H100; the record went from 45 min to under 1 min, using fewer than 330M tokens versus 10B for the baseline). Measured wall-clock deltas versus the previous record:

  | Change | Wall-clock delta |
  |---|---|
  | Tuned LR + RoPE | −13.6 min (45 → 31.4) |
  | Muon | −6.5 min (31.4 → 24.9) |
  | ReLU², QK-norm, zero-init projections | −7.1 min (22.3 → 15.2) |
  | Untied embedding/head | −1.2 min |
  | Value/embedding skips, logit softcap, momentum warmup | −2.6 min |
  | U-net skips | −0.6 min |
  | FlexAttention sliding window | −2.17 min |
  | Value embeddings | −0.25 min |
  | Logit softcap 30 → 15 | −0.17 min |
  | Batch-size schedule | −0.05 min |
  | Multi-token prediction | −0.05 min |
  | Bigram hash embedding | −0.09 min |

  Later records add NorMuon, Polar Express (replacing Newton–Schulz) and cautious weight decay — [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
- **WSD (warmup–stable–decay).** Introduced in MiniCPM — [MiniCPM, arXiv 2404.06395](https://arxiv.org/pdf/2404.06395). It is constant LR plus cooldown and can replace cosine — [Hägele et al., arXiv 2405.18392](https://arxiv.org/html/2405.18392v3). In a small-LM study, WSD with 20% decay matched cosine, and shorter decay underperformed — [IMU-1, arXiv 2602.02522](https://arxiv.org/pdf/2602.02522). Cooldown shape involves a bias–variance trade-off — [Dremov et al., ICLR 2026](https://iclr.cc/virtual/2026/poster/10014035)
- **Schedule-free AdamW.** It matched or beat cosine schedules of various lengths, including on GPT-2 124M on OpenWebText, and was the core of the AlgoPerf 2024 self-tuning winner — [Defazio et al., arXiv 2405.15682](https://arxiv.org/abs/2405.15682). A 2026 follow-up reports it falls behind at large batch, with a "cliff" at 2M tokens/batch versus 4M for AdamW — [ScheduleFree+, arXiv 2605.19095](https://arxiv.org/abs/2605.19095). Consumer-GPU batches are far below this cliff.
- **µP.** Parametrize in µP, tune hyperparameters on a small proxy (e.g. 13M parameters) on one GPU, and zero-shot transfer by width. Available as `pip install mup` — [Tensor Programs V, arXiv 2203.03466](https://arxiv.org/pdf/2203.03466v1.pdf). Practical caveat: the proxy should use the same batch size and step count as the target — [er537/MuP](https://github.com/er537/MuP)
- **LAMB.** GPT-BERT used LAMB, not AdamW or Muon — [GPT-BERT](https://arxiv.org/html/2410.24159v1)

### Inferences
- **Optimizer ablation:** AdamW (well-tuned LR sweep) vs Muon (hidden matrices; AdamW for embeddings, head and gains) vs schedule-free AdamW, all under WSD except schedule-free. Equalize tuning effort, because Wen et al. show weak baselines inflate gains.
- **Cheap architecture defaults to borrow from the speedrun:** RoPE, QK-norm, ReLU², zero-init output projections, untied head, logit softcap and value embeddings. Each is a one-line ablation.
- Speedrun gains are measured as wall-clock to a loss target at about 3 epochs or fewer of web data. Their transfer to 10–40-epoch small-data regimes is unverified.

### Gaps
- No rigorous small-scale Lion vs AdamW comparison was retrieved, so Lion's gains are unverified here.
- No study tested Muon specifically on BabyLM-style multi-epoch data.

## Morphological/linguistic auxiliary losses, distillation from a bigger Arabic LM, tokenizer effects

### Takeaway
Explicit linguistic bias hurt on average in BabyLM 2024 (β=−7.3). Distillation, via ensemble logits or teacher interaction, is one of the most reliable gains at 10M–100M words. For Arabic tokenization, the best evidence is MorphBPE (morpheme-boundary-constrained merges), which lowered LM cross-entropy at 300M/1B. Other evidence says morphological alignment is neither necessary nor sufficient.

### Cited Findings
- "Linguistic bias" submissions scored β=−7.3 (p<0.001). Phoneme/grapheme tokenizers did not beat BPE on base tasks — [2nd BabyLM Findings](https://arxiv.org/html/2412.05149v1)
- Distillation: BabyLlama's 58M student beat its teachers on 10M words — [arXiv 2308.02019](https://arxiv.org/abs/2308.02019). BabyLlama-2's student beat its teachers and 100M-word baselines — [arXiv 2409.17312](https://arxiv.org/abs/2409.17312). The 2025 Interaction track showed teacher feedback "can yield high-quality LMs" — [3rd Findings](https://aclanthology.org/2025.babylm-main.28)
- MorphBPE constrains BPE merges by morpheme boundaries and leaves inference unchanged. It improved morphological coherence and reduced LM cross-entropy across languages including Arabic, in 300M and 1B models. It is reportedly used in Fanar's tokenizer — [MorphBPE, arXiv 2502.00894](https://arxiv.org/html/2502.00894v1)
- For Arabic, BPE with Farasa pre-segmentation outperformed other tokenization strategies across multiple tasks — [arXiv 2403.11130](https://arxiv.org/pdf/2403.11130v2)
- Tokenizer morphological alignment is "neither necessary nor sufficient" for morphological generation — [2026 study, ACL Findings 2026.findings-acl.2068](https://aclanthology.org/2026.findings-acl.2068.pdf). Fewer tokens does not necessarily mean better modeling efficiency — [Tokenizer position paper, arXiv 2601.13260](https://arxiv.org/pdf/2601.13260)
- GPT-BERT used small vocabularies: 8,192 for 10M words and 16,384 for 100M — [GPT-BERT](https://arxiv.org/html/2410.24159v1)

### Inferences
- **Tokenizer ablation for Arabic:** plain BPE vs Farasa/CAMeL-pre-segmented BPE vs MorphBPE-style constrained merges, each at 8k/16k/32k vocab.
  - Compare bits-per-character (BPC) or bits-per-word, not per-token perplexity, because token counts differ across tokenizers.
  - Also compare morphological minimal-pair accuracy.
- **Morphological auxiliary losses** (e.g. predicting root, pattern or POS tags from CAMeL Tools analyses as a multi-task head) have no strong small-data evidence. BabyLM's negative "linguistic bias" coefficient suggests this is a high-risk ablation; frame it as a hypothesis test.
- **Distillation from a bigger Arabic LM** (e.g. a 1–7B Arabic model's logits): a single consumer GPU can precompute top-k teacher logits offline. Storage cost is about k×(int16 id + fp16 logit) per token. Compare against BabyLlama-style self-ensemble distillation, which needs no external model.

### Gaps
- I found no published Arabic-specific distillation-into-tiny-LM results with numbers.
- I found no controlled Arabic study of tokenizer sample efficiency (loss per training word) at a 10M–200M-word scale.
- I found no published results for root/pattern auxiliary losses in small-LM pretraining.

## Cheap evaluation: BLiMP-style minimal pairs for Arabic, probing, building a benchmark

### Takeaway
Arabic minimal-pair resources exist but are limited. Alrajhi et al. (WANLP 2022) has ~3,000 handcrafted pairs over 9 phenomena. MultiBLiMP 1.0 includes Standard Arabic (arb), with ~1,215 UD-derived subject-verb agreement pairs. MultiBLiMP's pipeline (UD trees plus re-inflection) is a template for building a larger Arabic morphological minimal-pair set.

### Cited Findings
- Alrajhi, Al-Khalifa and AlSalman (WANLP 2022) built about 3,000 handcrafted Arabic minimal pairs over 9 phenomena (verbal sentences, nominal sentences, adjective modification, idafa, etc.). They evaluated 15 Arabic BERTs, and CAMeL-CA scored best — [ACL Anthology 2022.wanlp-1.17](https://aclanthology.org/2022.wanlp-1.17)
- MultiBLiMP 1.0 covers 101 languages and more than 128k pairs of subject-verb and subject-participle agreement in number, person and gender. Standard Arabic (arb) is included, with 1,215 items in its table; that this column is the pair count is likely but not defined in the paper — [MultiBLiMP, arXiv 2504.02768](https://arxiv.org/html/2504.02768v2); dataset on [Hugging Face jumelet/multiblimp](https://huggingface.co/datasets/jumelet/multiblimp)
- MultiBLiMP construction:
  - Take nsubj edges from UD trees (noun subject to finite verb or participle).
  - Drop conjoined subjects and clausal subjects.
  - Verify that the language actually has agreement for that feature and word order, using binomial tests on UD/UniMorph co-occurrence.
  - Re-inflect the verb to a contrasting feature value; cap each condition at 100 items.
  - Arabic needs word-order conditioning, because only SV order shows plural agreement for human subjects.
  - Scoring: correct if the grammatical sentence gets the higher log-probability; the mean log-prob difference serves as a confidence measure.

  — [MultiBLiMP](https://arxiv.org/html/2504.02768v2)
- Small monolingual Goldfish models (trained on about 1GB per language) beat Llama3-70B on 14 of 101 languages, which shows small dedicated LMs can be competitive on agreement — [MultiBLiMP](https://arxiv.org/html/2504.02768v2)
- BabyLM's evaluation suite (BLiMP, BLiMP-supplement, (Super)GLUE, EWoK) is the reference for small-LM eval. BLiMP correlates with test loss — [2nd Findings](https://arxiv.org/html/2412.05149v1); [BabyLlama-2](https://arxiv.org/abs/2409.17312)
- MSA comprehension evidence: gender agreement-attraction effects are larger and later than number effects. This argues for separate gender and number conditions in a benchmark — [Frontiers in Psychology 2020](https://www.frontiersin.org/articles/10.3389/fpsyg.2020.586464)

### Inferences
- **Recommended eval stack, cheap on one GPU:**
  1. Held-out BPC (tokenizer-independent).
  2. MultiBLiMP-arb.
  3. Alrajhi et al. pairs, if released (check the paper's GitHub).
  4. A custom morphological minimal-pair set.
- **Building the custom set.** Use CAMeL Tools morphological analysis/generation or UD Arabic-PADT trees to perturb one feature at a time:
  - verb gender/number/person agreement (SV and VS orders);
  - adjective–noun agreement in gender, number, definiteness and case;
  - idafa definiteness (no article on the first noun);
  - broken- vs sound-plural selection;
  - wrong root–pattern combinations (non-words built from real roots in illegal patterns) as a "wug"-style lexical test.

  Score by sentence log-prob. MLMs need pseudo-log-likelihood scoring; GPT-BERT supports causal scoring directly.
- **Ablation design.**
  - Fix the data budget, e.g. 10M and 100M words of the same Arabic corpus.
  - Change one factor at a time from a GPT-BERT-small baseline (30M params, 8k vocab): objective (CLM / MLM / hybrid), epochs (4 / 10 / 20), optimizer (AdamW / Muon), schedule (cosine / WSD), tokenizer (BPE / morph-aware), distillation (off / on).
  - Run 3 seeds each, and report mean ± std on BPC and per-phenomenon minimal-pair accuracy.
  - Effects below ~1 point are within the BabyLM-observed noise.

### Gaps
- I couldn't confirm the MultiBLiMP Arabic per-feature breakdown, or whether the Alrajhi et al. data is publicly downloadable.
- I found no existing Arabic morphological (root/pattern) minimal-pair benchmark or Arabic probing suite designed for small LMs.
