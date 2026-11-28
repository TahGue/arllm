# Make root-and-pattern slots earn their keep

**Bottom line.** The best next experiments for arllm do not add more morphology. They prove, at matched compute and with exact likelihoods, that the root + pattern + affix slot beats cheap baselines that are known to be strong. A char-trigram LM already beat an LM fed automatic MADAMIRA analyses on Arabic (39.87 vs 42.85 perplexity), but no character model reached the oracle that used gold analyses ([Vania & Lopez 2017](https://ar5iv.labs.arxiv.org/html/1704.08352)). arllm's bet is that it can close that gap. Its analyzer, at **95.0% exact root accuracy with a 98% candidate ceiling**, already beats every published QAC root number (73.8% to about 93%) ([Khaliq thesis](https://sro.sussex.ac.uk/id/eprint/53865/); [IQS review](https://iqs.sbu.ac.ir/article_107215_37f1be7a4199df2ed4c04317ce8c817a.pdf)). The design itself has no direct precedent: **no 2020–2026 neural LM predicts root and pattern as factored outputs and reports Arabic perplexity.** The closest prior work is Matthews et al. 2018, a three-route char/word/morpheme mixture, and they did not test Arabic ([ACL N18-1130](https://aclanthology.org/N18-1130/)). The risks are just as concrete. Explicit "linguistic bias" scored **β = −7.3 (p < 0.001)** in the BabyLM 2024 regression ([2nd BabyLM Findings](https://arxiv.org/html/2412.05149v1)). A 2026 study found tokenizer morphological alignment "not necessary nor sufficient" for productive root-pattern generation ([Morphemes Without Borders](https://arxiv.org/abs/2603.15773)). The plan below is in three tiers. **Tier 1** builds the measurement harness and baselines and upgrades the analyzer cheaply. **Tier 2** tests the core claims: exact route marginalization, factor heads, a transducer for building surface forms, vowel and sound channels. **Tier 3** holds bolder ideas that would be novel if they work, such as hard ʿarūḍ-constrained decoding and an LM that disambiguates its own analyses. Every GPU-hour figure is an order-of-magnitude estimate for one 24 GB consumer card, not a measured number.

## Ranked experiment list at a glance

| # | Experiment | Tier | Est. cost (1 consumer GPU) | Why at this rank |
|---|---|---|---|---|
| 1 | Exact-likelihood BPC harness + leak-free splits | Do first | CPU + < 1 GPU-h | Every later claim depends on it |
| 2 | Matched-compute baseline ladder (char, char-trigram, BPE, Farasa+BPE, SpaceByte-style) | Do first | 10–40 GPU-h | The slot model's only meaningful comparator |
| 3 | Analyzer: CamelMorph candidate union + constrained seq2seq fallback | Do first | 2–6 GPU-h | Only way past the 98% ceiling |
| 4 | Analyzer: CAMeLBERT-CA cross-encoder reranker | Do first | 2–4 GPU-h | Field best practice; aims at the 95 → 98 gap |
| 5 | Constrained zero-shot diacritization probe (DER, case-ending gap) | Do first | < 1 GPU-h per checkpoint | Cheap, sharp test of vowel knowledge |
| 6 | Root-pattern minimal pairs + wug test + MultiBLiMP-arb | Do first | CPU + minutes of inference | Directly tests the "productive morphology" claim |
| 7 | Modern small-LM recipe sweep (Muon, WSD, epochs 4/10/20/40) | Do first | 10–30 GPU-h | Locks in a strong training recipe before ablations |
| 8 | Latent-route marginal training vs rule-based router | Next | 20–60 GPU-h | Tests the MORPH/MEMORY/SOUND design head-on |
| 9 | Factor heads as auxiliary losses on a plain char/BPE LM | Next | 10–30 GPU-h | Cheapest test of "morphology helps the LM" |
| 10 | Hard-attention transducer for interdigitation | Next | 2–8 GPU-h | Makes the MORPH route generate real words |
| 11 | Partial-diacritic dropout + vowel probe | Next | 10–20 GPU-h | One model for both script modes |
| 12 | Phoneme/syllable "sound" stream via open G2P | Next | 10–30 GPU-h | Uses an open niche; enables 15–16 |
| 13 | EM / self-training of the analyzer on unlabeled classical text | Next | 5–15 GPU-h | Rare-lemma coverage without new gold data |
| 14 | Self-ensemble distillation + kNN as the MEMORY route | Next | 10–40 GPU-h | One of BabyLM's most reliable gains |
| 15 | LM-in-the-loop analysis choice (analyzer ↔ LM co-training) | Moonshot | 30–80 GPU-h | Shows whether morphology and LM help each other |
| 16 | Hard ʿarūḍ-constrained decoding via the sound channel | Moonshot | 5–20 GPU-h | No published system does this |
| 17 | Tajweed-tag head + rule-tree minimal pairs + script invariance | Moonshot | 5–15 GPU-h | Turns the tajweed profile into a measurable skill |
| 18 | Analyzer-free slots (SPLINTER-style deletion) | Moonshot | 20–40 GPU-h | Could falsify the need for AlKhalil |
| 19 | Learned routing / root-level multi-token prediction / slot diffusion | Moonshot | 40–120 GPU-h | Bold architectural bets |

## Tier 1: build the ruler, the baselines, and the analyzer ceiling

These experiments are cheap, and each one unlocks interpretation of everything after it. The common thread: arllm needs a scoring rule that is fair across tokenizations and test sets free of leakage before any architectural result means anything.

### 1. Exact-likelihood bits-per-character harness on leak-free splits
**Hypothesis.** Without exact scoring, the slot model gets free bits. It skips paying for spelling, word boundaries and route ambiguity, so it looks better than it is.
**Build.** Score log p(text) = Σ_slots log Σ_{routes, analyses} p(…), plus the end-of-word/space decision. Normalize by the character count of one frozen Arabic normalization: alef/ya/ta-marbuta handling, tatweel removed, diacritics either kept or stripped, applied identically to every system. Report bits per *character*, not per byte, because Arabic letters take 2 UTF-8 bytes and per-byte numbers roughly halve. Any lossy normalization in the MORPH route's realizer must be charged in the score ([SpaceByte](https://arxiv.org/html/2404.14408); [Apples to Apples?](https://arxiv.org/pdf/2608.25089)). Build the splits so that: QAC is held out by *sura*, not verse; Tashkeela training excludes the Fadel test lines; and the 34.6% of Fadel test lines duplicated in the Abbad training split are flagged ([Sadeed](https://arxiv.org/html/2504.21635v2)).
**Measure.** BPC overall and by word-frequency bucket (frequent / rare / OOV), where kNN-LM and word-pooled models report their largest gains ([Learn Your Tokens](https://arxiv.org/abs/2310.11628)). Add the route mix per bucket.
**Cost.** Mostly CPU engineering; under 1 GPU-hour to validate on a toy model.
**Sources.** [SpaceByte](https://arxiv.org/html/2404.14408), [Tokenizer Myths](https://arxiv.org/abs/2611.04215), [Sadeed](https://arxiv.org/html/2504.21635v2).

### 2. Matched-compute baseline ladder
**Hypothesis.** The slot model beats a character LM, char-trigram embeddings, plain BPE and Farasa-segmented BPE at equal training FLOPs and equal data.
**Build.** Five baselines on the same normalized text and FLOP budget:
- a char LM;
- char-trigram input embeddings, which beat word, char, BPE and MADAMIRA inputs on Arabic ([Vania & Lopez](https://ar5iv.labs.arxiv.org/html/1704.08352));
- BPE at 8k/16k/32k (GPT-BERT used 8k for 10M words and 16k for 100M) ([GPT-BERT](https://arxiv.org/html/2410.24159v1));
- Farasa + BPE, which was best or most stable across Arabic tasks ([Alyafeai et al.](https://arxiv.org/abs/2403.11130));
- a SpaceByte-style byte model with word-boundary global blocks ([code](https://github.com/kjslag/spacebyte)).

SpaceByte's controlled study is a ready template. At 10^19 FLOPs, word-boundary patching reached 1.009 BPB on PG-19 against 1.112 for fixed patches and 0.989 for SentencePiece, and every model was trained on a single A100 ([SpaceByte](https://arxiv.org/html/2404.14408)).
**Measure.** BPC (from #1) at 2–3 FLOP budgets with 3 seeds. Effects of about 1 point sit inside the cross-system noise BabyLM observed ([2nd BabyLM Findings](https://arxiv.org/html/2412.05149v1)).
**Cost.** 10–40 GPU-hours for 30–120M-parameter models at the ~100M-word scale (estimate).
**Sources.** As cited above.

### 3. Break the 98% ceiling: candidate union + constrained seq2seq fallback
**Hypothesis.** Most of the 2% of words with no correct AlKhalil candidate can be recovered by a second, license-clean generator or a constrained character model.
**Build.** Two additions:
- Union the AlKhalil candidates with CamelMorph MSA analyses. CamelMorph has over 100K lemmas and about 1.45B analyses, models MSA features of Classical origin, and is MIT (code) / CC BY 4.0 (data) ([CamelMorph](https://aclanthology.org/2024.lrec-main.240); [repo](https://github.com/CAMeL-Lab/camel_morph)).
- Train a small char transformer in the El-Kishky et al. style. Its decoding is restricted to the word's own letters plus weak-letter and hamza restorations (و ي ا ء) ([W19-4610](https://aclanthology.org/W19-4610/)). Pretrain it on synthetic (surface → root, form) pairs from Qutrub conjugations of the Arramooz verb list ([Qutrub](https://github.com/linuxscout/qutrub); [Arramooz](https://github.com/karimamer/arramooz)).

**Measure.** Oracle ceiling before and after the union. How often only one generator holds the gold root. Exact root accuracy on held-out suras, reported separately for unseen lemmas.
**Cost.** 2–6 GPU-hours (estimate); the union is CPU-only.
**Sources.** As cited.

### 4. Cross-encoder reranker on CAMeLBERT-CA
**Hypothesis.** A contextual cross-encoder closes part of the 95 → 98 gap that the logistic regression leaves. On MSA, candidate-reranking BERT taggers remain state of the art: CAMeL Tools reaches 96.3% all-tags accuracy against about 86% for 10-shot GPT-5.2/Gemini 3 ([Adel et al. 2026](https://arxiv.org/html/2603.16718)).
**Build.** Input is the sentence with the target word marked plus a linearized candidate (root | pattern | POS | lemma), trained with listwise softmax over candidates. Feed in the LR features as well, so the reranker cannot do worse than the LR. Prefer the Classical-pretrained checkpoint, because CAMeL-CA scored best on Arabic minimal pairs ([Alrajhi et al.](https://aclanthology.org/2022.wanlp-1.17); [HF](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-ca-pos-msa)). On the lowest-margin ~5%, an optional LLM tie-breaker can *choose among* candidates using k=10 retrieved QAC examples, never generate freely. This is unverified for roots.
**Measure.** Exact root accuracy by sura split, and a reliability diagram of the margin.
**Cost.** 2–4 GPU-hours to fine-tune a BERT-base (estimate).
**Sources.** [Inoue et al. 2022](https://arxiv.org/pdf/2110.06852), [Adel et al. 2026](https://arxiv.org/html/2603.16718).

### 5. Constrained zero-shot diacritization as a standing probe
**Hypothesis.** A model trained on vowelled text "knows" vowels, and the gap between DER with and without case endings measures its syntax (iʿrāb).
**Build.** Feed the model undiacritized Fadel test text (decontaminated, see #1), SadeedDiac-25 and CATT. Decode with base letters copied and only diacritic codepoints insertable. This mirrors lattice-constrained CTC decoding ([arXiv 2607.18946](https://arxiv.org/abs/2607.18946)) and makes Sadeed's "hallucination" rate zero by construction.
**Measure.** The four-way DER/WER table Sadeed uses: with/without case ending, and with/without no-diacritic positions counted. Reference points: specialists sit at **1.1–1.7% DER** on Fadel with case endings (SUKOUN 1.16, Sadeed 1.68) ([Sadeed](https://arxiv.org/html/2504.21635v2)). On SadeedDiac-25, Claude 3.7 Sonnet scores **1.39%** and open 7–13B Arabic LLMs **25–79%** ([Sadeed](https://arxiv.org/html/2504.21635v2)). CATT tools are at [abjadai/catt](https://aclanthology.org/2024.arabicnlp-1.21).
**Cost.** Under 1 GPU-hour per checkpoint; run it at every checkpoint to get learning curves.
**Sources.** As cited.

### 6. Root-pattern minimal pairs and a wug test
**Hypothesis.** The MORPH route gives the model a preference for valid root × pattern combinations, including unseen ones, that a matched BPE model lacks.
**Build.** Generate the pairs with the analyzer plus Qutrub/CamelMorph. Item types:
- valid form vs the same root in a wrong or nonexistent pattern;
- nonce root in a real pattern ("wug");
- agreement violations in SV vs VS order, kept separate because only SV shows plural agreement for human subjects;
- adjective–noun agreement in gender/number/definiteness/case, with gender and number kept separate;
- idafa definiteness;
- broken vs sound plural.

Add MultiBLiMP-arb (~1,215 agreement items) and the Alrajhi et al. pairs if they are downloadable ([MultiBLiMP](https://arxiv.org/html/2504.02768v2); [HF](https://huggingface.co/datasets/jumelet/multiblimp)). YallaMorph (600K+ form-generation items from CamelMorph) is a generation stress test. GPT-5.4 reaches only 51.9/67.0 (diacritized/undiacritized) and ALLaM-7B 4.7/10.7 ([YallaMorph](https://arxiv.org/html/2609.10153)), so even small absolute gains would be notable.
**Measure.** Per-phenomenon accuracy of P(good) > P(bad), mean log-prob margin, and three seeds. Report unseen root × pattern combinations separately. This is the test the alignment-is-not-sufficient result demands ([Morphemes Without Borders](https://arxiv.org/abs/2603.15773)).
**Cost.** CPU to build; minutes of inference.
**Sources.** As cited.

### 7. Lock in a modern small-LM recipe before ablating architecture
**Hypothesis.** A tuned recipe moves BPC more than many architectural tweaks, so architecture ablations run on a weak recipe will mislead.
**Build.** Sweep three things:
- **Optimizer:** well-tuned AdamW vs Muon (hidden matrices only) vs schedule-free AdamW. Matrix optimizers give about **1.3× speedup under 520M parameters** once baselines are properly tuned ([Wen et al.](https://arxiv.org/html/2509.02046v1)). Soap pulls ahead at 8× or more Chinchilla tokens per parameter, which is the multi-epoch regime ([Marin report](https://wandb.ai/marin-community/marin/reports/Fantastic-Optimizers-and-Where-to-Find-Them--VmlldzoxMjgzMzQ2NQ)).
- **Schedule:** WSD with a 20% decay ([IMU-1](https://arxiv.org/pdf/2602.02522)).
- **Epochs:** 4/10/20/40. Up to ~4 epochs is nearly as good as fresh data, and value decays to near zero by ~40 ([Muennighoff et al.](https://arxiv.org/abs/2305.16264)).

Borrow the modded-nanoGPT defaults, each a one-line ablation: RoPE, QK-norm, ReLU², zero-init projections, untied head, logit softcap ([modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)).
**Measure.** BPC and the minimal pairs from #6 at fixed FLOPs. Speedrun gains were measured at about 3 epochs or fewer, so their transfer to many-epoch runs is unverified.
**Cost.** 10–30 GPU-hours at 30M parameters (estimate). Tune with µP on a ~13M proxy that uses the same batch size and step count ([Tensor Programs V](https://arxiv.org/pdf/2203.03466v1.pdf)).
**Sources.** As cited.

## Tier 2: test the slot design's central claims

With Tier 1 in place, these experiments decide whether routing, factors and vowels actually buy bits, and which component buys them.

### 8. Latent-route marginal training vs the rule-based router
**Hypothesis.** Training on the marginal over routes and analyses beats hard rule-based routing, and the learned gate rediscovers MORPH for productive forms, MEMORY for frequent irregulars and SOUND for loanwords and names.
**Build.** A HAT-style skeleton: a char encoder produces one embedding per word, a causal word backbone runs over them, and a per-slot head sits on top. HAT matched BPE at 1B–7B and was much more robust to perturbations ([HAT](https://arxiv.org/html/2501.10322v2)). The head computes p(route|h). MORPH = p(pattern|h)·p(root|h,pattern)·p(affixes|…). MEMORY = adaptive softmax over the top 50–100k surface forms. SOUND = a char decoder ending on an end-of-word token. Train with log Σ over routes and over the analyzer's candidate set, as Matthews et al. did with a hand-written analyzer on Finnish/Turkish/Russian ([N18-1130](https://aclanthology.org/N18-1130/)). Compare against arllm's current deterministic router with supervised factor losses.
**Measure.** BPC by frequency bucket. Agreement between the learned and rule-based routes. Root accuracy implied by the posterior over analyses, which gives unsupervised disambiguation for free ([N18-1130](https://aclanthology.org/N18-1130/)).
**Cost.** 20–60 GPU-hours for a 100–250M model; SpaceByte's 200M+50M models fit one A100 ([SpaceByte](https://arxiv.org/html/2404.14408)) (estimate).
**Sources.** As cited; [Mielke & Eisner](https://arxiv.org/abs/1804.08205) for the speller route.

### 9. Factor heads as auxiliary losses on a plain LM
**Hypothesis.** Predicting the next word's pattern, root and affix bundle from the backbone state lowers char/BPE BPC even when generation stays sub-word. That would isolate "morphological knowledge helps" from "slot generation helps".
**Build.** On baselines #2, add three small heads trained on analyzer silver labels, using soft targets when the analyzer is ambiguous. The heads are cheap: roots number in the low thousands and patterns in the hundreds. This is the multi-token-prediction "extra heads on a shared trunk" pattern ([MTP](https://arxiv.org/abs/2404.19737)).
**Measure.** ΔBPC and Δminimal-pair accuracy with 3 seeds. Frame this as a hypothesis test, because BabyLM found linguistic bias negative on average ([2nd BabyLM Findings](https://arxiv.org/html/2412.05149v1)) and no published small-LM result exists for root/pattern auxiliary losses.
**Cost.** 10–30 GPU-hours (estimate).
**Sources.** As cited.

### 10. Hard-attention transducer for interdigitation
**Hypothesis.** A small neural transducer turns (root, pattern, features) into the correct diacritized surface form more reliably than hand rules. It also rarely produces nonexistent combinations, the property SRE reported alongside +1.15 BLEU ([SRE](https://aclanthology.org/2025.arabicnlp-main.3)).
**Build.** A CLUZH-style hard-attention transducer ([2022.sigmorphon-1.21](https://aclweb.org/anthology/2022.sigmorphon-1.21.pdf)). Train it on QAC gold triples, Qutrub synthetic conjugations and SIGMORPHON Arabic reinflection data. In SIGMORPHON 2016 the best system averaged ~95.6%, and Maltese, with mixed templatic and concatenative morphology, was hardest at ~89% ([Cotterell et al.](https://www.cs.jhu.edu/~jason/papers/cotterell+al.sigmorphon16.pdf)).
**Measure.** Exact match on held-out lemmas, the rate of nonexistent forms, and the BPC change when the MORPH route uses the transducer instead of rules.
**Cost.** 2–8 GPU-hours (estimate).
**Sources.** As cited.

### 11. Partial-diacritic dropout and a vowel-knowledge probe
**Hypothesis.** Randomly dropping 0–100% of diacritics in the input produces one model that serves Imla'i, partially vowelled and fully vowelled modes without losing BPC on any of them. QCRI's 2025 diacritizer preserves user-supplied partial diacritics this way ([EMNLP 2025](https://aclanthology.org/2025.emnlp-main.846)).
**Build.** Dropout schedule on input diacritics, with the target always fully vowelled. Separately, a linear per-character diacritic probe on frozen hidden states of an Imla'i-only model.
**Measure.** BPC per mode; probe DER by layer. Also probe DER for the Imla'i-only model vs the vowelled model, which quantifies how much vowel knowledge is implicit.
**Cost.** 10–20 GPU-hours (estimate).
**Sources.** As cited; I found no prior layer-wise diacritic probing study.

### 12. A real phoneme/syllable sound channel
**Hypothesis.** A parallel phoneme stream lowers BPC on diacritized text and improves DER (#5). Diacritized Arabic maps almost deterministically to phonemes, and syllables are restricted to CV, CVV, CVC, CVVC and CVCC.
**Build.** Generate phonemes with open G2P tools:
- for QAC (Hafs Uthmani): Tilavet (MIT) ([HF](https://huggingface.co/baristiran/tilavet-phonemizer)) or the tajweed- and waqf-aware Quranic Phonemizer ([NeurIPS 2025](https://neurips.cc/virtual/2025/132991));
- for Tashkeela: the Halabi-derived phonetiser ([ara-pronunciation-tool](https://github.com/motazsaad/ara-pronunciation-tool)) or MSA Phonetiser ([AraS2P](https://arxiv.org/abs/2509.23504v1)).

Then compare three vocabularies: grapheme BPE, phoneme BPE and a closed syllable vocabulary. Run a G2P round-trip to measure what the SOUND route loses.
**Measure.** Bits per phoneme across vocabularies, ΔDER, and round-trip loss rate. BabyLM found phoneme tokenizers did not beat BPE on English base tasks ([2nd BabyLM Findings](https://arxiv.org/html/2412.05149v1)), so the hypothesis is genuinely open. I found no recent Arabic phoneme- or syllable-level LM paper.
**Cost.** 10–30 GPU-hours (estimate).
**Sources.** As cited.

### 13. EM / self-training of the analyzer on unlabeled classical text
**Hypothesis.** Iterative pseudo-labelling over AlKhalil lattices, with a type-level "one root per lemma" prior, lifts accuracy on rare lemmas. Unsupervised methods alone reach 87–94% ([Khaliq](https://preview.aclanthology.org/author-url/R13-1045.pdf)), so they serve as a signal source, not a replacement analyzer.
**Build.** E-step: the reranker's posterior over candidates. M-step: retrain on high-margin words plus QAC gold. Add priors p(root|lemma) and p(pattern|POS). Add distant supervision wherever the AlKhalil candidates intersected with Qabas lemma→root entries leave exactly one survivor ([Qabas](https://arxiv.org/html/2406.06598v1)). Measure silver precision against QAC gold first.
**Measure.** Root accuracy on held-out suras by lemma frequency; silver-label precision.
**Cost.** 5–15 GPU-hours (estimate).
**Sources.** As cited.

### 14. Self-ensemble distillation, and kNN as the MEMORY route
**Hypothesis.** BabyLM-style distillation is one of the few reliable gains at 10M–100M words. A kNN datastore can stand in for the MEMORY route at inference without retraining.
**Build.** Distillation: train two same-size teachers, then distill their averaged predictions into a student. BabyLlama-2's 345M student beat its teachers and 100M-word baselines on 9.5M words ([BabyLlama-2](https://arxiv.org/abs/2409.17312)). Self-ensembling avoids the mismatch between an external teacher's tokenizer and arllm's slots. kNN: store (context vector, next word) pairs and interpolate ([kNN-LM](https://arxiv.org/abs/1911.00172)).
**Measure.** Student vs teacher BPC and minimal-pair accuracy. The BPC change in the rare bucket with kNN on and off.
**Cost.** 10–40 GPU-hours (estimate).
**Sources.** As cited; [BabyLlama](https://arxiv.org/abs/2308.02019).

## Tier 3: moonshots that would be novel if they land

These are bold but still falsifiable, and each reuses Tier 1–2 machinery.

### 15. Let the LM choose its own analyses
**Hypothesis.** When the reranker is uncertain, the analysis that minimizes LM loss in context is more often correct. Iterating "LM picks analysis → analyzer retrains → LM retrains" improves both systems.
**Build.** Use the posterior from #8 as a reranker feature, or as a replacement on low-margin words, and loop two or three rounds.
**Measure.** Root accuracy gain on low-margin words; BPC per round.
**Cost.** 30–80 GPU-hours (estimate).
**Sources.** Grounded in [Matthews et al.](https://aclanthology.org/N18-1130/), who got unsupervised disambiguation from route marginals. The co-training loop itself is untested.

### 16. Hard ʿarūḍ-constrained decoding
**Hypothesis.** Masking syllables that break the target tafʿīla template yields near-perfect meter with no meter-labelled fine-tuning. The best label-conditioned system, Shaer, reaches 95.17% base-meter accuracy after QLoRA SFT of a 7B model ([Shaer](https://arxiv.org/abs/2610.09756)). I found no published system that enforces ʿarūḍ as a hard constraint.
**Build.** Pipeline: diacritized text → phonemes (#12) → long/short pattern → an automaton over the 16 buḥūr and their ziḥāfāt. Validate the checker against MetRec (55,440 verses) ([MetRec](https://pmc.ncbi.nlm.nih.gov/articles/PMC7653274)) and the APCD-based classifier (96.38% on 16 meters) ([Yousef et al.](https://arxiv.org/pdf/1905.05700)). Then use it as a beam mask.
**Measure.** Meter accuracy scored by the external classifier, plus fluency (BPC under a held-out model) with the mask on and off. A secondary question: do vowel-aware models fall back on the mask less often?
**Cost.** 5–20 GPU-hours (estimate).
**Sources.** As cited; [Ashaar](https://arxiv.org/abs/2307.06218).

### 17. Make the tajweed profile a measurable skill
**Hypothesis.** A per-character tajweed-tag head trained on rule spans learns the rules productively, not by memorizing Quranic positions.
**Build.** Project the cpfair/quran-tajweed spans (about 20 Hafs rules, CC BY 4.0, codepoint offsets into a 2017 Tanzil Uthmani copy) onto arllm's Uthmani text. Re-align by matching base letters if the copy differs ([cpfair/quran-tajweed](https://github.com/cpfair/quran-tajweed)). Use the rule decision trees to create synthetic minimal pairs, for example changing the letter after a nūn sākinah to flip iẓhār into ikhfāʾ or idghām. Add a script-invariance test: the same verse in Uthmani and Imla'i should yield the same phoneme sequence.
**Measure.** Span-F1 per rule on held-out suras, minimal-pair accuracy on synthetic contexts, and the Uthmani/Imla'i agreement rate.
**Cost.** 5–15 GPU-hours (estimate).
**Sources.** As cited; there are no published expert-gold accuracy figures for automated tajweed annotation.

### 18. Analyzer-free slots: does AlKhalil actually matter?
**Hypothesis.** An unsupervised decomposer gets most of the slot model's gain at zero annotation cost. If so, the analyzer's value is smaller than assumed. If not, that is strong evidence for supervised morphology.
**Build.** SPLINTER-style frequency-driven letter deletion: beam 3, depth 3, down to about 3 root letters, with the deleted letters and positions becoming the "pattern" symbols ([SPLINTER](https://arxiv.org/html/2503.14433v2); [code](https://github.com/MeLeLBGU/Splintering)). Alternatively, the JZR extractor ([Fixing the Infix](https://arxiv.org/abs/1702.02211v2)). Swap it in for the analyzer in #8.
**Measure.** ΔBPC and Δwug accuracy against the analyzer-fed slot model at matched compute, plus the decomposer's root accuracy on QAC.
**Cost.** 20–40 GPU-hours (estimate).
**Sources.** As cited; SPLINTER has no Arabic downstream results yet.

### 19. Bolder architectures: learned routing, root-level lookahead, slot diffusion
**Hypotheses and builds.** Three separate bets:
- **Learned word boundaries.** Replace whitespace slots with learned dynamic chunking. Byte-level H-Net beat compute-matched BPE and gained most where tokenization heuristics are weak ([H-Net](https://arxiv.org/abs/2507.07955)).
- **Root-level lookahead.** Add an MTP-style head predicting the *root of word t+2* to encourage planning. MTP's gains grow with scale, so expect little at about 100M parameters ([MTP](https://arxiv.org/abs/2404.19737)).
- **Slot diffusion.** Train a masked-diffusion objective over slots with frequency-informed masking, which was competitive with hybrid AR-masked baselines in BabyLM 2025 ([Kosmopoulou et al.](https://arxiv.org/abs/2509.05056v1)). Pair it with the GPT-BERT causal + masked hybrid, the BabyLM 2024 winner at 30M/119M parameters ([GPT-BERT](https://arxiv.org/html/2410.24159v1)).

**Measure.** BPC and minimal pairs against the best Tier 2 model.
**Cost.** 40–120 GPU-hours (estimate).
**Sources.** As cited.

## Evaluation methodology and pitfalls

**Score on one normalization, in bits per character, with full marginals.** BPB is not tokenizer-neutral: tokens/byte × bits/token do not cancel, even untrained models favor some tokenizers, and BPB correlates only weakly with downstream performance ([Schaeffer & Koyejo](https://arxiv.org/abs/2611.04215)). Tokenizer choice alone moved WikiText-2 perplexity by up to 21.6% ([weighted perplexity benchmark](https://www.lesswrong.com/posts/csNk8ECk9SiKHkw35/the-weighted-perplexity-benchmark-tokenizer-normalized)). Always pair BPC with at least one behavioral test (#5, #6). Never compare a diacritized-text BPC with an undiacritized one: they are different prediction problems.

**Decontaminate before reporting diacritization.** About **34.6% of the Fadel test set appears verbatim in the Abbad training split**, and corrected test labels shift Sadeed's DER from 1.68 to 1.24 ([Sadeed](https://arxiv.org/html/2504.21635v2)). Report a decontaminated Fadel subset alongside SadeedDiac-25 or CATT, and state the case-ending and no-diacritic conventions. Use multi-reference scoring for legitimately variable positions ([WikiNews-2024](https://aclanthology.org/2025.emnlp-main.846); [proper-noun benchmark](https://arxiv.org/pdf/2505.02656)). One leak to check (my inference, not a sourced finding): Tashkeela's classical books quote the Qurʾān heavily, so QAC test verses can sit inside LM training text and inflate both QAC-side BPC and analyzer context features. Dedupe at the verse level across corpora, and across the Uthmani and Imla'i copies of the same verse.

**Morphological alignment is not evidence of morphological competence.** A tokenizer can align well and still fail to generate, and a poorly aligned one can generate well ([Morphemes Without Borders](https://arxiv.org/abs/2603.15773)). MorphBPE's morphological-consistency F1 of 0.66 vs 0.00 for BPE ([MorphBPE](https://arxiv.org/html/2502.00894v1)) is an intrinsic statistic, not a claim about learning. arllm's productive-morphology claim needs the unseen root × pattern and wug tests (#6), not decomposition statistics.

**Report the analyzer honestly.** Split QAC by sura and report token- and type-level accuracy, with unseen lemmas separated out. Report the oracle ceiling next to the 95.0%, because a reranker gain bounded by 98% is a different story from a gain that moves the ceiling.

**Watch domain and license boundaries.** Only about **1.15% of Tashkeela is MSA** ([Sadeed](https://arxiv.org/html/2504.21635v2)), while YallaMorph, MultiBLiMP-arb (UD-derived) and ArabicMMLU are MSA. Treat them as out-of-domain transfer, not core metrics. QAC is GPL with a research-only, cite-us FAQ; Tashkeela cannot be redistributed; SAMA is LDC-licensed ([QAC FAQ](https://Corpus.Quran.com/faq.jsp); [LDC](https://catalog.ldc.upenn.edu/LDC2010L01)). Keep minimal pairs built from Fadel or QAC internal. Prefer CamelMorph (CC BY 4.0) for anything shipped. The Qabas license is unresolved.

**Respect noise and baseline strength.** BabyLM effects of about 1 point sit within cross-system variance, and top entries often confounded architecture with extra epochs ([2nd BabyLM Findings](https://arxiv.org/html/2412.05149v1)). Weakly tuned AdamW baselines inflate optimizer speedups from about 1.3× to the claimed 2× ([Wen et al.](https://arxiv.org/html/2509.02046v1)). Run 3 seeds, match FLOPs and tuning effort, and compare compute per *word*: one slot per word means fertility 1.0, against about 1.9 tokens per word for Jais ([AceGPT](https://arxiv.org/pdf/2412.12310)), but each slot makes 3–4 factor predictions.

## Conclusion

Nobody has published a neural LM that predicts root and pattern for Arabic as factored outputs, so arllm has open territory. The same gap means no published numbers exist to compare against: the project has to build its own fair comparison or it will not be credible. The highest-leverage single result would be a matched-FLOP, exactly scored BPC win over char-trigram and Farasa+BPE baselines that is concentrated in the rare and unseen buckets, combined with above-baseline accuracy on unseen root × pattern wug items. Together those would separate genuine morphological generalization from memorization, which the alignment literature says tokenizers alone cannot show.

Two components most clearly distinguish arllm from mainstream Arabic LMs: the vowelled, Quranic-heavy data and the sound channel. They are also the cheapest places to claim novelty. Constrained diacritization, hard ʿarūḍ decoding and tajweed minimal pairs each test something that 7–13B Arabic LLMs visibly fail at, and none needs more than a consumer GPU. If the Tier 2 results come back negative, especially if analyzer-free slots (#18) match analyzer-fed ones, that is a publishable falsification. It would push arllm toward "morphology as evaluation and auxiliary signal" rather than "morphology as the token".
