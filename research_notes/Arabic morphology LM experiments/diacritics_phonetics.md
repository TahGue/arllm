# Arabic diacritization, phonetics, tajweed and prosody for language modeling (2019–2026)

Scope: techniques and datasets an experimental Arabic LM (trained on diacritized Tashkeela and the Quranic Arabic Corpus, with a "sound" fallback channel, separate Uthmani/Imla'i script modes and a tajweed profile) could use. Research budget was limited (~18 tool calls), so some paper tables could not be opened; those are listed under Gaps.

## Q1. State of the art in Arabic diacritization; numbers on the Tashkeela/Fadel test set; usable as an auxiliary task or as an evaluation?

### Takeaway
On the Fadel split of Tashkeela, the best systems now reach about 1.1–1.7% DER and 3–4.5% WER with case endings, and about 0.8–1.0% DER without case endings (SUKOUN, PTCAD, Sadeed). The benchmark is close to saturated and leaky: about 34.6% of the Fadel test set appears identically in the Abbad training split. Harder, newer benchmarks (SadeedDiac-25, CATT, WikiNews-2024) separate models better. On SadeedDiac-25, Claude 3.7 Sonnet scores 1.39% DER, while open 7–13B Arabic LLMs score 25–79% DER, so diacritization is a sharp, cheap probe of whether a generative LM "knows" vowels.

### Cited Findings
**Fadel benchmark (the standard Tashkeela split)**
- Fadel et al. 2019 ("Arabic Text Diacritization Using Deep Neural Networks", ICCAIS 2019) released a cleaned Tashkeela benchmark: 50,000 train / 2,500 validation / 2,500 test lines, with helper scripts and a comparison of existing systems (Ali-Soft, Farasa, Harakat, MADAMIRA, Mishkal, Shakkala, Tashkeela-Model). The repo is MIT-licensed, but no separate dataset license is stated. — [AliOsm/arabic-text-diacritization](https://github.com/AliOsm/arabic-text-diacritization)
- Fadel test-set results from Sadeed Table 6. Columns are DER/WER (%), "including no-diacritic", with case ending / without case ending. Column order was inferred from the flattened HTML. — [Sadeed, arXiv 2504.21635v2](https://arxiv.org/html/2504.21635v2)
  - D3: 1.83/5.34 with case; 1.48/3.11 without
  - Fadel (the 2019 benchmark authors' model): 1.78/5.38; 1.39/3.04
  - PTCAD: 1.1/4.19 with case (no other columns reported)
  - SUKOUN: 1.16/3.34; 0.96/1.96
  - Sadeed, on the original Fadel test set: 1.68/4.49; 0.79/1.83
  - Sadeed, on a corrected Fadel test set: 1.24/2.94; 0.76/1.74
- The D3 / "Deep Diacritization" work (BKHMSI) reports 5.34% WER, which it describes as a 30.56% relative error reduction over the previous SOTA. Code is at github.com/BKHMSI/deep-diacritization. — [Search summary of BKHMSI/deep-diacritization](https://github.com/BKHMSI/deep-diacritization)
- PTCAD (2024) treats diacritization as token classification on top of a pretrained model. It reports a 20% relative WER reduction over prior benchmarks, a 46% relative DER reduction on Fadel, and says it outperforms GPT-4. — [arXiv 2401.04848](https://arxiv.org/pdf/2401.04848)
- ByT5 (byte-level) fine-tuning reached SOTA on diacritization with no feature engineering. — [arXiv 2303.14588](https://arxiv.org/pdf/2303.14588)

**Problems with Tashkeela and Fadel, as documented by the Sadeed authors** — [Sadeed](https://arxiv.org/html/2504.21635v2)
- Text quality and diacritization are inconsistent.
- Iltiqāʾ as-sākinayn (meeting of two sukūns) is handled inconsistently.
- Some stop words are incompletely diacritized.
- The Abbad version truncates sentences.
- About 34.6% of the Fadel test set appears identically in the Abbad training set.
- Only about 1.15% of the corpus is MSA; the rest is Classical Arabic.

**Sadeed (Misraj, 2025)**
- Decoder-only model fine-tuned from Kuwain 1.5B on a cleaned Tashkeela.
- Releases:
  - Cleaned training data: [Misraj/Sadeed_Tashkeela](https://huggingface.co/datasets/Misraj/Sadeed_Tashkeela)
  - New benchmark: [Misraj/SadeedDiac-25](https://huggingface.co/datasets/Misraj/SadeedDiac-25)
  - Code: [misraj-ai/Sadeed](https://github.com/misraj-ai/Sadeed)
  - Source: [arXiv 2504.21635](https://arxiv.org/abs/2504.21635)
- SadeedDiac-25 results (Table 8). Columns are DER/WER (%) with case ending; DER/WER without case ending; "hallucination" rate. — [Sadeed](https://arxiv.org/html/2504.21635v2)
  - Claude-3.7-Sonnet: 1.39/4.67; 0.77/2.31; hallucination 0.82
  - Gemini-Flash-2.0: 3.19/7.99; 2.38/5.50
  - GPT-4: 3.86/5.27 with case
  - Sadeed: 7.29/13.74; 5.26/9.92; hallucination 7.19
  - Aya-23-8B: 25.6/47.5
  - ALLaM-7B-Instruct: 50.4/70.3
  - Yehia-7B: 50.9/70.2
  - Jais-13B: 78.7/99.8
  - Gemma-2-9B: 78.9/99.8
  - SILMA-9B: 78.7/99.7
- The paper states no dataset licenses. The only license shown is CC BY-NC-SA 4.0 on the arXiv page itself. — [Sadeed](https://arxiv.org/html/2504.21635v2)

**CATT (ArabicNLP 2024, Alasmary, Zaafarani, Ghannam)**
- Character-level encoder-only and encoder-decoder transformers, initialized from a pretrained character-based BERT and then boosted with Noisy-Student self-training.
- Beats GPT-4-turbo on the CATT benchmark by 9.36% relative DER.
- Code: github.com/abjadai/catt; pip package `catt-tashkeel`; the benchmark is open-sourced. — [ACL Anthology 2024.arabicnlp-1.21](https://aclanthology.org/2024.arabicnlp-1.21); [PyPI catt-tashkeel](https://pypi.org/project/catt-tashkeel/)
- A third-party leaderboard lists CATT-ED at 8.62% and CATT-EO at 8.76% DER on the CATT dataset, marked "unverified". — [sotaverified](https://sotaverified.org/papers/catt-character-based-arabic-tashkeel)
- On WikiNews, CATT scores DER 5.96 / WER 20.06 with case endings and 3.63 / 11.31 without (reported in the Sadeed paper). — [Sadeed](https://arxiv.org/html/2504.21635v2)

**Mohamed & Mubarak, EMNLP 2025 ("Advancing Arabic Diacritization: Improved Datasets, Benchmarking, and SOTA Models", QCRI)**
- Refines a large diacritized corpus, introduces WikiNews-2024 (a multi-reference update of WikiNews-2014), and reports a BiLSTM model with SOTA on WikiNews.
- The model can preserve user-specified (partial) diacritics.
- Shows that data augmentation helps in low-resource settings. — [ACL Anthology 2025.emnlp-main.846](https://aclanthology.org/2025.emnlp-main.846); [HBKU record](https://elmi.hbku.edu.qa/en/publications/advancing-arabic-diacritization-improved-datasets-benchmarking-an/)

**Other systems**
- Tashkeel-v3 (Hugging Face model card, self-reported): 2.85% DER / 7.91% WER on SadeedDiac-25 and 6.37% DER / 17.39% WER on the CATT benchmark. — [HF ahmedsamirtarjama/Tashkeel-v3](https://huggingface.co/ahmedsamirtarjama/Tashkeel-v3)
- Constrained CTC decoding (Marew, Keleg, Aldarmaki; Interspeech 2026) does non-autoregressive diacritization of speech transcripts. Decoding is restricted to a character-level lattice of valid diacritized forms of the undiacritized input. It reports significant DER reductions on ArVoice and ClArTTS, but the abstract gives no numbers. — [arXiv 2607.18946](https://arxiv.org/abs/2607.18946)

### Inferences
**Comparability of numbers**
- Numbers are comparable only within the same split and the same conventions (case ending on/off, "no-diacritic" positions counted or not).
- For the project's own reporting, use the Fadel split with the four-way DER/WER table as Sadeed does, and also report on SadeedDiac-25 or CATT, because of the Fadel/Abbad leakage.
- Make sure the project's Tashkeela training split excludes the Fadel test lines.

**Experiment 1A: diacritization as a zero-shot evaluation**
- Feed the generative LM undiacritized text from the Fadel test set (and SadeedDiac-25).
- Generate the diacritized form under a hard constraint: the base letters must be copied and only diacritic codepoints may be inserted between them. This mirrors the lattice idea in arXiv 2607.18946 and makes Sadeed's "hallucination" metric zero by construction.
- Report DER/WER with and without case endings. Reference points: about 1–1.7% DER for specialist models, versus 25–79% DER for unconstrained open 7–13B LLMs.

**Experiment 1B: diacritization as an auxiliary task**
- Train on a pair format: [undiacritized] <sep> [diacritized] (or the reverse), or add a per-character diacritic-classification head (the PTCAD/CATT style) to the LM trunk.
- Compare perplexity on held-out diacritized text with and without the auxiliary head.

**Experiment 1C: case-ending (iʿrāb) accuracy as a syntax probe**
- The gap between DER with and without case endings measures syntactic knowledge, because case endings depend on syntax.
- Track it separately during training.

**Partial-diacritic conditioning**
- Following the EMNLP 2025 model that preserves user-specified diacritics, randomly drop 0–100% of diacritics in the input during training.
- This gives one model that handles both the Imla'i (undiacritized) and fully vowelled modes.

### Gaps
- I could not extract the EMNLP 2025 (Mohamed & Mubarak) result tables or the QCRI repo URL. The PDF could not be text-extracted in this environment.
- I did not retrieve original-paper numbers for CBHG (Madhfar & Qamar 2020), Shakkala, Shakkelha, or ByT5 on Fadel. Sadeed's tables do not include them.
- The Tashkeela license is not stated on the Fadel repo, Sadeed paper or HF cards. This needs checking on the original SourceForge release (Zerrouki & Balla 2017). In any case, the project cannot redistribute the text.
- The license of the Misraj/Sadeed_Tashkeela and SadeedDiac-25 HF datasets is unverified.

## Q2. Grapheme-to-phoneme for Arabic, transcription schemes, and phoneme- or syllable-level LMs

### Takeaway
Fully diacritized Arabic maps almost deterministically to phonemes, and several open rule-based G2P tools now exist:
- For the Qurʾān (Hafs), these tools are tajweed- and waqf-aware: Quranic Phonemizer (NeurIPS 2025 workshop), quran-phonemizer (MIT) and Tilavet (MIT).
- For MSA, the tools are MSA Phonetiser (used in Iqra'Eval 2025) and the Halabi-derived ara-pronunciation-tool.

I found no recent primary paper on phoneme- or syllable-level Arabic LMs within budget. This is open ground for the project's "sound" channel.

### Cited Findings
**Quranic G2P tools**
- Quranic Phonemizer (Hetchy): G2P for the Qurʾān with tajweed and waqf (pause) effects. It currently supports Hafs only. Code is at github.com/Hetchy/Quranic-Phonemizer, with a web UI at quranicphonemizer.com, and it is on PyPI. — [NeurIPS 2025 page](https://neurips.cc/virtual/2025/132991); [PyPI quranic-phonemizer](https://pypi.org/project/quranic-phonemizer/)
- quran-phonemizer (RazwanSiktany): MIT-licensed, tajweed-aware phonemization for Quranic Arabic. — [PyPI quran-phonemizer](https://pypi.org/project/quran-phonemizer/)
- Tilavet Phonemizer v0.2.0: rule-based and deterministic. It converts fully vowelled Uthmani text (Hafs ʿan ʿĀṣim) to phoneme sequences and is MIT-licensed. — [HF baristiran/tilavet-phonemizer](https://huggingface.co/baristiran/tilavet-phonemizer)

**MSA and general G2P tools**
- ara-pronunciation-tool: Python 3 port of Nawar Halabi's Arabic-Phonetiser. It converts diacritized text to phonemes and builds pronunciation dictionaries. — [motazsaad/ara-pronunciation-tool](https://github.com/motazsaad/ara-pronunciation-tool)
- MSA Phonetiser (github.com/Iqra-Eval/MSA_phonetiser): used in the Iqra'Eval 2025 shared task to make phoneme labels from MSA text. AraS2P (Wav2Vec2-BERT, ranked first on the shared task) pretrained on speech-phoneme pairs produced with it. — [AraS2P arXiv 2509.23504](https://arxiv.org/abs/2509.23504v1); [ArabicNLP 2025 shared task paper](https://preview.aclanthology.org/ingest-emnlp/2025.arabicnlp-sharedtasks.65.pdf)
- arbtok: Arabic-to-IPA conversion covering MSA, Classical and 30+ varieties. Its maintainers say the gold IPA set was LLM-generated and has not been validated by a native speaker. — [PyPI arbtok](https://pypi.org/project/arbtok/)

### Inferences
**Experiment 2A: "sound" channel**
- Run Tilavet or Quranic Phonemizer on the Quranic Arabic Corpus and Halabi/MSA Phonetiser on Tashkeela.
- Train a parallel phoneme-token stream, or interleave it as [script] / [phonemes] segments.
- Measure whether joint training lowers diacritized-text perplexity or DER (Experiment 1A) compared with a text-only model.

**Experiment 2B: syllable tokenizer**
- Diacritized Arabic syllables are restricted to CV, CVV, CVC, CVVC and CVCC.
- A deterministic syllabifier over phonemes gives a small, closed vocabulary.
- Compare BPE on graphemes, BPE on phonemes, and a syllable vocabulary on bits-per-phoneme.
- This also yields the long/short syllable sequence that ʿarūḍ needs (see Q3).

**Consistency check**
- A G2P round-trip (diacritized text to phonemes and back) shows how much information the sound channel loses.
- Waqf and tajweed rules are the deliberate non-invertible parts.

### Gaps
- I did not find recent primary sources (2019–2026) on Arabic LMs trained over phonemes or syllables. This should be searched further (e.g., "phoneme language model Arabic", textless and speech-LM work such as Arabic GSLM).
- I did not confirm the phoneme inventories of each tool, or whether they use Buckwalter, IPA or a custom scheme.
- The MSA Phonetiser license was not verified.

## Q3. Computational tajweed, Quran recitation datasets, and computational ʿarūḍ (meter) detection and generation

### Takeaway
Tajweed on the text side is effectively solved by rule-based annotation. cpfair/quran-tajweed (CC BY 4.0) gives character-offset spans for about 20 Hafs rules over the Tanzil Uthmani text, which makes it directly usable as tajweed-profile labels. Audio datasets are small (QDAT has 1,505 clips and 3 rules).

For meter, character-level RNNs reach about 96% accuracy over 16 meters, and the datasets are MetRec (55.4K verses) and APCD (about 1.5M verses). The 2025–26 generators (Shaer, Fanar-2-Diwan, instruction-tuned ALLaM/Qwen) condition on meter labels and score with external meter classifiers. Shaer reaches 95.17% base-meter accuracy. I found no system that enforces ʿarūḍ as a hard decoding constraint.

### Cited Findings
**Text-side tajweed resources**
- cpfair/quran-tajweed (riwāyat Hafs):
  - Rules: ghunnah; idghām (with and without ghunnah, mutajānisayn, mutaqāribayn, shafawī); ikhfāʾ and ikhfāʾ shafawī; iqlāb; madd (2; ʿāriḍ/līn 2/4/6; muttaṣil 4/5; munfaṣil 4/5; lāzim 6); qalqalah; hamzat al-waṣl; lām shamsiyyah; silent letters.
  - Format: `tajweed.hafs.uthmani-pause-sajdah.json`, with {surah, ayah, annotations: [{rule, start, end}]} in Unicode codepoint offsets into a specific Tanzil Uthmani copy (ca. 6 Apr 2017). The rule decision trees are also provided.
  - License: CC BY 4.0; the Tanzil text is under Tanzil's terms.
  - No accuracy metrics are given, the repo is not maintained, and the author points to the Quran.com API instead. — [cpfair/quran-tajweed](https://github.com/cpfair/quran-tajweed)
- tarekeldeeb/quran-tajweed-embedded embeds rule markers inside the Tanzil Uthmani text. — [GitHub](https://github.com/tarekeldeeb/quran-tajweed-embedded)
- An OWL Tajweed ontology with SWRL rules generated an annotated dataset of the whole Qurʾān. — [Semantic Web Journal](https://www.semantic-web-journal.net/node/2768)

**Audio datasets and recitation data**
- QDAT: 1,505 recitations of al-Māʾidah 5:109, labeled for madd, ghunnah and ikhfāʾ. About 81% of clips are "correct", so the classes are imbalanced. — [arXiv 2503.23470](https://arxiv.org/html/2503.23470v3); [Smartajweed arXiv 2101.04200](https://arxiv.org/pdf/2101.04200)
- QURAN-MD (MBZUAI): multimodal verse text, translation, transliteration and multi-reciter audio. — [arXiv 2601.17880](https://arxiv.org/pdf/2601.17880)
- QUL (Tarteel's Quranic Universal Library):
  - Offers recitation audio with segment timings, among other resources. — [qul.tarteel.ai/docs/datasets](https://qul.tarteel.ai/docs/datasets)
  - The code is listed as MIT (per a third-party index); the data license is not stated. — [ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2FTarteelAI%2Fquranic-universal-library)
- Word-level timing:
  - cpfair/quran-align provides word-by-word timing files for many reciters. — [cpfair/quran-align](https://github.com/cpfair/quran-align)
  - quranlab/quran-audio has CC BY 4.0 timing and no audio, with about 1% forced-alignment artifacts. — [HF quranlab/quran-audio](https://huggingface.co/datasets/quranlab/quran-audio)
- EveryAyah licensing:
  - everyayah.com publishes no site-wide license. — [HF quranlab/quran-audio card](https://huggingface.co/datasets/quranlab/quran-audio)
  - Tarteel's HF dataset is at [tarteel-ai/everyayah](https://huggingface.co/datasets/tarteel-ai/everyayah).

**Meter (ʿarūḍ) classification**
- MetRec: 55,440 verses in 14 meters, scraped from Aldiwan; the first public meter dataset. Al-Shaibani et al. 2020 used a GRU on it. — [MetRec, PMC7653274](https://pmc.ncbi.nlm.nih.gov/articles/PMC7653274)
- APCD has about 1.5M verses; APCD2 adds a prose class. Yousef et al. 2019 were the first to use deep learning across all 16 meters, reporting 96.38% accuracy for Arabic (82.31% for English). — [arXiv 1905.05700](https://arxiv.org/pdf/1905.05700); [Frontiers AI 2025](https://frontiersin.org/articles/10.3389/frai.2025.1523336/full)
- Mutawa & Alrumaih 2025 compared LSTM, GRU and Bi-LSTM with diacritics kept and character-level encoding; Bi-LSTM was best. — [Frontiers AI 2025](https://frontiersin.org/articles/10.3389/frai.2025.1523336/full)

**Meter-aware poetry generation**
- Ashaar (ARBML, 2023): meter, theme and era classification, poetry diacritization, ʿarūḍ-style extraction, and a character-level GPT for conditional generation. It ships four datasets; code is at github.com/ARBML/Ashaar. — [arXiv 2307.06218](https://arxiv.org/abs/2307.06218)
- Shaer (2026):
  - Method: QLoRA SFT of Yehia-7B, conditioned on a semantic description, a meter subform and a hemistich count, using a corpus of 116,032 poems derived from Ashaar.
  - Results: base-meter accuracy 95.17%, meter-subform accuracy 91.75%, exact hemistich count 83.40%. These are +68.68, +57.77 and +38.93 points over the base model. None of 3,481 generations copied training poems. Meter is scored with the Abandah et al. 2022 classifier.
  - Code: github.com/AhmaddAbbass/Shaer; models and data at huggingface.co/Shaer-AI (license unverified). — [arXiv 2610.09756](https://arxiv.org/abs/2610.09756)
- Fanar-2-Diwan (QCRI): built on aragpt2-mega and fine-tuned on 118K classical poems with meter, rhyme, topic and era metadata. It builds diacritization into generation and is Apache 2.0. — [HF QCRI/Fanar-2-Diwan](https://huggingface.co/QCRI/Fanar-2-Diwan/blob/main/README.md)
- Instruction-guided Arabic poetry (Sadallah et al., ACL 2026 Findings): 54 subtasks, including meter-constrained generation and meter identification, in MSA and four dialects. Fine-tuning ALLaM-7B and Qwen3-8B improved meter-controlled generation. — [arXiv 2604.27766](https://arxiv.org/pdf/2604.27766)
- Elkaref et al. (WANLP 2022) tested GPT-J and BERT-based models on learning meter and rhyme. — [ACL 2022.wanlp-1.6](https://aclanthology.org/2022.wanlp-1.6)

### Inferences
**Experiment 3A: tajweed profile as auxiliary labels**
- Project the cpfair spans onto the project's Uthmani tokenization. This requires the exact Tanzil 2017 copy, or a re-alignment by base-letter matching.
- Train a per-character tajweed-tag head, or emit tajweed tags in the sound channel.
- Evaluate span-F1 per rule against the cpfair annotations.
- The rule trees can also act as a deterministic oracle for synthetic minimal pairs: change a nūn sākinah's following letter and check whether the predicted rule changes from iẓhār to ikhfāʾ or idghām.

**Experiment 3B: ʿarūḍ via the sound channel**
- Map diacritized text to phonemes and syllables, then to a long/short (– / u) pattern, then match it to the 16 buḥūr with their ziḥāfāt by regex or automaton.
- This gives a rule-based meter checker, independent of the Shaer and Abandah classifiers, usable both as an evaluator and as a constrained-decoding mask (reject tokens whose syllable weight breaks the target taf'īla template).
- This would be novel relative to the label-conditioned approaches found.
- Validate the checker against MetRec labels before use.

**Experiment 3C: meter as an LM evaluation**
- Generate N verses prompted with a meter name.
- Report the meter-accuracy (per the Shaer metric) of a model trained with and without the diacritics/sound channel.
- Hypothesis: models that see vowels do better on meter.

### Gaps
- I did not find Tanzil's or QUL's own data license text within budget. Tanzil terms are usually "verbatim, with attribution, no modification", but this needs checking at tanzil.net/docs.
- The Quranic Arabic Corpus license was not checked.
- I found no paper reporting automated tajweed annotation accuracy against expert gold labels.
- The MetRec and APCD licenses were not verified.
- No hard-constraint ʿarūḍ decoding system was found. This may exist in older rule-based work (pre-2019) that I did not search.

## Q4. Evaluating whether a model "knows" vowels: diacritic probes and minimal pairs

### Takeaway
I found no dedicated minimal-pair benchmark for diacritic knowledge in Arabic LLMs. The closest instruments are the zero-shot LLM diacritization tables:
- SadeedDiac-25 shows a split between strong proprietary models (about 1.4–3.9% DER) and open Arabic 7–13B models (25–79% DER, with high hallucination rates).
- Proper-noun diacritization adds an orthogonal axis.
- Speech-side mispronunciation benchmarks build minimal pairs by confusion-pair substitution, a recipe that can be ported to text.

### Cited Findings
- On SadeedDiac-25, zero-shot LLM DER ranges from 1.39% (Claude 3.7 Sonnet) to about 79% (Jais-13B, Gemma-2-9B, SILMA-9B). A "hallucination" metric counts base-letter changes. — [Sadeed](https://arxiv.org/html/2504.21635v2)
- A proper-noun diacritization benchmark for Arabic Wikipedia argues that metrics must account for legitimate vowelization variation. — [arXiv 2505.02656](https://arxiv.org/pdf/2505.02656)
- WikiNews-2024 uses multi-reference evaluation, so that alternative valid diacritizations are not penalized. — [ACL 2025.emnlp-main.846](https://aclanthology.org/2025.emnlp-main.846)
- A Qurʾānic mispronunciation benchmark creates errors by randomly selecting four characters and/or diacritics and substituting them from predefined confusion pairs. — [search summary of eprints.whiterose 2506.07722](https://eprints.whiterose.ac.uk/id/eprint/234050/1/2506.07722v2.pdf)
- Diacritized ASR comparison: Arabic-adapted wav2vec 2.0 gets much lower diacritic error rates than Whisper. — [ACL 2026.abjadnlp-1.43](https://aclanthology.org/2026.abjadnlp-1.43.pdf)

### Inferences
**Experiment 4A: diacritic minimal pairs (BLiMP-style)**
- Build pairs differing in one diacritic, then check P(correct) > P(incorrect) under the LM. Example pair types:
  - case ending after a preposition (فِي البَيْتِ vs *فِي البَيْتُ);
  - active vs passive voice (كَتَبَ / كُتِبَ) disambiguated by context;
  - shadda presence (عَلِمَ vs عَلَّمَ) with a context-licensed reading;
  - Quranic tajweed-driven forms.
- Generate pairs automatically from Fadel test lines with confusion-pair substitution (fatḥa↔ḍamma↔kasra; tanwīn vs none; shadda±; sukūn±).
- Stratify results by word-internal vs case-ending positions.
- Report accuracy per category.

**Experiment 4B: linear probe**
- Freeze the LM trained on undiacritized (Imla'i) input.
- Train a linear per-character diacritic classifier on the hidden states and report probe DER by layer.
- Compare with the same probe on a model trained with diacritics. This measures implicit vowel knowledge.

**Experiment 4C: script-mode invariance**
- Give the same verse in Uthmani and Imla'i scripts.
- Check that the LM's predicted phoneme sequence (via the sound channel) is identical.
- Report the agreement rate.

**Evaluation details**
- Use multi-reference scoring, or report case-ending-excluded DER, for proper nouns and for legitimately variable positions.

### Gaps
- No primary source was found for an Arabic diacritic minimal-pair LLM benchmark or for layer-wise diacritic probing studies. A targeted search (e.g., "probing Arabic BERT diacritics", "ALUE diacritization probe") is recommended.
- The details of the whiterose 2506.07722 benchmark came only from a search snippet and were not verified in the full text.
