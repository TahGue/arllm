# Morphology-aware tokenization and factored root+pattern LMs for Arabic / Semitic languages

Context: an experimental from-scratch Arabic LM in which each word is a slot of (root + pattern/template + affixes), with a character/sound fallback for words that do not decompose and a whole-word memory for frequent words. These notes cover techniques that design could implement, the results reported for each, and how each maps onto the design.

## Q1. What work exists on root-and-pattern (templatic) and morpheme-aware tokenization for Arabic, Hebrew, Amharic and Maltese, and what were the measured gains?

### Takeaway
Three recent lines of work bear directly on this design:
- **MorphBPE** (2025, ACL Findings 2026). It constrains BPE merges to morpheme boundaries and is deployed as Fanar's tokenizer.
- **SPLINTER** (2025). It linearises root versus template letters before BPE. Code: github.com/MeLeLBGU/Splintering.
- **Semitic Root Encoding** (ArabicNLP 2025). It produces sequences of root + template-stem + BPE tokens.

The gains are real but modest: about +1.15 BLEU (SRE), +1.5 QA F1 for Hebrew (SPLINTER), and lower LM loss with faster convergence (MorphBPE). A 2026 evaluation warns that tokenizer morphological alignment is "not necessary nor sufficient" for an LLM to generate root-pattern forms productively.

### Cited Findings
**MorphBPE (Asgari, El Kheir, Sadraei Javaheri, Nazari)**
- MorphBPE changes only tokenizer training: BPE merges may not cross morpheme boundaries. Inference is unchanged, so it stays compatible with existing LLM pipelines. — [arXiv 2502.00894](https://arxiv.org/abs/2502.00894v1); [ACL Findings 2026](https://preview.aclanthology.org/ingest-acl/2026.findings-acl.2068/)
- The Arabic morpheme-boundary supervision came from:
  - the Arabic Treebank (ATB), the Dialectal Segmentation Dataset and Quranic morphology data;
  - plus 1M high-confidence Farasa segmentations of frequent surface forms;
  - with gold data split 80/10/10. — [arXiv HTML 2502.00894](https://arxiv.org/html/2502.00894v1)
- The authors trained 300M- and 1B-parameter decoders on about 6B and 20B tokens, following Chinchilla-style scaling. — [arXiv HTML 2502.00894](https://arxiv.org/html/2502.00894v1)
- Arabic Morphological Consistency F1 at 96K vocabulary: BPE 0.00, MorphBPE 0.66 (precision 0.89, recall 0.53). — [arXiv HTML 2502.00894](https://arxiv.org/html/2502.00894v1)
- Cross-entropy loss is lower in all languages, and the reduction is larger in morphologically richer ones. The paper shows this in a figure; no Arabic loss values are given in the text. — [arXiv HTML 2502.00894](https://arxiv.org/html/2502.00894v1)
- The abstract reports "significant improvements" on Belebele for Arabic and Russian. The authors propose two intrinsic metrics: Morphological Consistency F1 and Morphological Edit Distance. — [arXiv 2502.00894](https://arxiv.org/abs/2502.00894v1)
- MorphBPE is Fanar's tokenizer. Fanar reports it reaches the highest morphological alignment among the tokenizers it compares, while keeping fertility reasonable. — [Fanar, arXiv 2501.13944](https://arxiv.org/pdf/2501.13944)
- The preprint notes a provisional US patent application. I could not confirm that the code has been released. — [arXiv 2502.00894](https://arxiv.org/abs/2502.00894v1)

**SPLINTER (Gazit, Shmidman, Shmidman, Pinter, 2025)**
- SPLINTER is a pre-tokenization step that runs before BPE or UnigramLM. It works in three stages:
  - It builds a unigram word dictionary from words with frequency of at least 10.
  - It scores every single-letter deletion (letter + position) by the corpus frequency of the word that results, and ranks the deletions.
  - At inference it repeatedly deletes the best-ranked letter, using a search of beam 3 and depth 3, until about 3 root letters remain.
  — [arXiv HTML 2503.14433v2](https://arxiv.org/html/2503.14433v2)
- Each deletion becomes a composite symbol such as `0:l` or `3:w`, with negative indices used for suffix-side positions. This gives 252 symbols for Hebrew, 400 for Arabic and 460 for Malay. The symbols are mapped to CJK characters because SentencePiece rejected Unicode Private Use Area codepoints. — [arXiv HTML 2503.14433v2](https://arxiv.org/html/2503.14433v2)
- Hebrew intrinsic metrics (BPE, 128K vocabulary), vanilla vs SPLINTER:
  - cognitive plausibility 0.157 vs 0.179;
  - Rényi efficiency 0.524 vs 0.527;
  - tokens per word 1.146 vs 1.165.
  — [arXiv HTML 2503.14433v2](https://arxiv.org/html/2503.14433v2)
- Arabic intrinsic metrics (Wikipedia, 128K vocabulary): Rényi efficiency 0.427 vs 0.430, tokens per word 1.134 vs 1.158. At a 2K vocabulary, SPLINTER uses more tokens per word: 2.276 vs 2.117. — [arXiv HTML 2503.14433v2](https://arxiv.org/html/2503.14433v2)
- Hebrew BERT-base, DictaBERT vs SPLINTER:
  - QA F1 72.9 vs 74.4, and QA EM 63.6 vs 65.4;
  - LAS 89.0 for both;
  - segmentation accuracy 99.1 vs 99.3 (more than 20% fewer errors).
  — [arXiv HTML 2503.14433v2](https://arxiv.org/html/2503.14433v2)
- SPLINTER has no Arabic downstream results; the authors list this as future work. Code is at https://github.com/MeLeLBGU/Splintering. — [arXiv HTML 2503.14433v2](https://arxiv.org/html/2503.14433v2)

**Semitic Root Encoding (SRE; Hatch & Richardson, ArabicNLP 2025)**
- SRE represents both concatenative and non-concatenative structure as sequences of root, template-stem and BPE tokens. In NMT it averages +1.15 BLEU over the baseline. The authors say it rarely generates root+template combinations that do not occur in the language. It is compared against non-linguistic root/template tokenization and stem-based tokenization. — [ACL Anthology 2025.arabicnlp-main.3](https://aclanthology.org/2025.arabicnlp-main.3)
- The landing page does not name the root extractor and links no code. — [ACL Anthology 2025.arabicnlp-main.3](https://aclanthology.org/2025.arabicnlp-main.3)

**Morphemes Without Borders (Alakeel et al., LREC 2026; arXiv 2603.15773)**
- The study evaluates seven Arabic-centric and multilingual LLMs, each with its own tokenizer. It measures two things:
  - how well each tokenizer aligns with gold morphological segmentation;
  - how well each LLM generates productive root-pattern forms, on a new test set.
  — [arXiv 2603.15773](https://arxiv.org/abs/2603.15773)
- Headline finding: "tokenizer morphological alignment is not necessary nor sufficient for morphological generation". Poorly aligned tokenizers can still perform competitively, and morphology-based tokenizers can fail to generalise. — [arXiv 2603.15773](https://arxiv.org/abs/2603.15773); [LREC 2026](https://aclanthology.org/2026.lrec-1.923/)
- The paper notes that MorphBPE is the only morphology-aware tokenizer it found integrated into a production model (Fanar). — [arXiv 2603.15773](https://arxiv.org/pdf/2603.15773)

**Hebrew baselines**
- DictaBERT uses standard WordPiece. Prefix segmentation, morphological tagging and lemmatization are handled by fine-tuned heads (DictaBERT-seg, -morph, -joint), not by the tokenizer. — [DictaBERT, arXiv 2308.16687](https://arxiv.org/abs/2308.16687v2); [dictabert-joint](https://huggingface.co/dicta-il/dictabert-joint)

### Inferences
- **Root-template split.** SPLINTER's frequency-driven deletion is directly implementable, unsupervised, and has open code. It could be the decomposer that produces (root, template-symbol sequence) for each word slot. The template-symbol sequence can serve as the "pattern" factor. Words that never reduce to 3 letters (loanwords, names) naturally fall back to the character path.
- **Affix layer.** MorphBPE-style boundary-constrained merges suit the affix layer (proclitics, enclitics, inflectional suffixes) rather than the root-pattern split, because Arabic segmentation data such as ATB and Farasa marks concatenative boundaries.
- **Evaluation risk.** The LREC 2026 result suggests that tokenizer alignment metrics alone will not show whether the model learned productive morphology. The project should build a held-out test of unseen root × pattern combinations, as SRE and the LREC 2026 paper do.

### Gaps
- I could not extract per-tokenizer alignment numbers or per-model generation accuracies from Morphemes Without Borders: the PDF was not machine-readable here and the HTML version returned 404.
- I found no numeric MorphBPE Arabic loss or Belebele values in the text.
- I did not find the root extractor SRE uses, or its code.
- I found no Amharic- or Maltese-specific tokenizer studies in this pass. Amharic appears only in the 2017 unsupervised root work below, and Maltese only in SIGMORPHON.

## Q2. Factored language models (Kirchhoff & Bilmes) and neural equivalents that predict root, pattern and features

### Takeaway
The classic FLM represents each word as a bundle of factors (word, stem/root, pattern, morphological class, clusters) and uses generalized parallel backoff (GPB). It was first validated on CallHome Arabic. I found no recent neural LM that predicts root and pattern jointly or hierarchically and reports Arabic perplexity. The closest neural evidence comes from comparisons of character-level and morphology-aware word representations.

### Cited Findings
- **FLM with GPB (Bilmes & Kirchhoff, NAACL 2003):**
  - Each word is a bundle of features: morphological classes, stems, and data-driven clusters.
  - GPB lets the model back off along multiple factor paths in parallel.
  - It was implemented as extensions to SRILM during the JHU 2002 workshop.
  - On CallHome Arabic and WSJ, FLM+GPB bigrams reached significantly lower perplexity, sometimes below highly optimised baseline trigrams.
  — [ACL Anthology N03-2002](https://aclanthology.org/N03-2002/)
- Follow-up morphology-based LMs for conversational Arabic (Vergyri, Kirchhoff et al.) reported perplexity and WER reductions. — [SRI PDF](https://sri.com/wp-content/uploads/2021/12/morphology-based_language_modeling_for.pdf); [JHU 2002 workshop report](https://www.clsp.jhu.edu/wp-content/uploads/2015/10/NovelSpeech-Final-Report.pdf)
- **Vania & Lopez 2017 (bi-LSTM LMs, 10 languages including Arabic and Hebrew).** Test perplexity:

  | Model | Arabic | Hebrew |
  |---|---|---|
  | Word | 48.20 | 38.23 |
  | Character | 42.02 | 31.63 |
  | Char-trigram | **39.87** | **30.40** |
  | BPE | 42.79 | 32.91 |
  | Automatic MADAMIRA analysis | 42.85 | not reported |

  — [arXiv 1704.08352](https://ar5iv.labs.arxiv.org/html/1704.08352)
- Vania & Lopez attribute the char-trigram win to trigrams capturing triliteral roots. They note that unvocalised text weakens non-concatenative effects. They also found that no character model matched an oracle with gold morphological analyses. — [arXiv 1704.08352](https://ar5iv.labs.arxiv.org/html/1704.08352)
- Character-aware neural LMs (Kim et al.) were evaluated on Arabic among other languages, but their root-pattern behaviour was not studied. — [arXiv 1508.06615](https://arxiv.org/pdf/1508.06615)
- Morphological word embeddings for Arabic NMT consistently outperformed standard word embeddings on word similarity. — [ACL Anthology W18-1201](https://aclanthology.org/W18-1201.pdf)

### Inferences
- **FLM to neural slot model.** GPB is a natural template for combining the design's three streams. Predict p(word | context) as a mixture or backoff over three paths: (a) the whole-word memory for frequent words; (b) factored p(root) · p(pattern | root, context) · p(affixes | …); (c) a character/sound fallback. A learned gate replaces GPB's hand-designed backoff graph.
- **Implied upper bound.** The oracle-morphology gap in Vania & Lopez implies that factored prediction with good (gold-quality) analyses has headroom over character models. Noisy automatic analysis (MADAMIRA) did not beat char-trigrams, so analyzer quality matters.
- **Cheap baseline.** Char-trigram embeddings are a strong, cheap baseline that the root+pattern model must beat. They are also a plausible choice for the character fallback.

### Gaps
- I did not retrieve exact FLM perplexity numbers for CallHome Arabic (they are in the N03-2002 PDF and the workshop report).
- I found no 2020–2026 neural LM that predicts root and pattern hierarchically and reports Arabic perplexity. This looks like an open niche, or I missed it.

## Q3. Non-concatenative morphology in neural models: interdigitation, templatic inflection (SIGMORPHON), transducers, unsupervised root/pattern discovery

### Takeaway
SIGMORPHON shows that neural seq2seq and hard-attention transducers handle templatic inflection well. Maltese, though, was the hardest language in 2016, at about 89% against a 95.6% average. One 2016 system modelled templates explicitly. For unsupervised root/pattern discovery, "Fixing the Infix" (2017, JZR root extractor) is the main embedding-based method. Older maximum-entropy work reports root extraction accuracies of 87–94%.

### Cited Findings
- **SIGMORPHON 2016:**
  - The best system averaged about 95.6% exact match.
  - Maltese, a surprise language, was the weakest at about 89%; Hungarian was the strongest at about 99.3%.
  - The best neural approach beat the best non-neural one by about 13.8 points on average.
  — [Cotterell et al. 2016](https://www.cs.jhu.edu/~jason/papers/cotterell+al.sigmorphon16.pdf)
- The BIU-MIT 2016 system explicitly modelled templatic (root-and-pattern) morphology within an RNN and placed 2nd or 3rd across subtasks. — [Belinkov et al. / BIU](https://sls.csail.mit.edu/archives/root/publications/2016/Belinkov_ACL_2016.pdf); [BIU record](https://cris.biu.ac.il/en/publications/improving-sequence-to-sequence-learning-for-morphological-inflect/)
- The neural hard-attention transducer (CLUZH, SIGMORPHON 2022) is strong on large-training-set inflection. — [2022.sigmorphon-1.21](https://aclweb.org/anthology/2022.sigmorphon-1.21.pdf)
- **"Fixing the Infix" (Sakakini, Bhat & Viswanath 2017):**
  - Unsupervised and language-agnostic; it uses word embeddings to learn root-and-pattern rules.
  - Native speakers validated the rules for Arabic, Hebrew and Amharic.
  - It yields the JZR unsupervised root extractor, compared against ISRI.
  — [arXiv 1702.02211](https://arxiv.org/abs/1702.02211v2)
- Khaliq (2013) used maximum entropy to build Arabic root-and-pattern lexicons, reporting 87.2% extraction accuracy and over 94% root identification after iterative refinement. — [R13-1045](https://preview.aclanthology.org/author-url/R13-1045.pdf); [I13-1137](https://preview.aclanthology.org/fix_video/I13-1137.pdf)
- Earlier root learning: supervised learning of Semitic roots (Daya et al.). — [Haifa roots project](https://cl.haifa.ac.il/projects/roots/index.shtml)

### Inferences
- **Generating surface forms.** A hard-attention transducer trained on (root, pattern, features) → surface form is a proven component for turning the design's factored prediction back into text, i.e. interdigitation. SIGMORPHON Arabic and Maltese data can supply training pairs.
- **Root extraction without supervision.** JZR or SPLINTER-style deletion gives an unsupervised root extractor when a gold analyzer is unavailable. Fixing the Infix already covers Amharic.
- **Maltese.** Its lower SIGMORPHON scores suggest that templatic morphology mixed with loanword (concatenative) morphology is the hard case. That supports the design's character fallback for non-decomposable words.

### Gaps
- I did not retrieve per-language Arabic scores for SIGMORPHON 2019–2023.
- I found no fully neural unsupervised root/pattern learner from 2020–2026 in this pass.

## Q4. Arabic tokenizer comparisons, 2022–2026 (Jais, AraBERT, CAMeLBERT; fertility and morphological alignment)

### Takeaway
- **Production models use plain BPE or WordPiece.** Arabic-trained vocabularies cut fertility to about 1.9 tokens per word (Jais), against about 5.4 for LLaMA2.
- **Fanar is the one exception:** it uses MorphBPE.
- **Farasa pre-segmentation followed by BPE** is repeatedly the best or most stable choice in encoder-level studies.
- **Vocabulary size** has limited effect when model size is fixed.

### Cited Findings
- AraBERT segments with Farasa (prefixes, stem, suffixes) before subword tokenization, mainly to avoid redundant tokens for the article "Al-". Some versions segment and others do not; AraBERTv0.2 has no segmentation and a vocabulary of about 64K. — [AraBERT, arXiv 2003.00104](https://arxiv.org/pdf/2003.00104)
- **Alyafeai et al. 2024 (arXiv 2403.11130):**
  - Compares four tokenizers on news classification, hate speech, sentiment and NLI.
  - BPE + Farasa outperforms the other strategies on multiple tasks and is computationally stable.
  - Sentiment is the exception, hurt by dialect segmentation issues.
  - Vocabulary size had limited impact at fixed model size.
  — [arXiv 2403.11130](https://arxiv.org/abs/2403.11130)
- An earlier study (2021) introduced stochastic, disjoint-letter and morphological tokenizers for Arabic and evaluated six tokenizers across three tasks. — [arXiv 2106.07540](https://arxiv.org/pdf/2106.07540.pdf)
- **Fertility on a 39M-word test set:**
  - Jais: 1.926 tokens per word, with 38.95% of words kept unbroken;
  - Bloomz: 2.067;
  - LLaMA2: 5.384.
  — [AceGPT progressive vocabulary expansion, arXiv 2412.12310](https://arxiv.org/pdf/2412.12310)
- jais-13b has a vocabulary of 84,992, trained from scratch on Arabic data, and gives the highest Arabic compression among the models compared. — [Arabic Stable LM, arXiv 2412.04277](https://arxiv.org/pdf/2412.04277)
- Jais 2 reportedly uses a 150,272-token BPE vocabulary. The arXiv ID looks unusual, so verify this. — [Jais 2, arXiv 2608.13580](https://arxiv.org/pdf/2608.13580)
- AraToken (2025) studies normalisation pipelines and language extension for the Qwen3 tokenizer. I did not retrieve its numbers. — [arXiv 2512.18399](https://arxiv.org/pdf/2512.18399)
- CAMeLBERT-Mix was trained on a 17.3B-token mixed MSA, dialect and Classical Arabic corpus. I found no vocabulary-size or fertility figure for it. — [Post-hoc analysis of Arabic transformers, arXiv 2210.09990](https://arxiv.org/pdf/2210.09990)

### Inferences
- **Fertility budget.** About 1.9 tokens per word (Jais) is the bar the slot design must match or beat. One slot per word is fertility 1.0 by construction, but each slot carries 3–4 factor predictions, so compute per word, not per token, should be compared.
- **Fair comparison.** Comparisons should report bits per character or per word, not per-token perplexity, because tokenizations differ. Farasa+BPE at matched parameters is the strongest simple baseline for the affix layer.

### Gaps
- I did not obtain per-task numbers or vocabulary sizes from arXiv 2403.11130 (abstract only).
- I did not get CAMeLBERT's tokenizer details.
- I found no published head-to-head of Jais, AraBERT, CAMeLBERT and Fanar on a single morphological-alignment metric, apart from the Morphemes Without Borders study, whose tables I could not extract.
