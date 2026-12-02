# Tashkeela model check: root accuracy (tashkeela_roots_300_claude.csv)

Checked 300 words, skipped 0, not done 0. Predictions were shown to the annotator, so errors may be under-counted.

**This is not the human hand check.** The verdicts were given by Claude (an AI model) on 2026-12-02, reading each word in its context. The human sheet `tashkeela_roots_300.csv` is still empty; this file does not close the ADR-001 caveat.

Conventions used: QAC roots (ابن is بني, صلّى is صلو, اسم is سمو, مكان is كون); بنو was also accepted for ابنة. A proper name counts as right if the analyzer gave either no root or the root the name derives from, and wrong only if it gave another root. Particles, pronouns, letter names and foreign words have no root. 20 words were judged wrong: 9 where a first letter that belongs to the root was taken as a prefix or a weak radical was guessed wrong (فسّر, نقل, فرد, وقّاص, صاروا, الناسي, صلّى, الرياء, لديك), 4 cases of بن read as بين, 5 words given no root that have one (نحو, أبواي, مائة, لنبؤات, ما يؤكد written as one token), 1 single letter read as a verb, and 1 Persian page-header word.

| Group | Words | Chooser (accepted analyzer) | CAMeL, `#` resolved | Right root among AlKhalil candidates |
|---|---|---|---|---|
| all | 300 | 93.3% | 88.3% | 97.7% |
| classical | 200 | 94.5% | 89.0% | 99.5% |
| msa | 100 | 91.0% | 87.0% | 94.0% |
| has root | 187 | 90.4% | 84.0% | 96.8% |
| function word | 113 | 98.2% | 95.6% | 99.1% |
| classical / has root | 121 | 91.7% | 84.3% | 100.0% |
| msa / has root | 66 | 87.9% | 83.3% | 90.9% |
