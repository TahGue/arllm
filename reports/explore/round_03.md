# Exploration policy round 3

Replay worlds: slots (23 attempts), slots_e6 (33 attempts). Previous policy: `rpucg:lam=0.1,gamma=0.8`; chosen: `rpucg:lam=0.1,gamma=0.8`.

V is the Dream-RSI replay value: quality–calls hypervolume over ρ ∈ {0, 0.25, 0.5, 0.75, 1} minus λ · rounds per call, averaged over the worlds. Higher is better.

| Policy | V | slots | slots_e6 |
|---|---|---|---|
| `rpucg:lam=0.1,gamma=0.8` | 0.3097 | 0.051 | 0.569 |
| `rpucg` | 0.3033 | 0.051 | 0.556 |
| `greedy` | 0.2999 | 0.041 | 0.558 |
| `rpucg:lam=1,gamma=0.9` | 0.2936 | 0.050 | 0.537 |
| `configs\explore\policies\rpucg_diverse.py` | 0.2568 | 0.053 | 0.460 |
| `breadth` | 0.2484 | 0.040 | 0.457 |
| `dream:beta=0.3` | 0.2103 | -0.012 | 0.433 |
| `dream:beta=0.5` | 0.2075 | -0.021 | 0.436 |
| `dream:beta=1` | 0.1925 | 0.074 | 0.311 |

## Traces of `rpucg:lam=0.1,gamma=0.8`

Per ρ: calls, normalized quality a, rounds, and the batches in order.

### slots

- ρ=0: 4 calls, a=0.15, 3 rounds: [m1_slot, m1_slot] → [r2_twd0_wd0.4, m1_slot] → [r2_twd0_wd0.8, m1_slot]
- ρ=0.25: 5 calls, a=0.15, 4 rounds: [m1_slot, m1_slot] → [r2_twd0_wd0.4, m1_slot] → [r2_twd0_wd0.8, m1_slot] → [m1_slot, r2_twd0_wd1.6]
- ρ=0.5: 11 calls, a=0.16, 8 rounds: [m1_slot, m1_slot] → [r2_twd0_wd0.4, m1_slot] → [r2_twd0_wd0.8, m1_slot] → [m1_slot, r2_twd0_wd1.6] → [r2_wd0.8, m1_slot] → [r4_stab, r2_wd0.8] → [r4_stab, r5_stab_lr3e-3] → [r5_stab_lr3e-3, r2_wd0.8]
- ρ=0.75: 12 calls, a=0.16, 9 rounds: [m1_slot, m1_slot] → [r2_twd0_wd0.4, m1_slot] → [r2_twd0_wd0.8, m1_slot] → [m1_slot, r2_twd0_wd1.6] → [r2_wd0.8, m1_slot] → [r4_stab, r2_wd0.8] → [r4_stab, r5_stab_lr3e-3] → [r5_stab_lr3e-3, r2_wd0.8] → [e3_mean, r2_wd0.8]
- ρ=1: 23 calls, a=1.00, 21 rounds: [m1_slot, m1_slot] → [r2_twd0_wd0.4, m1_slot] → [r2_twd0_wd0.8, m1_slot] → [m1_slot, r2_twd0_wd1.6] → [r2_wd0.8, m1_slot] → [r4_stab, r2_wd0.8] → [r4_stab, r5_stab_lr3e-3] → [r5_stab_lr3e-3, r2_wd0.8] → [e3_mean, r2_wd0.8] → [e3_ngram, r2_wd0.8] → [e4_marginal, r2_wd0.8] → [e5_tf_marginal, e4_marginal] → [m1_slot, r5_lr3e-3] → [m1_slot, r3_wd0.8_do0.1] → [m1_slot, r3_wd0.8_do0.2] → [m1_slot, e1_root] → [e30_best, m1_slot] → [e33_outmlp, e30_best] → [e36_outdrop02, e33_outmlp] → [e38_v2_outdrop02, e36_outdrop02] → [e39_steps7500, e36_outdrop02]

### slots_e6

- ρ=0: 4 calls, a=0.59, 2 rounds: [e6_gru, e6_gru] → [e6_tf_marginal, e6_gru]
- ρ=0.25: 6 calls, a=0.59, 3 rounds: [e6_gru, e6_gru] → [e6_tf_marginal, e6_gru] → [e6_tf_marginal, e7_tf_indep]
- ρ=0.5: 23 calls, a=1.00, 20 rounds: [e6_gru, e6_gru] → [e6_tf_marginal, e6_gru] → [e6_tf_marginal, e7_tf_indep] → [e6_tf_marginal, e8_tf_mix] → [e17_tf_patspell, e11_tf_both] → [e17_tf_patspell, e17_tf_rootfirst] → [e17_tf_patspell, e19_tf_patspell_aux] → [e21_tf_patspell_aux01, e17_tf_patspell] → [e21_tf_patspell_aux03, e17_tf_patspell] → [e24_tf_sufspell_aux03, e21_tf_patspell_aux03] → [e27_tf_rootmlp, e24_tf_sufspell_aux03] → [e28_tf_prefixfirst_mlp, e27_tf_rootmlp] → [e28_tf_prefixfirst, e28_tf_prefixfirst_mlp] → [e31_tf_film, e28_tf_prefixfirst_mlp] → [e31_tf_lowrank, e28_tf_prefixfirst_mlp] → [e32_tf_outfilm, e28_tf_prefixfirst_mlp] → [e32_tf_outmlp, e27_tf_rootsplit] → [e34_tf_outdrop02, e32_tf_outmlp] → [e34_tf_outdrop05, e32_tf_outmlp] → [e28_tf_prefixfirst_mlp, e24_tf_sufspell_aux03]
- ρ=0.75: 24 calls, a=1.00, 21 rounds: [e6_gru, e6_gru] → [e6_tf_marginal, e6_gru] → [e6_tf_marginal, e7_tf_indep] → [e6_tf_marginal, e8_tf_mix] → [e17_tf_patspell, e11_tf_both] → [e17_tf_patspell, e17_tf_rootfirst] → [e17_tf_patspell, e19_tf_patspell_aux] → [e21_tf_patspell_aux01, e17_tf_patspell] → [e21_tf_patspell_aux03, e17_tf_patspell] → [e24_tf_sufspell_aux03, e21_tf_patspell_aux03] → [e27_tf_rootmlp, e24_tf_sufspell_aux03] → [e28_tf_prefixfirst_mlp, e27_tf_rootmlp] → [e28_tf_prefixfirst, e28_tf_prefixfirst_mlp] → [e31_tf_film, e28_tf_prefixfirst_mlp] → [e31_tf_lowrank, e28_tf_prefixfirst_mlp] → [e32_tf_outfilm, e28_tf_prefixfirst_mlp] → [e32_tf_outmlp, e27_tf_rootsplit] → [e34_tf_outdrop02, e32_tf_outmlp] → [e34_tf_outdrop05, e32_tf_outmlp] → [e28_tf_prefixfirst_mlp, e24_tf_sufspell_aux03] → [e6_tf_marginal, e8_tf_mix]
- ρ=1: 25 calls, a=1.00, 22 rounds: [e6_gru, e6_gru] → [e6_tf_marginal, e6_gru] → [e6_tf_marginal, e7_tf_indep] → [e6_tf_marginal, e8_tf_mix] → [e17_tf_patspell, e11_tf_both] → [e17_tf_patspell, e17_tf_rootfirst] → [e17_tf_patspell, e19_tf_patspell_aux] → [e21_tf_patspell_aux01, e17_tf_patspell] → [e21_tf_patspell_aux03, e17_tf_patspell] → [e24_tf_sufspell_aux03, e21_tf_patspell_aux03] → [e27_tf_rootmlp, e24_tf_sufspell_aux03] → [e28_tf_prefixfirst_mlp, e27_tf_rootmlp] → [e28_tf_prefixfirst, e28_tf_prefixfirst_mlp] → [e31_tf_film, e28_tf_prefixfirst_mlp] → [e31_tf_lowrank, e28_tf_prefixfirst_mlp] → [e32_tf_outfilm, e28_tf_prefixfirst_mlp] → [e32_tf_outmlp, e27_tf_rootsplit] → [e34_tf_outdrop02, e32_tf_outmlp] → [e34_tf_outdrop05, e32_tf_outmlp] → [e28_tf_prefixfirst_mlp, e24_tf_sufspell_aux03] → [e6_tf_marginal, e8_tf_mix] → [e12_tf_split, e6_tf_marginal]
