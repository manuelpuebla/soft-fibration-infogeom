#### Resultados por arquitectura (media ± desvío entre semillas; sintéticas: exactitud; LM: loss de validación)

| arch | mqar | selcopy | parity | lmS | lmL |
|---|---|---|---|---|---|
| mamba | 0.334 ± 0.020 | 0.173 ± 0.125 | 0.776 ± 0.041 | 2.9823 ± 0.0157 | 2.8623 ± 0.0180 |
| hyena | 0.388 ± 0.006 | 0.578 ± 0.010 | 0.781 ± 0.028 | 2.9903 ± 0.0024 | 2.8713 ± 0.0032 |
| gdn | 0.879 ± 0.207 | 0.851 ± 0.197 | 0.971 ± 0.015 | 3.0477 ± 0.0086 | 2.9473 ± 0.0067 |
| attn | 0.438 ± 0.389 | 0.924 ± 0.021 | 0.653 ± 0.057 | 3.0615 ± 0.0100 | 3.0020 ± 0.0085 |
| gla | 0.372 ± 0.002 | 0.383 ± 0.036 | 0.687 ± 0.060 | 3.1400 ± 0.0033 | 3.0462 ± 0.0037 |
| retnet | 0.746 ± 0.052 | 0.801 ± 0.034 | 0.820 ± 0.081 | 3.2437 ± 0.0022 | 3.1416 ± 0.0024 |
| deltanet | 1.000 ± 0.000 | 0.956 ± 0.038 | 0.967 ± 0.011 | 3.2353 ± 0.0253 | 3.1889 ± 0.0063 |
| linattn | 0.214 ± 0.005 | 0.361 ± 0.002 | 0.562 ± 0.006 | 3.4995 ± 0.0018 | 3.4042 ± 0.0106 |

#### Rangos (1 = mejor; @mid = al 50 % del entrenamiento; syn_mean = promedio de z por tarea)

| arch | mqar | selcopy | parity | syn_mean | lmS@mid | lmS | lmL@mid | lmL |
|---|---|---|---|---|---|---|---|---|
| mamba | 7 | 8 | 5 | 7 | 2 | 1 | 2 | 1 |
| hyena | 5 | 5 | 4 | 5 | 1 | 2 | 1 | 2 |
| gdn | 2 | 3 | 1 | 2 | 3 | 3 | 3 | 3 |
| attn | 4 | 2 | 7 | 4 | 4 | 4 | 4 | 4 |
| gla | 6 | 6 | 6 | 6 | 5 | 5 | 5 | 5 |
| retnet | 3 | 4 | 3 | 3 | 6 | 7 | 6 | 6 |
| deltanet | 1 | 1 | 2 | 1 | 7 | 6 | 7 | 7 |
| linattn | 8 | 7 | 8 | 8 | 8 | 8 | 8 | 8 |

#### Señal contra ruido por condición

| cond | n_seed | mean_raw | sd_seed | sd_between_arch_means | var_ratio_arch_over_seed | ICC | test_retest_rho | frac_pairs_resolved_2se | median_adjacent_gap_over_sd | p |
|---|---|---|---|---|---|---|---|---|---|---|
| lmL | 2 | 3.06 | 0.00882 | 0.182 | 426 | 0.998 | 0.976 | 0.964 | 6.19 | 7.5e-11 |
| lmL@mid | 2 | 3.39 | 0.00488 | 0.174 | 1.27e+03 | 0.999 | 0.976 | 0.964 | 14.3 | 9.6e-13 |
| lmS | 2 | 3.15 | 0.0116 | 0.173 | 221 | 0.995 | 0.952 | 0.893 | 4.93 | 1e-09 |
| lmS@mid | 2 | 3.45 | 0.00737 | 0.155 | 442 | 0.998 | 0.952 | 0.893 | 9.3 | 6.5e-11 |
| mqar | 3 | 0.546 | 0.157 | 0.288 | 3.01 | 0.751 | 0.77 | 0.536 | 0.766 | 7.9e-05 |
| mqar@mid | 3 | 0.409 | 0.115 | 0.324 | 7.6 | 0.884 | 0.889 | 0.607 | 1.3 | 2.5e-07 |
| parity | 3 | 0.777 | 0.045 | 0.144 | 9.88 | 0.908 | 0.865 | 0.821 | 0.86 | 4.1e-08 |
| parity@mid | 3 | 0.698 | 0.0343 | 0.125 | 13 | 0.928 | 0.913 | 0.75 | 0.394 | 5.8e-09 |
| selcopy | 3 | 0.628 | 0.0857 | 0.297 | 11.6 | 0.921 | 0.881 | 0.786 | 0.86 | 1.3e-08 |
| selcopy@mid | 3 | 0.499 | 0.0882 | 0.22 | 5.88 | 0.855 | 0.786 | 0.679 | 0.532 | 1.4e-06 |
| syn_mean | 3 | 2.78e-17 | 0.26 | 0.863 | 10.7 | 0.914 | 0.889 | 0.857 | 1.56 | 2.4e-08 |

#### Concordancia proxy → objetivo (rho de Spearman [IC 95 % bootstrap sobre arquitecturas] [IC 95 % bootstrap sobre semillas])

| proxy | target | rho [IC arq] [IC sem] | kendall | pair_acc | pares ok/inv (de 28) | inv. entre resueltos | top2_in_keep4 | top3_in_keep4 | proxy_top | target_top |
|---|---|---|---|---|---|---|---|---|---|---|
| mqar | lmS | -0.05 [-0.92, 0.75] [-0.14, 0.10] | -0.0714 | 0.464 | 13/15 | 14/25 | 0 | 0.333 | deltanet | mamba |
| selcopy | lmS | -0.17 [-0.92, 0.78] [-0.33, 0.00] | -0.143 | 0.429 | 12/16 | 14/25 | 0 | 0.333 | deltanet | mamba |
| parity | lmS | 0.21 [-0.65, 0.85] [0.10, 0.50] | 0.143 | 0.571 | 16/12 | 11/25 | 0.5 | 0.667 | gdn | mamba |
| syn_mean | lmS | -0.05 [-0.92, 0.76] [-0.10, 0.12] | -0.0714 | 0.464 | 13/15 | 14/25 | 0 | 0.333 | deltanet | mamba |
| mqar | lmL | -0.10 [-0.97, 0.75] [-0.17, 0.05] | -0.143 | 0.429 | 12/16 | 15/27 | 0 | 0.333 | deltanet | mamba |
| selcopy | lmL | -0.24 [-1.00, 0.73] [-0.31, -0.05] | -0.214 | 0.393 | 11/17 | 16/27 | 0 | 0.333 | deltanet | mamba |
| parity | lmL | 0.19 [-0.80, 0.85] [0.10, 0.43] | 0.0714 | 0.536 | 15/13 | 12/27 | 0.5 | 0.667 | gdn | mamba |
| syn_mean | lmL | -0.10 [-0.97, 0.75] [-0.10, 0.10] | -0.143 | 0.429 | 12/16 | 15/27 | 0 | 0.333 | deltanet | mamba |
| lmS | lmL | 0.98 [0.73, 1.00] [0.95, 1.00] | 0.929 | 0.964 | 27/1 | 1/27 | 1 | 1 | mamba | mamba |
| lmS@mid | lmS | 0.95 [0.62, 1.00] [0.93, 1.00] | 0.857 | 0.929 | 26/2 | 0/25 | 1 | 1 | hyena | mamba |
| lmL@mid | lmL | 0.98 [0.80, 1.00] [0.98, 1.00] | 0.929 | 0.964 | 27/1 | 0/27 | 1 | 1 | hyena | mamba |
| lmS@mid | lmL | 0.98 [0.73, 1.00] [0.93, 1.00] | 0.929 | 0.964 | 27/1 | 0/27 | 1 | 1 | hyena | mamba |
| mqar@mid | mqar | 0.95 [0.62, 1.00] [0.76, 0.98] | 0.857 | 0.929 | 26/2 | 0/15 | 1 | 1 | deltanet | deltanet |
| selcopy@mid | selcopy | 0.95 [0.62, 1.00] [0.78, 1.00] | 0.857 | 0.929 | 26/2 | 0/22 | 1 | 1 | attn | deltanet |
| parity@mid | parity | 0.93 [0.42, 1.00] [0.88, 1.00] | 0.857 | 0.929 | 26/2 | 0/23 | 1 | 0.667 | gdn | gdn |

#### Barrido de LR (tamaño S, semilla 0; loss de validación)

| arch | lr=0.002 | lr=0.004 | lr=0.008 | lr=0.016 | best_lr | regret_shared | best_is_interior |
|---|---|---|---|---|---|---|---|
| attn | 3.05 | 2.94 | 2.89 | 3.04 | 8e-03 | 0.16 | 1 |
| gdn | 3.04 | 2.89 | 2.84 | nan | 8e-03 | 0.204 | 0 |
| mamba | 2.97 | 2.83 | nan | nan | 4e-03 | 0.139 | 0 |

#### Ranking a tamaño S (semilla 0) con LR común frente a LR propio para las 3 barridas (pares invertidos: 2 de 28)

| arch | loss_lr_comun | loss_lr_propio | rango_comun | rango_propio |
|---|---|---|---|---|
| mamba | 2.9712 | 2.8327 | 1 | 1 |
| hyena | 2.9886 | 2.9886 | 2 | 4 |
| gdn | 3.0416 | 2.8372 | 3 | 2 |
| attn | 3.0545 | 2.8948 | 4 | 3 |
| gla | 3.1377 | 3.1377 | 5 | 5 |
| deltanet | 3.2174 | 3.2174 | 6 | 6 |
| retnet | 3.2422 | 3.2422 | 7 | 7 |
| linattn | 3.5008 | 3.5008 | 8 | 8 |

#### Semillas por brazo para resolver una brecha a 2 SE con el ruido medido (n = ⌈2(2σ/brecha)²⌉)

| cond | sd_seed | sd_seed_rel | gap_rel | gap_nats | seeds_per_arm_2se |
|---|---|---|---|---|---|
| lmS | 0.0116 | 0.0037 | 0.003 | 0.00945 | 13 |
| lmS | 0.0116 | 0.0037 | 0.005 | 0.0158 | 5 |
| lmS | 0.0116 | 0.0037 | 0.010 | 0.0315 | 2 |
| lmS | 0.0116 | 0.0037 | 0.020 | 0.063 | 1 |
| lmL | 0.00882 | 0.0029 | 0.003 | 0.00917 | 8 |
| lmL | 0.00882 | 0.0029 | 0.005 | 0.0153 | 3 |
| lmL | 0.00882 | 0.0029 | 0.010 | 0.0306 | 1 |
| lmL | 0.00882 | 0.0029 | 0.020 | 0.0612 | 1 |
