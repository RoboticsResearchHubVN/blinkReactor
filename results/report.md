## Final checkpoint (40k iterations; mean ± sd over seeds)

| method | seeds | return vs g(p) | failed clips | train h | it/s | pos err vs g(0) (cm) | rot err vs g(0) (deg) | root drift vs g(0) (cm) | wrench (% weight) | steps with wrench > 10 % | foot slip (cm/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ReActor (paper recipe) | 3 | 0.675 ± 0.051 | 0.0 ± 0.0 | 3.02 ± 0.26 | 3.68 ± 0.30 | 11.65 ± 0.34 | 12.0 ± 2.2 | 40.0 ± 1.1 | 1.27 ± 1.25 | 0.03 ± 0.02 | 23.4 ± 29.7 |
| ReActor + EMA | 3 | 0.811 ± 0.011 | 0.0 ± 0.0 | 2.98 ± 0.20 | 3.71 ± 0.24 | 11.36 ± 0.14 | 9.8 ± 0.2 | 29.7 ± 1.0 | 0.39 ± 0.06 | 0.01 ± 0.00 | 6.1 ± 0.1 |
| ReActor + EMA + proximal anchor (default, `retarget_ema_prox`) | 3 | 0.775 ± 0.044 | 0.0 ± 0.0 | 3.00 ± 0.22 | 3.70 ± 0.26 | 10.93 ± 0.23 | 8.7 ± 0.4 | 32.5 ± 5.1 | 0.42 ± 0.09 | 0.01 ± 0.00 | 6.5 ± 0.4 |
| ReActor + EMA + orientation-only anchor | 3 | 0.747 ± 0.078 | 0.0 ± 0.0 | 3.01 ± 0.25 | 3.68 ± 0.29 | 11.13 ± 0.17 | 9.0 ± 1.0 | 34.6 ± 6.2 | 0.44 ± 0.14 | 0.01 ± 0.00 | 6.3 ± 0.1 |
| InstantTrack v1.4 loop (`blinkreactor_it`) | 3 | 0.797 ± 0.009 | 0.0 ± 0.0 | 2.82 ± 0.26 | 3.94 ± 0.33 | 11.19 ± 0.12 | 9.8 ± 0.1 | 33.8 ± 1.1 | 0.43 ± 0.02 | 0.01 ± 0.00 | 6.3 ± 0.1 |

The errors vs g(0) compare every run with the same SPARK-calibrated human motion; the return is measured against each run's own targets g(p), which the upper level moves, so it is not comparable between methods. Seeds 1 and 2 ran on a second RTX 5090 that is ~13-16 % faster in it/s; quality is compared at a fixed iteration count, so wall-clock columns are per machine (see Run hygiene).

## Equal training time (mean over seeds: return vs g(p) / failed clips; wall-clock on each run's own GPU)

| method | 1 h | 2 h | 3 h |
|---|---|---|---|
| ReActor (paper recipe) | -6.164 / 7.7 | -1.343 / 0.0 | 0.538 / 0.0 |
| ReActor + EMA | 0.122 / 0.0 | 0.521 / 0.0 | 0.733 / 0.0 |
| ReActor + EMA + proximal anchor (default, `retarget_ema_prox`) | -0.026 / 2.3 | 0.509 / 0.0 | 0.716 / 0.0 |
| ReActor + EMA + orientation-only anchor | -0.121 / 0.3 | 0.509 / 0.0 | 0.798 / 0.0 |
| InstantTrack v1.4 loop (`blinkreactor_it`) | -0.819 / 1.3 | 0.157 / 0.0 | 0.758 / 0.0 |

## Ablation ladder (each row adds one change to the row above)

| configuration | seeds | final return | best return | failed (final) | train h | it/s | online policy unstable (2nd half) | pos err vs g(0) (cm) | wrench (% weight) |
|---|---|---|---|---|---|---|---|---|---|
| ReActor recipe on SuperMimic (`retarget`) | 3 | 0.675 ± 0.051 | 0.675 ± 0.051 | 0.0 ± 0.0 | 3.02 ± 0.26 | 3.68 ± 0.30 | 66% ± 57% | 11.65 ± 0.34 | 1.27 ± 1.25 |
| + InstantTrack systems flags: CUDA graphs, overlapped streams, batched goals (`blinkreactor`) | 1 | 0.745 | 0.745 | 0.0 | 2.68 | 4.11 | 99% | 11.48 | 0.49 |
| + EMA policy 0.995 (`blinkreactor_ema`) | 1 | 0.770 | 0.797 | 0.0 | 2.70 | 4.09 | 97% | 11.74 | 0.48 |
| + Muon (`blinkreactor_muon`) | 1 | 0.797 | 0.808 | 0.0 | 3.02 | 3.66 | 0% | 11.03 | 0.38 |
| + failure-focused resets, evaluation probes = full v1.4 (`blinkreactor_it`) | 3 | 0.797 ± 0.009 | 0.799 ± 0.005 | 0.0 ± 0.0 | 2.82 ± 0.26 | 3.94 ± 0.33 | 34% ± 58% | 11.19 ± 0.12 | 0.43 ± 0.02 |
| for comparison: EMA alone on the ReActor recipe (`retarget_ema`) | 3 | 0.811 ± 0.011 | 0.811 ± 0.011 | 0.0 ± 0.0 | 2.98 ± 0.20 | 3.71 ± 0.24 | 33% ± 58% | 11.36 ± 0.14 | 0.39 ± 0.06 |

## Upper-level study (robot-to-robot LAFAN1: the ideal offsets are p = 0)

| upper level | seeds | final return | failed | mean ‖p_pos‖ (m) | mean ‖p_ori‖ (rad) | pos err vs g(0) (cm) | rot err vs g(0) (deg) | root drift vs g(0) (cm) | wrench (% weight) |
|---|---|---|---|---|---|---|---|---|---|
| default (bounds only, as ReActor) | 3 | 0.806 ± 0.041 | 0.0 ± 0.0 | 0.020 ± 0.002 | 0.088 ± 0.003 | 4.40 ± 0.33 | 9.2 ± 0.3 | 31.1 ± 4.4 | 0.41 ± 0.14 |
| + proximal anchor `--ul_prox 1` | 3 | 0.828 ± 0.015 | 0.0 ± 0.0 | 0.006 ± 0.001 | 0.021 ± 0.002 | 3.71 ± 0.12 | 7.4 ± 0.1 | 29.0 ± 2.0 | 0.36 ± 0.07 |
| no orientation offsets `--ul_delta_ori 0` | 1 | 0.788 | 0.0 | 0.016 | 0.000 | 3.62 | 7.0 | 33.5 | 0.45 |

## Run hygiene

| run set | GPUs | training log rows below 93 % of the median it/s |
|---|---|---|
| `retarget` | NVIDIA GeForce RTX 5090, RTX 5090 (not logged) | 0.7% / 0.0% / 0.0% |
| `blinkreactor` | RTX 5090 (not logged) | 0.0% |
| `blinkreactor_ema` | NVIDIA GeForce RTX 5090 | 0.0% |
| `blinkreactor_muon` | NVIDIA GeForce RTX 5090 | 0.0% |
| `blinkreactor_it` | NVIDIA GeForce RTX 5090, RTX 5090 (not logged) | 0.0% / 0.0% / 0.0% |
| `retarget_ema` | NVIDIA GeForce RTX 5090 | 0.0% / 0.0% / 0.0% |
| `retarget_ema_prox` | NVIDIA GeForce RTX 5090 | 0.4% / 0.0% / 0.0% |
| `retarget_ema_proxori` | NVIDIA GeForce RTX 5090 | 0.3% / 0.0% / 0.0% |
| `r2r_default` | NVIDIA GeForce RTX 5090 | 0.0% / 0.3% / 0.0% |
| `r2r_prox1` | NVIDIA GeForce RTX 5090 | 0.0% / 1.7% / 0.0% |
| `r2r_noori` | NVIDIA GeForce RTX 5090 | 0.0% |
