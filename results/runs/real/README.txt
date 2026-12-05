Retargeting on the real-robot model (g1_retarget_real), seed 0, 40k iterations, upper level from 4k.

lafan1_retarget_real_s0  LAFAN1 human -> G1, 49 clips. This run was launched with --wrench_anneal 24000,34000
                         (preset.txt); the reported checkpoint is iteration 24,000, where the wrench gain is
                         still 1.0, so up to there it is the retarget_real preset. Training collapsed after the
                         gain reached zero (see train_log.csv), which is why the preset does not anneal.
dancedb_retarget_real_s0 AMASS DanceDB, 149 clips (3.3 h), the retarget_real preset as is; metrics at 24k and 40k
                         (reported: 40k). The motions themselves are not distributed (AMASS license).

metrics_*.json: tools/retarget_metrics.py (errors vs the nominal targets g(0) and vs g(p), residual wrench,
failed clips).
