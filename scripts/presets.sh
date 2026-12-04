# Training presets (flags of `python -m blinkreactor.train`). With no flags, train.py is the SuperMimic baseline; every
# change is a flag, so all presets share the simulator, the MDP and the evaluator.

# Flags shared by the retargeting presets: ReActor-style retargeting of the human skeleton onto the G1
# (blinkreactor.retarget), supermimic_vibed's world model and training configuration, 96k iterations, and upper-level
# steps on the target offsets p from 10% of training (as in ReActor), one every 10 iterations.
_RT="--robot g1_retarget --no_sync --fused_adam --fused_rot --compile_more --iterations 96000 --lr_decay_iters 96000 --ckpt_every 2000 --ckpt_minutes 10 --ul_start 9600 --ul_every 10"

# InstantTrack v1.4 systems flags: CUDA graphs for the updates and the collection step (episode ends included),
# static-shape compilation, collection / world-model / critic updates overlapped with the policy update on side CUDA
# streams, batched goal encoding, checkpoints written off the training clock. They change the wall-clock time, not the
# objective; the overlapped updates read networks one update round older. --bin_fix (bin returns averaged over the
# episodes that ended in a step, as supermimic_vibed's update_bin_returns) is required by the in-graph episode ends.
_IT_SYS="--bin_fix --cuda_graph --graph_early --collect_graph --reset_masked --static_compile --overlap_collect --overlap_wm --overlap_critic --batch_goal_enc --ckpt_light"

# InstantTrack v1.4 algorithm flags that apply to retargeting: policy EMA (the evaluated and deployed policy), Muon on the
# policy and the world model, failure-weighted resets, and the evaluation-guided reset
# allocation with an active sweep of 372 probe worlds (one world per 300-frame tile would be ~25k worlds on AMASS).
# Not used: --pi_ref_skip (needs reference joint angles, which retargeting does not have).
_IT_ALG="--pi_ema 0.995 --pi_opt muon --wm_opt muon --fail_reset 0.3 --eprobe_share 0.15 --eprobe_graph --eprobe_async 10 --eprobe_start 1000 --eprobe_every 125 --eprobe_decay 0.7 --eprobe_active 372"

declare -A PRESET=(
  # ---- retargeting (AMASS / BONES-SEED -> G1) ----
  # the ReActor recipe on SuperMimic: the recipe behind the AMASS results of v1.0
  [retarget]="$_RT"
  # blinkReactor: the same recipe on the InstantTrack v1.4 training loop (systems flags only)
  [blinkreactor]="$_RT $_IT_SYS"
  # blinkReactor + the InstantTrack algorithm flags (experimental)
  [blinkreactor_it]="$_RT $_IT_SYS $_IT_ALG"
  # ablation ladder between blinkreactor and blinkreactor_it (each adds one group of _IT_ALG)
  [blinkreactor_ema]="$_RT $_IT_SYS --pi_ema 0.995"
  [blinkreactor_muon]="$_RT $_IT_SYS --pi_ema 0.995 --pi_opt muon --wm_opt muon"
  # the ReActor recipe + policy EMA (the evaluated and exported policy)
  [retarget_ema]="$_RT --pi_ema 0.995"
  # RECOMMENDED (default of scripts/train.sh): ReActor + EMA + a proximal anchor on the offsets p, which keeps the
  # upper level from absorbing tracking bias into p (closest to the human motion on LAFAN1, see results/report.md)
  [retarget_ema_prox]="$_RT --pi_ema 0.995 --ul_prox 1"
  # retargeting for the real robot: retarget_ema_prox on g1_retarget_real (Unitree's joint friction, self-collisions).
  # The residual wrench stays (about 0.4 % of the weight at evaluation); annealing it to zero (--wrench_anneal) made
  # training collapse in both runs tried, so it is not part of the recipe
  [retarget_real]="$_RT --pi_ema 0.995 --ul_prox 1 --robot g1_retarget_real"
  # ... anchoring only the orientation offsets (positions and p_z free, as ReActor)
  [retarget_ema_proxori]="$_RT --pi_ema 0.995 --ul_prox 1 --ul_prox_pos 0"

  # ---- joint-space motion tracking (LAFAN1, tools/download_data.sh --lafan1) ----
  # SuperMimic (paper hyperparameters, mjlab reimplementation)
  [supermimic]=""
  # InstantTrack v1.4 (main configuration of InstantTrack, same code base)
  [instanttrack]="--pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --contact_reward 0.25 --wm_structured --wm_mirror 0.5 --pi_opt muon --wm_opt muon --pi_ref_skip --wm_only_iters 0 --bin_fix --ref_contact_fix --cuda_graph --eprobe_share 0.15 --graph_early --collect_graph --reset_masked --pi_batch 2048 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --ckpt_light --eprobe_graph --eprobe_async 10 --eprobe_start 1000 --eprobe_every 125 --eprobe_decay 0.7 --lr_decay_by 1400 --static_compile --overlap_collect --overlap_wm --pi_anneal_len 3000 --batch_goal_enc --overlap_critic --eprobe_active 372"
)
