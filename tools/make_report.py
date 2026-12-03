"""Build the report tables and figures from the per-run summaries in ``results/runs/<run>/``.

Each run directory holds ``eval.csv`` (python -m blinkreactor.evaluate --run_dir), ``train_log.csv`` and ``args.json``
(training), and optionally ``metrics.json`` (tools/retarget_metrics.py on a record of the final checkpoint).
``--collect`` first copies those files from the training directories (``runs/<set>/<run>``) into ``results/runs``.

    uv run python tools/make_report.py --collect   # writes results/report.md, results/learning_curves.png

The normalized return of a retargeting run is measured against its own targets g_t(p), which the upper level moves
during training, so returns of different runs are not strictly comparable (see the README). The tables therefore also
report the errors against the nominal targets g_t(0) and the reliance on the residual wrench, from metrics.json.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEEDS = (0, 1, 2)


def runs(prefix, seeds=SEEDS):
    return [f"{prefix}_s{s}" for s in seeds]


# methods of the main comparison on LAFAN1 human motion -> G1 (49 clips, 3.1 h), 40k iterations each
METHODS = {
    "ReActor (paper recipe)": ("lafan1_human/retarget", "#8a8984"),
    "ReActor + EMA": ("lafan1_human/retarget_ema", "#eb6834"),
    "ReActor + EMA + proximal anchor (default, `retarget_ema_prox`)": ("lafan1_human/retarget_ema_prox", "#2a78d6"),
    "ReActor + EMA + orientation-only anchor": ("lafan1_human/retarget_ema_proxori", "#1baf7a"),
    "InstantTrack v1.4 loop (`blinkreactor_it`)": ("lafan1_human/blinkreactor_it", "#0d2f66"),
}
# cumulative ladder from the systems flags to the full configuration: each row adds one change
LADDER = [
    ("ReActor recipe on SuperMimic (`retarget`)", "lafan1_human/retarget"),
    ("+ InstantTrack systems flags: CUDA graphs, overlapped streams, batched goals (`blinkreactor`)", "lafan1_human/blinkreactor"),
    ("+ EMA policy 0.995 (`blinkreactor_ema`)", "lafan1_human/blinkreactor_ema"),
    ("+ Muon (`blinkreactor_muon`)", "lafan1_human/blinkreactor_muon"),
    ("+ failure-focused resets, evaluation probes = full v1.4 (`blinkreactor_it`)", "lafan1_human/blinkreactor_it"),
    ("for comparison: EMA alone on the ReActor recipe (`retarget_ema`)", "lafan1_human/retarget_ema"),
]
# upper-level study on robot-to-robot LAFAN1 (ideal offsets p = 0)
UL_STUDY = [
    ("default (bounds only, as ReActor)", "ul_study/r2r_default"),
    ("+ proximal anchor `--ul_prox 1`", "ul_study/r2r_prox1"),
    ("no orientation offsets `--ul_delta_ori 0`", "ul_study/r2r_noori"),
]
SETS = ("lafan1_human", "ul_study")
COPY = ("eval.csv", "train_log.csv", "args.json", "preset.txt", "gpu.txt", "metrics.json")


def collect(src_root, dst_root):
    n = 0
    for d in sorted(d for s in SETS for d in glob.glob(os.path.join(src_root, s, "*_s[0-9]*"))):
        if not os.path.exists(os.path.join(d, "eval.csv")):
            continue
        dst = os.path.join(dst_root, os.path.relpath(d, src_root))
        os.makedirs(dst, exist_ok=True)
        for f in COPY:
            if os.path.exists(os.path.join(d, f)):
                shutil.copy(os.path.join(d, f), os.path.join(dst, f))
        args = os.path.join(dst, "args.json")
        if os.path.exists(args):  # keep only repository-relative paths
            a = json.load(open(args))
            for k, v in a.items():
                if isinstance(v, str) and os.path.isabs(v):
                    a[k] = os.path.relpath(v, os.getcwd()) if v.startswith(os.getcwd()) else os.path.basename(v)
            json.dump(a, open(args, "w"), indent=2)
        n += 1
    print(f"collected {n} runs into {dst_root}")


def present(prefix):
    return [r for r in runs(prefix) if os.path.exists(os.path.join(ROOT, r, "eval.csv"))]


def read_eval(run):
    """Checkpoints on the 2000-iteration grid as (h, return, failed, iteration); the 10-minute checkpoints in
    between are dropped so that all runs are compared on the same schedule."""
    rows = list(csv.DictReader(open(os.path.join(ROOT, run, "eval.csv"))))
    rows = sorted((float(r["train_wall_h"]), float(r["norm_return"]), int(r["n_failed"]), int(r["iteration"])) for r in rows)
    return [r for r in rows if r[3] % 2000 == 0]


def train_log(run):
    return list(csv.DictReader(open(os.path.join(ROOT, run, "train_log.csv"))))


def its(run):
    v = [float(r["it_per_s"]) for r in train_log(run) if int(r["iteration"]) > 2000]
    return st.mean(v[:-2]) if len(v) > 4 else float("nan")


def slow_frac(run, tol=0.93):
    """Fraction of training log rows whose it/s is below tol x the run's median (another GPU job, throttling)."""
    v = [float(r["it_per_s"]) for r in train_log(run) if int(r["iteration"]) > 2000][:-2]
    med = st.median(v) if v else float("nan")
    return sum(x < tol * med for x in v) / max(1, len(v))


def online_unstable(run):
    """Fraction of the second half of training in which the online policy ends > 5 % of its training episodes early
    (the evaluated policy is the EMA one when --pi_ema is set, so this shows instability that evaluation hides)."""
    rows = train_log(run)
    rows = [r for r in rows[len(rows) // 2 :] if r["term_frac"] not in ("", "nan")]
    return sum(float(r["term_frac"]) > 0.05 for r in rows) / max(1, len(rows))


def metrics(run):
    p = os.path.join(ROOT, run, "metrics.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    return m[0] if isinstance(m, list) else m


def at(rows, h):
    if not rows or rows[-1][0] < h - 1e-3:
        return None
    prev = [r for r in rows if r[0] <= h + 1e-6]
    return prev[-1] if prev else None


def ms(xs, f="{:.3f}"):
    """mean ± sd over seeds (the single value for one seed)"""
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    if len(xs) == 1:
        return f.format(xs[0])
    return f.format(st.mean(xs)) + " ± " + f.format(st.stdev(xs))


def summary_row(prefix):
    rs = present(prefix)
    if not rs:
        return None
    ev = [read_eval(r) for r in rs]
    me = [metrics(r) for r in rs]
    get = lambda k: [m[k] for m in me if m]  # noqa: E731
    return {
        "n": len(rs),
        "final": [e[-1][1] for e in ev],
        "failed": [e[-1][2] for e in ev],
        "best": [max(x[1] for x in e) for e in ev],
        "hours": [e[-1][0] for e in ev],
        "its": [its(r) for r in rs],
        "pos0": get("pos_cm_vs_g0"),
        "ori0": get("ori_deg_vs_g0"),
        "root0": get("root_cm_vs_g0"),
        "posp": get("pos_cm_vs_gp"),
        "F": get("wrench_F_pct_weight"),
        "F10": get("frac_F10"),
        "slip": get("slip_cm_s"),
        "slow": [slow_frac(r) for r in rs],
        "unstable": [online_unstable(r) for r in rs],
        "gpu": sorted({open(os.path.join(ROOT, r, "gpu.txt")).read().split(",")[0].strip() if os.path.exists(os.path.join(ROOT, r, "gpu.txt")) else "RTX 5090 (not logged)" for r in rs}),
        "ev": ev,
    }


def main():
    out = []
    S = {m: summary_row(prefix) for m, (prefix, _) in METHODS.items()}
    out.append("## Final checkpoint (40k iterations; mean ± sd over seeds)\n")
    out.append("| method | seeds | return vs g(p) | failed clips | train h | it/s | pos err vs g(0) (cm) | "
               "rot err vs g(0) (deg) | root drift vs g(0) (cm) | wrench (% weight) | steps with wrench > 10 % | foot slip (cm/s) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, s in S.items():
        if not s:
            out.append(f"| {m} | 0 | not run yet |" + " |" * 9)
            continue
        out.append(f"| {m} | {s['n']} | {ms(s['final'])} | {ms(s['failed'], '{:.1f}')} | {ms(s['hours'], '{:.2f}')} | "
                   f"{ms(s['its'], '{:.2f}')} | {ms(s['pos0'], '{:.2f}')} | {ms(s['ori0'], '{:.1f}')} | "
                   f"{ms(s['root0'], '{:.1f}')} | {ms(s['F'], '{:.2f}')} | {ms(s['F10'], '{:.2f}')} | {ms(s['slip'], '{:.1f}')} |")  # fmt: skip
    out.append("\nThe errors vs g(0) compare every run with the same SPARK-calibrated human motion; the return is measured "
               "against each run's own targets g(p), which the upper level moves, so it is not comparable between methods. "
               "Seeds 1 and 2 ran on a second RTX 5090 that is ~13-16 % faster in it/s; quality is compared at a fixed iteration "
               "count, so wall-clock columns are per machine (see Run hygiene).")

    hours = (1.0, 2.0, 3.0)
    out.append("\n## Equal training time (mean over seeds: return vs g(p) / failed clips; wall-clock on each run's own GPU)\n")
    out.append("| method | " + " | ".join(f"{h:.0f} h" for h in hours) + " |")
    out.append("|---|" + "---|" * len(hours))
    for m, s in S.items():
        if not s:
            continue
        cells = []
        for h in hours:
            rs = [r for r in (at(e, h) for e in s["ev"]) if r]
            cells.append(f"{st.mean(r[1] for r in rs):.3f} / {st.mean(r[2] for r in rs):.1f}" if rs else "—")
        out.append(f"| {m} | " + " | ".join(cells) + " |")

    out.append("\n## Ablation ladder (each row adds one change to the row above)\n")
    out.append("| configuration | seeds | final return | best return | failed (final) | train h | it/s | online policy unstable (2nd half) | pos err vs g(0) (cm) | wrench (% weight) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for label, prefix in LADDER:
        s = summary_row(prefix)
        if not s:
            out.append(f"| {label} | 0 | not run yet | | | | | | | |")
            continue
        out.append(f"| {label} | {s['n']} | {ms(s['final'])} | {ms(s['best'])} | {ms(s['failed'], '{:.1f}')} | "
                   f"{ms(s['hours'], '{:.2f}')} | {ms(s['its'], '{:.2f}')} | {ms(s['unstable'], '{:.0%}')} | "
                   f"{ms(s['pos0'], '{:.2f}')} | {ms(s['F'], '{:.2f}')} |")  # fmt: skip

    out.append("\n## Upper-level study (robot-to-robot LAFAN1: the ideal offsets are p = 0)\n")
    out.append("| upper level | seeds | final return | failed | mean ‖p_pos‖ (m) | mean ‖p_ori‖ (rad) | pos err vs g(0) (cm) | rot err vs g(0) (deg) | root drift vs g(0) (cm) | wrench (% weight) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for label, prefix in UL_STUDY:
        s = summary_row(prefix)
        if not s:
            out.append(f"| {label} | 0 | not run yet | | | | | | | |")
            continue
        pp = [float(train_log(r)[-1]["p_pos"]) for r in present(prefix)]
        po = [float(train_log(r)[-1]["p_ori"]) for r in present(prefix)]
        out.append(f"| {label} | {s['n']} | {ms(s['final'])} | {ms(s['failed'], '{:.1f}')} | {ms(pp)} | {ms(po)} | "
                   f"{ms(s['pos0'], '{:.2f}')} | {ms(s['ori0'], '{:.1f}')} | {ms(s['root0'], '{:.1f}')} | {ms(s['F'], '{:.2f}')} |")  # fmt: skip

    out.append("\n## Run hygiene\n")
    out.append("| run set | GPUs | training log rows below 93 % of the median it/s |")
    out.append("|---|---|---|")
    for prefix in dict.fromkeys([p for _, p in LADDER] + [p for p, _ in METHODS.values()] + [p for _, p in UL_STUDY]):
        s = summary_row(prefix)
        if s:
            out.append(f"| `{prefix.split('/')[-1]}` | {', '.join(s['gpu'])} | " + " / ".join(f"{x:.1%}" for x in s["slow"]) + " |")
    text = "\n".join(out) + "\n"
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "report.md"), "w").write(text)
    print(text)
    figures(S)


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def figures(S):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for m, s in S.items():
        if not s:
            continue
        color = METHODS[m][1]
        its_ = sorted(set.intersection(*[{r[3] for r in e} for e in s["ev"]]))
        label = m.replace("`", "") + f" ({s['n']} seed{'s' if s['n'] > 1 else ''})"
        for k, ax in ((1, axes[0]), (2, axes[1])):
            ys = [[{r[3]: r[k] for r in e}[i] for e in s["ev"]] for i in its_]
            x = [i / 1000 for i in its_]
            ax.plot(x, [st.mean(y) for y in ys], color=color, lw=2, label=label)
            if s["n"] > 1:
                ax.fill_between(x, [min(y) for y in ys], [max(y) for y in ys], color=color, alpha=0.15, lw=0)
    axes[0].set_ylim(-1, 1)
    axes[0].set_title("Eval return vs g(p), LAFAN1 human (y clipped at -1)", loc="left", fontsize=10)
    axes[1].set_title("Failed clips (of 49)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xlabel("training iterations (k)")
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(os.path.join(OUT, "learning_curves.png"), dpi=160)
    print("wrote", OUT + "/report.md and learning_curves.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--collect", action="store_true", help="first copy the run summaries from --src")
    ap.add_argument("--src", default="runs")
    a = ap.parse_args()
    ROOT, OUT = a.runs, a.out
    if a.collect:
        collect(a.src, ROOT)
    main()
