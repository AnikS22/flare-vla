"""Recompute FLARE's headline closed-loop numbers from the eval JSONs in the repo.

    python -m flare.reproduce

Runs on CPU in a few seconds. It pools the per-task episode counts in
paper/data/*eval_results*.json the same way paper/scripts/generate_tables.py
does, then prints success rates with Wilson 95% intervals, mean per-step
controller time, and the two contrasts the paper leans on (single-step gating
vs K-sample search, and gating vs a random correction direction).

The probe AUCs cannot be recomputed here: they need the per-step hidden states
(rollout pickles), which are not in the repository. They are printed as read
from the training summaries in results/probe_training/, and labelled as such.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy import stats

from flare.stats import tost_two_proportion, wilson_ci_pp

REPO = Path(__file__).resolve().parents[1]
PAPER_DATA = REPO / "paper" / "data"
EXTRA_ACT_RUNS = REPO / "results" / "eval_runs" / "act_sweep_not_in_paper_pool"
PROBE_RUNS = REPO / "results" / "probe_training"

# File-name prefixes of the run families pooled in the paper's headline table
# (same mapping as paper/scripts/generate_tables.py and run_stat_tests.py).
FAMILIES = {
    "category1_sweep_": "openvla_sweep",
    "category1_ovla_ood_": "openvla_ood",
    "eval_act_steering_sweep_": "act_sweep",
    "eval_act_steering_act_ood": "act_ood_baselines",
    "eval_act_zero_shot_": "act_zero_shot_ood",
}
MODES = ["vanilla", "mppi", "steering", "latent_jiggle", "noise", "latent_stop", "ema_only"]
LABELS = {
    "vanilla": "Vanilla policy",
    "mppi": "K-sample search (K=16)",
    "steering": "Single-step gating (FLARE)",
    "latent_jiggle": "Random direction, same gate",
    "noise": "Gaussian action noise",
    "latent_stop": "Latent stop",
    "ema_only": "EMA-only",
}


def family(name: str) -> str | None:
    for prefix, fam in FAMILIES.items():
        if name.startswith(prefix):
            return fam
    return None


def eval_files(data_dir: Path) -> list[Path]:
    return [p for p in sorted(data_dir.glob("*eval_results*.json")) if family(p.name)]


def pool(files: list[Path]) -> dict:
    """mode -> {succ, eps, apply_ms: [per-(file, task) mean apply times]}."""
    out = defaultdict(lambda: {"succ": 0, "eps": 0, "apply_ms": []})
    for path in files:
        per_task = json.loads(path.read_text()).get("per_task", {})
        for task in per_task.values():
            for mode, m in task.items():
                if not isinstance(m, dict) or not m.get("n_episodes"):
                    continue
                out[mode]["succ"] += int(m["n_successes"])
                out[mode]["eps"] += int(m["n_episodes"])
                if (m.get("mean_apply_ms") or 0) > 0:
                    out[mode]["apply_ms"].append(float(m["mean_apply_ms"]))
    return out


def z_test(s1: int, n1: int, s2: int, n2: int) -> float:
    """Two-sided two-proportion z-test with pooled SE (as in run_stat_tests.py)."""
    p = (s1 + s2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (s1 / n1 - s2 / n2) / se
    return float(2 * (1 - stats.norm.cdf(abs(z))))


def summarize(pooled: dict) -> dict:
    rows = {}
    for mode in MODES:
        s = pooled.get(mode)
        if not s or not s["eps"]:
            continue
        lo, hi = wilson_ci_pp(s["succ"], s["eps"])
        ms = sum(s["apply_ms"]) / len(s["apply_ms"]) if s["apply_ms"] else None
        rows[mode] = {"succ": s["succ"], "eps": s["eps"], "pct": 100 * s["succ"] / s["eps"],
                      "ci": (lo, hi), "apply_ms": ms}
    out = {"rows": rows}

    def contrast(a, b):
        ra, rb = rows[a], rows[b]
        tost = tost_two_proportion(ra["succ"], ra["eps"], rb["succ"], rb["eps"], delta=0.02)
        return {"diff_pp": ra["pct"] - rb["pct"], "p_z": z_test(ra["succ"], ra["eps"], rb["succ"], rb["eps"]),
                "p_tost_2pp": tost["p_tost"]}

    if {"steering", "mppi"} <= rows.keys():
        out["gating_vs_search"] = contrast("steering", "mppi")
        if rows["steering"]["apply_ms"] and rows["mppi"]["apply_ms"]:
            out["speedup"] = rows["mppi"]["apply_ms"] / rows["steering"]["apply_ms"]
    if {"steering", "latent_jiggle"} <= rows.keys():
        out["gating_vs_random_direction"] = contrast("steering", "latent_jiggle")
    return out


def probe_aucs() -> dict:
    out = {}
    for name, run in [("OpenVLA-7B OFT", "eef_correction_mlp"), ("ACT", "eef_correction_mlp_act_honest")]:
        path = PROBE_RUNS / run / "results.json"
        if path.exists():
            t = json.loads(path.read_text())["test_results"]
            out[name] = {"auc": t["fail_auc"], "acc": t["fail_acc"], "source": str(path.relative_to(REPO))}
    return out


def print_summary(title: str, s: dict, n_files: int) -> None:
    print(f"\n{title}  ({n_files} eval files)")
    print(f"  {'Controller':<30} {'Success %':>9}  {'95% Wilson CI':>15}  {'succ/episodes':>13}  {'ms/step':>7}")
    for mode, r in s["rows"].items():
        ms = f"{r['apply_ms']:.3f}" if r["apply_ms"] else "-"
        ci = f"[{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"
        print(f"  {LABELS[mode]:<30} {r['pct']:>9.2f}  {ci:>15}  {r['succ']:>6}/{r['eps']:<6}  {ms:>7}")
    if "gating_vs_search" in s:
        c = s["gating_vs_search"]
        print(f"  Gating - search: {c['diff_pp']:+.2f} pp, z-test p = {c['p_z']:.3f}, "
              f"TOST (+/-2 pp) p = {c['p_tost_2pp']:.3f}")
    if "speedup" in s:
        print(f"  Per-step time, search / gating: {s['speedup']:.2f}x")
    if "gating_vs_random_direction" in s:
        c = s["gating_vs_random_direction"]
        print(f"  Gating - random direction: {c['diff_pp']:+.2f} pp, z-test p = {c['p_z']:.3f}, "
              f"TOST (+/-2 pp) p = {c['p_tost_2pp']:.3f}")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=PAPER_DATA, help="folder of *eval_results*.json")
    ap.add_argument("--max-files", type=int, default=None, help="use only the first N files (for quick tests)")
    args = ap.parse_args(argv)

    files = eval_files(args.data_dir)[: args.max_files]
    if not files:
        raise SystemExit(f"no eval_results JSONs found in {args.data_dir}")
    headline = summarize(pool(files))
    print("FLARE closed-loop results, LIBERO-Spatial, OpenVLA-7B OFT + ACT pooled")
    print_summary("Paper pool: paper/data/", headline, len(files))

    result = {"headline": headline, "n_files": len(files)}
    extra = sorted(EXTRA_ACT_RUNS.glob("*eval_results*.json")) if args.max_files is None else []
    if extra:
        sens = summarize(pool(files + extra))
        print_summary(f"Sensitivity: paper pool + {len(extra)} complete ACT sweep runs not in the paper pool",
                      sens, len(files) + len(extra))
        result["with_extra_act_runs"] = sens

    aucs = probe_aucs()
    print("\nProbe failure-detection AUC (test split). READ FROM FILE, NOT RECOMPUTED:")
    print("  the per-step hidden states needed to recompute them are not in this repository.")
    for name, a in aucs.items():
        print(f"  {name:<15} AUC {a['auc']:.4f}  acc@0.5 {a['acc']:.4f}  ({a['source']})")
    result["probe_auc_from_file"] = aucs
    return result


if __name__ == "__main__":
    main()
