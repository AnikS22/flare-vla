# FLARE: Failure-Latent Activation Risk Estimation in Robot Policies

Anik Sahai, Minghan Wei, Mehrdad Nojoumian, William Hahn. Florida Atlantic University.

Unpublished manuscript, not accepted. It was submitted to IEEE ICTAI 2026 and rejected; an earlier draft,
formatted for CoRL 2026 under the name PULSE, is the LaTeX in [`paper/`](paper/). The repository was
formerly called MIST-VLA.

[Demo](https://aniks22.github.io/flare-vla/) (source in [`docs/`](docs/)) ·
[Project page](https://aniksahai.com/projects/flare) ·
[Reproduce](#reproduce-the-headline-numbers) ·
[Limitations](#limitations)

<img src="media/so101_rollouts.png" width="100%" alt="Successful and failed SmolVLA rollouts on an SO-101 arm">

## What FLARE is

FLARE attaches a small MLP probe to a frozen robot policy (OpenVLA-7B OFT, ACT, SmolVLA) and reads one
hidden-state vector per control step to predict whether the episode will fail. The probe adds under 1 ms per
step on a GPU, and on LIBERO-Spatial it separates failing from succeeding rollouts better than a linear probe
on the same features. Using the probe to correct the robot's actions did not improve task success; the
useful part is the cheap failure monitor.

<p align="center"><img src="media/method_overview.png" width="92%" alt="FLARE pipeline"></p>

A forward hook copies one vector per step: the last-token state for OpenVLA-7B (4096-d), the CVAE encoder
output for ACT (256-d), the action-expert layer norm for SmolVLA (720-d). The probe
([`flare/probe.py`](flare/probe.py)) is LayerNorm, then 256 → 128 → 64 with GELU, LayerNorm and dropout 0.3,
then three linear heads: failure logit, time-to-failure, and a 3-d end-effector correction (1.1M parameters
for OpenVLA, 108K for ACT). Every step of a failed rollout is labelled 1 and every step of a successful one 0,
using LIBERO's success predicate. The split is trajectory-disjoint (75/15/10, seed 42). At run time the
"single-step gating" controller applies the clamped correction when the failure probability and the
correction size both pass a threshold; "K-sample search" scores K=16 perturbed copies of the hidden state
with the same head and picks the best.

## Results

All simulation results are on the 10 LIBERO-Spatial tasks.

### Failure detection (step-level, trajectory-disjoint test split)

| | OpenVLA-7B OFT (4096-d) | ACT (256-d) | Source |
|---|---|---|---|
| FLARE MLP, test AUC | 0.832 | 0.889 | `results/probe_training/eef_correction_mlp/results.json`, `.../eef_correction_mlp_act_honest/results.json` |
| Accuracy at p ≥ 0.5 | 0.773 | 0.793 | same files |
| Linear probe (L2 logistic regression), test AUC | 0.785 | 0.788 | hard-coded in `paper/scripts/run_stat_tests.py`; no script or output for it is in the repo |

These AUCs are read from the saved training summaries. They cannot be recomputed from this repository,
because the rollout pickles with per-step hidden states are not in it. A separate post-hoc replay on a larger
merged rollout pool (`paper/data/safety_head_thresholds.json`) reports AUC 0.925 for OpenVLA and 0.889 for ACT.

### Closed-loop task success (OpenVLA and ACT pooled)

Printed by `python -m flare.reproduce` from the 60 evaluation files in `paper/data/`:

| Controller | Success % | 95% Wilson CI | Successes / episodes | Controller time per step |
|---|---|---|---|---|
| Vanilla policy | 52.05 | [51.07, 53.03] | 5205 / 10000 | n/a |
| K-sample search (K=16) | 52.12 | [51.14, 53.10] | 5212 / 10000 | 5.545 ms |
| Single-step gating (FLARE) | 51.74 | [50.76, 52.72] | 5174 / 10000 | 0.902 ms |
| Random correction direction, same gate | 52.90 | [51.91, 53.89] | 5142 / 9720 | not logged |
| Gaussian action noise (σ = 0.05, OpenVLA only) | 53.98 | [52.60, 55.34] | 2742 / 5080 | not logged |

- Gating vs K-sample search: −0.38 pp, z-test p = 0.591, equivalent within ±2 pp (TOST p = 0.011).
  Search costs 6.15x more controller time per step.
- Gating vs random direction: −1.16 pp, z-test p = 0.103; equivalence within ±2 pp is not shown (TOST p = 0.119).
- None of the controllers improves on the vanilla policy. The learned correction direction does no better than
  a random one, so the correction head is not doing useful work.
- The controller times are means of per-task averages logged on an A100; they cover the probe and controller
  only, not the policy forward pass.

Four complete ACT sweep runs (800 episodes per controller) are in
`results/eval_runs/act_sweep_not_in_paper_pool/` but were left out of the paper's pool; the repo does not
record why. `flare.reproduce` also prints the pool with them included: gating 51.75%, search 51.98%, vanilla
51.97%, random direction 52.71%; gating vs random −0.96 pp (TOST p = 0.064). The conclusions do not change.

### Real robot (SO-101 + SmolVLA)

The README of the submitted version reported a hardware study (50 episodes per controller, probe retrained
from scratch on 50 episodes, AUC 0.73 on the first action chunk under leave-one-episode-out). The collection
and probe-training code is in [`scripts/so101/`](scripts/so101/), but the episode data, labels and the
duration-controlled and Mahalanobis analyses are not in this repository, so those numbers cannot be checked
here. The LaTeX in `paper/` predates the hardware study and still shows it as a placeholder.

## Reproduce the headline numbers

CPU only, under a second, no GPU or simulator needed:

```bash
git clone https://github.com/AnikS22/flare-vla.git && cd flare-vla
pip install -e ".[test]"            # numpy, scipy, scikit-learn, torch, pytest
python -m flare.reproduce           # prints the closed-loop table above and the saved probe AUCs
python -m pytest -q                 # 10 tests
python scripts/export_demo_data.py  # rebuilds docs/demo_data.js
```

The paper's own table and statistics scripts also run on CPU from the same files:

```bash
cd paper/scripts && python run_stat_tests.py && python generate_tables.py
```

They regenerate the same numbers. Note that the committed `paper/tables/tab_final_pooled_results.tex` was
edited by hand after generation (layout only), and that the committed Holm-adjusted p-values were produced
before a bug fix in `flare/stats.py` (see Limitations).

Recomputing the probe AUCs or the closed-loop runs needs the full GPU pipeline: Python 3.10, one CUDA GPU
(the paper used A100 40 GB), `pip install -r requirements.txt`, and LIBERO and openvla-oft installed from
source next to the repo:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO && pip install -e ../LIBERO
git clone https://github.com/moojink/openvla-oft.git ../openvla-oft && pip install -e ../openvla-oft

# OpenVLA-OFT rollouts with hidden states
python scripts/collect_failure_data_oft_eval.py --env libero_spatial \
    --model-name moojink/openvla-7b-oft-finetuned-libero-spatial \
    --n_success 20 --n_failure 40 --max-attempts-per-task 20 \
    --save_dir research_data/rollouts/openvla_spatial_seed0 --seed 0

# Probe training; the test AUC is test_results.fail_auc in <save-dir>/results.json
python scripts/train_eef_correction_mlp.py \
    --success-data research_data/rollouts/openvla_spatial_seed0/success_rollouts.pkl \
    --failure-data research_data/rollouts/openvla_spatial_seed0/failure_rollouts.pkl \
    --epochs 80 --lr 5e-4 --batch-size 256 --input-noise 0.01 --corr-mag-penalty 0.1 \
    --seed 42 --save-dir checkpoints/eef_correction_mlp
```

For ACT, train the policy with `scripts/train_act_libero.py`, collect with `scripts/collect_baseline_data.py`
(`scripts/hpc/collect_act_data.slurm`) and add `--subsample-chunks` when training the probe so each 8-step
action chunk contributes one feature vector. Closed-loop sweeps: `scripts/eval_tuning.py` (OpenVLA) and
`scripts/eval_act_steering.py` (ACT), launched by `scripts/hpc/submit_shared_steering_sweep.py`. The SLURM
files contain absolute paths from our cluster. The paper's OpenVLA pool (200 success / 374 failure
trajectories) is indexed in `research_data/DATA_INDEX.csv`; the per-task collection caps were not recorded and
the saved `results.json` files do not record which rollout files they were trained on.

## Repository layout

```
flare/                 the method: probe model, labels, train/eval loops (probe.py), hidden-state hooks,
                       collision detection, statistics, reproduce.py
scripts/               pipelines that produced the saved results: rollout collection, ACT policy training,
                       probe training, closed-loop evaluation, calibration, figure rendering,
                       export_demo_data.py; hpc/ SLURM jobs; so101/ hardware pipeline
results/
  probe_training/      results.json from every probe training run (including early variants and
                       the all-suites probe at AUC 0.37 that is not in the paper)
  eval_runs/           eval outputs not used in the paper tables: 4 ACT sweep runs left out of the pool,
                       tuning sweeps, early closed-loop studies, SLURM job lists
  demo_traces/         the only saved per-step probe traces (3 failed episodes) and a 10-episode run
research_data/         rollout index (DATA_INDEX.csv/json) and metadata; the rollout pickles are not in git
paper/                 LaTeX (CoRL-format PULSE draft), data/ (frozen eval JSONs behind the tables),
                       tables/, figures/, scripts/ (stats and tables), audit and protocol notes
docs/                  demo page (static HTML/JS) and its exported data
tests/                 pytest suite
configs/               OOD task-map example used by the eval scripts
media/                 README figures
```

## Demo

[aniks22.github.io/flare-vla](https://aniks22.github.io/flare-vla/), or open `docs/index.html` locally. It shows
only saved data: the three per-step probe traces in the repo (scrub through time against a threshold), the
episode-level scores of one 10-episode run, the saved step-level operating points, and per-task closed-loop
success by controller. The repo has no per-step trace for a successful episode and no camera frames tied to
the traces, so the page cannot show the probe warning ahead of a failure.

## Limitations

- The paper was not accepted.
- The probe AUCs cannot be reproduced from this repository: hidden-state rollouts and probe weights are not
  included. The linear-probe baseline AUCs (0.785, 0.788) behind the claimed +0.047 / +0.101 gain are constants
  in `paper/scripts/run_stat_tests.py`; the script it cites (`scripts/eval_safety_head_baselines.py`) is not in
  the repository or its history.
- Labels are trajectory-level outcomes copied to every step, so a step-level AUC partly measures whether a step
  belongs to a failing trajectory, not whether failure is imminent. The saved traces sit at a failure
  probability of about 1.0 from the first step. The time-to-failure head mostly tracks elapsed time (LIBERO
  failures run to the step limit), and no matching step-index baseline was run for the failure head.
- Raw OpenVLA probabilities are overconfident (ECE 0.22 in `paper/data/calibration_diagnostics.json`); Platt
  scaling brings test ECE from 0.16 to 0.07 (`paper/data/platt_calibration.json`).
- Steering does not work: no probe-based controller beats the vanilla policy, and a random correction
  direction does as well as the learned one.
- All simulation results are on one benchmark (LIBERO-Spatial, 10 tasks). Probes do not transfer across
  policies (ACT → OpenVLA linear-probe AUC 0.27 in `paper/data/cross_model_transfer_v3_results.json`), and a
  probe trained on all LIBERO suites pooled reached 0.37 test AUC.
- Baselines are a linear probe and a Mahalanobis detector; SAFE, FIPER and FAIL-Detect were not run on these
  rollouts.
- The SO-101 hardware numbers have no data in the repo (see above).
- `holm_adjusted_pvalues` had a bug that set every adjusted p-value to the largest one; it is fixed in
  `flare/stats.py`. The committed paper tables were generated before the fix; the only change is steering vs
  latent jiggle, Holm p 1.0 → 0.718, and no contrast becomes significant.

## Citation

```bibtex
@misc{sahai2026flare,
  title  = {{FLARE}: Failure-Latent Activation Risk Estimation in Robot Policies},
  author = {Sahai, Anik and Wei, Minghan and Nojoumian, Mehrdad and Hahn, William},
  year   = {2026},
  note   = {Unpublished manuscript},
  howpublished = {\url{https://github.com/AnikS22/flare-vla}}
}
```

## Acknowledgments and license

Done at Florida Atlantic University; simulation used about 2,000 A100 GPU-hours on a university cluster. Builds
on LIBERO, OpenVLA-OFT, ACT, SmolVLA and LeRobot. MIT license, see [LICENSE](LICENSE).
