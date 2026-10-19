<div align="center">

# FLARE: Failure-Latent Activation Risk Estimation in Robot Policies

**Anik Sahai, Minghan Wei, Mehrdad Nojoumian, William Hahn**

Florida Atlantic University

*Unpublished manuscript (not accepted). Submitted to IEEE ICTAI 2026 and rejected; an earlier draft was formatted for CoRL 2026 under the name PULSE.*

[Paper (LaTeX source)](mist-vla/paper/) &nbsp;&middot;&nbsp; [Figures](media/) &nbsp;&middot;&nbsp; [Reproduce](#reproducing-the-numbers) &nbsp;&middot;&nbsp; [Citation](#citation)

<img src="media/so101_rollouts.png" width="100%" alt="Successful and failed SmolVLA rollouts on an SO-101 arm">

<sub>SmolVLA on an SO-101 arm, task "pick up the red block and put it in the black square". Top: success. Bottom: failure. Overhead and wrist cameras.</sub>

</div>

## TL;DR

A small MLP that reads one hidden-state vector per step from a frozen robot policy predicts task failure at AUC 0.832 on OpenVLA-7B and 0.889 on ACT (LIBERO-Spatial), against about 0.785 / 0.788 for a linear probe, and adds under 1 ms per control step. On a real SO-101 arm running SmolVLA, the same recipe retrained from scratch on 50 episodes reaches AUC 0.73 once the episode-length confound is removed. Using the probe to steer the policy did not work: a random correction direction scored 52.90% success against 51.74% for the learned one. The useful result is a cheap failure monitor, not a controller.

This repository was formerly called MIST-VLA.

## Method

<p align="center"><img src="media/method_overview.png" width="92%" alt="FLARE pipeline"></p>

A forward hook copies one hidden-state vector per step from the frozen policy: the last-token state for OpenVLA-7B (4096-d), the CVAE encoder output for ACT (256-d), and the action-expert layer norm for SmolVLA (720-d). The probe is LayerNorm, then 256 → 128 → 64 with GELU, LayerNorm and dropout 0.3, then three linear heads: a failure logit, time-to-failure, and a 3-d end-effector correction. It has 1.1M parameters on OpenVLA and 108K on ACT, and the same hyperparameters are used for both. Labels come from LIBERO's success predicate. The split is trajectory-disjoint (75/15/10, seed 42).

At deployment the correction is smoothed, clamped to a few millimetres, and applied only when the failure probability and the correction magnitude both pass a threshold. We compare that single-query controller against "K-sample search", which scores K=16 perturbed copies of the hidden state with the same failure head. This is a feature-space search on the probe, not trajectory-space MPPI.

Simulation experiments use the 10 LIBERO-Spatial tasks:

<p align="center"><img src="media/libero_spatial_tasks.png" width="85%" alt="The 10 LIBERO-Spatial tasks"></p>

## Results

### Failure detection (simulation, LIBERO-Spatial, trajectory-disjoint test set)

| | OpenVLA-7B OFT (4096-d) | ACT (256-d) |
|---|---|---|
| Linear probe (L2 logistic regression), AUC | 0.785 | 0.788 |
| **FLARE MLP, AUC** | **0.832** | **0.889** |
| Gain over linear probe | +0.047 | +0.101 |
| Accuracy / F1 at p ≥ 0.5 | 0.773 / 0.881 | 0.793 / 0.821 |
| Training pool (success / failure trajectories) | 200 / 374 | 499 / 500 |

The MLP AUCs match `mist-vla/hpc_mirror/checkpoints/eef_correction_mlp/results.json` (0.8317) and `eef_correction_mlp_act_honest/results.json` (0.8895). For reference, SAFE (Gu et al., 2025) reports about 0.79 with linear probes on VLA hidden states, measured on a different setup.

### Controller latency and task success (simulation, pooled over OpenVLA and ACT)

| Controller | Success % [95% Wilson CI] | Episodes | Per-step apply time |
|---|---|---|---|
| Vanilla policy | 52.05 [51.1, 53.0] | 10,000 | n/a |
| K-sample search, K=16 | 52.12 [51.1, 53.1] | 10,000 | 5.5 ms |
| Single-step gating (FLARE) | 51.74 [50.8, 52.7] | 10,000 | 0.9 ms |
| Random correction direction, same gate ("latent jiggle") | 52.90 [51.9, 53.9] | 9,720 | n/a |

<p align="center"><img src="media/results.png" width="95%" alt="Detection AUC and closed-loop success with confidence intervals"></p>

<sub>Left: test AUC of the linear probe and the FLARE MLP. Right: pooled task success with 95% Wilson intervals; the dotted line is the vanilla policy. Plotted from the numbers in the tables above.</sub>

## Key findings

**The policy's activations carry a cheap failure signal.** One hidden-state vector per step is enough for an MLP to beat a linear probe by +0.047 AUC on OpenVLA and +0.101 on ACT, with one set of hyperparameters across a 16x gap in feature width.

**A single probe query matches K-sample search at a sixth of the cost.** Single-step gating and K=16 search are statistically equivalent on success (TOST at ±2 pp, p = 0.011), and gating is 6.1x faster per step (0.9 ms against 5.5 ms). None of the controllers improves on the vanilla policy, so the gain is in inference cost only.

**Steering did not work.** The correction head was meant to push the arm away from failure. With the learned correction direction swapped for a random unit vector of the same size, success was 52.90% against 51.74% for the learned direction (difference -1.16 pp, z-test p = 0.10, TOST equivalence at ±2 pp fails with p = 0.119). Ungated Gaussian action noise (σ = 0.05, no probe at all) reached 53.98% on the OpenVLA sub-pool (n = 5,080), numerically higher than any probe-based controller. On the real SO-101 arm (50 episodes per condition), task success was 62% for vanilla SmolVLA, 68% for K-sample search and 56% for FLARE gating. None of the pairwise differences is significant (p ≥ 0.22), and at this sample size the study can only resolve differences of about 27 pp. The sim-tuned threshold fired on 68.1% of hardware steps against about 40% in simulation. Our best explanations are that the correction labels (time-matched differences between successful and failed trajectories) do not describe recoverable actions, and that a 3 mm clamp is small next to the 7 to 9 cm errors being corrected. We did not run the experiments that would tell these apart.

**Detection transfers to hardware as a recipe, not as weights.** The probe recipe was retrained from scratch on 50 vanilla SO-101 episodes (31 success, 19 failure); no weights were transferred from simulation. The full-pool episode AUC of 0.981 is mostly an episode-length artifact: failures run to the 30 s timeout, and duration alone separates the classes at AUC 0.993. Reading only the first action chunk under leave-one-episode-out cross-validation, which removes the duration signal, the probe reaches AUC 0.73, while a non-learned Mahalanobis OOD detector on the same features scores 0.54. The probe adds 0.178 ms per step on an RTX 6000 Ada; K=16 search would need 16 SmolVLA forward passes, about 3,057 ms per step, so it cannot run in a 10 Hz loop.

## Install

Python 3.10, one CUDA GPU for rollouts and training (paper runs used A100 40 GB).

```bash
git clone https://github.com/AnikS22/flare-vla.git
cd flare-vla/mist-vla
pip install -r requirements.txt

# external dependencies are cloned next to the repo and are gitignored
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO && pip install -e ../LIBERO
git clone https://github.com/moojink/openvla-oft.git ../openvla-oft && pip install -e ../openvla-oft
```

The SO-101 track needs LeRobot 0.4.2; see `mist-vla/scripts/so101/README.md`.

## Reproducing the numbers

Pooled success, CIs and statistical tests (CPU only, from the committed eval JSONs in `mist-vla/paper/data/`):

```bash
cd mist-vla/paper/scripts
python3 run_stat_tests.py     # writes STAT_TESTS_REPORT.md and tab_stat_tests.tex
python3 generate_tables.py    # writes tab_final_pooled_results.tex (52.05 / 52.12 / 51.74 / 52.90, 6.15x)
```

Probe AUC (needs rollouts, which are not in the repo). From `mist-vla/`:

```bash
# 1. OpenVLA-OFT rollouts with hidden states
python scripts/collect_failure_data_oft_eval.py \
    --env libero_spatial \
    --model-name moojink/openvla-7b-oft-finetuned-libero-spatial \
    --n_success 20 --n_failure 40 --max-attempts-per-task 20 \
    --save_dir research_data/rollouts/openvla_spatial_seed0 --seed 0

# 2. Train the probe; test AUC is test_results.fail_auc in checkpoints/eef_correction_mlp/results.json
python scripts/train_eef_correction_mlp.py \
    --success-data research_data/rollouts/openvla_spatial_seed0/success_rollouts.pkl \
    --failure-data research_data/rollouts/openvla_spatial_seed0/failure_rollouts.pkl \
    --epochs 80 --lr 5e-4 --batch-size 256 \
    --input-noise 0.01 --corr-mag-penalty 0.1 --seed 42 \
    --save-dir checkpoints/eef_correction_mlp

# ACT: collect with scripts/hpc/collect_act_data.slurm, then train with --subsample-chunks
python scripts/train_eef_correction_mlp.py \
    --success-data data/multi_model/act_spatial/success_rollouts.pkl \
    --failure-data data/multi_model/act_spatial/failure_rollouts.pkl \
    --epochs 80 --lr 5e-4 --batch-size 256 \
    --input-noise 0.01 --corr-mag-penalty 0.1 --subsample-chunks --seed 42 \
    --save-dir checkpoints/eef_correction_mlp_act_honest
```

`--subsample-chunks` keeps one feature vector per 8-step ACT action chunk, so repeated features do not inflate the ACT metrics. The paper's OpenVLA pool is the 200 success / 374 failure set indexed in `research_data/DATA_INDEX.csv`; the collection caps per task were not recorded, so the counts above are the script defaults. The saved `results.json` files also do not record which rollout files they were trained on.

The closed-loop sweeps were run with `scripts/hpc/eval_paper_table.slurm` (OpenVLA, `eval_tuning.py`) and `scripts/hpc/eval_act_steering.slurm` (ACT, `eval_act_steering.py`), launched over the hyperparameter grid by `scripts/hpc/submit_shared_steering_sweep.py`. The SLURM files contain absolute paths from our cluster and need editing before use.

## Data and checkpoints

Rollout pickles (hidden states per step) and probe weights are too large for git and are not public. The repo keeps the training `results.json` for every probe and the per-run evaluation JSONs used in the paper tables. The hardware analysis scripts for the duration-controlled and Mahalanobis comparisons are not yet in this repository.

## Repository layout

```
media/                         README figures (rollout strip, method figure, LIBERO tasks, results plot)
mist-vla/
  scripts/
    collect_failure_data_oft_eval.py   OpenVLA-OFT LIBERO rollouts with hidden-state logging
    collect_baseline_data.py           ACT / Diffusion Policy rollouts with hidden-state logging
    train_eef_correction_mlp.py        probe training; writes results.json with test AUCs
    eval_tuning.py                     OpenVLA closed-loop controllers (vanilla, K-sample, gating, jiggle, noise)
    eval_act_steering.py               ACT closed-loop controllers
    platt_calibrate_failure_head.py    post-hoc calibration
    so101/                             SO-101 + SmolVLA pipeline (record, fine-tune, collect, train probe)
    hpc/                               SLURM jobs used for the paper runs
    (yahboom_*, arm_server_*, jetson_*: robot bring-up scripts, not used in the paper)
  src/                         hooks, policy wrappers, evaluation helpers
  hpc_mirror/                  results.json files and eval outputs synced from the cluster
  research_data/               small result JSONs and data indexes (rollout pickles are not in git)
  paper/                       LaTeX (CoRL-format PULSE draft), tables, figures, frozen eval JSONs,
                               stats scripts, REPRO.md, CLAIM_EVIDENCE_MAP.md
```

## Limitations

- All simulation results are on one benchmark (LIBERO-Spatial, 10 tasks). The hardware study has one task, one fixed block position and 50 episodes per condition.
- The time-to-failure head mostly tracks elapsed time: LIBERO failures run to the fixed 300-step limit, and a raw step-index regressor matches it. We report it as a diagnostic only. The paper did not run a matching step-index baseline for the simulation failure head.
- Probes do not transfer across policies. A linear probe trained on ACT scores AUC 0.27 on OpenVLA, and 0.42 the other way round. A single OpenVLA probe trained on all LIBERO suites pooled scored 0.37 test AUC (`hpc_mirror/checkpoints/eef_correction_mlp_allsuites/results.json`) and is not part of the paper.
- Raw OpenVLA probabilities are overconfident (ECE 0.22). Platt scaling on the logits takes test-fold ECE from 0.16 to 0.07.
- We compared against a linear probe and a Mahalanobis detector, not against SAFE, FIPER or FAIL-Detect run on our rollouts.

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

## Acknowledgments

This work was done at Florida Atlantic University. Simulation experiments used about 2,000 A100 GPU-hours on a university HPC cluster. It builds on LIBERO, OpenVLA-OFT, ACT, SmolVLA and LeRobot.

## License

MIT, see [LICENSE](LICENSE).
