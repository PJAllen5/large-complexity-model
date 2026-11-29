# LCM project log

A running record of every decision, test and result on the Large Complexity
Model. Newest entries go at the bottom of the timeline. Each entry says
**what** was decided or run, **why**, and **what came out of it**.

- Code: [README.md](README.md)
- Latest results: [results/REPORT.md](results/REPORT.md)

---

## Reference: model size and settings

### What "parameters" means

A model's **parameters** (or *weights*) are the numbers it adjusts during
training. Think of them as millions of tiny dials, each nudged a little every
time the model's forecast turns out wrong. Together they hold everything the
model has learned about how systems behave. More parameters means more
capacity to learn many different systems, but also more compute and data
needed to train.

**Settings** (*hyperparameters*) are the choices *we* make before training,
such as model width, number of layers, how long to train and how much data
to use. The model never changes them.

### Where the parameters live (Phase 0 model, 1.08M total)

| Part | Parameters | What it does |
|---|---|---|
| Input embedding | ~6,000 | Turns each chunk of 4 time steps of one entity into a vector of 128 numbers |
| Transformer blocks (×4) | ~1,058,000 (98%) | The "thinking" part. Each block looks back along every entity's history, then across all entities at the same moment, then processes what it found |
| Output head | ~17,000 | Turns the result into a forecast: a mix of 4 bell curves over the next 4 time steps |
| Interaction bonuses | 32 | Learned nudges telling attention to favour an entity itself and its direct neighbours |

### Settings used in Phase 0 vs planned for larger runs

The larger sizes are **proposals, not yet decided**. Parameter counts were
measured by building each model in code.

| Setting | Phase 0 (run) | Scale-up Stage A (decided 2026-11-20) | Phase 1 start (planned) |
|---|---|---|---|
| **Parameters** | **1.08M** | **8.5M and 28M** (plus the 1.08M baseline) | **~28–50M** |
| Width / layers / heads | 128 / 4 / 4 | 256 / 8 / 8 and 384 / 12 / 8 | 384–512 / 12 / 8 |
| Mixture components (bell curves per forecast) | 4 | 4 | 8 |
| Systems trained on | 8 simulated | **same 8** (more systems = Stage B, later) | simulated + 2–3 real datasets |
| Episodes per system | 2,000 | 2,000; raise if validation shows overfitting | varies with the dataset |
| Validation episodes per system | none | 256 (`--n-val`) | yes |
| Few-shot episodes | 64 | **256** | to be decided |
| Seeds per configuration | 1 (5 measured later) | **3** | 3+ |
| Max entities / features per system | 12 / 4 | 12 / 4 | needs lifting to hundreds of entities |
| Time steps: history shown / forecast | 48 / 16 | 48 / 16 | to be decided per dataset |
| Patch (time steps per token) | 4 | 4 | 4–8 |
| Training steps per model | 5,000 | set from the pilot | ~100,000+ |
| Batch size (episodes per step) | 32 | set from the pilot (32 or 128) | ~256 |
| Learning rate | 3e-4 (1e-4 for fine-tuning) | 3e-4 | tuned |
| Precision | fp32 | fp32, tf32 or bf16, set from the pilot's accuracy check | tbd |
| Hardware | MacBook Air M3; rerun on ORCA A30 | ORCA A30 / L40S, at most ~8 GPUs at once (self-imposed; Slurm sets no per-user limit, see 2026-11-20 limits entry) | ORCA or rented A100/H100 |
| Time / cost | 82 min laptop, 17 min A30 / free | est. 50–150 GPU-h / free | 100s–1000s GPU-h |

---

## Timeline

### 2026-10-24: Concept and architecture

**Goal.** Build a "Large Complexity Model" (LCM): like an LLM, but trained on
complex-systems data, and predicting the likelihood of outcomes. Long-term
scope runs from quantum to cosmological scales, both for single systems and
for systems linked together.

**Decisions**
- **Universal data format:** every system is *entities × time × features*,
  plus a graph of who interacts with whom. *Why:* LLMs succeeded because all
  text shares one format. This is the equivalent for complex systems.
- **Probabilistic output:** the model predicts a distribution, not a single
  value, and sampled futures give the odds of outcomes. *Why:* the core goal
  is likelihoods.
- **Stacked by scale, not a single quantum-to-cosmos model:** each level
  learns its own dynamics and passes summaries to the levels above and below.
  *Why:* each scale in nature has its own effective rules, and no model can
  simulate a whale from quarks.
- **Phased roadmap:**
  - Phase 0: simulators on a laptop
  - Phase 1: real data
  - Phase 2: linking scales
  - Phase 3: scale up compute
- **Start with simulators.** *Why:* the data is free and unlimited, and the
  true answer is known, so the core idea can be tested cheaply.

### 2026-10-24: Phase 0 build

**Built**
- 8 stochastic simulators, each with fresh random parameters per episode:
  - predator–prey food web (ecology)
  - boids flocking (animal behaviour)
  - Kuramoto oscillators (synchronisation)
  - Lorenz96 (climate/chaos)
  - n-body gravity (astronomy)
  - gene regulatory network (cell biology)
  - FitzHugh–Nagumo neurons (neuroscience)
  - SIR epidemic across cities (society)
- **Model:** a transformer reading tokens of one entity × 4 time steps,
  outputting a mix of 4 bell curves over the next chunk. It is **never told
  which system it is looking at**; it has to infer that from context.
- **Evaluation metrics:**
  - CRPS: accuracy of the whole predicted distribution
  - 90% interval coverage
  - comparison against a "nothing changes" baseline
  - an **outcome-odds test**, where the simulator replays each situation 64
    times to get the true odds of "will this quantity rise?"
- **Experiment design:**
  1. One joint model vs 8 specialists at the same training budget.
  2. Zero-shot: hide neurons, epidemic or Kuramoto during training, then
     forecast it.
  3. Few-shot: 64 examples of the hidden system, pretrained model vs a fresh one.

**Issues found and fixed during build**
- **Lorenz96 blew up numerically.** Simple Euler steps were unstable at high
  forcing, so it was switched to RK4 integration.
- **Crash when the random warm-up was 0 steps.** The simulator's run function
  now handles zero steps.
- **Training too slow** (0.21 s/step):
  - Switched full attention over all 192 tokens to **axial attention** (time
    within each entity, then across entities at the same moment): 0.16 → 0.13 s/step.
  - Profiling showed the model is compute-bound; half precision gave no gain on the M3.
  - **Batch 64 → 32** halved step time to 0.065 s.
- **Epidemics broke normalisation.** A flat context (no infections yet)
  followed by an outbreak produced huge scaled values that were clipped at ±10.
  Replaced the clip with an **asinh squash** (linear near zero, logarithmic for
  big jumps), so no information is lost.

**Quick test run** (`--quick`: 300 training episodes, 300 steps, ~7 min)
- The pipeline works end to end.
- The models were undertrained, but transfer was already visible: pretrained
  plus a few examples beat a fresh model on 2 of 3 held-out systems.

### 2026-10-24: Project moved and put under version control

- Moved from a temporary folder to `~/large-complexity-model`.
- **Private** GitHub repo: <https://github.com/PJAllen5/large-complexity-model>.
- `.gitignore` excludes regenerable files: simulation data, model
  checkpoints, the Python environment and logs. Reports, charts and per-run
  metrics are committed.
- The first full run was stopped partway through, when the joint model was
  ~80% trained, so it wouldn't write into the old folder. It was then
  restarted from scratch in the new folder.

### 2026-10-24: Phase 0 full run (results)

**Setup:** 2,000 episodes per system, 5,000 steps per model, 128 test episodes
per system. 20 models trained in total. 82 minutes on the MacBook Air M3. The
Mac was kept awake with `caffeinate`.

| Question | Result |
|---|---|
| Does the joint model beat specialists? | **No: 0 of 8.** Close on epidemics (0.041 vs 0.040) and ecology. Below the baseline on gene networks |
| Zero-shot on an unseen system? | **Weak: 1 of 3** (neurons only) |
| Does pretraining help learn new systems from 64 examples? | **Yes: 3 of 3.** Epidemic error 0.10 vs 0.25 for a fresh model |
| Correct odds? | **Yes, mostly.** Average odds error 0.24 vs 0.40 for an informed guess. Better on 7 of 8 systems (all except gene networks) |
| Calibration | Truth inside the 90% range **87%** of the time (ideal 90%) |

**Interpretation:** this is the pattern expected from a model that is too
small. 1.08M parameters are shared across 8 systems, while each specialist
spends them all on one.

**Next test:** scale up the model and the number of systems, and check
whether the gap to the specialists closes.

### 2026-10-25: Compute planning

**Decisions**
- **Defer the scale-up and Phase 1 to rented cloud GPUs**, starting with
  money available Friday (2026-10-30).
- **Don't run Phase 1 on the laptop.** *Why:* it needs hundreds to thousands
  of GPU-hours (weeks to months on an M3) and more disk than the laptop has
  free (34 GB).
- **The user declined to build Phase 1 data converters on the laptop.** The
  whole pipeline, from converters to training, will run on a large cloud
  machine instead.

**Cost estimates** (prices October 2026, not yet tested):

| Stage | Hardware | GPU time | Cost |
|---|---|---|---|
| Scale-up | 1× RTX 4090, ~100 GB disk | 10–30 h | $20–100 |
| Phase 1 | 1× A100/H100 80 GB, 200–500 GB disk | 100s–1000s h | $500–5,000 |

**Plan for the cloud run**
- Rent one GPU machine.
- Clone the repo and run one pipeline command.
- Push the results back to GitHub.
- Shut the machine down.

Option: do downloading and converting on a cheap CPU-only machine, writing to
a shared volume, then attach a GPU machine only for training.

**Laptop reference:** MacBook Air (Mac15,12), Apple M3 with an 8-core GPU,
16 GB shared memory, ~2.8 TFLOPS FP32, 100 GB/s memory bandwidth, fanless.

### 2026-10-28: Parameter count corrected, project log started

- **Correction:** the trained Phase 0 model has **1.08M** parameters, not the
  0.8M quoted earlier. The 0.8M figure came from before the switch to axial
  attention, which adds a second attention layer to every block. The README
  has been corrected.
- Measured parameter counts for candidate larger sizes:

  | Width | Layers | Parameters |
  |---|---|---|
  | 256 | 8 | 8.47M |
  | 384 | 12 | 28.47M |
  | 512 | 12 | 50.54M |

- **Decision:** document every decision, test and result in this file from
  now on. `CLAUDE.md` tells future sessions to keep it updated.

### 2026-10-29: Tests and CI added

- **What:** first test suite (`tests/test_lcm.py`, 18 tests, ~2 s on CPU) and a
  GitHub Actions workflow that runs it on every pull request and push to main.
- **What the tests cover:** every simulator's output shape, masks and symmetric
  interaction graph; reproducible generation; normalisation using only the
  context window (no future leakage); the mixed sampler drawing every domain;
  the 1,081,380 parameter count; forward/loss/gradient sanity; causality in
  time; empty entity slots having no effect on real entities; `sample_future`
  shape; and a tiny model's loss falling over 60 training steps.
- **Why:** nothing checked the code before. Leakage or a broken mask would make
  experiment results meaningless without any visible error.
- **Check that the tests bite:** two bugs were planted by hand and both were
  caught: turning off causal attention failed the causality test, and
  normalising over the whole episode failed the leakage test.
- **Not covered:** forecast quality and `evaluate.py` metrics. Those come from
  `experiment.py` runs, which are too slow for CI.

### 2026-11-19: ORCA access and specs

- **What:** PJ has access to **ORCA** (Oregon Regional Computing Accelerator),
  an NSF-funded GPU cluster hosted at Portland State. **Access is free.** Specs
  below are from the public docs at <https://orca.pdx.edu>, read on this date.
  Nothing has been run on ORCA yet.

| Node type | Nodes | GPUs per node | GPU | GPU memory | CPU | RAM |
|---|---|---|---|---|---|---|
| orca01–06 | 6 | 4 | NVIDIA L40S (Ada) | 48 GB each, 192 GB per node | 64-core AMD EPYC 9534 | 576 GB |
| orca07–25 | 19 | 4 | NVIDIA A30 (Ampere) | 24 GB each, 96 GB per node | 64-core AMD EPYC 9534 | 576 GB |

- **GPU speed (FP32):**
  - L40S: 91.6 TFLOPS, 864 GB/s
  - A30: 10.3 TFLOPS, 933 GB/s
  - For comparison, the M3 laptop is ~2.8 TFLOPS.
  - The L40S has no hardware FP64, which doesn't matter here because LCM
    trains in FP32.
- **Scheduler:** Slurm.
  - Partitions: `short` (4 h limit), `normal` (7 days), `long` (20 days).
  - Jobs get **no GPU** unless they request one, for example
    `--gres=gpu:l40s:1`.
- **Storage:**
  - `/home`: 100 GB, backed up nightly.
  - `/scratch` workspaces: fast, not backed up, 30-day leases via
    `ws_allocate`, at most 5 extensions.
  - Per-node local SSD: 480 GB at `/tmp`, wiped when the job ends.
- **Software:**
  - Rocky Linux, Python modules (3.12, 3.14), `uv`, `venv`.
  - Conda is discouraged.
  - The CUDA page was not read.
- **Login:** `ssh <user>@login.orca.pdx.edu`, SSH keys only. Don't compute
  on the login node. Open OnDemand (web and Jupyter) is also available.
- **Not in the public docs:**
  - per-user GPU or job limits
  - interconnect
  - scratch quota and purge rules
  - container (Apptainer) support
  - CUDA versions

  Check these on the cluster with `sinfo`,
  `sacctmgr show assoc user=$USER` and `module avail cuda`.
- **What it means for LCM (not yet decided):**
  - One L40S (48 GB, ~30× the laptop's FP32 throughput) is enough for the
    scale-up (~8.5M parameters) and for early Phase 1 models (28–50M).
  - The 20 Phase 0-style runs are independent, so they could run in parallel
    as a Slurm job array.
  - Free access may replace the paid rental planned in the 2026-10-25 entry.

### 2026-11-19: ORCA run plan and scripts (Phase 0 rerun)

**Decisions**
- **Option B (PJ runs, Claude writes):** PJ runs every command on ORCA
  (username `pjallen5`) and pastes output back. Claude has no access to the
  cluster. *Why:* PJ sees every command, and no extra setup is needed. The
  alternative, an SSH connection from the Claude app, was declined for now.
- **Repo made public** by PJ, so ORCA can `git clone` without GitHub keys.
  Results come back by `rsync` to the laptop and are committed from there.
  Note: commit author emails are now publicly visible.
- **First ORCA job reproduces Phase 0 rather than starting the scale-up.**
  *Why:* if the same experiment gives the same answers on ORCA, the setup is
  trustworthy, and later changes can be put down to the model.
- **Pass criterion, fixed before running:** every CRPS within **10%** of the
  laptop run and the **same three headline answers** (0/8, 1/3, 3/3).
  `orca/compare.py` checks this. The simulated data is identical (same
  seeds), so only GPU arithmetic and random sampling differ.
- **First run on an A30** (`short` partition, 3 h limit, 1 GPU). There are
  more A30s, so jobs should start sooner. Switch to an L40S with
  `--gres=gpu:l40s:1`. The run stays sequential on one GPU; parallel job
  arrays are left for the scale-up.
- **Python 3.12 module** on ORCA (`python/3.12.12-gcc-13.4.0`) instead of
  3.14, as the safer bet for PyTorch's CUDA builds.

**Built** (`orca/`)
- `setup.sh`: one-time venv and package install on the login node.
- `env.sh`: loads ORCA's Python module and sets the import path.
- `check_gpu.sbatch` and `gpu_check.py`: GPU visible? correct maths? step
  speed compared with the M3? then the test suite.
- `phase0.sbatch`: full experiment into `results_orca/`, then the comparison.
- `compare.py`: per-run CRPS differences plus the headline answers, ending
  with PASS or FAIL.
- `README.md`: step-by-step guide.
- `.gitignore` now excludes `orca/logs/`.

**Tested on the laptop** (no Slurm, CUDA or `module` here, so `module` and
`nvidia-smi` were stand-ins):
- All four shell scripts pass a syntax check.
- `compare.py` gives PASS for the laptop run against itself; FAIL for the
  laptop run against the undertrained quick run (all three headline answers
  differ); and lists missing runs and FAILs on a partial folder.
- A dry run of `check_gpu.sbatch` **caught a bug**: the import-path line in
  `env.sh` failed under `set -u` (`BASH_SOURCE` unbound), so `lcm` couldn't
  be imported. Fixed by using the repo root, since every script `cd`s there
  first. After the fix the check reaches the GPU test and stops cleanly with
  "CUDA available: False", as expected on a Mac.
- A dry run of `phase0.sbatch`, with the experiment replaced by a stub,
  completes and prints PASS.
- The existing 18 tests still pass.

**Not tested:** anything on ORCA itself: the module name, the PyTorch/CUDA
driver match, Slurm directives, GPU speed and the real rerun. Those come from
PJ's first jobs.

### 2026-11-19: First ORCA login (username mix-up)

- **Problem:** `ssh pallen1@login.orca.pdx.edu` and `pallen1_sou@…` both
  failed with `Permission denied (publickey)`. A verbose ssh run showed the
  laptop *did* offer its key (`~/.ssh/id_ed25519`), so ORCA had no key on
  file for those usernames.
- **Cause:** `pallen1` is PJ's **ACCESS-CI** sign-in for the Registry website
  (`pallen1@access-ci.org`). The **cluster username is `pjallen5`**, listed
  under *Identifiers → Network* in the Orca Registry profile.
- **Result:** `ssh pjallen5@login.orca.pdx.edu` works, with 0 of 100 GB home
  used. `orca/README.md` and the plan entry above now say `pjallen5`.
- **Note:** ORCA's docs don't say where to find the username or how to fix
  this error. Support is via the ORCA Zulip chat.

### 2026-11-19: Code review of the ORCA scripts, and fixes

PR #3 (ORCA scripts) was merged before its code review finished. The review
found 8 issues, all fixed in this change. PJ asked to fix them before
continuing the post-merge questions. Two more bugs turned up while testing
the fixes.

**Fixed**
1. **The pass check couldn't tell noise from real failure.** Requiring all
   25 scores within 10% and identical headline answers was never checked
   against normal run-to-run randomness. Epidemic joint vs specialist
   (0.041 vs 0.040) could flip by chance and make a working setup FAIL.
   **Decision:** three verdicts.
   - `FAIL`: a main run (joint, specialist, never-seen-it) moved more than
     10%, a headline answer flipped on a clear gap, runs are missing, or
     the data differs.
   - `PASS WITH WARNINGS`: only the few-shot runs (64 training episodes)
     moved more than 10%, or a headline flipped on a near-tie (within 5%
     in either run).
   - `PASS`: otherwise.

   The 10% and 5% thresholds are **judgement calls, not measured noise**.
   Running the same experiment with a second seed would measure the real
   spread; not done yet.
2. **Simulated data wasn't confirmed identical.** `compare.py` now checks
   the generated data against `results/data_checksums.json` (sha256 of the
   laptop's array contents, committed). Regenerating all 16 datasets on the
   laptop reproduced the checksums exactly.
3. **ORCA's module system could crash the jobs under `set -euo pipefail`.**
   `env.sh` now relaxes `-e`/`-u` while loading modules and restores them
   afterwards. `module` errors are no longer hidden. Every script now stops
   with `source orca/env.sh || exit 1`.
4. **`orca/logs/` was missing on a fresh clone.** Slurm doesn't create it,
   so jobs would fail with no log. The folder is now kept in git
   (`.gitkeep`).
5. **Unclear failure when a job was submitted from the wrong folder or
   before setup.** Both job scripts now check first and print what to do.
   The README troubleshooting rows were corrected: a job with no log means
   check `sacct -j <jobid>`.
6. **CPU thread oversubscription.** Threads are now capped at the job's
   CPUs (`OMP_NUM_THREADS` etc.).
7. **The import path depended on the current folder.** `env.sh` now uses
   its own location, falls back to the current folder, and warns if that
   isn't the repo.
8. **The README's `lcm-*-*.out` log commands** could match no log or
   several. They now use the job ID that `sbatch` prints. The runtime
   estimate is labelled "not yet measured".

**Bugs found while testing the fixes** (both fixed)
- Saving shell settings with `$(set +o)` silently dropped `-e`. Bash resets
  it inside `$(...)`, so a failed `module load` printed a warning and the
  job **kept going**. Now saved from `$-` directly.
- On the Mac's bash 3.2, the repo-root lookup returned `/`. It now falls
  back to the current folder and warns.

**Tested on the laptop** (stand-in `module` and `nvidia-smi`):
- A strict script sourcing `env.sh` keeps `-e`/`-u` and stops on a later
  error.
- A failed module load stops the job and shows the module error.
- Both guards print their messages.
- `check_gpu.sbatch` reaches the GPU test.
- `phase0.sbatch` (experiment stubbed) reports data identical and PASS.
- `compare.py` scenarios: identical → PASS; epidemic near-tie flip →
  PASS WITH WARNINGS; few-shot +30% → PASS WITH WARNINGS; joint lorenz96
  +20% → FAIL; one changed number in the data → FAIL.
- 18/18 tests pass.

**Not tested:** anything on ORCA itself.

**Process note:** a 424-line PR was merged before its review finished. Next
time, wait for the review before merging.

### 2026-11-19: ORCA environment confirmed, GPU check passed

**Cluster facts from PJ's account** (these differ from the public docs in places):
- Node names are `orcaga01–25`, not `orca01–25` as in the docs.
- Time limits: `short` 4 h, `normal` **1 day**, `long` **7 days**. The
  docs say 7 and 20 days. Plan scale-up jobs to fit within 1 day, or use
  `long`.
- The `osg` partition is in use by Open Science Grid jobs. When checked,
  13 nodes were idle in `short`.
- `sacctmgr` shows **no per-user limits** on record for `pjallen5`.
- Modules: `python/3.12.12-gcc-13.4.0` and `python/3.14.0` (default);
  `cuda/11.8.0` and `cuda/12.9.0` (default, loaded).
- NVIDIA driver **610.57.04**, which supports CUDA up to 13.3.

**Setup** (`bash orca/setup.sh`): torch **2.15.0+cu132** (CUDA 13.2
build), numpy **2.5.5**. The laptop has torch 2.14.1 and numpy 2.5.4.
- The concern that the CUDA 13.2 build would need a newer driver than
  ORCA's CUDA 12.9 module didn't apply: the driver is 610.

**GPU check** (job 271910, A30 on `orcaga07`, ran 30 s): **PASS**.
- CUDA available.
- GPU vs CPU matmul difference: 5.05e-05.
- One Phase 0 training step: **0.0150 s**, against 0.065 s on the M3
  (**4.3× faster**).
- 18/18 tests passed.

**Next:** the Phase 0 rerun (`sbatch orca/phase0.sbatch`). At 4.3× the
step speed, it should take roughly 20–30 min, not 82 min. That's an
estimate; evaluation time hasn't been measured on the A30.

### 2026-11-19: Phase 0 reproduced on ORCA

**Run:** job 271911, `orca/phase0.sbatch`, one **A30** on `orcaga07`.
Same config as the laptop run (2,000 episodes per system, 5,000 steps,
20 models). **17.5 min** (laptop: 82 min, so 4.7× faster). Cost: free.
Results are in [results_orca/REPORT.md](results_orca/REPORT.md).

**First verdict: `FAIL`, caused by the data check, not ORCA.** All
25 CRPS scores were within 2% and the headline answers matched, but the
bit-for-bit data checksums differed for boids, Lorenz96 and n-body.

**Investigation:** PJ copied `results_orca/` to the laptop with `rsync`, and
the two data sets were compared directly.
- 10 of 16 files are bit-identical: epidemic, Kuramoto, gene network,
  neurons and predator–prey.
- In the 6 boids, Lorenz96 and n-body files:
  - at most 0.5% of values differ;
  - the max difference is 4.8e-4, which is 1.6e-4 of the data spread;
  - differences are zero at the first time step and grow over time;
  - masks and graphs are identical.
- **Cause:** last-digit floating-point rounding that differs between CPUs
  (Apple M3 vs AMD EPYC) and builds up over the physics simulators' many
  steps. Discrete and simpler simulators reproduce exactly.

**Fix:** `compare.py` now accepts data that is bit-identical, **or** whose
per-episode summary (mean, std, min, max) is within **0.1% of the data
spread**, with identical masks and graphs.
- Reference summaries are in `results/data_fingerprint.npz` (226 KB,
  float32), alongside `results/data_checksums.json`.
- New tests in `tests/test_compare.py` (now 25 tests in total):
  - **accepted:** identical data; rounding-sized noise;
  - **rejected:** a different seed; one episode simulated differently; a 1%
    systematic change; a changed graph.
- **Known blind spot**, written up as a test: a single changed value out of
  ~3,000 per episode isn't detected. The realistic causes (seed, simulator
  or library changes) alter many values at once.
- An earlier version of the new test asked for a single corrupted value to
  be caught. It wasn't, which is how the blind spot was found.

**Final verdict: `PASS`.**
- Data matches: 10 files bit-identical, 6 within rounding (worst 7.3e-6 of
  the spread).
- 25/25 CRPS within 10%; the largest difference was **1.8%** (`loo_neurons`).
- Headline answers are identical: joint beats specialist **0/8**,
  zero-shot beats baseline **1/3**, pretraining helps few-shot **3/3**.

**What this tells us**
- The ORCA setup is trustworthy, so later result changes can be put down to
  the model.
- Moving to a different machine, with the same seeds, moves scores by
  ≤ 1.8%. That's the noise from hardware alone. **It is not the
  seed-to-seed spread**, which is still unmeasured and probably larger,
  especially for the 64-episode few-shot runs. A second-seed run on ORCA
  (~17 min, free) would measure it before the scale-up.

### 2026-11-19: Second-seed noise run set up

**Why:** before the scale-up, we need to know how much results move by chance
alone. Otherwise a "better" bigger model could just be luck. Comparing ORCA
with the laptop only measured *hardware* noise (≤ 1.8%), not training noise.

**Decisions**
- **`experiment.py --seed N`** changes only the training randomness:
  starting weights and batch order. The simulated data (fixed seeds) and
  the true-odds replays (seed 999) stay fixed. The default is 0, so earlier
  runs are unchanged. Each run's JSON now records its seed.
- **Compare seed 1 with seed 0 on ORCA** (same hardware, same data), so
  the differences are pure training noise.
- **`orca/seed_noise.sbatch`** writes results to `~/lcm-runs/phase0_seed<N>/`,
  **outside the repo**. *Why:* committing `results_orca/` from the laptop
  made ORCA's later `git pull` refuse to overwrite its own untracked copy.
  It was fixed by moving the files aside and checking with `diff -r` that
  they were identical.
- **`compare.py --noise A B`** gives a measurement, not a verdict:
  - typical and largest |CRPS| and odds-error changes, separately for main
    runs and few-shot runs;
  - the largest movers;
  - headline answers, with any flips;
  - a data check against the laptop reference.
- Data-check message fix: a size mismatch now says "different size: N vs M
  episodes" instead of "masks/graphs differ".

**Tested on the laptop**
- `seed_noise.sbatch` ran end to end with stand-in `module` and
  `nvidia-smi`, using `--quick` with seed 1 (7 min). The job wrote outside
  the repo, recorded `"seed": 1`, and printed the noise report.
- 25/25 tests pass.
- In quick mode (300 training steps, badly undertrained), seed 1 vs seed 0
  moved main-run CRPS by **4.7% median and 41.5% max** (epidemic
  specialist). One headline answer flipped: joint beat the epidemic
  specialist under seed 0 only. These numbers come from undertrained
  models and **don't predict** the full-size noise. They do show that seed
  noise can be much larger than hardware noise, which is why this run
  matters.

**Not tested:** the full-size noise run on ORCA. That's PJ's next job
(`orca/README.md` step 7).

**Correction:** Phase 0 trains **18 models** (1 joint + 8 specialists + 3
never-seen-it + 3 fine-tune + 3 from-scratch), not 20. The entries
"2026-10-24: Phase 0 full run", "2026-11-19: ORCA access and specs" and
"2026-11-19: Phase 0 reproduced on ORCA" say 20.

### 2026-11-19: Seed-noise results (seed 1 vs seed 0, both on ORCA)

**Run:** `orca/seed_noise.sbatch`, seed 1, one A30, **17 min**. Results are on
ORCA in `~/lcm-runs/phase0_seed1/` and aren't copied to the laptop yet.
Data check: matches the laptop reference (10 files bit-identical, 6 within
rounding).

**How much results move from training chance alone (CRPS)**

| Run type | Changes (seed 1 vs seed 0) |
|---|---|
| Specialists (8) | **small**: median ~0.6%, max 7.3% (neurons) |
| Joint model (8 systems) | mostly ≤ 3.7%, but **neurons −18.7%, epidemic −9.0%** |
| Never-seen-it (zero-shot, 3) | **large**: epidemic +25.4%, neurons +12.8%, Kuramoto +2.7% |
| Fine-tune, 64 episodes (3) | moderate: up to 7.7% |
| From scratch, 64 episodes (3) | **very large**: epidemic −52.6%, neurons −40.3%, Kuramoto −4.0% |
| Odds error | main runs median 0.005 (max 0.040); few-shot max 0.142 |

Summary from `compare.py --noise`: main runs median 2.7%, max 25.4%;
few-shot median 5.8%, max 52.6%.

**What happens to the Phase 0 findings**
- **"Specialists beat the joint model": holds, except on epidemics, which
  is a tie.** Epidemic went from 0.041 vs 0.040 (specialist wins) to 0.037
  vs 0.037 (joint counted as winning), so the headline flipped from 0/8 to
  1/8. Every other gap is far larger than the noise (e.g. Kuramoto 0.287 vs
  0.145).
- **"Zero-shot beats the baseline on neurons only": holds.** With seed 1,
  neurons 0.728 vs baseline 1.097 still beats it; epidemic and Kuramoto
  still lose.
- **"Pretraining helps few-shot learning (3/3)": the direction holds, but
  the size was overstated.** Scratch-to-fine-tune error ratio:

  | System | Seed 0 | Seed 1 |
  |---|---|---|
  | neurons | 2.3× | 1.3× |
  | epidemic | 2.5× | **1.1×** |
  | Kuramoto | 1.3× | 1.3× |

  Seed 0's from-scratch models were unlucky. The headline "epidemic error
  0.10 vs 0.25" (2026-10-24 entry and README) overstates the effect. A fair
  statement is "pretrained models were better in all 6 seed–system pairs,
  by 1.1–2.5×".

**Consequences for later experiments**
- The `compare.py` reproduction rule ("main runs within 10%") only suits
  same-seed comparisons, like laptop vs ORCA. Across seeds, the joint and
  zero-shot runs moved up to 25%, so it would wrongly report FAIL.
- **The scale-up must use several seeds per configuration**, and should
  compare averages against this spread. One run per model can't separate a
  real gain below ~20% from luck for joint or zero-shot models.
- Few-shot conclusions need **more seeds or more few-shot episodes** than
  64; from-scratch runs on 64 episodes vary by up to 50% between seeds.
- One seed pair is a rough estimate. Seeds 2–4 (4 × 17 min, free; they can
  run at the same time as separate jobs) would give a proper spread.

### 2026-11-19: Seeds 2–4 submitted; five-seed summary script

**Decision:** run seeds 2–4 now (PJ, after discussing the value).
- *Why:* one seed pair can't show which seed was the outlier. For example,
  from-scratch epidemic scored 0.247 with seed 0 and 0.117 with seed 1, so
  pretraining's epidemic advantage could be 1.1× or 2.5×.
- The scale-up will need the current 1.08M model averaged over several seeds
  as its baseline anyway.
- Cost: 3 parallel ORCA jobs, ~17 min, free.

**Built:** `orca/noise_summary.py` takes any number of seed folders and
reports:
- per run: mean CRPS, standard deviation, relative spread (cv) and range;
- per run type: typical and worst cv;
- per headline finding: how many seeds it holds in, flagging seed-dependent
  ones;
- pretraining's few-shot advantage (from-scratch / fine-tuned error) per
  seed;
- a rough number of seeds per model to detect a 10% or 20% improvement.
  - Rule: n ≥ 8·cv²/effect², using the **worst** cv of each run type so it
    covers every run.
  - An earlier draft used the typical cv. It said 2 seeds were enough for
    the joint model despite joint-neurons swinging ~15%, so it was changed.
- The script rejects folders with duplicate seeds.

**Tested**
- `tests/test_noise_summary.py` (5 tests, synthetic seed folders with known
  answers): per-run spread, seed-dependent findings, the advantage ratio,
  duplicate-seed rejection, and the seeds-needed rule. 30/30 tests pass.
- Preview on seed 0 plus seed 1 rebuilt from the pasted log: the epidemic
  joint-vs-specialist result is correctly flagged as seed-dependent.
  - Rough seeds-needed figures from that pair, for a 20% improvement: joint
    5, zero-shot 6, from-scratch 51 (that run type is unusable at 64
    episodes).
  - These need the five-seed data to be trusted.

**Pending:** seeds 2–4 on ORCA, then `noise_summary.py` across all five
(`orca/README.md` step 8).

### 2026-11-19: Five-seed noise results (seeds 0–4, ORCA)

**Runs:** seed 0 (`results_orca/`) and seeds 1–4 (`~/lcm-runs/phase0_seed*`
on ORCA), each a full Phase 0 run on one A30, ~17 min. Seeds 2–4 ran in
parallel. Summarised with `orca/noise_summary.py`. The seed 1–4 result
files are still only on ORCA.

**Spread across seeds** (cv = standard deviation / mean of CRPS)

| Run type | Typical cv | Worst cv | Seeds for a 20% / 10% improvement* |
|---|---|---|---|
| Specialist | 1.7% | 10.0% (epidemic) | 3 / 9 |
| Joint | 2.5% | 7.7% (neurons) | 2 / 5 |
| Zero-shot | 8.3% | 9.5% (epidemic) | 2 / 8 |
| Fine-tune, 64 episodes | 6.2% | 12.9% (epidemic) | 4 / 14 |
| From scratch, 64 episodes | **32.8%** | **45.3%** (neurons) | **42 / 165** |

\*Rough rule n ≥ 8·cv²/effect², using the worst cv.

- Seed 1's large moves (joint neurons −18.7%, zero-shot epidemic +25.4%)
  were **at the extreme**. Typical noise for joint and zero-shot runs is
  2–9%, not 20–25%.
- From-scratch training on 64 episodes is wildly unstable. Neurons ranged
  0.211–0.705 across seeds.

**Phase 0 findings across 5 seeds**
- **Specialists beat the joint model on 7 of 8 systems in 5 of 5 seeds.**
  Epidemic is a **tie**: mean 0.039 joint vs 0.037 specialist, joint ahead
  in 2 of 5 seeds.
- **Zero-shot beats the baseline on neurons in 5 of 5 seeds** (mean 0.639 vs
  1.097). Kuramoto in 1 of 5 (mean 0.600 vs 0.540, so it loses on average).
  Epidemic in 0 of 5.
- **Pretraining helps few-shot learning in 14 of 15 seed–system pairs.** The
  exception is neurons with seed 3: 0.99×, a tie.

  | System | Mean advantage (from scratch / fine-tuned) | Per seed |
  |---|---|---|
  | neurons | 1.90× | 0.99–3.26× |
  | epidemic | 1.77× | 1.14–2.47× |
  | Kuramoto | 1.32× | 1.26–1.38× |

  The seed-0 figure for epidemic (2.47×) was the highest of the five, so
  the original "0.10 vs 0.25" claim was the luckiest case.

**README updated** to these five-seed figures. The odds claims are still
from a single run.

**Decisions for the scale-up**
- **At least 3 seeds per configuration** (5 to detect ~10% gains), including
  the current 1.08M model as the baseline. These five runs already provide
  that baseline.
- **Few-shot comparisons need more than 64 episodes.** From-scratch runs at
  that size would need ~40 seeds to show a 20% difference. Options: 256+
  episodes, or comparing against the multi-seed average with a wide margin.

### 2026-11-20: Scale-up plan (Stage A) decided

**Question:** does more model capacity close the joint model's gap with the
specialists? Phase 0 put the gap down to the model being too small. This
tests that.

**Baseline:** the joint/specialist CRPS ratio, averaged over 5 seeds, is
**1.34** (geometric mean over the 8 systems). Per system it ranges from
1.05 (epidemic) to 1.89 (Kuramoto).

**Success criteria, fixed before running**
- *Gap shrinks:* the ratio falls by ≥ 0.10 at 8.5M. Joint and specialist
  runs each vary ~2% between seeds, so this is well beyond noise.
- *Gap closes:* the ratio is ≤ 1.05 (a tie within noise) at some size.
- *Stop and rethink:* the ratio is still > 1.2 at 28M. Then capacity isn't
  the bottleneck: investigate the data format, the training method or the
  variety of systems before scaling further.
- *Secondary:* zero-shot beats the baseline on more than 1 of 3 held-out
  systems, and pretraining's few-shot advantage holds or grows.

**Decisions (PJ accepted all the recommendations)**
1. **Model size first (Stage A); more systems later (Stage B).** *Why:*
   changing both at once couldn't say which one helped.
2. **Sizes 8.5M and 28M**; 50M skipped (about twice the cost).
3. **Specialists scaled to the same size**, for a fair comparison.
4. **2,000 episodes per system**, raised only if validation NLL shows
   overfitting. Data is free from the simulators.
5. **Few-shot tests use 256 episodes, not 64.** Five seeds showed
   from-scratch at 64 is too noisy (cv 33–45%).
6. **3 seeds per configuration**, compared on averages.
7. **At most ~8 ORCA GPUs at once** (shared resource).

**Build order**
- *PR A (this one):* size and training options, validation, faster-math
  option, pilot.
- *PR B:* one Slurm job per model with dependencies, and a scaling report.
- Then the runs.

### 2026-11-20: Scale-up PR A: options, validation, precision, pilot

**Built**
- **`experiment.py` options:** `--d --layers --heads --steps --batch --lr
  --n-train --n-val --few-shot-eps --few-shot-steps --precision`. Defaults
  reproduce Phase 0 exactly.
- **`config.json` per output folder.** The experiment **refuses** to
  continue in a folder whose saved settings differ. *Why:* runs are cached
  by name, so a second model size in the same folder would silently reuse
  the first size's results.
- **Validation split** (`*_val.npz`, its own seed, never overlaps
  train/test).
  - `train()` logs the validation NLL alongside the training NLL, so
    overfitting shows as a rising validation NLL.
  - `build_datasets` now rebuilds a cached file whose size differs from
    what's requested.
- **Precision option** (`lcm/train.py`):
  - `fp32` is exact (the default).
  - `tf32` uses NVIDIA tensor cores for matrix multiplies.
  - `bf16` runs the transformer blocks under autocast.
  - The **forecast head always stays fp32**, so the forecast means and
    widths aren't rounded. The attention mask is cast to match bf16 inputs.
- **`report.py`** loads the joint model at the configured size.
- **`orca/pilot.py` + `orca/pilot.sbatch`:**
  - Part 1: step time and peak GPU memory for 1.08M / 8.5M / 28M × fp32 /
    tf32 / bf16 × batch 32 / 128, with projected GPU-hours.
  - Part 2: the 8.5M model trained 1,500 steps in each precision from
    identical starts; validation NLL compared.
  - Run once on an A30 and once on an L40S.

**Tested on the laptop**
- 36/36 tests pass. New in `tests/test_scaleup.py`:
  - 8.5M / 28M parameter counts and forward pass;
  - bf16 autocast on CPU keeps head outputs fp32, with the loss within 0.1
    of exact;
  - **validation leaves training identical** (same seed → identical
    weights);
  - an unknown precision is rejected;
  - the validation split is separate from train, and is rebuilt on a size
    change.
- End-to-end `experiment.py --quick` with a small model (d=64), `--n-val
  16` and short training:
  - all 18 runs completed, with validation NLL logged;
  - the report was written at that size;
  - `config.json` was saved;
  - rerunning with a different width was refused;
  - rerunning with the same settings resumed 18/18 from cache.
- `orca/pilot.py --tiny` runs on the laptop (fp32 only).

**Not tested:** tf32 / bf16 on a real NVIDIA GPU, and actual speeds and
memory. That's what the pilot measures on ORCA.

**Open, to be set from the pilot:** training steps, batch size and
precision for the scale-up.

### 2026-11-20: Scale-up pilot results, and settings decided

**Runs:** `orca/pilot.sbatch` on an A30 (job 271955, 4 min) and an L40S
(job 271956, 2 min). torch 2.15.0+cu132.

**Accuracy (8.5M, 1,500 steps, identical start and batches)**

| Precision | A30 | L40S |
|---|---|---|
| fp32 | −0.999 | −1.003 |
| tf32 | −1.001 | −1.002 |
| bf16 | −1.004 | −1.006 |

Validation NLL; lower is better. Every precision is within ±0.005 of fp32,
far below normal run-to-run variation. **bf16 ran without errors on real
NVIDIA hardware** (first test). *Caveat:* this was a 1,500-step run, not
a full-length one.

**Speed** (seconds per step, batch 32)

| Size | A30 fp32 | A30 bf16 | L40S fp32 | L40S bf16 |
|---|---|---|---|---|
| 1.08M | 0.017 | 0.009 | 0.008 | 0.009 |
| 8.5M | 0.065 | 0.027 | 0.024 | 0.016 |
| 28M | 0.171 | 0.058 | 0.063 | 0.026 |

- bf16 is 2.4–2.9× faster than fp32 on the A30 for 8.5M and 28M.
- The L40S is ~2× faster than the A30 for 28M in bf16.
- **Memory:** at most 10.8 GB (28M, batch 128, fp32), well within the A30's
  24 GB and the L40S's 48 GB.
- **Projected cost:** Stage A comes to ~15–30 GPU-h, down from the earlier
  50–150 GPU-h estimate.

**Decisions (PJ accepted all the recommendations)**
1. **bf16 for all Stage A runs, including a fresh 1.08M baseline**, so every
   size is compared under identical settings. Phase 0's five fp32 seeds
   remain as reference only.
2. **Batch 32 and learning rate 3e-4, as in Phase 0.** Stage A changes only
   model size.
3. **20,000 training steps for every size**, including the 1.08M baseline,
   with 3 seeds. *Why:* at Phase 0's 5,000 steps, the bigger models might
   be undertrained and wrongly show that size doesn't help.
4. **An overfitting check first.** At 20k steps, a specialist sees its 2,000
   episodes ~320 times. The check trains 8.5M and 28M specialists on two
   systems with validation on, before the full launch.
5. **GPUs:** 28M on L40S, 1.08M and 8.5M on A30, at most 8 GPUs at once.
6. **Few-shot:** 256 episodes, 2,000 steps. That's the same ~250 passes over
   the data as Phase 0's 64 episodes × 500 steps.

### 2026-11-20: Scale-up PR B: one Slurm job per model

**Built**
- **`experiment.py` cluster modes:**
  - `--only <tasks>` runs single tasks: `joint`, `specialist_<system>`,
    or `transfer_<system>`, which runs never-seen-it, then fine-tune, then
    from-scratch in one job, since fine-tuning needs the never-seen-it
    model first.
  - `--data-dir` points at a shared data folder.
  - `--prepare-data-only` simulates the data and stops.
  - `--report-only` writes the report once every run exists, and refuses
    otherwise.
  - Training now logs 20 progress points instead of 5, so validation
    curves are readable.
- **Atomic writes:** data files, run results, checkpoints and
  `config.json` are written to a temporary name, then renamed. *Why:*
  parallel jobs share the data folder and must never read a half-written
  file.
- **Stage A scripts:**
  - **`orca/stageA_settings.sh`** holds the single copy of the Stage A
    settings (bf16, 20k steps, batch 32, lr 3e-4, 256 validation and 256
    few-shot episodes, 2k few-shot steps, seeds 0–2) and the size → shape
    map.
  - **`orca/stageA_submit.sh [--check]`** submits:
    - a CPU job for the shared data;
    - an A30 array for 1.08M and 8.5M (at most 6 at once);
    - an L40S array for 28M (at most 2 at once);
    - on a full run, a report job that waits for every task to succeed.

    It **leaves out tasks that already have results**, so rerunning it
    after a failure only resubmits unfinished work. `--check` runs the 4
    overfitting-check specialists in the same folders, so the full run
    reuses them.
  - **`orca/stageA_task.sbatch`**, **`stageA_prep.sbatch`** and
    **`stageA_reports.sbatch`** are the job scripts. Plain scripts are used
    instead of inline `--wrap` commands, which Slurm runs under `/bin/sh`.
  - **`orca/val_curves.py`** shows validation curves and flags overfitting:
    a rise of more than 0.05 NLL after the best point (a judgement call).

**Tested on the laptop**
- 42/42 tests pass. New in `tests/test_stageA_tools.py`: overfitting,
  still-improving and small-wobble verdicts; runs without validation are
  skipped; the size → shape map; transfer tasks produce 3 runs.
- **Simulated end-to-end submit**, in a throwaway repo copy with a
  stand-in `sbatch` that runs jobs immediately, tiny models, 6 steps and
  1 seed:
  - `--check`: 4 tasks, all succeeded.
  - Full run: only the remaining **32 of 36** tasks were submitted (the
    check's 4 were reused), all succeeded, and the report job wrote reports
    for all 3 size folders (18 runs each, bf16 recorded in `config.json`).
  - Resubmit: **0** unfinished tasks; only the reports were regenerated.
- **Bugs found by the simulation (fixed):**
  - The first attempt failed every task. The test copy had no git history,
    so the job's `git log` line (which only prints the code version)
    stopped it under `set -e`. That line is now non-fatal in the task and
    pilot jobs.
  - `val_curves.py` printed steps under 1,000 as "0k", and could repeat
    the last point.

**Not tested:** real Slurm (dependencies, array throttling, `--export`),
real GPUs and real run times. The `--check` launch on ORCA is the first
real test.

### 2026-11-20: Overfitting check: Lorenz96 specialists memorise; more data and early stopping

**Run:** `bash orca/stageA_submit.sh --check`. Data job 271957 (24 s, CPU);
A30 array 271958 (8.5M) and L40S array 271959 (28M); seed-0 specialists for
epidemic and Lorenz96; 2,000 training episodes, 20k steps, bf16. **This was
the first real test of the Stage A Slurm setup, and it worked:** the
dependencies, both arrays and the shared data all behaved as designed.
Results are in `~/lcm-runs/stageA/` on ORCA and are kept as evidence.

**Result** (validation NLL; lower is better)

| Specialist | Best val | Val at 20k | Training NLL at 20k |
|---|---|---|---|
| Epidemic 8.5M | still improving at 20k: −3.96 | | |
| Epidemic 28M | still improving at 20k: −3.995 | | |
| **Lorenz96 8.5M** | −2.14 at 10k | −1.06 | −2.88, still falling |
| **Lorenz96 28M** | −2.06 at 8k | **+5.82** | −3.40, still falling |

**Diagnosis: overfitting, not instability.** The training NLL falls
smoothly to the end while the validation NLL turns up after ~8–10k steps,
which is about 130–160 passes over the 2,000 episodes. The bigger model
memorises more.

**Decisions (PJ accepted all three)**
1. **20,000 training episodes per system** (10×), so 20k steps is about 32
   passes per specialist. This is the planned decision rule ("raise
   episodes if validation shows overfitting"). Data is free from the
   simulators.
2. **Keep the best-validation checkpoint (early stopping).** `train()`
   restores the weights from the logged step with the lowest validation
   NLL, and each run records `best_step`. It's applied identically to every
   size.
3. **Rerun the check with the new settings** before the full launch, in a
   fresh folder: `~/lcm-runs/stageA_n20k/`.

**Note:** Phase 0 had no validation, so some of its runs (80 passes over
2,000 episodes) may have overfitted too. Stage A reruns the 1.08M baseline
under the new settings, so the size comparison is fair either way.

**Built:** `train(..., keep_best=True)`, `best_step` in run results,
`--n-train 20000` and the new folder in `orca/stageA_settings.sh`, and
updated paths in the guide.

**Tested**
- 43/43 tests pass.
- The new early-stopping test feeds a dipping-then-rising validation
  sequence and checks the model ends with the dip's weights. A version of
  the test where the best point happened to be the last step was rejected
  as trivial. The final test **fails when early stopping is switched off**.
- A quick end-to-end run records `best_step` and marks `*best` in the log.

**Not tested:** 20,000-episode data on ORCA (generation time, memory). The
rerun of `--check` is that test.

### 2026-11-20: Overfitting fixed; full Stage A launched; scaling report (PR C)

**Overfitting re-check** (20,000 episodes, best-validation checkpoint;
`~/lcm-runs/stageA_n20k`): all four validation curves **improve to the end
of training**; none rise. Final validation NLL (lower is better):

| Specialist | Before (2,000 episodes) | After (20,000 episodes) |
|---|---|---|
| Lorenz96 8.5M | −1.06 (best −2.14) | **−2.43** |
| Lorenz96 28M | +5.82 (best −2.06) | **−2.46** |
| Epidemic 8.5M | −3.96 | −3.99 |
| Epidemic 28M | −4.00 | −4.05 |

- More data didn't only stop the collapse: both Lorenz96 models now beat
  their earlier *best* points.
- An early hint, not yet a result: 28M edged out 8.5M on both systems.

**Full Stage A launched**, 2026-11-20:
- Data job 272190; A30 array 272191 (70 tasks); L40S array 272192 (34
  tasks); report job 272193. That's 104 tasks; the 4 check runs were reused.
- After submitting, the throttles were changed with `scontrol update ...
  ArrayTaskThrottle` to L40S 3 and A30 5. *Why:* the 28M tasks on L40S were
  the bottleneck (~4 h at 2 at once; ~2.5 h at 3).
- Total stays at 8 GPUs. Briefly 9 were in use, because 6 A30 tasks had
  started before the change; Slurm doesn't stop running tasks.

**Built: `orca/scaling_report.py`** (PR C)
- **Gap** = joint / specialist CRPS, geometric mean over the 8 systems,
  per seed. Reported as mean ± sd per size, plus per-system gaps.
- **Verdicts on the pre-registered criteria**:
  - shrinks: 8.5M ≥ 0.10 below 1.08M, with 2× the seed noise shown
    alongside;
  - closes: ≤ 1.05 at some size;
  - stop: > 1.2 at 28M.
- **Decision: the baseline for the verdicts is the Stage A 1.08M run**
  (same settings), not Phase 0's 1.34 (different precision, steps and data
  size). 1.34 is shown for reference only.
- **Secondary:** zero-shot wins per held-out system; pretraining's few-shot
  advantage; the number of runs whose validation rose after their best
  point.
- **Output:** `SCALING.md` and `scaling.png` (gap vs size; seed dots, mean
  line, the 1.05 and 1.2 lines). It handles partial results: unfinished
  seeds are left out, and verdicts that need missing sizes say "NOT YET".
- `stageA_reports.sbatch` now also runs it. The already-queued report job
  272193 keeps the old script, because Slurm copies scripts at submission.

**Tested**
- 50/50 tests pass. New in `tests/test_scaling_report.py`, on synthetic
  results with exact known gaps:
  - the gap computation;
  - a success case (shrinks, closes at 28M, no stop);
  - a stop case;
  - partial results giving "NOT YET";
  - a missing run leaving that seed out;
  - zero-shot, few-shot and overfitting counts;
  - the markdown and chart being written.
- Ran on the earlier simulated Stage A (real result files from tiny
  models): it reads them correctly.
- Chart checked visually; the line labels were moved so they don't
  overlap seed points.

**Not tested:** the real Stage A results, which are still running.

### 2026-11-20: Stage A result: bigger models did not close the gap (stop criterion met)

**Run:** full Stage A on ORCA. 104 tasks (plus 4 reused from the check):
A30 array 272191 (1.08M and 8.5M), L40S array 272192 (28M), throttled to 5
+ 3 GPUs; report job 272193. **All completed; none failed.** Took ~2.5 h,
free. Settings: bf16, 20k steps, batch 32, 20,000 episodes per system,
best-validation checkpoint, 3 seeds. Results:
[results_stageA/SCALING.md](results_stageA/SCALING.md); the run files are
copied to `results_stageA/` (data and checkpoints stay on ORCA).

**Gap = joint / specialist CRPS, geometric mean over 8 systems**

| Size | Gap mean (sd) | Per seed |
|---|---|---|
| 1.08M | **1.449** (0.016) | 1.463, 1.431, 1.453 |
| 8.5M | **1.540** (0.022) | 1.558, 1.545, 1.516 |
| 28M | **1.517** (0.017) | 1.508, 1.536, 1.506 |

**Verdicts on the pre-registered criteria**
- Gap shrinks by ≥ 0.10 at 8.5M: **NO.** It *grew* by 0.091, about 3× the
  seed noise.
- Gap closes (≤ 1.05): **NO.**
- Stop (> 1.2 at 28M): **YES.** "Capacity is the bottleneck" is not
  supported, so we investigate before scaling further.

**Per system: two opposite stories**

| | Systems | Gap, 1.08M → 28M |
|---|---|---|
| Gap shrinks | Kuramoto, gene network, neurons, epidemic | 1.54 → 1.39, 1.15 → 1.06, 1.25 → 1.16, 1.25 → 1.13 |
| Gap grows | **Lorenz96** | **3.57 → 5.17 (8.5M) → 4.07** |
| Gap grows | **n-body** | **1.38 → 1.72 → 2.26** |
| Gap grows slightly | predator–prey, boids | 1.18 → 1.26, 1.20 → 1.25 |

**Secondary results**
- **Zero-shot:** unchanged at every size (neurons 3/3; epidemic and
  Kuramoto 0/3).
- **Few-shot pretraining advantage:** shrinks for neurons (2.40× → 1.18×),
  holds for epidemic (1.70× → 1.89×), negligible for Kuramoto (~1.05×).
- **Overfitting:** 0 / 0 / 3 of 54 runs per size. The best checkpoint
  covered those 3.
- **Relative to Phase 0:** the 1.08M gap rose from 1.34 to 1.45 under the
  Stage A settings. The specialists gained much more from 10× data and 4×
  steps (e.g. Lorenz96 specialist 0.273 → 0.085) than the joint model did
  (0.349 → 0.304).

**Diagnosis from the existing results (no new compute)**
1. **The joint model does improve with size, just less than the
   specialists.** Geometric-mean CRPS vs 1.08M:

   | | 8.5M | 28M |
   |---|---|---|
   | Joint | ×0.835 | ×0.764 |
   | Specialists | ×0.786 | ×0.730 |

   Lorenz96: joint 0.304 → 0.181, specialist 0.085 → 0.044. n-body: joint
   0.262 → 0.189, specialist 0.189 → 0.084.
2. **The joint models were still improving when training stopped**, more
   so at bigger sizes. Best validation was at the final step in 9/9 joint
   runs. Validation NLL change over the last 5k steps:

   | Size | Joint | Specialists (mean) |
   |---|---|---|
   | 1.08M | −0.085 | −0.065 |
   | 8.5M | −0.145 | −0.092 |
   | 28M | −0.180 | −0.138 |

   *Caveat:* the cosine learning-rate schedule anneals to 0 at the end,
   which produces some late improvement in every run. The schedule is
   identical for both, so the comparison holds.

**Interpretation.** The leading explanation is that **the joint model is
undertrained relative to the specialists**. With equal steps, it gets about
1/8 of the per-system training (~2,500 steps each), and bigger models need
more training. This is consistent with the gap growing with size. Not yet
ruled out: interference between systems, especially the precise continuous
dynamics of Lorenz96 and n-body, and a data format that serves continuous
physics poorly.

**Proposed next test (not yet decided):** train the joint model **8×
longer (160k steps)**, so each system gets the same exposure as a
specialist, at all 3 sizes × 3 seeds. Compare it with the existing 20k-step
specialists.
- Estimated ~9–12 GPU-h on ORCA.
- If the gap then shrinks with size, the bottleneck was training budget,
  not capacity.
- If Lorenz96 and n-body still lag, look at interference or the data
  format.

### 2026-11-20: Longer joint training test set up (8× steps)

**Decision (PJ):** run the proposed test. The joint model is retrained for
**160,000 steps** (8 systems × 20k, so each system gets a specialist's
worth of training) at all 3 sizes × 3 seeds: 9 runs. It's compared with the
existing 20k-step Stage A specialists. Everything else is unchanged (bf16,
batch 32, lr 3e-4 with the cosine schedule stretched over 160k steps,
20,000 episodes, best-validation checkpoint).

**What the answers would mean**
- **The gap now shrinks with size** (the same pre-registered criteria
  apply, judged against the 160k-step 1.08M joint model): the bottleneck
  was the training budget, not capacity.
- **Lorenz96 and n-body still lag:** look at interference between systems,
  or the data format, next.
- **The gap doesn't move:** undertraining wasn't the main cause.

**Built**
- **`orca/stageA_settings.sh`:** `STAGEA_STEPS` and `STAGEA_DATA` can be
  overridden, like `STAGEA_ROOT`. Defaults are unchanged.
- **`orca/stageA_submit.sh --joint-long`:**
  - joint tasks only;
  - 160k steps;
  - results in `~/lcm-runs/stageA_joint160k`;
  - **reuses** the Stage A data folder (identical data);
  - a 3.5 h task time limit, against ~70–80 min expected for 8.5M on an
    A30 and 28M on an L40S.
- **Default GPU limits are now 5 A30 + 3 L40S** (were 6 + 2), matching the
  manual rebalance that sped up Stage A.
- **`orca/scaling_report.py --specialists-from <folder>`:** joint runs come
  from one run; specialists and transfer runs from another. A "Gap with the
  reference run's joint" column shows the 20k-step gaps side by side.

**Tested**
- 52/52 tests pass. New: settings overrides, and a combined report on
  synthetic folders with known gaps.
- **Simulated `--joint-long` submit** (stand-in Slurm, tiny models, 1
  seed):
  - only the 3 joint tasks were submitted, with the step override reaching
    every job, the 5 + 3 limits, and the shared data folder;
  - no failures;
  - the resubmit found nothing to do;
  - the combined report read both runs correctly.
- The normal Stage A report is unchanged.

**Not tested:** the real 160k-step runs (time, and whether 3.5 h is enough
on busy nodes).

**Estimated cost:** ~9 GPU-h; ~1.5–2 h of waiting.

### 2026-11-20: Longer joint training result: the joint model now beats the specialists

**Run:** 9 joint models trained for 160,000 steps (1.08M / 8.5M / 28M × seeds
0–2) on ORCA. Jobs: data 272978, A30 array 272979 (1.08M and 8.5M), L40S
array 272980 (28M). All 9 COMPLETED with no failures or timeouts (checked
with `sacct`). The 1.08M runs took ~29–31 min each on an A30. The other run
times weren't recorded here. Free (ORCA). Report:
[results_stageA_joint160k/SCALING.md](results_stageA_joint160k/SCALING.md)
(generated on ORCA with `--specialists-from ~/lcm-runs/stageA_n20k`, so the
specialists are the 20k-step Stage A ones).

**Headline: gap = joint / specialist CRPS, geometric mean over 8 systems**
(below 1.0 = the joint model is better)

| Size | Gap at 20k steps | Gap at 160k steps (sd over 3 seeds) |
|---|---|---|
| 1.08M | 1.449 | **0.958** (0.007) |
| 8.5M | 1.540 | **0.917** (0.013) |
| 28M | 1.517 | **0.919** (0.013) |

**Pre-registered checks** (judged on the 160k-step runs)
- Gap shrinks (8.5M ≥ 0.10 below 1.08M): **NO**, 0.958 → 0.917 (a 0.040
  drop, about 2× the seed noise). This check was written for a gap well
  above 1. It doesn't fit once the gap has already closed at 1.08M.
- Gap closes (≤ 1.05 at some size): **YES, at all three sizes.**
- Stop (> 1.2 at 28M): **NO.**

**Per system** (gap at 1.08M / 8.5M / 28M)
- **Lorenz96:** 1.29 / 1.01 / 0.97. It was 3.57 / 5.17 / 4.07 at 20k.
- **n-body:** 0.88 / 0.67 / 0.70. It was 1.38 / 1.72 / 2.26 at 20k.
- **Epidemic:** 0.71 / 0.83 / 0.87.
- **The rest are between 0.94 and 1.03.**
- **Both systems that got worse with size at 20k now improve with size.**

**Validation curves** (`orca/val_curves.py`)
- All 9 still had their best validation NLL at the final step (none
  overfitting).
- Final validation NLL (negative log-likelihood of held-out episodes; lower
  is better): 1.08M −2.20, 8.5M −2.44, 28M −2.50. Seeds agree within
  0.005.
- **On NLL, 28M is clearly better than 8.5M**, even though their CRPS gaps
  are tied.
- The learning rate follows a cosine decay to zero, so late improvements
  are always small. The curves still slope down, though (−0.03 over the
  last 24k steps).

**Conclusion**
- **The undertraining hypothesis is supported.** With equal training per
  system (160k/8 = 20k steps, the same as a specialist), one shared model
  beats 8 specialists by about 8% at 8.5M and 28M.
- **Main caveat:**
  - I checked the 72 Stage A specialists (20k steps) in `results_stageA/`
    afterwards, and all 72 had their best validation at the final step, so
    they were still improving too.
  - This is a comparison at **equal per-system training**, not at
    convergence (where both sides are trained until they stop improving).
  - Longer-trained specialists could win back some or all of the gap.
- **The transfer table in the report** is reused from the 20k-step
  reference run, so it isn't new evidence.

**Proposed next test (not yet decided):** train specialists for 160k steps
(8 systems × 3 sizes × 3 seeds = 72 runs). This tests whether the joint
model's win holds when the specialists also get 8× more training.

### 2026-11-20: ORCA compute limits checked

**Why:** before planning bigger jobs (such as 72 specialist runs at 160k
steps), find out what ORCA actually allows. PJ ran the commands below on
ORCA and pasted the output.

**Results**
- **QOS** (`sacctmgr show qos`): only `normal`, with **no caps**. That
  means no limits on GPUs per user, running or queued jobs, or job length.
  Together with the earlier `sacctmgr show assoc` (no account limits),
  Slurm sets **no usage limits** for `pjallen5`.
- **Partitions** (`scontrol show partition`): no partition QOS, unlimited
  nodes. The partitions share nodes, so the GPU counts overlap:

| Partition | Time limit | GPUs | A30 | L40S |
|---|---|---|---|---|
| short | 4 h | 76 | 52 | 24 |
| normal | 1 day | 84 | 64 | 20 |
| long | 7 days | 36 | 36 | **0** |
| osg | 3 days | 24 | 24 | 0 (Open Science Grid) |

- **Priority** (`scontrol show config`): multifactor, but **every weight is
  0** (age, fair-share, job size, partition, QOS).
  - All jobs have equal priority: the queue runs in submission order, with
    backfill.
  - `sshare` shows no fair-share row for PJ, so past usage doesn't lower
    priority.
- **Disk** (`quota -s`): home quota **90 GB soft / 100 GB hard**. 15.6 GB
  used (data, venv, runs).
  - The shared `/home` filesystem is 84% full (1.6 TB free).
  - No `/scratch` workspaces allocated (`ws_list` empty).

**What it means**
- **Jobs over 1 day can't use L40S GPUs** (`long` has none). A 28M run
  longer than 24 h on an L40S would need checkpoint/resume chunks.
- **Tight `--time` limits start sooner via backfill.** The 3.5 h joint-long
  limit (for ~80 min tasks) could be about 2 h next time.
- **The real limits are the written usage policy and courtesy.** Keep the
  self-imposed cap of ~8 GPUs at once (5 A30 + 3 L40S) until PSU's policy
  is checked.
- **Disk:** ~74 GB of headroom before the soft quota. Delete or move old
  `data/` and `checkpoints/` folders under `~/lcm-runs` before large new
  datasets. For big data, use a `/scratch` workspace (`ws_allocate`;
  30-day leases, not backed up).

**Not checked:** PSU's written usage policy for ORCA (ask the admins or
read their usage page).

### 2026-11-20: 160k-step specialist test set up

**Decision (PJ):** run the proposed test. The 8 specialists are retrained
for **160,000 steps** at **1.08M and 8.5M** × seeds 0–2 (48 runs). They're
compared with the existing 160k-step joint models, so both sides get the
same training per system and 8× what Stage A gave them.
- **28M is left out for now:** it tied with 8.5M on the gap, and would add
  ~30 GPU-h. Add it if the 8.5M result is close to a threshold.
- **Everything else is unchanged:** Stage A data (shared folder), bf16,
  batch 32, lr 3e-4 with cosine decay over 160k steps, best-validation
  checkpoint.

**Pre-registered verdict** (gap = 160k joint / 160k specialist CRPS,
geometric mean over 8 systems; seed noise ≈ 0.01), judged per size, with
8.5M as the headline:
- **Joint still wins:** gap ≤ 0.97.
- **Tie:** 0.97 < gap ≤ 1.03. Sharing costs nothing, which still matters
  for transfer.
- **Specialists win:** gap > 1.03. The earlier win was mostly a
  training-length effect; look at interference between systems next.

**Built**
- **`orca/stageA_submit.sh --specialists-long`:**
  - specialist tasks only, 160k steps;
  - results in `~/lcm-runs/stageA_spec160k`, reusing the Stage A data;
  - 8.5M on A30s (same GPU type as its joint model), 1.08M on L40Ss;
  - 3 h default task limit.
- **`TASK_TIME` can be overridden** for any mode (e.g. `TASK_TIME=02:00:00`),
  so the limit can be tightened once the 8.5M run time is known.
- **Bug found and fixed while testing:** in the first version, the default
  2 h limit was set before the mode, so the longer per-mode limits were
  ignored. The joint-long run used the old script and wasn't affected.
- **`orca/convergence_report.py`:**
  - joint from `stageA_joint160k`, specialists from `stageA_spec160k`;
  - the verdict per size, the per-system gaps, the gap against the 20k
    specialists for reference;
  - how much each specialist improved from 20k to 160k steps;
  - overfitting / still-improving counts for the specialists;
  - writes `CONVERGENCE.md` into the specialists folder.

**Tested**
- **65/65 tests pass**, with 13 new ones:
  - report thresholds, gaps on synthetic folders, unfinished seeds, sizes
    without specialists, curve counts;
  - the submit mode with a stand-in `sbatch` (48 tasks split 24/24, the
    right sizes and GPU types, skipping finished runs, per-mode and
    overridden time limits).
- **Tiny end-to-end run on the laptop:** a real joint run, 8 long and 8
  short specialists (tiny model, 80 and 10 steps), then the report. It
  completed and the report rendered.
- **The report on real files** (20k specialists standing in for the 160k
  ones) reproduces the known 1.08M gap of 0.958.

**Not tested:** the real ORCA runs, or the actual time per 8.5M specialist
task on an A30.

**Estimated cost:** ~40 GPU-h (24 × ~1.25 h on A30, 24 × ~0.4 h on L40S),
about 6 h of waiting. Free.

### 2026-11-21: 160k-step specialist result: the specialists win (correction)

**Correction to the 2026-11-20 entry "Longer joint training result: the
joint model now beats the specialists":**
- **That headline was wrong.** The joint model beat specialists that were
  themselves undertrained (20k steps, all still improving).
- **With both sides trained for 160k steps, the specialists win at both
  sizes tested.**
- The caveat in that entry was the deciding factor. The 2026-11-20 entry
  is left as written.

**Run:**
- 48 specialist runs, 160k steps each: 8 systems × 1.08M and 8.5M × seeds
  0–2. All 48 COMPLETED.
- **8.5M:** A30 array 273515, 5 at a time, **1 h 14–15 min** per run.
- **1.08M:** planned for L40Ss (array 273516), but **all six L40S nodes
  were out of service** (orcaga02, 03, 05 and 06 down after failed
  reboots; 01 and 04 drained). The array was cancelled before any task
  started and resubmitted on A30s (array 273522, 3 at a time, 1 h limit):
  **26.7–27.1 min** per run. This matches where the 1.08M joint models
  ran.
- Time limit: `TASK_TIME=02:00:00`, set from the measured 1 h 17 min of
  the 8.5M joint runs.
- **~40.6 GPU-h in total**, about 6.5 h of waiting. Free.
- Report:
  [results_stageA_spec160k/CONVERGENCE.md](results_stageA_spec160k/CONVERGENCE.md).
  Reproduced on the laptop from the copied results with identical gaps.

**Headline:** gap = 160k joint / 160k specialist CRPS (geometric mean over
8 systems)

| Size | Gap vs 20k specialists (2026-11-20) | Gap vs 160k specialists (sd) | Pre-registered verdict |
|---|---|---|---|
| 1.08M | 0.958 | **1.289** (0.021) | Specialists win |
| 8.5M | 0.917 | **1.079** (0.005) | Specialists win |

**Per system at 8.5M**
- Near ties: predator-prey 1.01, gene networks 1.01, neurons 1.02, boids
  1.03, Lorenz96 1.03.
- Losses: Kuramoto 1.10, epidemic 1.11, **n-body 1.36**.
- At 1.08M every system loses, and Lorenz96 is worst (2.58).

**What the specialists gained from 8× training** (160k / 20k specialist
CRPS)
- n-body 0.49 at 8.5M; epidemic 0.63 / 0.75; Lorenz96 0.50 at 1.08M.
- The rest 0.78–1.00.

**Specialist validation curves**
- **1.08M:** 15 of 24 still improving at the end, 3 overfitting. n-body
  peaked at 64k–96k steps.
- **8.5M:** **18 of 24 overfitting**. The best checkpoints were at 40k–128k
  steps for every system except epidemic (160k). With 20,000 episodes of
  one system, an 8.5M specialist has learned all it can by about 50k–100k
  steps.
- **By contrast, all 9 joint models were still improving at 160k** (see the
  2026-11-20 entry).

**What it means**
- **Sharing one model across 8 systems costs accuracy on those systems at
  these sizes:** 29% at 1.08M, 8% at 8.5M. It hasn't been shown to help
  forecasting on systems the model was trained on.
- **The cost shrinks fast with size: 1.289 → 1.079.** That's a drop of
  0.21 with seed sd ≤ 0.02. Under fair training, this clears Stage A's
  pre-registered "gap shrinks" bar (≥ 0.10), which the undertrained Stage A
  runs missed. That bar was set for the Stage A comparison, so this is an
  observation, not a pre-registered pass.
- **The two sides are in different states at 8.5M:**
  - specialists are data-limited: they overfit, and more steps won't help;
  - the joint model is still improving.

  More training or a bigger joint model could narrow the gap further.
- **Undertraining hypothesis, revised:** the joint models *were*
  undertrained at 20k steps, but so were the specialists. Training both
  longer helped the specialists more at these sizes.
- **The case for one model now rests on two things:**
  - the size trend (does the gap reach ≤ 1.03 at 28M?);
  - transfer to new systems, where pretraining lowers few-shot error
    1.7–1.9× on epidemics and 1.2–2.4× on neurons (smaller at bigger
    sizes), and barely on Kuramoto (Stage A, 20k-step runs).

**Proposed next test (not yet decided):** 160k-step specialists at 28M
(24 runs), compared with the existing 28M joint models (160k).
- This tests whether the gap keeps falling (1.29 → 1.08 → ?).
- **It must run on A30s while the L40S nodes are down.** The 28M run time
  on an A30 is unknown and may exceed 2 h, so time one run first.

### 2026-11-21: 28M specialist test set up (on A30s)

**Decision (PJ):** run the proposed test. 8 specialists × **28M** × seeds
0–2 (24 runs), 160k steps each. They're compared with the existing 160k-step
28M joint models.
- **Question:** does the gap keep falling with size (1.289 at 1.08M →
  1.079 at 8.5M → ?).
- **Verdict:** the same pre-registered thresholds as the 1.08M / 8.5M
  runs: joint still wins ≤ 0.97, tie up to 1.03, specialists win above.
- **The size trend is read alongside it:** a 28M gap near 1.03 or below
  would mean size alone closes the gap at this data scale.

**Hardware:** all six L40S nodes were out of service on 2026-11-21, so this
runs on **A30s, 8 at a time**. That's the whole 8-GPU cap, since no L40S
can be used.
- From the pilot (0.058 s/step for 28M bf16 on an A30) and the 8.5M runs
  matching their pilot estimate, each run should take **~2.6–2.7 h**.
- Time limit 3.5 h (the `short` partition's maximum is 4 h).
- ~64 GPU-h, about 8 h of waiting.
- **Caveat:** the 28M joint models ran on L40Ss. The pilot found bf16
  accuracy differs by ≤ 0.005 NLL between the two GPU types, far below
  seed noise.

**Built:** `orca/stageA_submit.sh` takes environment overrides:
- `STAGEA_A30_SIZES` / `STAGEA_L40S_SIZES` (sizes per GPU type; empty =
  none);
- `A30_MAX` / `L40S_MAX` (tasks at once);
- an unknown size is refused before anything is submitted.
- Defaults are unchanged. Results go to the same
  `~/lcm-runs/stageA_spec160k` folder, so `orca/convergence_report.py`
  picks up 28M with no changes.

**Tested:**
- 67/67 tests pass. New: 28M on A30 only (24 tasks, 8 at a time, a 3.5 h
  limit, no L40S array), and refusing an unknown size.
- The existing submit tests confirm the defaults are unchanged.

**Not tested:** the real 28M run time on an A30.

### 2026-11-21: 28M specialist result, and a correction about "equal training"

**Run:** 24 specialist runs, 28M, 160k steps, seeds 0–2.
- A30 array 274158, 8 at a time; the L40S nodes were still down.
- All 24 COMPLETED in **2 h 40 min – 2 h 42 min** each (0.060 s/step,
  against the pilot's 0.058).
- ~64.5 GPU-h, ~8.2 h of waiting. Free.
- Report:
  [results_stageA_spec160k/CONVERGENCE.md](results_stageA_spec160k/CONVERGENCE.md).
  The 28M row was reproduced exactly on the laptop.
- The 28M task list is saved as `tasks_specialists-long-28M_a30.txt`. The
  submit script had overwritten the 8.5M / 1.08M lists on ORCA, and the
  committed copies were restored.

**Headline:** gap = 160k joint / 160k specialist CRPS

| Size | Gap (sd) | Pre-registered verdict |
|---|---|---|
| 1.08M | 1.289 (0.021) | Specialists win |
| 8.5M | 1.079 (0.005) | Specialists win |
| 28M | **1.042** (0.017) | **Specialists win, narrowly** |

- **28M is just above the 1.03 tie line.** Seed 0 (1.028) is in the tie
  range on its own, and the mean is about one standard error above the
  line.
- **The size benefit flattens:** 1.08M → 8.5M cut the gap by 0.21;
  8.5M → 28M (3.3× more parameters) cut it by 0.04.

**Per system at 28M**
- Ties or wins on **6 of 8**:
  - **Lorenz96 0.95** (the joint model beats its specialist);
  - Kuramoto 0.99, gene networks 0.99, boids 1.00, predator-prey 1.01,
    neurons 1.01;
  - geometric mean of these six ≈ 0.99.
- **The whole remaining gap is n-body (1.31) and epidemic (1.11)**, which
  didn't improve with size (n-body 1.36 → 1.31, epidemic 1.11 → 1.11 from
  8.5M to 28M).

**Specialist validation curves at 28M**
- 20 of 24 overfit; their best checkpoints were at 32k–88k steps.
- **Exceptions:**
  - **epidemic peaked at the final step (160k) at all three sizes:** those
    specialists are still improving, not at a ceiling;
  - one n-body run peaked at 160k (the others at 88k).
- **n-body and epidemic are the two systems that gained most from 8×
  training** (CRPS × 0.49–0.78), and they need the most training steps to
  learn.

**Correction to the 2026-11-20 entry "160k-step specialist test set up"**
(and to the framing in the 2026-11-21 specialist entry):
- **What that entry said:** 160k-step specialists give "both sides the
  same training per system". **That was wrong.**
- **Training per system:** the joint model's 160k steps are shared by 8
  systems (~20k steps per system), while each specialist gets 160k steps
  on its own system.
- **Compute:** the 8 specialists together use **8× the compute** of one
  joint model.
- **Equal compute per system** is the 2026-11-20 comparison (joint 160k
  vs specialists 20k). There the **joint model wins** (gap 0.958 / 0.917 /
  0.919).
- **The 160k-specialist comparison** is joint at equal steps per *model*
  against specialists trained to (nearly) their best. There the specialists
  win: by 29% at 1.08M, 8% at 8.5M, **4% at 28M with 1/8 of the compute**.
  The joint models were all still improving.
- The earlier entries are left as written.

**What it means**
- **One shared 28M model is within 4% of 8 fully trained specialists** on
  their own systems, using 1/8 of their compute. It matches or beats them
  on 6 of 8 systems.
- **The leading explanation for the rest** is that n-body and epidemic get
  too little training inside the joint model (~20k steps each, against the
  88k–160k their specialists needed), rather than too little capacity.
  This is a hypothesis, not tested yet.

**Proposed next test (not yet decided):** train the joint model **4× longer
(640k steps, ~80k per system)** at 8.5M and 28M, 3 seeds each.
- If n-body and epidemic catch up, the gap should close.
- **8.5M:** ~5 h per run on an A30. **28M:** ~11 h, which needs the
  `normal` partition (1-day limit).
- ~47 GPU-h in total.

### 2026-11-21: n-body / epidemic test set up (two joint arms at 8.5M)

**Context:** at 28M the joint model matches 160k-step specialists on 6 of
8 systems. The remaining gap is n-body (1.31) and epidemic (1.11).
**Hypothesis:** those two get too little training inside the joint model.
- Each system gets ~20k steps' worth of the joint model's 160k.
- The n-body and epidemic specialists kept improving until 88k–160k steps.

**Options discussed with PJ:**
1. two cheap arms at 8.5M, then move to Phase 1;
2. skip the test and start Phase 1 planning;
3. a 640k-step joint model at 8.5M and 28M (~47 GPU-h, 11 h jobs with no
   resume).

**Decision (PJ): option 1.**

**Design** (8.5M, seeds 0–2, everything else as Stage A; compared with the
160k-step specialists and with the 160k joint model)
- **Arm A, longer:** joint at **640k steps** (~80k per system).
  - ~5.1 h per run on an A30, so it uses the `normal` partition with a 7 h
    limit.
  - Results in `~/lcm-runs/stageA_joint640k`.
- **Arm B, reweighted:** joint at 160k steps, with **n-body and epidemic
  sampled 2.5× as often**.
  - Their batch share goes from 12.5% to ~22.7% each; the other six drop
    from 12.5% to ~9.1%.
  - Results in `~/lcm-runs/stageA_jointw160k`.
- **Cost:** ~19 GPU-h, ~5.2 h of waiting (both arms at once, 6 A30s).

**Pre-registered hypothesis check** (per arm; gaps against the 160k
specialists, "before" = the 160k joint model at 8.5M: n-body 1.36,
epidemic 1.11)
- **Supported:** n-body gap below 1.15 **and** epidemic below 1.05, **and**
  no other system's gap more than 0.03 above its 160k-joint value.
- **Rejected:** the n-body and epidemic gaps each fall by less than 0.05.
- **Mixed:** anything else.
- If rejected in both arms, the next suspects are interference between
  systems, or the data format and normalization for n-body and epidemic.

**Built**
- **Per-system validation logging:**
  - `train(..., val_log=[])` records each system's validation NLL at every
    logged step;
  - `experiment.py` saves it as `val_by_system` in every run file;
  - the best-checkpoint rule still uses the average, as before.
- **Weighted sampling:**
  - `MixedSampler(datasets, weights)` and `experiment.py
    --system-weights nbody=2.5,epidemic=2.5`, applied to the joint model
    only;
  - recorded in `config.json`, so the settings guard refuses to mix
    weighted and unweighted runs in one folder;
  - **without weights the random draws are identical to before,** so
    earlier runs stay reproducible;
  - unknown systems and non-positive weights are refused.
- **Submit script:**
  - modes `--joint-640k` and `--joint-weighted`;
  - a `PARTITION` setting (`normal` for the 640k arm);
  - `STAGEA_WEIGHTS` reaches every job through `orca/stageA_settings.sh`.
- **`orca/convergence_report.py`:**
  - `--compare-joint` adds the hypothesis check and the per-system gaps
    before and after;
  - a table of the step where each system's validation NLL was best;
  - `--out` chooses where `CONVERGENCE.md` is written;
  - the title changed to "Joint models vs 160k-step specialists"
    (it said "equal training", the wording corrected earlier today).

**Tested**
- **78/78 tests pass**, with 11 new ones:
  - weighted draws in proportion (3× weight → ~3× draws);
  - unweighted draws unchanged from the old code;
  - bad weights refused;
  - per-system validation log contents;
  - both submit modes (partition, time limit, weights reaching the jobs);
  - the hypothesis check (supported, rejected, mixed);
  - the report with `--compare-joint`, `--out` and validation peaks.
- **Two tests were updated:**
  - the early-stopping test now stubs the per-system validation function;
  - the 28M submit test's expected `sbatch` arguments now include the
    partition.
- **Tiny end-to-end run on the laptop:** a weighted joint run saved its
  weights and 20 per-system validation entries; the report rendered every
  section; a misspelled system was refused; and the guard refused to reuse
  a weighted folder without weights.
- **Old result folders** (config without `weights`) are still accepted.
  A step-display bug ("0k" for steps under 1,000) was found and fixed.

**Not tested:** the real runs on ORCA, or queue times on `normal`.

### 2026-11-21: n-body / epidemic test not run; Phase 1 next

**Decision (PJ):** don't run the two-arm test (640k-step and reweighted
joint models at 8.5M). Move on to planning Phase 1 (scale-up to real data)
instead.
- *Why:* the simulated-systems question is mostly answered. At 28M, one
  joint model is within ~4% of 8 fully trained specialists with 1/8 of the
  compute. Explaining the last 4% matters less than testing the idea on
  real data.

**Kept (PR #22, merged):** per-system validation logging, and weighted
sampling (`--system-weights`).
- Both are expected to be needed in Phase 1, where real datasets differ in
  size and difficulty.
- The `--joint-640k` and `--joint-weighted` modes remain, unused.

**Open question, not answered:** why n-body (gap 1.31 at 28M) and epidemic
(1.11) lag the specialists. The leading hypothesis (too little training
per system inside the joint model) is untested.

### 2026-11-21: Phase 1 plan; first dataset (flu) set up

**Question:** does pretraining on the 8 simulated systems help forecast a
**real** system, especially when real data is scarce?

**Decision (PJ):** set up tests for four real datasets and run them one at a
time.
- The test code is shared; each dataset gets its own loader, built and run
  in turn (each needs its data inspected first).
- The success bar and model sizes are the ones proposed below. PJ didn't
  change them.

| Order | Dataset | Fits as | Closest simulator | Access (checked 2026-11-21) |
|---|---|---|---|---|
| 1 | US flu (CDC ILINet wILI), 10 HHS regions, weekly | 10 entities × 1 feature; graph = shared borders | Epidemic | Delphi Epidata API, public US government data. **Set up.** |
| 2 | Allen Brain Observatory 2-photon (ΔF/F) | 10–12 neurons × 1 feature | Neurons | NWB files via AllenSDK or public AWS bucket; Allen Institute terms of use |
| 3 | Baboon troop GPS (Crofoot et al. 2015, Movebank) | up to 12 animals × x, y, vx, vy | Boids | Movebank Data Repository, CC0. Sampling rate to confirm |
| 4 | Power-grid frequency (KIT database) | 4 synchronized sites, 1 s | Kuramoto | Database of 17 locations; the download link and licence still need checking |

ΔF/F is the change in a neuron's fluorescence relative to its baseline,
a proxy for its activity.

**Design (same for every dataset)**
- **Splits:** by time (train earliest, then validation, then test), so
  nothing is learned from the period being tested. Episodes are 64-step
  windows (48 history + 16 forecast), entirely inside one split, with no
  missing values.
- **Regimes:**
  - **small:** a short training range;
  - **full:** all training data.

  Both use the same validation windows (best checkpoint kept) and the same
  test windows.
- **Models:**
  - **from scratch** (lr 3e-4);
  - **fine-tuned** from the 160k-step joint checkpoint of the same size and
    seed (lr 1e-4);
  - both at 8.5M and 28M, seeds 0–2, 5,000 steps, batch 32, bf16.
- **Baselines:**
  - persistence (the last value);
  - seasonal-naive (the value one period earlier), when the dataset has a
    period.
- **Metric:** CRPS on test windows in the model's normalised units (each
  window normalised with its own history). For a point baseline, CRPS
  equals the mean absolute error.

**Pre-registered verdict** (small-data regime, per size; all four must
hold):
- **Pretraining helps:** fine-tuned CRPS ≤ 0.90 × from-scratch (mean over
  seeds).
- **Beats persistence.**
- **Beats seasonal-naive** (if the dataset has a period).
- **Calibrated:** the 90% range holds the truth 80–95% of the time.
- The full-data regime is reported without a verdict.

**Flu specifics**
- **Data:** 1,259 weeks, 2002w40–2026w45, no gaps; earlier years have
  summer gaps. Committed as `data/real/flu_hhs_wili.csv` (110 KB), with
  the source in `data/real/README.md`.
- **Graph:** HHS regions that share a land border (16 pairs).
- **Splits** (by flu season, week 40 to week 39):
  - train 2002–03 to 2012–13 (11 seasons, 511 windows);
  - small train = the last 3 of those (2010–11 to 2012–13, 93 windows);
  - val 2013–14 and 2014–15 (42 windows);
  - test 2015–16 onward (517 windows; includes the 2020–21 COVID season
    with almost no flu).
- **Period:** 52 weeks.
- **Baselines** (measured on the laptop): persistence **0.593**,
  seasonal-naive **0.469**.
  - "Same week last year" is a strong bar, which makes this a fair test.

**Built**
- **`lcm/real.py`:** windows, the seasonal baseline, point-forecast CRPS,
  the flu loader and graph.
- **`phase1.py`:** one run per call (baselines, scratch or finetune);
  finished runs are skipped.
- **`phase1_report.py`:** tables and the verdict.
- **`orca/phase1.sbatch`:** an array over sizes; refuses to run if a
  pretrained checkpoint is missing.

**Bugs found while building**
- The seasonal baseline first wrote lagged values into one shared array,
  so overlapping windows corrupted each other's history. Caught by an
  assertion; each window is now built separately, and a test covers it.
- One of my own tests had the gap at the wrong step. The test was fixed,
  not the code.

**Tested**
- **89/89 tests pass**, 11 of them new: windows and gaps, entity limits,
  seasonal lag and overlap, point CRPS, the flu loader (shape, graph,
  split boundaries, 93 small windows), and the report verdict
  (pass/fail cases).
- **A dry run of `orca/phase1.sbatch` on the laptop:**
  - 1.08M, 4 steps, random stand-in checkpoints, stand-ins for `module` and
    `nvidia-smi`;
  - all 14 result files written (2 baselines + 12 runs) in ~8 min on MPS;
  - the report and verdict rendered;
  - a resubmit skipped all 14.

**Not tested:** real training, or the real pretrained checkpoints on ORCA
(the job checks they exist).

### 2026-11-21: Phase 1, flu result: no benefit from pretraining; overconfident forecasts

**Run:** job 274490 on ORCA, 2 A30 array tasks on orcaga09. Both
COMPLETED:
- 8.5M in 33 min (2.7 min per run);
- 28M in 1 h 10 min (5.7 min per run).

Free. Results copied to [results_phase1/](results_phase1/), with the report
at [results_phase1/flu_PHASE1.md](results_phase1/flu_PHASE1.md).

**Headline (test CRPS, normalised units; mean of 3 seeds)**

| Regime | Size | From scratch | Fine-tuned | Ratio | Coverage scratch / fine-tuned |
|---|---|---|---|---|---|
| small (93 windows) | 8.5M | 0.303 | 0.288 | 0.952 | 0.60 / 0.53 |
| small | 28M | 0.309 | 0.320 | 1.035 | 0.57 / 0.46 |
| full (511 windows) | 8.5M | 0.284 | 0.291 | 1.024 | 0.67 / 0.61 |
| full | 28M | 0.288 | 0.309 | 1.071 | 0.68 / 0.58 |

Baselines: persistence 0.593, seasonal-naive 0.469.

**Pre-registered verdict:** **FAIL at both sizes.**
- **Pretraining helps:** NO. The 8.5M ratio is 0.952, but the seed spread
  is ±0.019, so it's within noise; 28M is 1.035.
- **Beats persistence and seasonal-naive:** yes, by a wide margin.
- **Calibrated:** NO (46–53%).

**Findings**
- **The architecture forecasts real flu well:** 35–40% lower CRPS than
  "same week last year", with or without pretraining, from 3 seasons of
  training data.
- **No transfer benefit from the simulators.** Fine-tuned is equal within
  noise, or slightly worse, especially with full data (up to +7% at 28M).
  This is the dataset with the closest simulator match (epidemic).
- **28M is no better than 8.5M** on this much data.
- **Both kinds of model are overconfident.** The 90% range holds the truth
  only 41–77% of the time; fine-tuned models are worse than from-scratch.
  More data helps a little.

**A flaw in the test setup found afterwards (the verdict above stands as
recorded):**
- Validation is checked every 250 steps (5,000 / 20).
- **All 12 fine-tuned runs had their best validation at step 250, the
  first check**, so their true best was probably earlier and was never
  seen.
- From-scratch runs peaked at 500–1,250 steps, which suits that spacing.
- The pretrained model before any fine-tuning (step 0) wasn't evaluated
  either.
- So the comparison may understate what pretraining does: **it isn't a
  clean test of transfer.**

**Hypotheses (untested)**
- **Lack of transfer:**
  - the simulator has no seasons, reporting changes or COVID-style shocks;
  - fine-tuning quickly overwrites what was pretrained.
- **Overconfidence:**
  - the test period (2015–2026, including COVID and the change in what
    ILINet counts afterwards) differs from the validation seasons
    (2013–2015);
  - the models overfit to a few seasons.

**Proposed follow-up (not yet decided)**
1. **Rerun flu with a finer validation grid:**
   - every 25 steps over the first 1,000 steps;
   - also evaluate step 0 (pretrained, no fine-tuning);
   - save the chosen models.
2. **Calibration diagnostics:** coverage per test season (pre- vs
   post-2020) for both kinds of model.

About 1 GPU-h. Report it as a follow-up next to the pre-registered result,
not in place of it.

### 2026-11-21: Flu rerun set up with dense validation (before neurons)

**Decision (PJ):** rerun flu with the validation fix before moving on to
neurons.
- *Why:* in the first flu run, all 12 fine-tuned models peaked at the first
  check (step 250), so the comparison may have missed fine-tuning's best
  point. The same settings would affect every later dataset.

**What changes (applied equally to from-scratch and fine-tuned runs):**
- **Validation steps:** step 0, every 25 steps up to 1,000, then every 250
  (57 checks instead of 20). Step 0 can be the checkpoint kept, so a
  fine-tuned model is never forced to train at all.
- **Fine-tuned runs record the pretrained model's test scores before any
  fine-tuning** (`test_step0`, the zero-shot score).
- **Every run records each test window's CRPS and 90% coverage,** plus
  the forecast-start week, for coverage by season.
- **Results go to `~/lcm-runs/phase1_v2`;** the first run stays in
  `~/lcm-runs/phase1` and in [results_phase1/](results_phase1/).
- **Everything else is unchanged:** splits, regimes, sizes, seeds, 5,000
  steps, learning rates, and the verdict criteria.

**Which verdict counts:**
- The rerun's verdict will be the **flu result going forward**, because it
  fixes a measurement flaw that hit only the fine-tuned side.
- This was decided **before seeing any rerun results.**
- The first run's FAIL stays in the log as recorded.

**Also reported (no pass/fail):**
- the zero-shot score;
- the best-step distribution;
- coverage by flu season (to check whether overconfidence is concentrated
  in the COVID and post-COVID seasons).

**Built**
- **`train(..., eval_at=[...])`:** explicit validation steps, including
  step 0. The default `log_every` spacing is unchanged, and a test checks
  that.
- **`forecast_metrics(..., per_window=True)`.**
- **`phase1.py`:** `--dense-until` / `--dense-every` / `--every`.
- **`phase1_report.py`:** new columns (no fine-tuning, scratch coverage,
  best steps) and the coverage-by-season table. Older result files without
  these fields still render.

**Tested**
- **93/93 tests pass**, 4 new:
  - explicit validation steps, with step 0 kept when it's best;
  - the default schedule unchanged;
  - per-window metrics averaging to the totals;
  - report season coverage and step 0.
- **Laptop dry run** (1.08M, 120 steps, flu small):
  - validation ran at 0, 25, 50, 75, 100 and 120;
  - the step-0 score was recorded;
  - per-window coverage for all 517 test windows;
  - the report showed the season table (forecast starts from 2016w36 to
    2026w30).
- Rendering the old `results_phase1` report gave the same numbers.

**Not tested:** the real rerun.

**Estimated cost:** about 40 min (8.5M) and 80 min (28M) on A30s,
~2 GPU-h. Free.

### 2026-11-21: Flu rerun result (dense validation): FAIL, small but consistent gain from pretraining

**Run:** job 274518 on ORCA (A30, orcaga09). Both tasks COMPLETED:
- 8.5M in 36 min;
- 28M in 1 h 19 min (a few minutes more than the first run, because of the
  extra validation checks).

Free. Results:
[results_phase1_v2/](results_phase1_v2/), report
[results_phase1_v2/flu_PHASE1.md](results_phase1_v2/flu_PHASE1.md). This is
the flu result going forward (decided before the rerun; see the previous
entry). Reproducibility check: same seed, same validation NLL at step
1,250 as the first run (0.959).

**Headline (test CRPS, mean ± sd over 3 seeds)**

| Regime | Size | Scratch | Fine-tuned | Ratio | Coverage scratch / fine-tuned | Best step scratch / fine-tuned |
|---|---|---|---|---|---|---|
| small | 8.5M | 0.294 ± 0.004 | **0.281 ± 0.002** | **0.954** | 0.62 / 0.70 | 425–550 / 75 |
| small | 28M | 0.292 ± 0.014 | 0.309 ± 0.008 | 1.060 | 0.59 / 0.63 | 375–550 / 50–75 |
| full | 8.5M | 0.266 ± 0.010 | 0.256 ± 0.010 | 0.961 | 0.71 / 0.76 | 900–950 / 100–125 |
| full | 28M | 0.272 ± 0.016 | 0.260 ± 0.005 | 0.958 | 0.69 / 0.72 | 750–875 / 100–125 |

- **Baselines:** persistence 0.593, seasonal-naive 0.469.
- **No fine-tuning (pretrained on simulators only):**
  - 8.5M 0.492 (0.482–0.503), 28M 0.498 (0.489–0.515);
  - coverage 0.45–0.52.

**Pre-registered verdict: FAIL at both sizes.**
- **Pretraining helps (≤ 0.90):** NO.
  - 8.5M small 0.954. The gain is small but reliable: the difference is
    0.013 with seed sd ≤ 0.004.
  - 28M small 1.060.
- **Beats persistence and seasonal-naive:** yes.
- **Calibrated:** NO (0.70, 0.63).

**Findings**
- **The coarse validation in the first run was a real flaw.**
  - Fine-tuned models now peak at steps 50–125, against the step 250 they
    were forced to before.
  - Both sides improved: 8.5M small went 0.303 → 0.294 for scratch and
    0.288 → 0.281 for fine-tuned.
- **Simulator pretraining gives a small, consistent accuracy gain:**
  - ~4–5% in 3 of 4 cases;
  - reliable only at 8.5M small; the full-data gains are within noise;
  - 28M small is worse.
  - The best model overall is fine-tuned 8.5M on full data (0.256), 45%
    below seasonal-naive.
- **Some genuine transfer with no flu training:** the simulator-only model
  beats persistence by ~17% (0.49 vs 0.59). It doesn't beat seasonal-naive
  (0.47), because it knows nothing about flu seasons.
- **Overconfidence is concentrated in unusual seasons.**
  - Full data, pre-COVID seasons (2015–17): coverage 0.83–0.90.
  - Worst seasons:
    - **2019–20** (an early influenza B wave, then COVID from March 2020):
      0.50–0.69;
    - **2021–22** (a late, atypical post-COVID season): 0.40–0.63.
  - More data raises coverage (small 0.59–0.70 → full 0.69–0.76).
- **Fine-tuned models are better calibrated than from-scratch ones in the
  unusual seasons** (not pre-registered).
  - Full data, 2019–20: 0.63–0.69 vs 0.50–0.51; 2025–26: 0.65–0.69 vs
    0.56–0.59.
  - This holds at both sizes.

**Correction of a hypothesis stated in conversation (not previously
logged):**
- I suggested the simulators might *cause* the overconfidence, because the
  simulator-only model is already overconfident (0.45–0.52).
- The rerun goes against that: fine-tuned models end up *better*
  calibrated than from-scratch ones. The overconfidence fits better with
  little training data plus seasons unlike the training period.

**Proposed for the next datasets (not yet decided):**
- **Keep the dense validation.** Add **early stopping**: stop once
  validation has been worse than its best for a set number of checks.
  From-scratch runs spend most of their 5,000 steps overfitting after
  their best point.
- **Possible later variant:** pretrain on other *real* epidemic data
  (WHO FluNet, US state-level ILINet, COVID/RSV) instead of, or as well as,
  the simulators.

### 2026-11-22: Early stopping and data cards (groundwork before Tycho and neurons)

**Decision (PJ):** do this small groundwork step first. The plan after it:
a Tycho real-data pretraining experiment on flu (8.5M), then neurons.

**Early stopping**
- **Rule:** `train(..., patience=N)` stops once N validation checks in a
  row haven't beaten the best so far. The best weights are kept as before.
  `phase1.py --patience`, **default 12** (0 = never stop). Each result
  records `stopped_at`.
- **Choosing N:** I replayed the 24 recorded flu-rerun validation curves
  (`results_phase1_v2`) under each rule:

| Patience | Kept checkpoint would change | Steps saved (mean / min) |
|---|---|---|
| 5 | 8 of 24 runs | 92% / 82% |
| 8 | 3 of 24 | 88% / 55% |
| **12** | **0 of 24** | **79% / 30%** |

- **12 reproduces every flu-rerun selection exactly,** at about a fifth of
  the training cost. It was chosen on validation curves only (no test
  data). Other datasets may need a different value; each run's
  `stopped_at` and `best_step` show it.
- **Applies only to `phase1.py`.** Stage A (`experiment.py`) is unchanged.

**Data cards**
- **`data/real/CARD_TEMPLATE.md`**, to fill in before training on any new
  real dataset. Sections:
  - source and licence (can the data go in this public repo?);
  - sensitivity (people, vulnerable species or sites);
  - leakage audit (split, overlap with pretraining data, correlated outside
    data, cutoff);
  - format choices (entities, features, time step, gaps, graph);
  - measurement quirks;
  - baselines;
  - size and storage.
- **`data/real/flu_CARD.md`** filled in after the fact.
- **Leakage note recorded there:** any real-data pretraining must end
  before 2015w40, because state-level ILINet, other countries' flu and COVID
  data all carry test-period information.
- **Project `CLAUDE.md`** gains a rule: a data card, and a licence check
  before committing data, for every new real dataset.

**Observation (one seed, not pre-registered):**
- While testing on the laptop, a **tiny model (d = 32, 1 layer, 22,856
  parameters)** trained from scratch on flu (small regime, 3,000 steps)
  reached test CRPS **0.290**, about the same as the 8.5M models (0.281–0.294).
- **Implication:** the 8.5M and 28M models may be far bigger than flu needs.
  Model size should probably be chosen per dataset, and a small model should
  be one of the baselines. Worth checking with seeds before relying on it.

**Tested**
- **94/94 tests pass.** New: patience stops after 3 checks without
  improvement and keeps the best weights.
- **Laptop run of `phase1.py` with `--patience 4`:** it didn't stop early,
  because that tiny model kept improving to step 2,750. `stopped_at` and
  `best_step` were recorded.

**Not tested:** early stopping in a real ORCA run.

### 2026-11-22: Project Tycho data for real-data pretraining (part A: data)

**Decision (PJ):** build the Tycho experiment as proposed:
- pretrain 8.5M models on (a) Tycho only and (b) simulators + Tycho, 3
  seeds each;
- fine-tune on flu with the existing pipeline;
- pre-registered bar: the flu criteria **plus** beating the
  simulator-only fine-tuned model.

This entry covers part A (data). Part B (pretraining and fine-tuning) comes
in the next PR.

**Licence and source checks** (data card:
[data/real/tycho_CARD.md](data/real/tycho_CARD.md))
- Project Tycho Level 1 v1.0.0 (Zenodo 12608992), Creative Commons
  Attribution; cite van Panhuis et al., NEJM 2013.
- The data.gov copy is a different, larger dataset under ODbL, so it isn't
  used.
- **Downloaded with PJ's permission:** 3.6 MB zip, MD5 matches the Zenodo
  record.
- **The 30.9 MB CSV is not committed;** `python -m lcm.tycho fetch`
  downloads it and checks the MD5.

**Inspection**
- **Absent weeks are true gaps:** zero-case weeks are explicit rows, 22–64%
  of rows depending on disease.
- **Weeks missing per state:** 8–43% by disease.
- **All data ends by 2011,** so there's no overlap with the flu test period.

**Format choices**
- **Episode:** one disease in one census division (≤ 9 states, which fits
  the 12 entities). It includes only the states that reported every week of
  the 64-week window, at least 3, and masks the rest.
- **Feature and graph:** incidence per 100,000 as the one feature; all pairs
  of states linked.
- **Activity filter:** drop windows with fewer than 25% of values above
  zero.
- **Calendar:** MMWR epi-week calendar, checked against all 1,258 flu week
  steps.

**Split changed during the build**
- **Plan:** hold out whole 6-year calendar blocks.
- **Problem:** usable windows bunch up in a few years per disease, so the
  split was absurd:
  - hepatitis A was all validation;
  - pertussis had no validation at all;
  - polio had 1,601 validation windows against 468 for training.
- **Replaced with two held-out census divisions (Mid-Atlantic, Pacific):**
  16–28% validation per disease.
  - The trade-off: validation shares years with training, so it's somewhat
    optimistic.
  - It's only used to pick the pretraining checkpoint, never the flu test.

**Result:** ~7,400 training and ~2,100 validation windows (heavily
overlapping).

| Disease | Train | Val | Years |
|---|---|---|---|
| smallpox | 2,445 | 471 | 1928–1945 |
| polio | 1,834 | 573 | 1928–1938 |
| pertussis | 1,421 | 427 | 1938–2010 |
| measles | 1,261 | 488 | 1928–1974 |
| mumps | 247 | 52 | 1974–1989 |
| hepatitis A | 195 | 70 | 1966–1968 |

- **Rubella left out:** 14 windows, below the 100 minimum.
- **Bias to keep in mind:** windows cluster in a few eras (polio 1928–1938;
  hepatitis A 1966–1968), favouring well-reporting states and active
  epidemic periods.

**Tested**
- **100/100 tests pass,** 6 new: the epi-week calendar against flu weeks;
  windows only with fully reported states; the 3-state minimum and the
  activity filter; masks and links; build with the division split and the
  small-disease cut-off; and fetch refusing a bad checksum.
- **The real `fetch` from Zenodo:** checksum OK, a rerun skipped the
  download, and the CSV was byte-identical to the first download.
- **The real `build`:** about 4 s on the laptop.

**Not tested:** fetch and build on ORCA's login node.

### 2026-11-22: Tycho experiment set up (part B: pretraining and fine-tuning)

**Design** (all 8.5M, seeds 0–2)
- **Pretraining variants** (`pretrain.py`, `orca/pretrain.sbatch`, 6 array
  tasks):
  - **tycho:** the 6 Tycho diseases, each sampled equally; up to 160k
    steps.
  - **simtycho:** the 8 simulators plus Tycho as a 9th system, with its 6
    diseases sharing one system's share of each batch (1/6 each); up to
    180k steps (9 × 20k).
- **Both pretraining variants:** validation every 4,000 steps; early
  stopping after 12 checks without a new best; bf16, batch 32, lr 3e-4;
  best-validation weights saved as `checkpoints/joint.pt`.
  - tycho validates per disease, averaged equally.
  - simtycho pools Tycho's validation windows into one set, so it counts as
    one system of nine.
  - The simulator data is the Stage A data (20,000 train and 256 validation
    episodes per system).
- **Fine-tuning:** `orca/phase1.sbatch` with `PHASE1_VARIANTS`, all in one
  fresh folder (`~/lcm-runs/phase1_tycho`) under the current protocol
  (dense validation, step 0, patience 12):
  - from scratch;
  - fine-tuned from **sims** (the 160k Stage A joint checkpoints);
  - fine-tuned from **tycho**;
  - fine-tuned from **simtycho**.

  Both regimes. The scratch and sims runs repeat the flu-v2 setup; patience
  12 kept the same checkpoint in all 24 of those runs, so they should match.

**Pre-registered verdict** (small-data regime, per pretraining variant):
- **the flu criteria:**
  - fine-tuned ≤ 0.90 × from scratch;
  - beats persistence and seasonal-naive;
  - 90% coverage 0.80–0.95;
- **plus, for tycho and simtycho: lower CRPS than the sims fine-tuned
  model** in the same run.

The full-data regime is reported without a verdict.

**What each outcome would mean** (as discussed):
- **tycho beats sims:** real-world data transfers better than clean
  simulation.
- **simtycho beats both:** the two kinds of data are complementary.
- **Nothing beats scratch by much:** on flu, pretraining of any kind adds
  little.

**Built**
- **`pretrain.py`** and **`orca/pretrain.sbatch`** (an array over variant ×
  seed).
- **`phase1.py --pretrained <label>`:** fine-tuned results from other
  pretraining are saved as `finetune-<label>_...`.
- **`orca/phase1.sbatch`:** `PHASE1_VARIANTS="label=folder ..."`; it checks
  every checkpoint exists before training.
- **`phase1_report.py`:** one row and one verdict per pretraining variant,
  including the "beats sims" check. Old result folders render with
  "sims" as the label.

**Tested**
- **103/103 tests pass,** 3 new:
  - the report comparing variants (PASS/FAIL and row order);
  - `pretrain.py` end to end for both variants on tiny synthetic data
    (checkpoint, weights, validation sets, skip when finished).
- **Laptop dry run of both ORCA jobs** (tiny models, a few steps,
  stand-ins for `module` and `nvidia-smi`):
  - all 6 pretraining tasks;
  - then the fine-tuning job: 13 result files per regime;
  - the report showed one row and one verdict per variant;
  - the recorded weights and validation sets were as designed.

**Not tested:** the real runs on ORCA.

**Estimated cost:**
- pretraining up to ~1.5 h per task (6 tasks), less if it stops early;
- fine-tuning ~1 h;
- about 6–9 GPU-h in total. Free.

### 2026-11-22: Tycho experiment result: FAIL (calibration), but Tycho pretraining clears the 10% bar

**Pretraining runs** (ORCA A30, free). Summaries:
[results_pretrain/](results_pretrain/) (`pretrain.json` only; checkpoints stay
on ORCA).

| Run | Job | Validation every | Best step (seeds 0/1/2) | Stopped at | Time per seed |
|---|---|---|---|---|---|
| tycho | 274573 tasks 0–2 | 4,000 | 4,000 / 4,000 / 4,000 | 52,000 | ~25 min |
| tycho, dense rerun | 274579 | 250 | 1,500 / 3,500 / 4,250 | 4,500 / 6,500 / 7,250 | 2–4 min |
| simtycho | 274573 tasks 3–5 | 4,000 | 140,000 / 148,000 / 148,000 | 180,000 (the full budget) | ~86 min |

- **Tycho-only peaked at the first check in every seed**, so where the best
  checkpoint really was couldn't be seen. Same flaw as flu v1 (2026-11-21).
  - **Decision, made before any fine-tuning:** rerun with validation every 250
    steps, and fine-tune from the dense checkpoints.
  - The dense run found better checkpoints: best Tycho validation NLL
    0.349–0.354, against 0.359–0.378 for the coarse run.
  - Tycho alone is used up in ~1,500–4,250 steps (about 6–18 passes over its
    7,403 training windows).
- **simtycho did not peak at the first check,** so no rerun was needed.
  - It used the whole 180,000-step budget: the last new best came 32,000–40,000
    steps before the end, short of the 48,000 patience needs.
  - Validation had flattened, so more steps would probably gain little.
    That's not tested.

**Fine-tuning:** job 274582 (`orca/phase1.sbatch`, 8.5M, both regimes, 3 seeds).
COMPLETED in 28 min 49 s on orcaga09. Free. Results:
[results_phase1_tycho/](results_phase1_tycho/), report
[results_phase1_tycho/flu_PHASE1.md](results_phase1_tycho/flu_PHASE1.md).

**Reproducibility:** the scratch and sims fine-tuned runs reproduce flu v2
(job 274518) to 4 decimals in all 12 runs.

**Headline, small-data regime** (test CRPS, mean ± sd over 3 seeds; scratch
0.294 ± 0.004; persistence 0.593; seasonal-naive 0.469)

| Pretraining | Fine-tuned | Ratio to scratch | Coverage fine-tuned | No fine-tuning (CRPS / coverage) | Best fine-tune step |
|---|---|---|---|---|---|
| sims | 0.281 ± 0.002 | 0.954 | 0.70 | 0.492 / 0.45–0.52 | 75 |
| simtycho | 0.270 ± 0.004 | 0.918 | 0.70 | 0.362 / 0.63–0.67 | 50 |
| **tycho** | **0.245 ± 0.005** | **0.833** | 0.73 | **0.319 / 0.82–0.86** | 100 |

**Full-data regime** (no verdict; scratch 0.266 ± 0.010): sims 0.256 (0.961),
simtycho 0.255 (0.957), tycho 0.240 (0.900). Coverage 0.76 / 0.70 / 0.78.

**Pre-registered verdict: FAIL for all three.**
- **sims:** FAIL. Not ≥ 10% better (0.954) and not calibrated (0.70). The same
  as flu v2.
- **simtycho:** FAIL. Not ≥ 10% better (0.918); not calibrated (0.70). It does
  beat sims (0.270 vs 0.281).
- **tycho:** FAIL on calibration only (0.73).
  - Pretraining helps: yes, 0.833 (needed ≤ 0.90).
  - Beats both baselines: yes.
  - Beats sims: yes (0.245 vs 0.281).

**Findings**
- **Real epidemic data transfers to flu far better than the simulators.**
  - The tycho vs scratch gap (0.049) is about 10× the seed sd. All 3 seeds
    agree (0.240–0.251, against scratch 0.291–0.299).
  - Before seeing any flu, the Tycho model scores 0.319: better than
    seasonal-naive (0.469), near scratch (0.294), and far better than the
    sims model (0.492).
- **Adding the simulators to Tycho made it worse,** not better: simtycho sits
  between sims and tycho. Of the outcomes listed before the run, this is
  "tycho beats sims", not "complementary".
- **The Tycho model is calibrated before fine-tuning and loses it during
  fine-tuning.**
  - 90% coverage with no fine-tuning: 0.82–0.86, inside the target range.
  - After fine-tuning on 93 flu windows: 0.72–0.74.
  - So fine-tuning on very little data makes the ranges too narrow. That
    points at the fine-tuning step, not the pretraining, as the source of the
    overconfidence.
  - This was not anticipated; it is an observation, not a tested claim.
- **The worst seasons are the same for every model:** 2019–20 (COVID's arrival)
  and 2021–22 (an unusual late season), coverage 0.46–0.62 in the small
  regime.
- **Caveat on scope:** Tycho is the same kind of system as flu (US
  infectious-disease counts by state). This supports "related real data helps".
  It does not yet support the broad cross-domain LCM idea, and the
  simulators' small contribution is evidence against it so far.

**What was not done**
- No calibration fix.
  - Any fix (wider ranges, fewer fine-tuning steps, a lower fine-tuning
    learning rate) has to be chosen on validation data and declared before
    looking at test results.
  - The flu test coverage has now been seen, so a fix should be judged on a
    dataset it wasn't tuned on.
- No 28M runs with Tycho pretraining.

### 2026-11-22: Neurons (Allen Brain Observatory) set up: Phase 1 dataset 2

**Decision (PJ):** move on to neurons, the next Phase 1 dataset. The other
option was gentler fine-tuning to fix the overconfidence. Neurons is the first
real dataset that isn't an epidemic, so it tests transfer across fields.

**Licence and access (checked before downloading)**
- **Terms:** Allen Institute Terms of Use (page dated 2026-10-23). Research and
  other non-commercial use, copying, distribution and derived works are allowed,
  with citation. Commercial use needs written permission.
- **No data goes in the public repo.** Derived files aren't clearly forbidden,
  but the terms don't say, so the data stays on ORCA.
- **Access:** public AWS bucket, no account. 1,518 recordings from 271 mice,
  6 visual areas, 3 session types (506 of type A). NWB files are about
  97–814 MB (median about 280 MB).

**Inspection** (PJ approved downloading the smallest file, experiment
593506468, 97 MB, to the laptop's scratch folder, not the repo):
- ΔF/F is at `processing/brain_observatory_pipeline/DfOverF/imaging_plane_1/data`,
  shape [cells, frames]. h5py reads it directly; the AllenSDK isn't needed.
- 30.1 Hz, 68.7 min, 124,368 frames. No gaps, no missing values.
- Median ΔF/F 0.01, top 1% above 2.9: spiky.
- **It had only 1 neuron,** so file size doesn't predict neuron count. Hence
  the 12-neuron minimum below.
- The neuron count per recording is only in a 461 MB metadata file, so the
  fetch reads it from each downloaded recording instead.

**Design (decided before any training; PJ approved as proposed)**
- Session type A only (the same stimuli for every recording), one recording
  per mouse, in a fixed shuffled order (seed 0).
- Recordings with fewer than 12 neurons are skipped (also any missing from
  the bucket). 12 neurons per recording, picked at random with the recording
  id as the seed.
- 4 frames averaged: about 7.5 Hz, so a window is 8.5 s (6.4 s history,
  2.1 s forecast).
- All 12 neurons linked (the wiring isn't known).
- **Split by mouse:** the first 30 usable recordings train, the next 5
  validate, the next 10 test.
- **Windows:** training every 16 steps; validation and test every 256.
- **Small regime:** 25 evenly spaced windows from each of the first 4 training
  recordings (100 windows).
- **Baselines:** persistence, and the **history mean** (each neuron's mean
  over its 48-step history) in place of seasonal-naive, since neurons have no
  period. The history mean is a fairer simple rival for spiky activity.
- **Compared:** from scratch, and fine-tuned from sims, tycho (dense) and
  simtycho. 8.5M, seeds 0–2, both regimes, the current protocol (dense
  validation, step 0, patience 12).

**Pre-registered verdict** (small-data regime, per pretraining variant; all
must hold):
- fine-tuned ≤ 0.90 × from scratch;
- beats persistence;
- **beats the history mean** (replaces "beats seasonal-naive");
- 90% coverage 0.80–0.95;
- for tycho and simtycho: lower CRPS than the sims fine-tuned model.

The full-data regime is reported without a verdict.

**What each outcome would mean**
- **tycho helps:** epidemic data transfers to a completely different field,
  the first evidence for the cross-domain idea.
- **only sims helps:** the simulators' model neurons (FitzHugh–Nagumo) carry
  something real neurons share.
- **nothing helps:** so far, transfer works only between closely related data.

**Built**
- **`lcm/neurons.py`:** chooses recordings, streams each NWB file (checking the
  byte count), keeps 12 neurons' traces, deletes the file. Resumable; progress
  and the chosen ids go to `neurons_summary.json`. Builds windows per split.
- **`phase1.py`:** accepts datasets made of separate recordings (prebuilt
  windows per split). Computes the history-mean baseline when a dataset has
  no period. Records each test window's recording (`test_group`).
- **`phase1_report.py`:** the "beats the history mean" check, and coverage by
  test recording in place of by season. Committed flu reports regenerate
  unchanged except the title (no longer says "8 simulated systems").
- **`data/real/neurons_CARD.md`**, and `h5py` added to `requirements.txt`.

**Tested**
- **110 tests pass, 7 new** (synthetic NWB-like files):
  - cell choice and frame averaging;
  - one session-A recording per mouse;
  - fetch: split order, skips, deleting files, resuming without downloading;
  - stopping when too few recordings are usable;
  - recordings missing from the bucket;
  - window strides and the small regime;
  - the report's history-mean check and per-recording coverage.
- **One more test reads a real Allen file** when `LCM_NWB_SAMPLE` is set. It
  passed on the downloaded 593506468 (1 neuron, so correctly skipped).
- **Laptop dry run on synthetic recordings:** baselines, scratch and
  fine-tuning (tiny model, 30 steps) in both regimes, then the report with
  verdicts and coverage by recording.

**Not tested**
- Fetching on ORCA, and a real recording with 12 or more neurons (only the
  1-neuron file was inspected).
- Real training.

**Estimated cost:** the fetch takes roughly 15 GB of downloads, deleted as it
goes. Fine-tuning is roughly 30–60 min on an A30: more windows than flu, but
patience should stop runs early. Free.

### 2026-11-29: Neurons result: FAIL (pretraining doesn't help enough), but every model is calibrated

**Data fetch** (ORCA login node, 2026-11-22): 53 recordings downloaded; 45 kept
(30 train / 5 val / 10 test, as designed); **8 skipped** for having 7–11
neurons. None were missing from the bucket. The chosen ids are in
[results_phase1_neurons/neurons_summary.json](results_phase1_neurons/neurons_summary.json)
(ids only; the data stays on ORCA).
- This was the first real check that extraction works on recordings with 12+
  neurons (the laptop only had a 1-neuron file).

**Sanity check before training** (login node):
- 28,863–29,755 steps per recording (sessions about 64 min, not the 69 of
  the sample);
- all values finite;
- median ΔF/F 0.001–0.002, top 1% 0.38–0.62. That's lower than the sample's
  2.9: averaging 4 frames smooths the flashes, and randomly picked neurons
  are mostly quiet;
- windows: small 100, train 54,144, val 565, test 1,133.

**Run:** job 274583 (`orca/phase1.sbatch`, 8.5M, both regimes, 3 seeds; sims,
tycho dense, simtycho). COMPLETED in 1 h 14 min on an A30. Free. Results:
[results_phase1_neurons/](results_phase1_neurons/), report
[results_phase1_neurons/neurons_PHASE1.md](results_phase1_neurons/neurons_PHASE1.md).

**Small-data regime** (test CRPS, mean ± sd over 3 seeds; scratch
0.356 ± 0.000; persistence 0.647; history mean 0.514)

| Pretraining | Fine-tuned | Ratio | Coverage | No fine-tuning: CRPS (seeds) / coverage | Best fine-tune step |
|---|---|---|---|---|---|
| sims | 0.350 ± 0.001 | 0.985 | 0.82 | 0.460 (0.412–0.514) / 0.93–0.96 | 125–175 |
| simtycho | 0.349 ± 0.001 | 0.982 | 0.81 | 0.408 (0.391–0.419) / 0.70–0.82 | 125–150 |
| tycho | 0.353 ± 0.002 | 0.992 | 0.81 | **0.382** (0.374–0.394) / 0.86–0.91 | 150–225 |

**Full-data regime** (no verdict): scratch 0.334; every fine-tuned variant
0.335 (ratio 1.002–1.004); coverage 0.85 for all. **Every full-data run hit the
5,000-step budget** (best at step 4,500–5,000), so these numbers are capped by
the budget, not converged.

**Pre-registered verdict: FAIL for all three, on "pretraining helps" only.**
- **Pass for all:** beats persistence, beats the history mean, calibrated
  (0.81–0.82). The first Phase 1 dataset where models pass calibration.
- **Pretraining helps (≤ 0.90):** no. Ratios 0.982–0.992.
- **tycho vs sims:** NO (0.353 vs 0.350). **simtycho vs sims:** yes
  (0.349 vs 0.350), by 0.001, within the noise.

**Findings**
- **The 10% bar was out of reach here, and that was knowable in advance.**
  - Training from scratch on all 54,144 windows gives 0.334, only 6% better
    than on 100 windows. Passing needed ≤ 0.320, better than 540× more
    neuron data gives.
  - The small regime isn't data-starved for this task, so pretraining had
    little room to show an advantage.
  - I didn't check this headroom (small vs full from scratch) before fixing
    the bar. Flu had less room too: full-data scratch was 9.5% better than
    small, yet Tycho pretraining still beat full-data scratch.
  - **Gap closed** (an observation, not a pre-registered measure): the share
    of the small-to-full scratch gap that fine-tuning closes. Neurons: sims
    25%, simtycho 29%, tycho 14%. Flu (from the 2026-11-22 runs): sims 46%,
    tycho 175% (beyond full-data scratch).
- **Before any neuron training, epidemic data gives the best start.**
  - With no fine-tuning, tycho scores 0.382, 7% worse than a model trained
    on neuron data, and well ahead of the history mean (0.514).
  - The simulators, which include FitzHugh–Nagumo model neurons, start
    worst (0.460) and vary most by seed.
  - So something carries over from disease counts to neural activity.
    Untested guess: both are positive signals with a fast rise and a slower
    decay.
- **The head start disappears with 100 windows of fine-tuning.** Every model
  lands at about 0.35, the same as scratch.
- **Before fine-tuning, the sims model is the best calibrated**
  (0.93–0.96). After fine-tuning, all are 0.81–0.82.
- **Seeds agree almost perfectly** (sd ≤ 0.002). 1,133 test windows average
  out run-to-run noise.

**Where Phase 1 stands** (after flu and neurons):
- Fine-tuning gains come only from closely related real data (Tycho on flu).
- Cross-field transfer shows up only before fine-tuning (Tycho on neurons).
- The simulators have been the weakest source on both datasets.

**Open questions, to settle before baboons** (discussed with PJ; no decision
yet):
1. **A bar that can pass:** for example, measure pretraining against the
   headroom (share of the small-to-full gap closed) instead of a fixed 10%.
   Check the headroom first.
2. **What the simulators are for:** make them more realistic, replace them
   with diverse real data, or keep them only as a cheap starting point.
3. **Where pretraining pays off:** a learning curve over 0, 10, 25 and 100
   training windows, to find where the head start disappears.
4. **Flu calibration:** gentler fine-tuning is still untried.
