"""Generate ``medium/lpac_range_colab.ipynb``, the Colab notebook that goes with the Medium post.

    python medium/make_colab.py

The notebook embeds the ``lpac_study`` modules it needs as ``%%writefile`` cells, so it runs top
to bottom on a fresh Colab runtime with no other file. Re-run this script after editing the
package. Quick mode (default): 2 environments, full 600-step episodes, on the
free CPU runtime (about 40 minutes: 15 for parts 1-3, 10 for part 4, 10 for the small training run of
part 5, plus the install); full mode: the 11 released environments, several hours.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "lpac_study"
MODULES = ["__init__", "paths", "simulation", "graph_stats", "effective_rank", "neighbourhood",
           "variants", "lpac_policy", "episode", "sweep", "factorial", "merge", "checks"]
SITE = "https://loicpoisson.github.io/lpac-range-transfer/"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


INTRO = f"""
# When more communication hurts: LPAC and the communication range

Companion notebook of the Medium post *When More Communication Hurts: Debugging a Graph Neural
Network for Robot Swarms* (Stanford CS224W, Autumn 2026). Full study and interactive figures:
[{SITE}]({SITE}).

**What it does:**

1. Runs the published LPAC checkpoint [Agarwal et al., IEEE T-RO 2025] at 256, 512 and 1024 m and
   shows that its coverage cost explodes as the communication range grows.
2. Runs an inference-time factorial at 1024 m: same weights and simulator, change only the GNN's
   graph or only the CNN's neighbour map. The map is the culprit, not the graph.
3. Applies the fix: draw the neighbour map at a fixed 256 m scale. The cost comes back to the
   model's own optimum.
4. Runs V4, our map-less variant with bounded edge features (its checkpoint is downloaded, 7.6 MB).
5. Trains a small V4 from scratch with the whole pipeline (imitation data from the clairvoyant
   controller, model, training loop, evaluation in the simulator), scaled down to a free CPU.

Parts 1-4 need no training: they use the published checkpoint and our trained V4 checkpoint.

**Runtime.** `QUICK = True` (default) uses 2 environments with full 600-step episodes and runs them
in parallel on Colab's 2 CPUs: about 40 minutes in total, measured on a fresh runtime (15 minutes
for parts 1-3, 10 for part 4, 10 for part 5, whose size is set at the top of part 5).
`QUICK = False` uses the 11 released environments: several hours. No GPU needed. Every cost is the coverage cost divided by that of a
clairvoyant controller that knows the whole field, averaged over the episode: lower is better,
1.0 is perfect.
"""

INSTALL = """
# Install the three dependencies that Colab does not ship: the CoverageControl simulator (the authors'
# C++ library with Python bindings, a manylinux wheel for Python 3.10-3.13), PyTorch Geometric and
# torchvision. torch itself is preinstalled on Colab. Each package is installed only if it is missing,
# so re-running this cell is instantaneous.
import importlib.util, subprocess, sys
for module, spec in [("coverage_control", "coverage_control==1.3.1"), ("torch_geometric", "torch_geometric"),
                     ("torchvision", "torchvision")]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])
import torch, torch_geometric, coverage_control
print("torch", torch.__version__, "| PyG", torch_geometric.__version__, "| coverage_control", coverage_control.__version__)
"""

SETTINGS = """
# Settings of the whole notebook: how many environments to evaluate, where the outputs go, and where
# our trained V4 checkpoint is downloaded from. Change QUICK here, before running anything else.
import os
from pathlib import Path
QUICK = True                     # False: the 11 released environments (several hours)
NUM_ENVS = 2 if QUICK else 11
NUM_STEPS = 600                  # episode length used throughout the study
WORKERS = 2                      # parallel processes, one environment each (Colab CPU runtime has 2 cores)
V4_URL = ("https://raw.githubusercontent.com/loicpoisson/lpac-range-transfer/models/"
          "v4_mixed_ranges_seed0.pt")   # V4 checkpoint (7.6 MB); set to "" to skip part 4
ROOT = Path(os.environ.get("LPAC_NB_ROOT", "/content"))
OUT = ROOT / "lpac_range"
OUT.mkdir(parents=True, exist_ok=True)
# One thread per process: we parallelize over environments instead (see run_parallel below).
os.environ.update(OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1", OMP_WAIT_POLICY="PASSIVE")
"""

DOWNLOAD = """
# Download the authors' release archive (CoverageControl v1.3.1, about 13 MB): the published LPAC
# checkpoint (trained at 128 m), the 11 evaluation environments (importance field + start positions)
# and the parameter files (simulator, training). Skipped if it is already on disk.
import tarfile, urllib.request
DATA_ROOT = ROOT / "lpac_data"
DATA_DIR = DATA_ROOT / "lpac"
if not (DATA_DIR / "models" / "model_k3_1024_state_dict.pt").is_file():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    archive = DATA_ROOT / "lpac_CoverageControl.tar.gz"
    urllib.request.urlretrieve("https://github.com/KumarRobotics/CoverageControl/releases/download/v1.3.1/"
                               "lpac_CoverageControl.tar.gz", archive)
    with tarfile.open(archive) as tar:
        tar.extractall(DATA_ROOT)
    archive.unlink()
os.environ["LPAC_DATA_DIR"] = str(DATA_DIR)
print(sorted(p.name for p in DATA_DIR.iterdir()))
"""

PACKAGE_MD = """
## The code: package `lpac_study`

The next cells write our study package to the runtime's disk, unchanged from the project
repository. Everything graph-related goes through PyTorch Geometric: the library builds a radius
graph over the robots, the GNN is five `TAGConv` layers (K = 3), and our variants are
`MessagePassing` layers. `neighbourhood.py` rebuilds the neighbour map and the graph so that
either can be changed at inference; `factorial.py` runs those interventions.

Each module is written by one `%%writefile` cell, preceded by a short note on what it contains
and where the notebook uses it. Running these cells only writes files: nothing is computed yet.
The experiments start at part 1 and call the modules as command-line scripts
(`python -m lpac_study.sweep ...`), one process per environment.
"""

MODULE_NOTES = {
    "__init__": "**`__init__.py`**: marks `lpac_study` as a Python package, with a one-paragraph summary of the study.",
    "paths": "**`paths.py`**: finds the files of the release archive (checkpoint, environments, parameter files) "
             "from `$LPAC_DATA_DIR`, so that no path is hard-coded. Used by every other module.",
    "simulation": "**`simulation.py`**: thin wrappers around the CoverageControl simulator: builds the parameters "
                  "for a given communication range and team size, loads a saved environment, and computes the "
                  "normalized coverage cost (cost of a controller divided by that of the clairvoyant CVT, the "
                  "metric reported everywhere in the post).",
    "graph_stats": "**`graph_stats.py`**: statistics of the communication graph actually fed to the GNN (mean degree, "
                   "fraction of isolated robots), computed with `torch_geometric.utils.degree`. These give the "
                   "1.4 / 4.5 / 25 neighbours per robot quoted in the post.",
    "effective_rank": "**`effective_rank.py`**: the effective rank of the matrix of node representations after each "
                      "GNN layer. This is the over-smoothing measure of the post: it falls towards 1 if all robots "
                      "end up with the same feature vector, which does not happen here.",
    "neighbourhood": "**`neighbourhood.py`**: rebuilds, from raw robot positions, the two ways the neighbourhood "
                     "enters LPAC: the radius graph given to the `TAGConv` layers (`edge_index`) and the 32 x 32 "
                     "neighbour-map image given to the CNN. Rebuilding them is what lets the factorial change one "
                     "without the other; `checks.py` verifies that the rebuilt inputs equal the library's.",
    "variants": "**`variants.py`**: every model architecture of the study, as subclasses of the library's LPAC model. "
                "The one used in parts 4 and 5 is **V4** (`LPACBoundedGeometry`): no neighbour-map channels, and a "
                "PointNet-style `MessagePassing` layer (`BoundedGeometryConv`, max aggregation) reading the bounded "
                "edge features [(p_j - p_i)/d, tanh(d/256 m)] before the five `TAGConv` layers. "
                "`build_model(name, config)` returns any variant by name. The other variants (V1-V6, V0R, the GATv2 "
                "models) are the ablations described on the project site; they are not run in this notebook.",
    "lpac_policy": "**`lpac_policy.py`**: the published LPAC controller as a policy we can instrument: it keeps the "
                   "PyG `Data` object fed to the network and records the output of each of the five `TAGConv` "
                   "layers with forward hooks (for the effective rank).",
    "episode": "**`episode.py`**: runs one controller (LPAC or a CVT baseline) for one 600-step episode in one "
               "environment, and records the cost along the way and the graph statistics.",
    "sweep": "**`sweep.py`**: the range sweep of part 1 (and of part 4 with `--variant V4`): every (environment, "
             "range, controller) episode, written to a resumable `results.csv`. Command-line entry point.",
    "factorial": "**`factorial.py`**: the inference-time factorial of parts 2 and 3. Same weights, same simulator; "
                 "only the graph (G0 every robot in range, G1 the 4 nearest) or the neighbour map (C0 as published, "
                 "C3 fixed 256 m scale, C4 empty) given to the model is changed. Command-line entry point.",
    "merge": "**`merge.py`**: merges the per-environment CSV files written by the parallel processes into one "
             "table and prints its summary.",
    "checks": "**`checks.py`**: sanity checks run just after the package is written: for a few steps of a real "
              "episode, the graph and the neighbour map rebuilt by `neighbourhood.py` must equal the library's "
              "own, bit for bit. If this fails, the factorial would not be measuring what it claims.",
}

HELPERS = """
# Helpers used by every experiment below. Each episode is a separate Python process running one
# lpac_study script on one environment; run_parallel keeps WORKERS of them busy at a time, writes each
# process's output to a log file in OUT, and stops with the end of the log if one fails.
import subprocess, sys, time
import pandas as pd

def run_parallel(make_cmd, envs, label):
    \"\"\"Run one process per environment, WORKERS at a time; make_cmd(env) returns the argument list.\"\"\"
    t0, pending, running = time.time(), list(envs), []
    while pending or running:
        while pending and len(running) < WORKERS:
            env = pending.pop(0)
            log = open(OUT / f"{label}_env{env}.log", "w")
            running.append((env, subprocess.Popen(make_cmd(env), stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(5)
        for item in list(running):
            env, proc, log = item
            if proc.poll() is not None:
                log.close(); running.remove(item)
                if proc.returncode != 0:
                    print(open(OUT / f"{label}_env{env}.log").read()[-3000:])
                    raise RuntimeError(f"{label}: environment {env} failed")
                print(f"{label}: environment {env} done ({time.time() - t0:.0f} s)")

def env_args(env):
    \"\"\"Command-line arguments selecting environment ``env`` (and the episode length) for a script.\"\"\"
    return ["--num-envs", str(NUM_ENVS), "--env-start", str(env), "--env-end", str(env + 1), "--num-steps", str(NUM_STEPS)]

def merge(parts, out_dir, kind="sweep"):
    \"\"\"Merge the per-environment result folders ``parts`` into one results file in ``out_dir``.\"\"\"
    subprocess.run([sys.executable, "-m", "lpac_study.merge", "--kind", kind, "--parts", *map(str, parts),
                    "--out-dir", str(out_dir)], check=True, capture_output=True)

ENVS = list(range(NUM_ENVS))  # indices of the environments evaluated (2 in quick mode, 11 otherwise)
"""

CHECK = """
# Sanity check: the neighbour map and graph rebuilt by lpac_study match the library's own, bit for bit.
subprocess.run([sys.executable, "-m", "lpac_study.checks", "--comm-range", "1024", "--steps", "5"], check=True)
"""

PART1_MD = """
## 1. The anomaly: more range, worse coverage

The published checkpoint was trained with a 128 m range. We run it, and the clairvoyant
controller used for normalization, at 256, 512 and 1024 m. On the 40-environment set of the post
the costs are 1.70, 2.87 and 6.15.
"""

PART1 = """
# Range sweep of the published checkpoint: one episode per (environment, range) for LPAC, plus the
# clairvoyant CVT that every cost is divided by. The rank and constant-degree measurements of the
# full study are switched off to save time.
SWEEP = OUT / "sweep"
run_parallel(lambda env: [sys.executable, "-m", "lpac_study.sweep", "--out-dir", str(SWEEP / f"env_{env}"),
                          "--ranges", "256", "512", "1024", "--controllers", "lpac", "ClairvoyantCVT",
                          "--no-constant-degree", "--no-rank", *env_args(env)], ENVS, "sweep")
merge([SWEEP / f"env_{e}" for e in ENVS], SWEEP)
sweep = pd.read_csv(SWEEP / "results.csv")
# Table: one row per environment, one column per range, value = cost / clairvoyant (lower is better).
published = sweep[sweep.controller == "lpac"].pivot_table(index="env", columns="comm_range", values="ratio_mean")
published.loc["mean"] = published.mean()
published.round(2)
"""

PART2_MD = """
## 2. Graph or picture of the graph? A factorial at 1024 m

The neighbourhood enters LPAC twice: as the `edge_index` of the GNN (**G0** every robot in range,
**G1** only the 4 nearest) and as the two neighbour-map channels of the CNN (**C0** as published,
drawn at the scale of the range; **C3** drawn at a fixed 256 m scale, robots beyond it left out;
**C4** empty). Same weights, same simulator; only the model's inputs change.
"""

PART2 = """
# The factorial: same weights, same environments, only one input of the model changed per cell.
# Cell codes: G0/G1 = graph (all robots in range / 4 nearest), C0/C3/C4 = neighbour map (as published /
# fixed 256 m scale / empty). G0C0, the published setting, is not rerun: it is the sweep of part 1.
FACT = OUT / "factorial"
def factorial(tag, ranges, cells):
    \"\"\"Run the factorial cells ``cells`` at the ranges ``ranges`` on every environment, in parallel.\"\"\"
    run_parallel(lambda env: [sys.executable, "-m", "lpac_study.factorial", "--baseline", str(SWEEP / "results.csv"),
                              "--out-dir", str(FACT / f"{tag}_env_{env}"), "--ranges", *ranges, "--k", "4",
                              "--cells", *cells, *env_args(env)], ENVS, f"factorial_{tag}")
factorial("r1024", ["1024"], ["G1C0", "G0C3", "G0C4"])   # the factorial proper
factorial("r512", ["512"], ["G0C3"])                      # the fix at 512 m, for part 3
merge([FACT / f"{t}_env_{e}" for t in ("r1024", "r512") for e in ENVS], FACT, kind="factorial")
fact = pd.read_csv(FACT / "results_2x2.csv")
fact = fact[fact.repeat == 0]  # repeat 0 = the deterministic run (no position noise)
asis = sweep[sweep.controller == "lpac"].assign(cell="G0C0")[["env", "comm_range", "cell", "ratio_mean"]]
cells = pd.concat([asis, fact[["env", "comm_range", "cell", "ratio_mean"]]])  # every cell, every environment
NAMES = {"G0C0": "as published", "G1C0": "graph capped to 4 nearest", "G0C4": "empty map",
         "G0C3": "map at fixed 256 m scale"}
table_1024 = (cells[cells.comm_range == 1024].groupby("cell").ratio_mean.mean()
              .rename(index=NAMES).sort_values(ascending=False))
table_1024.round(2)
"""

PART3_MD = """
## 3. The fix: a fixed 256 m map, no retraining

Drawing the neighbour map at a fixed 256 m scale, whatever the radio range, brings the published
model back to its own 256 m optimum at every range (at 256 m the fixed map *is* the published map).
"""

PART3 = """
# Figure of the post's main result, from the runs of parts 1 and 2 (nothing new is simulated here).
# Left: cost against range, published model as is vs. the same weights with the fixed 256 m map.
# Right: the factorial at 1024 m, one bar per intervention.
import matplotlib.pyplot as plt
mean_asis = published.loc["mean"]  # mean over environments of the as-published costs
fixed = cells[cells.cell == "G0C3"].groupby("comm_range").ratio_mean.mean()
fixed.loc[256] = mean_asis[256]  # at 256 m the fixed-scale map is the published map
fixed = fixed.sort_index()
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(mean_asis.index, mean_asis.values, "o-", color="#D55E00", lw=2, label="LPAC as published")
ax.plot(fixed.index, fixed.values, "o-", color="#0072B2", lw=2, label="same weights, fixed 256 m map")
ax.set_xscale("log", base=2); ax.set_xticks([256, 512, 1024]); ax.set_xticklabels(["256", "512", "1024"])
ax.set_xlabel("communication range (m)"); ax.set_ylabel("cost / clairvoyant (lower is better)")
ax.set_title("More communication, worse coverage, and the fix"); ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]  # right panel: factorial at 1024 m
COLOURS = {"as published": "#D55E00", "graph capped to 4 nearest": "#E69F00", "empty map": "#999999",
           "map at fixed 256 m scale": "#0072B2"}
ax.barh(table_1024.index, table_1024.values, color=[COLOURS[n] for n in table_1024.index])
ax.set_xlabel("cost / clairvoyant at 1024 m"); ax.set_title("Factorial at 1024 m: change one input")
ax.grid(alpha=0.3, axis="x")
plt.tight_layout(); plt.savefig(OUT / "summary.png", dpi=150); plt.show()
"""

PART4_MD = """
## 4. V4: let the graph carry the geometry

V4 removes the two neighbour-map channels and adds one PointNet-style `MessagePassing` layer in
front of the unchanged `TAGConv` stack. On every edge j → i at distance d it reads the unit
direction (p_j − p_i) / d and tanh(d / 256 m), three numbers in [−1, 1] whatever the range, and
aggregates with a max (`lpac_study/variants.py`, class `BoundedGeometryConv`). Trained on mixed
ranges, it is the only model of the study that stays within 0.2 of the best 256 m cost and still
improves beyond it. The checkpoint is seed 0 of that recipe; the clairvoyant rows of part 1 are
reused.
"""

PART4 = """
if not V4_URL:
    print("V4_URL is empty: part 4 skipped.")
else:
    # Same sweep as part 1, with our trained V4 checkpoint in place of the published one.
    import urllib.request
    V4 = OUT / "v4"
    ckpt = OUT / "v4_state_dict.pt"
    if not ckpt.is_file():
        urllib.request.urlretrieve(V4_URL, ckpt)
    for env in ENVS:  # seed each folder with the clairvoyant rows so that they are not recomputed
        (V4 / f"env_{env}").mkdir(parents=True, exist_ok=True)
        part = pd.read_csv(SWEEP / f"env_{env}" / "results.csv")
        part[part.controller == "ClairvoyantCVT"].to_csv(V4 / f"env_{env}" / "results.csv", index=False)
    run_parallel(lambda env: [sys.executable, "-m", "lpac_study.sweep", "--out-dir", str(V4 / f"env_{env}"),
                              "--ranges", "256", "512", "1024", "--controllers", "lpac", "ClairvoyantCVT",
                              "--no-constant-degree", "--no-rank", "--model", str(ckpt), "--variant", "V4",
                              *env_args(env)], ENVS, "v4")
    merge([V4 / f"env_{e}" for e in ENVS], V4)
    # Side by side: published model, the inference-time fix of part 3, and V4 (mean over environments).
    v4 = pd.read_csv(V4 / "results.csv")
    v4 = v4[v4.controller == "lpac"].groupby("comm_range").ratio_mean.mean()
    display(pd.DataFrame({"LPAC as published": mean_asis, "fixed 256 m map": fixed, "V4 (mixed ranges)": v4}).round(2))
"""

PART5_MD = """
## 5. The training pipeline, scaled down

Parts 1-4 load trained weights. This part shows where V4's weights come from, with the same
pipeline as the study but small enough for a free CPU. The resulting model is far from the
checkpoint of part 4: the point is to show every step, not to reproduce the score. In our test
run it scored about 3.1 at 256 m, worse than the published model (1.5), but 2.6 at 1024 m, where
the published model reaches 4.4: even this small V4, trained on mixed ranges, does not blow up at
long range.

1. **Data, by imitation.** The clairvoyant CVT, which knows the whole importance field, drives the
   robots in freshly generated random environments. Every few steps we record what each robot
   observes, as the PyG `Data` object the library builds (local maps for the CNN, positions, radius
   graph over the robots), and the velocity the clairvoyant controller commands: the label.
   Each episode runs at one communication range drawn from 128, 256, 512 and 1024 m: this is the
   mixed-range recipe that makes V4 work at every range.
2. **Model.** V4 from `lpac_study.variants`: CNN, the bounded-edge `MessagePassing` layer, five
   `TAGConv` layers, MLP.
3. **Training.** Mean squared error between predicted and expert velocities (both normalized),
   Adam with the authors' learning rate and weight decay. PyG's `DataLoader` batches several
   robot teams into one disconnected graph.
4. **Evaluation.** The trained weights go through the same evaluation script as parts 1 and 4.

**Full recipe used for the post.** 100,000 samples generated with the authors'
`data_generation.py` (CoverageControl v1.3.1), 25,000 at each of 128, 256, 512 and 1024 m, merged
by `training/merge_datasets.py`, then 25 epochs of `training/train_launch.py --variant V4` with
batch size 100, about 2.5 to 3 hours on one L40S GPU per seed. The exact commands are in the next
section.
"""

PART5_DATA = """
# 5a. Imitation data: the clairvoyant CVT drives the robots; we record (observation graph, expert velocity).
import random
import numpy as np
import torch
import coverage_control as cc
from coverage_control import CoverageEnvUtils, CoverageSystem
from coverage_control.algorithms import ClairvoyantCVT
from lpac_study.paths import resolve_data_dir

TRAIN_RANGES = [128.0, 256.0, 512.0, 1024.0]  # the mixed-range recipe of V4
EPISODES_PER_RANGE = 2      # at least 2: the last episode of each range is kept for validation
EPISODE_STEPS = 200         # simulator steps per training episode
SAMPLE_EVERY = 4            # keep one sample every 4 steps (the authors use 5)
paths = resolve_data_dir(str(DATA_DIR))
random.seed(0); np.random.seed(0); torch.manual_seed(0)

def to_tensor(points):
    \"\"\"Convert a PointVector (one 2D point per robot) to a float32 tensor of shape (num_robots, 2).\"\"\"
    return torch.tensor([[p[0], p[1]] for p in points], dtype=torch.float32)

def expert_episode(comm_range):
    \"\"\"Run the clairvoyant CVT in a new random environment and return the recorded PyG graphs.

    Each sample is the library's own observation graph (what LPAC reads at test time), with the
    expert velocities stored as ``data.y``. V4 reads no neighbour map, hence ``use_comm_map=False``.
    \"\"\"
    params = cc.Parameters(str(paths.env_params))
    params.pCommunicationRange = comm_range   # must be set before the environment is built
    env = CoverageSystem(params)              # random importance field and start positions
    expert = ClairvoyantCVT(params, env)
    samples = []
    for step in range(EPISODE_STEPS):
        expert.ComputeActions()
        actions = expert.GetActions()
        if step % SAMPLE_EVERY == 0:
            data = CoverageEnvUtils.get_torch_geometric_data(env, params, True, False, 32)
            data.y = to_tensor(actions)
            samples.append(data)
        if env.StepActions(actions):
            raise RuntimeError("Simulator reported an error while stepping")
        if expert.IsConverged():
            break
    return samples

t0 = time.time()
episodes = []
for comm_range in TRAIN_RANGES:
    for _ in range(EPISODES_PER_RANGE):
        episodes.append(expert_episode(comm_range))
        print(f"range {comm_range:.0f} m: {len(episodes[-1])} samples ({time.time() - t0:.0f} s)")

# Split by episode, so that no validation environment is ever seen in training.
is_val = lambda i: i % EPISODES_PER_RANGE == EPISODES_PER_RANGE - 1
train_set = [d for i, ep in enumerate(episodes) if not is_val(i) for d in ep]
val_set = [d for i, ep in enumerate(episodes) if is_val(i) for d in ep]
print(f"{len(train_set)} training graphs, {len(val_set)} validation graphs. One graph:", train_set[0])
"""

PART5_TRAIN = """
# 5b. Model and training loop: V4, MSE on normalized velocities, Adam with the authors' hyperparameters.
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader
from coverage_control import IOUtils
from lpac_study.variants import build_model, parameter_count

TRAIN_EPOCHS = 10           # full recipe: 25 epochs on 100,000 samples
config = IOUtils.load_toml(str(paths.learning_params))  # the authors' learning parameters
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model("V4", config).to(device)
print("V4 parameters:", parameter_count(model))

# Velocities are normalized per axis; mean and std are saved with the weights to undo it at test time.
targets = torch.cat([d.y for d in train_set])
model.actions_mean = targets.mean(dim=0).to(device)
model.actions_std = targets.std(dim=0).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config["LPACTraining"]["LearningRate"],
                             weight_decay=config["LPACTraining"]["WeightDecay"])
loss_fn = torch.nn.MSELoss()
train_loader = DataLoader(train_set, batch_size=16, shuffle=True)  # 16 teams = one graph of 512 robots
val_loader = DataLoader(val_set, batch_size=16)

def run_epoch(loader, train):
    \"\"\"One pass over ``loader``; returns the mean MSE per graph, and updates the weights if ``train``.\"\"\"
    model.train(train)
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        with torch.set_grad_enabled(train):
            target = (batch.y - model.actions_mean) / model.actions_std
            loss = loss_fn(model(batch), target)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += loss.item() * batch.num_graphs
        count += batch.num_graphs
    return total / count

history = {"train": [], "val": []}
for epoch in range(1, TRAIN_EPOCHS + 1):
    t0 = time.time()
    history["train"].append(run_epoch(train_loader, train=True))
    history["val"].append(run_epoch(val_loader, train=False))
    print(f"epoch {epoch}: train {history['train'][-1]:.3f}  val {history['val'][-1]:.3f}  ({time.time() - t0:.0f} s)")

SMALL_CKPT = OUT / "v4_small_state_dict.pt"
torch.save(model.state_dict(), SMALL_CKPT)
plt.figure(figsize=(5, 3.5))
plt.plot(range(1, TRAIN_EPOCHS + 1), history["train"], "o-", label="train")
plt.plot(range(1, TRAIN_EPOCHS + 1), history["val"], "o-", label="validation")
plt.xlabel("epoch"); plt.ylabel("MSE (normalized velocities)"); plt.title("Training a small V4")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
"""

PART5_EVAL = """
# 5c. The small model in the simulator: released environment 0, at 256 m and 1024 m.
SMALL = OUT / "v4_small"
(SMALL / "env_0").mkdir(parents=True, exist_ok=True)
part = pd.read_csv(SWEEP / "env_0" / "results.csv")  # reuse the clairvoyant rows of part 1
part[part.controller == "ClairvoyantCVT"].to_csv(SMALL / "env_0" / "results.csv", index=False)
run_parallel(lambda env: [sys.executable, "-m", "lpac_study.sweep", "--out-dir", str(SMALL / f"env_{env}"),
                          "--ranges", "256", "1024", "--controllers", "lpac", "ClairvoyantCVT",
                          "--no-constant-degree", "--no-rank", "--model", str(SMALL_CKPT), "--variant", "V4",
                          *env_args(env)], [0], "v4_small")

def lpac_costs(csv_path):
    \"\"\"Cost ratio per range of the learned controller in one environment's results file.\"\"\"
    rows = pd.read_csv(csv_path)
    return rows[rows.controller == "lpac"].set_index("comm_range").ratio_mean

columns = {"LPAC as published": published.loc[0]}
if (OUT / "v4" / "env_0" / "results.csv").is_file():  # part 4 was run
    columns["V4, full recipe"] = lpac_costs(OUT / "v4" / "env_0" / "results.csv")
columns["V4, this small run"] = lpac_costs(SMALL / "env_0" / "results.csv")
display(pd.DataFrame(columns).loc[[256.0, 1024.0]].round(2))
"""

FULL_SCALE_MD = """
## Reproducing the post's numbers at full scale

The parts above reproduce the main experiments of the post (anomaly, factorial, fix, V4) on 2
environments, with the trained checkpoints downloaded; the heterogeneous-team extension is the one
experiment left to the repository (last command below). The numbers of the post come from the same code at a larger scale, which
does not fit in a free Colab session. Everything below runs from a clone of the project repository
on a Linux machine (we used Stanford's FarmShare cluster), with `LPAC_DATA_DIR` pointing to the
extracted release folder.

**Evaluation on the 11 released environments.** Set `QUICK = False` at the top of this notebook
(several hours on Colab), or run one process per environment:

```bash
git clone https://github.com/loicpoisson/lpac-communication-range && cd lpac-communication-range
python -m lpac_study.sweep --out-dir results/raw                     # range sweep, published model
python -m lpac_study.merge --parts results/raw --out-dir results
python -m lpac_study.factorial --baseline results/results.csv --out-dir results_2x2 \\
    --ranges 1024 --cells G1C0 G0C3 G0C4 --k 4                       # factorial of part 2
```

**The 40 new environments** used for the tables of the post are saved in the repository
(`environments/new40/`, one `.env` importance field and one `.pos` start file each, generated by
`lpac_study.make_environments`). Make a folder holding them as `envs/` next to links to the
release's `models/` and `params/`, point `--data-dir` (or `LPAC_DATA_DIR`) to it, and pass
`--num-envs 40` to the commands above.

**Training V4 on mixed ranges** (one GPU, about 3 hours per seed; the post reports 6 seeds):

```bash
# 1. imitation data with the authors' generator, 25,000 samples at each range
#    (CommunicationRange = 128, 256, 512, 1024 in the data parameters; see training/farmshare_generate.sbatch)
python data_generation.py data_params.toml --append-dir part_<i> --split False
# 2. merge the parts into one train/val/test dataset, with the actions re-normalized
python training/merge_datasets.py --parts part_* --out mixed
# 3. train (25 epochs, batch size 100, the authors' learning rate and weight decay), one run per seed
python training/train_launch.py learning_params.toml 1024 --variant V4 --seed 0
# 4. evaluate the best-validation checkpoint like part 4
python -m lpac_study.sweep --model model_best_state_dict.pt --variant V4 --no-constant-degree \\
    --controllers lpac ClairvoyantCVT --out-dir results_v4
```

**Heterogeneous teams** (Figure 6 of the post: a fraction of the robots hears to 1024 m, the
others to 128 m, under the reception or the transmission link rule):

```bash
python -m lpac_study.heterogeneous --baseline results/results.csv --out-dir results_hetero \\
    --fractions 0 0.25 0.5 0.75 1 --draws 0 1 2 3 --semantics reception transmission \\
    --model model_best_state_dict.pt --model-tag V4mixed --variant V4
```

All measured results, per environment and per seed, are in the repository's `results_*` folders,
and `docs/journal.md` records every run.
"""

OUTRO = f"""
## What next

* The post explains each result and its limits; the 40-environment numbers there are more precise
  than the 2 environments of quick mode.
* The project site has every number of the study, interactive: [{SITE}]({SITE}).
* The last cell asks whether to keep the results (CSV files, logs, figure, checkpoints), as a
  download or in a folder of your Google Drive. Nothing is saved unless you answer.
"""

ZIP = """
# Save the results? Asked at the very end, so that "Run all" never downloads anything unasked.
import shutil

def ask(question, default):
    \"\"\"Read an answer from the user; keep the default when the notebook runs non-interactively.\"\"\"
    try:
        answer = input(question).strip()
    except Exception:  # no input box, e.g. when run by nbconvert
        answer = ""
    return answer or default

choice = ask("Save the results? [n]o / [d]ownload / [g]oogle Drive (default: no): ", "n").lower()[:1]
if choice in ("d", "g"):
    zip_path = shutil.make_archive(str(OUT.parent / "lpac_range_results"), "zip", root_dir=OUT)  # outside OUT
    print("archive:", zip_path)
    try:
        if choice == "d":
            # The browser picks the folder (usually Downloads). To choose it each time, turn on
            # "Ask where to save each file" in the browser's download settings.
            from google.colab import files
            files.download(zip_path)
        else:
            from google.colab import drive
            drive.mount("/content/drive")  # Google asks for your permission here
            folder = Path("/content/drive/MyDrive") / ask("Folder in your Drive (default: lpac_range_results): ",
                                                          "lpac_range_results")
            folder.mkdir(parents=True, exist_ok=True)
            print("saved to", shutil.copy(zip_path, folder))
    except ImportError:  # not on Colab
        print("Not running on Colab: the archive is at", zip_path)
else:
    print("Nothing saved. The results stay in", OUT, "until the runtime is deleted.")
"""


def package_cells() -> list[dict]:
    cells = [code("# Create the folder of the package; the next cells write one module each into it.\n"
                  "import os\nos.makedirs('lpac_study', exist_ok=True)")]
    for name in MODULES:
        source = (PACKAGE / f"{name}.py").read_text(encoding="utf8")
        cells.append(md(MODULE_NOTES[name]))  # what the module does, for the reader of the notebook
        cells.append(code(f"%%writefile lpac_study/{name}.py\n{source}"))
    return cells


def build() -> dict:
    cells = [md(INTRO), code(INSTALL), code(SETTINGS), code(DOWNLOAD), md(PACKAGE_MD), *package_cells(),
             code(HELPERS), code(CHECK), md(PART1_MD), code(PART1), md(PART2_MD), code(PART2), md(PART3_MD),
             code(PART3), md(PART4_MD), code(PART4), md(PART5_MD), code(PART5_DATA), code(PART5_TRAIN),
             code(PART5_EVAL), md(FULL_SCALE_MD), md(OUTRO), code(ZIP)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}, "colab": {"provenance": []}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = HERE / "lpac_range_colab.ipynb"
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print("wrote", out)
