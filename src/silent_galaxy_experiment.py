#!/usr/bin/env python3
"""fermi-engine phase 4: the Silent Galaxy experiment. Run on srv-tesla-bme.

Scenario "ephemeral galaxy": civilizations are born as a Poisson process
across the production box (one per ~2 Myr, a scenario choice with the same
epistemic status as f_l in exo-life), live ~5 Myr, expand with phase-3
physics, and broadcast while alive. Earth (the origin star) is a passive
observer. Light crossing the box takes up to ~3.3 Myr, comparable to a
lifetime - so all four observational states are populated:

  1 alive, signal not yet arrived     3 alive but causally disconnected
  2 dead, ghost signal still passing  4 settled galaxy, silent Earth

Three seeds for the headline statistic (DoD: stable across seeds); the
figure and detailed curves come from the first seed. Signal ages are
aggregated over ALL observation epochs, split into living sources vs
ghosts - everything older than one lifetime is necessarily a ghost.

Outputs: data/silent_galaxy_result.json, figures/fig_silent_galaxy.png.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import EpicyclicField
from lightcones import (AUDIBLE_ALIVE, AUDIBLE_DEAD, NOT_YET,
                        LightconeAnalyzer)
from settle_gpu_moving import GpuMovingSettlement

SEEDS = [42, 123, 7]
SCEN = dict(r_max=3.0, v_ship=10.0, launch_interval=0.5, lifetime=5.0,
            recover=5.0, spawn_interval=2.0, t_end=300.0, dt=0.1)

df = pd.read_parquet(ROOT / "data" / "starfield_box.parquet")
pos = df[["x", "y", "z"]].values.astype(np.float64)
vel = df[["vx", "vy", "vz"]].values.astype(np.float64)
obs = int(np.argmin((pos ** 2).sum(axis=1)))
field = EpicyclicField(pos, vel)
eng = GpuMovingSettlement(pos, vel, box_xy=1000.0, r_max=SCEN["r_max"])
t_grid = np.arange(5.0, SCEN["t_end"] + 1e-9, 2.0)
print(f"field: {len(pos)} stars; spawn ~{SCEN['spawn_interval']} Myr, "
      f"lifetime {SCEN['lifetime']} Myr, light across box ~3.3 Myr; "
      f"seeds {SEEDS}")


def run_seed(seed):
    t0 = time.time()
    run = eng.run(v_ship=SCEN["v_ship"],
                  launch_interval=SCEN["launch_interval"],
                  lifetime=SCEN["lifetime"], recover=SCEN["recover"],
                  t_end=SCEN["t_end"], dt=SCEN["dt"], seed=seed,
                  record_every=10, record_events=True,
                  spawn_interval=SCEN["spawn_interval"], seed_origin=False)
    an = LightconeAnalyzer(field, run["episodes"], observer_idx=obs,
                           box_xy=1000.0)
    tb, td = an.t_birth, an.t_death
    curves = {k: [] for k in ("n_alive", "n_audible_alive", "n_ghost",
                              "n_alive_not_yet", "silent")}
    ages_alive, ages_ghost = [], []
    for tn in t_grid:
        st = an.classify(tn)
        alive = (tb <= tn) & (~np.isfinite(td) | (td > tn))
        curves["n_alive"].append(int(alive.sum()))
        curves["n_audible_alive"].append(int((st == AUDIBLE_ALIVE).sum()))
        curves["n_ghost"].append(int((st == AUDIBLE_DEAD).sum()))
        curves["n_alive_not_yet"].append(int(((st == NOT_YET) & alive).sum()))
        curves["silent"].append(bool(curves["n_audible_alive"][-1]
                                     + curves["n_ghost"][-1] == 0))
        for k in np.flatnonzero(st == AUDIBLE_ALIVE):
            ages_alive.append(tn - an.emission_time(k, tn))
        for k in np.flatnonzero(st == AUDIBLE_DEAD):
            ages_ghost.append(tn - an.emission_time(k, tn))
    na = np.array(curves["n_alive"])
    sil = np.array(curves["silent"])
    inh = na > 0
    summary = {
        "seed": seed,
        "episodes": int(len(an.star)),
        "epochs_inhabited": int(inh.sum()),
        "p_silent_given_inhabited": float(sil[inh].mean()),
        "mean_alive": float(na.mean()),
        "ghost_share_of_detections": float(len(ages_ghost) /
                                           max(1, len(ages_ghost)
                                               + len(ages_alive))),
        "pairwise_causal_at_end": an.pairwise_causal_alive(SCEN["t_end"]),
    }
    print(f"seed {seed}: {summary['episodes']} episodes, "
          f"P(silent|inhabited) = {summary['p_silent_given_inhabited']:.3f}, "
          f"ghost share of detections = "
          f"{summary['ghost_share_of_detections']:.3f} "
          f"({time.time()-t0:.0f} s)")
    return curves, ages_alive, ages_ghost, summary


per_seed = []
for i, seed in enumerate(SEEDS):
    curves, ages_a, ages_g, summ = run_seed(seed)
    per_seed.append(summ)
    if i == 0:
        c0, aa0, ag0 = curves, np.array(ages_a), np.array(ages_g)

out = {"scenario": SCEN, "seeds": per_seed,
       "epochs": t_grid.tolist(),
       "curves_seed0": {k: v for k, v in c0.items()},
       "ages_alive_seed0": aa0.tolist(), "ages_ghost_seed0": ag0.tolist()}
with open(ROOT / "data" / "silent_galaxy_result.json", "w") as f:
    json.dump(out, f, indent=1)
ps = [s["p_silent_given_inhabited"] for s in per_seed]
gs = [s["ghost_share_of_detections"] for s in per_seed]
print(f"across seeds: P(silent|inhabited) = {np.mean(ps):.3f} "
      f"(range {min(ps):.3f}-{max(ps):.3f}), "
      f"ghost share = {np.mean(gs):.3f} (range {min(gs):.3f}-{max(gs):.3f})")
print("wrote data/silent_galaxy_result.json")

# ---------------------------------------------------------------- figure ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "axes.titlesize": 12,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

na = np.array(c0["n_alive"])
sil = np.array(c0["silent"])
inh = na > 0
ax1.plot(t_grid, na, color=INK, lw=2, label="civilizations alive")
ax1.plot(t_grid, c0["n_audible_alive"], color=BLUE, lw=2,
         label="audible at Earth and alive")
ax1.plot(t_grid, c0["n_ghost"], color=ORANGE, lw=2,
         label="ghost signals (source dead)")
mark = inh & sil
if mark.any():
    ax1.scatter(t_grid[mark], np.zeros(mark.sum()) - 0.4, marker="|", s=90,
                color=AQUA, label="inhabited box, silent Earth")
ax1.set_xlabel("observer time, Myr")
ax1.set_ylabel("count")
ax1.set_title("Who is out there vs who Earth can hear (seed 42)")
ax1.legend(frameon=False, loc="upper left", fontsize=9)

bins = np.linspace(0, max(5.5, max(ag0.max() if len(ag0) else 0,
                                   aa0.max() if len(aa0) else 0) + 0.3), 28)
ax2.hist([aa0, ag0], bins=bins, stacked=True, color=[BLUE, ORANGE],
         edgecolor="white",
         label=["source still alive", "source dead (ghost)"])
ax2.axvline(SCEN["lifetime"], color=INK, lw=1.6, ls="--",
            label=f"civilization lifetime ({SCEN['lifetime']:.0f} Myr)")
ax2.set_xlabel("signal age at Earth (t_now - t_emit), Myr")
ax2.set_ylabel("detections over all epochs")
ax2.set_title("Every signal older than a lifetime is a ghost")
ax2.legend(frameon=False, fontsize=9)

fig.suptitle("The Silent Galaxy: existence, audibility and causality are "
             "three different things", fontsize=13, y=1.00)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_silent_galaxy.png", dpi=150,
            bbox_inches="tight")
print("wrote figures/fig_silent_galaxy.png")
