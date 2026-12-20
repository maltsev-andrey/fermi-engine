#!/usr/bin/env python3
"""fermi-engine phase 4 (recompute, correct c): the Silent Galaxy experiment.
Run on srv-tesla-bme.

Two layers, honestly separated after the P0 review:

  SIMULATION (Myr): civilizations born as a Poisson process (one per ~2 Myr,
  scenario choice with the epistemic status of f_l), live ~5 Myr, expand
  with phase-3 physics. One GPU run per seed; everything below is exact
  post-processing of its event log.

  LIGHT (kyr): light crosses the box in <= ~3.3 kyr, so with CONTINUOUS
  broadcasting existence and audibility nearly coincide - measured exactly
  here via audibility intervals (no epoch grid). The Fermi-relevant regime
  is BRIEF radio-loud phases: each settlement emits Poisson bursts of
  duration W ~ kyr at rate rho per Myr of settled life (humanity's radio
  age is ~a century). The headline is P(Earth silent | box inhabited) as a
  function of the duty cycle delta = W * rho.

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
from lightcones import (LightconeAnalyzer, intersect_unions,
                        merge_intervals, total_length)
from settle_gpu_moving import GpuMovingSettlement

SEEDS = [42, 123, 7]
SCEN = dict(r_max=3.0, v_ship=10.0, launch_interval=0.5, lifetime=5.0,
            recover=5.0, spawn_interval=2.0, t_end=300.0, dt=0.1)
W_KYR = 3.0                                   # radio-loud burst, kyr
RHO_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]         # bursts per Myr of settled life

df = pd.read_parquet(ROOT / "data" / "starfield_box.parquet")
pos = df[["x", "y", "z"]].values.astype(np.float64)
vel = df[["vx", "vy", "vz"]].values.astype(np.float64)
obs = int(np.argmin((pos ** 2).sum(axis=1)))
field = EpicyclicField(pos, vel)
eng = GpuMovingSettlement(pos, vel, box_xy=1000.0, r_max=SCEN["r_max"])
T = SCEN["t_end"]
W = W_KYR * 1e-3
print(f"field: {len(pos)} stars; spawn ~{SCEN['spawn_interval']} Myr, "
      f"lifetime {SCEN['lifetime']} Myr, light across box ~3.3 kyr; "
      f"W = {W_KYR} kyr, rho grid {RHO_GRID}, seeds {SEEDS}")


def interval_stats(an, inhabited):
    """Exact audibility statistics from the analyzer's episodes."""
    _, a_s, a_e, g_s = an.audible_intervals(T)
    aud = merge_intervals(np.column_stack([a_s, a_e]))
    det_total = float((a_e - a_s).sum())           # detection-time, per source
    ghost_total = float((a_e - g_s).sum())         # posthumous part of it
    heard = total_length(intersect_unions(inhabited, aud))
    inh = total_length(inhabited)
    return {"p_silent_given_inhabited": 1.0 - heard / inh if inh else np.nan,
            "ghost_share_of_detection_time": ghost_total / det_total
            if det_total else np.nan,
            "n_broadcast_windows": int(len(a_s)),
            "audible_union_myr": total_length(aud)}


def run_seed(seed):
    t0 = time.time()
    run = eng.run(v_ship=SCEN["v_ship"],
                  launch_interval=SCEN["launch_interval"],
                  lifetime=SCEN["lifetime"], recover=SCEN["recover"],
                  t_end=T, dt=SCEN["dt"], seed=seed, record_every=10,
                  record_events=True, spawn_interval=SCEN["spawn_interval"],
                  seed_origin=False)
    ep = run["episodes"]
    tb = ep["t_birth"]
    td_clip = np.minimum(ep["t_death"], T)
    inhabited = merge_intervals(np.column_stack([tb, td_clip]))

    # (A) continuous broadcasting: existence vs audibility at the real c
    an_c = LightconeAnalyzer(field, ep, observer_idx=obs, box_xy=1000.0)
    cont = interval_stats(an_c, inhabited)

    # (B) brief radio-loud phases: Poisson bursts inside each episode
    rngp = np.random.default_rng(seed + 1000)
    grid, subs = [], {}
    for rho in RHO_GRID:
        bs_star, bs_start, bs_death = [], [], []
        for k in range(len(tb)):
            dur = td_clip[k] - tb[k]
            for _ in range(rngp.poisson(rho * dur)):
                bs_star.append(ep["star"][k])
                bs_start.append(tb[k] + rngp.uniform(0, dur))
                bs_death.append(ep["t_death"][k])
        sub = {"star": np.array(bs_star, dtype=np.int64),
               "t_birth": np.array(bs_start), "t_death": np.array(bs_death)}
        subs[rho] = sub
        an_w = LightconeAnalyzer(field, sub, observer_idx=obs,
                                 box_xy=1000.0, broadcast_window=W)
        st = interval_stats(an_w, inhabited)
        st["rho_per_myr"] = rho
        st["duty_cycle"] = rho * W
        grid.append(st)

    out = {"seed": seed, "episodes": int(len(tb)),
           "inhabited_myr": total_length(inhabited),
           "continuous": cont, "windowed": grid,
           "wall_s": round(time.time() - t0, 1)}
    print(f"seed {seed}: {out['episodes']} episodes, inhabited "
          f"{out['inhabited_myr']:.0f}/{T:.0f} Myr; continuous: "
          f"P(silent|inh) = {cont['p_silent_given_inhabited']:.5f}, "
          f"ghost share = {cont['ghost_share_of_detection_time']:.2e}; "
          f"windowed rho=1: P(silent|inh) = "
          f"{grid[2]['p_silent_given_inhabited']:.3f} "
          f"({out['wall_s']:.0f} s)")
    return out, run, inhabited, subs


results = []
for i, seed in enumerate(SEEDS):
    res, run, inhabited, subs = run_seed(seed)
    results.append(res)
    if i == 0:
        run0, sub0 = run, subs[1.0]

out = {"scenario": {**SCEN, "W_kyr": W_KYR, "rho_grid": RHO_GRID},
       "seeds": results}
with open(ROOT / "data" / "silent_galaxy_result.json", "w") as f:
    json.dump(out, f, indent=1)
pc = [r["continuous"]["p_silent_given_inhabited"] for r in results]
print(f"continuous, across seeds: P(silent|inhabited) = {np.mean(pc):.5f} "
      f"(range {min(pc):.5f}-{max(pc):.5f}) - existence ~ audibility at "
      "the real c")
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

# panel A: inhabited vs heard, seed 42, rho = 1
ep0 = run0["episodes"]
tg = np.arange(0.0, T + 1e-9, 1.0)
n_alive = np.array([int(((ep0["t_birth"] <= t)
                         & (np.minimum(ep0["t_death"], T + 1) > t)).sum())
                    for t in tg])
an0 = LightconeAnalyzer(field, sub0, observer_idx=obs, box_xy=1000.0,
                        broadcast_window=W)
_, a_s0, a_e0, _ = an0.audible_intervals(T)

ax1.fill_between(tg, 0, n_alive, step="mid", color=BLUE, alpha=0.25,
                 label="civilizations alive")
ax1.plot(tg, n_alive, color=BLUE, lw=1.2, drawstyle="steps-mid")
mid = 0.5 * (a_s0 + a_e0)
ax1.scatter(mid, np.full(len(mid), -0.45), marker="|", s=110, color=ORANGE,
            label=f"Earth hears a signal ({W_KYR:.0f} kyr burst)")
ax1.set_xlabel("time, Myr")
ax1.set_ylabel("civilizations alive")
ax1.set_ylim(-0.9, max(n_alive) + 1)
ax1.set_title(f"A living galaxy, almost always silent (seed 42, "
              f"rho = 1/Myr): {len(mid)} audible moments in 300 Myr")
ax1.legend(frameon=False, loc="upper left", fontsize=9)

# panel B: silence vs duty cycle
duty = np.array([g["duty_cycle"] for g in results[0]["windowed"]])
for r, mkr in zip(results, ("o", "s", "^")):
    ps = [g["p_silent_given_inhabited"] for g in r["windowed"]]
    ax2.plot(duty, ps, marker=mkr, lw=1.2, ms=6, alpha=0.85,
             label=f"seed {r['seed']}")
pc_mean = np.mean(pc)
ax2.axhline(pc_mean, color=INK, lw=1.4, ls="--",
            label=f"continuous broadcast ({pc_mean:.4f})")
ax2.set_xscale("log")
ax2.set_xlabel("broadcast duty cycle  W x rho")
ax2.set_ylabel("P(Earth silent | box inhabited)")
ax2.set_ylim(0, 1.02)
ax2.set_title("Silence is a duty-cycle effect, not a distance effect")
ax2.legend(frameon=False, fontsize=9)

fig.suptitle("The Silent Galaxy at the real speed of light: who exists vs "
             "who is heard", fontsize=13, y=1.00)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_silent_galaxy.png", dpi=150,
            bbox_inches="tight")
print("wrote figures/fig_silent_galaxy.png")
