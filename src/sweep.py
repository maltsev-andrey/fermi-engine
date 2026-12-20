#!/usr/bin/env python3
"""fermi-engine phase 5: scenario sweeps. Run on srv-tesla-bme (~40 min).

  A. Aurora grid: velocity scale s x probe range r_max, single origin,
     immortal settlements. s scales the peculiar velocities only; s = 0 is
     the cold disk - pure differential shear through the identical code
     path (the control promised in the phase-3 review response).
  B. Silence map: spawn-driven runs across lifetimes, post-processed into
     P(silent | inhabited) over broadcast duty cycles, plus the
     ghost-share ~ <d>/c/L law across two decades of lifetime.
  C. Three named scenarios from scenarios/*.yaml, 3 seeds each.

Results are appended to data/sweep_results.json after every run, so an
interrupted sweep keeps everything finished so far. All lifetimes are
exponential (v1 scope); Hill-Lambert launcher-relative ships stay in the
backlog.
"""

import json
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import EpicyclicField
from lightcones import (LightconeAnalyzer, intersect_unions,
                        merge_intervals, total_length)
from settle_gpu_moving import GpuMovingSettlement

OUT = ROOT / "data" / "sweep_results.json"
SEEDS = [42, 123, 7]
W = 0.003                                   # 3 kyr radio-loud burst
RHO_GRID = [0.1, 1.0, 10.0]                 # bursts per settled Myr

df = pd.read_parquet(ROOT / "data" / "starfield_box.parquet")
pos = df[["x", "y", "z"]].values.astype(np.float64)
vel = df[["vx", "vy", "vz"]].values.astype(np.float64)
obs = int(np.argmin((pos ** 2).sum(axis=1)))
print(f"field: {len(pos)} stars")

results = {"aurora_grid": [], "silence_map": [], "scenarios": []}

def save():
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)


def lightcone_stats(episodes, field, t_end, seed):
    """Continuous + windowed audibility statistics from an event log."""
    tb = episodes["t_birth"]
    td_clip = np.minimum(episodes["t_death"], t_end)
    inhabited = merge_intervals(np.column_stack([tb, td_clip]))
    inh = total_length(inhabited)

    def stats(an):
        _, a_s, a_e, g_s = an.audible_intervals(t_end)
        aud = merge_intervals(np.column_stack([a_s, a_e]))
        det = float((a_e - a_s).sum())
        heard = total_length(intersect_unions(inhabited, aud))
        return {"p_silent_given_inhabited": 1.0 - heard / inh if inh else np.nan,
                "ghost_share": float((a_e - g_s).sum()) / det if det else np.nan}

    cont = stats(LightconeAnalyzer(field, episodes, observer_idx=obs,
                                   box_xy=1000.0))
    rngp = np.random.default_rng(seed + 1000)
    windowed = []
    for rho in RHO_GRID:
        bs = {"star": [], "t_birth": [], "t_death": []}
        for k in range(len(tb)):
            dur = td_clip[k] - tb[k]
            for _ in range(rngp.poisson(rho * dur)):
                bs["star"].append(episodes["star"][k])
                bs["t_birth"].append(tb[k] + rngp.uniform(0, dur))
                bs["t_death"].append(episodes["t_death"][k])
        sub = {"star": np.array(bs["star"], dtype=np.int64),
               "t_birth": np.array(bs["t_birth"]),
               "t_death": np.array(bs["t_death"])}
        st = stats(LightconeAnalyzer(field, sub, observer_idx=obs,
                                     box_xy=1000.0, broadcast_window=W))
        st["duty_cycle"] = rho * W
        st["n_bursts"] = int(len(sub["star"]))
        windowed.append(st)
    return {"inhabited_myr": inh, "continuous": cont, "windowed": windowed}


# ----------------------------------------------------------- A: Aurora grid --
S_GRID = [0.0, 0.25, 0.5, 1.0]
R_GRID = [2.0, 3.0, 4.26, 6.0]
print(f"\n[A] Aurora grid: s {S_GRID} x r_max {R_GRID}, 120 Myr each")
for s in S_GRID:
    field_s = EpicyclicField(pos, vel * s)
    for r in R_GRID:
        t0 = time.time()
        eng = GpuMovingSettlement(pos, None, box_xy=1000.0, r_max=r,
                                  field=field_s)
        out = eng.run(v_ship=10.0, launch_interval=2.0, lifetime=1e12,
                      recover=1.0, t_end=120.0, dt=0.1, seed=42,
                      record_every=100)
        n = out["n_settled"]
        n70 = int(n[len(n) * 70 // 120])
        n_fin = int(out["settled"].sum())
        rate = np.log(n_fin / n70) / 50.0 if n70 > 0 and n_fin > n70 else 0.0
        row = {"s": s, "r_max": r, "settled_120myr": n_fin,
               "efold_rate_per_myr": round(float(rate), 4),
               "wall_s": round(time.time() - t0, 1)}
        results["aurora_grid"].append(row)
        save()
        del out
        cp.get_default_memory_pool().free_all_blocks()
        print(f"  s={s:<4} r={r:<5} settled {n_fin:>7} "
              f"rate {rate:+.4f}/Myr ({row['wall_s']:.0f} s)")

# ----------------------------------------------------------- B: silence map --
L_GRID = [1.0, 5.0, 25.0]
field1 = EpicyclicField(pos, vel)
print(f"\n[B] silence map: lifetime {L_GRID} Myr x duty "
      f"{[r * W for r in RHO_GRID]} x seeds {SEEDS}, 300 Myr each")
eng3 = GpuMovingSettlement(pos, None, box_xy=1000.0, r_max=3.0, field=field1)
for L in L_GRID:
    for seed in SEEDS:
        t0 = time.time()
        out = eng3.run(v_ship=10.0, launch_interval=0.5, lifetime=L,
                       recover=5.0, t_end=300.0, dt=0.1, seed=seed,
                       record_every=10, record_events=True,
                       spawn_interval=2.0, seed_origin=False)
        lc = lightcone_stats(out["episodes"], field1, 300.0, seed)
        row = {"lifetime": L, "seed": seed,
               "episodes": int(len(out["episodes"]["star"])), **lc,
               "wall_s": round(time.time() - t0, 1)}
        results["silence_map"].append(row)
        save()
        del out
        cp.get_default_memory_pool().free_all_blocks()
        print(f"  L={L:<4} seed={seed:<3} eps {row['episodes']:>4} "
              f"inh {lc['inhabited_myr']:.0f} Myr, ghost(cont) "
              f"{lc['continuous']['ghost_share']:.2e}, P(sil) at duty "
              f"{[round(w['p_silent_given_inhabited'], 3) for w in lc['windowed']]} "
              f"({row['wall_s']:.0f} s)")

# ------------------------------------------------------- C: named scenarios --
print("\n[C] named scenarios")
for yml in sorted((ROOT / "scenarios").glob("*.yaml")):
    sc = yaml.safe_load(open(yml))
    eng_c = GpuMovingSettlement(pos, None, box_xy=1000.0,
                                r_max=sc["r_max"], field=field1)
    for seed in SEEDS:
        t0 = time.time()
        out = eng_c.run(v_ship=sc["v_ship"],
                        launch_interval=sc["launch_interval"],
                        lifetime=sc["lifetime"], recover=sc["recover"],
                        t_end=sc["t_end"], dt=sc["dt"], seed=seed,
                        record_every=10, record_events=True,
                        spawn_interval=sc["spawn_interval"],
                        seed_origin=False)
        ep = out["episodes"]
        lc = lightcone_stats(ep, field1, sc["t_end"], seed)
        row = {"scenario": sc["name"], "seed": seed,
               "episodes": int(len(ep["star"])),
               "settled_end": int(out["settled"].sum()),
               "peak_settled": int(out["n_settled"].max()),
               "inhabited_frac": lc["inhabited_myr"] / sc["t_end"],
               "continuous": lc["continuous"], "windowed": lc["windowed"],
               "wall_s": round(time.time() - t0, 1)}
        results["scenarios"].append(row)
        save()
        del out
        cp.get_default_memory_pool().free_all_blocks()
        print(f"  {sc['name']:<14} seed={seed:<3} eps {row['episodes']:>4} "
              f"peak {row['peak_settled']:>5} inh {row['inhabited_frac']:.2f} "
              f"P(sil|duty=3e-3) "
              f"{row['windowed'][1]['p_silent_given_inhabited']:.3f} "
              f"({row['wall_s']:.0f} s)")

print(f"\nwrote {OUT}")
