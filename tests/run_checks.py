#!/usr/bin/env python3
"""fermi-engine phase 1: correctness checks for the CPU reference engine.

Runs on a generated uniform field (no data files needed), prints PASS/FAIL:
  1. Immortal settlements fill the entire reachable component.
  2. The settlement front never outruns the ship speed.
  3. Sparse launches + short lifetimes drive the settlement extinct.
  4. Same seed reproduces the identical history (determinism).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from settle_cpu import run_settlement, reachable_set

N = 10_000
DENSITY = 0.00846          # pc^-3, the phase 0 midplane value
SIDE = (N / DENSITY) ** (1 / 3)
rng = np.random.default_rng(7)
pos = rng.uniform(-SIDE / 2, SIDE / 2, (N, 3))
print(f"test field: {N} stars, cube side {SIDE:.0f} pc, density {DENSITY}/pc^3")

results = []

# --- check 1 + 2: immortal, eager settlement --------------------------------
out = run_settlement(pos, r_max=10.0, v_ship=10.0, launch_interval=0.5,
                     lifetime=1e12, recover=1.0, t_end=40.0, dt=0.1, seed=42)
reach = reachable_set(out["neighbors"], out["origin_idx"])
filled = int(out["settled"].sum())
ok1 = filled == len(reach)
results.append(("1 reachable component fully settled",
                ok1, f"settled {filled} / reachable {len(reach)} / total {N}"))

# front speed: linear fit of r_front(t) over the growth phase
grow = out["r_front"] < 0.9 * out["r_front"].max()
slope = np.polyfit(out["t"][grow], out["r_front"][grow], 1)[0]
ok2 = slope <= 10.0 * 1.05 and slope > 0
results.append(("2 front speed <= ship speed",
                ok2, f"v_front {slope:.2f} pc/Myr vs v_ship 10.0"))

# --- check 3: extinction regime ----------------------------------------------
out3 = run_settlement(pos, r_max=6.0, v_ship=10.0, launch_interval=50.0,
                      lifetime=2.0, recover=5.0, t_end=100.0, dt=0.1, seed=42)
ok3 = out3["settled"].sum() == 0
results.append(("3 sparse launches + short life -> extinction",
                ok3, f"settled at end: {int(out3['settled'].sum())}"))

# --- check 4: determinism -----------------------------------------------------
a = run_settlement(pos, r_max=10.0, v_ship=10.0, launch_interval=1.0,
                   lifetime=20.0, recover=2.0, t_end=20.0, dt=0.1, seed=123)
b = run_settlement(pos, r_max=10.0, v_ship=10.0, launch_interval=1.0,
                   lifetime=20.0, recover=2.0, t_end=20.0, dt=0.1, seed=123)
ok4 = np.array_equal(a["n_settled"], b["n_settled"]) and \
    np.array_equal(a["settled"], b["settled"])
results.append(("4 determinism (same seed, same history)",
                ok4, f"final n={int(a['settled'].sum())}"))

print()
failed = 0
for name, ok, detail in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    failed += not ok
sys.exit(1 if failed else 0)
