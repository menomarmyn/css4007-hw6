"""Part B — repeated FrozenLake-v1 (4x4) simulations with Gymnasium.

Run:  python src/frozenlake_sim.py
Writes: outputs/partB_episodes.csv, outputs/partB_summary.md, outputs/partB_traces.txt
"""
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
CFG = json.loads((ROOT / "data" / "maps.json").read_text())["simulation"]

MAX_STEPS = CFG["max_steps"]           # 100
BATCH_SEEDS = CFG["batch_seeds"]       # 11, 22, 33
N_EPISODES = CFG["episodes_per_batch"] # 50

# FrozenLake actions: 0 = left, 1 = down, 2 = right, 3 = up
LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
ANAME = {LEFT: "Left", DOWN: "Down", RIGHT: "Right", UP: "Up"}

# Map (state = row*4 + col):
#   S F F F     0  1  2  3
#   F H F H     4  5  6  7
#   F F F H     8  9 10 11
#   H F F G    12 13 14 15
GOAL = 15
HOLES = {5, 7, 11, 12}

# Fixed policy, written from the map BEFORE running any experiment.
# Shortest safe route on the non-slippery map: 0 v 4 v 8 > 9 v 13 > 14 > 15,
# every other non-terminal state is pointed onto a safe shortest path to G.
FIXED_POLICY = {
    0: DOWN,   # down the left column, away from the hole at 5
    1: LEFT,   # down would be hole 5; go back to the left column
    2: DOWN,   # 2 -> 6 -> 10 -> 14 -> 15 is also a shortest route
    3: LEFT,   # down would be hole 7
    4: DOWN,   # right would be hole 5
    6: DOWN,   # left = hole 5, right = hole 7
    8: RIGHT,  # down would be hole 12
    9: DOWN,
    10: DOWN,  # right would be hole 11
    13: RIGHT,
    14: RIGHT, # into the goal
}


def render_text(env):
    """Text render with the ANSI highlight replaced by [ ] so traces read well on GitHub."""
    return env.render().replace("\x1b[41m", "[").replace("\x1b[0m", "]")


def run_episode(env, policy_name, episode_seed, rng, render=False):
    """Run one episode; return (steps, total_reward, outcome, trace_text)."""
    trace = io.StringIO()
    state, _ = env.reset(seed=episode_seed)
    if render:
        trace.write(render_text(env))
    total, steps, outcome = 0.0, 0, "time_limit"
    while steps < MAX_STEPS:
        if policy_name == "random":
            action = int(rng.integers(0, 4))
        else:
            action = FIXED_POLICY[state]
        state, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        total += reward
        if render:
            trace.write(f"\nstep {steps}: action={ANAME[action]} -> state {state}, reward {reward}\n")
            trace.write(render_text(env))
        if terminated:  # terminal outcome wins even on the 100th step
            outcome = "goal" if state == GOAL else "hole"
            break
        if truncated:
            outcome = "time_limit"
            break
    return steps, total, outcome, trace.getvalue()


def main():
    OUT.mkdir(exist_ok=True)
    rows, traces = [], []
    found = {}  # (condition, outcome) -> trace
    for slippery in (False, True):
        env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=slippery,
                       max_episode_steps=MAX_STEPS, render_mode="ansi")
        for policy in ("random", "fixed"):
            cond = f"{'slippery' if slippery else 'deterministic'}_{policy}"
            for b in BATCH_SEEDS:
                rng = np.random.default_rng(b)  # seeds the random-action generator
                for i in range(N_EPISODES):
                    ep_seed = 1000 * b + i
                    steps, total, outcome, _ = run_episode(env, policy, ep_seed, rng)
                    rows.append(dict(condition=cond, slippery=slippery, batch_seed=b,
                                     episode_seed=ep_seed, policy=policy, steps=steps,
                                     total_reward=total, outcome=outcome))
                    key = (cond, "success" if outcome == "goal" else "failure")
                    if key not in found:
                        found[key] = (ep_seed, outcome, policy, slippery)
        env.close()

    with open(OUT / "partB_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Summary table, one line per batch
    lines = ["| Slippery? | Policy | Batch seed | Goals /50 | Holes /50 | Time limits /50 | Success % | Mean steps |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for slippery in (False, True):
        for policy in ("random", "fixed"):
            for b in BATCH_SEEDS:
                rs = [r for r in rows if r["slippery"] == slippery and r["policy"] == policy and r["batch_seed"] == b]
                g = sum(r["outcome"] == "goal" for r in rs)
                h = sum(r["outcome"] == "hole" for r in rs)
                t = sum(r["outcome"] == "time_limit" for r in rs)
                ms = np.mean([r["steps"] for r in rs])
                lines.append(f"| {'yes' if slippery else 'no'} | {policy} | {b} | {g} | {h} | {t} | {100*g/len(rs):.0f}% | {ms:.2f} |")
    (OUT / "partB_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Re-run the first observed success / failure for each condition with text rendering.
    # (Re-running with the same episode seed and a freshly seeded rng reproduces it exactly for
    # the fixed policy; for the random policy we replay the batch rng up to that episode.)
    for (cond, kind), (ep_seed, outcome, policy, slippery) in sorted(found.items()):
        env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=slippery,
                       max_episode_steps=MAX_STEPS, render_mode="ansi")
        b, i = divmod(ep_seed, 1000)
        rng = np.random.default_rng(b)
        for j in range(i):  # advance the rng exactly as in the batch
            run_episode(env, policy, 1000 * b + j, rng)
        steps, total, out2, tr = run_episode(env, policy, ep_seed, rng, render=True)
        assert out2 == outcome
        traces.append(f"===== {cond} — {kind} (episode seed {ep_seed}, outcome {outcome}, "
                      f"{steps} steps, reward {total}) =====\n{tr}\n")
        env.close()
    for cond in ("deterministic_random", "deterministic_fixed", "slippery_random", "slippery_fixed"):
        for kind in ("success", "failure"):
            if (cond, kind) not in found:
                traces.append(f"===== {cond} — {kind}: NEVER OBSERVED in 150 episodes =====\n")
    (OUT / "partB_traces.txt").write_text("\n".join(traces))


if __name__ == "__main__":
    main()
