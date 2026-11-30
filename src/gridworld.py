"""Part C — Grid World MDP built from floor rules in data/maps.json, value iteration,
policy extraction, simulation and rule checks.

The solver knows nothing about specific tile letters: every tile's reward, terminal flag,
traversability and slip probabilities come from the `tiles` table in maps.json, so adding a
floor type means adding a JSON entry only.

Run:  python src/gridworld.py
Writes: outputs/partC_*.txt / .csv / .md
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
CFG = json.loads((ROOT / "data" / "maps.json").read_text())

ACTIONS = CFG["actions"]  # ["up", "right", "down", "left"] — also the tie-break order
DELTA = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}
PERP = {"up": ("left", "right"), "down": ("left", "right"),
        "left": ("up", "down"), "right": ("up", "down")}
ARROW = {"up": "↑", "right": "→", "down": "↓", "left": "←"}
GAMMA = CFG["discount"]
TIE_EPS = 1e-9


class GridMDP:
    def __init__(self, rows, tiles):
        self.grid = [list(r) for r in rows]
        self.tiles = tiles
        self.R, self.C = len(rows), len(rows[0])
        # states = all traversable cells (walls are not states), 1-based (row, col)
        self.states = [(r + 1, c + 1) for r in range(self.R) for c in range(self.C)
                       if tiles[self.grid[r][c]].get("traversable", True)]
        self.start = next(s for s in self.states if self.tile(s) == "S")

    def tile(self, s):
        return self.grid[s[0] - 1][s[1] - 1]

    def rule(self, s):
        return self.tiles[self.tile(s)]

    def is_terminal(self, s):
        return self.rule(s).get("terminal", False)

    def reward(self, s):
        return self.rule(s)["reward"]

    def move(self, s, direction):
        """Deterministic result of trying to move `direction` from s (walls/edges -> stay)."""
        r, c = s[0] + DELTA[direction][0], s[1] + DELTA[direction][1]
        if not (1 <= r <= self.R and 1 <= c <= self.C):
            return s
        if not self.tiles[self.grid[r - 1][c - 1]].get("traversable", True):
            return s
        return (r, c)

    def direction_probs(self, s, a):
        """Which direction is actually executed, depending on the tile we LEAVE."""
        rule = self.rule(s)
        if rule.get("movement") == "slippery":
            p, q = rule["intended"], rule["perpendicular_each"]
            return [(a, p), (PERP[a][0], q), (PERP[a][1], q)]
        return [(a, 1.0)]

    def transitions(self, s, a):
        """List of (prob, next_state, reward). Terminals: no transitions/rewards."""
        if self.is_terminal(s):
            return []
        out = {}
        for d, p in self.direction_probs(s, a):
            s2 = self.move(s, d)
            out[s2] = out.get(s2, 0.0) + p
        return [(p, s2, self.reward(s2)) for s2, p in out.items()]


def q_value(mdp, V, s, a):
    return sum(p * (r + GAMMA * V[s2]) for p, s2, r in mdp.transitions(s, a))


def bellman_update(mdp, V):
    """One synchronous round: uses only the previous round's values."""
    return {s: 0.0 if mdp.is_terminal(s) else max(q_value(mdp, V, s, a) for a in ACTIONS)
            for s in mdp.states}


def value_iteration(mdp, tol, max_iter):
    V = {s: float(CFG["initial_value"]) for s in mdp.states}
    history = [V]
    for k in range(1, max_iter + 1):
        Vn = bellman_update(mdp, V)
        delta = max(abs(Vn[s] - V[s]) for s in mdp.states)
        history.append(Vn)
        V = Vn
        if delta < tol:
            return V, k, delta, True, history
    return V, max_iter, delta, False, history


def greedy(mdp, V, s):
    """Best action(s). Tie rule: actions within 1e-9 are tied; we pick the first in
    the order up, right, down, left."""
    qs = {a: q_value(mdp, V, s, a) for a in ACTIONS}
    best = max(qs.values())
    tied = [a for a in ACTIONS if qs[a] >= best - TIE_EPS]
    return tied[0], tied, qs


def value_map(mdp, V, fmt="{:8.3f}"):
    lines = []
    for r in range(1, mdp.R + 1):
        cells = []
        for c in range(1, mdp.C + 1):
            t = mdp.grid[r - 1][c - 1]
            if not mdp.tiles[t].get("traversable", True):
                cells.append(f"{'#':>8}")
            elif mdp.is_terminal((r, c)):
                cells.append(f"{t + '  0':>8}")
            else:
                cells.append(fmt.format(V[(r, c)]))
        lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines)


def policy_map(mdp, V):
    lines, ties = [], []
    for r in range(1, mdp.R + 1):
        cells = []
        for c in range(1, mdp.C + 1):
            s, t = (r, c), mdp.grid[r - 1][c - 1]
            if not mdp.tiles[t].get("traversable", True):
                cells.append(" # ")
            elif mdp.is_terminal(s):
                cells.append(f" {t} ")
            else:
                a, tied, _ = greedy(mdp, V, s)
                cells.append(f"{t}{ARROW[a]} ")
                if len(tied) > 1:
                    ties.append(f"{s}: tied {tied}, chose {a}")
        lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines), ties


def simulate(mdp, policy, batch_seed, n, max_steps):
    rows = []
    for i in range(n):
        ep_seed = 1000 * batch_seed + i
        rng = np.random.default_rng(ep_seed)
        s, steps, G, disc, outcome = mdp.start, 0, 0.0, 1.0, "time_limit"
        while steps < max_steps:
            a = policy[s]
            dirs = mdp.direction_probs(s, a)
            d = dirs[rng.choice(len(dirs), p=[p for _, p in dirs])][0]
            s = mdp.move(s, d)
            r = mdp.reward(s)
            G += disc * r
            disc *= GAMMA
            steps += 1
            if mdp.is_terminal(s):
                outcome = "goal" if mdp.tile(s) == "G" else "hole"
                break
        rows.append(dict(batch_seed=batch_seed, episode_seed=ep_seed, steps=steps,
                         discounted_return=round(G, 6), outcome=outcome))
    return rows


def rule_checks(tiles):
    out = []
    def check(name, cond):
        out.append(f"[{'PASS' if cond else 'FAIL'}] {name}")
        assert cond, name
    paper = GridMDP(CFG["paper_map"], tiles)
    ext = GridMDP(CFG["extended_map"], tiles)
    # walls / boundaries
    check("(1,2) M moving down into wall (2,2) stays at (1,2)", paper.move((1, 2), "down") == (1, 2))
    check("(2,1) moving right into wall stays at (2,1)", paper.move((2, 1), "right") == (2, 1))
    check("(1,1) moving up off the map stays at (1,1)", paper.move((1, 1), "up") == (1, 1))
    check("(3,1) moving left off the map stays at (3,1)", paper.move((3, 1), "left") == (3, 1))
    check("blocked move on mud still pays mud reward -3",
          paper.transitions((1, 2), "down") == [(1.0, (1, 2), -3)])
    check("wall (2,2) is not a state", (2, 2) not in paper.states)
    # ice probabilities
    for a in ACTIONS:
        tr = paper.transitions((2, 3), a)
        check(f"ice (2,3) action {a}: probabilities sum to 1 ({sum(p for p, _, _ in tr):.6f}) -> {tr}",
              abs(sum(p for p, _, _ in tr) - 1) < 1e-12)
    check("ice up: 0.8 to (1,3), 0.1 blocked->stay (2,3), 0.1 to hole (2,4)",
          sorted(paper.transitions((2, 3), "up")) == sorted([(0.8, (1, 3), -1), (0.1, (2, 3), -1), (0.1, (2, 4), -10)]))
    for m in (paper, ext):
        for s in m.states:
            if m.rule(s).get("movement") != "slippery" and not m.is_terminal(s):
                for a in ACTIONS:
                    tr = m.transitions(s, a)
                    assert len(tr) == 1 and tr[0][0] == 1.0
    check("all non-ice moves (incl. sand D and water W) are deterministic", True)
    # floor rewards
    check("mud reward -3: entering (1,2) from (1,1)", paper.transitions((1, 1), "right") == [(1.0, (1, 2), -3)])
    check("sand reward -2: entering (3,2) from S on extended map", ext.transitions((3, 1), "right") == [(1.0, (3, 2), -2)])
    check("water reward -5: entering (3,4) from (3,3) on extended map", ext.transitions((3, 3), "right") == [(1.0, (3, 4), -5)])
    check("goal +10 with no extra floor cost", paper.transitions((1, 3), "right") == [(1.0, (1, 4), 10)])
    check("hole -10", paper.transitions((3, 4), "up") == [(1.0, (2, 4), -10)])
    # terminal handling
    check("goal and hole have no transitions/rewards after termination",
          paper.transitions((1, 4), "up") == [] and paper.transitions((2, 4), "left") == [])
    V, *_ = value_iteration(paper, 1e-6, 10000)
    check("V(G) = V(H) = 0 after value iteration", V[(1, 4)] == 0 and V[(2, 4)] == 0)
    return "\n".join(out)


def solve_and_report(name, rows, tiles, report):
    mdp = GridMDP(rows, tiles)
    s = CFG["solver"]
    V, iters, delta, conv, hist = value_iteration(mdp, s["tolerance"], s["max_iterations"])
    pol_txt, ties = policy_map(mdp, V)
    policy = {st: greedy(mdp, V, st)[0] for st in mdp.states if not mdp.is_terminal(st)}
    report.append(f"===== {name} map =====")
    report.append("\n".join(rows))
    report.append(f"\nV1:\n{value_map(mdp, hist[1])}")
    report.append(f"\nV2:\n{value_map(mdp, hist[2])}")
    status = "converged" if conv else "DID NOT CONVERGE (safeguard reached)"
    report.append(f"\n{status} after {iters} iterations, final max |change| = {delta:.3e}")
    report.append(f"\nFinal values V*:\n{value_map(mdp, V)}")
    report.append(f"\nGreedy policy (tie-break order: up, right, down, left):\n{pol_txt}")
    report.append("Ties in final policy: " + ("; ".join(ties) if ties else "none"))
    report.append("\nQ-values at every nonterminal state (final V):")
    for st in mdp.states:
        if not mdp.is_terminal(st):
            _, tied, qs = greedy(mdp, V, st)
            report.append(f"  {st} {mdp.tile(st)}: " + ", ".join(f"{a}={q:.4f}" for a, q in qs.items())
                          + f"  -> {tied}")
    report.append("")
    return mdp, V, hist, policy


def main():
    OUT.mkdir(exist_ok=True)
    tiles = CFG["tiles"]

    checks = rule_checks(tiles)
    (OUT / "partC_rule_checks.txt").write_text(checks + "\n")
    print(checks, "\n")

    report = []
    paper, Vp, hist, pol_p = solve_and_report("paper", CFG["paper_map"], tiles, report)
    # Paper comparison
    cmp = ["===== Comparison with Part A paper work ====="]
    paper_v1 = {(1, 1): -1, (1, 2): -1, (1, 3): 10, (2, 1): -1, (2, 3): -1,
                (3, 1): -1, (3, 2): -1, (3, 3): -1, (3, 4): -1}
    paper_v2 = {(1, 2): 8.0, (1, 3): 10.0, (2, 3): 5.21}
    for st, v in paper_v1.items():
        cmp.append(f"V1{st}: code={hist[1][st]:.4f} paper={v}  {'OK' if abs(hist[1][st]-v)<1e-9 else 'MISMATCH'}")
    for pos in CFG["paper_v2_positions"]:
        st = tuple(pos)
        qs = {a: q_value(paper, hist[1], st, a) for a in ACTIONS}
        cmp.append(f"V2{st}: code={hist[2][st]:.4f} paper={paper_v2[st]}  "
                   f"{'OK' if abs(hist[2][st]-paper_v2[st])<1e-9 else 'MISMATCH'}   Q from V1: "
                   + ", ".join(f"{a}={q:.4f}" for a, q in qs.items()))
    report = cmp + [""] + report
    ext, Ve, _, pol_e = solve_and_report("extended", CFG["extended_map"], tiles, report)

    # value / policy differences
    report.append("===== Extended minus paper (common nonterminal states) =====")
    for st in paper.states:
        if not paper.is_terminal(st):
            report.append(f"  {st} {paper.tile(st)}->{ext.tile(st)}: V paper={Vp[st]:.4f} ext={Ve[st]:.4f} "
                          f"diff={Ve[st]-Vp[st]:+.4f}; action {pol_p[st]} -> {pol_e[st]}"
                          + ("" if pol_p[st] == pol_e[st] else "  CHANGED"))
    txt = "\n".join(report)
    (OUT / "partC_values_policies.txt").write_text(txt + "\n")
    print(txt)

    # Simulations
    sim = CFG["simulation"]
    table = ["| Map | Batch seed | Goals /50 | Holes /50 | Time limits /50 | Mean steps | Mean discounted return |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    all_rows = []
    for name, mdp, pol, V in (("paper", paper, pol_p, Vp), ("extended", ext, pol_e, Ve)):
        for b in sim["batch_seeds"]:
            rs = simulate(mdp, pol, b, sim["episodes_per_batch"], sim["max_steps"])
            for r in rs:
                r["map"] = name
            all_rows += rs
            g = sum(r["outcome"] == "goal" for r in rs)
            h = sum(r["outcome"] == "hole" for r in rs)
            t = sum(r["outcome"] == "time_limit" for r in rs)
            table.append(f"| {name} | {b} | {g} | {h} | {t} | {np.mean([r['steps'] for r in rs]):.2f} | "
                         f"{np.mean([r['discounted_return'] for r in rs]):.4f} |")
        table.append(f"| {name} | V*(S) from solver | | | | | {V[mdp.start]:.4f} |")
    with open(OUT / "partC_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["map", "batch_seed", "episode_seed", "steps", "discounted_return", "outcome"])
        w.writeheader()
        w.writerows(all_rows)
    (OUT / "partC_simulation_summary.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
