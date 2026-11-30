# HW6 submission

## AI-use declaration

<!-- EDIT THIS to match what you actually did. -->
I used Claude (Anthropic) to help write the Python programs (`src/frozenlake_sim.py`,
`src/gridworld.py`), to check my Part A arithmetic, and to help draft the explanations in this file.
I ran all the code myself, checked that the solver's V1/V2 match my paper work, and all numbers
below come from my own runs saved in `outputs/`.

## Setup and reproduction

Tested with Python 3.13, `gymnasium==1.4.0`, `numpy==2.5.5` (full list in `requirements.txt`).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/frozenlake_sim.py       # Part B -> outputs/partB_*
python src/gridworld.py            # Part C -> outputs/partC_*
```

Both scripts are deterministic (all seeds fixed), so re-running reproduces the same files.

## Part A — Paper calculations

Scan/photo: [`part_a/part_a_scan.jpg`](part_a/part_a_scan.jpg) · typed copy:
[`part_a/part_a_calculations.md`](part_a/part_a_calculations.md) (committed before any code).

**MDP.** States: the 9 non-wall nonterminal tiles + terminals G (1,4) and H (2,4); the wall is not a
state. Actions: up/right/down/left. Transitions: deterministic on S, `.`, M; on ice 0.8 intended,
0.1 each perpendicular; blocked moves stay in place. Reward = reward of the tile the move ends on
(-1 floor/ice, -3 mud, +10 goal, -10 hole), nothing after termination. The agent maximises expected
discounted return with γ = 0.9.

**V1** (V0 = 0, so V1 = best expected immediate reward):

```text
| -1 | -1 | 10 |  G |
| -1 |  # | -1 |  H |
| -1 | -1 | -1 | -1 |
```

Ice (2,3) in round 1: up = 0.8(-1)+0.1(-1)+0.1(-10) = -1.9, right = -8.2, down = -1.9,
left = 0.8(-1, blocked)+0.1(-1)+0.1(-1) = **-1.0**.

**V2** (using V1 only):

| State | up | right | down | left | V2 | Best |
|---|---|---|---|---|---|---|
| (1,2) M | -3+0.9(-1) = -3.9 | -1+0.9(10) = **8.0** | wall: -3.9 | -1+0.9(-1) = -1.9 | **8.0** | → |
| (1,3) | stay: -1+0.9(10) = 8.0 | 10+0 = **10.0** | -1+0.9(-1) = -1.9 | -3+0.9(-1) = -3.9 | **10.0** | → |
| (2,3) I | 0.8(8)+0.1(-1.9)+0.1(-10) = **5.21** | 0.8(-10)+0.1(8)+0.1(-1.9) = -7.39 | 0.8(-1.9)+0.1(-1.9)+0.1(-10) = -2.71 | 0.8(-1.9)+0.1(8)+0.1(-1.9) = -0.91 | **5.21** | ↑ |

No ties at these three positions. Two rounds are not enough because V2 only accounts for rewards
up to two steps ahead: far-away states (e.g. S) still all have -1 and their greedy actions are
arbitrary, and values keep changing as the +10 propagates. Only converged values (Bellman equation
satisfied) guarantee the greedy policy is optimal.

## Part B — FrozenLake

### Fixed policy, written before the experiments

States numbered `row*4+col` (0 = S, 15 = G, holes 5, 7, 11, 12). The policy is hard-coded in
`src/frozenlake_sim.py` and was committed before the first run (see git history):

| State | 0 | 1 | 2 | 3 | 4 | 6 | 8 | 9 | 10 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Action | Down | Left | Down | Left | Down | Down | Right | Down | Down | Right | Right |

Reasoning: follow a 6-step shortest route that never steps directly toward a hole on the
non-slippery map, 0 ↓ 4 ↓ 8 → 9 ↓ 13 → 14 → 15; the other states lead onto a safe shortest route
(e.g. 1 goes left because down is hole 5; 6 goes down because both sides are holes; 10 goes down
because right is hole 11). It is designed for the deterministic map and does not account for slips.

### Results

Rewards are the Gymnasium defaults (1 at G, 0 otherwise); 100-step limit; episode seeds
`1000·batch + i`; random actions come from `numpy.random.default_rng(batch_seed)`.

| Slippery? | Policy | Batch seed | Goals /50 | Holes /50 | Time limits /50 | Success % | Mean steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no | random | 11 | 0 | 50 | 0 | 0% | 7.94 |
| no | random | 22 | 1 | 49 | 0 | 2% | 7.16 |
| no | random | 33 | 2 | 48 | 0 | 4% | 6.66 |
| no | fixed | 11 | 50 | 0 | 0 | 100% | 6.00 |
| no | fixed | 22 | 50 | 0 | 0 | 100% | 6.00 |
| no | fixed | 33 | 50 | 0 | 0 | 100% | 6.00 |
| yes | random | 11 | 1 | 49 | 0 | 2% | 7.98 |
| yes | random | 22 | 3 | 47 | 0 | 6% | 7.66 |
| yes | random | 33 | 1 | 49 | 0 | 2% | 7.16 |
| yes | fixed | 11 | 1 | 49 | 0 | 2% | 5.22 |
| yes | fixed | 22 | 2 | 48 | 0 | 4% | 6.00 |
| yes | fixed | 33 | 1 | 49 | 0 | 2% | 5.14 |

Files: episode rows [`outputs/partB_episodes.csv`](outputs/partB_episodes.csv) (600 rows),
summary [`outputs/partB_summary.md`](outputs/partB_summary.md), text-rendered traces
[`outputs/partB_traces.txt`](outputs/partB_traces.txt) (one success and one failure per condition).
A failure for the fixed policy on the non-slippery map was **never observed** (it is deterministic
and always reaches G in 6 steps). No episode hit the 100-step limit in any condition.

**What slipping changed.** Without slipping the fixed policy is perfect (150/150, always 6 steps)
while random play almost always falls into a hole (3/150). With `is_slippery=True` the agent moves in
the intended direction only 1/3 of the time, so the "shortest path" policy is no longer safe: it
walks next to holes (e.g. at 8, 9, 13, 14), and a sideways slip drops it in. Its success fell to
4/150 — about the same as random play (5/150). A policy designed for a deterministic world is not
good in a stochastic one; a good slippery policy would point *away* from holes so slips are harmless.

**Batch consistency.** Deterministic-fixed is identical in all batches (no randomness affects it).
The other conditions vary between 0–6% success per batch: with only 50 episodes and a success
probability of a few percent, 1 vs 3 goals is just noise. That is why one successful episode is
not evidence: e.g. the slippery fixed policy succeeded in episode 11020 (trace saved), yet it fails
~97% of the time. Only many seeded episodes estimate the success probability.

**Why this is not training.** Both policies are fixed before the run and never change: nothing is
updated from rewards, no values or Q-table are learned. We are only *evaluating* given policies by
Monte-Carlo sampling; training (e.g. Q-learning) would change the policy based on experience.

## Part C — Custom solver

Code: [`src/gridworld.py`](src/gridworld.py). Tile rules (reward, terminal, traversable, slip
probabilities) are read from the `tiles` table in `data/maps.json`; the solver never mentions a
specific letter, so adding `D` and `W` needed no change to value iteration.

### Compare code with paper

From [`outputs/partC_values_policies.txt`](outputs/partC_values_policies.txt):

```text
V1:  | -1 | -1 | 10 | G |      V2(1,2) code=8.0000  paper=8.0   OK
     | -1 |  # | -1 | H |      V2(1,3) code=10.0000 paper=10.0  OK
     | -1 | -1 | -1 | -1 |     V2(2,3) code=5.2100  paper=5.21  OK
```

All nine V1 values and the three V2 values (and every individual action value) match my paper
work, so there were no discrepancies to correct.

### Values, policies and convergence

Synchronous value iteration, stopping when max |V_k+1 − V_k| < 1e-6 (safeguard 10,000).
**Tie-break:** actions whose Q is within 1e-9 of the best are tied; the first in the order
up, right, down, left is chosen. No ties remained in either final policy.

| Map | Iterations | Final max change |
|---|---|---|
| paper | 12 | 2.17e-07 |
| extended | 11 | 2.41e-07 |

```text
Paper map V*                               Paper policy
|  4.200|  8.000| 10.000|   G |            |.→ |M→ |.→ | G |
|  2.780|     # |  5.824|   H |            |.↑ | # |I↑ | H |
|  1.536|  2.818|  4.242|  2.818|          |S→ |.→ |.↑ |.← |

Extended map V*                            Extended policy
|  4.200|  8.000| 10.000|   G |            |.→ |M→ |.→ | G |
|  2.780|     # |  5.824|   H |            |.↑ | # |I↑ | H |
|  1.502|  2.818|  4.242|  2.818|          |S↑ |D→ |.↑ |W← |
```

### Simulation results

Custom simulator, policy = greedy policy above, start at S, 100-step limit, episode seeds
`1000·batch + i` (each episode's RNG seeded with its episode seed). Rows:
[`outputs/partC_episodes.csv`](outputs/partC_episodes.csv).

| Map | Batch seed | Goals /50 | Holes /50 | Time limits /50 | Mean steps | Mean discounted return |
| --- | --- | --- | --- | --- | --- | --- |
| paper | 11 | 47 | 3 | 0 | 5.04 | 2.2297 |
| paper | 22 | 44 | 6 | 0 | 4.96 | 1.4424 |
| paper | 33 | 42 | 8 | 0 | 4.88 | 0.9700 |
| extended | 11 | 50 | 0 | 0 | 5.00 | 1.5020 |
| extended | 22 | 50 | 0 | 0 | 5.00 | 1.5020 |
| extended | 33 | 50 | 0 | 0 | 5.00 | 1.5020 |

Solver values at the start: V*(S) = **1.5358** (paper), **1.5020** (extended).

### Explain your results

- **Paper map — the policy uses the ice.** From S there are two 5-step routes. Safe left route
  S↑(2,1)↑(1,1)→M→(1,3)→G pays the mud cost: −1 −0.9 −0.81·3 −0.729 + 0.6561·10 = **1.502**.
  Bottom route S→(3,2)→(3,3)↑I↑(1,3)→G avoids mud but passes the ice (10% chance of falling into H
  from I when going up, 10% of being blocked and staying on I). Its expected value is **1.536**,
  slightly higher, so the optimal policy goes over the ice and accepts the hole risk. On ice it
  chooses **up** (5.82) — never right (−6.92, 80% hole); left (4.48) is "safer" but slower.
- **Extended map — sand flips the start action.** Sand D at (3,2) makes the bottom route cost
  −2 instead of −1 on step 1, so it is worth 1.536 − 1 = 0.536 and S now goes **up** (1.502, the
  deterministic mud route). Only V(S) changed (1.536 → 1.502, −0.034) and only S's action changed.
- **Where costs matter.** A tile's cost appears in the value of the states that *enter* it, not in
  its own value: V(3,2) and V(3,4) are unchanged although they became sand/water, because from there
  the agent moves away. Water W at (3,4) changes nothing: the agent never enters it (from (3,3) it
  goes up; right into W has Q = −2.46). Mud is still worth entering from (1,1) because it leads
  straight to G.
- **Simulations vs values.** V*(S) is the *expected* infinite-horizon discounted return. On the
  extended map the policy is deterministic, every episode returns exactly 1.5020 = V*(S). On the
  paper map each episode returns one of a few values: **3.122** (straight over the ice, 5 steps,
  123/150 episodes), **1.810** (blocked once and stayed on the ice, 6 steps, 10/150) or **−10.0**
  (slipped into H: −1 −0.9 −0.81 −0.729·10, 17/150). The batch means 2.23, 1.44, 0.97 scatter around
  V*(S) = 1.536 with large variance because each hole costs ~13 relative to a success, and 3 vs 8
  holes in 50 episodes is normal sampling noise. The 100-step limit is irrelevant here (episodes last ~5 steps),
  but in general a truncated simulation drops the tail γ^100·(…) of the infinite sum, and a finite
  sample mean is only an estimate of the expectation, not equal to it.
- **Risk preference.** On the paper map the policy trades a ~10% hole risk for 0.034 more expected
  value — optimal for the expected-return objective, but in the samples 17/150 episodes (≈11%, close to the model's ~11% = 0.1 + 0.1·0.1 + …) ended in a
  hole versus 0/150 on the extended map, where the safer route became optimal.

### Rule checks

[`outputs/partC_rule_checks.txt`](outputs/partC_rule_checks.txt) — all 19 checks pass, including:

- walls/boundaries: (1,2) down into the wall stays at (1,2) and still pays −3; (2,1) right stays;
  (1,1) up and (3,1) left off the map stay; the wall is not a state;
- ice probabilities: for all four actions at (2,3) they sum to 1, e.g. up →
  0.8 (1,3), 0.1 stay on I (blocked by wall), 0.1 hole;
- every non-ice move (including D and W) is deterministic;
- rewards: mud −3, sand −2, water −5, goal +10 (no extra floor cost), hole −10;
- terminals: G and H have no transitions or rewards; V(G) = V(H) = 0.
