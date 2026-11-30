# Part A — Paper calculations (Grid World)

> Typed working copy. Copy these steps by hand, photograph/scan the page and save it as
> `part_a/part_a_scan.jpg` (or `.pdf`) — commit it before the code.

Coordinates are (row, column), starting at 1. γ = 0.9, V0 = 0 everywhere.

```text
             Column
          1   2   3   4
Row 1   | . | M | . | G |
Row 2   | . | # | I | H |
Row 3   | S | . | . | . |
```

## A1. The MDP in my own words

- **States:** every non-wall tile the agent can stand on: (1,1), (1,2)M, (1,3), (2,1), (2,3)I,
  (3,1)S, (3,2), (3,3), (3,4) — 9 nonterminal states — plus the two terminal states
  (1,4)G and (2,4)H. The wall (2,2) is not a state.
- **Actions:** up, right, down, left in every nonterminal state (terminals have no actions).
- **Transitions:** from S, `.` and M the chosen direction happens with probability 1. From I the
  chosen direction happens with probability 0.8 and each perpendicular direction with 0.1.
  Any move into the wall or off the map leaves the agent where it was.
- **Rewards:** R(s,a,s') is the reward of the tile s' where the move ends (also when blocked and
  staying in place): -1 for S/`.`/I, -3 for M, +10 for G, -10 for H. After G or H the episode ends:
  V(G) = V(H) = 0 and no further rewards.
- **Goal of the agent:** maximise the expected discounted return
  E[r0 + 0.9·r1 + 0.9²·r2 + …], i.e. reach G cheaply, avoid H, avoid mud and wasted steps.

Update used: `V(k+1,s) = max_a Σ_s' P(s'|s,a) [R(s,a,s') + 0.9·V(k,s')]`.

## A2. V1 (with V0 = 0, so V1(s) = max_a expected immediate reward)

| State | up | right | down | left | **V1** |
|---|---|---|---|---|---|
| (1,1) | stay -1 | M -3 | (2,1) -1 | stay -1 | **-1** |
| (1,2) M | stay on M -3 | (1,3) -1 | wall→stay on M -3 | (1,1) -1 | **-1** |
| (1,3) | stay -1 | G +10 | I -1 | M -3 | **10** |
| (2,1) | (1,1) -1 | wall→stay -1 | S -1 | stay -1 | **-1** |
| (2,3) I | see below | see below | see below | see below | **-1** |
| (3,1) S | (2,1) -1 | (3,2) -1 | stay -1 | stay -1 | **-1** |
| (3,2) | wall→stay -1 | (3,3) -1 | stay -1 | S -1 | **-1** |
| (3,3) | I -1 | (3,4) -1 | stay -1 | (3,2) -1 | **-1** |
| (3,4) | H -10 | stay -1 | stay -1 | (3,3) -1 | **-1** |

Ice (2,3), V0 = 0:
- up: 0.8·(→(1,3): -1) + 0.1·(left→wall, stay on I: -1) + 0.1·(right→H: -10) = -0.8 - 0.1 - 1.0 = **-1.9**
- right: 0.8·(H: -10) + 0.1·(up (1,3): -1) + 0.1·(down (3,3): -1) = -8 - 0.1 - 0.1 = **-8.2**
- down: 0.8·((3,3): -1) + 0.1·(left→wall: -1) + 0.1·(right→H: -10) = **-1.9**
- left: 0.8·(wall, stay: -1) + 0.1·((1,3): -1) + 0.1·((3,3): -1) = **-1.0** ← max

V1 map:

```text
| -1 | -1 | 10 |  G |
| -1 |  # | -1 |  H |
| -1 | -1 | -1 | -1 |
```

## A3. V2 at (1,2), (1,3), (2,3) — using only V1 (terminals = 0)

**(1,2) Mud**
- up: stay on M → -3 + 0.9·V1(1,2) = -3 + 0.9·(-1) = -3.9
- right: (1,3) → -1 + 0.9·10 = **8.0**
- down: wall, stay on M → -3 + 0.9·(-1) = -3.9
- left: (1,1) → -1 + 0.9·(-1) = -1.9
- **V2(1,2) = 8.0 (right)**

**(1,3)**
- up: off the map, stay → -1 + 0.9·10 = 8.0
- right: G → 10 + 0.9·0 = **10.0**
- down: I → -1 + 0.9·(-1) = -1.9
- left: M → -3 + 0.9·(-1) = -3.9
- **V2(1,3) = 10.0 (right)**

**(2,3) Ice** — outcome values first:
- to (1,3): -1 + 0.9·10 = 8.0
- stay on I (blocked by wall): -1 + 0.9·(-1) = -1.9
- to (3,3): -1 + 0.9·(-1) = -1.9
- to H: -10 + 0.9·0 = -10

- up: 0.8·8.0 + 0.1·(-1.9) + 0.1·(-10) = 6.4 - 0.19 - 1.0 = **5.21**
- right: 0.8·(-10) + 0.1·8.0 + 0.1·(-1.9) = -8 + 0.8 - 0.19 = -7.39
- down: 0.8·(-1.9) + 0.1·(-1.9) + 0.1·(-10) = -1.52 - 0.19 - 1.0 = -2.71
- left: 0.8·(-1.9) + 0.1·8.0 + 0.1·(-1.9) = -1.52 + 0.8 - 0.19 = -0.91
- **V2(2,3) = 5.21 (up)**

## A4. Best-action arrows after two rounds

```text
| ?  | →  | →  | G |
| ?  | #  | ↑  | H |
| ?  | ?  | ?  | ? |
```

(only the three requested positions are filled in). There are **no ties** at these three
positions in round 2: right at (1,2) (8.0 vs -1.9), right at (1,3) (10 vs 8), up at (2,3)
(5.21 vs -0.91). (In round 1 there were many ties — e.g. at (1,1) up/down/left all gave -1.)

**Why two rounds are not enough:** V2 only "sees" rewards up to two steps ahead. States farther
from G (e.g. S at (3,1)) still have V = -1 and all their actions look alike, so their greedy
actions are arbitrary. Values keep changing as the +10 propagates backwards, and an action that is
greedy w.r.t. V2 can stop being greedy once V converges. Only when V stops changing (Bellman
equation satisfied, up to tolerance) is the greedy policy guaranteed optimal.
