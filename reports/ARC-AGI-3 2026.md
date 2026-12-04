# ARC-AGI-3: building a learn-by-doing agent (started 4 December 2026)

**The single target.** The owner's goal is AGI by any route. The working definition: a system that learns new things
as efficiently as a person does, from little experience, by itself, by trying things. ARC-AGI-3 measures exactly that:
games with no instructions, no stated rules and no stated goal, scored by how many moves an agent needs compared with
first-time human players. At launch (March 2026) humans solved 100% of the games and frontier AI systems scored below
1% (ARC-AGI-3 paper, arXiv 2603.24621). One number is raised: the ARC-AGI-3 score. One report a week, no side quests,
GPU money only with the owner's approval.

## Rules kept exactly (`arc3/harness.py`)

- The agent sees only what a player sees: the screen after each move, the game state, the levels completed, the number
  of levels and the available actions. It never reads or copies the game's code or state.
- Every command counts as an action, RESET included.
- Each level stops at 5x the human-baseline moves (the official leaderboard's budget, paper section 4.3).
- Score (RHAE): per completed level, min((human moves / agent moves)^2, 1.15); per game, the average weighted by the
  level number, capped at the weighted share of levels completed; overall, the mean over games.
- **Checked:** on three runs that completed a level, the harness's scores and per-level move counts are identical to
  the toolkit's own scorecard (4.762, 0.360 and 0.362).

Setup: the official toolkit `arc-agi` 0.9.10 (Python 3.12), anonymous key, the 25 public games, played locally at about
4,500 moves a second on a CPU. The games' code is downloaded on first use and kept out of git.

## Week 1: where we start (`arc3/run_week1.py`, `results/arc3/week1/`)

The 25 public games have 6-10 levels each; humans need 171-1,843 moves for a whole game (a median of 30 for level 1).
Three baseline agents, three seeds each:

| Agent | Score (RHAE) | Levels completed per run | Games with any level completed |
|---|---|---|---|
| random: any available action, clicks anywhere | 0.113% | 1.7 of 183 | 3 of 25 |
| random-obj: clicks land on objects | 0.234% | 2.7 of 183 | 4 of 25 |
| explorer: maps every screen, tries every action once per screen | 0.035% | 2.0 of 183 | 4 of 25 |

- **All three are below 1%,** in the same range as frontier AI at launch. These are the public games; the official
  leaderboard uses hidden ones.
- **Systematic exploration did no better than random.** With 5x the human moves, mapping every screen and trying
  every action costs far too many moves. Humans are not exhaustive: they watch what a move does, guess the rule and
  the goal, and test the guess. That is the gap to close.
- **The levels that were completed are mostly level 1** of r11l, sp80, cd82, vc33 and lp85, and never efficiently.

## Week 2 split, fixed before looking at any game screen

To guard against tuning to the games I study, the 25 public games are split by a hash of their names
(sha256 of "arc3-split-" + game id; the first 15 in hash order are dev):
- **dev (15), studied and tuned on:** ar25, bp35, cd82, dc22, ft09, g50t, ka59, lf52, ls20, re86, s5i5, sc25, sk48,
  su15, tr87.
- **held-out (10), not looked at and scored only at the end of each week:** cn04, lp85, m0r0, r11l, sb26, sp80, tn36,
  tu93, vc33, wa30.

The week 1 baselines were run on all 25 before this split; their per-game counts were printed but no screen was looked
at. The official leaderboard's hidden games remain the real test.

## Next: week 2, the learn-by-doing agent

1. **Watch what each action does:** which object moves, which colour changes, what stays still; find what the player
   controls.
2. **Guess the goal and the rules** as small programs (reach this object, match these colours, fill this shape), and
   choose the move that best tells the guesses apart.
3. **Carry what it learned to the next level.** A game's mechanics stay the same across levels, and later levels weigh
   more in the score, so learning on level 1 and being quick afterwards is where the score is.
4. Every change is scored on the 25 public games against these baselines; nothing is kept unless it raises the score.

## Week 2 result: the first learn-by-doing agent (`arc3/learner.py`, `arc3/perceive.py`, `results/arc3/week2/`)

Developed on the 15 dev games only; then scored once on the 10 held-out games. Three seeds each, the same rules as
week 1.

| Agent | Dev (15 games) | **Held-out (10 games, unseen)** | All 25 |
|---|---|---|---|
| random | 0.007% | 0.272% | 0.113% |
| random-obj | 0.155% | 0.353% | 0.234% |
| explorer | 0.000% | 0.087% | 0.035% |
| **learner (week 2)** | **0.469%** | **0.655%** | **0.543%** |

- **On the unseen games the learner scores about 1.9x the best baseline** (0.655% against 0.353%). It completes the
  same number of levels per run as clicking on objects (2.0 of 72) but in far fewer moves. Ten games and three seeds
  are few, so the size of the gain is uncertain; its direction held on both sets.
- **Level 1 at human speed on three dev games:** ls20 in 22 moves (human 22), ka59 in 29-30 (human 28), lf52 in
  63-72 (human 32). On the held-out games it completes level 1 of lp85, r11l and vc33.
- **Still under 1%, and no level 2 anywhere.** These are public games; the official leaderboard's hidden games are
  harder to compare against.

**What the learner does, all of it general (no game-specific rules):**
1. Tries each action once and watches the screen: the piece that moves is the player, and each key gets a step. Keys
   it could not test (blocked at the start) get the documented meaning (1 up, 2 down, 3 left, 4 right) with the
   learned step size, checked when used.
2. Finds the player's whole body (parts that move with it), tracks it even when identical copies exist, and plans
   routes with the moves it knows, learning walls from moves that did nothing.
3. Visits salient objects one by one (rare colours, small things, shapes like the player's: slots, outlines, locks),
   landing on same-shaped ones, presses "interact" only where it has had an effect, and remembers which kind of object
   ended a level.
4. Clicks objects that look like ones whose clicks changed something, never the same one twice on the same screen;
   when moving has run out of ideas and a click changes things, it re-checks which piece the arrows now control (this
   is what solved ka59).

**What failed, seen on dev traces:**
- Level 2s add a mechanism: in ls20 a "changer" must be stepped on until the key matches the lock; in ka59 several
  pieces must each go into the outline that fits it; in g50t a switch opens a gate. The learner has no way yet to work
  these out.
- Puzzles where clicks must make one pattern match another (ft09, sc25) are untouched.
- Ranking targets by shape similarity alone added nothing measurable this week.

## Next: week 3

1. **Fit pieces into slots:** pair every movable piece with the outline whose hole fits it, select it (click) and move
   it there, piece by piece (ka59 level 2 and similar).
2. **Changers:** when reaching the goal does not end the level, find what visiting other objects changes, and repeat
   the change until the goal accepts (ls20 level 2: make the key match the lock).
3. **Make it match:** for click puzzles, find a reference pattern on screen and click until the grid matches it.
4. Carry each game's learned rules into its next level, where the score is.

## Week 3 result: level-2 mechanisms, and a held-out setback (`results/arc3/week3/`)

| Learner | Dev (15 games) | **Held-out (10 games)** |
|---|---|---|
| week 2 | 0.469% | **0.655%** |
| week 3 | **0.536%** | 0.476% |

**On the dev games it improved; on the held-out games it got worse.** Week 2 had completed level 1 of lp85 (one seed
of three), vc33 (one seed, two levels) and r11l (all three). Week 3 completes only r11l (all three, in 5-14 moves
against the human's 22). Three seeds and ten games are noisy, and week 2's extra levels came on single seeds, but the
honest reading is that week 3's changes did not generalise. The held-out games were not looked at, and nothing is
being tuned to recover them. Week 2's agent stays in the history (commit d01cf8a).

**What changed in week 3 (all general):**
- **Change spots:** the agent remembers where standing changed something away from it (a key turning, a dial), and
  once every target has been tried it alternates: stand on the spot, then try the goal again. It ignores meters (an
  energy bar or move counter, learned as places where only a few cells change on ordinary moves) and respawns (a jump
  that is not a key's step). On ls20 level 2 it now finds the right spot (the plus that turns the key). It still fails
  that level, because its energy runs out between the plus and the lock: the level needs the energy pickups too.
- **Clicks:** objects not yet clicked on this level come first. This solved lf52 level 1 on all three dev seeds, two of
  them faster than the human (17 and 23 moves against 32).
- **Small items are stepped on, bigger things are reached.**
- **Tried and dropped, by dev score:** following the player by its expected place when it overlaps something. It is
  more correct (in ka59 the old code wrongly read "touching the other piece" as a wall), yet slowed ka59 from 30 to 44
  moves; dev score 0.446% with it, 0.536% without.

**Still no level 2 anywhere.**

**Lessons for the method:**
- Hand-writing one mechanism at a time (keys, slots, gates, energy) is slow, and gains on the games I study do not
  carry over reliably. That is the same "toy wins, real losses" pattern as before, now in miniature.
- Three seeds are too few to see effects of this size. **From week 4, every score uses 10 seeds** (fixed now, before
  any week 4 run).

## Next: week 4, learning the game's rules from its own play

Instead of writing more mechanisms by hand, let the agent learn a model of each game from its own moves: a small
network, trained on the CPU while it plays, that predicts which actions and which click points change the screen and
how. The agent then prefers actions its model expects to matter, the way the strongest early ARC-AGI-3 agents did
(the ARC-AGI-3 paper describes action-effect prediction and graph exploration). This is learning by doing in the
literal sense: the agent's own experience becomes its knowledge of the game, carried into the next level.
