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
