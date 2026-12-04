"""Week 1: every public ARC-AGI-3 game, three baseline agents, three seeds each, under the leaderboard's rules.

    ARC3_ENV_DIR=/path/outside/git .venv-arc/bin/python arc3/run_week1.py
Writes results/arc3/week1/results.json and summary.md.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402
from agents import AGENTS  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "arc3", "week1")
SEEDS = (0, 1, 2)


def main():
    os.makedirs(OUT, exist_ok=True)
    arc = H.arcade()
    games = sorted(arc.get_environments(), key=lambda e: e.game_id)
    print(f"{len(games)} public games", flush=True)
    res = []
    for name, cls in AGENTS.items():
        t0 = time.time()
        for info in games:
            for seed in SEEDS:
                r = H.play(arc, info, cls(), seed=seed, max_seconds=300)
                r.update(agent=name, seed=seed)
                res.append(r)
        mine = [r for r in res if r["agent"] == name]
        print(f"{name}: score {H.total_score(mine):.3f}%, levels completed {sum(r['levels_completed'] for r in mine)} "
              f"of {sum(r['levels'] for r in mine)} (over {len(SEEDS)} seeds), {time.time() - t0:.0f} s", flush=True)
    json.dump({"games": [g.game_id for g in games], "seeds": SEEDS, "budget_mult": H.BUDGET_MULT, "runs": res},
              open(os.path.join(OUT, "results.json"), "w"), indent=1)
    L = ["# ARC-AGI-3 week 1: baseline agents on the public games", "",
         f"{len(games)} public games, seeds {list(SEEDS)}, budget {H.BUDGET_MULT}x the human baseline per level, "
         "every command counted (RESET included). Score: RHAE, as on the official leaderboard.", "",
         "| Agent | Score (RHAE) | Levels completed (mean per run) | Games with any level completed |",
         "|---|---|---|---|"]
    for name in AGENTS:
        mine = [r for r in res if r["agent"] == name]
        lv = sum(r["levels_completed"] for r in mine) / len(SEEDS)
        anyg = len({r["game_id"] for r in mine if r["levels_completed"] > 0})
        L.append(f"| {name} | {H.total_score(mine):.3f}% | {lv:.1f} of {sum(r['levels'] for r in mine) / len(SEEDS):.0f}"
                 f" | {anyg} of {len(games)} |")
    L += ["", "Per game (levels completed per seed, explorer):", ""]
    for g in games:
        row = [r for r in res if r["game_id"] == g.game_id]
        L.append(f"- {g.game_id} ({row[0]['levels']} levels, human baseline {sum(g.baseline_actions)} actions): " +
                 "; ".join(f"{n} {[r['levels_completed'] for r in row if r['agent'] == n]}" for n in AGENTS))
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
