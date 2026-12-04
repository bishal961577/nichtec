"""Score agents on the dev or held-out public games under the leaderboard's rules (3 seeds each).

    ARC3_ENV_DIR=/path/outside/git .venv-arc/bin/python arc3/run_week.py WEEK SET AGENT[,AGENT...]
SET is dev or heldout (the split in reports/ARC-AGI-3 2026.md). Writes results/arc3/<WEEK>/<SET>.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402
from agents import AGENTS  # noqa: E402
from learner import Learner  # noqa: E402

ALL = dict(AGENTS, learner=Learner)
SETS = {"dev": "ar25 bp35 cd82 dc22 ft09 g50t ka59 lf52 ls20 re86 s5i5 sc25 sk48 su15 tr87".split(),
        "heldout": "cn04 lp85 m0r0 r11l sb26 sp80 tn36 tu93 vc33 wa30".split()}
SEEDS = (0, 1, 2)


def main():
    week, which, names = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "arc3", week)
    os.makedirs(out, exist_ok=True)
    arc = H.arcade()
    games = {g.game_id[:4]: g for g in arc.get_environments()}
    res, summary = [], {}
    for name in names:
        t0 = time.time()
        mine = []
        for gid in SETS[which]:
            for seed in SEEDS:
                r = H.play(arc, games[gid], ALL[name](), seed=seed, max_seconds=300)
                r.update(agent=name, seed=seed)
                mine.append(r)
        res += mine
        summary[name] = {"score": H.total_score(mine),
                         "levels_per_run": sum(r["levels_completed"] for r in mine) / len(SEEDS),
                         "levels_total": sum(r["levels"] for r in mine) / len(SEEDS),
                         "games_with_a_level": sorted({r["game_id"][:4] for r in mine if r["levels_completed"]}),
                         "seconds": round(time.time() - t0)}
        print(name, json.dumps(summary[name]), flush=True)
    json.dump({"set": which, "games": SETS[which], "seeds": SEEDS, "summary": summary, "runs": res},
              open(os.path.join(out, f"{which}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
