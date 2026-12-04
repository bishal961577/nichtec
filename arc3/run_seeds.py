"""Score agents on the dev or held-out public games with 10 seeds, four games at a time (one process each).

    ARC3_ENV_DIR=/path/outside/git .venv-arc/bin/python arc3/run_seeds.py WEEK SET AGENT[,AGENT...] [SEEDS]
Writes results/arc3/<WEEK>/<SET>_<AGENTS>_<N>seeds.json.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402

FLAGS = ("meters", "alternate", "use_spots", "step_on_small", "respawn", "use_ghost", "novel_clicks_first", "novel_tiebreak", "win_stay")
SETS = {"dev": "ar25 bp35 cd82 dc22 ft09 g50t ka59 lf52 ls20 re86 s5i5 sc25 sk48 su15 tr87".split(),
        "heldout": "cn04 lp85 m0r0 r11l sb26 sp80 tn36 tu93 vc33 wa30".split()}


def agent(name):
    from agents import AGENTS
    from effect import Effect, Hybrid
    from learner import Learner
    if name == "learner-week2":
        import importlib.util
        spec = importlib.util.spec_from_file_location("learner_week2", os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "frozen", "learner_week2.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Learner()
    if name.startswith("learner+") or name == "learner-none":     # week 5: switches on the learner, e.g. learner+meters
        a = Learner()
        for flag in FLAGS:
            setattr(a, flag, False)
        for flag in name.split("+")[1:]:
            assert flag in FLAGS, flag
            setattr(a, flag, True)
        a.label = name                  # the random stream stays the learner's own, as in week 2
        return a
    return dict(AGENTS, learner=Learner, effect=Effect, hybrid=Hybrid)[name]()


def job(args):
    name, gid, seed = args
    arc = H.arcade(offline=True)
    info = {g.game_id[:4]: g for g in arc.get_environments()}[gid]
    r = H.play(arc, info, agent(name), seed=seed, max_seconds=600)
    r.update(agent=name, seed=seed)
    return r


def main():
    week, which, names = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    seeds = range(int(sys.argv[4]) if len(sys.argv) > 4 else 10)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "arc3", week)
    os.makedirs(out, exist_ok=True)
    H.arcade().get_environments()                  # make sure every game is downloaded before going offline
    res, summary = [], {}
    with Pool(4) as pool:
        for name in names:
            t0 = time.time()
            mine = pool.map(job, [(name, g, s) for g in SETS[which] for s in seeds], chunksize=1)
            res += mine
            summary[name] = {"score": H.total_score(mine), "seeds": len(seeds),
                             "levels_per_run": sum(r["levels_completed"] for r in mine) / len(seeds),
                             "games_with_a_level": {g: sum(r["levels_completed"] for r in mine if r["game_id"].startswith(g))
                                                    for g in SETS[which]
                                                    if any(r["levels_completed"] for r in mine if r["game_id"].startswith(g))},
                             "seconds": round(time.time() - t0)}
            print(name, json.dumps(summary[name]), flush=True)
    json.dump({"set": which, "games": SETS[which], "seeds": list(seeds), "summary": summary, "runs": res},
              open(os.path.join(out, f"{which}_{'_'.join(names)}_{len(seeds)}seeds.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
