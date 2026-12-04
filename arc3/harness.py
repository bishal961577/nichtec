"""ARC-AGI-3 harness: plays the public games locally under the official leaderboard's rules and scores them.

Rules kept exactly (docs.arcprize.org/methodology, and the ARC-AGI-3 paper, arXiv 2603.24621, section 4.3):
  - an agent sees only what a player sees: the frame(s) returned by each action, the game state, levels completed,
    the number of levels, and the available actions. It never reads or copies the game's code or state;
  - every command sent to the game counts as an action, RESET included (conservative: the paper counts "each turn
    where the agent submits a command");
  - per level, the agent is stopped after 5x the human-baseline action count (the official leaderboard's budget);
  - level score = min((human baseline actions / agent actions)^2, 1.15) for a completed level, 0 otherwise; the game
    score is the average weighted by the 1-indexed level number over all of the game's levels, capped at the weighted
    share of levels completed; the total is the mean over games (RHAE).

Setup (Python 3.12 is required by the toolkit):
    python3.12 -m venv .venv-arc && .venv-arc/bin/pip install arc-agi==0.9.10
The games' code is downloaded on first use into ARC3_ENV_DIR (default: ./environment_files, kept out of git).
"""
import hashlib
import os
import time

import numpy as np

SIMPLE = (1, 2, 3, 4, 5, 7)
CLICK = 6
RESET = 0
BUDGET_MULT = 5


def arcade(offline=False):
    import arc_agi
    import logging
    logging.getLogger("arc_agi").setLevel(logging.WARNING)
    mode = arc_agi.OperationMode.OFFLINE if offline else arc_agi.OperationMode.NORMAL
    return arc_agi.Arcade(operation_mode=mode, environments_dir=os.environ.get("ARC3_ENV_DIR", "environment_files"),
                          recordings_dir=os.environ.get("ARC3_REC_DIR", "recordings"))


class Obs:
    """What the agent may see after each action."""
    __slots__ = ("frame", "frames", "state", "levels_completed", "win_levels", "available", "level_actions")

    def __init__(self, raw, level_actions):
        fr = np.asarray(raw.frame, dtype=np.int16)
        if fr.ndim == 2:
            fr = fr[None]
        self.frames = fr
        self.frame = fr[-1] if len(fr) else np.zeros((64, 64), np.int16)
        self.state = raw.state.name                    # NOT_FINISHED, WIN, GAME_OVER (NOT_PLAYED at the start)
        self.levels_completed = int(raw.levels_completed)
        self.win_levels = int(raw.win_levels)
        self.available = sorted(int(getattr(a, "value", a)) for a in (raw.available_actions or []))
        self.level_actions = level_actions             # actions spent on the current level so far


class Game:
    """One play of one game under the leaderboard's rules."""

    def __init__(self, arc, info, seed=0, budget_mult=BUDGET_MULT):
        from arcengine import GameAction, GameState
        self.GA, self.GS = GameAction, GameState
        self.info = info
        self.baseline = list(info.baseline_actions)
        self.env = arc.make(info.game_id, seed=seed, include_frame_data=True)
        if self.env is None:
            raise RuntimeError(f"could not make {info.game_id}")
        self.budget_mult = budget_mult
        self.level_actions = []            # actions per level index, completed or not
        self.level_done = []               # whether each level was completed
        self.actions = 0
        self.invalid = 0
        self.done, self.reason = False, ""
        self.t0 = time.time()
        raw = self.env.reset()             # the first RESET starts the game; it is not charged to any level
        self.cur = 0
        self.spent = 0
        self.obs = Obs(raw, 0)
        self.n_levels = max(self.obs.win_levels, len(self.baseline))

    def budget(self):
        b = self.baseline[self.cur] if self.cur < len(self.baseline) else max(self.baseline)
        return self.budget_mult * b

    def step(self, action, x=None, y=None):
        """Send one command. Returns the new Obs. Ends the game on a win or when the level's budget is spent."""
        assert not self.done, "game over"
        ga = self.GA.from_id(int(action))
        data = {"x": int(x), "y": int(y)} if ga.is_complex() else {}
        raw = self.env.reset() if int(action) == RESET else self.env.step(ga, data=data)
        self.actions += 1
        self.spent += 1
        if raw is None:                    # an invalid command: charged, nothing changes
            self.obs.level_actions = self.spent
            self.invalid += 1
        else:
            lv = int(raw.levels_completed)
            if lv > self.cur:              # finished the level with this action
                self.level_actions.append(self.spent)
                self.level_done.append(True)
                self.cur, self.spent = lv, 0
            self.obs = Obs(raw, self.spent)
            if self.obs.state == "WIN":
                self.done, self.reason = True, "won"
        if not self.done and self.spent >= self.budget():
            self.level_actions.append(self.spent)
            self.level_done.append(False)
            self.done, self.reason = True, f"budget on level {self.cur + 1}"
        return self.obs

    def result(self):
        """Per-level outcome and the official game score."""
        acts = list(self.level_actions)
        done = list(self.level_done)
        while len(done) < self.n_levels:   # levels never reached: not completed, no actions
            acts.append(0)
            done.append(False)
        scores = []
        for i in range(self.n_levels):
            b = self.baseline[i] if i < len(self.baseline) else None
            scores.append(min((b / acts[i]) ** 2, 1.15) if done[i] and b and acts[i] > 0 else 0.0)
        w = list(range(1, self.n_levels + 1))
        total = sum(w)
        score = sum(s * wi for s, wi in zip(scores, w)) / total
        cap = sum(wi for d, wi in zip(done, w) if d) / total
        return {"game_id": self.info.game_id, "levels": self.n_levels, "levels_completed": sum(done),
                "level_actions": acts[:self.n_levels], "baseline": self.baseline, "level_scores": scores,
                "score": 100 * min(score, cap), "actions": self.actions, "invalid": self.invalid,
                "end": self.reason or "stopped",
                "seconds": round(time.time() - self.t0, 2)}


def frame_key(frame):
    return hashlib.blake2b(np.ascontiguousarray(frame, dtype=np.int16).tobytes(), digest_size=12).hexdigest()


def play(arc, info, agent, seed=0, max_seconds=600):
    """Play one game with an agent until it wins, spends a level's budget, or runs out of time."""
    g = Game(arc, info, seed=seed)
    agent.start(g.obs, g.n_levels, seed)
    t0 = time.time()
    while not g.done:
        if time.time() - t0 > max_seconds:
            g.level_actions.append(g.spent)
            g.level_done.append(False)
            g.done, g.reason = True, "time"
            break
        a, x, y = agent.act(g.obs)
        prev = g.obs
        obs = g.step(a, x, y)
        agent.observe(prev, (a, x, y), obs)
    return g.result()


def total_score(results):
    """The mean game score over games (each game's runs averaged first)."""
    by = {}
    for r in results:
        by.setdefault(r["game_id"], []).append(r["score"])
    return float(np.mean([np.mean(v) for v in by.values()])) if by else 0.0
