"""Baseline agents for ARC-AGI-3 (week 1). Each sees only what a player sees (harness.Obs) and returns
(action id, x, y); x and y matter only for the click action (6).

  random        uniform over the available actions; clicks anywhere
  random-obj    uniform over the available actions; clicks land on a random non-background object
  explorer      a systematic explorer: remembers every screen it has seen (with cells that change on every move, such
                as a move counter, left out), tries each untried action once per screen (simple actions, and a click
                on each object), walks back through known moves to the nearest screen with untried actions, and avoids
                moves that ended the game. A graph-exploration baseline of the kind the ARC-AGI-3 paper describes.
"""
import random
from collections import deque

import numpy as np

from harness import CLICK, RESET, frame_key


def objects(frame, max_n=48):
    """Connected same-colour regions (4-neighbour), largest (background) left out: [(size, colour, (x, y))], where
    (x, y) is a cell of the region near its centre. x is the column, y the row, as the game expects."""
    h, w = frame.shape
    seen = np.zeros((h, w), bool)
    bg = np.bincount(frame.ravel() - frame.min()).argmax() + frame.min()
    out = []
    for r in range(h):
        for c in range(w):
            if seen[r, c]:
                continue
            col = frame[r, c]
            q, cells = deque([(r, c)]), []
            seen[r, c] = True
            while q:
                a, b = q.popleft()
                cells.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    na, nb = a + da, b + db
                    if 0 <= na < h and 0 <= nb < w and not seen[na, nb] and frame[na, nb] == col:
                        seen[na, nb] = True
                        q.append((na, nb))
            if col == bg and len(cells) > 200:
                continue
            ys = np.array([x[0] for x in cells])
            xs = np.array([x[1] for x in cells])
            k = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
            out.append((len(cells), int(col), (int(xs[k]), int(ys[k]))))
    out.sort(key=lambda t: (t[0], t[1], t[2]))
    return out[:max_n]


class Random:
    name = "random"

    def start(self, obs, n_levels, seed):
        self.rng = random.Random(f"{self.name}-{seed}")

    def click(self, obs):
        return self.rng.randrange(64), self.rng.randrange(64)

    def act(self, obs):
        if obs.state == "GAME_OVER":
            return RESET, None, None
        acts = [a for a in obs.available if a != RESET] or [RESET]
        a = self.rng.choice(acts)
        if a == CLICK:
            x, y = self.click(obs)
            return a, x, y
        return a, None, None

    def observe(self, prev, action, obs):
        pass


class RandomObj(Random):
    name = "random-obj"

    def click(self, obs):
        obj = objects(obs.frame)
        if not obj:
            return super().click(obs)
        return self.rng.choice(obj)[2]


class Explorer:
    name = "explorer"

    def start(self, obs, n_levels, seed):
        self.rng = random.Random(f"{self.name}-{seed}")
        self.changes = np.zeros((64, 64), np.int32)
        self.n_trans = 0
        self.mask = None                 # cells left out of the screen key (they change on almost every move)
        self.new_level()

    def new_level(self):
        self.edges = {}                  # (key, action) -> next key
        self.untried = {}                # key -> [actions not yet tried here]
        self.deadly = set()              # (key, action) that ended the game

    def key(self, frame):
        f = frame if self.mask is None else np.where(self.mask, -1, frame)
        return frame_key(f)

    def candidates(self, obs):
        acts = []
        for a in obs.available:
            if a == RESET:
                continue
            if a == CLICK:
                acts += [(CLICK, x, y) for _, _, (x, y) in objects(obs.frame)]
            else:
                acts.append((a, None, None))
        self.rng.shuffle(acts)
        return acts

    def act(self, obs):
        if obs.state == "GAME_OVER":
            return RESET, None, None
        k = self.key(obs.frame)
        if k not in self.untried:
            self.untried[k] = self.candidates(obs)
        todo = [a for a in self.untried[k] if (k, a) not in self.deadly]
        if todo:
            return todo[0]
        step = self.path_to_untried(k)
        if step is not None:
            return step
        acts = [a for a in self.candidates(obs) if (k, a) not in self.deadly] or self.candidates(obs)
        return self.rng.choice(acts) if acts else (RESET, None, None)

    def path_to_untried(self, start):
        """First move of the shortest known path to a screen that still has untried actions."""
        adj = {}
        for (s, a), t in self.edges.items():
            if t != s and (s, a) not in self.deadly:
                adj.setdefault(s, []).append((a, t))
        q, first, seen = deque([start]), {start: None}, {start}
        while q:
            s = q.popleft()
            if s != start and any((s, a) not in self.deadly for a in self.untried.get(s, [])):
                return first[s]
            for a, t in adj.get(s, []):
                if t not in seen:
                    seen.add(t)
                    first[t] = a if s == start else first[s]
                    q.append(t)
        return None

    def observe(self, prev, action, obs):
        if action[0] == RESET:
            return
        if self.mask is None:            # learn which cells change on almost every move (counters, timers)
            if prev.frame.shape == obs.frame.shape:
                self.changes += (prev.frame != obs.frame)
                self.n_trans += 1
            if self.n_trans >= 30:
                self.mask = self.changes > 0.9 * self.n_trans
                self.new_level()         # keys change with the mask: start the map again
                return
        k = self.key(prev.frame)
        if k in self.untried and action in self.untried[k]:
            self.untried[k].remove(action)
        if obs.levels_completed > prev.levels_completed:
            self.new_level()
            return
        if obs.state == "GAME_OVER":
            self.deadly.add((k, action))
            return
        self.edges[(k, action)] = self.key(obs.frame)


AGENTS = {"random": Random, "random-obj": RandomObj, "explorer": Explorer}
