"""Week 4: an agent that learns, while it plays, which of its actions change the game.

A small convolutional network looks at the screen and predicts, for each simple action, whether it will change
anything that matters, and for every cell, whether clicking there will. It starts knowing nothing and is trained on the
CPU after every few moves, on the agent's own experience in this game (what it did and whether anything changed).
Meters (an energy bar, a move counter: places where only a few cells change on ordinary moves) do not count as a
change. The network is kept from level to level, so what it learned about the game carries over.

The agent picks actions in proportion to the predicted chance of an effect, and it prefers the new: an action that did
nothing on this screen is not repeated, a click on an object that did nothing marks the whole object as tried, and
moves that lead back to screens it has seen many times are tried less. This is the action-effect idea the strongest
early ARC-AGI-3 agents used (ARC-AGI-3 paper, arXiv 2603.24621), under the leaderboard's 5x move budget.
"""
import random
from collections import Counter, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

import perceive as P
from harness import CLICK, RESET, frame_key

SIMPLE = (1, 2, 3, 4, 5, 7)
torch.set_num_threads(1)


class Net(nn.Module):
    def __init__(self, ch=16):
        super().__init__()
        self.c1 = nn.Conv2d(16, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c3 = nn.Conv2d(ch, ch, 3, padding=2, dilation=2)
        self.click = nn.Conv2d(ch, 1, 1)
        self.simple = nn.Linear(2 * ch, 8)          # one output per action id (0 unused)

    def forward(self, x):
        h = F.relu(self.c1(x))
        h = F.relu(self.c2(h))
        h = F.relu(self.c3(h))
        return self.simple(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)), self.click(h)[:, 0]


def onehot(frame):
    f = torch.as_tensor(np.clip(frame, 0, 15), dtype=torch.long)
    return F.one_hot(f, 16).permute(2, 0, 1).float()


class Effect:
    name = "effect"
    lr, batch, train_every, temp, eps = 3e-3, 16, 2, 2.0, 0.1

    def start(self, obs, n_levels, seed):
        self.rng = random.Random(f"{self.name}-{seed}")
        torch.manual_seed(seed)
        self.net = Net()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.buf = deque(maxlen=3000)
        self.meter = np.zeros((64, 64), bool)
        self.steps = 0
        self.level = obs.levels_completed
        self.new_level()

    def new_level(self):
        self.dead = set()            # (screen, action) or (screen, ("obj", colour, cells key)) that did nothing
        self.visits = Counter()      # screen -> times seen
        self.next_of = {}            # (screen, action) -> next screen

    def key(self, frame):
        return frame_key(np.where(self.meter, -1, frame))

    # ------------------------------------------------------------------ choosing
    def act(self, obs):
        if obs.state == "GAME_OVER":
            return RESET, None, None
        if obs.levels_completed != self.level:
            self.level = obs.levels_completed
            self.new_level()
        st = self.key(obs.frame)
        with torch.no_grad():
            ls, lc = self.net(onehot(obs.frame)[None])
        ps, pc = torch.sigmoid(ls[0]).numpy(), torch.sigmoid(lc[0]).numpy()
        cands = []                   # (weight, (action, x, y), dead key)
        for a in obs.available:
            if a in SIMPLE and (st, a) not in self.dead:
                cands.append((ps[a] * self.novelty(st, a), (a, None, None), a))
        if CLICK in obs.available:
            bg = P.background(obs.frame)
            for o in P.objects(obs.frame):
                if o.color == bg and o.size > 300:
                    continue
                k = ("obj", o.color, o.r0, o.c0, o.size)
                if (st, k) in self.dead:
                    continue
                rows, cols = o.cells
                i = int(np.argmax(pc[rows, cols]))
                cands.append((float(pc[rows[i], cols[i]]) * self.novelty(st, k), (CLICK, int(cols[i]), int(rows[i])), k))
        if not cands:                # everything here did nothing: any available action
            acts = [a for a in obs.available if a != RESET] or [RESET]
            a = self.rng.choice(acts)
            return (a, self.rng.randrange(64), self.rng.randrange(64)) if a == CLICK else (a, None, None)
        if self.rng.random() < self.eps:
            w, act, k = self.rng.choice(cands)
        else:
            ws = np.array([max(c[0], 1e-6) for c in cands]) ** self.temp
            w, act, k = cands[self.rng.choices(range(len(cands)), weights=ws)[0]]
        self._last = (st, k)
        return act

    def novelty(self, st, k):
        nxt = self.next_of.get((st, k))
        return 1.0 if nxt is None else 1.0 / (1.0 + self.visits[nxt])

    # ------------------------------------------------------------------ learning
    def observe(self, prev, action, obs):
        a, x, y = action
        self.steps += 1
        if a == RESET or obs.levels_completed != prev.levels_completed:
            return
        diff = prev.frame != obs.frame
        n = int(diff.sum())
        if 0 < n <= 4:               # a trickle: part of a meter
            self.meter |= ndimage.binary_dilation(diff, iterations=1)
        effect = bool((diff & ~self.meter).any()) and n > 4
        st, k = getattr(self, "_last", (None, None))
        if st is not None:
            nxt = self.key(obs.frame)
            self.visits[nxt] += 1
            self.next_of[(st, k)] = nxt
            if not effect:
                self.dead.add((st, k))
        self.buf.append((prev.frame.copy(), a, x, y, float(effect)))
        if len(self.buf) >= 4 and self.steps % self.train_every == 0:
            self.train()

    def train(self):
        batch = self.rng.sample(list(self.buf)[-400:], min(self.batch, len(self.buf)))
        x = torch.stack([onehot(f) for f, *_ in batch])
        ls, lc = self.net(x)
        losses = []
        for i, (_, a, cx, cy, lab) in enumerate(batch):
            t = torch.tensor(lab)
            logit = lc[i, cy, cx] if a == CLICK and cx is not None else ls[i, a]
            losses.append(F.binary_cross_entropy_with_logits(logit, t))
        loss = torch.stack(losses).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()


class Hybrid:
    """The week 3 learner where it has a plan (it knows what it controls and where to go); the learned effect model
    everywhere else (exploring, clicking). Both learn from every move."""
    name = "hybrid"
    switch_after = 100           # moves on a level before the learned model takes over exploring
    switch_no_player = 40        # sooner when the learner found no piece to control

    def start(self, obs, n_levels, seed):
        from learner import Learner
        self.L, self.E = Learner(), Effect()
        self.L.start(obs, n_levels, seed)
        self.E.start(obs, n_levels, seed)

    def act(self, obs):
        L = self.L
        if obs.state == "GAME_OVER":
            return RESET, None, None
        if obs.levels_completed != L.level or L.probe or L.reprobe:
            self.E._last = (None, None)
            return L.act(obs)
        limit = self.switch_after if L.player_sig is not None else self.switch_no_player
        if obs.level_actions < limit:                   # the learner first: it is quick when its rules fit
            self.E._last = (None, None)
            return L.act(obs)
        objs = P.objects(obs.frame)                     # then the learned model, keeping the learner's routes
        me = L.player(objs)
        if L.step_of and me is not None and L.stuck <= 3:
            a = L.navigate(obs, objs, me)
            if a is not None:
                self.E._last = (None, None)
                return a
        return self.E.act(obs)

    def observe(self, prev, action, obs):
        if action[0] == CLICK:
            self.L._click_color = int(prev.frame[action[2], action[1]]) if action[1] is not None else None
        self.L.observe(prev, action, obs)
        self.E.observe(prev, action, obs)
