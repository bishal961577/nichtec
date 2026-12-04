"""Frozen copy of the week 2 learner (commit d01cf8a), kept to re-measure it with 10 seeds."""
"""The learn-by-doing agent, version 1 (week 2). General mechanisms only; nothing about any particular game.

1. Probe: try each available action once and watch what it does (which object moves, by how much, or what changes).
2. If arrow-like actions move an object, that object is the player and each action has a step. The agent then plans
   routes over the screen (BFS over the player's positions), learns walls from moves that did nothing, and visits
   salient objects one by one (rare colours, small things, not the player, not floor or wall), trying the interact
   action when it arrives, until the level ends.
3. If clicking is the way to act, it clicks objects, never the same object twice on the same screen, and prefers
   objects that look like ones whose clicks changed something.
4. Across levels it keeps the player's step for each action, which colours it walks on, which colours block, and which
   kind of object ended a level, and tries that kind first on the next level.
"""
import random
from collections import Counter, deque

import numpy as np

import perceive as P
from harness import CLICK, RESET, frame_key

ARROWS = (1, 2, 3, 4)


class Learner:
    name = "learner"

    def start(self, obs, n_levels, seed):
        self.rng = random.Random(f"{self.name}-{seed}")
        self.step_of = {}            # action -> (dr, dc) of the player (learned, or guessed from the docs' up/down/left/right)
        self.step_votes = {}         # action -> Counter of observed steps
        self.guessed = set()         # actions whose step is only a guess
        self.player_sig = None
        self.companions = set()      # signatures that move together with the player (parts of its body)
        self.player_pos = None       # where the player's piece was last seen
        self.floor = Counter()       # colours the player has stood on or passed over
        self.wall = Counter()        # colours in the way when a move did nothing
        self.win_colors = Counter()  # colours of the objects reached just before a level ended
        self.click_good = Counter()  # object colours whose clicks changed the screen
        self.click_bad = Counter()
        self.interact_ok = True      # turned off once interacting is seen to do nothing
        self.interact_seen = 0
        self.last_interact = False
        self.reprobe = False         # a click changed things: which piece answers the arrows may have changed
        self.level = obs.levels_completed
        self.new_level(obs)

    # ------------------------------------------------------------------ level bookkeeping
    def new_level(self, obs):
        self.available = list(obs.available)
        self.touched = Counter()     # target key -> visits that did not end the level
        self.changers = []           # target keys whose visit changed something away from the player
        self.goal_tries = 0
        self.probe = [a for a in obs.available if a not in (RESET, CLICK, 7)]
        self.blocked = set()         # (player pos, action) that did nothing
        self.visited = set()         # target keys already reached on this level
        self.plan = deque()
        self.target = None
        self.clicked = set()         # (screen key, click point) already tried
        self.last_target_color = None
        self.stuck = 0

    # ------------------------------------------------------------------ helpers
    def learn_step(self, a, d):
        v = self.step_votes.setdefault(a, Counter())
        v[d] += 1
        best, n = v.most_common(1)[0]
        mags = [abs(x) + abs(y) for x, y in (c.most_common(1)[0][0] for c in self.step_votes.values())]
        if abs(best[0]) + abs(best[1]) > 3 * min(mags) and n < 2:
            return                                   # an odd jump seen once: wait for a second sighting
        self.step_of[a] = best
        self.guessed.discard(a)
        self.fill_arrows()

    def fill_arrows(self):
        """The docs map actions 1-4 to up, down, left, right. Unlearned arrows get that direction with the learned
        step size, marked as guesses until seen."""
        known = [self.step_of[a] for a in ARROWS if a in self.step_of and a not in self.guessed]
        if not known:
            return
        k = max(max(abs(x), abs(y)) for x, y in known)
        for a, d in zip(ARROWS, ((-k, 0), (k, 0), (0, -k), (0, k))):
            if a not in self.step_of and a in self.available:
                self.step_of[a] = d
                self.guessed.add(a)

    def player(self, objs):
        """The player's piece: the copy of its signature nearest to where it was last seen."""
        if self.player_sig is None:
            return None
        hits = [o for o in objs if o.sig == self.player_sig]
        if not hits:
            return None
        if len(hits) == 1 or self.player_pos is None:
            return hits[0] if len(hits) == 1 else None
        return min(hits, key=lambda o: abs(o.r0 - self.player_pos[0]) + abs(o.c0 - self.player_pos[1]))

    @staticmethod
    def similarity(me, o):
        """How much an object looks like a place for the player: 3 same shape, 2 same box size, 1 box size within one
        cell, 0 otherwise (colour ignored)."""
        a, b = me.shape, o.shape
        if a.shape == b.shape:
            return 3 if np.array_equal(a, b) else 2
        if abs(a.shape[0] - b.shape[0]) <= 1 and abs(a.shape[1] - b.shape[1]) <= 1:
            return 1
        return 0

    def targets(self, frame, objs, me):
        """Salient objects: not background, not the player, not floor colour, not huge. Ranked: kinds that ended a
        level before, then objects shaped like the player (a slot, an outline, a lock), then rare colours, then small."""
        bg = P.background(frame)
        counts = Counter(frame.ravel().tolist())
        out = []
        for o in objs:
            if o is me or o.color == bg or o.size > 150 or o.sig in self.companions:
                continue
            sim = self.similarity(me, o)
            if self.floor[o.color] > 3 and self.win_colors[o.color] == 0 and sim < 2:
                continue
            if self.wall[o.color] > 2 and self.win_colors[o.color] == 0 and sim < 2 and o.size > 12:
                continue
            key = (o.color, o.r0 // 3, o.c0 // 3)
            if key in self.visited:
                continue
            out.append((-self.win_colors[o.color], -sim, counts[o.color], o.size, key, o))
        out.sort(key=lambda t: t[:4])
        return [(k, o) for _, _, _, _, k, o in out]

    def route(self, frame, me, goal):
        """Shortest sequence of learned moves from the player's position to touch the goal object's box."""
        h, w = frame.shape
        parts = [me] + [o for o in P.objects(frame) if o.sig in self.companions and
                        abs(o.r0 - me.r0) <= 12 and abs(o.c0 - me.c0) <= 12]
        br0, bc0 = min(o.r0 for o in parts), min(o.c0 for o in parts)
        br1, bc1 = max(o.r1 for o in parts), max(o.c1 for o in parts)
        ph, pw = br1 - br0 + 1, bc1 - bc0 + 1
        off = (br0 - me.r0, bc0 - me.c0)               # body box relative to the player's anchor
        start = me.pos
        gr0, gr1, gc0, gc1 = goal.r0, goal.r1, goal.c0, goal.c1

        overlay = self.similarity(me, goal) >= 2
        step = max([max(abs(x), abs(y)) for x, y in self.step_of.values()] or [1])
        gy, gx = (gr0 + gr1) / 2, (gc0 + gc1) / 2

        def touches(p):
            r, c = p[0] + off[0], p[1] + off[1]
            if overlay:                                  # land on it: centres within half a step
                return abs(r + (ph - 1) / 2 - gy) <= step / 2 and abs(c + (pw - 1) / 2 - gx) <= step / 2
            return not (r + ph - 1 < gr0 - 1 or r > gr1 + 1 or c + pw - 1 < gc0 - 1 or c > gc1 + 1)

        def on_goal(p):
            r, c = p[0] + off[0], p[1] + off[1]
            return not (r + ph - 1 < gr0 or r > gr1 or c + pw - 1 < gc0 or c > gc1)

        def free(p):
            r, c = p[0] + off[0], p[1] + off[1]
            if r < 0 or c < 0 or r + ph > h or c + pw > w:
                return False
            if on_goal(p):
                return True
            region = frame[r:r + ph, c:c + pw]
            cols = set(np.unique(region).tolist())
            return not any(self.wall[x] > 2 and self.floor[x] == 0 for x in cols)

        q, first, seen = deque([start]), {start: None}, {start}
        n = 0
        while q and n < 4000:
            p = q.popleft()
            n += 1
            if p != start and touches(p):
                path, x = [], p
                while first[x] is not None:
                    a, prevp = first[x]
                    path.append(a)
                    x = prevp
                return path[::-1]
            for a, (dr, dc) in self.step_of.items():
                if (p, a) in self.blocked:
                    continue
                nxt = (p[0] + dr, p[1] + dc)
                if nxt in seen or not free(nxt):
                    continue
                seen.add(nxt)
                first[nxt] = (a, p)
                q.append(nxt)
        return None

    # ------------------------------------------------------------------ acting
    def act(self, obs):
        if obs.state == "GAME_OVER":
            self.plan.clear()
            return RESET, None, None
        if obs.levels_completed != self.level:
            self.level = obs.levels_completed
            self.new_level(obs)
        if self.reprobe:
            self.reprobe = False
            moved = [a for a in self.step_of if a not in self.guessed] or [a for a in obs.available if a in ARROWS]
            if moved:
                self.player_sig, self.player_pos = None, None
                self.stuck, self.plan, self.target = 0, deque(), None
                self.visited.clear()
                self.probe = moved[:2]
        if self.probe:
            return self.probe.pop(0), None, None
        objs = P.objects(obs.frame)
        me = self.player(objs)
        if self.step_of and me is not None:
            a = self.navigate(obs, objs, me)
            if a is not None:
                return a
        if CLICK in obs.available:
            return self.click(obs, objs)
        acts = [a for a in obs.available if a not in (RESET, CLICK)]
        return (self.rng.choice(acts), None, None) if acts else (RESET, None, None)

    def navigate(self, obs, objs, me):
        if self.plan:
            return self.plan.popleft(), None, None
        if self.target is not None:                  # arrived (or gave up): try interacting, then move on
            k, col = self.target
            self.touched[k] += 1
            self.visited.add(k)
            self.last_target_color = col
            self.target = None
            if 5 in obs.available and self.interact_ok and self.touched[k] <= 1:
                self.last_interact = True
                return 5, None, None
        for k, o in self.targets(obs.frame, objs, me)[:12]:
            path = self.route(obs.frame, me, o)
            if path:
                self.target = (k, o.color)
                self.plan = deque(path[1:])
                return path[0], None, None
            self.visited.add(k)                      # unreachable for now
        self.visited = {k for k in self.visited if k in self.changers}   # re-try the goals; visit changers again first
        if self.changers:
            self.visited.difference_update(self.changers)
        self.stuck += 1
        if self.stuck > 3:
            return None
        moves = [a for a in self.step_of if (me.pos, a) not in self.blocked] or list(self.step_of)
        return self.rng.choice(moves), None, None

    def click(self, obs, objs):
        key = frame_key(obs.frame)
        bg = P.background(obs.frame)
        cands = []
        for o in objs:
            if o.color == bg and o.size > 300:
                continue
            pt = o.click_point()
            if (key, pt) in self.clicked:
                continue
            score = self.click_good[o.color] - 0.5 * self.click_bad[o.color]
            cands.append((-score, o.size, self.rng.random(), pt, o.color))
        if not cands:
            return CLICK, self.rng.randrange(64), self.rng.randrange(64)
        cands.sort()
        _, _, _, (x, y), col = cands[0]
        self.clicked.add((key, (x, y)))
        self._click_color = col
        return CLICK, x, y

    # ------------------------------------------------------------------ learning from what happened
    def observe(self, prev, action, obs):
        a, x, y = action
        if a == RESET or obs.levels_completed != prev.levels_completed:
            if obs.levels_completed > prev.levels_completed and self.last_target_color is not None:
                self.win_colors[self.last_target_color] += 1
            if obs.levels_completed > prev.levels_completed and a == CLICK:
                self.click_good[getattr(self, "_click_color", -1)] += 2
            return
        diff = prev.frame != obs.frame
        changed = int(diff.sum())
        if a == CLICK:
            col = getattr(self, "_click_color", None)
            if col is not None:
                (self.click_good if changed > 2 else self.click_bad)[col] += 1
            if changed > 2 and self.stuck > 3 and any(a2 in ARROWS for a2 in obs.available):
                self.reprobe = True          # only when moving had run out of ideas: a click may have switched pieces
            return
        if a == 5:
            self.interact_seen += 1
            if changed <= 2 and self.interact_seen >= 3:
                self.interact_ok = False
            if changed > 2:
                self.interact_ok = True
        po, no = P.objects(prev.frame), P.objects(obs.frame)
        mv = P.movers(po, no)
        if a in (5, 7):
            return
        if mv:
            sig, pos, d = max(mv, key=lambda m: (m[0] == self.player_sig, len(m[0][2])))
            if self.player_sig is None:
                self.player_sig = sig
            if sig != self.player_sig:
                return
            self.learn_step(a, d)
            self.player_pos = (pos[0] + d[0], pos[1] + d[1])
            for s2, _, d2 in mv:
                if s2 != sig and d2 == d:
                    self.companions.add(s2)
            me = min((o for o in po if o.sig == sig), key=lambda o: abs(o.r0 - pos[0]) + abs(o.c0 - pos[1]))
            r, c = pos
            h, w = me.shape.shape
            for col in np.unique(prev.frame[max(0, r + d[0]):r + d[0] + h,
                                            max(0, c + d[1]):c + d[1] + w]).tolist():
                if col != me.color:
                    self.floor[col] += 1
            # did reaching this spot change something away from the player? then the target here is a changer
            if self.target is not None and not self.plan:
                box = np.zeros_like(diff)
                rr0, cc0 = min(r, r + d[0]) - 2, min(c, c + d[1]) - 2
                box[max(0, rr0):r + max(0, d[0]) + h + 2, max(0, cc0):c + max(0, d[1]) + w + 2] = True
                far = int((diff & ~box).sum())
                if far > 6 and self.target[0] not in self.changers:
                    self.changers.append(self.target[0])
        elif self.player_sig is not None and a in self.step_of:
            me = self.player(po)
            if me is not None:
                self.blocked.add((me.pos, a))
                self.plan.clear()
                if a in self.guessed:
                    return
                dr, dc = self.step_of[a]
                r, c = me.r0 + dr, me.c0 + dc
                h, w = me.shape.shape
                region = prev.frame[max(0, r):max(0, r) + h, max(0, c):max(0, c) + w]
                for col in np.unique(region).tolist():
                    if col != me.color:
                        self.wall[col] += 1
