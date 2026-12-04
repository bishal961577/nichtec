"""Seeing the screen as objects, and seeing what a move did. General: no game-specific knowledge.

An object is a 4-connected region of one colour. Its signature is its colour and exact shape, so the same piece can
be found again after it moves. A mover is an object whose signature appears exactly once before and once after a move,
at a different place.
"""
import numpy as np
from scipy import ndimage

FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])


class Obj:
    __slots__ = ("color", "size", "r0", "c0", "r1", "c1", "shape", "sig", "cy", "cx", "cells")

    def __init__(self, color, rows, cols):
        self.color = int(color)
        self.size = len(rows)
        self.r0, self.r1, self.c0, self.c1 = int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())
        m = np.zeros((self.r1 - self.r0 + 1, self.c1 - self.c0 + 1), np.uint8)
        m[rows - self.r0, cols - self.c0] = 1
        self.shape = m
        self.sig = (self.color, m.shape, m.tobytes())
        self.cy, self.cx = float(rows.mean()), float(cols.mean())
        self.cells = (rows, cols)

    @property
    def pos(self):
        return (self.r0, self.c0)

    def click_point(self):
        """(x, y) of the object's cell nearest its centre: x is the column, y the row."""
        rows, cols = self.cells
        k = int(np.argmin((rows - self.cy) ** 2 + (cols - self.cx) ** 2))
        return int(cols[k]), int(rows[k])


def background(frame):
    v, c = np.unique(frame, return_counts=True)
    return int(v[np.argmax(c)])


def objects(frame, skip_bg_over=600):
    """All one-colour regions; the background colour's regions larger than skip_bg_over cells are left out."""
    bg = background(frame)
    out = []
    for col in np.unique(frame):
        lab, n = ndimage.label(frame == col, structure=FOUR)
        if n == 0:
            continue
        idx = ndimage.find_objects(lab)
        for k, sl in enumerate(idx, start=1):
            sub = lab[sl] == k
            rows, cols = np.nonzero(sub)
            if col == bg and len(rows) > skip_bg_over:
                continue
            out.append(Obj(col, rows + sl[0].start, cols + sl[1].start))
    return out


def movers(prev_objs, new_objs, min_size=2):
    """Objects that moved: [(sig, (r, c) before, (dr, dc))]. Matched by signature (colour and exact shape): when a
    signature has several copies, the move is read off the one copy that left its place and the one that arrived
    (copies that stayed put are ignored)."""
    from collections import defaultdict
    a, b = defaultdict(set), defaultdict(set)
    for o in prev_objs:
        if o.size >= min_size:
            a[o.sig].add(o.pos)
    for o in new_objs:
        if o.size >= min_size:
            b[o.sig].add(o.pos)
    out = []
    for s, pa in a.items():
        pb = b.get(s, set())
        gone, came = pa - pb, pb - pa
        if len(gone) == 1 and len(came) == 1:
            p, q = next(iter(gone)), next(iter(came))
            out.append((s, p, (q[0] - p[0], q[1] - p[1])))
    return out


def changed(prev, new):
    return prev != new
