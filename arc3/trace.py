"""Play one game with the learner and save a strip of screens (level starts and every K actions), for studying
failures on dev games only. Usage: trace.py GAME K MAX_SHOTS OUT.png"""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import harness as H
from learner import Learner
from PIL import Image, ImageDraw
from arc_agi.rendering import COLOR_MAP, hex_to_rgb
PAL = np.array([hex_to_rgb(COLOR_MAP[i]) for i in range(16)], np.uint8)
gid, K, maxshots, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
arc = H.arcade(); games = {g.game_id[:4]: g for g in arc.get_environments()}
g = H.Game(arc, games[gid], seed=0); ag = Learner(); ag.start(g.obs, g.n_levels, 0)
shots = []
def snap(label):
    im = Image.fromarray(PAL[np.clip(g.obs.frame, 0, 15)]).resize((192, 192), Image.NEAREST)
    c = Image.new("RGB", (192, 206), (255, 255, 255)); c.paste(im, (0, 14)); ImageDraw.Draw(c).text((2, 1), label, fill=(0, 0, 0)); shots.append(c)
snap("start"); lv = 0; n = 0; log = []
while not g.done and len(shots) < maxshots:
    a = ag.act(g.obs); prev = g.obs; o = g.step(*a); ag.observe(prev, a, o); n += 1
    log.append(a[0] if a[0] != 6 else f"c{a[1]},{a[2]}")
    if o.levels_completed != lv:
        lv = o.levels_completed; snap(f"L{lv + 1} start @{n}")
    elif n % K == 0:
        snap(f"@{n} L{lv + 1} {o.state[:4]}")
print(g.result()["level_actions"], g.reason, "step_of", ag.step_of, "player", ag.player_sig and ag.player_sig[:2])
print("floor", dict(ag.floor), "wall", dict(ag.wall), "win", dict(ag.win_colors))
print("actions:", " ".join(map(str, log[:400])))
W = Image.new("RGB", (192 * min(8, len(shots)), 206 * ((len(shots) + 7) // 8)), (255, 255, 255))
for i, s in enumerate(shots): W.paste(s, (192 * (i % 8), 206 * (i // 8)))
W.save(out)
