"""Render selected LQ histories. Interpolation is for display only."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

titles = {
    "cartpole": "CartPole  /  high effort cost",
    "nominal": "Private-weight homing",
    "fixed": "Disturbed  /  fixed tree",
    "resolve": "Disturbed  /  re-solve",
    "hexner": "Hexner homing",
    "navigation": "Navigation",
    "flight-bullet": "Coupled flight",
    "flight-landing": "Private-weight flight",
    "landing": "Nominal landing",
    "manipulation": "TwoArmLift",
}
ink = "#102947"
blue = "#1265bc"
red = "#c64052"
teal = "#047669"
gold = "#df8b00"
muted = "#526981"
grid = "#d8e3ec"
S = 2


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        findfont(
            FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
        ),
        size * S,
    )


def frame(name, r, f):
    a = np.array(r["x"])
    p = r["p"]
    n = len(a) - 1
    t = min(int(f), n)
    X = np.vstack([a[: t + 1], a[t] + (f - t) * (a[min(n, t + 1)] - a[t])])
    im = Image.new("RGB", (720 * S, 422 * S), "#ffffff")
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=16, color=ink, b=False, anchor="lm"):
        d.text((x * S, y * S), s, font=font(size, b), fill=color, anchor=anchor)

    def line(pts, c, w=2):
        d.line(
            [tuple(S * np.array(pt)) for pt in pts], fill=c, width=w * S, joint="curve"
        )

    def dot(x, y, c, r=7, outline=None):
        d.ellipse(
            ((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S),
            fill=c,
            outline=outline,
            width=2 * S,
        )

    label(20, 26, titles[name], 23, ink, True)
    label(
        698, 27, f"Move {t:02d} / {n}   ·   {f * r['dt']:.2f} s", 17, muted, False, "rm"
    )
    lift = name == "manipulation"
    homing = name in ("nominal", "fixed", "resolve")
    planar = homing or name in ("navigation", "hexner")
    d.rounded_rectangle((16 * S, 54 * S, 407 * S, 375 * S), 14 * S, fill="#f1f6fa")
    for j in range(1, 6):
        line([(32, 70 + j * 48), (392, 70 + j * 48)], grid, 1)
        line([(43 + j * 56, 70), (43 + j * 56, 358)], grid, 1)
    cart = name == "cartpole"
    if cart:
        goals = []
        for i, (title, values, lim, unit) in enumerate(
            [
                ("Pole angle", np.degrees(X[:, 2]), 1.5, "°"),
                ("Cart position", X[:, 0] * 100, 12, " cm"),
            ]
        ):
            y = 153 + 149 * i
            label(32, y - 71, title, 17, ink, True)
            label(390, y - 71, f"{values[-1]:+.2f}{unit}", 17, ink, True, "rm")
            line([(44, y), (389, y)], muted, 1)
            points = [
                (44 + 345 * j / n, y - 56 * v / lim)
                for j, v in zip([*range(t + 1), f], values)
            ]
            line(points, gold, 3)
            dot(*points[-1], gold, 5)
    elif lift:
        label(32, 78, "Front view  /  displacement", 16, muted)
        Q = X[:, [0, 2]]
        goals = [(-0.045, 0.055), (0.045, 0.055)]

        def xy(x, y):
            return 211 + x * 3040, 324 - y * 3040
    else:
        goals = {
            "hexner": [(0, -1), (0, 1)],
            "navigation": [(-0.75, 0.55), (0.75, 0.55)],
            "landing": [(-1, -1), (1, 1)],
        }.get(name, [(-0.65, 0.5), (0.65, 0.5)])
        if homing:
            goals = [(-1, -1), (1, 1)]
        scale = 132 if homing or name in ("hexner", "landing") else 187

        def xy(x, y):
            return 211 + x * scale, 214 - y * scale

    for j, g in enumerate(goals):
        x, y = xy(*g)
        c = gold if j == 1 else "#96aabd"
        dot(x, y, "white", 13, c)
        dot(x, y, c, 6)
    if lift:
        line([xy(*q) for q in Q], teal, 4)
        x, y = xy(*Q[-1])
        d.rounded_rectangle(
            ((x - 32) * S, (y - 17) * S, (x + 32) * S, (y + 17) * S), 9 * S, fill=ink
        )
        line([(x - 45, y - 8), (x + 45, y - 8)], ink, 6)
        dot(x, y, "white", 4)
    elif not cart:
        for idx, c in [(0, blue), (4 if planar else 6, red)]:
            pts = [xy(*q) for q in X[:, idx : idx + 2]]
            line(pts, c, 4)
            dot(*pts[0], "white", 5, c)
            x, y = pts[-1]
            if planar:
                dot(x, y, c, 9, "white")
            else:
                for i in (-1, 1):
                    for j in (-1, 1):
                        u, v = x + 10 * i, y + 10 * j
                        line([(x, y), (u, v)], c, 3)
                        dot(u, v, "white", 5, c)
                dot(x, y, c, 7)
    label(432, 78, "Belief in type 2", 18, ink, True)
    label(695, 78, f"{p[t]:.1%}", 21, teal, True, "rm")
    for j in (0, 0.5, 1):
        y = 205 - 96 * j
        line([(469, y), (692, y)], grid, 1)
        label(460, y, f"{j:g}", 14, muted, False, "rm")
    pts = [(469, 205 - 96 * p[0])]
    for j in range(1, t + 1):
        pts.extend([(469 + 223 * j / n, 205 - 96 * p[i]) for i in (j - 1, j)])
    pts.append((469 + 223 * f / n, 205 - 96 * p[t]))
    line(pts, teal, 3)
    dot(*pts[-1], teal, 5)
    if cart:
        label(432, 247, "Forces on the cart", 18, ink, True)
        forces = np.array(r["forces_N"])
        for i, c in enumerate((blue, red)):
            y = 287 + 60 * i
            label(432, y, f"P{i + 1}", 17, c, True)
            v = forces[min(t, n - 1), i]
            line([(474, y), (580, y)], grid, 7)
            line([(527, y), (527 + 52 * v / abs(forces[:, i]).max(), y)], c, 7)
            line([(527, y - 9), (527, y + 9)], ink, 1)
            label(
                695,
                y,
                f"{v:+.3f} N" if not i else f"{1000 * v:+.2f} mN",
                16,
                c,
                True,
                "rm",
            )
    elif lift:
        label(432, 256, "Height change", 17, muted)
        label(694, 256, f"{X[-1, 2] * 1000:.1f} mm", 18, ink, True, "rm")
        label(432, 302, "Lateral shift", 17, muted)
        label(694, 302, f"{X[-1, 0] * 1000:.1f} mm", 18, ink, True, "rm")
        label(432, 348, "Yaw", 17, muted)
        label(694, 348, f"{np.degrees(X[-1, 3]):.1f}°", 18, ink, True, "rm")
    else:
        label(432, 247, "Distance to goal" if planar else "Altitude (m)", 18, ink, True)
        for j, c in enumerate([blue, red]):
            i = j * (4 if planar else 6)
            val = (
                np.linalg.norm(X[-1, i : i + 2] - goals[1]) if planar else X[-1, i + 2]
            )
            size = 2.25 if planar else 1
            y = 290 + 49 * j
            line([(473, y), (615, y)], grid, 9)
            line([(473, y), (473 + 142 * val / size, y)], c, 9)
            label(432, y, "P" + str(j + 1), 17, c, True)
            label(694, y, f"{val:.3f}", 17, ink, False, "rm")
    if cart:
        label(25, 399, "Force bars scaled to each player's peak", 15, muted)
    else:
        dot(29, 399, gold, 6)
        label(44, 399, "True goal", 15)
        dot(160, 399, "#96aabd", 6)
        label(175, 399, "Other goal", 15)
    label(695, 399, "LQ model   /   simultaneous moves", 15, muted, False, "rm")
    return im.resize((720, 422), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    out = Path("docs/assets/gallery")
    out.mkdir(parents=True, exist_ok=True)
    for name, r in json.loads(
        Path("results/simultaneous/gallery.json").read_text()
    ).items():
        n = len(r["p"]) - 1
        frames = [
            frame(name, r, f).quantize(128, dither=Image.Dither.NONE)
            for f in np.linspace(0, n, n * (6 if n == 10 else 2) + 1)
        ]
        frames[0].save(
            out / f"{name}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=[700] + [90] * (len(frames) - 2) + [1600],
            loop=0,
            disposal=2,
        )
