"""Render simultaneous LQ histories. Only the physical display is interpolated."""

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from experiments.bounded_replay import replay

INK, MUTED, LINE = "#142D46", "#496279", "#D2E0E9"
BLUE, RED, GREEN, GOLD = "#1262BD", "#C0324B", "#007568", "#DA8600"
PAPER, FIELD, WHITE = "#F0F6FA", "#E5EFF5", "#FFFFFF"
WIDTH = 960
S = 2

# Each event is shown from its completed move onward. At the start of
# Hexner's sixth move, t = 0.50, the current acceleration is still private.
EVENTS = {
    "hexner": (
        "Hexner homing",
        {
            0: "Arrows show acceleration. Both targets start at even odds.",
            5: "0.50 s    P1 starts steering toward the private target.",
            6: "0.60 s    P2 has observed P1’s acceleration and can now respond.",
            7: "P1 turns at 0.50 s. P2 follows one move later, at 0.60 s.",
        },
    ),
    "landing": (
        "Nominal landing",
        {
            0: "The site determines both the target and the tracking weights.",
            1: "Move 1    P2 assigns the true site over 99.9% on the left and 89.1% on the right.",
            8: "Move 8    The upper site is now nearly certain on the right.",
        },
    ),
    "navigation": (
        "Navigation",
        {
            0: "P2 starts with equal odds. The two blue paths stay close for most of the game.",
            22: "Move 22    The true goal is still close to even odds on both paths.",
            23: "P1’s 23rd command makes the goal nearly certain. P2 can react on move 24.",
        },
    ),
    "flight-bullet": (
        "Coupled flight",
        {
            0: "Watch the belief while the two vehicles approach the targets.",
            18: "Move 18    P2 can now infer the destination with over 99% probability.",
        },
    ),
    "flight-landing": (
        "Private-weight flight",
        {
            0: "The destination determines which horizontal axis requires greater precision.",
            28: "Move 28    The destination becomes clear with two moves left.",
        },
    ),
    "flights": (
        "Flight",
        {
            0: "The games share the same start and dynamics. Their terminal costs differ.",
            18: "Move 18    The destination is clear in coupled flight. It remains uncertain on the right.",
            28: "Move 28    The destination becomes clear in private-weight flight, ten moves later.",
        },
    ),
    "bounded": (
        "Bounded navigation",
        {
            0: "Both policies start from the same positions and face the same control limits.",
            1: "Move 1    Immediate disclosure lets P2 steer toward the true goal on move 2.",
            20: "Move 20    The learned policy reveals the goal with five moves left.",
        },
    ),
    "manipulation": (
        "TwoArmLift",
        {
            0: "The private pose specifies lateral displacement, lift height and yaw.",
            1: "Move 1    P1’s first command identifies the desired pose.",
        },
    ),
    "cartpole": (
        "CartPole",
        {
            0: "P1 knows the effort penalty. Both forces act on the same cart.",
            1: "Move 1    P2 assigns over 99% probability to the true effort cost after the first force.",
        },
    ),
    "nominal": (
        "Private-weight homing",
        {
            0: "Two possible targets, each with its own tracking weights.",
            1: "Move 1    P2 learns more about the lower target than the upper one.",
            8: "Move 8    Both trajectories now identify their targets.",
        },
    ),
    "disturbed": (
        "Disturbed homing",
        {
            0: "Both executions share the same goal, disturbances and random draws.",
            1: "Move 1    Both policies raise the probability of the true target from 10% to 71%.",
            8: "Move 8    Belief falls to 17.5% with the fixed tree and 44.8% with re-solving.",
        },
    ),
}
GOALS = {
    "hexner": [(0, -1), (0, 1)],
    "navigation": [(-0.75, 0.55), (0.75, 0.55)],
    "flight": [(-0.65, 0.5), (0.65, 0.5)],
    "homing": [(-1, -1), (1, 1)],
}
LABELS = {
    "hexner": ("Lower target", "Upper target"),
    "homing": ("Lower left", "Upper right"),
    "navigation": ("Left goal", "Right goal"),
    "flight": ("Left destination", "Right destination"),
    "cartpole": ("Low effort cost", "High effort cost"),
    "manipulation": ("Left shift  /  −9.2°", "Right shift  /  +9.2°"),
}


@lru_cache(None)
def font(size, bold):
    prop = FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(findfont(prop), size * S)


def point(x, y):
    return (round(S * x), round(S * y))


class Canvas:
    def __init__(self, height):
        self.image = Image.new("RGB", (WIDTH * S, height * S), WHITE)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, s, size=16, color=INK, bold=False, anchor="lm"):
        style = font(size, bold)
        pos = point(x, y)
        a, _, b, _ = self.draw.textbbox(pos, s, font=style, anchor=anchor)
        if a < 0 or b > WIDTH * S:
            raise ValueError(s)
        self.draw.text(pos, s, font=style, fill=color, anchor=anchor)

    def line(self, pts, c, w=2):
        self.draw.line(
            [point(*p) for p in pts], fill=c, width=round(w * S), joint="curve"
        )

    def rect(self, x, y, w, h, c, r=0):
        self.draw.rounded_rectangle(
            [point(x, y), point(x + w, y + h)], radius=r * S, fill=c
        )

    def dot(self, x, y, c, r, outline=None):
        self.draw.ellipse(
            [point(x - r, y - r), point(x + r, y + r)],
            fill=c,
            outline=outline,
            width=2 * S,
        )

    def diamond(self, x, y, c, r):
        self.draw.polygon(
            [point(x + dx, y + dy) for dx, dy in [(0, -r), (r, 0), (0, r), (-r, 0)]],
            fill=c,
        )

    def goal(self, x, y, active):
        col = GOLD if active else "#97ACBB"
        self.dot(x, y, WHITE, 12, col)
        self.dot(x, y, col, 5)


def percentage(p):
    if 0.999 < p < 1:
        return ">99.9%"
    if 0 < p < 0.001:
        return "<0.1%"
    return f"{p:.1%}"


def chart(c, x, y, p, f, description):
    n = len(p) - 1
    t = int(f)
    c.text(x, y, description, 16, INK, True)
    c.text(x + 416, y, percentage(p[t]), 21, GREEN, True, "rm")

    def coord(j, v):
        return x + 36 + 377 * j / n, y + 76 - 52 * v

    for v, label in [(1, "1"), (0.5, "½"), (0, "0")]:
        c.line([coord(0, v), coord(n, v)], LINE, 1)
        c.text(x + 19, coord(0, v)[1], label, 14, MUTED, False, "rm")
    pts = [coord(0, p[0])]
    for j in range(1, t + 1):
        pts.extend([coord(j, p[j - 1]), coord(j, p[j])])
    pts.append(coord(f, p[t]))
    c.line(pts, GREEN, 3)
    c.dot(*pts[-1], GREEN, 5)


def sample(r, f):
    t = int(f)
    x = np.array(r["x"])
    return np.vstack((x[: t + 1], x[t] + (x[min(t + 1, len(x) - 1)] - x[t]) * (f - t)))


def plane(c, l, y, name, r, X):
    flight = name.startswith("flight")
    drone = flight or name == "landing"
    family = (
        "flight" if flight else name if name in ("hexner", "navigation") else "homing"
    )
    targets = GOALS[family]
    scale = {"flight": 135, "homing": 83, "navigation": 99, "hexner": 84}[family]

    def xy(a, b):
        return l + 135 + a * scale, y + 108 - b * scale

    for i in (-1, 0, 1):
        c.line([(l + 10, y + 108 + 60 * i), (l + 260, y + 108 + 60 * i)], LINE, 1)
        c.line([(l + 135 + 73 * i, y + 12), (l + 135 + 73 * i, y + 204)], LINE, 1)
    goal = targets[r["type"] - 1]
    for j, g in enumerate(targets):
        c.goal(*xy(*g), j == r["type"] - 1)
    c.text(l + 290, y + 28, "Altitude" if drone else "Goal distance", 16, MUTED, True)
    for j, col in enumerate((BLUE, RED)):
        i = j * (6 if drone else 4)
        pts = [xy(*q) for q in X[:, i : i + 2]]
        c.line(pts, col, 3.5)
        c.dot(*pts[0], WHITE, 4, col)
        val = X[-1, i + 2] if drone else np.linalg.norm(X[-1, i : i + 2] - goal)
        c.text(l + 290, y + 65 + 64 * j, f"P{j + 1}", 16, col, True)
        c.text(
            l + 290,
            y + 89 + 64 * j,
            f"{val:.3f}" + (" m" if drone else ""),
            19,
            INK,
            True,
        )
    for j, col in enumerate((BLUE, RED)):
        i = j * (6 if drone else 4)
        x0, y0 = xy(*X[-1, i : i + 2])
        if drone:
            for a in (-8, 8):
                for b in (-8, 8):
                    c.line([(x0, y0), (x0 + a, y0 + b)], col, 2)
                    c.dot(x0 + a, y0 + b, WHITE, 3.5, col)
        if j == 0:
            c.dot(x0, y0, col, 7, WHITE)
        else:
            c.diamond(x0, y0, WHITE, 9)
            c.diamond(x0, y0, col, 7)
        if name == "hexner":
            # An arrow shows the acceleration selected at the current decision.
            k = len(X) - 2
            if k < len(r["x"]) - 1:
                delta = np.diff(np.array(r["x"])[k : k + 2, i + 2 : i + 4], axis=0)[0]
                dx, dy = delta * [58, -58]
                end = np.array([x0 + dx, y0 + dy])
                if math.hypot(dx, dy) > 10:
                    c.line([(x0, y0), end], col, 2.5)
                    direction = np.array([dx, dy]) / math.hypot(dx, dy)
                    wing = np.array([-direction[1], direction[0]]) * 4
                    c.line(
                        [end - direction * 8 + wing, end, end - direction * 8 - wing],
                        col,
                        2.5,
                    )
    # Keep the true destination visible even when both vehicles overlap.
    gx, gy = xy(*goal)
    for a in (-1, 1):
        c.line([(gx + 15 * a, gy - 5), (gx + 15 * a, gy + 5)], GOLD, 2)


def cart(c, l, y, r, X, f):
    x, _, theta, _ = X[-1]
    # A schematic cart with a separate horizontal ruler. Pole angle is unscaled.
    cx = l + 146 + 850 * (x + 0.06)
    cy = y + 146
    c.line([(l + 14, cy + 29), (l + 256, cy + 29)], MUTED, 2)
    c.line([(l + 197, cy + 30), (l + 197, cy + 36)], MUTED)
    c.text(l + 197, cy + 49, "0", 14, MUTED, False, "mm")
    c.rect(cx - 31, cy - 1, 62, 20, BLUE, 5)
    for s in (-1, 1):
        c.dot(cx + 19 * s, cy + 21, INK, 7)
    for a in range(12, 120, 10):
        c.line([(cx, cy - a), (cx, cy - a - 5)], "#91ABBF", 1)
    tip = (cx + 118 * math.sin(theta), cy - 118 * math.cos(theta))
    c.line([(cx, cy), tip], INK, 5)
    c.dot(*tip, GOLD, 6)
    c.dot(cx, cy, WHITE, 6, INK)
    c.text(l + 278, y + 23, f"Pole  {np.degrees(theta):+.2f}°", 17, INK, True)
    c.text(l + 278, y + 52, f"Cart  {100 * x:+.1f} cm", 16, MUTED)
    # Use one physical scale for the two forces, with numerical values for the small disturbance.
    u, v = r["forces_N"][min(int(f), len(r["forces_N"]) - 1)]
    for j, (val, col, amount) in enumerate(
        [(u, BLUE, f"{u:+.3f} N"), (v, RED, f"{1000 * v:+.2f} mN")]
    ):
        yy = y + 100 + j * 60
        c.text(l + 278, yy, "P" + str(j + 1), 15, col, True)
        c.text(l + 425, yy, amount, 16, col, True, "rm")
        c.line([(l + 279, yy + 21), (l + 423, yy + 21)], LINE, 5)
        c.line([(l + 351, yy + 13), (l + 351, yy + 29)], MUTED, 1)
        c.line([(l + 351, yy + 21), (l + 351 + val * 48, yy + 21)], col, 6)


def lift(c, l, y, r, X):
    # Top view. Only the end-effector offsets, payload pose and height are
    # state variables. The joints are a schematic two-link construction.
    z = X[-1]
    cx, cy = l + 137 + z[0] * 406, y + 108 - z[1] * 406
    goal = (l + 137 + (1 if r["type"] == 2 else -1) * 0.045 * 406, y + 108)
    c.text(l + 275, y + 25, "Top view", 16, MUTED, True)
    for j, (label, num) in enumerate(
        [
            ("Lift", f"{z[2] * 1000:.1f} mm"),
            ("Shift", f"{z[0] * 1000:+.1f} mm"),
            ("Yaw", f"{np.degrees(z[3]) + 0.0:+.1f}°"),
        ]
    ):
        c.text(l + 275, y + 59 + 50 * j, label, 15, MUTED)
        c.text(l + 275, y + 80 + 50 * j, num, 17, INK, True)
    for j, col in enumerate((BLUE, RED)):
        off = z[6 + 3 * j : 9 + 3 * j]
        hand = np.array([cx + off[0] * 406, cy - off[1] * 406])
        base = np.array([l + (39 if j == 0 else 235), y + (118 if j == 0 else 98)])
        direction = hand - base
        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        elbow = (base + hand) / 2 + normal * math.sqrt(
            80**2 - direction @ direction / 4
        )
        for color, width in [(INK, 15), (col, 10)]:
            c.line([base, elbow, hand], color, width)
        for joint in (base, elbow):
            c.dot(*joint, col, 10, INK)
            c.dot(*joint, WHITE, 4)
        c.dot(*hand, WHITE, 7, col)
        sign = 1 if j == 0 else -1
        c.line(
            [
                hand + [-9, -10 * sign],
                hand + [-9, 0],
                hand + [9, 0],
                hand + [9, -10 * sign],
            ],
            col,
            3,
        )

    def body(center, angle):
        co, si = math.cos(angle), math.sin(angle)
        return [
            np.array(center) + [a * co + b * si, b * co - a * si]
            for a, b in [(-24, -49), (24, -49), (24, 49), (-24, 49), (-24, -49)]
        ]

    co, si = math.cos(z[3]), math.sin(z[3])

    def rail(a, b):
        return cx + a * co + b * si, cy + b * co - a * si

    for sign in (-1, 1):
        c.line([rail(-39, 58 * sign), rail(39, 58 * sign)], INK, 4)
        for side in (-16, 16):
            c.line([rail(side, 48 * sign), rail(side, 58 * sign)], INK, 3)
    pts = body((cx, cy), z[3])
    c.draw.polygon([point(*a) for a in pts], fill=INK)
    c.line(body(goal, 0.16 if r["type"] == 2 else -0.16), GOLD, 3)
    c.line([(cx, cy), ((pts[0] + pts[1]) / 2)], WHITE, 3)
    c.dot(cx, cy, WHITE, 5)


def group(name):
    if name.startswith("flight"):
        return "flight"
    if name in ("landing", "fixed", "resolve", "nominal"):
        return "homing"
    return name


def panel(c, l, y, name, r, f, heading):
    c.rect(l, y, 454, 366, PAPER, 14)
    c.text(l + 18, y + 23, heading, 19, INK, True)
    X = sample(r, f)
    args = c, l + 12, y + 42
    if name == "cartpole":
        cart(*args, r, X, f)
    elif name == "manipulation":
        lift(*args, r, X)
    else:
        plane(*args, name, r, X)
    label = {
        "cartpole": "P2’s belief in this cost",
        "manipulation": "P2’s belief in this pose",
    }.get(name, "P2’s belief in this goal")
    chart(c, l + 18, y + 271, r["p"], f, label)


def layouts():
    base = ROOT / "results/simultaneous"
    first, second = [
        json.loads((base / f"{n}.json").read_text())
        for n in ("alternatives", "gallery")
    ]
    out = {}
    for name in first:
        out[name] = [
            [
                (name, r, LABELS[group(name)][j])
                for j, r in enumerate((first[name], second[name]))
            ]
        ]
    out["flights"] = [
        [
            (name, data[name], label + "   /   " + side)
            for name, label in [
                ("flight-bullet", "Coupled"),
                ("flight-landing", "Private weights"),
            ]
        ]
        for data, side in [(first, "Left"), (second, "Right")]
    ]
    bounded = replay()
    out["bounded"] = [
        [
            ("navigation", bounded[k][j], label + "   /   " + side)
            for k, label in [("learned", "Learned"), ("immediate", "Immediate")]
        ]
        for j, side in enumerate(("Left", "Right"))
    ]
    out["disturbed"] = [
        [
            ("fixed", second["fixed"], "Fixed tree"),
            ("resolve", second["resolve"], "Re-solve"),
        ]
    ]
    return out


def frame(name, rows, f):
    r = rows[0][0][1]
    n = len(r["p"]) - 1
    title, events = EVENTS[name]
    h = 134 + len(rows) * 376
    c = Canvas(h)
    c.text(18, 27, title, 26, INK, True)
    c.text(
        938,
        27,
        f"Moves completed   {int(f):02d} / {n}     {r['dt'] * f:.2f} s",
        19,
        MUTED,
        True,
        "rm",
    )
    c.dot(26, 65, BLUE, 6)
    c.text(40, 65, "P1   Informed", 16, BLUE, True)
    c.diamond(206, 65, RED, 7)
    c.text(221, 65, "P2   Uninformed", 16, RED, True)
    if name != "cartpole":
        c.goal(436, 65, True)
        c.text(456, 65, "True pose" if name == "manipulation" else "True goal", 16)
    c.text(
        938,
        65,
        {
            "cartpole": "Force scale   ±1.5 N",
            "manipulation": "LQ model   /   schematic arms",
            "bounded": "Bounded best responses",
        }.get(name, "LQ model   /   simultaneous moves"),
        16,
        MUTED,
        False,
        "rm",
    )
    for i, row in enumerate(rows):
        for j, (game, record, label) in enumerate(row):
            panel(c, 18 + 470 * j, 88 + 376 * i, game, record, f, label)
    message = events[max(k for k in events if k <= f)]
    c.rect(18, h - 46, 924, 41, "#E1F5EF", 9)
    assert font(17, True).getlength(message) < 900 * S, message
    c.text(480, h - 26, message, 17, GREEN, True, "mm")
    return c.image.resize((WIDTH, h), Image.Resampling.LANCZOS)


def timeline(name, n):
    steps = 5 if n == 10 else 2 if n <= 32 else 1
    events = EVENTS[name][1]
    for i in range(n * steps + 1):
        f = i / steps
        pause = 1100 if f in events else 100
        if f == n:
            pause = 2100
        yield f, pause


def render(name, rows, out):
    times = list(timeline(name, len(rows[0][0][1]["p"]) - 1))
    # A common palette keeps static text and grid colors stable across frames.
    # Include both endpoints for colors that occur only after disclosure.
    samples = [frame(name, rows, times[i][0]) for i in (0, len(times) // 2, -1)]
    strip = Image.new("RGB", (WIDTH, 3 * samples[0].height))
    for i, pic in enumerate(samples):
        strip.paste(pic, (0, i * pic.height))
    palette = strip.quantize(224, dither=Image.Dither.NONE)
    frames = [
        frame(name, rows, f).quantize(palette=palette, dither=Image.Dither.NONE)
        for f, _ in times
    ]
    frames[0].save(
        out / f"{name}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[ms for _, ms in times],
        loop=0,
        disposal=1,
        optimize=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/gallery")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    games = layouts()
    for name in args.names or games:
        render(name, games[name], args.output)
        print(name, flush=True)
