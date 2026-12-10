"""
transits.py - light curves: how a star dims when its planets cross in front of it.

WHAT A TRANSIT IS
-----------------
Nobody can see TRAPPIST-1's planets. But seen from Earth, each one passes in
front of its star once per orbit and blocks a little of the light. Measure the
star's brightness again and again, draw it against time, and you get a "light
curve": flat, with a small dip at every crossing (a "transit"). Most known
planets were found this way. A dip tells you three things:

    how DEEP  -> the planet's size. A planet 1/10 as wide as its star covers
                 (1/10)^2 = 1% of it, so the light drops by 1%.
    how OFTEN -> its year.
    how LATE  -> whether other planets pull on it. A planet alone would cross
                 like clockwork. Neighbours tug it ahead or hold it back, so
                 crossings come early or late: "transit timing variations".

HOW WE COMPUTE IT
-----------------
The simulation says where each planet is. Seen from Earth (the unit vector
"earth" points there) split its place, relative to the star, into
    toward : how far in FRONT of the star it is (negative: behind it)
    across : how far to the SIDE
If it's in front and its disc overlaps the star's disc, the overlap's area is
the missing light. Two circles overlap in a shape with an exact formula
(overlap_area), so nothing is approximated there.

WHAT IS SIMPLIFIED
------------------
- The star is an evenly bright disc. Real stars look a bit darker toward the
  edge ("limb darkening"), so real dips have rounder bottoms and can be slightly
  deeper in the middle.
- Our orbits are drawn in one flat plane. The HEIGHT at which a planet crosses
  the star (its "impact parameter" b: 0 = the middle, 1 = the edge) comes from
  NASA, because it decides how long the crossing takes.
- Planets NASA has never seen crossing (tran_flag = 0) are left out: their
  orbits are tilted so they miss the star, or nobody has caught them yet.
"""

import math

import numpy as np

from data_sources import DAY, julian_date

CADENCE = 120.0          # seconds between brightness measurements
REPORT_DAYS = 730        # the report follows every planet for two years
MAX_PLOT_DAYS = 130      # ... and plots at most this much of it


# ------------------------------------------------------------ NASA's side
def transit_data(hostname):
    """{planet letter: NASA's row} for the planets seen crossing this star (downloaded once, then cached)."""
    import nasa_api
    return {r["pl_letter"]: r for r in nasa_api.exoplanet_transits(hostname) if r.get("tran_flag") == 1}


# ------------------------------------------------------------ geometry
def overlap_area(d, big, small):
    """
    Area shared by two circles (radii big and small) whose centres are d apart.
    Works on arrays. Three cases: apart -> 0; small one fully inside -> its whole
    area; partly over the edge -> two "circle slices" minus a kite shape.
    """
    d = np.abs(np.asarray(d, dtype=float))
    out = np.zeros_like(d)
    r_min = min(big, small)
    out[d <= abs(big - small)] = math.pi * r_min**2
    part = (d > abs(big - small)) & (d < big + small)
    x = d[part]
    c1 = np.clip((x**2 + small**2 - big**2) / (2 * x * small), -1, 1)
    c2 = np.clip((x**2 + big**2 - small**2) / (2 * x * big), -1, 1)
    kite = 0.5 * np.sqrt(np.maximum((-x + small + big) * (x + small - big) * (x - small + big) * (x + small + big), 0))
    out[part] = small**2 * np.arccos(c1) + big**2 * np.arccos(c2) - kite
    return out


def hermite(p0, v0, p1, v1, h, s):
    """
    Where something is BETWEEN two known moments h seconds apart (s from 0 to 1):
    the smooth cubic curve that has the right position AND speed at both ends.
    A crossing lasts under an hour and our steps are minutes long, so this is
    what lets us see it in fine detail.
    """
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * h * v0
            + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * h * v1)


class LightMeter:
    """A telescope on Earth, measuring one star's brightness in a running simulation."""

    def __init__(self, sim, earth, nasa):
        """earth: unit vector from the star toward Earth. nasa: transit_data()."""
        self.star = 0
        self.toward = np.asarray(earth, dtype=float)
        self.across = np.array([-self.toward[1], self.toward[0], 0.0])   # sideways, as seen from Earth
        self.radius = sim.bodies[0].radius
        self.planets = []            # (index in the simulation, letter, radius, height of the crossing)
        for i, b in enumerate(sim.bodies):
            letter = b.name.split()[-1]
            if i and letter in nasa:
                impact = nasa[letter].get("pl_imppar") or 0.0
                self.planets.append((i, letter, b.radius, impact * self.radius))
        self.index = np.array([p[0] for p in self.planets], dtype=int)
        self.last = None             # the state at the previous measurement

    def state(self, sim):
        """Each crossing planet's (across, toward) position and velocity relative to the star: two (N, 2) arrays."""
        axes = np.stack([self.across, self.toward], axis=1)
        return ((sim.positions[self.index] - sim.positions[self.star]) @ axes,
                (sim.velocities[self.index] - sim.velocities[self.star]) @ axes)

    def brightness(self, across, toward, alive=None):
        """The star's brightness (1 = nothing in the way) at many moments: arrays of shape (moments, planets)."""
        lost = np.zeros(len(across))
        for k, (_, _, radius, height) in enumerate(self.planets):
            if alive is not None and not alive[k]:
                continue
            d = np.hypot(across[:, k], height)
            lost += np.where(toward[:, k] > 0, overlap_area(d, self.radius, radius), 0.0)
        return 1.0 - lost / (math.pi * self.radius**2)

    def measure(self, sim):
        """
        The brightness since the previous call, as [[time, brightness], ...], every
        CADENCE seconds or finer. After a time jump, or a gap too long to fill in,
        the first entry is [time, None]: "draw no line across here".
        """
        pos, vel = self.state(sim)
        now, last = sim.time, self.last
        self.last = (now, pos, vel)
        alive = sim.alive[self.index]
        if not len(self.index):
            return [[now, None], [now, 1.0]]
        gap = 0.0 if last is None else now - last[0]
        # How far the fastest planet turned since last time: too far, and the curve between is a guess.
        turned = np.max(np.linalg.norm(vel, axis=1) / np.linalg.norm(pos, axis=1)) * gap
        if gap <= 0 or turned > 0.6:
            return [[now, None], [now, float(self.brightness(pos[None, :, 0], pos[None, :, 1], alive)[0])]]
        n = int(np.clip(math.ceil(gap / CADENCE), 1, 200))
        s = np.arange(1, n + 1)[:, None, None] / n
        between = hermite(last[1][None], last[2][None], pos[None], vel[None], gap, s)
        light = self.brightness(between[:, :, 0], between[:, :, 1], alive)
        times = last[0] + gap * s[:, 0, 0]
        return [[float(t), float(f)] for t, f in zip(times, light)]

    def depth(self, k):
        """How much of the light planet k blocks (0.01 = 1%)."""
        return float(overlap_area(np.array([self.planets[k][3]]), self.radius, self.planets[k][2])[0]
                     / (math.pi * self.radius**2))

    def duration(self, k, speed):
        """Seconds from first touch to last touch: the chord across the star, divided by the planet's sideways speed."""
        _, _, radius, height = self.planets[k]
        return 2 * math.sqrt(max((self.radius + radius) ** 2 - height**2, 0.0)) / speed


def skip_to_transit(sim, meter, k, orbits=1.3):
    """
    Run the simulation until just before planet k's next crossing (one crossing's
    length before its middle). Returns the crossing's length in seconds, or None
    if none came.
    """
    def status():
        pos, vel = meter.state(sim)
        x, y, vx = pos[k, 0], pos[k, 1], vel[k, 0]
        length = meter.duration(k, abs(vx)) if vx else 0.0
        return y > 0 and x * vx < 0 and abs(x / vx) < length, length

    pos, vel = meter.state(sim)
    period = 2 * math.pi * np.linalg.norm(pos[k]) / np.linalg.norm(vel[k])
    end, armed = sim.time + orbits * period, not status()[0]
    while sim.time < end:
        sim.step(1)
        near, length = status()
        if near and armed:
            return length
        armed = armed or not near
    return None


# ------------------------------------------------------------ the two-year report
def follow(hostname, date, days, nasa, progress=None, pulls=True):
    """
    Run the system and record every step. pulls=False: the planets feel only the
    star, not each other (the clockwork case, to compare with).
    Returns (meter, times, positions, velocities, info).
    """
    import exoplanets
    from integrator import yoshida4_step
    from simulation import Simulation

    bodies, info = exoplanets.build_exo_system(hostname, date)
    if not pulls:
        for b in bodies[1:]:
            b.is_test_particle = True
    # Yoshida's 4th-order method (integrator.py), not velocity Verlet: Verlet slowly
    # turns a stretched orbit round, and over 1,000 orbits of 55 Cancri e that alone
    # shifted its crossings by 2.5 minutes, as much as a real timing variation.
    sim = Simulation(bodies, dt=exoplanets.time_step(bodies), integrator=yoshida4_step)
    sim.move_to_center_of_mass()
    meter = LightMeter(sim, exoplanets.earth_direction(hostname), nasa)
    n = int(days * DAY / sim.dt)
    times, P, V = np.zeros(n + 1), np.zeros((n + 1, len(meter.index), 2)), np.zeros((n + 1, len(meter.index), 2))
    for i in range(n + 1):
        times[i] = sim.time
        P[i], V[i] = meter.state(sim)
        sim.step(1)
        if progress and i % 2000 == 0:
            progress(0.9 * i / n)
    return meter, times, P, V, info


def crossings(times, P, V, k):
    """The moments planet k is exactly mid-crossing, and its sideways speed then."""
    x, y = P[:, k, 0], P[:, k, 1]
    found, speeds = [], []
    for i in np.flatnonzero((x[:-1] * x[1:] < 0) & (y[:-1] > 0) & (y[1:] > 0)):
        h = times[i + 1] - times[i]
        lo, hi = 0.0, 1.0                        # bisection: halve the interval until we have the moment
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            here = hermite(x[i], V[i, k, 0], x[i + 1], V[i + 1, k, 0], h, mid)
            lo, hi = (mid, hi) if here * x[i] > 0 else (lo, mid)
        found.append(times[i] + lo * h)
        speeds.append(abs(V[i, k, 0] + lo * (V[i + 1, k, 0] - V[i, k, 0])))
    return np.array(found), np.array(speeds)


def timing_shifts(t):
    """
    Transit timing variations (seconds). Fit the best perfectly regular clock
    (first crossing + n x period) to the crossings; what's left over is how
    early (-) or late (+) each one is. Needs at least 4 crossings.
    """
    if len(t) < 4:
        return None
    n = np.arange(len(t))
    return t - np.polyval(np.polyfit(n, t, 1), n)


def analyse(hostname, date, progress=None, days=REPORT_DAYS):
    """Everything the report needs: {meter, info, times, P, V, rows} (rows: one dict per crossing planet)."""
    nasa = transit_data(hostname)
    if not nasa:
        return {"rows": [], "nasa": nasa}
    meter, times, P, V, info = follow(hostname, date, days, nasa, progress)
    rows = []
    for k, (_, letter, _, _) in enumerate(meter.planets):
        t, speeds = crossings(times, P, V, k)
        shifts = timing_shifts(t)
        period = nasa[letter]["pl_orbper"] * DAY
        # NASA's own timetable for our first crossing: its listed transit + a whole number of years.
        listed = (nasa[letter]["pl_tranmid"] - julian_date(date)) * DAY
        off = None
        if len(t):
            off = (t[0] - listed + period / 2) % period - period / 2
        rows.append({
            "k": k, "letter": letter, "count": len(t), "first": t[0] if len(t) else None, "off": off,
            "depth": 100 * meter.depth(k), "nasa_depth": nasa[letter].get("pl_trandep"),
            "hours": meter.duration(k, float(np.mean(speeds))) / 3600 if len(t) else None,
            "nasa_hours": nasa[letter].get("pl_trandur"),
            "shift": float(np.max(np.abs(shifts))) / 60 if shifts is not None else None,
            "nasa_shift": nasa[letter].get("ttv_flag") == 1, "period": period,
        })
    return {"rows": rows, "nasa": nasa, "meter": meter, "info": info, "times": times, "P": P, "V": V}


def light_curve(a, start, end, step=CADENCE):
    """(times, brightness) from start to end, from the recorded run."""
    t = np.arange(start, end, step)
    i = np.clip(np.searchsorted(a["times"], t, side="right") - 1, 0, len(a["times"]) - 2)
    h = a["times"][i + 1] - a["times"][i]
    s = ((t - a["times"][i]) / h)[:, None, None]
    at = hermite(a["P"][i], a["V"][i], a["P"][i + 1], a["V"][i + 1], h[:, None, None], s)
    return t, a["meter"].brightness(at[:, :, 0], at[:, :, 1])


def _plot(a, name):
    """The light curve as a PNG (base64 text): the long view on top, one crossing of each planet below."""
    import base64
    import io

    import matplotlib
    matplotlib.use("Agg")                        # draw to memory, no window
    import matplotlib.pyplot as plt

    rows = [r for r in a["rows"] if r["count"]]
    span = min(1.15 * max(r["period"] for r in rows), MAX_PLOT_DAYS * DAY, a["times"][-1])
    fig = plt.figure(figsize=(9, 5.6), dpi=130, facecolor="#0b1020")
    grid = fig.add_gridspec(2, len(rows), height_ratios=[1.25, 1], hspace=0.5, wspace=0.12)
    colors = plt.cm.rainbow(np.linspace(0.1, 0.95, len(rows)))
    floor = 100 - 1.35 * max(r["depth"] for r in rows)

    def style(ax):
        ax.set_facecolor("#0b1020")
        ax.tick_params(colors="#b9c2dd", labelsize=8)
        ax.ticklabel_format(axis="y", useOffset=False)
        for side in ax.spines.values():
            side.set_color("#3a4468")

    top = fig.add_subplot(grid[0, :])
    t, f = light_curve(a, 0, span)
    top.plot(t / DAY, 100 * f, color="#ffd9a8", lw=0.8)
    low = min(floor, 100 * f.min() - 0.1 * (100 - 100 * f.min()))
    for r, c in zip(rows, colors):               # a coloured tick under each planet's crossings
        tt, _ = crossings(a["times"], a["P"], a["V"], r["k"])
        tt = tt[tt < span]
        top.plot(tt / DAY, np.full(len(tt), low + 0.04 * (100 - low)), "^", color=c, ms=5, label=r["letter"], lw=0)
    top.set_ylim(low, 100 + 0.12 * (100 - low))
    top.set_xlim(0, span / DAY)
    top.set_title(f"{name}: brightness seen from Earth (simulated)", color="#e8ecfa", fontsize=11, pad=24)
    top.set_xlabel("days since the start", color="#b9c2dd", fontsize=8)
    top.set_ylabel("% of full light", color="#b9c2dd", fontsize=8)
    top.legend(ncol=len(rows), fontsize=7, loc="lower center", frameon=False, labelcolor="#e8ecfa",
               bbox_to_anchor=(0.5, 0.99), handletextpad=0.1, columnspacing=0.8)
    style(top)
    first = None
    for j, (r, c) in enumerate(zip(rows, colors)):
        ax = fig.add_subplot(grid[1, j], sharey=first)
        half = 0.9 * r["hours"] * 3600
        # The planet's own dip, with the others taken out (two often cross at once).
        t = np.linspace(-half, half, 240)
        meter = a["meter"]
        speed = meter.duration(r["k"], 1.0) / (r["hours"] * 3600)
        d = np.hypot(t * speed, meter.planets[r["k"]][3])
        f = 1 - overlap_area(d, meter.radius, meter.planets[r["k"]][2]) / (math.pi * meter.radius**2)
        ax.plot(t / 3600, 100 * f, color=c, lw=1.6)
        ax.set_title(r["letter"], color=c, fontsize=10)
        style(ax)
        if first is None:
            first = ax
            ax.set_ylim(floor, 100 + 0.1 * (100 - floor))
        else:
            ax.tick_params(labelleft=False)
    fig.text(0.5, 0.015, "one crossing of each planet (hours from its middle)", color="#b9c2dd", ha="center", fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _num(v, digits):
    return "-" if v is None else f"{v:.{digits}f}"


def none_seen(name):
    """What to say about a star whose planets have never been seen crossing it."""
    return (f"<p class='ss-note'>NASA lists no planet of {name} as seen crossing its star from Earth: their orbits are "
            "tilted so they miss it, or nobody has caught one yet. They were found by their star's wobble instead. "
            "Try TRAPPIST-1.</p>")


def report_html(hostname, date, progress=None):
    """The panel's report (run in a separate process): the plot, then our numbers next to NASA's."""
    import exoplanets
    name = next((s for k, s, _ in exoplanets.SYSTEMS if k == hostname), hostname)
    a = analyse(hostname, date, progress)
    if not a["rows"]:
        return none_seen(name)
    png = _plot(a, name)
    body = "".join(
        f"<tr><td>{r['letter']}</td><td>{_num(r['depth'], 3)}</td><td>{_num(r['nasa_depth'], 3)}</td>"
        f"<td>{_num(r['hours'], 2)}</td><td>{_num(r['nasa_hours'], 2)}</td>"
        f"<td>{_num(r['shift'], 1)}</td><td>{'yes' if r['nasa_shift'] else 'no'}</td></tr>" for r in a["rows"])
    return (
        f"<img class='ss-plot' src='data:image/png;base64,{png}' alt='light curve of {name}' title='Click to enlarge'>"
        "<table class='ss-evt-table ss-exo'><tr><th></th><th>Dip %<br>ours</th><th>Dip %<br>NASA</th>"
        "<th>Hours<br>ours</th><th>Hours<br>NASA</th><th>Shift<br>min</th><th>NASA<br>shifts?</th></tr>"
        f"{body}</table>"
        "<p class='ss-note'><b>Dip</b>: how much light the planet blocks. NASA worked out the planet's size from its dip, so this "
        "checks our geometry rather than predicting anything. <b>Hours</b>: how long a crossing lasts, from our planet's speed. "
        f"<b>Shift</b>: the most any crossing came early or late in {REPORT_DAYS // 365} simulated years, because the planets pull "
        "on each other; the last column says whether astronomers have seen such shifts. The size of the shift depends on "
        "starting positions known only roughly.</p>")


# ------------------------------------------------------------ try it:  python transits.py
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simulate a star's light curve and compare its transits with NASA.")
    parser.add_argument("star", nargs="?", default="TRAPPIST-1", help="NASA's name for the star, e.g. 'TOI-178'")
    parser.add_argument("--days", type=float, default=REPORT_DAYS, help="how long to follow it")
    args = parser.parse_args()

    a = analyse(args.star, "2026-01-01", days=args.days)
    if not a["rows"]:
        raise SystemExit(f"NASA lists no planet of {args.star} as seen crossing its star.")
    print(f"{args.star}: {args.days:g} days")
    print(f"{'':3}{'dip %':>9}{'NASA':>9}{'hours':>8}{'NASA':>8}{'seen':>6}{'shift min':>11}{'NASA?':>7}{'1st vs timetable':>18}")
    for r in a["rows"]:
        print(f"{r['letter']:3}{_num(r['depth'], 4):>9}{_num(r['nasa_depth'], 4):>9}{_num(r['hours'], 2):>8}"
              f"{_num(r['nasa_hours'], 2):>8}{r['count']:>6}{_num(r['shift'], 2):>11}{'yes' if r['nasa_shift'] else 'no':>7}"
              f"{_num(r['off'] / 60 if r['off'] is not None else None, 2) + ' min':>18}")
    # The control: the same run with the planets NOT pulling on each other must be perfect clockwork.
    meter, times, P, V, _ = follow(args.star, "2026-01-01", args.days, a["nasa"], pulls=False)
    worst = max((np.max(np.abs(s)) for k in range(len(meter.planets))
                 if (s := timing_shifts(crossings(times, P, V, k)[0])) is not None), default=None)
    if worst is not None:
        print(f"Control (planets not pulling on each other): largest shift {worst:.3f} seconds")
