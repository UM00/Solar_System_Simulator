"""
mission_planner.py - plan a trip from Earth to Mars, then fly it.

Behind the sidebar's "Mission planner" tab. Like the other tabs, nothing here
is loaded until a button is clicked, and the heavy work runs in a separate
process (see visualize.py).

THE BIG IDEA: YOU DON'T FLY AT MARS, YOU FLY TO WHERE MARS WILL BE
------------------------------------------------------------------
A spacecraft leaving Earth is already moving with Earth around the Sun at
~30 km/s. The rocket only adds a few km/s. After that the engine is OFF and
the spacecraft simply orbits the Sun, like a small planet, on an ellipse
that should cross Mars's orbit exactly when Mars is there.

1. HOHMANN TRANSFER (the textbook trip, 1925): for circular orbits, the
   cheapest path is half an ellipse that just touches Earth's orbit
   (perihelion) and Mars's orbit (aphelion). Two burns:
       leave Earth's circle : speed up to the ellipse's speed at 1 AU
       arrive at Mars       : speed up again to Mars's circular speed
   Speeds come from the VIS-VIVA equation  v^2 = GM (2/r - 1/a)  and the
   flight time is half an orbit from Kepler's third law: ~259 days.

2. LAMBERT'S PROBLEM (the real tool): "I'm HERE now and want to be THERE in
   N days: what velocity do I need?" Given two positions and a flight time
   there is exactly one ellipse (going the usual, anticlockwise way)
   that connects them. Solving it for every pair (departure date, arrival
   date) gives the PORKCHOP PLOT, named after its shape, that NASA uses to
   choose launch dates (see porkchop()).

3. FLYING IT (fly()): Lambert's answer only feels the Sun. Our N-body
   simulation also has Earth, Jupiter, ... pulling, so a spacecraft that
   follows the plan blindly misses Mars. Real missions make small TRAJECTORY
   CORRECTION MANEUVERS (TCMs) along the way. correction_burn() does what
   their navigators do: simulate ahead, see where you'd end up, adjust.

NUMBERS ASTRONAUTS USE
----------------------
    v_inf : "hyperbolic excess speed", the speed left over relative to a
            planet once you are far from it (outside its pull)
    C3    : v_inf^2 at departure, in km^2/s^2: the "launch energy" a rocket
            must supply. Smaller C3 = bigger payload for the same rocket.
    Type I / Type II : the transfer goes less / more than half-way around
            the Sun (180 degrees). An exact 180-degree transfer is costly
            for real orbits: Mars's orbit is tilted 1.85 degrees, and at
            exactly 180 degrees the plane can't be chosen to fit.
"""

import base64
import io
import math
from datetime import datetime, timedelta

import numpy as np

from data_sources import AU, DAY, KM, PHYSICAL_DATA, build_system
from physics import G
from simulation import Simulation

START = "2026-01-01"
PLANETS = ["Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
MU_SUN = PHYSICAL_DATA["Sun"][1] * 1e9          # GM in m^3/s^2 (NASA value, km^3 -> m^3)
MU_EARTH = PHYSICAL_DATA["Earth"][1] * 1e9
MU_MARS = 42828.375816 * 1e9                     # Mars alone (PHYSICAL_DATA has the planet, id 499)
R_EARTH = 6378.137 * KM
R_MARS = 3389.5 * KM
OBLIQUITY = math.radians(23.4392911)             # Earth's tilt: ecliptic -> equatorial frame

# NASA's answers for the 2026 window. Source: NASA/TM-2010-216764 "Interplanetary
# Mission Design Handbook: Earth-to-Mars Mission Opportunities 2026 to 2045"
# (Burke, Falck, McGuire), Table 2. Computed by NASA with patched conics, as here.
NASA_HANDBOOK = "https://ntrs.nasa.gov/citations/20100037210"
NASA_2026 = [
    {"label": "Type I, lowest launch energy", "type": "I", "depart": "2026-11-14", "arrive": "2027-08-09",
     "c3": 11.11, "ra": 120.0, "dec": 28.28, "vinf_arrive": 2.915},
    {"label": "Type II, lowest launch energy", "type": "II", "depart": "2026-10-31", "arrive": "2027-08-19",
     "c3": 9.144, "ra": 130.7, "dec": 23.16, "vinf_arrive": 2.729},
    {"label": "Type II, slowest arrival", "type": "II", "depart": "2026-11-06", "arrive": "2027-09-08",
     "c3": 9.646, "ra": 130.0, "dec": 32.8, "vinf_arrive": 2.565},
]

# How the flight is flown (fly() and the 3D view)
START_DISTANCE = 1.0e9          # m: the spacecraft starts 1 million km from Earth, past the Moon
AIM_OFFSET = 30000 * KM         # m: aim to pass Mars this far to one side (not at its centre!)
CAPTURE_APOAPSIS = 100000 * KM  # m: the braking burn puts us on an ellipse reaching this far from Mars
LEO_RADIUS = R_EARTH + 200 * KM # a 200 km parking orbit, where the rocket's final stage starts
TCM_SCHEDULE_DAYS = (30, -30, -5)   # correction burns: 30 days after launch, 30 and 5 days before arrival


def _table(head, rows):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table class='ss-evt-table'><tr>{h}</tr>{b}</table>"


def _note(text):
    return f"<span class='ss-note'>{text}</span>"


def seconds_since_start(date):
    return (datetime.fromisoformat(date) - datetime.fromisoformat(START)).total_seconds()


# ===========================================================================
# 1. Hohmann transfer
# ===========================================================================
def hohmann(r1, r2, mu=MU_SUN):
    """
    Burns (m/s) and flight time (s) for a Hohmann transfer between circular
    orbits of radius r1 and r2, from the vis-viva equation and Kepler III.
    """
    a = (r1 + r2) / 2                                  # the transfer ellipse's semi-major axis
    v_circle_1 = math.sqrt(mu / r1)
    v_circle_2 = math.sqrt(mu / r2)
    v_peri = math.sqrt(mu * (2 / r1 - 1 / a))          # vis-viva at the start (closest point)
    v_apo = math.sqrt(mu * (2 / r2 - 1 / a))           # ... and at the end (farthest point)
    return v_peri - v_circle_1, v_circle_2 - v_apo, math.pi * math.sqrt(a**3 / mu)


def hohmann_report(progress=None):
    """The textbook Earth-to-Mars trip, with 1 AU and 1.524 AU circles."""
    dv1, dv2, t = hohmann(1.0 * AU, 1.524 * AU)
    synodic = 1 / (1 / 365.256 - 1 / 686.98)           # days between launch windows
    # Mars must be ahead of Earth by (180 deg - how far Mars moves during the trip) at launch.
    lead = 180 - 360 * (t / DAY) / 686.98
    if progress:
        progress(1.0)
    rows = [("Burn 1: leave Earth's orbit", f"+{dv1 / KM:.2f} km/s"),
            ("Burn 2: match Mars's orbit", f"+{dv2 / KM:.2f} km/s"),
            ("Total", f"<b>{(dv1 + dv2) / KM:.2f} km/s</b>"),
            ("Flight time (half an orbit)", f"<b>{t / DAY:.0f} days</b>"),
            ("Mars ahead of Earth at launch", f"{lead:.0f}&deg;"),
            ("A window opens every", f"{synodic:.0f} days ({synodic / 365.25:.1f} years)")]
    return (_table(["Hohmann transfer, Earth &rarr; Mars", ""], rows)
            + _note("Circular orbits assumed. Speeds: vis-viva, v&sup2; = GM(2/r &minus; 1/a). Time: Kepler's "
                    "third law. Real orbits are elliptical and tilted, so real trips use the porkchop plot."))


# ===========================================================================
# 2. Lambert's problem (universal variables, as in Curtis, "Orbital
#    Mechanics for Engineering Students", Algorithm 5.2). Works on whole
#    NumPy arrays of problems at once.
# ===========================================================================
def _stumpff(z):
    """Stumpff functions C(z), S(z): they let one formula cover ellipses (z > 0) and hyperbolas (z < 0)."""
    z = np.asarray(z, dtype=float)
    C = np.empty_like(z)
    S = np.empty_like(z)
    pos, neg, small = z > 1e-6, z < -1e-6, np.abs(z) <= 1e-6
    sz = np.sqrt(z[pos])
    C[pos] = (1 - np.cos(sz)) / z[pos]
    S[pos] = (sz - np.sin(sz)) / sz**3
    sn = np.sqrt(-z[neg])
    C[neg] = (np.cosh(sn) - 1) / -z[neg]
    S[neg] = (np.sinh(sn) - sn) / sn**3
    C[small] = 0.5 - z[small] / 24       # first terms of their series
    S[small] = 1 / 6 - z[small] / 120
    return C, S


def lambert(r1, r2, tof, mu=MU_SUN, prograde=True):
    """
    Velocities (v1 at r1, v2 at r2) on the orbit that goes from position r1
    to position r2 in time tof. r1, r2: (..., 3) arrays; tof: (...) array.
    prograde: go round the Sun the usual (anticlockwise) way.

    The unknown is one number z (how "curved" the orbit is). The time it
    takes to get from r1 to r2 grows steadily with z, so z can be found by
    BISECTION: try the middle of an interval, keep the half that contains
    the answer, repeat (60 halvings = more precision than a float has).
    """
    r1 = np.asarray(r1, float)
    r2 = np.asarray(r2, float)
    tof = np.asarray(tof, float)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    cos_dtheta = np.clip(np.sum(r1 * r2, axis=-1) / (n1 * n2), -1, 1)
    cross_z = r1[..., 0] * r2[..., 1] - r1[..., 1] * r2[..., 0]
    dtheta = np.arccos(cos_dtheta)
    # Anticlockwise from r1 to r2 means the turn's z-component is positive;
    # otherwise the anticlockwise way round is the long way (> 180 degrees).
    long_way = (cross_z < 0) if prograde else (cross_z >= 0)
    dtheta = np.where(long_way, 2 * np.pi - dtheta, dtheta)
    A = np.sin(dtheta) * np.sqrt(n1 * n2 / (1 - np.cos(dtheta)))

    def y_of(z):
        C, S = _stumpff(z)
        return n1 + n2 + A * (z * S - 1) / np.sqrt(C), C, S

    def time_of(z):
        y, C, S = y_of(z)
        ok = y > 0
        ys = np.where(ok, y, 1.0)
        t = ((ys / C) ** 1.5 * S + A * np.sqrt(ys)) / np.sqrt(mu)
        return np.where(ok, t, -np.inf)      # y < 0: not a valid orbit, counts as "too short"

    lo = np.full(tof.shape, -4 * np.pi**2)
    hi = np.full(tof.shape, 4 * np.pi**2 - 1e-9)   # z -> 4 pi^2: the time grows without limit
    for _ in range(20):                         # widen lo until the flight there is fast enough
        too_slow = time_of(lo) > tof
        if not too_slow.any():
            break
        lo = np.where(too_slow, lo * 2, lo)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        slow = time_of(mid) > tof
        hi = np.where(slow, mid, hi)
        lo = np.where(slow, lo, mid)
    y, _, _ = y_of(0.5 * (lo + hi))
    # Lagrange coefficients f, g, g-dot turn the answer into velocities
    f = 1 - y / n1
    g = A * np.sqrt(y / mu)
    gdot = 1 - y / n2
    v1 = (r2 - f[..., None] * r1) / g[..., None]
    v2 = (gdot[..., None] * r2 - r1) / g[..., None]
    return v1, v2, dtheta


def ra_dec(v):
    """Direction of an ecliptic vector as right ascension / declination (degrees), Earth's equatorial frame."""
    x, y, z = v
    ye = y * math.cos(OBLIQUITY) - z * math.sin(OBLIQUITY)
    ze = y * math.sin(OBLIQUITY) + z * math.cos(OBLIQUITY)
    return math.degrees(math.atan2(ye, x)) % 360, math.degrees(math.asin(ze / math.sqrt(x * x + ye * ye + ze * ze)))


# ===========================================================================
# Where are Earth and Mars? Our OWN simulation, from NASA's 1 Jan 2026 data
# ===========================================================================
_EPHEMERIS = {}


def ephemeris(days=900, progress=None, share=(0.0, 1.0)):
    """
    Run Sun + planets + Moon from START for `days` days and keep the Sun's,
    Earth's and Mars's state at every midnight. Returns (times, {name: (pos, vel)}).
    """
    if days in _EPHEMERIS:
        return _EPHEMERIS[days]
    sim = Simulation(build_system(START, PLANETS), 3600.0)
    sim.move_to_center_of_mass()
    keep = {n: ([], []) for n in ("Sun", "Earth", "Mars")}
    for d in range(days + 1):
        for n, (p, v) in keep.items():
            p.append(sim.positions[sim.index(n)].copy())
            v.append(sim.velocities[sim.index(n)].copy())
        sim.step(24)
        if progress and d % 50 == 0:
            progress(share[0] + share[1] * d / days)
    out = (np.arange(days + 1) * DAY, {n: (np.array(p), np.array(v)) for n, (p, v) in keep.items()})
    _EPHEMERIS[days] = out
    return out


def transfer(dep_day, arr_day, eph=None):
    """
    Plan one trip: departure and arrival as day numbers since START.
    Heliocentric positions -> Lambert -> v_inf at both ends.
    """
    _, e = eph or ephemeris()
    sun_p, sun_v = e["Sun"]
    r1 = e["Earth"][0][dep_day] - sun_p[dep_day]
    r2 = e["Mars"][0][arr_day] - sun_p[arr_day]
    v1, v2, dtheta = lambert(r1, r2, (arr_day - dep_day) * DAY)
    vinf_dep = v1 - (e["Earth"][1][dep_day] - sun_v[dep_day])
    vinf_arr = v2 - (e["Mars"][1][arr_day] - sun_v[arr_day])
    return {"v1": v1, "vinf_dep": vinf_dep, "vinf_arr": vinf_arr, "dtheta": float(dtheta),
            "c3": float(vinf_dep @ vinf_dep) / KM**2, "vinf_arrive": float(np.linalg.norm(vinf_arr)) / KM}


# ===========================================================================
# 3. The porkchop plot
# ===========================================================================
DEPART_RANGE = ("2026-09-01", 150)     # first date, number of days (like NASA's 160-day span)
ARRIVE_RANGE = ("2027-03-01", 400)


def porkchop_grid(step=1, progress=None):
    """C3 and arrival v_inf for every (departure, arrival) pair, plus the transfer angle."""
    times, e = ephemeris(progress=progress, share=(0.0, 0.7))
    d0 = int(seconds_since_start(DEPART_RANGE[0]) // DAY)
    a0 = int(seconds_since_start(ARRIVE_RANGE[0]) // DAY)
    dep = np.arange(d0, d0 + DEPART_RANGE[1] + 1, step)
    arr = np.arange(a0, a0 + ARRIVE_RANGE[1] + 1, step)
    D, A_ = np.meshgrid(dep, arr)                       # rows: arrival, columns: departure
    sun_p, sun_v = e["Sun"]
    r1 = e["Earth"][0][D] - sun_p[D]
    r2 = e["Mars"][0][A_] - sun_p[A_]
    v1, v2, dtheta = lambert(r1, r2, (A_ - D) * DAY)
    c3 = np.sum((v1 - (e["Earth"][1][D] - sun_v[D])) ** 2, axis=-1) / KM**2
    vinf = np.linalg.norm(v2 - (e["Mars"][1][A_] - sun_v[A_]), axis=-1) / KM
    if progress:
        progress(0.9)
    return dep, arr, c3, vinf, dtheta


def _day_to_date(day):
    return (datetime.fromisoformat(START) + timedelta(days=int(day))).strftime("%Y-%m-%d")


def _plot_png(dep, arr, c3, minima):
    """The porkchop as a PNG (matplotlib, only imported here), returned as base64 text."""
    import matplotlib
    matplotlib.use("Agg")                     # draw to memory, no window
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    start = datetime.fromisoformat(START)
    dd = [start + timedelta(days=int(d)) for d in dep]
    aa = [start + timedelta(days=int(a)) for a in arr]
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=110)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    levels = [8, 9, 10, 11, 12, 14, 16, 20, 25, 30, 40, 50]
    cf = ax.contourf(dd, aa, c3, levels=[0] + levels, cmap="viridis_r", extend="neither")
    cs = ax.contour(dd, aa, c3, levels=levels, colors="white", linewidths=0.5)
    ax.clabel(cs, fmt="%g", fontsize=7)
    tof = (np.array(arr)[:, None] - np.array(dep)[None, :])
    ct = ax.contour(dd, aa, tof, levels=range(100, 501, 50), colors="#ff9f43", linewidths=0.6, linestyles="--")
    ax.clabel(ct, fmt="%d d", fontsize=7)
    for m, style in minima:
        ax.plot(start + timedelta(days=m[0]), start + timedelta(days=m[1]), style, ms=9, mew=1.6, mfc="none")
    ax.xaxis.set_major_locator(mdates.MonthLocator())            # one tick per month
    ax.yaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.yaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for lab in ax.get_xticklabels():
        lab.set_rotation(30)
    ax.tick_params(colors="#c9d1d9", labelsize=8)
    ax.set_xlabel("Leave Earth", color="#c9d1d9")
    ax.set_ylabel("Arrive at Mars", color="#c9d1d9")
    ax.set_title("Launch energy C3 (km²/s²), dashed: days of flight", color="#c9d1d9", fontsize=10)
    for s in ax.spines.values():
        s.set_color("#30363d")
    fig.colorbar(cf, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(colors="#c9d1d9", labelsize=7)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def porkchop(progress=None):
    """
    The 2026 Earth-to-Mars window: C3 for every (departure, arrival) pair, a
    day apart, from our own simulated positions. Then the lowest point of
    each "lobe" (Type I and Type II) is compared with NASA's handbook.
    """
    dep, arr, c3, vinf, dtheta = porkchop_grid(1, progress)
    # 1. Like for like: our numbers on NASA's own dates.
    rows = []
    for n in NASA_2026:
        t = transfer(int(seconds_since_start(n["depart"]) // DAY), int(seconds_since_start(n["arrive"]) // DAY))
        ra, dec = ra_dec(t["vinf_dep"])
        rows += [(f"<b>{n['label']}</b><br>{n['depart']} &rarr; {n['arrive']}", "NASA", f"{n['c3']:.2f}",
                  f"{n['ra']:.0f}&deg;, {n['dec']:.1f}&deg;", f"{n['vinf_arrive']:.3f}"),
                 ("", "ours", f"{t['c3']:.2f}", f"{ra:.0f}&deg;, {dec:.1f}&deg;", f"{t['vinf_arrive']:.3f}")]
    # 2. The lowest point of each lobe of OUR plot.
    minima, found = [], []
    for kind, mask, marker in (("I", dtheta < np.pi, "w+"), ("II", dtheta > np.pi, "wx")):
        masked = np.where(mask, c3, np.inf)
        i, j = np.unravel_index(np.argmin(masked), masked.shape)
        minima.append(((int(dep[j]), int(arr[i])), marker))
        found.append(f"Type {kind}: {_day_to_date(dep[j])} &rarr; {_day_to_date(arr[i])}, C3 {c3[i, j]:.2f} "
                     f"({math.degrees(dtheta[i, j]):.1f}&deg; around the Sun)")
    png = _plot_png(dep, arr, c3, minima)
    if progress:
        progress(1.0)
    return (f"<img class='ss-plot' src='data:image/png;base64,{png}' alt='porkchop plot' "
            f"title='Click to enlarge'>"
            + _table(["NASA's best trips", "", "C3 km&sup2;/s&sup2;", "Launch direction (RA, Dec)",
                      "Arrival v&infin; km/s"], rows)
            + _note("<b>Lowest points of our plot</b> (+ and &times;): " + "; ".join(found) + ". Our Type I "
                    "minimum sits right next to the 180&deg; line, where the orbit's tilt becomes very sensitive; "
                    "NASA's is 2 days away. Every point of the plot is one Lambert solution (" + f"{c3.size:,}"
                    + " of them), with Earth and Mars from our own simulation since " + START
                    + f". <a href='{NASA_HANDBOOK}' target='_blank'>NASA handbook</a>, Table 2."))


# ===========================================================================
# 4. Flying it: correction burns and the test flight
# ===========================================================================
def start_state(earth_pos, earth_vel, vinf_dep):
    """
    Where the spacecraft starts: 1 million km from Earth in the direction of
    v_inf, with the speed it has there after escaping from a low orbit.
    ENERGY: far away it keeps v_inf; at distance r it still has to climb out
    of Earth's pull, so it moves a bit faster: v^2 = v_inf^2 + 2 GM / r.
    """
    u = vinf_dep / np.linalg.norm(vinf_dep)
    speed = math.sqrt(vinf_dep @ vinf_dep + 2 * MU_EARTH / START_DISTANCE)
    return earth_pos + START_DISTANCE * u, earth_vel + speed * u


def launch_dv_from_leo(c3_km2):
    """The rocket's last burn, from a 200 km circular orbit: v_needed - v_circular (vis-viva)."""
    v_esc_needed = math.sqrt(c3_km2 * KM**2 + 2 * MU_EARTH / LEO_RADIUS)
    return v_esc_needed - math.sqrt(MU_EARTH / LEO_RADIUS)


def aim_offset(vinf_arr):
    """
    Aim AIM_OFFSET to the side of Mars, perpendicular to the arrival
    direction (in the ecliptic plane). Aiming at the centre would hit it.
    Mars's gravity then bends the path inwards ("gravitational focusing"):
    passing 30,000 km to the side, it swings in to about 24,700 km.
    """
    side = np.cross(vinf_arr, [0.0, 0.0, 1.0])
    return AIM_OFFSET * side / np.linalg.norm(side)


def _mini_sim(state, craft_pos, craft_vel, target):
    """
    A copy of the Solar System (Sun, planets, Moon) for looking ahead. The
    target planet is made massless so the craft heads for the AIM POINT
    in a straight line (its real pull is felt in the real flight).
    """
    from body import Body
    bodies = [Body(name=n, mass=0.0 if n == target else s["mass"], position=np.array(s["pos"]),
                   velocity=np.array(s["vel"]), is_test_particle=(n == target)) for n, s in state.items()]
    bodies.append(Body(name="craft", mass=0.0, position=craft_pos, velocity=craft_vel, is_test_particle=True))
    return Simulation(bodies, 3600.0)


def _run_to(sim, seconds):
    n = int(seconds // sim.dt)
    sim.step(n)
    rest = seconds - n * sim.dt
    if rest > 1:
        sim.set_dt(rest)
        sim.step(1)
        sim.set_dt(3600.0)


def sun_only_velocity(state, craft_pos, t_left, offset, target="Mars"):
    """
    The plain Lambert plan from where the craft really is: the velocity that
    reaches the aim point (where the target will be + offset) if ONLY the
    Sun pulled. This is what a patched-conic plan, like NASA's handbook, gives.
    """
    sim = _mini_sim(state, np.array(craft_pos, float), np.zeros(3), target)
    _run_to(sim, t_left)
    aim = sim.positions[sim.index(target)] + offset
    sun_now = np.array(state["Sun"]["pos"])
    v1, _, _ = lambert(np.array(craft_pos, float) - sun_now, aim - sim.positions[sim.index("Sun")], t_left)
    return v1 + np.array(state["Sun"]["vel"])


def vinf_from(rel_vel, distance, mu=MU_EARTH):
    """v_inf from the speed at a given distance (energy: v_inf^2 = v^2 - 2 GM / r)."""
    return math.sqrt(max(rel_vel @ rel_vel - 2 * mu / distance, 0.0))


def correction_burn(state, craft_pos, craft_vel, t_left, offset, target="Mars", iterations=6):
    """
    What a navigator does. state: {name: {"pos", "vel", "mass"}} for the
    Sun, planets and Moon now (SI units, lists). t_left: seconds to arrival.
    1. Simulate ahead with the current velocity; where does the craft end up
       compared with the aim point (target + offset)?
    2. Pretend the aim point is off by the opposite amount, and ask Lambert
       for the velocity that would get there. Repeat until the miss is
       under 1 km (a few rounds: each round removes most of the error).
    Returns (new velocity, predicted miss in m).
    """
    craft_pos = np.array(craft_pos, float)
    sim = _mini_sim(state, craft_pos, np.array(craft_vel, float), target)
    _run_to(sim, t_left)
    aim = sim.positions[sim.index(target)] + offset
    sun_end = sim.positions[sim.index("Sun")].copy()
    sun_now = np.array(state["Sun"]["pos"])
    sun_vel_now = np.array(state["Sun"]["vel"])
    goal = aim.copy()
    vel = np.array(craft_vel, float)
    miss = np.linalg.norm(sim.positions[-1] - aim)
    for _ in range(iterations):
        if miss < 1000.0:
            break
        goal = goal - (sim.positions[-1] - aim)     # shift the pretend target by the miss
        v1, _, _ = lambert(craft_pos - sun_now, goal - sun_end, t_left)
        vel = v1 + sun_vel_now
        sim = _mini_sim(state, craft_pos, vel, target)
        _run_to(sim, t_left)
        miss = np.linalg.norm(sim.positions[-1] - aim)
    return vel, miss


def correction_burn_json(state, craft_pos, craft_vel, t_left, offset, progress=None):
    """correction_burn() with plain lists in and out (for the separate process used by the 3D view)."""
    vel, miss = correction_burn(state, craft_pos, craft_vel, t_left, np.array(offset))
    if progress:
        progress(1.0)
    return {"vel": vel.tolist(), "miss": float(miss)}


def capture_burn(rel_pos, rel_vel, mu=MU_MARS):
    """
    At the closest point to Mars, brake so we stay: the new speed is the
    speed of an ellipse from here (periapsis) out to CAPTURE_APOAPSIS
    (vis-viva again). Returns (new relative velocity, delta-v in m/s).
    """
    r = np.linalg.norm(rel_pos)
    a = (r + CAPTURE_APOAPSIS) / 2
    v_new = math.sqrt(mu * (2 / r - 1 / a))
    speed = np.linalg.norm(rel_vel)
    return rel_vel * (v_new / speed), speed - v_new


def snapshot(sim, names=PLANETS):
    """The state correction_burn() needs, from any Simulation."""
    return {n: {"pos": sim.positions[sim.index(n)].tolist(), "vel": sim.velocities[sim.index(n)].tolist(),
                "mass": float(sim.gravity_masses[sim.index(n)])} for n in names}


def fly(choice=1, progress=None):
    """
    The test flight, in our N-body simulation (every planet pulling):
      A. follow Lambert's plan blindly: how close do we get to Mars?
      B. fly it like a real mission: correct the launch, then the
         correction burns of TCM_SCHEDULE_DAYS, then brake into orbit.
    """
    from body import Body
    plan = NASA_2026[choice]
    dep = int(seconds_since_start(plan["depart"]) // DAY)
    arr = int(seconds_since_start(plan["arrive"]) // DAY)
    t = transfer(dep, arr, ephemeris(progress=progress, share=(0.0, 0.3)))
    results = {}
    for mode in ("blind", "corrected"):
        sim = Simulation(build_system(START, PLANETS), 3600.0)
        sim.move_to_center_of_mass()
        _run_to(sim, dep * DAY)
        e = sim.index("Earth")
        pos, vel = start_state(sim.positions[e], sim.velocities[e], t["vinf_dep"])
        sim.add_body(Body(name="Spacecraft", mass=0.0, position=pos, velocity=vel, is_test_particle=True))
        c, m = sim.index("Spacecraft"), sim.index("Mars")
        t_arrive = arr * DAY
        offset = aim_offset(t["vinf_arr"])
        burns = []
        # Both flights start with the Sun-only plan, aimed from the real start point.
        sim.velocities[c] = sun_only_velocity(snapshot(sim), sim.positions[c], t_arrive - sim.time, offset)
        plan_vel = sim.velocities[c].copy()
        if mode == "corrected":
            schedule = [dep * DAY] + [(dep * DAY if k > 0 else t_arrive) + k * DAY for k in TCM_SCHEDULE_DAYS]
        else:
            schedule = []
        for when in schedule:
            _run_to(sim, when - sim.time)
            new_vel, miss = correction_burn(snapshot(sim), sim.positions[c], sim.velocities[c],
                                            t_arrive - sim.time, offset)
            burns.append((sim.time, np.linalg.norm(new_vel - sim.velocities[c]), miss))
            sim.velocities[c] = new_vel
            if len(burns) == 1:      # the launch itself: what C3 does the rocket really have to give?
                vinf = vinf_from(new_vel - sim.velocities[e], START_DISTANCE)
                results_c3 = (vinf / KM) ** 2
        # Approach: fine steps, track the closest point, brake there.
        _run_to(sim, t_arrive - 3 * DAY - sim.time)
        sim.set_dt(60.0)
        closest, capture = np.inf, None
        for _ in range(int(6 * DAY / 60)):
            sim.step(1)
            d = np.linalg.norm(sim.positions[c] - sim.positions[m])
            if d < closest:
                closest, t_closest = d, sim.time
            elif capture is None and closest < 600000 * KM and mode == "corrected":
                rel_v = sim.velocities[c] - sim.velocities[m]
                new_rel, dv_cap = capture_burn(sim.positions[c] - sim.positions[m], rel_v)
                sim.velocities[c] = sim.velocities[m] + new_rel
                capture = dv_cap
                break
        results[mode] = {"closest": closest, "t_closest": t_closest, "burns": burns, "capture": capture}
        if mode == "corrected":
            results[mode]["c3_flown"] = results_c3
        if mode == "corrected":   # does it stay? follow the captured orbit for 30 days
            far = 0.0
            for _ in range(30 * 24 * 6):
                sim.step(1)
                far = max(far, np.linalg.norm(sim.positions[c] - sim.positions[m]))
            results[mode]["orbit_max"] = far
        if progress:
            progress(0.65 if mode == "blind" else 1.0)
    return _flight_report(plan, t, results)


def _flight_report(plan, t, results):
    blind, fixed = results["blind"], results["corrected"]
    when = lambda s: (datetime.fromisoformat(START) + timedelta(seconds=s)).strftime("%Y-%m-%d %H:%M")
    rows = [("Planned launch energy C3", f"{t['c3']:.2f} km&sup2;/s&sup2; (NASA {plan['c3']:.2f})"),
            ("<b>A. Sun-only plan, no corrections</b>", f"passes Mars's centre at <b>{blind['closest'] / KM:,.0f} km</b>"),
            ("<b>B.</b> Launch aimed with every planet's pull", f"{fixed['burns'][0][1]:,.1f} m/s different from A; "
             f"C3 flown {fixed['c3_flown']:.2f} km&sup2;/s&sup2;"),
            ("&nbsp; Rocket's last burn, from a 200 km orbit", f"{launch_dv_from_leo(fixed['c3_flown']) / KM:.2f} km/s")]
    for k, (s, dv, miss) in enumerate(fixed["burns"][1:], start=1):
        rows.append((f"&nbsp; Correction burn TCM-{k}, {when(s)[:10]}", f"{dv:,.2f} m/s"))
    alt = (fixed["closest"] - R_MARS) / KM
    rows += [("Closest to Mars", f"{fixed['closest'] / KM:,.0f} km from the centre ({alt:,.0f} km up), "
                                 f"{when(fixed['t_closest'])}"),
             ("Braking burn into orbit", f"{fixed['capture'] / KM:.2f} km/s" if fixed["capture"] else "none"),
             ("Still in orbit 30 days later?", "yes, never more than "
              f"{fixed.get('orbit_max', 0) / KM:,.0f} km from Mars" if fixed.get("orbit_max", np.inf) < 600000 * KM
              else "no")]
    return (_table([f"Test flight: {plan['label']}", ""], rows)
            + _note("Flown in our N-body simulation, with every planet pulling. A plan that uses only the Sun's "
                    "pull misses, mostly because Earth's own pull bends the path as we leave. Aiming the launch with "
                    "every planet included, plus a few small correction burns (like real missions' TCMs), fixes "
                    "that. Aimed " + f"{AIM_OFFSET / KM:,.0f}" + " km to the side of Mars, so it swings past "
                    "instead of hitting it, then brakes into an orbit."))


def launch_solution(state, t_left, progress=None):
    """
    For the 3D view (run in the separate process): from the live Solar System
    at launch, plan the trip to Mars arriving t_left seconds from now.
      1. Look ahead (Sun, planets, Moon) to see where Mars will be.
      2. Lambert from Earth's centre to there: v_inf at both ends.
      3. Start 1 million km out (start_state), aim with every planet's pull.
    Returns plain lists: start position, velocity, aim offset, C3.
    """
    look = _mini_sim(state, np.array(state["Earth"]["pos"]), np.zeros(3), "Mars")
    _run_to(look, t_left)
    sun0, sunv0 = np.array(state["Sun"]["pos"]), np.array(state["Sun"]["vel"])
    mars_end = look.positions[look.index("Mars")]
    mars_vel_end = look.velocities[look.index("Mars")]
    sun_end, sunv_end = look.positions[look.index("Sun")], look.velocities[look.index("Sun")]
    earth_p, earth_v = np.array(state["Earth"]["pos"]), np.array(state["Earth"]["vel"])
    v1, v2, _ = lambert(earth_p - sun0, mars_end - sun_end, t_left)
    vinf_dep = v1 - (earth_v - sunv0)
    vinf_arr = v2 - (mars_vel_end - sunv_end)
    offset = aim_offset(vinf_arr)
    pos, _ = start_state(earth_p, earth_v, vinf_dep)
    if progress:
        progress(0.3)
    vel = sun_only_velocity(state, pos, t_left, offset)
    vel, miss = correction_burn(state, pos, vel, t_left, offset)
    if progress:
        progress(1.0)
    c3 = (vinf_from(vel - earth_v, START_DISTANCE) / KM) ** 2
    return {"pos": pos.tolist(), "vel": vel.tolist(), "offset": offset.tolist(), "c3": c3,
            "plan_c3": float(vinf_dep @ vinf_dep) / KM**2, "miss": float(miss)}
