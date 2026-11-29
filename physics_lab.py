"""
physics_lab.py - three experiments behind the sidebar's "Physics lab" tab.
Each one runs ONLY when its own button is clicked (on a background thread,
see visualize.py), on its own behind-the-scenes simulation. Nothing here is
imported at start-up.

    A. mercury_relativity / mercury_planets
         Does Mercury's orbit turn? Newton vs Einstein (43" per century).
    B. integrator_race
         Four integrators against NASA and against time.
    C. butterfly
         Chaos: two copies of an asteroid, 1 metre apart. How far apart
         do they end up?

MEASURING HOW AN ORBIT TURNS: THE LAPLACE-RUNGE-LENZ VECTOR
------------------------------------------------------------
Waiting for Mercury to reach perihelion and timing it is clumsy. There's a
neater trick: from position r and velocity v at ANY moment you can compute
an arrow that points from the Sun to the perihelion, with a length equal to
the eccentricity:

    e_vec = ( (v^2 - mu/r) r_vec - (r_vec . v_vec) v_vec ) / mu,   mu = G (M_sun + M_mercury)

In a pure Newtonian two-body orbit this arrow NEVER moves (it is a conserved
quantity, like energy). So if it turns, something else is acting: other
planets, relativity, or errors of the integrator itself. We record its angle
every 5 days and fit a straight line: the slope is the turning rate.
Unit: arcseconds per century (1 arcsecond = 1/3600 of a degree).
"""

import time
from datetime import datetime, timedelta

import numpy as np

from data_sources import DAY, KM, PHYSICAL_DATA, build_system, fetch_state_vector
from integrator import FORCE_CALLS_PER_STEP, INTEGRATOR_LABELS, INTEGRATORS
from physics import G, SPEED_OF_LIGHT
from simulation import Simulation

START = "2026-01-01"
PLANETS = ["Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
YEAR = 365.25 * DAY
ARCSEC_PER_CENTURY = np.degrees(1.0) * 3600 * 100 * YEAR    # rad/s -> "/century


def _table(head, rows):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table class='ss-evt-table'><tr>{h}</tr>{b}</table>"


def _note(text):
    return f"<span class='ss-note'>{text}</span>"


# ===========================================================================
# A. Relativity and Mercury
# ===========================================================================
def perihelion_angle(sim, i):
    """Direction of body i's perihelion (Laplace-Runge-Lenz vector), radians."""
    s = sim.sun
    r = sim.positions[i] - sim.positions[s]
    v = sim.velocities[i] - sim.velocities[s]
    mu = G * (sim.gravity_masses[s] + sim.gravity_masses[i])
    e = ((v @ v - mu / np.linalg.norm(r)) * r - (r @ v) * v) / mu
    return np.arctan2(e[1], e[0])


def perihelion_turning(names, years, dt_hours, integrator="yoshida4", relativity=False,
                       progress=None, share=(0.0, 1.0)):
    """
    Run `names` for `years` and return Mercury's perihelion turning rate in
    arcseconds per century. share=(start, size) maps this run's progress
    onto part of the progress bar.
    """
    sim = Simulation(build_system(START, names), dt_hours * 3600.0, INTEGRATORS[integrator])
    sim.relativity = relativity
    sim.move_to_center_of_mass()
    m = sim.index("Mercury")
    chunk = max(1, round(5 * DAY / sim.dt))           # sample every 5 days
    n_chunks = int(years * YEAR / (chunk * sim.dt))
    times, angles = [], []
    for k in range(n_chunks + 1):
        times.append(sim.time)
        angles.append(perihelion_angle(sim, m))
        sim.step(chunk)
        if progress and k % 50 == 0:
            progress(share[0] + share[1] * k / n_chunks)
    # unwrap: stop the angle jumping from +180 to -180 degrees; then fit a line
    slope = np.polyfit(np.array(times), np.unwrap(angles), 1)[0]
    return slope * ARCSEC_PER_CENTURY


def einstein_prediction():
    """
    The textbook formula for the extra turning per orbit:
        delta = 6 pi G M / (c^2 a (1 - e^2))      (radians per orbit)
    with Mercury's real a and e computed from NASA's starting state.
    """
    sim = Simulation(build_system(START, ["Sun", "Mercury"]), 3600.0)
    s, m = sim.sun, sim.index("Mercury")
    r = sim.positions[m] - sim.positions[s]
    v = sim.velocities[m] - sim.velocities[s]
    mu = G * (sim.gravity_masses[s] + sim.gravity_masses[m])
    a = 1.0 / (2.0 / np.linalg.norm(r) - (v @ v) / mu)             # vis-viva
    e = np.linalg.norm(((v @ v - mu / np.linalg.norm(r)) * r - (r @ v) * v) / mu)
    period = 2 * np.pi * np.sqrt(a**3 / mu)                          # Kepler III
    per_orbit = 6 * np.pi * G * sim.gravity_masses[s] / (SPEED_OF_LIGHT**2 * a * (1 - e**2))
    return per_orbit / period * ARCSEC_PER_CENTURY


def mercury_relativity(progress=None):
    """
    Sun + Mercury only, so Newton predicts NO turning at all. Run it with
    Einstein's correction off, then on. Yoshida integrator, 2-hour steps,
    10 years each (measured: its own fake turning is only ~2"/century).
    """
    off = perihelion_turning(["Sun", "Mercury"], 10, 2, relativity=False, progress=progress, share=(0, 0.5))
    on = perihelion_turning(["Sun", "Mercury"], 10, 2, relativity=True, progress=progress, share=(0.5, 0.5))
    theory = einstein_prediction()
    rows = [("Newton only", f"{off:+.1f}", "0"),
            ("Newton + Einstein", f"{on:+.1f}", f"{theory:+.1f}"),
            ("<b>Einstein's part</b>", f"<b>{on - off:+.1f}</b>", f"<b>{theory:+.1f}</b>")]
    return (_table(["Sun + Mercury", "Measured", "Theory"], rows)
            + _note("Turning of Mercury's perihelion, arcseconds per century. Newton alone should give 0: "
                    "what's left is the integrator's own tiny error. Einstein's 43\" was the first success "
                    "of general relativity (1915)."))


def mercury_planets(progress=None):
    """
    The other planets tug on Mercury too, and that turns its orbit about
    530"/century, far more than relativity. All planets, Newton only, 30
    years. A Sun + Mercury run with the SAME step is subtracted, to remove
    the integrator's own fake turning at this step size.
    """
    total = perihelion_turning(PLANETS, 30, 6, progress=progress, share=(0, 0.75))
    fake = perihelion_turning(["Sun", "Mercury"], 30, 6, progress=progress, share=(0.75, 0.25))
    rows = [("All planets, Newton", f"{total:+.0f}"),
            ("Integrator's own (Sun + Mercury, same step)", f"{fake:+.0f}"),
            ("<b>The planets' pull</b>", f"<b>{total - fake:+.0f}</b>")]
    return (_table(["Mercury's turning", "\"/century"], rows)
            + _note("Textbook value for the planets: about 532\"/century. Add Einstein's 43\" and you get the "
                    "~575\" that astronomers observed in the 1800s, when only 532\" could be explained."))


# ===========================================================================
# B. The integrator race
# ===========================================================================
def _earth_error_km(sim, end_date):
    """Earth's position relative to the Sun vs NASA's (as in check_accuracy.py)."""
    real_sun, _ = fetch_state_vector(PHYSICAL_DATA["Sun"][0], end_date)
    real_earth, _ = fetch_state_vector(PHYSICAL_DATA["Earth"][0], end_date)
    ours = sim.positions[sim.index("Earth")] - sim.positions[sim.index("Sun")]
    return np.linalg.norm(ours - (real_earth - real_sun)) / KM


RACE = [  # (integrator, step in hours, Einstein's correction on?)
    ("euler", 1.0, False), ("verlet", 1.0, False), ("verlet", 0.25, False),
    ("yoshida4", 1.0, False), ("rk4", 1.0, False), ("yoshida4", 1.0, True),
]
LONG_RUN_CHECKS = (10, 100, 300)    # years


def integrator_race(progress=None):
    """
    Part 1: the Sun, planets and Moon for one year from NASA's data, then
    compare Earth with NASA (as check_accuracy.py does). Verlet with
    15-minute steps costs the same as RK4 with 1-hour steps (4 gravity
    calculations per hour), so it's a fair race.
    The last row adds Einstein's correction (part A): measured, it takes
    Earth from ~61 km off NASA to under 1 km. So the "floor" the integrators
    hit was never the integrator: it was missing physics.
    Part 2: the LONG run. Sun + Earth for 300 years with 2-day steps, to see
    whether the energy error stays put or piles up.
    """
    end = (datetime.fromisoformat(START) + timedelta(days=365)).strftime("%Y-%m-%d")
    rows = []
    jobs = len(RACE) + 4
    for k, (name, dt_h, relativity) in enumerate(RACE):
        sim = Simulation(build_system(START, PLANETS), dt_h * 3600.0, INTEGRATORS[name])
        sim.relativity = relativity
        e0 = sim.energy()
        t0 = time.perf_counter()
        sim.step(round(365 * DAY / sim.dt))
        seconds = time.perf_counter() - t0
        label = INTEGRATOR_LABELS[name].split(" (")[0] + (" <b>+ Einstein</b>" if relativity else "")
        # (With Einstein's correction, Newton's energy formula is no longer the
        # exactly conserved quantity, so that column is left out.)
        energy = "&mdash;" if relativity else f"{abs(sim.energy() / e0 - 1):.0e}"
        error = _earth_error_km(sim, end)
        rows.append((label, f"{dt_h * 60:.0f} min", f"{FORCE_CALLS_PER_STEP[name] / dt_h:.0f}",
                     f"{error:,.1f} km" if error < 10 else f"{error:,.0f} km", energy, f"{seconds:.1f} s"))
        if progress:
            progress((k + 1) / jobs)
    part1 = _table(["Method", "Step", "Gravity calcs / hour", "Earth vs NASA, 1 yr", "Energy error", "Time"], rows)

    rows = []
    for k, name in enumerate(("euler", "verlet", "yoshida4", "rk4")):
        sim = Simulation(build_system(START, ["Sun", "Earth"]), 2 * DAY, INTEGRATORS[name])
        sim.move_to_center_of_mass()
        e0 = sim.energy()
        row = [INTEGRATOR_LABELS[name].split(" (")[0]]
        for year in range(1, LONG_RUN_CHECKS[-1] + 1):
            sim.step(round(YEAR / sim.dt))
            if year in LONG_RUN_CHECKS:
                row.append(f"{abs(sim.energy() / e0 - 1):.0e}")
        rows.append(row)
        if progress:
            progress((len(RACE) + k + 1) / jobs)
    part2 = _table(["Energy error, 2-day steps"] + [f"{y} yr" for y in LONG_RUN_CHECKS], rows)
    return (part1 + _note("Smaller is better. At the same 1-hour step the 4th-order methods beat Verlet; "
                          "then they all stop near 50-60 km. Switching on Einstein's correction removes "
                          "most of that: the floor was missing physics, not the integrator.")
            + part2 + _note("RK4's error grows 10x every time the run gets 10x longer, forever. Verlet's and "
                            "Yoshida's go up and down but never run away (symplectic). Euler's explodes."))


# ===========================================================================
# C. Chaos: the butterfly test
# ===========================================================================
NUDGE = 1.0                         # metres
APOPHIS_FLYBY = "2029-04-13 21:46:13"
BUTTERFLY_END = "2036-04-13"
CHECKPOINTS = ["2027-01-01", "2028-01-01", "2029-04-01", "2029-04-13 12:00", "2029-04-14 06:00",
               "2029-05-01", "2031-01-01", "2033-01-01", BUTTERFLY_END]


def _twin(body, name):
    """A copy of a test particle, moved NUDGE metres along its direction of motion."""
    from copy import deepcopy
    twin = deepcopy(body)
    twin.name = name
    twin.position = body.position + NUDGE * body.velocity / np.linalg.norm(body.velocity)
    return twin


def butterfly(progress=None):
    """
    Two pairs of twins in ONE simulation, from 1 Jan 2026 to 13 Apr 2036:
      - Apophis and a copy 1 m away. Apophis passes 38,000 km from Earth
        in April 2029.
      - Ceres and a copy 1 m away. Ceres stays in the quiet main belt.
    The twins are test particles: they feel the planets but don't pull
    anything, so they share exactly the same Solar System and can't
    disturb each other. We record how far apart each pair drifts.
    """
    bodies = build_system(START, PLANETS, extra_small_bodies=[("99942", "Apophis"), ("1", "Ceres")])
    bodies += [_twin(b, b.name + " twin") for b in bodies if b.name in ("Apophis", "Ceres")]
    sim = Simulation(bodies, 3600.0)
    sim.move_to_center_of_mass()
    ia, ia2 = sim.index("Apophis"), sim.index("Apophis twin")
    ic, ic2 = sim.index("Ceres"), sim.index("Ceres twin")
    start = datetime.fromisoformat(START)
    t_of = lambda d: (datetime.fromisoformat(d) - start).total_seconds()
    t_flyby = t_of(APOPHIS_FLYBY)
    t_end = t_of(BUTTERFLY_END)
    rows = []
    for d in CHECKPOINTS:
        target = t_of(d)
        while sim.time < target - 1:
            # 1-minute steps for two days around the flyby (as in events.py)
            near = abs(sim.time - t_flyby) < 2 * DAY
            dt = 60.0 if near else 3600.0
            if sim.dt != dt:
                sim.set_dt(dt)
            sim.step(max(1, min(int((target - sim.time) // dt), 2000)))
            if progress:
                progress(min(sim.time / t_end, 1.0))
        gap_a = np.linalg.norm(sim.positions[ia] - sim.positions[ia2])
        gap_c = np.linalg.norm(sim.positions[ic] - sim.positions[ic2])
        rows.append((d[:10] + (" " + d[11:16] if len(d) > 10 else ""), _distance(gap_a), _distance(gap_c)))
    return (_table(["Date", "Apophis twins", "Ceres twins"], rows)
            + _note("Both pairs started 1 metre apart on 2026-01-01. A close pass to Earth multiplies "
                    "any tiny difference: that is why Apophis's path after 2029 is so much harder to "
                    "predict, and why astronomers measure it so carefully."))


def _distance(m):
    if m < 1000:
        return f"{m:,.1f} m"
    return f"{m / 1000:,.0f} km"
