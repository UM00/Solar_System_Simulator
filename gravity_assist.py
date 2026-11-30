"""
gravity_assist.py - how spacecraft steal speed from planets ("slingshots"),
checked against real missions.

Part of the sidebar's Mission planner. Loaded only when one of its buttons is
clicked; the work runs in a separate process (see visualize.py).

HOW A GRAVITY ASSIST WORKS
--------------------------
Seen FROM THE PLANET, a passing spacecraft follows a hyperbola: it falls in,
swings round, and leaves with exactly the speed it arrived with (no energy is
gained in the planet's own frame). Only its DIRECTION has turned, by an angle

    sin(delta / 2) = 1 / (1 + r_p v_inf^2 / GM)

r_p   : closest distance to the planet's centre
v_inf : speed relative to the planet, far away
GM    : the planet's gravity. Closer and slower passes turn more.

But the planet itself moves around the Sun (Earth at 30 km/s, Jupiter at
13 km/s). Seen FROM THE SUN, the spacecraft's velocity is
    planet's velocity + its velocity relative to the planet
and turning the second part changes the SUM. Pass BEHIND the planet (on the
side it is moving away from) and you are turned forward, along with the
planet's motion: you speed up. Pass in front and you slow down. The most it
can change, for a given v_inf and closest distance, is

    delta_v = 2 v_inf sin(delta / 2)

The energy isn't free: the planet slows down by the same momentum, but a
planet is so heavy that its change is unmeasurably small (Earth: ~1e-24 m/s
per Juno).

This is how Voyager 2 reached all four giant planets, how Juno got to
Jupiter, and how New Horizons got to Pluto three years sooner.
"""

import math
from datetime import datetime, timedelta

import numpy as np

from body import Body
from data_sources import (DAY, KM, PHYSICAL_DATA, build_system, fetch_state_table, fetch_state_vector,
                          julian_date)
from physics import G
from simulation import Simulation

PLANETS = ["Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]

# Real flybys, with what NASA published. Times are TDB, the clock of our data
# (UTC + 67 s in 2013, + 65 s in 2007). The states come from NASA's own
# reconstructed trajectories in JPL Horizons (spacecraft ids are negative).
FLYBYS = [
    {"key": "juno", "craft": "Juno", "id": "-61", "planet": "Earth", "planet_id": "399",
     "start": "2013-09-19", "end": "2013-10-29", "around": ("2013-10-09 18:20", "2013-10-09 20:20"),
     "fine": 10.0, "fine_window": 0.5 * DAY,
     "published": "closest 19:21 UTC on 9 Oct 2013, 559 km up; speed around the Sun from ~126,000 to ~140,000 km/h "
                  "(more than +3.9 km/s)",
     "source": "https://science.nasa.gov/earth/earth-observatory/getting-a-little-boost-from-home-82713/"},
    {"key": "new-horizons", "craft": "New Horizons", "id": "-98", "planet": "Jupiter", "planet_id": "599",
     "start": "2007-01-29", "end": "2007-03-30", "around": ("2007-02-28 04:00", "2007-02-28 08:00"),
     "fine": 120.0, "fine_window": 3 * DAY,
     "published": "closest about 2.3 million km on 28 Feb 2007; Jupiter added nearly 9,000 mph (~4 km/s)",
     "source": "https://www.nasa.gov/home/hqnews/2007/feb/HQ_07055_New_Horizons_Jupiter_Flyby.html"},
]

# For the "how much can a planet give?" table
SAFE_PASS_KM = {"Venus": 300, "Earth": 300, "Mars": 300, "Jupiter": 300000, "Saturn": 100000}
EXAMPLE_VINF = 6.0 * KM          # a typical approach speed relative to the planet


def _table(head, rows):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table class='ss-evt-table'><tr>{h}</tr>{b}</table>"


def _note(text):
    return f"<span class='ss-note'>{text}</span>"


def turn_angle(r_p, v_inf, gm):
    """How far a flyby turns the direction of travel (radians), from the hyperbola's shape."""
    return 2 * math.asin(1 / (1 + r_p * v_inf**2 / gm))


def slingshot_report(progress=None):
    """
    The theory, planet by planet: for a spacecraft arriving at 6 km/s
    relative to the planet and passing as low as is safe, how much can the
    flyby change its speed around the Sun?
    """
    rows = []
    for name, low_km in SAFE_PASS_KM.items():
        _, gm_km3, radius_km, *_ = PHYSICAL_DATA[name]
        gm = gm_km3 * 1e9
        r_p = (radius_km + low_km) * KM
        delta = turn_angle(r_p, EXAMPLE_VINF, gm)
        rows.append((name, f"{low_km:,} km", f"{math.degrees(delta):.0f}&deg;",
                     f"<b>{2 * EXAMPLE_VINF * math.sin(delta / 2) / KM:.1f} km/s</b>"))
    if progress:
        progress(1.0)
    return (_table(["Fly past", "Lowest pass", "Turn", "Most speed change"], rows)
            + _note("For a spacecraft arriving at 6 km/s relative to the planet. Relative to the planet its "
                    "speed doesn't change, only its direction (turn = 2 asin(1 / (1 + r v&sup2;/GM))); seen "
                    "from the Sun that turn changes the speed by up to 2 v sin(turn/2). Passing behind the planet "
                    "speeds you up, passing in front slows you down. Jupiter's pass is kept far out because of "
                    "its deadly radiation belts."))


# ---------------------------------------------------------------------------
# Checking a real flyby against NASA
# ---------------------------------------------------------------------------
def _seconds(start, when):
    return (datetime.fromisoformat(when) - datetime.fromisoformat(start)).total_seconds()


def craft_body(flyby, date):
    """The spacecraft, where NASA says it was on `date` (a massless test particle)."""
    pos, vel = fetch_state_vector(flyby["id"], date)
    return Body(name=flyby["craft"], mass=0.0, position=pos, velocity=vel, is_test_particle=True, radius=10.0)


def nasa_closest(flyby):
    """NASA's closest approach, from Horizons tables every minute around it (plus a parabola)."""
    a, b = flyby["around"]
    jd, craft, _ = fetch_state_table(flyby["id"], a, b, "1m")
    _, planet, _ = fetch_state_table(flyby["planet_id"], a, b, "1m")
    d2 = np.sum((craft - planet) ** 2, axis=1)
    k = int(np.argmin(d2))
    k = min(max(k, 1), len(d2) - 2)
    y0, y1, y2 = d2[k - 1:k + 2]
    shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)            # parabola through 3 points (as in events.py)
    t = jd[k] + shift * (jd[1] - jd[0])
    d = math.sqrt(y1 - 0.25 * (y0 - y2) * shift)
    return t, d


def _jd_to_text(jd):
    return (datetime(2000, 1, 1) + timedelta(days=jd - 2451544.5)).strftime("%Y-%m-%d %H:%M:%S")


def fly_through(flyby, planet_gravity=True, progress=None, share=(0.0, 1.0)):
    """
    Our simulation, from NASA's state at `start` to `end`: Sun, planets, Moon
    and the spacecraft. Small steps (flyby["fine"]) near the planet.
    planet_gravity=False switches the planet's pull off: "what if there had
    been no flyby?"
    Returns closest (time JD, distance m), final heliocentric speed and position.
    """
    bodies = build_system(flyby["start"], PLANETS)
    if not planet_gravity:
        for b in bodies:
            if b.name == flyby["planet"]:
                b.mass = 0.0
                b.is_test_particle = True
    bodies.append(craft_body(flyby, flyby["start"]))
    sim = Simulation(bodies, 3600.0)
    c, p, s = sim.index(flyby["craft"]), sim.index(flyby["planet"]), sim.index("Sun")
    t_mid = (julian_date(flyby["around"][0]) - julian_date(flyby["start"])) * DAY + 3600.0
    t_end = _seconds(flyby["start"], flyby["end"])
    best = (np.inf, 0.0)
    while sim.time < t_end - 1:
        near = abs(sim.time - t_mid) < flyby["fine_window"]
        dt = flyby["fine"] if near else 3600.0
        if sim.dt != dt:
            sim.set_dt(dt)
        if near:
            n = 1
        else:
            # Big steps, but never past the START of the fine window. Found by
            # testing: a 24-hour jump landed beyond it, so Juno flew past Earth
            # on 1-hour steps (50,000 km each) and came out 235,000 km off.
            limit = t_mid - flyby["fine_window"] if sim.time < t_mid else t_end
            n = min(24, max(1, int((limit - sim.time) // dt)))
        sim.step(n)
        if near:
            d = np.linalg.norm(sim.positions[c] - sim.positions[p])
            if d < best[0]:
                best = (d, sim.time)
        if progress:
            progress(share[0] + share[1] * sim.time / t_end)
    speed = np.linalg.norm(sim.velocities[c] - sim.velocities[s])
    return {"closest": best[0], "t_closest": julian_date(flyby["start"]) + best[1] / DAY,
            "speed_end": speed, "pos_end": sim.positions[c] - sim.positions[s]}


def check_flyby(key="juno", progress=None):
    """
    A real gravity assist, predicted and checked:
      1. Take NASA's state of the spacecraft weeks before the flyby.
      2. Fly it through the flyby with our physics.
      3. Compare with NASA's trajectory: closest approach, speed after,
         position after. Also fly it with the planet's pull switched off
         to see what the flyby gave.
    """
    fb = next(f for f in FLYBYS if f["key"] == key)
    planet_radius = PHYSICAL_DATA[fb["planet"]][2] * KM
    ours = fly_through(fb, True, progress, (0.0, 0.6))
    without = fly_through(fb, False, progress, (0.6, 0.35))
    # NASA: the spacecraft and the Sun at the start and the end
    p0, v0 = fetch_state_vector(fb["id"], fb["start"])
    s0, sv0 = fetch_state_vector(PHYSICAL_DATA["Sun"][0], fb["start"])
    p1, v1 = fetch_state_vector(fb["id"], fb["end"])
    s1, sv1 = fetch_state_vector(PHYSICAL_DATA["Sun"][0], fb["end"])
    speed_start = np.linalg.norm(v0 - sv0)
    nasa_speed_end = np.linalg.norm(v1 - sv1)
    nasa_t, nasa_d = nasa_closest(fb)
    pos_error = np.linalg.norm(ours["pos_end"] - (p1 - s1))
    if progress:
        progress(1.0)
    up = lambda d: f"{d / KM:,.0f} km from the centre ({(d - planet_radius) / KM:,.0f} km up)"
    rows = [
        ("Closest approach, ours", f"{_jd_to_text(ours['t_closest'])} TDB<br>{up(ours['closest'])}"),
        ("Closest approach, NASA", f"{_jd_to_text(nasa_t)} TDB<br>{up(nasa_d)}"),
        ("Speed around the Sun before", f"{speed_start / KM:.2f} km/s"),
        (f"Speed after ({fb['end']}), ours", f"<b>{ours['speed_end'] / KM:.2f} km/s</b> "
                                             f"({(ours['speed_end'] - speed_start) / KM:+.2f})"),
        ("Speed after, NASA", f"<b>{nasa_speed_end / KM:.2f} km/s</b> ({(nasa_speed_end - speed_start) / KM:+.2f})"),
        (f"Same date if {fb['planet']} didn't pull (no flyby)", f"{without['speed_end'] / KM:.2f} km/s"),
        ("<b>What the flyby gave</b>", f"<b>{(ours['speed_end'] - without['speed_end']) / KM:+.2f} km/s</b> "
                                       "around the Sun"),
        (f"Our position vs NASA on {fb['end']}", f"{pos_error / KM:,.0f} km apart"),
    ]
    return (_table([f"{fb['craft']} at {fb['planet']}", ""], rows)
            + _note(f"Started from NASA's position of {fb['craft']} on {fb['start']}, then our own physics. "
                    f"Published: {fb['published']}. <a href='{fb['source']}' target='_blank'>NASA</a>"))
