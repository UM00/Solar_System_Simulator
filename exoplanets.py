"""
exoplanets.py - other stars' planets, from NASA's Exoplanet Archive, as Bodies.

WHAT THIS FILE DOES
-------------------
Our Solar System starts from NASA's measured POSITIONS (Horizons). For other
stars nobody has positions: the planets are too far away to see. What
astronomers DO measure is each orbit's shape and timing:

    period P       how long one orbit takes        (from repeated transits or wobbles)
    eccentricity e how stretched the ellipse is
    periastron w   where on the orbit the planet comes closest to its star
    transit time   one moment the planet passed IN FRONT of its star, as seen from Earth
    masses         of the star and each planet (NASA gives them in Suns and Earths)

From those we build positions and velocities with Kepler's laws
(orbital_elements.py), then hand them to the SAME Simulation as our Solar
System. From then on it's plain Newton, step by step, planets pulling on each
other, exactly as at home.

HOW THE NUMBERS BECOME A STARTING POINT
---------------------------------------
1. Masses: mass = (Suns x the Sun's GM) / G, and (Earths x Earth's GM) / G,
   with NASA's GM values (data_sources.PHYSICAL_DATA), the project's rule.
2. Orbit size from Kepler's third law: a = (G M P^2 / 4 pi^2)^(1/3). A
   transit period is known to SECONDS, much better than the star's mass, so
   computing a from P keeps every planet's year exactly right for OUR
   physics. NASA's own a is shown alongside as a check.
3. Where on its orbit each planet is on our start date: at a transit the
   planet is exactly between its star and Earth. Angles are counted so that
   Earth lies at 90 degrees, so at a transit the true anomaly is
   f = 90 deg - w. The whole orbit is then swung round (earth_direction) so
   that "toward Earth" really is toward the Sun on the star map. Kepler's equation turns that into a "mean anomaly", which
   grows evenly with time: M(date) = M(transit) + 2 pi (date - transit) / P.
   Thousands of orbits have passed since the transit NASA lists, so a tiny
   error in P adds up; for TRAPPIST-1 it's minutes, a sliver of an orbit.
   No transit time (planets found by the star's wobble) = phase unknown: we
   spread them out and say so.

WHAT WE DON'T KNOW (and assume)
-------------------------------
- Orbits are drawn in ONE flat plane. Transiting planets really are close to
  one plane (we see them all edge-on), but the tilt of each orbit around our
  line of sight is not measured.
- Colours are a guess from size and temperature: no one has a photo of
  these planets' surfaces. The STAR's colour is physics (see star_color).
"""

import math

import numpy as np

from body import Body
from data_sources import AU, DAY, PHYSICAL_DATA, julian_date
from orbital_elements import elements_to_state
from physics import G

GM_SUN = PHYSICAL_DATA["Sun"][1] * 1e9       # m^3/s^2 (NASA's value, km^3/s^2 -> m^3/s^2)
GM_EARTH = PHYSICAL_DATA["Earth"][1] * 1e9
SUN_RADIUS = 6.957e8                         # m (IAU nominal)
EARTH_RADIUS = 6.371e6                       # m
PARSEC_LY = 3.2616                           # light-years in one parsec
STEPS_PER_ORBIT = 200                        # time step = fastest orbit / 200 (see time_step)
SCREEN_SIZE = 30.0                           # the outermost orbit is drawn this many units out
GOLDEN_ANGLE = math.radians(137.5)           # spreads planets with unknown phase evenly round

# The systems offered in the web view's "Other star systems" panel:
# (NASA's name for the star, the name we show, one line on why it's worth a look).
SYSTEMS = [
    ("TRAPPIST-1", "TRAPPIST-1",
     "Seven Earth-sized planets round a cool red dwarf, all closer than Mercury is to the Sun. "
     "Neighbours pull each other into a chain of resonances: while h goes round twice, g goes round 3 times."),
    ("TOI-178", "TOI-178",
     "Six planets; the outer five march in a chain of resonances (18 : 9 : 6 : 4 : 3 orbits)."),
    ("Kepler-11", "Kepler-11",
     "Six planets packed tightly; five of them would fit inside Mercury's orbit."),
    ("Kepler-186", "Kepler-186",
     "Kepler-186 f, found in 2014, was the first Earth-sized planet seen in a star's habitable zone."),
    ("TOI-700", "TOI-700",
     "A red dwarf with two Earth-sized planets, d and e, in its habitable zone, found by NASA's TESS."),
    ("55 Cnc", "55 Cancri",
     "Five planets round a star like the Sun; 55 Cancri e is a lava world whose year lasts under 18 hours."),
    # Tested and left out: Gliese 876. NASA has no transit time for its planet e, so
    # its place on the orbit is a guess, and with that guess Newton throws it out of
    # its resonance with the giant planets: its orbit shrank 56% in 34 simulated years.
    ("Proxima Cen", "Proxima Centauri",
     "The nearest star to the Sun, 4.2 light-years away, with a planet in its habitable zone."),
    ("51 Peg", "51 Pegasi",
     "The first planet found round a Sun-like star (1995): a 'hot Jupiter' with a 4.2-day year."),
]


# Where each star is in our sky, from the same archive (columns ra, dec, sy_dist,
# st_teff, read 2026-12-08). Written here so the star map needs no download at
# start: a system's planets are only downloaded when you fly to it.
#   key: (right ascension deg, declination deg, distance light-years, star temperature K)
SKY = {
    "TRAPPIST-1": (346.6263919, -5.0434618, 40.54, 2566.0),
    "TOI-178": (7.3020115, -30.4541159, 204.50, 4316.0),
    "Kepler-11": (297.1150949, 41.9091092, 2108.12, 5663.0),
    "Kepler-186": (298.652736, 43.9549884, 579.24, 3788.0),
    "TOI-700": (97.0957165, -65.5786149, 101.52, 3459.0),
    "55 Cnc": (133.1468373, 28.3298154, 41.05, 5198.0),
    "Proxima Cen": (217.3934657, -62.6761821, 4.24, 2900.0),
    "51 Peg": (344.3675399, 20.7690958, 50.43, 5761.0),
}
OBLIQUITY = math.radians(23.4392911)     # tilt of Earth's axis: equator vs ecliptic (J2000)


def sky_direction(ra_deg, dec_deg):
    """
    A star's direction as a unit vector in OUR frame (ecliptic, body.py).

    Star catalogues use EQUATORIAL coordinates: right ascension (like a
    longitude, measured along Earth's equator from the March equinox) and
    declination (like a latitude). Our simulation uses the ECLIPTIC (the
    plane of Earth's orbit), which is tilted 23.44 deg to the equator. Both
    share the x axis (the March equinox), so the change is one turn about x:
        y_ecl =  y_eq cos(tilt) + z_eq sin(tilt)
        z_ecl = -y_eq sin(tilt) + z_eq cos(tilt)
    """
    a, d = math.radians(ra_deg), math.radians(dec_deg)
    x, y, z = math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)
    c, s = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
    return np.array([x, y * c + z * s, -y * s + z * c])


def earth_direction(hostname):
    """
    The unit vector from another star toward us, flattened onto the plane its
    planets are drawn in (z = 0). It's the reverse of the star's direction in
    our sky, so from TRAPPIST-1 it points at the Sun on the star map. Flattened,
    because we draw every system lying flat: a star far above or below the
    ecliptic (TOI-700, say) really sees us at a slant.
    """
    if hostname not in SKY:
        return np.array([0.0, 1.0, 0.0])
    d = -sky_direction(*SKY[hostname][:2])
    d[2] = 0.0
    return d / np.linalg.norm(d)


def star_map():
    """Every system on the map: [{key, name, light_years, direction, color}], the Sun first (at home)."""
    out = [{"key": "solar", "name": "Sun", "light_years": 0.0, "direction": np.zeros(3),
            "color": PHYSICAL_DATA["Sun"][5]}]
    for key, name, _ in SYSTEMS:
        ra, dec, ly, teff = SKY[key]
        out.append({"key": key, "name": name, "light_years": ly, "direction": sky_direction(ra, dec),
                    "color": star_color(teff)})
    return out


def system_names():
    """[(star key, shown name), ...] for the menu: no download needed."""
    return [(key, shown) for key, shown, _ in SYSTEMS]


# ------------------------------------------------------------ colours
def star_color(teff):
    """
    The colour of a glowing body at temperature teff (kelvin), as (r, g, b) 0..1.

    PHYSICS: anything hot glows, and the hotter it is the bluer the glow
    (Wien's law: the brightest wavelength is 2,898 micrometre-kelvin / T).
    A 2,600 K red dwarf peaks in the infrared and looks deep orange-red; the
    5,800 K Sun looks white-yellow; a 10,000 K star looks blue-white.
    The formula is a fit to the colours of glowing "black bodies" (Tanner
    Helland's approximation), good to a few percent between 1,000 and 40,000 K.
    """
    t = max(1000.0, min(40000.0, teff or 5800.0)) / 100.0
    r = 1.0 if t <= 66 else min(1.0, 1.292936 * (t - 60) ** -0.1332047592)
    if t <= 66:
        g = 0.3900815788 * math.log(t) - 0.6318414438
    else:
        g = 1.129890861 * (t - 60) ** -0.0755148492
    b = 1.0 if t >= 66 else (0.0 if t <= 19 else 0.5432067891 * math.log(t - 10) - 1.19625408914)
    return tuple(round(max(0.0, min(1.0, c)), 3) for c in (r, g, b))


def planet_color(radius_earths, temperature):
    """
    A GUESS at a planet's look from its size and warmth (nobody has seen them):
      wider than 8 Earths   : a gas giant, tan like Jupiter
      2 to 8 Earths         : a "mini-Neptune" with a thick hazy atmosphere, blue
      rocky, hotter 1,000 K : glowing lava, dark red
      rocky, otherwise      : grey-brown rock, a little bluer if it's mild
    """
    r, t = radius_earths or 1.0, temperature or 300.0
    if r > 8:
        return (0.85, 0.72, 0.55)
    if r > 2:
        return (0.45, 0.65, 0.95)
    if t > 1000:
        return (0.75, 0.30, 0.15)
    if 180 < t < 320:
        return (0.55, 0.62, 0.70)
    return (0.62, 0.56, 0.50)


# ------------------------------------------------------------ the system
def _median(rows, key):
    values = sorted(r[key] for r in rows if r.get(key) is not None)
    return values[len(values) // 2] if values else None


def _anomaly_from_true(f, e):
    """True anomaly f (the real angle from periastron) -> mean anomaly M (the even-ticking one)."""
    E = 2.0 * math.atan2(math.sqrt(1 - e) * math.sin(f / 2), math.sqrt(1 + e) * math.cos(f / 2))
    return E - e * math.sin(E)


def build_exo_system(hostname, date, refresh=False):
    """
    NASA's planets of one star -> (bodies, info).
    bodies: the star (at the centre, at rest) and its planets, as Body objects.
    info  : what the panel shows: name, distance, the star, one row per planet.
    """
    import nasa_api                                      # downloads only on first use (cached)
    rows = nasa_api.exoplanet_system(hostname, refresh)
    if not rows:
        raise ValueError(f"NASA's Exoplanet Archive has no planets for {hostname!r}")
    shown = next((s for k, s, _ in SYSTEMS if k == hostname), hostname)
    blurb = next((b for k, _, b in SYSTEMS if k == hostname), "")

    # The star: the middle value of what the planets' rows say (different papers
    # can give slightly different stellar masses; the median ignores an odd one out).
    m_star = _median(rows, "st_mass") or 1.0
    r_star = _median(rows, "st_rad") or 1.0
    teff = _median(rows, "st_teff") or 5800.0
    gm_star = m_star * GM_SUN
    star = Body(name=shown, mass=gm_star / G, position=np.zeros(3), velocity=np.zeros(3),
                radius=r_star * SUN_RADIUS, color=star_color(teff), is_star=True)

    jd_start = julian_date(date)
    earth = earth_direction(hostname)
    swing = math.atan2(earth[1], earth[0]) - math.pi / 2     # turns "90 degrees" into "toward Earth"
    bodies, planets = [star], []
    for k, row in enumerate(rows):
        period_days = row.get("pl_orbper")
        if not period_days:
            continue                                     # no period: can't place it
        mass_earths = row.get("pl_bmasse") or 1.0
        radius_earths = row.get("pl_rade") or (min(14.0, mass_earths ** 0.55) if mass_earths > 2 else mass_earths ** 0.27)
        e = row.get("pl_orbeccen") or 0.0
        w = math.radians(row.get("pl_orblper") if row.get("pl_orblper") is not None else 90.0)
        gm_planet = mass_earths * GM_EARTH
        mu = gm_star + gm_planet
        period = period_days * DAY
        a = (mu * period**2 / (4 * math.pi**2)) ** (1 / 3)          # Kepler's third law

        t0 = row.get("pl_tranmid")
        if t0:
            m_transit = _anomaly_from_true(math.pi / 2 - w, e)        # at the transit: angle 90 deg
            M = m_transit + 2 * math.pi * (jd_start - t0) / period_days
            phase_known = True
        else:
            M = GOLDEN_ANGLE * k                                     # unknown: spread them out
            phase_known = False
        pos, vel = elements_to_state(np.array([a]), np.array([e]), np.array([0.0]), np.array([swing]),
                                     np.array([w]), np.array([M]), mu)
        name = f"{shown} {row.get('pl_letter') or k + 1}"
        bodies.append(Body(name=name, mass=gm_planet / G, position=pos[0], velocity=vel[0],
                           radius=radius_earths * EARTH_RADIUS,
                           color=planet_color(radius_earths, row.get("pl_eqt")), is_star=False))
        planets.append({
            "name": name, "period_days": period_days, "a_au": a / AU, "nasa_a_au": row.get("pl_orbsmax"),
            "e": e, "mass_earths": mass_earths, "radius_earths": radius_earths,
            "temperature": row.get("pl_eqt"), "phase_known": phase_known,
            "found": f"{row.get('disc_year')}, {row.get('discoverymethod') or ''}".strip(", "),
        })
    if not planets:
        raise ValueError(f"No planet of {hostname!r} has a known orbital period")

    distance_pc = _median(rows, "sy_dist")
    info = {
        "key": hostname, "name": shown, "blurb": blurb,
        "distance_ly": distance_pc * PARSEC_LY if distance_pc else None,
        "star_mass": m_star, "star_radius": r_star, "star_teff": teff,
        "planets": planets,
    }
    return bodies, info


def time_step(bodies):
    """1/200 of the fastest orbit (TRAPPIST-1 b: 1.51 days -> about 11 minutes)."""
    star = bodies[0]
    shortest = None
    for b in bodies[1:]:
        r = np.linalg.norm(b.position - star.position)
        v2 = float(np.dot(b.velocity - star.velocity, b.velocity - star.velocity))
        mu = G * (star.mass + b.mass)
        a = 1.0 / (2.0 / r - v2 / mu)                        # vis-viva equation
        period = 2 * math.pi * math.sqrt(a**3 / mu)
        shortest = period if shortest is None else min(shortest, period)
    return shortest / STEPS_PER_ORBIT


def zoom_for(info, star_drawn_radius):
    """
    Screen units per metre for drawing this system (scene_scale.ScenePlacer).
    The outermost orbit is drawn SCREEN_SIZE units out (Neptune is 300 at
    home), but never so small that the innermost planet sits inside the
    drawn star: its orbit stays at least 4 star-radii out.
    """
    a = [p["a_au"] * AU for p in info["planets"]]
    a_min_closest = min(p["a_au"] * AU * (1 - p["e"]) for p in info["planets"])
    return max(SCREEN_SIZE / max(a), 4.0 * star_drawn_radius / a_min_closest)


# The inner planets' orbits (NASA's semi-major axes, AU), drawn as faint rings
# for comparison: "all of TRAPPIST-1 would fit inside Mercury's orbit".
HOME_ORBITS = [("Mercury", 0.387), ("Venus", 0.723), ("Earth", 1.0), ("Mars", 1.524), ("Jupiter", 5.203)]


def comparison_rings(info, zoom):
    """[(label, drawn radius)] of our planets' orbits that fit the view: up to 3x the outermost planet."""
    outer = max(p["a_au"] for p in info["planets"])
    rings = [(f"{name}'s orbit", a * AU * zoom) for name, a in HOME_ORBITS if a <= 3 * outer]
    if not rings:                                          # a tiny system: show Mercury's anyway
        rings = [("Mercury's orbit", HOME_ORBITS[0][1] * AU * zoom)]
    return rings


def info_html(info, zoom):
    """The panel's description of the system: the star, then a table of the planets."""
    from scene_scale import DISTANCE_SCALE
    planets = info["planets"]
    rows = "".join(
        f"<tr><td>{p['name'].split()[-1]}</td><td>{p['period_days']:.2f}</td>"
        f"<td>{p['a_au']:.4f}</td><td>{p['nasa_a_au'] if p['nasa_a_au'] is not None else '-'}</td>"
        f"<td>{p['mass_earths']:.2f}</td><td>{p['radius_earths']:.2f}</td>"
        f"<td>{'%.0f' % p['temperature'] if p['temperature'] else '-'}</td></tr>" for p in planets)
    unknown = [p["name"].split()[-1] for p in planets if not p["phase_known"]]
    note = (f"<p class='ss-note'>No transit time for {', '.join(unknown)}: where on its orbit it is today "
            "isn't known, so it's placed at a guess.</p>") if unknown else ""
    distance = f"{info['distance_ly']:,.1f} light-years away" if info["distance_ly"] else "distance unknown"
    return (
        f"<p><b>{info['name']}</b>, {distance}. {info['blurb']}</p>"
        f"<p>The star: {info['star_mass']:.3g} times the Sun's mass, {info['star_radius']:.3g} times its width, "
        f"{info['star_teff']:,.0f} K at the surface (the Sun: 5,772 K).</p>"
        "<table class='ss-evt-table ss-exo'><tr><th></th><th>Year<br>days</th><th>a (AU)<br>Kepler</th>"
        "<th>a (AU)<br>NASA</th><th>Mass<br>Earths</th><th>Width<br>Earths</th><th>Temp.<br>K</th></tr>"
        f"{rows}</table>{note}"
        f"<p class='ss-note'>Drawn {zoom / DISTANCE_SCALE:,.0f} times bigger than our Solar System, so the faint "
        "rings show our own planets' orbits to the same scale. Planet colours are a guess.</p>"
    )


# ------------------------------------------------------------ try it:  python exoplanets.py
if __name__ == "__main__":
    import argparse

    from simulation import Simulation

    parser = argparse.ArgumentParser(description="Load another star's planets from NASA and test the orbits.")
    parser.add_argument("star", nargs="?", default="TRAPPIST-1", help="NASA's name for the star, e.g. 'TOI-178'")
    parser.add_argument("--orbits", type=float, default=100, help="how many orbits of the OUTERMOST planet to run")
    args = parser.parse_args()

    bodies, info = build_exo_system(args.star, "2026-01-01")
    print(f"{info['name']}: {len(info['planets'])} planets, "
          f"{info['distance_ly']:.1f} light-years away" if info["distance_ly"] else "")
    print(f"{'planet':<22}{'P (days)':>10}{'a Kepler':>10}{'a NASA':>10}")
    for p in info["planets"]:
        print(f"{p['name']:<22}{p['period_days']:>10.3f}{p['a_au']:>10.4f}{p['nasa_a_au'] or float('nan'):>10.4f}")

    # STABILITY TEST: run Newton's gravity (planets pulling on each other too)
    # and check that no orbit grows or shrinks. We follow each orbit's SIZE, its
    # semi-major axis a, from the vis-viva equation  v^2 = mu (2/r - 1/a):
    # unlike the distance, it doesn't swing up and down along a stretched orbit.
    # It's averaged over the first and the last tenth of the run.
    dt = time_step(bodies)
    sim = Simulation(bodies, dt=dt)
    sim.move_to_center_of_mass()
    outer = max(p["period_days"] for p in info["planets"]) * DAY
    total = args.orbits * outer
    n = int(total / dt)
    chunk = max(1, n // 200)
    samples = []
    for _ in range(0, n, chunk):
        sim.step(chunk)
        r = np.linalg.norm(sim.positions[1:] - sim.positions[0], axis=1)
        v2 = np.sum((sim.velocities[1:] - sim.velocities[0]) ** 2, axis=1)
        mu = G * (sim.masses[0] + sim.masses[1:])
        samples.append(1.0 / (2.0 / r - v2 / mu))
    samples = np.array(samples)
    tenth = max(1, len(samples) // 10)
    first, last = samples[:tenth].mean(axis=0), samples[-tenth:].mean(axis=0)
    print(f"\nNewton, {args.orbits:g} orbits of the outermost planet ({total / DAY / 365.25:.1f} years, "
          f"{n:,} steps of {dt / 60:.1f} min):")
    for p, f, l in zip(info["planets"], first, last):
        print(f"  {p['name']:<22} orbit size (a) changed by {100 * (l - f) / f:+.3f} %")
