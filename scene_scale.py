"""
scene_scale.py - the drawing scales, shared by BOTH 3D views (visualize.py
for VPython and web_view.py for the browser), so they draw the same picture.

THE GOLDEN RULE: physics in TRUE units, drawing in FAKE units
--------------------------------------------------------------
At true scale the Solar System is almost entirely empty space. If Earth's
orbit were a 10 m wide circle, Earth would be a 0.4 mm speck and the Sun
a 9 cm ball. You'd see nothing. Every planetarium app cheats, and so do we.
But we cheat ONLY when drawing:

    - distances : shrunk by one fixed factor (1 AU = 10 screen units;
                  another star's tighter system is zoomed in, see exoplanets.py)
    - sizes     : enlarged A LOT, and compressed with a square root so
                  Jupiter (11x Earth's width) doesn't swallow everything
    - moons     : pushed further from their planet, or they'd sit inside
                  the (enlarged) planet sphere

The simulation itself never sees any of this.

COORDINATES
-----------
The simulation uses z = ecliptic north (body.py). Both VPython and Three.js
use y = up on screen. So simulation (x, y, z) is drawn at screen (x, z, -y).
That's a plain rotation, so left/right handedness is kept and orbits still
run counter-clockwise when seen from above.

This file has no VPython in it on purpose: importing VPython opens a browser
tab, and the web view must not do that.
"""

import math

import numpy as np

from data_sources import AU

DISTANCE_SCALE = 10.0 / AU   # 1 AU -> 10 screen units
EARTH_RADIUS_M = 6.371e6
PLANET_SIZE = 0.20           # Earth's drawn radius, in screen units
STAR_SIZE = 1.2              # the Sun's drawn radius (capped, or it would swallow Mercury)
MIN_SIZE = 0.012             # smallest drawn radius, so small moons/asteroids stay visible
# Moon distances (see moon_distance): true to the PLANET'S drawn size out to
# MOON_ZONE planet radii (where rings live), compressed beyond that.
MOON_ZONE = 3.0
MOON_GAMMA = 0.25


# Saturn's rings, from NASA's Saturnian Rings Fact Sheet (see rings.py for the physics):
# (name, inner edge, outer edge [Saturn equatorial radii], optical depth, albedo).
# Middle of NASA's quoted ranges where a range is given.
SATURN_RINGS = [
    ("C ring",           1.239, 1.526, 0.10, 0.20),
    ("B ring",           1.526, 1.950, 1.50, 0.50),
    ("Cassini Division", 1.950, 2.030, 0.05, 0.30),
    ("A ring",           2.030, 2.270, 0.70, 0.50),
    ("F ring",           2.318, 2.322, 0.10, 0.60),
]
SATURN_EQUATORIAL_RADIUS_KM = 60268.0
RING_ICE_COLOR = (1.0, 0.93, 0.80)       # pale, slightly warm ice


SUN_RADIUS_M = 6.957e8      # the Sun's radius (IAU nominal value), for sizing other stars


# THE STAR MAP: other planetary systems are drawn as distant stars, in their REAL
# direction but at SHORTENED distances. At our scale TRAPPIST-1 (40.5 light-years)
# would be 26 million units away; graphics cards can't draw that sharply. So the
# distance is squeezed with a logarithm: each 10x farther adds STAR_MAP_UNITS.
#   Proxima Centauri (4.24 ly) -> 3,000 units   TRAPPIST-1 (40.5 ly) -> 5,940
#   Kepler-11 (2,108 ly)       -> 11,100 units  (Neptune's orbit: 300)
# The ORDER of the distances is kept; the labels show the true ones.
STAR_MAP_UNITS = 3000.0
STAR_MAP_NEAREST_LY = 4.24   # Proxima Centauri, the nearest star


def star_map_distance(light_years):
    """How far from the Sun (screen units) to draw a star that is this many light-years away."""
    return STAR_MAP_UNITS * (1.0 + math.log10(max(light_years, STAR_MAP_NEAREST_LY) / STAR_MAP_NEAREST_LY))


def display_radius(body):
    """A body's DRAWN radius in screen units (see the golden rule above)."""
    if body.is_star:
        # Same square-root squeeze as the planets, measured against the Sun:
        # the Sun is exactly STAR_SIZE, TRAPPIST-1 (12% of the Sun's width)
        # sqrt(0.12) = 0.35 of it, so a red dwarf really looks small.
        return STAR_SIZE * math.sqrt(body.radius / SUN_RADIUS_M) if body.radius < 4 * SUN_RADIUS_M else 2 * STAR_SIZE
    # Square root keeps the size ORDER right (Jupiter > Earth > Moon)
    # without the giants being absurdly large. A minimum size keeps tiny
    # moons and asteroids (Phobos is 22 km wide) visible as dots.
    return max(PLANET_SIZE * math.sqrt(body.radius / EARTH_RADIUS_M), MIN_SIZE)


def moon_distance(q):
    """
    How far from its planet to DRAW a moon, in the planet's DRAWN radii,
    given its TRUE distance q in the planet's real radii.

    Planets are drawn ~150x too big but distances between planets are true
    to scale, so a moon at its real distance would sit INSIDE its enlarged
    planet. So:
      - out to MOON_ZONE (3 radii) exactly as is. That's where rings live,
        so rings and the planet keep their true proportions;
      - beyond that, compressed with a power law,  q' = 3 * (q / 3)^0.25,
        the same idea as the square-root sizes: the ORDER of the moons is
        kept, they never land inside the planet or its rings, and far moons
        (Iapetus at 61 Saturn radii) don't fly off the screen.
    Examples: our Moon (60 Earth radii) -> 6.4; Io (6 Jupiter radii) -> 3.6;
    Titan (21 Saturn radii) -> 4.9. Works on a single number or a NumPy array.
    """
    q = np.asarray(q, dtype=float)
    out = np.where(q <= MOON_ZONE, q, MOON_ZONE * (np.maximum(q, 1e-300) / MOON_ZONE) ** MOON_GAMMA)
    return float(out) if out.ndim == 0 else out


def to_screen_axes(p):
    """Swap simulation axes (x, y, z) to screen axes (x, z, -y), for one point or an (N, 3) array."""
    p = np.asarray(p, dtype=float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


class ScenePlacer:
    """
    Turns ALL the simulation's positions into drawn screen positions at once
    (NumPy, no loop over bodies): distances scaled, moons pushed out with
    moon_distance(). Used by the web view every frame.
    """

    def __init__(self, sim, indices, distance_scale=DISTANCE_SCALE):
        """
        indices: which bodies to place (the web view skips belt asteroids, drawn as dots).
        distance_scale: screen units per metre. Our Solar System uses DISTANCE_SCALE
        (1 AU = 10 units); another star's planets, packed much closer, are drawn
        bigger (exoplanets.zoom_for), so they don't all sit inside their star.
        """
        self.sim = sim
        self.scale = distance_scale
        self.indices = np.asarray(indices, dtype=int)
        bodies = [sim.bodies[i] for i in self.indices]
        self.radii = np.array([display_radius(b) for b in bodies])
        # For each moon: its planet's index in the simulation, real radius and DRAWN radius.
        self.moon_rows, self.parent_index, self.parent_radius, self.parent_drawn = [], [], [], []
        for row, b in enumerate(bodies):
            if b.parent and b.parent in sim.names:
                j = sim.index(b.parent)
                self.moon_rows.append(row)
                self.parent_index.append(j)
                self.parent_radius.append(sim.bodies[j].radius)
                self.parent_drawn.append(display_radius(sim.bodies[j]))
        self.moon_rows = np.array(self.moon_rows, dtype=int)
        self.parent_index = np.array(self.parent_index, dtype=int)
        self.parent_radius = np.array(self.parent_radius)
        self.parent_drawn = np.array(self.parent_drawn)

    def positions(self):
        """(N, 3) screen positions of the chosen bodies, right now."""
        pos = self.sim.positions
        out = to_screen_axes(pos[self.indices]) * self.scale
        if len(self.moon_rows):
            # Only moons whose planet still exists (an experiment may destroy it).
            ok = self.sim.alive[self.parent_index]
            rows, parents = self.moon_rows[ok], self.parent_index[ok]
            rel = pos[self.indices[rows]] - pos[parents]
            dist = np.linalg.norm(rel, axis=1)
            q = dist / self.parent_radius[ok]
            direction = to_screen_axes(rel) / np.maximum(dist, 1e-300)[:, None]
            out[rows] = (to_screen_axes(pos[parents]) * self.scale
                         + direction * (moon_distance(q) * self.parent_drawn[ok])[:, None])
        return out
