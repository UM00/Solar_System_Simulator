"""
visualize.py - the 3D view, drawn with VPython (opens in a browser tab).

THE GOLDEN RULE: physics in TRUE units, drawing in FAKE units
--------------------------------------------------------------
At true scale the Solar System is almost entirely empty space. If Earth's
orbit were a 10 m wide circle, Earth would be a 0.4 mm speck and the Sun
a 9 cm ball. You'd see nothing. Every planetarium app cheats, and so do we.
But we cheat ONLY when drawing:

    - distances : shrunk by one fixed factor (1 AU = 10 screen units)
    - sizes     : enlarged A LOT, and compressed with a square root so
                  Jupiter (11x Earth's width) doesn't swallow everything
    - moons     : pushed further from their planet, or they'd sit inside
                  the (enlarged) planet sphere

The simulation itself never sees any of this.

TWO KINDS OF MOTION
-------------------
    REVOLUTION : moving around the Sun. Comes from the gravity simulation.
    ROTATION   : spinning around its own axis. Doesn't affect the orbit in
                 this model (gravity acts on the centre of mass), so it's
                 simple geometry: angle turned = 360 deg * elapsed / period.

AXIAL TILT AND THE SEASONS
--------------------------
A spinning planet acts like a gyroscope: its axis keeps pointing the SAME
way in space all year. Earth's leans 23.44 deg. In June the northern
half leans toward the Sun (long days, summer). Six months later Earth is
on the other side of the Sun with the axis still leaning the same way,
so the north leans AWAY (winter). Watch Earth's lit side to see it.

COORDINATES
-----------
The simulation uses z = ecliptic north (body.py). VPython uses y = up on
screen. So simulation (x, y, z) is drawn at screen (x, z, -y). That's a
plain rotation, so left/right handedness is kept and orbits still run
counter-clockwise when seen from above.

THE PAGE LAYOUT
---------------
ui_theme.py turns VPython's page into a full-window view with:
    - a HUD (top-left): date, speed, what you're following
    - a sidebar (button top-right, or the H key) with all the controls
The other helpers: camera.py (flying), trails.py (orbit trails),
starfield.py (background stars).
"""

import json
import math
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from vpython import (
    box,
    button,
    canvas,
    checkbox,
    color,
    compound,
    cone,
    cylinder,
    label,
    local_light,
    mag,
    menu,
    slider,
    sphere,
    textures,
    vector,
    wtext,
)

import ui_theme
from integrator import INTEGRATOR_LABELS, INTEGRATORS
from camera import FlyCamera
from body import Body
from data_sources import AU, DAY
from experiments import PRESETS, ExperimentLab
from rings import SaturnRings, orient
from starfield import StarField
from swarm_view import SwarmClouds
from trails import OrbitTrails

# ---- drawing scales (change these freely; they don't touch the physics) ---
DISTANCE_SCALE = 10.0 / AU   # 1 AU -> 10 screen units
EARTH_RADIUS_M = 6.371e6
PLANET_SIZE = 0.20           # Earth's drawn radius, in screen units
STAR_SIZE = 1.2              # the Sun's drawn radius (capped, or it would swallow Mercury)
MIN_SIZE = 0.012             # smallest drawn radius, so small moons/asteroids stay visible
# Moon distances (see _scene_position): true to the PLANET'S drawn size out to
# MOON_ZONE planet radii (where rings live), compressed beyond that.
MOON_ZONE = 3.0
MOON_GAMMA = 0.25
SLIDER_LENGTH = 290          # pixels, to fit the sidebar
POSITION_TOLERANCE = 0.0005  # skip moves smaller than this x distance to camera (~1/3 pixel)
MAX_FPS = 60                 # at most this many frames a second (see run())
LAZY_AFTER_FRAMES = 10      # build the star background and belt dots after this many frames
REAL_SKY_GLOW = 1.0          # starting brightness of the Milky Way picture (realsky.py), slider 0..1.5
CRAFT_NAME = "Spacecraft"    # the body added by the Mission planner (mission_view.py)
CRAFT_SIZE = 0.015           # the satellite body's width in screen units (it's drawn, not to scale)
DISH_TURN_DEGREES = 3.0      # re-point the dish at Earth only after Earth's direction moved this much
# The Mission planner's trips (indices into mission_planner.NASA_2026, from NASA's handbook).
# Written out here so the sidebar can show them without loading the planner.
MISSION_CHOICES = [("Type II: 31 Oct 2026 -> 19 Aug 2027 (least energy)", 1),
                   ("Type I: 14 Nov 2026 -> 9 Aug 2027 (faster)", 0),
                   ("Type II: 6 Nov 2026 -> 8 Sep 2027 (gentlest arrival)", 2)]
# Real gravity assists (keys of gravity_assist.FLYBYS), also written out to keep the planner unloaded.
FLYBY_CHOICES = [("Juno at Earth, 9 Oct 2013", "juno"),
                 ("New Horizons at Jupiter, 28 Feb 2007", "new-horizons")]


def to_scene(p):
    """Simulation coordinates (metres, z-up) -> VPython screen vector (y-up)."""
    return vector(p[0], p[2], -p[1]) * DISTANCE_SCALE


def to_scene_array(p):
    """The same conversion for a whole (N, 3) array at once (used for swarms)."""
    return to_scene_axes(p) * DISTANCE_SCALE


def to_scene_axes(p):
    """Only swap the axes, no scaling: for DIRECTIONS such as the stars' (realsky.py)."""
    return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])


def display_radius(body):
    if body.radius > 1e8:  # bigger than any planet -> it's a star
        return STAR_SIZE
    # Square root keeps the size ORDER right (Jupiter > Earth > Moon)
    # without the giants being absurdly large. A minimum size keeps tiny
    # moons and asteroids (Phobos is 22 km wide) visible as dots.
    return max(PLANET_SIZE * math.sqrt(body.radius / EARTH_RADIUS_M), MIN_SIZE)


class SolarSystemView:
    def __init__(self, sim, start_date, days_per_second=10.0, rebuild=None):
        """
        rebuild : optional function date -> list of Body, building the SAME
                  system for another date. Used by "Real events > Show me" to
                  time-travel (main.py passes build_system with its SETTINGS).
        """
        self.sim = sim
        self.start_date = start_date
        self.start = datetime.fromisoformat(start_date)
        self.rebuild = rebuild
        self.days_per_second = days_per_second
        self.paused = False
        self.time_debt = 0.0  # simulated seconds owed but not yet stepped
        self.following = None

        # The size is only a starting value: ui_theme stretches it to the window.
        self.scene = canvas(title="", width=1280, height=800, background=color.black)
        # The Sun is the ONLY light source, so planets get a real
        # day side and night side. A little ambient light keeps the
        # night side faintly visible.
        self.scene.lights = []
        self.scene.ambient = color.gray(0.12)
        self.sun_light = None

        # HUD (top-left): one block of HTML, rewritten every frame.
        self.hud = wtext(pos=self.scene.title_anchor, text="")

        self.spheres = {}
        self.labels = {}
        self.spin_axes = {}  # screen-space spin axis of each body
        # Bodies drawn as their own sphere. Swarm members (the asteroid belt)
        # are drawn as dots by SwarmClouds instead.
        self.drawn = [(i, b) for i, b in enumerate(sim.bodies) if not b.swarm]
        for _, body in self.drawn:
            self._create_sphere(body)
        self.bodies_by_name = {b.name: b for _, b in self.drawn}
        # Planets (not the Sun, moons or asteroids): used to draw the spacecraft
        self._planet_names = [b.name for _, b in self.drawn
                              if not b.parent and 1e6 < b.radius < 1e8 and not b.is_test_particle]

        self.rings = None
        if "Saturn" in self.spheres:
            self.rings = SaturnRings(self.spheres["Saturn"], self.spin_axes["Saturn"],
                                     self.bodies_by_name["Saturn"].radius / 1000.0)

        self.swarms = SwarmClouds(sim, to_scene_array)
        self.lab = ExperimentLab(sim)    # "what if?" experiments (experiments.py)
        self.labels_on = True
        # Real events (events.py): one background job at a time, see _start_job.
        self.evt_index = 0
        self._job = None             # {"label", "progress", "result", "error", "done"}
        self._pending_travel = None  # NASA bodies loaded by a "Show me" job, applied in run()
        self.watching = None         # (event, its time) being watched, for the HUD readout
        self._normal_dt = sim.dt
        self._fine_until = None      # sim time after which normal time steps come back
        self.hold = False            # True while mission control computes a burn: time stands still
        self.mission = None          # the live Mars mission (mission_view.Mission), if any
        self.mission_choice = MISSION_CHOICES[0][1]
        self._hidden = set()             # bodies hidden because they were destroyed
        self._last_status = None
        # LAZY LOADING: the 1,500-star background is built a few frames AFTER
        # the Solar System first appears (see run()), so you see something
        # sooner. Building it means 1,500 objects merged into one in the browser.
        self.stars = None
        self._stars_wanted = True
        # The real sky (realsky.py) is only downloaded/built when its box is ticked.
        self.real_sky = None
        self._real_sky_wanted = False
        self._real_sky_loading = False
        self._glow = REAL_SKY_GLOW
        self._frame = 0
        self.trails = OrbitTrails(sim, self.spheres)
        self.camera = FlyCamera(self.scene)
        self._fit_camera()
        self._build_controls()
        ui_theme.install(self.scene)   # last: restyles the page into HUD + sidebar
        self.follow("Earth")           # start by following Earth (the user's choice of default view)

    # --------------------------------------------------------------- setup
    def _make_satellite(self, body):
        """
        The spacecraft is drawn as a SATELLITE, not a ball, so nobody takes it
        for a moon or an asteroid. Five simple shapes glued into one object
        (a VPython compound, which moves as one thing and costs one message):
            gold box        : the body (real craft are wrapped in gold foil
                              to keep their temperature steady)
            two blue panels : solar panels, sticking out along its "axis"
            white dish      : the high-gain antenna, along its "up"
        Built around the origin, then moved into place.
        """
        u = CRAFT_SIZE
        parts = [
            box(pos=vector(0, 0, 0), size=vector(u, u, u), color=vector(0.95, 0.75, 0.25)),
            box(pos=vector(1.9 * u, 0, 0), size=vector(2.6 * u, 0.05 * u, 0.9 * u), color=vector(0.15, 0.3, 0.85)),
            box(pos=vector(-1.9 * u, 0, 0), size=vector(2.6 * u, 0.05 * u, 0.9 * u), color=vector(0.15, 0.3, 0.85)),
            cylinder(pos=vector(0, 0.5 * u, 0), axis=vector(0, 0.35 * u, 0), radius=0.06 * u, color=color.gray(0.7)),
            cylinder(pos=vector(0, 0.85 * u, 0), axis=vector(0, 0.06 * u, 0), radius=0.7 * u, color=color.white),
            cone(pos=vector(0, 0.91 * u, 0), axis=vector(0, 0.3 * u, 0), radius=0.1 * u, color=color.gray(0.8)),
        ]
        sat = compound(parts, pos=to_scene(body.position))
        # The camera asks every object for a radius (how far to stay when
        # following it, how close the nearest object is). A compound has a
        # size, not a radius, so give it one: about half its width.
        sat.radius = 3.2 * u
        sat.dish_dir = vector(0, 1, 0)     # where the dish points now (screen frame)
        return sat

    def _aim_dish(self, sat):
        """
        Turn the satellite so its dish points at Earth, as real deep-space
        craft do to talk to NASA's Deep Space Network. Only re-sent when
        Earth's direction has changed by DISH_TURN_DEGREES (fewer messages).
        """
        if "Earth" not in self.spheres:
            return
        to_earth = self.spheres["Earth"].pos - sat.pos
        if mag(to_earth) == 0:
            return
        to_earth = to_earth.norm()
        if math.degrees(math.acos(max(-1.0, min(1.0, to_earth.dot(sat.dish_dir))))) < DISH_TURN_DEGREES:
            return
        # Panels across, dish toward Earth: pick a panel direction at right angles to the dish.
        across = to_earth.cross(vector(0, 1, 0))
        if mag(across) < 1e-6:
            across = vector(1, 0, 0)
        sat.axis = across.norm() * mag(sat.axis)     # a compound's axis length is its size: keep it
        sat.up = to_earth
        sat.dish_dir = to_earth

    def _create_sphere(self, body):
        if body.name == CRAFT_NAME:
            s = self._make_satellite(body)
            self.spheres[body.name] = s
            self.spin_axes[body.name] = vector(0, 1, 0)
            self.labels[body.name] = label(pos=s.pos, text=body.name, xoffset=12, yoffset=12, height=11,
                                           color=color.white, box=False, opacity=0, line=False)
            return
        is_star = body.radius > 1e8
        textured = body.texture is not None
        extra = {"texture": getattr(textures, body.texture)} if textured else {}
        s = sphere(
            pos=to_scene(body.position),
            radius=display_radius(body),
            color=color.white if textured else vector(*body.color),
            **extra,
            emissive=is_star,  # stars glow; they aren't lit by something else
            shininess=0.0,
        )
        if is_star and self.sun_light is None:
            self.sun_light = local_light(pos=s.pos, color=color.white)

        # ---- axial tilt -------------------------------------------------
        # Untilted, a sphere's axis points straight "up" (ecliptic north).
        # The Sun, planets and Moon have their REAL spin axis from NASA's
        # pole data (data_sources.assign_spin_axes): turn the sphere so its
        # axis points there. That gets both the tilt angle AND its direction
        # right, which is what makes Saturn's rings face the right way, and
        # Earth's seasons fall in the right months.
        # Bodies without pole data (most moons, asteroids) fall back to
        # leaning by their tilt angle toward the simulation's +y direction.
        if body.spin_axis is not None:
            a = body.spin_axis
            target = vector(a[0], a[2], -a[1]).norm()      # simulation -> screen axes
            orient(s, vector(0, 1, 0), target, s.pos)
            self.spin_axes[body.name] = target
        else:
            tilt = math.radians(body.axial_tilt)
            s.rotate(angle=-tilt, axis=vector(1, 0, 0), origin=s.pos)
            self.spin_axes[body.name] = vector(0, math.cos(tilt), -math.sin(tilt))

        self.spheres[body.name] = s
        self.labels[body.name] = label(
            pos=s.pos, text=body.name, xoffset=12, yoffset=12, height=11,
            color=color.white, box=False, opacity=0, line=False,
        )

    def _fit_camera(self):
        """Overview: back off along a downward-slanted line until every orbit fits."""
        farthest = max(np.linalg.norm(p) for p in self.sim.positions) * DISTANCE_SCALE
        # Distance needed so a circle of that radius fits the view:
        # half-width = distance * tan(half the field of view)
        distance = 1.15 * farthest / math.tan(self.scene.fov / 2)
        direction = vector(0, -0.5, -1).norm()      # looking down at an angle
        self.camera.set_home(-direction * distance, look_at=vector(0, 0, 0))
        self.camera.jump_home()

    def _build_controls(self):
        """The sidebar. Everything appended to the caption ends up in it."""
        sc = self.scene
        h = lambda title: sc.append_to_caption(f"<div class='ss-h'>{title}</div>")

        h("Simulation")
        self.pause_button = button(text="Pause", bind=self._toggle_pause)
        sc.append_to_caption("\nTime speed ")
        self.speed_text = wtext(text="")
        sc.append_to_caption("\n")
        # Logarithmic slider: -2..2.5 -> 0.01 .. ~316 days per second
        self.speed_slider = slider(min=-2, max=2.5, value=math.log10(self.days_per_second),
                                   length=SLIDER_LENGTH, bind=self._set_speed)
        self._update_speed_text()

        h("Camera")
        sc.append_to_caption("Follow ")
        self.follow_menu = menu(choices=["(free flight)"] + list(self.spheres),
                                bind=self._choose_follow)
        sc.append_to_caption(" ")
        button(text="Overview", bind=self._go_home)
        sc.append_to_caption("\nFlight speed ")
        self.flight_text = wtext(text="1.0x")
        sc.append_to_caption("\n")
        # -1..1 -> 0.1x .. 10x the automatic flying speed
        slider(min=-1, max=1, value=0, length=SLIDER_LENGTH, bind=self._set_flight_speed)
        sc.append_to_caption("\nCamera glide ")
        self.glide_text = wtext(text=f"{self.camera.glide:.2f} s")
        sc.append_to_caption("\n")
        # How long the camera takes to speed up / coast to a stop
        slider(min=0.05, max=1.5, value=self.camera.glide, length=SLIDER_LENGTH, bind=self._set_glide)

        h("Trails")
        checkbox(text="Show trails", checked=True, bind=self._toggle_trails)
        sc.append_to_caption("\n")
        checkbox(text="Full trail history", checked=False, bind=self._toggle_history)
        sc.append_to_caption("\n<span class='ss-note'>Off: each body keeps its last 2 orbits.</span>\n")
        button(text="Clear trails", bind=lambda _b: self.trails.clear())

        h("Display")
        checkbox(text="Labels", checked=True, bind=self._toggle_labels)
        sc.append_to_caption("   ")
        checkbox(text="Stars", checked=True, bind=self._toggle_stars)
        if self.rings:
            sc.append_to_caption("   ")
            checkbox(text="Saturn's rings", checked=True, bind=lambda cb: self.rings.set_visible(cb.checked))
        for name in self.swarms.labels():
            sc.append_to_caption("\n")
            checkbox(text=f"{name} ({self.swarms.count(name):,} asteroids)", checked=True,
                     bind=lambda cb, n=name: self.swarms.set_visible(n, cb.checked))
        # The real sky: its own opt-in switch; nothing is loaded until it's ticked.
        sc.append_to_caption("\n")
        checkbox(text="&#127756; Real sky (NASA)", checked=False, bind=self._toggle_real_sky)
        sc.append_to_caption("\n")
        self.real_sky_out = wtext(text="<span class='ss-note'>The real Milky Way and ~9,100 naked-eye stars, each where it "
                                       "really is. First time: a 36 MB download from NASA (cached).</span>")
        sc.append_to_caption("\nMilky Way glow ")
        slider(min=0, max=1.5, value=REAL_SKY_GLOW, length=SLIDER_LENGTH - 110, bind=self._set_glow)
        sc.append_to_caption("\n<span id='ss-fullscreen-slot'></span>")

        self._build_experiment_controls()
        self._build_event_controls()
        self._build_physics_lab_controls()
        self._build_mission_controls()

        h("Flying")
        sc.append_to_caption(
            "<kbd>W</kbd>/<kbd>S</kbd> forward/back &nbsp; <kbd>A</kbd>/<kbd>D</kbd> left/right"
            "\n<kbd>E</kbd>/<kbd>Q</kbd> up/down &nbsp; <kbd>Shift</kbd> 5x faster"
            "\n<kbd>Arrows</kbd> turn &nbsp; <kbd>Wheel</kbd> glide forward/back"
            "\n<b>Hold left mouse</b> to steer toward the pointer"
            "\n<kbd>H</kbd> show/hide this panel &nbsp; <kbd>Esc</kbd> close it"
            "\n<span class='ss-note'>Speed adapts by itself: slow near planets, fast in open space. "
            "To watch Earth spin, follow Earth and set time speed below ~1 day/s.</span>"
        )

    def _build_experiment_controls(self):
        """
        The "Experimental simulation" section (physics in experiments.py).
        Everything between the two marker spans is folded into one panel by
        ui_theme.py, which opens and closes when you click the section title.
        """
        sc = self.scene
        sc.append_to_caption("<div class='ss-h ss-exp-h'>&#129514; Experimental simulation</div>"
                             "<span id='ss-exp-start'></span>")
        sc.append_to_caption("<span class='ss-note'>Ask \"what if?\" While an experiment is on, the simulation "
                             "no longer matches NASA's data, and a badge in the corner says so.</span>\n")
        sc.append_to_caption("<b>Classic what-ifs</b>\n")
        self.preset_menu = menu(choices=["Pick one..."] + [p[0] for p in PRESETS], bind=self._choose_preset)
        sc.append_to_caption("\n")
        self.preset_text = wtext(text="")

        sc.append_to_caption("\n<b>Or build your own</b>\nBody ")
        names = [b.name for _, b in self.drawn]          # the Sun comes first
        self.exp_body = names[0]
        self.exp_body_menu = menu(choices=names, bind=self._choose_exp_body)
        sc.append_to_caption("\nMass ")
        self.mass_text = wtext(text="")
        sc.append_to_caption("\n")
        # Logarithmic: -2..3 -> 0.01x .. 1000x the real mass
        self.mass_slider = slider(min=-2, max=3, value=0, length=SLIDER_LENGTH, bind=self._set_exp_mass)
        sc.append_to_caption("\n")
        button(text="Gravity off", bind=lambda _b: self._apply_mass_factor(0.0))
        button(text="Real mass", bind=lambda _b: self._apply_mass_factor(1.0))
        sc.append_to_caption("\nSpeed, relative to what it orbits\n")
        for label, how in (("Stop", "stop"), ("Half", "half"), ("Double", "double"), ("Reverse", "reverse")):
            button(text=label, bind=lambda _b, h=how: self._change_exp_speed(h))
        sc.append_to_caption("\nStrength of gravity, G ")
        self.g_text = wtext(text="x1 (real)")
        sc.append_to_caption("\n")
        # Logarithmic: -1..1 -> 0.1x .. 10x
        self.g_slider = slider(min=-1, max=1, value=0, length=SLIDER_LENGTH, bind=self._set_exp_g)
        sc.append_to_caption("\n")
        button(text="↺ Back to the real Solar System", bind=self._reset_experiment)
        sc.append_to_caption("\n")
        self.exp_status = wtext(text="")
        sc.append_to_caption("<span id='ss-exp-end'></span>")
        self._update_mass_text()

    def _build_event_controls(self):
        """
        The "Real events" section: predict eclipses and the Apophis flyby with
        our own physics and compare with NASA (events.py). Folded like the
        experiments section. LAZY: nothing is computed or downloaded until a
        button is clicked; importing events.py only reads a short list.
        """
        import events
        sc = self.scene
        sc.append_to_caption("<div class='ss-h ss-evt-h'>&#128301; Real events</div>"
                             "<span id='ss-evt-start'></span>")
        sc.append_to_caption("<span class='ss-note'>Can our simulation predict the real sky? <b>Predict</b> runs "
                             "our physics from NASA's " + self.start_date + " positions to the event and compares "
                             "with NASA's answer. <b>Show me</b> jumps the 3D view to the event.</span>\n")
        self.evt_menu = menu(choices=events.titles(), bind=self._choose_event)
        sc.append_to_caption("\n")
        button(text="Predict", bind=self._predict_event)
        button(text="Show me", bind=self._watch_event)
        sc.append_to_caption("\n")
        self.evt_status = wtext(text="")
        sc.append_to_caption("<span id='ss-evt-end'></span>")

    # ------------------------------------------------------- physics lab
    def _build_physics_lab_controls(self):
        """
        The "Physics lab" section (physics_lab.py): A. Einstein's relativity,
        B. integrators, C. chaos. Folded like the others. LAZY: physics_lab.py
        is only imported when one of its buttons is clicked, and the live
        switches (relativity, integrator) cost nothing until they're changed.
        """
        sc = self.scene
        sc.append_to_caption("<div class='ss-h ss-phy-h'>&#129518; Physics lab</div>"
                             "<span id='ss-phy-start'></span>")
        sc.append_to_caption("<span class='ss-note'>Three experiments about the physics itself. Each button runs "
                             "its own behind-the-scenes simulation; the view keeps going meanwhile.</span>\n")

        sc.append_to_caption("<b>A. Einstein's relativity</b>\n")
        checkbox(text="Einstein's correction in the live view", checked=False, bind=self._toggle_relativity)
        sc.append_to_caption("\n")
        button(text="Mercury: Newton vs Einstein", bind=lambda _b: self._run_lab("mercury_relativity", self.phy_out_a))
        button(text="+ other planets (slower)", bind=lambda _b: self._run_lab("mercury_planets", self.phy_out_a))
        sc.append_to_caption("\n")
        self.phy_out_a = wtext(text="")

        sc.append_to_caption("\n<b>B. Integrators</b>\nLive view uses ")
        self.integrator_keys = list(INTEGRATOR_LABELS)
        menu(choices=[INTEGRATOR_LABELS[k] for k in self.integrator_keys], bind=self._choose_integrator)
        sc.append_to_caption("\n<span class='ss-note'>Try Euler and watch the planets spiral out. Switching back "
                             "doesn't repair the orbits: restart, or use Real events &gt; Show me.</span>\n")
        button(text="Race the integrators", bind=lambda _b: self._run_lab("integrator_race", self.phy_out_b))
        sc.append_to_caption("\n")
        self.phy_out_b = wtext(text="")

        sc.append_to_caption("\n<b>C. Chaos: the butterfly test</b>\n")
        button(text="Apophis vs Ceres, 1 metre apart", bind=lambda _b: self._run_lab("butterfly", self.phy_out_c))
        sc.append_to_caption("\n")
        self.phy_out_c = wtext(text="")
        sc.append_to_caption("<span id='ss-phy-end'></span>")

    LAB_LABELS = {
        "mercury_relativity": "Running Sun + Mercury for 10 years, twice...",
        "mercury_planets": "Running all planets for 30 years...",
        "integrator_race": "Racing 6 runs for 1 year, then 4 runs for 300 years...",
        "butterfly": "Running the twins from 2026 to 2036...",
    }

    def _run_lab(self, name, out):
        # physics_lab.py is only ever loaded by the separate process (lazy).
        self._start_process_job(self.LAB_LABELS[name], "physics_lab", name, {}, out)

    def _start_process_job(self, label, module, function, kwargs, out, on_done=None):
        """
        Run module.function(**kwargs) in a SEPARATE PYTHON PROCESS.

        WHY NOT JUST A THREAD? Python lets only one thread run Python code at a
        time (the "GIL", global interpreter lock). The 60-frames-a-second
        drawing loop kept winning, so a thread doing a 17-second calculation
        took 231 s (measured). A separate process has its own Python and its
        own GIL, and the operating system runs it on another CPU core, so the
        view and the calculation stop competing.

        They talk through plain text lines on the process's output:
            PROGRESS 0.42        (now and then)
            RESULT "<table>..."  (at the end, as JSON)
        A thread here just waits for those lines (waiting doesn't hold the GIL).
        """
        code = (f"import json, sys, {module} as m\n"
                f"r = m.{function}(progress=lambda f: print('PROGRESS', f, flush=True), **json.loads(sys.argv[1]))\n"
                "print('RESULT' + json.dumps(r), flush=True)\n")

        def work(job):
            proc = subprocess.Popen(
                [sys.executable, "-c", code, json.dumps(kwargs)], cwd=Path(__file__).parent,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no console window pops up on Windows
            result, log = None, []
            for line in proc.stdout:
                if line.startswith("PROGRESS "):
                    job["progress"] = float(line.split()[1])
                elif line.startswith("RESULT"):
                    result = json.loads(line[len("RESULT"):])
                else:
                    log.append(line.rstrip())     # warnings, or the error if it fails
            proc.wait()
            if result is None:
                raise RuntimeError(log[-1] if log else f"exit code {proc.returncode}")
            return result
        return self._start_job(label, work, out, on_done)

    def _toggle_relativity(self, cb):
        # Experiments (the orange tab) always use plain Newton.
        self.sim.relativity = cb.checked

    def _choose_integrator(self, m):
        self.sim.integrator = INTEGRATORS[self.integrator_keys[m.index]]

    # ------------------------------------------------------- mission planner
    def _build_mission_controls(self):
        """
        The "Mission planner" section: plan a trip to Mars and fly it
        (mission_planner.py, mission_view.py). Folded like the others; nothing
        is loaded or computed until a button is clicked.
        """
        sc = self.scene
        sc.append_to_caption("<div class='ss-h ss-mis-h'>&#128640; Mission planner</div>"
                             "<span id='ss-mis-start'></span>")
        sc.append_to_caption("<span class='ss-note'>Plan a trip to Mars in the 2026 launch window, compare with "
                             "NASA's mission design handbook, then fly it.</span>\n<b>1. Plan</b>\n")
        button(text="Hohmann: the textbook trip",
               bind=lambda _b: self._start_process_job("Computing...", "mission_planner", "hohmann_report", {},
                                                       self.mis_plan_out))
        button(text="Porkchop plot",
               bind=lambda _b: self._start_process_job("Solving 60,000 Lambert problems...", "mission_planner",
                                                       "porkchop", {}, self.mis_plan_out))
        sc.append_to_caption("\n")
        self.mis_plan_out = wtext(text="")
        sc.append_to_caption("\n<b>2. Fly</b>\nTrip ")
        menu(choices=[c[0] for c in MISSION_CHOICES], bind=self._choose_mission)
        sc.append_to_caption("\n")
        button(text="Test flight (behind the scenes)",
               bind=lambda _b: self._start_process_job("Flying it twice, with and without corrections...",
                                                       "mission_planner", "fly", {"choice": self.mission_choice},
                                                       self.mis_out))
        button(text="Launch in 3D", bind=self._launch_mission)
        sc.append_to_caption("\n")
        self.mis_out = wtext(text="")
        sc.append_to_caption("\n<b>3. Gravity assists</b>\n")
        button(text="How a slingshot works",
               bind=lambda _b: self._start_process_job("Computing...", "gravity_assist", "slingshot_report", {},
                                                       self.ga_out))
        sc.append_to_caption("\nReal flyby ")
        self.flyby_key = FLYBY_CHOICES[0][1]
        menu(choices=[c[0] for c in FLYBY_CHOICES], bind=self._choose_flyby)
        sc.append_to_caption("\n")
        button(text="Check against NASA",
               bind=lambda _b: self._start_process_job("Flying it with and without the planet's pull...",
                                                       "gravity_assist", "check_flyby", {"key": self.flyby_key},
                                                       self.ga_out))
        button(text="Replay in 3D", bind=self._replay_flyby)
        sc.append_to_caption("\n")
        self.ga_out = wtext(text="")
        sc.append_to_caption("<span id='ss-mis-end'></span>")

    def _choose_flyby(self, m):
        self.flyby_key = FLYBY_CHOICES[m.index][1]

    def _replay_flyby(self, _b):
        if self.rebuild is None:
            self.ga_out.text = "<span class='ss-note'>Replay in 3D needs main.py's rebuild function.</span>"
            return
        if self._job and not self._job["done"]:
            self.ga_out.text = "<span class='ss-note'>Another calculation is still running; try again when it's done.</span>"
            return
        import mission_view                       # lazy: loaded on first use only
        self.mission = mission_view.FlybyReplay(self, self.flyby_key)
        self.mission.start()

    def _choose_mission(self, m):
        self.mission_choice = MISSION_CHOICES[m.index][1]

    def _launch_mission(self, _b):
        if self.rebuild is None:
            self.mis_out.text = "<span class='ss-note'>Launch in 3D needs main.py's rebuild function.</span>"
            return
        if self._job and not self._job["done"]:
            self.mis_out.text = "<span class='ss-note'>Another calculation is still running; try again when it's done.</span>"
            return
        import mission_view                       # lazy: loaded on the first launch only
        self.mission = mission_view.Mission(self, self.mission_choice)
        self.mission.start()

    # ------------------------------------------------------- real events
    def _choose_event(self, m):
        self.evt_index = m.index

    def _start_job(self, label, work, out=None, on_done=None):
        """
        Run `work(job)` on a BACKGROUND THREAD so the 3D view keeps moving
        while a prediction runs (up to ~20 s). The thread only writes plain
        values into `job`; run() copies them to the screen, because VPython's
        messages to the browser must only be sent from the main loop.
        out: the wtext that shows progress and the result (default: the Real
        events section's).
        on_done: optional function(result) run on the MAIN thread when the
        job has finished; what it returns is shown in `out`.
        Returns True if the job started, False if another one was still running.
        """
        out = out or self.evt_status
        if self._job and not self._job["done"]:
            out.text = "<span class='ss-note'>Another calculation is still running; try again when it's done.</span>"
            return False   # one at a time (they share NASA's download cache and the CPU)
        job = {"label": label, "progress": 0.0, "result": None, "error": None, "done": False,
               "out": out, "shown": None, "on_done": on_done}

        def runner():
            try:
                job["result"] = work(job)
            except Exception as exc:          # show the problem in the sidebar, don't crash
                job["error"] = f"{type(exc).__name__}: {exc}"
            job["done"] = True

        self._job = job
        threading.Thread(target=runner, daemon=True).start()
        return True

    def _predict_event(self, _b):
        import events
        event = events.EVENTS[self.evt_index]

        # Same physics as the live view: Einstein's correction if it's switched on.
        self._start_process_job(f"Predicting: {event['title']}...", "events", "predict_html",
                                {"key": event["key"], "start_date": self.start_date,
                                 "relativity": self.sim.relativity}, self.evt_status)

    def _watch_event(self, _b):
        import events
        if self.rebuild is None:
            self.evt_status.text = "<span class='ss-note'>Show me needs main.py's rebuild function.</span>"
            return
        event = events.EVENTS[self.evt_index]
        load_date, t_load, t_play = events.watch_plan(event, self.start_date)

        def work(job):
            # NASA's positions for EVERY body on that day (downloaded the first
            # time, then cached). Applied by run(), on the main thread.
            self._pending_travel = (event, self.rebuild(load_date), t_load, t_play)
            return None
        self._start_job(f"Loading NASA's positions for {load_date} (first time: ~1 min)...", work)

    def _travel(self, event, bodies, t_load, t_play):
        """
        TIME TRAVEL to just before the event (main thread only).
        1. Put every body where NASA says it was at midnight that day.
        2. Use 1-minute steps (events.FINE_STEP), so the asteroid or the
           Moon moves smoothly instead of jumping 25 minutes per step.
        3. Fast-forward to 3 hours before the event and play in slow motion.
        """
        import events
        self.mission = None                  # a time jump ends a mission
        self.load_bodies(bodies, t_load)
        self.sim.set_dt(events.FINE_STEP)
        self.sim.step(max(0, int((t_play - self.sim.time) // self.sim.dt)))
        t_event = events.seconds_between(self.start_date, event["time"])
        self._fine_until = t_event + events.WATCH_LEAD
        self.watching = (event, t_event)
        self.set_speed(events.WATCH_DAYS_PER_SECOND)
        self.follow("Earth")
        self._redraw(0, force=True)

    # ------------------------------------------------ shared helpers (events, missions)
    def load_bodies(self, bodies, t):
        """
        TIME TRAVEL: put every body where `bodies` says (NASA's positions for
        another date) and set the clock to t. A spacecraft from an earlier
        mission isn't in NASA's list, so it is parked (hidden) until needed.
        """
        if self.lab.active:
            self._reset_experiment(None)     # a time jump ends any experiment
        if CRAFT_NAME in self.sim.names and all(b.name != CRAFT_NAME for b in bodies):
            parked = Body(name=CRAFT_NAME, mass=0.0, position=bodies[0].position + 1e13,
                          velocity=bodies[0].velocity.copy(), is_test_particle=True)
            bodies = list(bodies) + [parked]
            self.sim.load_state(bodies, t)
            self.sim.alive[self.sim.index(CRAFT_NAME)] = False
        else:
            self.sim.load_state(bodies, t)
        self.sim.set_dt(self._normal_dt)
        self._fine_until = None
        self.watching = None
        self.time_debt = 0.0
        self.trails.clear()
        self._redraw(0, force=True)

    def place_craft(self, craft, label="Spacecraft"):
        """Add the spacecraft to the live simulation (or re-use the one from an earlier mission).
        label: the name shown next to it (e.g. "Juno" in a flyby replay)."""
        sim = self.sim
        if CRAFT_NAME in sim.names:
            i = sim.index(CRAFT_NAME)
            sim.positions[i], sim.velocities[i] = craft.position, craft.velocity
            sim.alive[i] = True
        else:
            sim.add_body(craft)                    # repacks the arrays (simulation.py)
            self.lab = ExperimentLab(sim)          # its arrays must match the new body count
            body = sim.bodies[-1]
            self._create_sphere(body)
            self.drawn.append((len(sim.bodies) - 1, body))
            self.bodies_by_name[body.name] = body
            self.trails.add(body.name, body.color, 400 * DAY)
            self.follow_menu.choices = ["(free flight)"] + list(self.spheres)
        self._hidden.discard(CRAFT_NAME)
        if self.labels[CRAFT_NAME].text != label:
            self.labels[CRAFT_NAME].text = label
        self._redraw(0, force=True)

    def set_speed(self, days_per_second):
        self.days_per_second = days_per_second
        self.speed_slider.value = math.log10(days_per_second)
        self._update_speed_text()
        self.time_debt = 0.0
        if self.paused:
            self._toggle_pause(self.pause_button)

    def follow(self, name):
        if name in self.spheres:
            self.follow_menu.index = 1 + list(self.spheres).index(name)
            self.camera.follow(self.spheres[name])
            self.following = name

    def show_report(self, text):
        self.mis_out.text = text

    def show_ga(self, text):
        self.ga_out.text = text

    def _update_events(self):
        """Each frame: show a job's progress/result, apply a time travel, end a watch."""
        job = self._job
        if job and job["done"] and not job["error"] and job["on_done"]:
            callback, job["on_done"] = job["on_done"], None
            job["result"] = callback(job["result"])     # may start the next job (a mission's next step)
            if self._job is not job:
                job = None
        if job and job["error"]:
            self.hold = False                           # never leave the clock stopped after a failure
        if job:
            if job["error"]:
                status = f"<span class='ss-note'>&#9888; {job['error']}</span>"
            elif job["done"]:
                status = job["result"] or "<span class='ss-note'>Arrived: watch the badge top-left.</span>"
            else:
                status = f"<span class='ss-note'>{job['label']} {100 * job['progress']:.0f}%</span>"
            if status != job["shown"]:
                job["out"].text = status
                job["shown"] = status
        if self._pending_travel is not None:
            travel, self._pending_travel = self._pending_travel, None
            self._travel(*travel)
        # Back to normal time steps after the event, or as soon as the speed
        # goes up (1-minute steps at 10 days/s would be 14,400 steps a second).
        if self._fine_until is not None and (self.sim.time > self._fine_until or self.days_per_second > 0.2):
            self.sim.set_dt(self._normal_dt)
            self._fine_until = None
            self.watching = None

    # ------------------------------------------------------- experiments
    def _choose_preset(self, m):
        if m.index == 0:
            return
        k = m.index - 1
        label, note, _ = PRESETS[k]
        self.trails.clear()                       # positions jump back to the real state
        ok = self.lab.apply_preset(k)
        self.preset_text.text = (f"<span class='ss-note'>{note}</span>" if ok else
                                 "<span class='ss-note'>That body isn't in this simulation (see main.py SETTINGS).</span>")
        self.g_slider.value = math.log10(self.lab.g_scale)
        self.g_text.text = f"x{self.lab.g_scale:g}"
        self._update_mass_text()
        self._redraw(0, force=True)

    def _choose_exp_body(self, m):
        self.exp_body = m.selected
        self._update_mass_text()

    def _set_exp_mass(self, s):
        self._apply_mass_factor(10 ** s.value, from_slider=True)

    def _apply_mass_factor(self, factor, from_slider=False):
        self.lab.set_mass_factor(self.exp_body, factor)
        self._update_mass_text(move_slider=not from_slider)

    def _update_mass_text(self, move_slider=True):
        factor = self.lab.mass_factor.get(self.exp_body, 1.0)
        i = self.sim.index(self.exp_body)
        if self.lab.is_test[i]:
            self.mass_text.text = "<span class='ss-note'>(massless test particle: its pull is ignored)</span>"
        elif factor == 0:
            self.mass_text.text = "gravity OFF"
        else:
            self.mass_text.text = f"x{factor:.3g}" + (" (real)" if factor == 1 else "")
        if move_slider:
            self.mass_slider.value = math.log10(factor) if factor > 0 else -2

    def _change_exp_speed(self, how):
        self.lab.change_speed(self.exp_body, how)

    def _set_exp_g(self, s):
        self.lab.set_g_scale(10 ** s.value)
        self.g_text.text = f"x{self.lab.g_scale:.3g}" + (" (real)" if self.lab.g_scale == 1 else "")

    def _reset_experiment(self, _b):
        self.lab.reset()
        self.trails.clear()
        self.preset_menu.index = 0
        self.preset_text.text = ""
        self.g_slider.value = 0
        self.g_text.text = "x1 (real)"
        self._update_mass_text()
        self._redraw(0, force=True)

    # ------------------------------------------------------------ controls
    def _toggle_pause(self, b):
        self.paused = not self.paused
        b.text = "Play" if self.paused else "Pause"

    def _choose_follow(self, m):
        if m.index == 0:
            self.camera.stop_following()  # stay where you are, stop riding along
            self.following = None
        else:
            self.camera.follow(self.spheres[m.selected])
            self.following = m.selected

    def _go_home(self, _btn):
        self.follow_menu.index = 0
        self.following = None
        self.camera.go_home()

    def _set_flight_speed(self, s):
        self.camera.speed_factor = 10 ** s.value
        self.flight_text.text = f"{self.camera.speed_factor:.1f}x"

    def _set_glide(self, s):
        self.camera.glide = s.value
        self.glide_text.text = f"{s.value:.2f} s"

    def _set_speed(self, s):
        self.days_per_second = 10 ** s.value
        self._update_speed_text()

    def _update_speed_text(self):
        self.speed_text.text = f"{self.days_per_second:.2f} days / second"

    def _toggle_trails(self, cb):
        self.trails.set_visible(cb.checked)

    def _toggle_history(self, cb):
        self.trails.set_full_history(cb.checked, self.sim.time)

    def _toggle_labels(self, cb):
        self.labels_on = cb.checked
        for name, lab in self.labels.items():
            lab.visible = cb.checked and self.sim.alive[self.sim.index(name)]

    def _toggle_stars(self, cb):
        self._stars_wanted = cb.checked
        self._show_sky()

    def _show_sky(self):
        """
        "Stars" switches the background on/off; "Real sky" chooses which one.
        The simple dots (starfield.py) stay hidden while the real sky is shown.
        """
        real = self._stars_wanted and self._real_sky_wanted and self.real_sky is not None
        if self.real_sky:
            self.real_sky.visible = real
        if self.stars:
            self.stars.visible = self._stars_wanted and not real

    def _toggle_real_sky(self, cb):
        self._real_sky_wanted = cb.checked
        if self._real_sky_loading and self._job and self._job["done"]:
            self._real_sky_loading = False        # the last attempt failed (e.g. offline): allow a retry
        if cb.checked and self.real_sky is None and not self._real_sky_loading:
            # Download/convert in a separate process (the view keeps running),
            # then build it here on the main thread (VPython objects must be).
            self._real_sky_loading = self._start_process_job(
                "Preparing the real sky (the first time this downloads 36 MB from NASA)...",
                "realsky", "prepare", {}, self.real_sky_out, on_done=self._real_sky_ready)
        self._show_sky()

    def _real_sky_ready(self, info):
        import realsky
        self._real_sky_loading = False
        self.real_sky = realsky.RealSky(to_scene_axes)
        self.real_sky.set_glow(self._glow)
        self.real_sky.visible = False
        self._show_sky()
        return (f"<span class='ss-note'>&#10003; {self.real_sky.count:,} real stars and NASA's Milky Way. "
                "Credit: NASA/Goddard SVS (Deep Star Maps 2020), ESA/Gaia/DPAC; Yale Bright Star Catalogue.</span>")

    def _set_glow(self, s):
        self._glow = s.value
        if self.real_sky:
            self.real_sky.set_glow(s.value)

    # ------------------------------------------------------------ drawing
    def _craft_scene_position(self, i):
        """
        Where to DRAW the spacecraft. Planets are drawn ~150x too big, so a
        craft 25,000 km from Mars would be drawn INSIDE the Mars sphere. Near
        each planet the craft is pushed out the same way moons are (see
        _scene_position below), but only by the EXTRA amount that mapping
        adds over the true distance. Far from all planets the extra is zero,
        so the craft smoothly returns to its true, to-scale position.
        """
        pos = self.sim.positions[i]
        drawn = to_scene(pos)
        for name in self._planet_names:
            j = self.sim.index(name)
            rel = pos - self.sim.positions[j]
            d = np.linalg.norm(rel)
            planet = self.bodies_by_name[name]
            if d == 0:
                continue
            q = d / planet.radius
            q_drawn = q if q <= MOON_ZONE else MOON_ZONE * (q / MOON_ZONE) ** MOON_GAMMA
            extra = q_drawn * self.spheres[name].radius - d * DISTANCE_SCALE
            if extra > 0:
                drawn += to_scene(rel).norm() * extra
        return drawn

    def _scene_position(self, i, body, positions_by_name):
        """
        Where to DRAW a body. Moons need special care.

        Planets are drawn ~150x too big (sqrt sizes) but distances between
        planets are true to scale, so a moon at its real distance would sit
        INSIDE its enlarged planet. So distances around a planet are measured
        in that planet's radii (q = distance / planet radius) and drawn in
        its DRAWN radii:
          - out to MOON_ZONE (3 radii) exactly as is. That's where rings
            live, so rings and the planet keep their true proportions;
          - beyond that, compressed with a power law,
                q' = 3 * (q / 3)^0.25
            the same idea as the square-root sizes: the ORDER of the moons is
            kept, they never land inside the planet or its rings, and far
            moons (Iapetus at 61 Saturn radii) don't fly off the screen.
        Examples: our Moon (60 Earth radii) -> 6.4; Io (6 Jupiter radii) -> 3.6;
        Titan (21 Saturn radii) -> 4.9.
        """
        if body.name == CRAFT_NAME:
            return self._craft_scene_position(i)
        pos = self.sim.positions[i]
        parent_alive = body.parent in positions_by_name and self.sim.alive[self.sim.index(body.parent)]
        if body.parent and parent_alive:      # (in an experiment the planet may have been destroyed)
            parent = self.bodies_by_name[body.parent]
            parent_pos = positions_by_name[body.parent]
            rel = pos - parent_pos
            q = np.linalg.norm(rel) / parent.radius
            if q == 0:
                return to_scene(parent_pos)
            q_drawn = q if q <= MOON_ZONE else MOON_ZONE * (q / MOON_ZONE) ** MOON_GAMMA
            direction = to_scene(rel).norm()
            return to_scene(parent_pos) + direction * q_drawn * self.spheres[body.parent].radius
        return to_scene(pos)

    def _redraw(self, seconds_advanced, force=False):
        """
        Move (and spin) the spheres to match the simulation.

        SEND ONLY WHAT YOU COULD SEE (measured: ~336 messages per frame before).
        Every change costs a message to the browser, and VPython copies its
        whole message list each time the browser collects it, so needless
        messages cost time on BOTH sides. Two rules:
          - A sphere is only moved when the move would be visible: at least
            POSITION_TOLERANCE x its distance from the camera, about a third of
            a pixel. Distant planets crawl, so most frames they're skipped.
          - Only TEXTURED bodies (Earth) are spun on screen. A plain-coloured
            sphere looks exactly the same however far it has turned, so
            rotating it was 2 messages per body per frame for nothing visible.
        force=True moves everything (used after presets and resets).
        """
        positions_by_name = {b.name: self.sim.positions[i] for i, b in self.drawn}
        cam = self.camera.pos
        for i, body in self.drawn:
            s = self.spheres[body.name]
            # Destroyed in an experiment (collision)? Hide it; show it again after a reset.
            alive = self.sim.alive[i]
            if alive == (body.name in self._hidden):
                s.visible = alive
                self.labels[body.name].visible = alive and self.labels_on
                (self._hidden.discard if alive else self._hidden.add)(body.name)
            if not alive:
                continue
            new_pos = self._scene_position(i, body, positions_by_name)
            if force or mag(new_pos - s.pos) > POSITION_TOLERANCE * mag(new_pos - cam):
                s.pos = new_pos
                self.labels[body.name].pos = new_pos
                if self.sun_light is not None and body.radius > 1e8:
                    self.sun_light.pos = new_pos

            # ROTATION (textured bodies only, see above): turn by
            # (time passed / spin period) of a full circle. rotate() uses the
            # right-hand rule, so a positive angle is a counter-clockwise spin
            # seen from the north, which is how Earth spins (the Sun rises in
            # the east).
            if body.texture and body.rotation_period and seconds_advanced > 0:
                angle = 2 * math.pi * seconds_advanced / body.rotation_period
                s.rotate(angle=angle, axis=self.spin_axes[body.name], origin=s.pos)
        if self.rings:
            self.rings.update()
        if CRAFT_NAME in self.spheres and CRAFT_NAME not in self._hidden:
            self._aim_dish(self.spheres[CRAFT_NAME])

    def _update_hud(self):
        now = self.start + timedelta(seconds=self.sim.time)
        state = "&#10074;&#10074; Paused" if self.paused else f"&#9654; {self.days_per_second:.2f} days/s"
        follow = f" &nbsp;·&nbsp; following <b>{self.following}</b>" if self.following else ""
        if self.sim.relativity:
            follow += " &nbsp;·&nbsp; + Einstein"
        if self.sim.integrator is not INTEGRATORS["verlet"]:
            name = next(k for k, f in INTEGRATORS.items() if f is self.sim.integrator)
            follow += f" &nbsp;·&nbsp; integrator: {INTEGRATOR_LABELS[name].split(' (')[0]}"
        text = (f"<div class='ss-date'>{now:%Y-%m-%d %H:%M}</div>"
                f"<div class='ss-info'>{state}{follow}</div>"
                f"<div class='ss-hint'>H or &#9776; for controls &nbsp;·&nbsp; W/A/S/D fly &nbsp;·&nbsp; "
                f"hold left mouse to steer</div>")
        status = ""
        if self.lab.active:
            last = f"<br>{self.lab.events[-1]}" if self.lab.events else ""
            text += (f"<div class='ss-exp-badge'>&#129514; EXPERIMENT, not real data: {self.lab.describe()}"
                     f" &nbsp;·&nbsp; day {self.lab.days():.0f}{last}</div>")
        if self.watching:
            import events
            event, t_event = self.watching
            line = events.live_readout(event, self.sim.names, self.sim.positions, self.sim.velocities,
                                       t_event - self.sim.time)
            text += f"<div class='ss-evt-badge'>&#128301; {event['title']}<br>{line}</div>"
        if self.mission:
            text += f"<div class='ss-mis-badge'>{self.mission.status()}</div>"
            events = "".join(f"<br>&bull; {e}" for e in self.lab.events[-5:])
            status = f"<span class='ss-note'><b>Active:</b> {self.lab.describe()}{events}</span>"
        if text != self.hud.text:
            self.hud.text = text
        if status != self._last_status:
            self.exp_status.text = status
            self._last_status = status

    # --------------------------------------------------------------- loop
    def run(self):
        """
        Animate forever (close the browser tab / Ctrl+C to stop).

        REAL ELAPSED TIME
        The loop aims for MAX_FPS frames a second, but a heavy frame (lots of
        physics steps, a busy computer) can take longer. So the clocks use the
        MEASURED time since the last frame (real_dt), not a fixed 1/60 s.
        Otherwise a slow computer would also run the simulation slower.
        This is the classic "variable time step" game loop.
        (Tried and rejected: making Python wait for the browser to finish
        each frame. On a computer where Python and the browser compete for
        the same CPU, every frame then waited for a round trip, and the
        controls got slower, not faster.)

        WAITING WITHOUT WORKING
        VPython's rate(60) waits for the next frame by sleeping in steps of
        1/60 s and then BUSY-WAITING the rest: asking the clock "is it time
        yet?" millions of times a second (60 million times in 45 s, measured).
        That kept one CPU core ~90% busy even when there was nothing to do.
        In our (non-notebook) mode rate() does nothing else, so we wait with
        a real sleep instead: since Python 3.11 time.sleep on Windows is
        accurate to about a millisecond, and a sleeping program uses no CPU.
        """
        frame = 1.0 / MAX_FPS
        last = next_frame = time.perf_counter()
        while True:
            wait = next_frame - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            # Plan the next frame; after a slow frame, don't try to catch up.
            next_frame = max(next_frame + frame, time.perf_counter())
            now = time.perf_counter()
            real_dt = min(now - last, 0.25)   # cap: after a hiccup, don't leap ahead
            last = now
            if not self.paused and not self.hold:   # hold: mission control is computing a burn
                # How much simulated time this frame should cover...
                self.time_debt += self.days_per_second * DAY * real_dt
                # ...in whole physics steps. Any leftover carries to the next
                # frame, so even very slow speeds (less than one step per frame)
                # run at the correct average rate.
                dt = self.sim.dt   # read every frame: "Show me" switches to 1-minute steps
                n_steps = int(self.time_debt // dt)
                self.time_debt -= n_steps * dt
                if n_steps:
                    if self.lab.active:   # experiments use adaptive steps + collisions
                        self.lab.advance(n_steps * dt)
                    else:
                        self.sim.step(n_steps)
                    self._redraw(n_steps * dt)
                    self.trails.update(self.sim.time)
            if self._frame >= LAZY_AFTER_FRAMES:   # belt dots are created lazily too
                self.swarms.update(self.camera.pos)   # sends only dots that visibly changed
            # The camera keeps working while paused, so you can fly around a
            # frozen Solar System. Its clock is REAL time, not simulated time.
            self.camera.update(real_dt, self.spheres.values())
            self._frame += 1
            if self.stars is None and self._frame >= LAZY_AFTER_FRAMES:   # lazy loading (see __init__)
                self.stars = StarField()
                self._show_sky()
            if self.stars and self.stars.visible:
                self.stars.follow(self.camera.pos, self.camera.look_distance)
            if self.real_sky:
                self.real_sky.follow(self.camera.pos, self.camera.look_distance)
            self.trails.update_widths(self.camera.pos)
            if "Sun" in self.spheres:
                self.swarms.update_size(self.camera.pos, self.spheres["Sun"].pos)
            self._update_events()
            if self.mission:
                self.mission.update()
            self._update_hud()
