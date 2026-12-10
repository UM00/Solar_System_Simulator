"""
web_view.py - the NEW 3D view: Python does the physics, the BROWSER does
all the drawing with Three.js (the files in the web/ folder).

    python main.py --viewer web

WHY A SECOND VIEW?
------------------
The VPython view (visualize.py) works by Python describing every object
("sphere at x, colour y") and sending a message for EVERY change. VPython
copies its whole message list each time (measured: ~6 s of CPU in 45 s),
and its look is limited to plain shapes.

Here the work is split the way games and planetariums do it:

    Python (this file)                         Browser (web/app.js)
    ------------------                         --------------------
    steps the physics          -- positions -->  draws everything with
    (the SAME Simulation)         ~2.6 KB a        Three.js on the
                                  frame            graphics card (GPU)
    changes speed / pauses     <-- commands ---  buttons, sliders, keys

Python sends only NUMBERS: where each body is right now. Everything about
the LOOK (spheres, light, trails, labels, camera) lives in the browser.
So the physics never waits for drawing, and the drawing can be as fancy
as the graphics card allows.

HOW THE TWO TALK: A WEBSOCKET
-----------------------------
A normal web page asks the server for something and gets one answer. A
WebSocket is a phone line that stays OPEN: either side can talk at any
time. On connecting, the browser gets one "init" message describing the
bodies (JSON text). After that, every frame it gets one BINARY message: a
plain list of 64-bit numbers (header, then x,y,z of every body), which the
browser reads straight into a Float64Array with no text parsing at all.

THREADS: WHO DOES WHAT
----------------------
- The PHYSICS THREAD runs the same loop as the VPython view: sleep until
  the next frame (a real sleep, no CPU used), turn real time into
  simulated time, step the simulation, publish the new positions.
- The SERVER THREAD (aiohttp, an "asyncio" event loop) serves the files
  and talks to the browsers.
Only the physics thread touches the Simulation. Commands from the browser
are put in a queue and the physics thread applies them between frames, so
the simulation never changes in the middle of a step.

DROPPING FRAMES INSTEAD OF QUEUEING THEM
----------------------------------------
If a browser is slow (a busy laptop), sending it every frame would build an
ever-growing queue and the picture would fall further and further behind.
So each browser gets only the LATEST frame: a new frame replaces an unsent
one. A slow browser skips frames but never lags.

THE SIDEBAR PANELS (EXPERIMENTS, EVENTS, PHYSICS LAB, MISSIONS)
-----------------------------------------------------------------
They use the SAME physics modules as the classic view (experiments.py,
events.py, physics_lab.py, mission_planner.py, mission_view.py). This class
offers the same handful of methods the missions call on visualize.py
(load_bodies, place_craft, set_speed, follow, _start_job, ...), so
mission_view.py runs unchanged in either view ("duck typing": anything with
the right methods will do). Where the classic view writes into a text box,
this one sends {"type": "out", "id": ..., "html": ...} to the page.

THREE.JS IS DOWNLOADED ONCE
---------------------------
Three.js (the 3D library, ~700 KB) is fetched from the jsDelivr CDN the
first time and kept in web/vendor/ (ignored by git, like the real sky).
After that the view works offline. The version is pinned (THREE_VERSION),
so an update to Three.js can never change the app by surprise.
"""

import asyncio
import html
import json
import math
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np

import nasa_api
from body import Body
from data_sources import DAY
from exoplanets import star_map, system_names
from experiments import PRESETS, SPEED_CHANGES, ExperimentLab
from integrator import INTEGRATOR_LABELS, INTEGRATORS
from menus import FLYBY_CHOICES, LAB_LABELS, MISSION_CHOICES
from physics import G, orbital_period
from scene_scale import (DISTANCE_SCALE, RING_ICE_COLOR, SATURN_EQUATORIAL_RADIUS_KM, SATURN_RINGS, ScenePlacer,
                         display_radius, star_map_distance, to_screen_axes)

WEB_DIR = Path(__file__).resolve().parent / "web"
VENDOR_DIR = WEB_DIR / "vendor"
THREE_VERSION = "0.170.0"
CDN = f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}"
VENDOR_FILES = {                  # saved as web/vendor/<name>: what the page imports
    "three.module.min.js": f"{CDN}/build/three.module.min.js",
}

# Planet maps from Solar System Scope (CC BY 4.0, credit shown in the page), based on NASA
# mission images. Fetched one by one the first time the browser asks for them (see
# _texture), then kept in data/textures/ (6.1 MB if all are used; ignored by git).
TEXTURE_URL = "https://www.solarsystemscope.com/textures/download/"
TEXTURE_DIR = Path(__file__).resolve().parent / "data" / "textures"
TEXTURES = {
    "Sun": {"map": "2k_sun.jpg"},
    "Mercury": {"map": "2k_mercury.jpg"},
    "Venus": {"map": "2k_venus_atmosphere.jpg"},     # the clouds: Venus's surface is never visible
    "Earth": {"map": "2k_earth_daymap.jpg", "night": "2k_earth_nightmap.jpg", "clouds": "2k_earth_clouds.jpg"},
    "Moon": {"map": "2k_moon.jpg"},
    "Mars": {"map": "2k_mars.jpg"},
    "Jupiter": {"map": "2k_jupiter.jpg"},
    "Saturn": {"map": "2k_saturn.jpg"},
    "Uranus": {"map": "2k_uranus.jpg"},
    "Neptune": {"map": "2k_neptune.jpg"},
}
TEXTURE_FILES = {f for maps in TEXTURES.values() for f in maps.values()}

MAX_FPS = 60                     # physics frames (and position messages) per second, at most
SWARM_RATE = 20                  # asteroid positions sent at most this many times a second
PORT = 8765                      # the address is http://127.0.0.1:8765 (another free port if taken)
TRAIL_FALLBACK_PERIOD = 365.25 * DAY
FRAME_HEADER = 6                 # numbers before the positions: time, days/s, paused, body count, asteroid count,
                                 # and which set of bodies (generation: +1 at each switch of star system)
LIGHT_RATE = 10                  # the live light curve's new points are sent this many times a second
CROSSING_SECONDS = 8             # "Show the next crossing" plays the crossing in this many real seconds
BADGE_RATE = 10                  # HUD badges (experiment, event, mission) refreshed at most this often a second
CRAFT_NAME = "Spacecraft"        # the body the Mission planner adds (mission_view.CRAFT)
CRAFT_TRAIL = 400 * DAY          # its trail shows the last 400 days (a whole trip to Mars)
BUSY = "<span class='ss-note'>Another calculation is still running; try again when it's done.</span>"


def ensure_three(progress=print):
    """Download Three.js into web/vendor/ the first time (see the top). Returns True if it's there."""
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in VENDOR_FILES.items():
        target = VENDOR_DIR / name
        if target.exists() and target.stat().st_size > 0:
            continue
        progress(f"  Downloading Three.js {THREE_VERSION} (once, ~700 KB): {name}")
        with urllib.request.urlopen(url, timeout=60) as reply:
            nasa_api.save_text_safely(target, reply.read().decode("utf-8"))
    return True


def _download_texture(name, path):
    """Fetch one planet map into data/textures/ (written under a temporary name, then swapped in)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading planet map {name} (once)...")
    with urllib.request.urlopen(TEXTURE_URL + name, timeout=60) as reply:
        data = reply.read()
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(data)
    nasa_api.replace_file(temp, path)


def sidereal_angle(when):
    """
    Greenwich Mean Sidereal Time as an angle (radians): how far Earth has
    turned, i.e. the angle from the spring-equinox direction (our x axis) to
    the Greenwich meridian, measured eastward around Earth's axis. The
    standard formula (Meeus, Astronomical Algorithms, ch. 12):
        GMST = 280.46061837 deg + 360.98564736629 deg x (days since 2000-01-01 12:00 UT)
    360.9856 deg a day, not 360: in one day Earth also moves ~1 deg along its
    orbit, so it turns 360.9856 deg relative to the stars for every 360 deg
    relative to the Sun (a SIDEREAL day is 23 h 56 min 4 s).
    """
    days = (when - datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    return math.radians((280.46061837 + 360.98564736629 * days) % 360.0)


def spin_reference(axis):
    """
    The direction a body's "longitude 0" is measured from: the scene's x axis
    (the spring equinox) flattened onto the body's equator. For Earth that is
    exactly the equinox direction, the zero point of sidereal time.
    """
    axis = np.asarray(axis, dtype=float)
    for guess in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])):
        e = guess - guess.dot(axis) * axis
        if np.linalg.norm(e) > 1e-6:
            return e / np.linalg.norm(e)


def ring_bands(saturn):
    """Saturn's rings (scene_scale.SATURN_RINGS, NASA data) in DRAWN units, for the browser."""
    # One drawn "Saturn equatorial radius": the rings fit the enlarged planet as the real ones fit the real one.
    r_eq = display_radius(saturn) * SATURN_EQUATORIAL_RADIUS_KM / (saturn.radius / 1000.0)
    return [{"name": name, "inner": inner * r_eq, "outer": outer * r_eq,
             "opacity": 1 - math.exp(-tau),                       # optical depth -> how solid (rings.py)
             "color": [min(c * (0.45 + albedo), 1.0) for c in RING_ICE_COLOR]}
            for name, inner, outer, tau, albedo in SATURN_RINGS]


def real_sky_payload():
    """
    The 9,096 catalogue stars ready to draw (after realsky.prepare()): screen
    directions, colours and sizes worked out with realsky's own rules (star
    colour from temperature, size from brightness), plus the picture's URL.
    """
    import realsky
    stars = json.loads(realsky.STARS_FILE.read_text(encoding="utf-8"))
    directions = to_screen_axes(realsky.star_directions(stars))
    colors, sizes = [], []
    for s in stars:
        size, brightness = realsky.star_look(s[2])
        colors.extend(round(c * brightness, 3) for c in realsky.star_color(s[3]))
        sizes.append(round(size, 6))          # width in radians of sky (realsky draws boxes this wide)
    return {"count": len(stars), "directions": np.round(directions, 5).ravel().tolist(),
            "colors": colors, "sizes": sizes, "picture": "/sky/milkyway.jpg"}


def run_process(module, function, kwargs, on_progress):
    """
    Run module.function(progress=..., **kwargs) in a SEPARATE PYTHON PROCESS
    and return its result (the same recipe as visualize._start_process_job).

    WHY A PROCESS? Python lets only one thread run Python code at a time (the
    "GIL"), so a long calculation in a thread would fight the physics loop for
    it. A separate process has its own Python, on another CPU core.
    It reports through text lines:  PROGRESS 0.42  and finally  RESULT <json>.
    Waiting for those lines doesn't hold the GIL.
    """
    code = (f"import json, sys, {module} as m\n"
            f"r = m.{function}(progress=lambda f: print('PROGRESS', f, flush=True), **json.loads(sys.argv[1]))\n"
            "print('RESULT' + json.dumps(r), flush=True)\n")
    proc = subprocess.Popen(
        [sys.executable, "-c", code, json.dumps(kwargs)], cwd=Path(__file__).parent,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no console window pops up on Windows
    result, log = None, []
    for line in proc.stdout:
        if line.startswith("PROGRESS "):
            on_progress(float(line.split()[1]))
        elif line.startswith("RESULT"):
            result = json.loads(line[len("RESULT"):])
        else:
            log.append(line.rstrip())     # warnings, or the error if it fails
    proc.wait()
    if result is None:
        raise RuntimeError(log[-1] if log else f"exit code {proc.returncode}")
    return result


def _free_port(preferred):
    """The preferred port if nothing else is using it, otherwise any free one."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("no free port")


class WebView:
    def __init__(self, sim, start_date, days_per_second=1.0, rebuild=None):
        """Same arguments as visualize.SolarSystemView, so main.py can use either."""
        self.sim = sim
        self.start_date = start_date
        self.start = datetime.fromisoformat(start_date)   # mission_view.py reads this
        self.rebuild = rebuild          # main.py's function: NASA's bodies for another date (time travel)
        self.days_per_second = days_per_second
        self.paused = False
        self.time_debt = 0.0
        self.commands = queue.Queue()   # browser -> physics thread (see the top)

        # Which planetary system is showing: None = our Solar System (home_sim),
        # or another star's, from the "Other star systems" panel (exoplanets.py).
        self.home_sim = sim
        self.system = None              # exoplanets info dict while another star is shown
        self.guides = []                # faint rings of our own planets' orbits, for comparison
        # THE STAR MAP: every system's place in the 3D view (screen units), the Sun at
        # 0,0,0. Real directions, shortened distances (scene_scale.star_map_distance).
        # The page draws the systems you are NOT in as distant glowing stars; fly close
        # to one and the page asks for it ("system" command), so it loads only then.
        self.star_map = [{
            "key": s["key"], "name": s["name"], "lightYears": s["light_years"], "color": list(s["color"]),
            "pos": [float(v) for v in to_screen_axes(s["direction"]) * star_map_distance(s["light_years"])]
                   if s["key"] != "solar" else [0.0, 0.0, 0.0],
        } for s in star_map()]
        self._home_speed = days_per_second
        self.swarms_on = True           # the browser says when every swarm is hidden: then none are sent
        self._swarm_sent_time = None    # sim time of the last asteroid positions sent (see frame_message)
        self._swarm_sent_at = 0.0
        self._swarm_force = True        # a new page needs them once even when paused
        self._last_state = None         # what the last frame showed (see _physics_loop)

        # The real sky (realsky.py): "off" until the box is ticked, then "loading", "ready" or "failed".
        self.sky_state = "off"
        self.sky_message = None         # the stars + picture, sent to each browser once ready

        # The sidebar panels (same state as visualize.py, so mission_view.py works with either view).
        self._fine_until = None         # 1-minute steps until this time ("Show me", missions)
        self.watching = None            # (event, its time) being watched, for the HUD readout
        self.hold = False               # True while mission control computes a burn: time stands still
        self.mission = None             # mission_view.Mission or FlybyReplay, if one is flying
        self.mission_choice = MISSION_CHOICES[0][1]
        self.flyby_key = FLYBY_CHOICES[0][1]
        self._job = None                # the one background job (see _start_job)
        self._pending_travel = None     # NASA's bodies loaded by a "Show me" job, applied on the physics thread
        self.labels = {}                # name -> text shown (the spacecraft can be "Juno")
        self.outputs = {}               # panel output id -> its latest HTML (a reloaded page gets them back)
        self._changes = 0               # bumped when bodies move without the clock moving (see _physics_loop)
        self._badges = None             # the HUD badges last sent
        self._badges_at = 0.0
        # Where each panel shows progress and results: ids of boxes in web/index.html.
        self.evt_out, self.mis_plan_out, self.mis_out, self.ga_out = "evt-out", "mis-plan-out", "mis-out", "ga-out"

        # Light curves (transits.py, loaded on first use): the running brightness meter, or None.
        self.meter = None
        self._crossing = None           # {"slow": days/s, "before": days/s} while a crossing plays in slow motion
        self._light_points = []         # measurements not sent yet
        self._light_time = None         # sim time of the last measurement
        self._light_at = 0.0

        self._loop = None               # the server thread's asyncio loop
        self._clients = {}              # websocket -> {"frame": latest unsent bytes, "ready": asyncio.Event}
        self._texture_locks = {}
        self._attach(sim, DISTANCE_SCALE)

    def _attach(self, sim, distance_scale):
        """
        Everything that depends on WHICH simulation is shown. Called at the start
        and again when you switch to another star system and back (_switch_to).
        """
        self.sim = sim
        self.distance_scale = distance_scale        # screen units per metre (scene_scale.ScenePlacer)
        # Bodies drawn as their own sphere. Belt asteroids (swarm members) are
        # drawn as clouds of dots instead (see frame_message).
        self.drawn = [i for i, b in enumerate(sim.bodies) if not b.swarm]
        self.placer = ScenePlacer(sim, self.drawn, distance_scale)
        groups = {}
        for i, b in enumerate(sim.bodies):
            if b.swarm:
                groups.setdefault(b.swarm, {"label": b.swarm, "color": list(b.color), "indices": []})["indices"].append(i)
        self.swarm_groups = list(groups.values())
        self.swarm_index = np.array([i for g in self.swarm_groups for i in g["indices"]], dtype=int)
        self.lab = ExperimentLab(sim)   # "what if?" experiments (experiments.py)
        self.exp_body = sim.bodies[self.drawn[0]].name   # the body "build your own" changes (the star first)
        self.preset = -1                # the chosen classic what-if (-1: none)
        self._normal_dt = sim.dt
        self._swarm_force = True
        # Bumped at every switch of star system. Each frame carries it, so a page
        # ignores a late frame of the OLD bodies (it would put the new planets where
        # Earth and Mars were for a moment, and their trails would show a stray line).
        self.generation = getattr(self, "generation", -1) + 1

    # ------------------------------------------------------------ the init message
    def describe_bodies(self):
        """Everything the browser needs ONCE to build the scene (JSON-friendly)."""
        return [self._describe(i) for i in self.drawn]

    def _describe(self, i):
        """One body's entry of the init message (also sent alone when the spacecraft is added)."""
        sim = self.sim
        star = int(sim.gravity_masses.argmax())   # the Sun
        b = sim.bodies[i]
        if b.spin_axis is not None:
            axis = to_screen_axes(b.spin_axis)
        else:   # no NASA pole data: lean by the tilt angle, as visualize.py does
            tilt = math.radians(b.axial_tilt)
            axis = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
        axis = axis / np.linalg.norm(axis)
        textures = TEXTURES.get(b.name, {})
        craft = b.name == CRAFT_NAME
        return {
            "name": b.name,
            "label": self.labels.get(b.name, b.name),
            "radius": display_radius(b),
            # True size at this system's distance scale, for the "Look from Earth" telescope.
            "trueRadius": b.radius * self.distance_scale,
            "color": list(b.color),
            "star": bool(b.is_star),
            "craft": craft,                              # drawn as a little spacecraft, not a globe
            "parent": b.parent,
            "textures": {k: f"/textures/{v}" for k, v in textures.items()},
            "spinAxis": [float(v) for v in axis],
            "spinRef": [float(v) for v in spin_reference(axis)],
            # Which way the body is turned at the start (radians from spinRef, eastward).
            # Known for Earth (sidereal time), so the right side of the globe is in daylight.
            "spinPhase0": sidereal_angle(self.start) if b.name == "Earth" else 0.0,
            # A tidally locked moon with a map (our Moon) keeps the SAME face toward its planet.
            "facesParent": bool(b.parent) and "map" in textures,
            "rotationPeriod": b.rotation_period,         # seconds, or None
            "trailPeriod": None if i == star else CRAFT_TRAIL if craft else self._trail_period(i, star),
            "rings": ring_bands(b) if b.name == "Saturn" else None,
        }

    def _trail_period(self, i, star):
        """Orbital period from Kepler's third law (same rule as trails.py): trails show ~2 orbits."""
        sim, b = self.sim, self.sim.bodies[i]
        j = sim.index(b.parent) if b.parent in sim.names else star
        mu = G * (sim.masses[j] + sim.masses[i])
        period = orbital_period(sim.positions[i] - sim.positions[j], sim.velocities[i] - sim.velocities[j], mu)
        if period is None or period > 1000 * 365.25 * DAY:
            period = TRAIL_FALLBACK_PERIOD
        return period

    def init_message(self):
        return json.dumps({
            "type": "init",
            "generation": self.generation,
            "startDate": datetime.fromisoformat(self.start_date).isoformat(),
            "daysPerSecond": self.days_per_second,
            "paused": self.paused,
            "bodies": self.describe_bodies(),
            "swarms": [{"label": g["label"], "color": g["color"], "count": len(g["indices"])}
                       for g in self.swarm_groups],
            "realSky": self.sky_state,
            # Which planetary system this is: the page hides the Solar-System-only
            # panels for another star, and draws the comparison rings.
            "system": {"key": self.system["key"] if self.system else "solar",
                       "name": self.system["name"] if self.system else "Solar System",
                       "toEarth": self._to_earth(),
                       "guides": [{"label": label, "radius": r} for label, r in self.guides],
                       # Where this system sits on the star map: the page adds it to every position.
                       "offset": next(s["pos"] for s in self.star_map
                                      if s["key"] == (self.system["key"] if self.system else "solar"))},
            "starMap": self.star_map,
            "panels": self.panel_choices(),
            "outputs": self.outputs,
            "exp": self._exp_state(),
            "light": self._light_state(),
        })

    def _to_earth(self):
        """Screen direction from another star toward Earth, for the telescope view (None at home)."""
        if not self.system:
            return None
        import exoplanets
        return [float(v) for v in to_screen_axes(exoplanets.earth_direction(self.system["key"]))]

    def panel_choices(self):
        """What the four sidebar panels offer (menus), and the live physics switches."""
        import events     # only a short list of titles: the heavy work runs in a separate process
        current = next(k for k, f in INTEGRATORS.items() if f is self.sim.integrator)
        return {
            "presets": [p[0] for p in PRESETS],
            "expBodies": [self.sim.bodies[i].name for i in self.drawn if self.sim.bodies[i].name != CRAFT_NAME],
            "events": events.titles(),
            "integrators": [[k, label] for k, label in INTEGRATOR_LABELS.items()],
            "integrator": current,
            "relativity": self.sim.relativity,
            "missions": [label for label, _ in MISSION_CHOICES],
            "flybys": [label for label, _ in FLYBY_CHOICES],
            "systems": [["solar", "Our Solar System"]] + [list(s) for s in system_names()],
            "startDate": self.start_date,
        }

    def frame_message(self):
        """
        One frame as raw bytes, in two parts:
          1. 64-bit numbers: [time, days/s, paused, N, M, generation,  x0, y0, z0, x1, ...,
             alive0, alive1, ...] for the N bodies drawn as spheres;
          2. 32-bit numbers: x, y, z of the M belt asteroids, then alive flags.
        The asteroids use HALF-size numbers (7 significant digits instead of
        16): plenty for dots, and it halves the biggest part of the message
        (1,770 asteroids: 28 KB instead of 57 KB a frame). M = 0 while every
        swarm is hidden: nothing is sent for them at all.
        """
        pos = self.placer.positions()
        alive = self.sim.alive[self.drawn].astype(float)
        # The asteroids are sent at most SWARM_RATE times a second (they move slowly:
        # at 1 day/s a belt asteroid moves a small fraction of a pixel per frame), and
        # only when the simulation has moved. Between sends the browser keeps the last ones.
        now = time.perf_counter()
        due = (self.sim.time != self._swarm_sent_time and now - self._swarm_sent_at >= 1.0 / SWARM_RATE) \
            or self._swarm_force
        m = len(self.swarm_index) if self.swarms_on and due else 0
        if m:
            self._swarm_sent_time, self._swarm_sent_at, self._swarm_force = self.sim.time, now, False
        header = np.array([self.sim.time, self.days_per_second, float(self.paused), len(self.drawn), m,
                           self.generation])
        part1 = np.concatenate([header, pos.ravel(), alive]).astype("<f8").tobytes()
        if not m:
            return part1
        idx = self.swarm_index
        # The belt moves on its own slower clock (simulation.py) and can be up to a
        # day behind: a straight-line nudge (position + velocity x lag) draws it where
        # it is NOW, exactly as swarm_view.py does.
        lag = self.sim.slow_lane_lag()
        xyz = to_screen_axes(self.sim.positions[idx] + self.sim.velocities[idx] * lag) * self.distance_scale
        part2 = np.concatenate([xyz.ravel(), self.sim.alive[idx].astype(float)]).astype("<f4").tobytes()
        return part1 + part2

    # ------------------------------------------------------------ commands
    def _apply(self, msg):
        """Run one command from the browser (on the physics thread). A bad one is reported, never fatal."""
        try:
            self._command(msg)
        except Exception as err:
            print(f"  Command {msg.get('cmd')!r} failed: {type(err).__name__}: {err}")
        self._changes += 1          # whatever it changed, send the page a fresh frame

    def _command(self, msg):
        cmd = msg.get("cmd")
        # Panel commands: the button's name -> the method that does it (below).
        panel = {
            "preset": self._choose_preset, "expbody": self._choose_exp_body, "mass": self._set_exp_mass,
            "expspeed": self._change_exp_speed, "g": self._set_exp_g, "expreset": self._reset_experiment,
            "predict": self._predict_event, "showme": self._watch_event,
            "relativity": self._set_relativity, "integrator": self._choose_integrator, "lab": self._run_lab,
            "mission": self._mission_button, "system": self._choose_system,
            "lcreport": self._light_report, "lccrossing": self._show_crossing, "lclive": self._set_light_meter,
        }
        if cmd in panel:
            panel[cmd](msg)
        elif cmd == "pause":
            self.paused = bool(msg.get("value"))
        elif cmd == "speed":
            self.days_per_second = float(min(max(msg.get("value", 1.0), 0.001), 1000.0))
        elif cmd == "swarms":
            self.swarms_on = bool(msg.get("value"))
            self._swarm_force = self.swarms_on      # shown again: send their positions now
        elif cmd == "hello":
            self._swarm_force = True                # a page (re)connected: give it everything once
            self._badges = None
        elif cmd == "realsky":
            self._start_real_sky()

    # ------------------------------------------------------------ panel output
    def _show(self, out, text):
        """Put HTML in one of the page's output boxes (and remember it for pages that connect later)."""
        if self.outputs.get(out) != text:
            self.outputs[out] = text
            self._broadcast(json.dumps({"type": "out", "id": out, "html": text}))

    def _exp_state(self):
        """The experiment controls' values, so the page's sliders and texts match the physics."""
        lab, name = self.lab, self.exp_body
        factor = lab.mass_factor.get(name, 1.0)
        if lab.is_test[self.sim.index(name)]:
            mass = "<span class='ss-note'>(massless test particle: its pull is ignored)</span>"
        elif factor == 0:
            mass = "gravity OFF"
        else:
            mass = f"x{factor:.3g}" + (" (real)" if factor == 1 else "")
        return {"body": name, "massText": mass, "massLog": math.log10(factor) if factor > 0 else -2,
                "gLog": math.log10(lab.g_scale), "gText": f"x{lab.g_scale:.3g}" + (" (real)" if lab.g_scale == 1 else ""),
                "preset": self.preset}

    def _send_exp(self):
        self._broadcast(json.dumps({"type": "exp", **self._exp_state()}))

    # ------------------------------------------------------------ background jobs
    def _start_job(self, label, work, out=None, on_done=None):
        """
        Run work(job) on a BACKGROUND THREAD (same rules as visualize._start_job):
        one job at a time; the thread only writes plain values into `job`, and
        the physics thread (_update_jobs) shows them and calls on_done(result),
        because only the physics thread may touch the simulation.
        out: the id of the output box for progress and the result.
        Returns True if the job started, False if another one was still running.
        """
        out = out or self.evt_out
        if self._job and not self._job["done"]:
            self._show(out, BUSY)
            return False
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

    def _start_process_job(self, label, module, function, kwargs, out, on_done=None):
        """A _start_job whose work is module.function(**kwargs) in a separate process (run_process)."""
        def work(job):
            return run_process(module, function, kwargs, lambda f: job.__setitem__("progress", f))
        return self._start_job(label, work, out, on_done)

    def _update_jobs(self):
        """Each physics frame: show a job's progress/result, apply a time travel, end a watch (visualize._update_events)."""
        job = self._job
        if job and job["done"] and not job["error"] and job["on_done"]:
            callback, job["on_done"] = job["on_done"], None
            try:
                job["result"] = callback(job["result"])     # may start the next job (a mission's next step)
            except Exception as exc:
                job["error"] = f"{type(exc).__name__}: {exc}"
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
                self._show(job["out"], status)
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
            # A crossing is over: back to the speed from before it (unless you changed it meanwhile).
            if self._crossing and self.days_per_second == self._crossing["slow"]:
                self.days_per_second = self._crossing["before"]
            self._crossing = None

    def _busy(self):
        return self._job is not None and not self._job["done"]

    # ------------------------------------------------------------ experiments panel
    def _choose_preset(self, msg):
        k = int(msg["index"])
        if not 0 <= k < len(PRESETS):
            return
        self._jump()                              # positions jump back to the real state
        ok = self.lab.apply_preset(k)
        self.preset = k
        self._show("preset-out", f"<span class='ss-note'>{PRESETS[k][1]}</span>" if ok else
                   "<span class='ss-note'>That body isn't in this simulation (see main.py SETTINGS).</span>")
        self._send_exp()

    def _choose_exp_body(self, msg):
        if msg.get("name") in self.sim.names:
            self.exp_body = msg["name"]
        self._send_exp()

    def _set_exp_mass(self, msg):
        factor = min(max(float(msg["value"]), 0.0), 1000.0)    # 0 = gravity off, up to 1000x
        self.lab.set_mass_factor(self.exp_body, factor)
        self._send_exp()

    def _change_exp_speed(self, msg):
        if msg.get("how") in SPEED_CHANGES:
            self.lab.change_speed(self.exp_body, msg["how"])

    def _set_exp_g(self, msg):
        self.lab.set_g_scale(min(max(float(msg["value"]), 0.1), 10.0))
        self._send_exp()

    def _reset_experiment(self, _msg=None):
        self.lab.reset()
        self.preset = -1
        self._jump()
        self._show("preset-out", "")
        self._send_exp()

    # ------------------------------------------------------------ real events panel
    def _event(self, msg):
        import events
        k = int(msg.get("index", 0))
        return events.EVENTS[k] if 0 <= k < len(events.EVENTS) else None

    def _predict_event(self, msg):
        event = self._event(msg)
        if event:   # same physics as the live view: Einstein's correction if it's switched on
            self._start_process_job(f"Predicting: {event['title']}...", "events", "predict_html",
                                    {"key": event["key"], "start_date": self.start_date,
                                     "relativity": self.sim.relativity}, self.evt_out)

    def _watch_event(self, msg):
        import events
        event = self._event(msg)
        if not event:
            return
        if self.rebuild is None:
            self._show(self.evt_out, "<span class='ss-note'>Show me needs main.py's rebuild function.</span>")
            return
        load_date, t_load, t_play = events.watch_plan(event, self.start_date)

        def work(job):
            # NASA's positions for EVERY body on that day (downloaded the first
            # time, then cached). Applied by _update_jobs, on the physics thread.
            self._pending_travel = (event, self.rebuild(load_date), t_load, t_play)
            return None
        self._start_job(f"Loading NASA's positions for {load_date} (first time: ~1 min)...", work, self.evt_out)

    def _travel(self, event, bodies, t_load, t_play):
        """
        TIME TRAVEL to just before the event (as visualize._travel):
        1. every body where NASA says it was at midnight that day;
        2. 1-minute steps (events.FINE_STEP), so the Moon or the asteroid moves smoothly;
        3. fast-forward to 3 hours before the event and play in slow motion.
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

    # ------------------------------------------------------------ physics lab panel
    def _set_relativity(self, msg):
        self.sim.relativity = bool(msg.get("value"))    # experiments always use plain Newton

    def _choose_integrator(self, msg):
        if msg.get("key") in INTEGRATORS:
            self.sim.integrator = INTEGRATORS[msg["key"]]

    def _run_lab(self, msg):
        name, out = msg.get("name"), msg.get("out")
        if name in LAB_LABELS and out in ("phy-a-out", "phy-b-out", "phy-c-out"):
            # physics_lab.py is only ever loaded by the separate process (lazy).
            self._start_process_job(LAB_LABELS[name], "physics_lab", name, {}, out)

    # ------------------------------------------------------------ mission planner panel
    def _mission_button(self, msg):
        what = msg.get("what")
        k = int(msg.get("index", 0))
        if what in ("testflight", "launch") and 0 <= k < len(MISSION_CHOICES):
            self.mission_choice = MISSION_CHOICES[k][1]
        if what in ("checkflyby", "replay") and 0 <= k < len(FLYBY_CHOICES):
            self.flyby_key = FLYBY_CHOICES[k][1]
        if what == "hohmann":
            self._start_process_job("Computing...", "mission_planner", "hohmann_report", {}, self.mis_plan_out)
        elif what == "porkchop":
            self._start_process_job("Solving 60,000 Lambert problems...", "mission_planner", "porkchop", {},
                                    self.mis_plan_out)
        elif what == "testflight":
            self._start_process_job("Flying it twice, with and without corrections...", "mission_planner", "fly",
                                    {"choice": self.mission_choice}, self.mis_out)
        elif what == "slingshot":
            self._start_process_job("Computing...", "gravity_assist", "slingshot_report", {}, self.ga_out)
        elif what == "checkflyby":
            self._start_process_job("Flying it with and without the planet's pull...", "gravity_assist",
                                    "check_flyby", {"key": self.flyby_key}, self.ga_out)
        elif what in ("launch", "replay"):
            out = self.mis_out if what == "launch" else self.ga_out
            if self.rebuild is None:
                self._show(out, "<span class='ss-note'>This needs main.py's rebuild function.</span>")
            elif self._busy():
                self._show(out, BUSY)
            else:
                import mission_view                       # lazy: loaded on first use only
                self.mission = (mission_view.Mission(self, self.mission_choice) if what == "launch"
                                else mission_view.FlybyReplay(self, self.flyby_key))
                self.mission.start()

    # ------------------------------------------------------------ other star systems panel
    def _choose_system(self, msg):
        """Show another star's planets (downloaded from NASA on first use), or our Solar System again."""
        key = msg.get("key")
        current = self.system["key"] if self.system else "solar"
        if key == current:
            return
        if key == "solar":
            self._switch_to(self.home_sim, None)
            return
        if key not in {k for k, _ in system_names()}:
            return
        import exoplanets
        from simulation import Simulation

        def work(_job):          # background thread: only downloads and builds plain objects
            return exoplanets.build_exo_system(key, self.start_date)

        def done(result):        # physics thread: swap the simulation in
            bodies, info = result
            sim = Simulation(bodies, dt=exoplanets.time_step(bodies), integrator=self.sim.integrator)
            sim.move_to_center_of_mass()
            return self._switch_to(sim, info)          # the system's description, shown in the panel
        self._start_job("Loading the planets from NASA's Exoplanet Archive...", work, "sys-out", done)

    # ------------------------------------------------------------ light curves panel (transits.py)
    def _light_state(self):
        """What the page's live graph needs: on or off, and how deep the dips can get."""
        m = self.meter
        depths = [m.depth(k) for k in range(len(m.planets))] if m else []
        return {"on": m is not None, "depth": max(depths, default=0.0)}

    def _send_light_state(self, **extra):
        self._broadcast(json.dumps({"type": "lightstate", **self._light_state(), **extra}))

    def _light_report(self, _msg):
        """The two-year report, in a separate process: the live view keeps running."""
        if not self.system:
            return
        info = self.system
        self._start_process_job("Following every planet for two years...", "transits", "report_html",
                                {"hostname": info["key"], "date": self.start_date}, "lc-out",
                                lambda report: report if self.system is info else " ")

    def _set_light_meter(self, msg):
        """The "Live light curve" box was ticked or unticked."""
        if msg.get("value"):
            self._with_meter(lambda: f"<span class='ss-note'>Watching {self._crossing_letters()} from Earth.</span>")
        else:
            self._stop_light_meter()
            self._show("lc-live-out", "")

    def _crossing_letters(self):
        letters = [p[1] for p in self.meter.planets]
        return ("planet " if len(letters) == 1 else "planets ") + ", ".join(letters)

    def _stop_light_meter(self):
        self.meter, self._light_points, self._light_time = None, [], None
        self._send_light_state()

    def _with_meter(self, then):
        """
        Run then() on the physics thread once the brightness meter is on. The
        first time that needs NASA's list of which planets cross (a download,
        then cached), so it's a background job. then() returns the panel's text.
        """
        if not self.system:
            return
        info = self.system

        def work(_job):
            import transits
            return transits.transit_data(info["key"])

        def done(nasa):
            import exoplanets
            import transits
            if self.system is not info:          # you left for another star meanwhile
                return " "
            if not nasa:
                self._stop_light_meter()         # unticks the box
                return transits.none_seen(info["name"])
            self.meter = transits.LightMeter(self.sim, exoplanets.earth_direction(info["key"]), nasa)
            self._light_points, self._light_time = [], None
            self._send_light_state(reset=True)
            return then()
        if not self._start_job("Asking NASA which planets cross their star...", work, "lc-live-out", done):
            self._send_light_state()             # busy: the box goes back to how it was

    def _show_crossing(self, msg):
        """Skip ahead to a planet's next crossing and play it in slow motion."""
        name = str(msg.get("name", ""))

        def then():
            import transits
            if self.lab.active:
                return ("<span class='ss-note'>An experiment is on, so this isn't the real system. "
                        "Press &ldquo;Back to the real data&rdquo; first.</span>")
            names = [self.sim.bodies[p[0]].name for p in self.meter.planets]
            if name not in names:
                return (f"<span class='ss-note'>NASA has never seen {html.escape(name)} cross its star: its orbit is "
                        f"tilted so it misses, or nobody has caught it yet. Try {self._crossing_letters()}.</span>")
            self.sim.set_dt(self._normal_dt)       # a previous crossing may have left tiny steps on
            length = transits.skip_to_transit(self.sim, self.meter, names.index(name))
            self._jump()
            if length is None:
                return "<span class='ss-note'>No crossing came: its orbit has changed too much.</span>"
            before = self._crossing["before"] if self._crossing else self.days_per_second
            # Small steps and slow motion until one crossing-length after its middle.
            self.sim.set_dt(length / 300)
            self._fine_until = self.sim.time + 2 * length
            self.set_speed(max(length / DAY / CROSSING_SECONDS, 0.001))
            self._crossing = {"slow": self.days_per_second, "before": before}
            self.meter.last, self._light_points, self._light_time = None, [], None
            self._send_light_state(reset=True, scope=True)
            return (f"<span class='ss-note'><b>{html.escape(name)}</b> crosses for {length / 3600:.2f} hours, "
                    f"slowed to about {CROSSING_SECONDS} seconds. No real telescope can show this picture: the star "
                    "itself is only a dot of light, and all we see is the dip. (The picture sends every planet across the "
                    "middle of the star; the graph uses the true height, from NASA.)</span>")
        self._with_meter(then)

    def _measure_light(self):
        """Each physics frame: take the star's brightness, and send new measurements now and then."""
        if self.meter is None or self.sim.time == self._light_time:
            return
        self._light_points += self.meter.measure(self.sim)
        self._light_time = self.sim.time
        now = time.perf_counter()
        if now - self._light_at >= 1.0 / LIGHT_RATE:
            self._light_at = now
            points, self._light_points = self._light_points, []
            self._broadcast(json.dumps({"type": "light", "generation": self.generation, "points": points}))

    def _switch_to(self, sim, info):
        """
        Replace the simulation being shown. Our Solar System is KEPT while you
        visit another star (home_sim), frozen at the moment you left, so coming
        back picks up where it was. Returns the panel's description of the system.
        """
        import exoplanets
        if self.lab.active:
            self._reset_experiment()
        self.mission = None
        self.watching = None
        if self._fine_until is not None:
            self.sim.set_dt(self._normal_dt)      # our Solar System must not come back with tiny steps
        self._fine_until = self._crossing = None
        self.meter, self._light_points, self._light_time = None, [], None
        for box in ("lc-out", "lc-live-out"):
            self._show(box, "")
        self.time_debt = 0.0
        if self.system is None:
            self._home_speed = self.days_per_second
        sim.relativity = self.sim.relativity
        if info is None:
            self.system, self.guides = None, []
            self._attach(sim, DISTANCE_SCALE)
            self.days_per_second = self._home_speed
            self._show("sys-out", "")
        else:
            star = sim.bodies[0]
            zoom = exoplanets.zoom_for(info, display_radius(star))
            self.system = info
            self.guides = exoplanets.comparison_rings(info, zoom)
            self._attach(sim, zoom)
            # A comfortable speed: the innermost planet goes round in about 3 seconds.
            fastest = min(p["period_days"] for p in info["planets"])
            self.days_per_second = round(max(0.05, min(5.0, fastest / 3)), 2)
        self.paused = False
        self._changes += 1
        self._send_init()
        return exoplanets.info_html(info, self.distance_scale) if info else ""

    def _send_init(self):
        """Send every page a NEW init message (another set of bodies). Frames for the
        old bodies still waiting to go out are dropped first, in the same step, so a
        page never reads old positions into the new bodies."""
        text = self.init_message()

        def send():
            for ws, client in list(self._clients.items()):
                client["frame"] = None
                if not ws.closed:
                    asyncio.ensure_future(ws.send_str(text))
        if self._loop:
            self._loop.call_soon_threadsafe(send)

    # ------------------------------------------------------------ what mission_view.py calls
    def _jump(self):
        """The bodies jumped (time travel, experiment reset): the page clears its trails."""
        self._changes += 1
        self._broadcast(json.dumps({"type": "jump"}))

    def load_bodies(self, bodies, t):
        """
        TIME TRAVEL: put every body where `bodies` says (NASA's positions for
        another date) and set the clock to t. A spacecraft from an earlier
        mission isn't in NASA's list, so it is parked (hidden) until needed.
        """
        if self.lab.active:
            self._reset_experiment()         # a time jump ends any experiment
        if CRAFT_NAME in self.sim.names and all(b.name != CRAFT_NAME for b in bodies):
            parked = Body(name=CRAFT_NAME, mass=0.0, position=bodies[0].position + 1e13,
                          velocity=bodies[0].velocity.copy(), is_test_particle=True)
            self.sim.load_state(list(bodies) + [parked], t)
            self.sim.alive[self.sim.index(CRAFT_NAME)] = False
        else:
            self.sim.load_state(bodies, t)
        self.sim.set_dt(self._normal_dt)
        self._fine_until = None
        self.watching = None
        self.time_debt = 0.0
        self._swarm_force = True             # the belt jumped too
        self._jump()

    def place_craft(self, craft, label="Spacecraft"):
        """Add the spacecraft to the live simulation (or re-use the one from an earlier mission).
        label: the name shown next to it (e.g. "Juno" in a flyby replay)."""
        sim = self.sim
        self.labels[CRAFT_NAME] = label
        if CRAFT_NAME in sim.names:
            i = sim.index(CRAFT_NAME)
            sim.positions[i], sim.velocities[i] = craft.position, craft.velocity
            sim.alive[i] = True
            self._broadcast(json.dumps({"type": "label", "name": CRAFT_NAME, "text": label}))
        else:
            sim.add_body(craft)                    # repacks the arrays (simulation.py); added at the END
            self.lab = ExperimentLab(sim)          # its arrays must match the new body count
            self.drawn.append(len(sim.bodies) - 1)
            self.placer = ScenePlacer(sim, self.drawn)
            # The page adds it BEFORE the next frame (which now has one more body).
            self._broadcast(json.dumps({"type": "addbody", "body": self._describe(len(sim.bodies) - 1)}))
        self._changes += 1

    def set_speed(self, days_per_second):
        """Change the speed and make sure time runs (the page's slider follows the next frame)."""
        self.days_per_second = days_per_second
        self.time_debt = 0.0
        self.paused = False

    def follow(self, name):
        self._broadcast(json.dumps({"type": "follow", "name": name}))

    def show_report(self, text):
        self._show(self.mis_out, text)

    def show_ga(self, text):
        self._show(self.ga_out, text)

    # ------------------------------------------------------------ HUD badges
    def badges(self):
        """The coloured boxes under the date (as visualize._update_hud), as HTML."""
        out = {"exp": "", "evt": "", "mis": "", "expStatus": "", "physics": ""}
        if self.sim.relativity:
            out["physics"] += " &nbsp;·&nbsp; + Einstein"
        if self.sim.integrator is not INTEGRATORS["verlet"]:
            name = next(k for k, f in INTEGRATORS.items() if f is self.sim.integrator)
            out["physics"] += f" &nbsp;·&nbsp; integrator: {INTEGRATOR_LABELS[name].split(' (')[0]}"
        if self.lab.active:
            last = f"<br>{self.lab.events[-1]}" if self.lab.events else ""
            out["exp"] = (f"&#129514; EXPERIMENT, not real data: {self.lab.describe()}"
                          f" &nbsp;·&nbsp; day {self.lab.days():.0f}{last}")
        if self.watching:
            import events
            event, t_event = self.watching
            line = events.live_readout(event, self.sim.names, self.sim.positions, self.sim.velocities,
                                       t_event - self.sim.time)
            out["evt"] = f"&#128301; {event['title']}<br>{line}"
        if self.mission:
            out["mis"] = self.mission.status()
            happened = "".join(f"<br>&bull; {e}" for e in self.lab.events[-5:])
            out["expStatus"] = f"<span class='ss-note'><b>Active:</b> {self.lab.describe()}{happened}</span>"
        return out

    def _send_badges(self):
        now = time.perf_counter()
        if now - self._badges_at < 1.0 / BADGE_RATE:
            return
        self._badges_at = now
        badges = self.badges()
        if badges != self._badges:
            self._badges = badges
            self._broadcast(json.dumps({"type": "badges", **badges}))

    # ------------------------------------------------------------ the real sky
    def _start_real_sky(self):
        """
        Prepare the real sky (realsky.prepare: download + convert, cached in
        data/sky/) in a SEPARATE PROCESS, like the classic view does, so the
        physics never stutters. When it's done, every browser gets the stars.
        """
        if self.sky_state == "ready":
            self._broadcast(self.sky_message)
            return
        if self.sky_state == "loading":
            return
        self.sky_state = "loading"

        def done(_result):
            self.sky_message = json.dumps({"type": "realsky", "state": "ready", **real_sky_payload()})
            self.sky_state = "ready"
            self._broadcast(self.sky_message)

        def failed(error):
            self.sky_state = "failed"      # tick the box again to retry (e.g. once back online)
            self._broadcast(json.dumps({"type": "realsky", "state": "failed", "error": error}))

        self.run_in_process("realsky", "prepare", {},
                            on_progress=lambda f: self._broadcast(json.dumps(
                                {"type": "realsky", "state": "loading", "progress": f})),
                            on_done=done, on_error=failed)

    def run_in_process(self, module, function, kwargs, on_progress, on_done, on_error):
        """
        run_process() on a small background thread, then call on_done(result)
        or on_error(message) from that thread. Used by the real sky, which runs
        apart from the panels' one-at-a-time jobs (see _start_job).
        """
        def work():
            try:
                on_done(run_process(module, function, kwargs, on_progress))
            except Exception as err:      # report any failure to the page instead of dying silently
                on_error(str(err))

        threading.Thread(target=work, daemon=True).start()

    def _broadcast(self, text):
        """Send one text (JSON) message to every open page, from any thread."""
        def send():
            for ws in list(self._clients):
                if not ws.closed:
                    asyncio.ensure_future(ws.send_str(text))
        if self._loop:
            self._loop.call_soon_threadsafe(send)

    # ------------------------------------------------------------ physics thread
    def _physics_loop(self):
        """The same frame loop as visualize.run(), without any drawing."""
        frame = 1.0 / MAX_FPS
        last = next_frame = time.perf_counter()
        while True:
            wait = next_frame - time.perf_counter()
            if wait > 0:
                time.sleep(wait)      # a real sleep: no CPU used while waiting
            next_frame = max(next_frame + frame, time.perf_counter())
            now = time.perf_counter()
            real_dt = min(now - last, 0.25)
            last = now
            while not self.commands.empty():
                self._apply(self.commands.get())
            # The clock only runs while a browser is watching, so you never miss
            # the start date (and nothing is computed with the tab closed).
            # hold: mission control is computing a burn (mission_view.py), time stands still.
            if not self.paused and not self.hold and self._clients:
                self.time_debt += self.days_per_second * DAY * real_dt
                dt = self.sim.dt          # read every frame: "Show me" switches to 1-minute steps
                n_steps = int(self.time_debt // dt)
                self.time_debt -= n_steps * dt
                if n_steps:
                    if self.lab.active:   # experiments use adaptive steps + collisions
                        self.lab.advance(n_steps * dt)
                    else:
                        self.sim.step(n_steps)
            self._update_jobs()
            if self.mission:
                self.mission.update()
            if self._clients:
                self._measure_light()
                self._send_badges()
            # NOTHING CHANGED, NOTHING SENT: while paused the bodies stand still (the
            # camera lives in the browser), so frames only go out when the simulated
            # time, the speed or the pause state changed, a command or a time jump
            # moved something (_changes), or a page just connected.
            state = (self.sim.time, self.days_per_second, self.paused, self.swarms_on, self._swarm_force,
                     self._changes)
            if self._clients and (state != self._last_state or self._swarm_force):
                self._last_state = state
                data = self.frame_message()
                self._swarm_force = False
                self._loop.call_soon_threadsafe(self._publish, data)

    # ------------------------------------------------------------ server thread
    def _publish(self, data):
        """Hand the newest frame to every browser; an unsent older one is simply replaced."""
        for client in self._clients.values():
            client["frame"] = data
            client["ready"].set()

    async def _socket(self, request):
        from aiohttp import WSMsgType, web
        # Only our own page may connect. Browsers let ANY website open a WebSocket to
        # 127.0.0.1, but they always say which site it came from ("Origin"), so a
        # page you happen to visit elsewhere can't press our buttons.
        origin = request.headers.get("Origin")
        if origin and origin != f"http://{request.host}":
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        client = {"frame": None, "ready": asyncio.Event()}
        await ws.send_str(self.init_message())
        if self.sky_state == "ready":            # a reloaded page gets the real sky straight away
            await ws.send_str(self.sky_message)
        self._clients[ws] = client
        self.commands.put({"cmd": "hello"})      # so it gets a full frame even while paused

        async def sender():
            while not ws.closed:
                await client["ready"].wait()
                client["ready"].clear()
                if client["frame"] is not None and not ws.closed:
                    await ws.send_bytes(client["frame"])

        task = asyncio.create_task(sender())
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        self.commands.put(json.loads(msg.data))
                    except json.JSONDecodeError:
                        pass
        finally:
            self._clients.pop(ws, None)
            task.cancel()
        return ws

    async def _texture(self, request):
        """
        A planet map, downloaded the FIRST time the browser asks for it (lazy:
        a map nobody needs is never fetched), then served from data/textures/.
        Only names in TEXTURES are allowed, so the page can't make us fetch anything else.
        """
        from aiohttp import web
        name = request.match_info["name"]
        if name not in TEXTURE_FILES:
            raise web.HTTPNotFound()
        path = TEXTURE_DIR / name
        lock = self._texture_locks.setdefault(name, asyncio.Lock())
        async with lock:                       # two requests for one map download it once
            if not path.exists():
                try:
                    await asyncio.get_running_loop().run_in_executor(None, _download_texture, name, path)
                except OSError as err:
                    print(f"  Could not download {name} ({err}); that body keeps its plain colour.")
                    raise web.HTTPServiceUnavailable()
        return web.FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    async def _sky_picture(self, _request):
        """The Milky Way picture made by realsky.prepare() (only that one file is served)."""
        from aiohttp import web
        import realsky
        if not realsky.MILKY_WAY_JPG.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(realsky.MILKY_WAY_JPG, headers={"Cache-Control": "max-age=86400"})

    def _serve(self, port, started):
        from aiohttp import web

        async def index(_request):
            raise web.HTTPFound("/web/index.html")

        def quiet_resets(loop, context):
            # Windows reports a closed browser tab as "connection forcibly closed"
            # with a long traceback. That's normal here, so don't print it.
            if isinstance(context.get("exception"), ConnectionResetError):
                return
            loop.default_exception_handler(context)

        async def main():
            self._loop = asyncio.get_running_loop()
            self._loop.set_exception_handler(quiet_resets)
            app = web.Application()
            app.router.add_get("/", index)
            app.router.add_get("/ws", self._socket)
            app.router.add_get("/textures/{name}", self._texture)
            app.router.add_get("/sky/milkyway.jpg", self._sky_picture)
            app.router.add_static("/web/", WEB_DIR)
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", port).start()
            started.set()
            await asyncio.Event().wait()   # serve forever

        asyncio.run(main())

    # ------------------------------------------------------------ start
    def run(self):
        """Start the server, open the browser, and run the physics (Ctrl+C to stop)."""
        ensure_three()
        port = _free_port(PORT)
        started = threading.Event()
        threading.Thread(target=self._serve, args=(port, started), daemon=True).start()
        started.wait(10)
        url = f"http://127.0.0.1:{port}/"
        print(f"Web view running at {url}  (Ctrl+C here to stop)")
        # For automated tests: don't open a real browser (same variable as VPython's).
        if not os.environ.get("VPYTHON_NO_LAUNCH_BROWSER"):
            webbrowser.open(url)
        try:
            self._physics_loop()
        except KeyboardInterrupt:
            print("Stopped.")
