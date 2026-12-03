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

THREE.JS IS DOWNLOADED ONCE
---------------------------
Three.js (the 3D library, ~700 KB) is fetched from the jsDelivr CDN the
first time and kept in web/vendor/ (ignored by git, like the real sky).
After that the view works offline. The version is pinned (THREE_VERSION),
so an update to Three.js can never change the app by surprise.
"""

import asyncio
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
from data_sources import DAY
from physics import G, orbital_period
from scene_scale import (DISTANCE_SCALE, RING_ICE_COLOR, SATURN_EQUATORIAL_RADIUS_KM, SATURN_RINGS, ScenePlacer,
                         display_radius, to_screen_axes)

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
FRAME_HEADER = 5                 # numbers before the positions: time, days/s, paused, body count, asteroid count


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
        self.rebuild = rebuild          # (time travel arrives with the Real events panel)
        self.days_per_second = days_per_second
        self.paused = False
        self.time_debt = 0.0
        self.commands = queue.Queue()   # browser -> physics thread (see the top)

        # Bodies drawn as their own sphere. Belt asteroids (swarm members) are
        # drawn as clouds of dots instead (see frame_message).
        self.drawn = [i for i, b in enumerate(sim.bodies) if not b.swarm]
        self.placer = ScenePlacer(sim, self.drawn)
        groups = {}
        for i, b in enumerate(sim.bodies):
            if b.swarm:
                groups.setdefault(b.swarm, {"label": b.swarm, "color": list(b.color), "indices": []})["indices"].append(i)
        self.swarm_groups = list(groups.values())
        self.swarm_index = np.array([i for g in self.swarm_groups for i in g["indices"]], dtype=int)
        self.swarms_on = True           # the browser says when every swarm is hidden: then none are sent
        self._swarm_sent_time = None    # sim time of the last asteroid positions sent (see frame_message)
        self._swarm_sent_at = 0.0
        self._swarm_force = True        # a new page needs them once even when paused
        self._last_state = None         # what the last frame showed (see _physics_loop)

        # The real sky (realsky.py): "off" until the box is ticked, then "loading", "ready" or "failed".
        self.sky_state = "off"
        self.sky_message = None         # the stars + picture, sent to each browser once ready

        self._loop = None               # the server thread's asyncio loop
        self._clients = {}              # websocket -> {"frame": latest unsent bytes, "ready": asyncio.Event}
        self._texture_locks = {}

    # ------------------------------------------------------------ the init message
    def describe_bodies(self):
        """Everything the browser needs ONCE to build the scene (JSON-friendly)."""
        sim = self.sim
        star = int(sim.gravity_masses.argmax())   # the Sun
        out = []
        for i in self.drawn:
            b = sim.bodies[i]
            if b.spin_axis is not None:
                axis = to_screen_axes(b.spin_axis)
            else:   # no NASA pole data: lean by the tilt angle, as visualize.py does
                tilt = math.radians(b.axial_tilt)
                axis = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
            axis = axis / np.linalg.norm(axis)
            textures = TEXTURES.get(b.name, {})
            out.append({
                "name": b.name,
                "radius": display_radius(b),
                "color": list(b.color),
                "star": b.radius > 1e8,
                "parent": b.parent,
                "textures": {k: f"/textures/{v}" for k, v in textures.items()},
                "spinAxis": [float(v) for v in axis],
                "spinRef": [float(v) for v in spin_reference(axis)],
                # Which way the body is turned at the start (radians from spinRef, eastward).
                # Known for Earth (sidereal time), so the right side of the globe is in daylight.
                "spinPhase0": sidereal_angle(datetime.fromisoformat(self.start_date)) if b.name == "Earth" else 0.0,
                # A tidally locked moon with a map (our Moon) keeps the SAME face toward its planet.
                "facesParent": bool(b.parent) and "map" in textures,
                "rotationPeriod": b.rotation_period,         # seconds, or None
                "trailPeriod": None if i == star else self._trail_period(i, star),
                "rings": ring_bands(b) if b.name == "Saturn" else None,
            })
        return out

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
            "startDate": datetime.fromisoformat(self.start_date).isoformat(),
            "daysPerSecond": self.days_per_second,
            "paused": self.paused,
            "bodies": self.describe_bodies(),
            "swarms": [{"label": g["label"], "color": g["color"], "count": len(g["indices"])}
                       for g in self.swarm_groups],
            "realSky": self.sky_state,
        })

    def frame_message(self):
        """
        One frame as raw bytes, in two parts:
          1. 64-bit numbers: [time, days/s, paused, N, M,  x0, y0, z0, x1, ...,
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
        header = np.array([self.sim.time, self.days_per_second, float(self.paused), len(self.drawn), m])
        part1 = np.concatenate([header, pos.ravel(), alive]).astype("<f8").tobytes()
        if not m:
            return part1
        idx = self.swarm_index
        # The belt moves on its own slower clock (simulation.py) and can be up to a
        # day behind: a straight-line nudge (position + velocity x lag) draws it where
        # it is NOW, exactly as swarm_view.py does.
        lag = self.sim.slow_lane_lag()
        xyz = to_screen_axes(self.sim.positions[idx] + self.sim.velocities[idx] * lag) * DISTANCE_SCALE
        part2 = np.concatenate([xyz.ravel(), self.sim.alive[idx].astype(float)]).astype("<f4").tobytes()
        return part1 + part2

    # ------------------------------------------------------------ commands
    def _apply(self, msg):
        """Run one command from the browser (on the physics thread)."""
        cmd = msg.get("cmd")
        if cmd == "pause":
            self.paused = bool(msg.get("value"))
        elif cmd == "speed":
            self.days_per_second = float(min(max(msg.get("value", 1.0), 0.001), 1000.0))
        elif cmd == "swarms":
            self.swarms_on = bool(msg.get("value"))
            self._swarm_force = self.swarms_on      # shown again: send their positions now
        elif cmd == "hello":
            self._swarm_force = True                # a page (re)connected: give it everything once
        elif cmd == "realsky":
            self._start_real_sky()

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
        Run module.function(progress=..., **kwargs) in a SEPARATE PYTHON PROCESS
        (the same recipe as visualize._start_process_job: a separate process has
        its own Python, so a long calculation and the physics never compete).
        It reports through text lines:  PROGRESS 0.42  and finally  RESULT <json>.
        A small thread here just reads those lines and calls back.
        """
        code = (f"import json, sys, {module} as m\n"
                f"r = m.{function}(progress=lambda f: print('PROGRESS', f, flush=True), **json.loads(sys.argv[1]))\n"
                "print('RESULT' + json.dumps(r), flush=True)\n")

        def work():
            proc = subprocess.Popen(
                [sys.executable, "-c", code, json.dumps(kwargs)], cwd=Path(__file__).parent,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            result, log = None, []
            for line in proc.stdout:
                if line.startswith("PROGRESS "):
                    on_progress(float(line.split()[1]))
                elif line.startswith("RESULT"):
                    result = json.loads(line[len("RESULT"):])
                else:
                    log.append(line.rstrip())
            proc.wait()
            try:
                if result is None:
                    raise RuntimeError(log[-1] if log else f"exit code {proc.returncode}")
                on_done(result)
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
            if not self.paused and self._clients:
                self.time_debt += self.days_per_second * DAY * real_dt
                n_steps = int(self.time_debt // self.sim.dt)
                self.time_debt -= n_steps * self.sim.dt
                if n_steps:
                    self.sim.step(n_steps)
            # NOTHING CHANGED, NOTHING SENT: while paused the bodies stand still (the
            # camera lives in the browser), so frames only go out when the simulated
            # time, the speed or the pause state changed, or a page just connected.
            state = (self.sim.time, self.days_per_second, self.paused, self.swarms_on, self._swarm_force)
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
