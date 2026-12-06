"""
record_demo.py - record one year of the REAL simulation for the project
website's 3D demo (the site/ folder).

    python record_demo.py            # writes site/public/demo/ (about 2 MB)

WHY RECORD?
-----------
The website is plain files on GitHub Pages: there is no Python there to run
the physics. So we run it ONCE here, exactly as the app does (NASA's
positions on START_DATE, the same Simulation, the same drawing scales), and
save where every body is drawn, hour by hour. The website then plays the
recording back with the web view's own drawing code (web/bodies.js).
Nothing is made up: every position on the site came out of this program.

HOW OFTEN TO SAVE A BODY (the trick that keeps it small)
--------------------------------------------------------
Saving all 81 bodies every hour for a year would be 81 x 8,760 x 3 numbers
(8.5 MB). But a planet barely moves in an hour, while Phobos goes round Mars
in under 8 hours. So each body is saved about 20 times per orbit, at most
once a day: Earth 365 times, Io every 2 hours, Phobos every hour. Between
two saved points the browser draws a smooth curve through the neighbours
(a "Catmull-Rom spline", see site/src/demo/player.js). 0.8 MB in all.

The asteroid belt moves slowly (one orbit in ~4.6 years), so its 1,770
dots are saved every SWARM_EVERY_HOURS and the browser slides each dot in
a straight line between saves.
"""

import json
import math
from pathlib import Path

import numpy as np

import main
from data_sources import DAY, build_system, suggest_time_step
from scene_scale import DISTANCE_SCALE, to_screen_axes
from simulation import Simulation
from web_view import TEXTURE_DIR, WebView

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "site" / "public" / "demo"
TEXTURE_OUT = ROOT / "site" / "public" / "textures"
DAYS = 365                  # how long the recording lasts (simulated days)
SAMPLES_PER_ORBIT = 20      # each body is saved about this often per orbit...
MAX_EVERY_HOURS = 24        # ...but at least once a day
SWARM_EVERY_HOURS = 240     # belt + trojans: every 10 days
MAP_SIZE = (1024, 512)      # planet maps are shrunk to this for the website (the app uses 2048 x 1024)


def save_every_hours(period):
    """How many hours between two saved positions of a body with this orbital period (seconds)."""
    return max(1, min(MAX_EVERY_HOURS, int(period / 3600 / SAMPLES_PER_ORBIT)))


def shrink_maps(textures):
    """Copy the planet maps the demo uses into site/public/textures/, half size (the app keeps full size)."""
    from PIL import Image
    TEXTURE_OUT.mkdir(parents=True, exist_ok=True)
    for name in sorted(textures):
        source = TEXTURE_DIR / name
        if not source.exists():
            print(f"  (no {name} in data/textures/: run the web view once to download it; that body stays plain)")
            continue
        with Image.open(source) as im:
            im.convert("RGB").resize(MAP_SIZE, Image.LANCZOS).save(TEXTURE_OUT / name, quality=85, optimize=True)


def record():
    print(f"Loading bodies for {main.START_DATE} (as main.py does)...")
    bodies = build_system(main.START_DATE, main.BODY_NAMES, main.MOONS, main.SMALL_BODY_QUERIES,
                          main.SMALL_BODIES, main.SWARMS)
    dt = main.DT_HOURS * 3600.0
    safe_dt, _ = suggest_time_step(bodies)
    if safe_dt is not None and safe_dt < dt:
        dt = safe_dt
    # A time step that divides one hour exactly, so every save lands on the hour (never larger than main.py's).
    dt = 3600.0 / math.ceil(3600.0 / dt)
    sim = Simulation(bodies, dt=dt)
    sim.move_to_center_of_mass()
    view = WebView(sim, main.START_DATE)          # only for its body descriptions and drawing scales
    info = view.describe_bodies()
    every = [save_every_hours(b["trailPeriod"] or DAYS * DAY) for b in info]
    steps_per_hour = round(3600.0 / dt)

    hours = DAYS * 24
    tracks = [[] for _ in info]
    swarm_frames = []
    idx = view.swarm_index
    print(f"Recording {DAYS} days ({hours:,} hours, time step {dt:.0f} s)...")
    for h in range(hours + 1):
        if h:
            sim.step(steps_per_hour)
        pos = view.placer.positions()
        for row, k in enumerate(every):
            if h % k == 0:
                tracks[row].append(pos[row])
        if h % SWARM_EVERY_HOURS == 0 and len(idx):
            lag = sim.slow_lane_lag()      # the belt's slower clock (see web_view.frame_message)
            swarm_frames.append(to_screen_axes(sim.positions[idx] + sim.velocities[idx] * lag) * DISTANCE_SCALE)
        if h % (30 * 24) == 0:
            print(f"  day {h // 24}")

    # One binary file: every body's track, one after another, then the asteroid frames (32-bit numbers).
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    offset = 0
    chunks = []
    for b, k, track in zip(info, every, tracks):
        data = np.asarray(track, dtype="<f4")
        b.update(everyHours=k, offset=offset, samples=len(track))
        for key, path in b["textures"].items():     # "/textures/x.jpg" -> "textures/x.jpg" (relative to the site)
            b["textures"][key] = path.lstrip("/")
        chunks.append(data.ravel())
        offset += data.size
    swarm_offset = offset
    if swarm_frames:
        chunks.append(np.asarray(swarm_frames, dtype="<f4").ravel())
    (OUT_DIR / "demo.bin").write_bytes(np.concatenate(chunks).astype("<f4").tobytes())
    meta = {
        "startDate": main.START_DATE, "days": DAYS, "hours": hours, "bodies": info,
        "swarms": [{"label": g["label"], "color": g["color"], "count": len(g["indices"])} for g in view.swarm_groups],
        "swarmEveryHours": SWARM_EVERY_HOURS, "swarmFrames": len(swarm_frames), "swarmOffset": swarm_offset,
    }
    (OUT_DIR / "demo.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    shrink_maps({Path(p).name for b in info for p in b["textures"].values()})
    size = (OUT_DIR / "demo.bin").stat().st_size + (OUT_DIR / "demo.json").stat().st_size
    print(f"Saved {len(info)} bodies + {len(idx):,} asteroids, {DAYS} days: {size / 1e6:.2f} MB in {OUT_DIR}")


if __name__ == "__main__":
    record()
