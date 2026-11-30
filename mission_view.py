"""
mission_view.py - fly a spacecraft to Mars in the live 3D view.

Loaded only when "Launch in 3D" is clicked (the planning maths is in
mission_planner.py). A small STATE MACHINE drives the mission; each frame
update() checks whether it's time for the next step:

    travel    : load NASA's positions for launch day (time travel)
    launch    : mission control aims the launch (separate process); the
                spacecraft appears 1 million km from Earth
    cruise    : engine off, orbiting the Sun. At each correction burn
                (TCM) the clock pauses while the burn is computed
    approach  : 2 days before arrival: 5-minute steps, slow motion
    orbit     : at the closest point, brake into an orbit around Mars

While a burn is being computed the simulation HOLDS (time stops, the camera
still flies), just as a real spacecraft's controllers plan a burn before
sending it. Here "planning" takes a second or two of computer time.
"""

from datetime import timedelta

import numpy as np

import mission_planner as mp
from body import Body
from data_sources import DAY, KM

CRAFT = "Spacecraft"
CRAFT_COLOR = (0.85, 0.9, 1.0)    # silver-white (reddish looked like a second Mars)
CRUISE_SPEED = 2.0          # days per second during the cruise
APPROACH_SPEED = 0.05       # days per second around Mars
APPROACH_STEP = 300.0       # s: time step for the approach (Mars passes fast)


class Mission:
    def __init__(self, view, choice):
        self.view = view
        self.sim = view.sim
        self.plan = mp.NASA_2026[choice]
        self.t_depart = mp.seconds_since_start(self.plan["depart"])
        self.t_arrive = mp.seconds_since_start(self.plan["arrive"])
        self.phase = "travel"
        self.offset = None
        self.burns = []                 # (label, sim time) still to do
        self.log = []                   # what happened, for the sidebar
        self.closest = np.inf
        self.capture_dv = None
        self.c3 = None

    # ------------------------------------------------------------ helpers
    def _state(self):
        return mp.snapshot(self.sim)

    def _idx(self, name):
        return self.sim.index(name)

    def status(self):
        """The HUD badge text."""
        sim = self.sim
        if self.phase in ("travel", "launch"):
            return f"&#128640; Mission to Mars ({self.plan['label']}): preparing the launch..."
        c, m = self._idx(CRAFT), self._idx("Mars")
        d_mars = np.linalg.norm(sim.positions[c] - sim.positions[m]) / KM
        speed = np.linalg.norm(sim.velocities[c] - sim.velocities[self._idx("Sun")]) / KM
        day = (sim.time - self.t_depart) / DAY
        total = (self.t_arrive - self.t_depart) / DAY
        if self.phase == "orbit":
            return (f"&#128640; In orbit around Mars! Braking burn {self.capture_dv / KM:.2f} km/s, closest "
                    f"{self.closest / KM:,.0f} km from its centre &nbsp;·&nbsp; now {d_mars:,.0f} km")
        held = " &nbsp;·&nbsp; <b>computing a correction burn...</b>" if self.view.hold else ""
        nxt = f" &nbsp;·&nbsp; next: {self.burns[0][0]} in {(self.burns[0][1] - sim.time) / DAY:.0f} d" if self.burns else ""
        return (f"&#128640; Day {day:.0f} of {total:.0f} &nbsp;·&nbsp; {d_mars:,.0f} km from Mars &nbsp;·&nbsp; "
                f"{speed:.1f} km/s around the Sun{nxt}{held}")

    def report(self):
        """The sidebar text: the mission log."""
        items = "".join(f"<br>&bull; {x}" for x in self.log)
        return f"<span class='ss-note'><b>{self.plan['label']}</b>: {self.plan['depart']} &rarr; {self.plan['arrive']}{items}</span>"

    def _when(self):
        return (self.view.start + timedelta(seconds=self.sim.time)).strftime("%Y-%m-%d")

    # --------------------------------------------------------- the phases
    def start(self):
        """Step 1: time travel to launch day (NASA's positions, a background thread)."""
        view = self.view

        def work(job):
            return view.rebuild(self.plan["depart"])
        view._start_job(f"Loading NASA's positions for {self.plan['depart']} (first time: ~1 min)...",
                        work, view.mis_out, on_done=self._arrived_at_launch_day)

    def _arrived_at_launch_day(self, bodies):
        """Step 2 (main thread): load launch day, then ask mission control to aim (a separate process)."""
        view = self.view
        view.load_bodies(bodies, self.t_depart)
        view.hold = True
        self.phase = "launch"
        t_left = self.t_arrive - self.sim.time
        view._start_process_job("Mission control is aiming the launch...", "mission_planner", "launch_solution",
                                {"state": self._state(), "t_left": t_left}, view.mis_out, on_done=self._launch)
        return self.report()

    def _launch(self, sol):
        """Step 3: the spacecraft appears, on its way."""
        view = self.view
        craft = Body(name=CRAFT, mass=0.0, position=np.array(sol["pos"]), velocity=np.array(sol["vel"]),
                     is_test_particle=True, radius=10.0, color=CRAFT_COLOR)
        view.place_craft(craft, label="Spacecraft")
        self.offset = np.array(sol["offset"])
        self.c3 = sol["c3"]
        self.log.append(f"{self._when()}: launched, C3 {sol['c3']:.2f} km&sup2;/s&sup2; (NASA {self.plan['c3']:.2f}); "
                        f"rocket's last burn {mp.launch_dv_from_leo(sol['c3']) / KM:.2f} km/s from a 200 km orbit")
        k = 0
        for days in mp.TCM_SCHEDULE_DAYS:
            k += 1
            t = (self.t_depart if days > 0 else self.t_arrive) + days * DAY
            self.burns.append((f"TCM-{k}", t))
        self.phase = "cruise"
        view.hold = False
        view.set_speed(CRUISE_SPEED)
        view.follow(CRAFT)
        return self.report()

    def _burn(self, label):
        view = self.view
        view.hold = True
        c = self._idx(CRAFT)
        kwargs = {"state": self._state(), "craft_pos": self.sim.positions[c].tolist(),
                  "craft_vel": self.sim.velocities[c].tolist(), "t_left": self.t_arrive - self.sim.time,
                  "offset": self.offset.tolist()}

        def done(res):
            c = self._idx(CRAFT)
            dv = np.linalg.norm(np.array(res["vel"]) - self.sim.velocities[c])
            self.sim.velocities[c] = np.array(res["vel"])
            self.log.append(f"{self._when()}: {label}, {dv:.2f} m/s")
            view.hold = False
            return self.report()
        view._start_process_job(f"Mission control is computing {label}...", "mission_planner",
                                "correction_burn_json", kwargs, view.mis_out, on_done=done)

    def update(self):
        """Every frame: the next step of the mission, if it's time."""
        sim, view = self.sim, self.view
        if self.phase not in ("cruise", "approach") or view.hold:
            return
        if self.burns and sim.time >= self.burns[0][1]:
            label, _ = self.burns.pop(0)
            self._burn(label)
            return
        if self.phase == "cruise" and sim.time >= self.t_arrive - 2 * DAY and not self.burns:
            self.phase = "approach"
            sim.set_dt(APPROACH_STEP)
            view._fine_until = self.t_arrive + 2 * DAY      # back to normal steps afterwards (visualize.py)
            view.set_speed(APPROACH_SPEED)
            view.follow("Mars")
            self.log.append(f"{self._when()}: approaching Mars, slow motion")
        if self.phase == "approach":
            c, m = self._idx(CRAFT), self._idx("Mars")
            rel = sim.positions[c] - sim.positions[m]
            d = np.linalg.norm(rel)
            if d < self.closest:
                self.closest = d
            elif d > self.closest + 1000.0 and self.closest > mp.CAPTURE_APOAPSIS:
                # Passed too far out to brake into the planned orbit: report it, fly on.
                self.phase = "orbit"
                self.capture_dv = 0.0
                self.log.append(f"{self._when()}: passed Mars at {self.closest / KM:,.0f} km, too far to stop")
                view.show_report(self.report())
            elif d > self.closest + 1000.0:
                # Really moving away again (found by testing: at very slow speeds some frames
                # take no step at all, the distance stays EQUAL, and braking then fired 2 days early).
                # Just passed the closest point: brake into orbit (vis-viva, mission_planner.capture_burn)
                new_rel, dv = mp.capture_burn(rel, sim.velocities[c] - sim.velocities[m])
                sim.velocities[c] = sim.velocities[m] + new_rel
                self.capture_dv = dv
                self.phase = "orbit"
                self.log.append(f"{self._when()}: closest {self.closest / KM:,.0f} km from Mars's centre "
                                f"({(self.closest - mp.R_MARS) / KM:,.0f} km up); braking burn {dv / KM:.2f} km/s: "
                                f"<b>in orbit!</b>")
                view.show_report(self.report())


class FlybyReplay:
    """
    Replay a REAL gravity assist (gravity_assist.FLYBYS) in the 3D view:
    time-travel to weeks before it, put the spacecraft where NASA says it
    was, and let OUR physics fly it past the planet. Slow motion and small
    steps around closest approach; the badge shows the speed around the Sun
    jumping. Same interface as Mission (status, report, update).
    """
    LEAD = {"Earth": 0.25 * DAY, "Jupiter": 3 * DAY}          # slow motion this long either side
    SLOW = {"Earth": 0.01, "Jupiter": 0.1}                    # days per second around closest approach

    def __init__(self, view, key):
        import gravity_assist as ga
        self.ga = ga
        self.view = view
        self.sim = view.sim
        self.fb = next(f for f in ga.FLYBYS if f["key"] == key)
        self.t_start = mp.seconds_since_start(self.fb["start"])
        self.t_end = mp.seconds_since_start(self.fb["end"])
        self.t_mid = mp.seconds_since_start(self.fb["around"][0]) + 3600.0   # about the closest moment
        self.phase = "travel"
        self.log = []
        self.closest = (np.inf, 0.0)
        self.speed0 = None

    def _sun_speed(self):
        c, s = self.sim.index(CRAFT), self.sim.index("Sun")
        return np.linalg.norm(self.sim.velocities[c] - self.sim.velocities[s])

    def _when(self):
        return (self.view.start + timedelta(seconds=self.sim.time)).strftime("%Y-%m-%d %H:%M")

    def status(self):
        fb = self.fb
        if self.phase == "travel":
            return f"&#128752; {fb['craft']} at {fb['planet']}: loading NASA's positions..."
        c, p = self.sim.index(CRAFT), self.sim.index(fb["planet"])
        d = np.linalg.norm(self.sim.positions[c] - self.sim.positions[p])
        up = d - mp.PHYSICAL_DATA[fb["planet"]][2] * KM
        return (f"&#128752; {fb['craft']}: {d / KM:,.0f} km from {fb['planet']}'s centre ({up / KM:,.0f} km up) "
                f"&nbsp;·&nbsp; speed around the Sun <b>{self._sun_speed() / KM:.2f} km/s</b> "
                f"(started {self.speed0 / KM:.2f})")

    def report(self):
        items = "".join(f"<br>&bull; {x}" for x in self.log)
        return f"<span class='ss-note'><b>Replay: {self.fb['craft']} at {self.fb['planet']}</b>{items}</span>"

    def start(self):
        view, fb = self.view, self.fb

        def work(job):
            # NASA's positions for every body on the start date, and the spacecraft's
            return view.rebuild(fb["start"]), self.ga.craft_body(fb, fb["start"])
        view._start_job(f"Loading NASA's positions for {fb['start']} (first time: ~1 min)...", work,
                        view.ga_out, on_done=self._arrived)

    def _arrived(self, result):
        bodies, craft = result
        view, fb = self.view, self.fb
        view.load_bodies(bodies, self.t_start)
        craft.name = CRAFT
        craft.color = CRAFT_COLOR
        view.place_craft(craft, label=fb["craft"])
        self.speed0 = self._sun_speed()
        self.phase = "cruise"
        self.log.append(f"{self._when()}: {fb['craft']} placed where NASA says it was, "
                        f"{self.speed0 / KM:.2f} km/s around the Sun")
        view.set_speed(1.0)
        view.follow(fb["planet"])
        return self.report()

    def update(self):
        sim, view, fb = self.sim, self.view, self.fb
        if self.phase in ("travel", "done"):
            return
        lead = self.LEAD[fb["planet"]]
        if self.phase == "cruise" and sim.time >= self.t_mid - lead:
            self.phase = "flyby"
            sim.set_dt(fb["fine"])
            view._fine_until = self.t_mid + lead       # normal steps again afterwards (visualize.py)
            view.set_speed(self.SLOW[fb["planet"]])
            self.log.append(f"{self._when()}: approaching {fb['planet']}, slow motion")
        if self.phase == "flyby":
            c, p = sim.index(CRAFT), sim.index(fb["planet"])
            d = np.linalg.norm(sim.positions[c] - sim.positions[p])
            if d < self.closest[0]:
                self.closest = (d, sim.time)
            elif d > 1.05 * self.closest[0]:
                self.phase = "after"
                up = self.closest[0] - mp.PHYSICAL_DATA[fb["planet"]][2] * KM
                when = (view.start + timedelta(seconds=self.closest[1])).strftime("%Y-%m-%d %H:%M")
                self.log.append(f"{when}: closest {self.closest[0] / KM:,.0f} km from the centre "
                                f"({up / KM:,.0f} km up); compare with NASA: \"Check against NASA\"")
                view.set_speed(1.0)
                view.show_ga(self.report())
        if self.phase == "after" and sim.time >= self.t_end:
            self.phase = "done"
            v = self._sun_speed()
            self.log.append(f"{self._when()}: {v / KM:.2f} km/s around the Sun ({(v - self.speed0) / KM:+.2f} since the "
                            f"start)")
            view.show_ga(self.report())
