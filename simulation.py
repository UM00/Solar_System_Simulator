"""
simulation.py - holds all the bodies and runs time forward.

WHY ARRAYS INSTEAD OF A LIST OF Body OBJECTS?
---------------------------------------------
Body objects are nice to read and to create. But numpy is fastest when every
position sits in ONE (N, 3) array, so gravity for all pairs is computed in a
single operation. So:

    - The Simulation keeps the "live" state in arrays (positions, velocities).
    - Body objects are updated from those arrays only when you call
      sync_bodies() (for example before reading body.position).

TWO CLOCKS: A FAST LANE AND A SLOW LANE (multiple time-stepping)
----------------------------------------------------------------
The time step has to suit the FASTEST orbit: Io (1.77 days) needs ~25-minute
steps. Stepping a 3,000-asteroid belt that often would make the animation
crawl, and it's pointless: a belt asteroid takes ~4.6 YEARS per orbit.
So swarm members (body.swarm, e.g. the asteroid belt) get their own lane:
    fast lane : everything else, stepped every dt (e.g. 25.5 minutes)
    slow lane : swarm members, stepped once per SLOW_LANE_STEP (1 day),
                still with velocity Verlet, using the planets' positions at
                the start and the end of that day. That is ~1,700 steps per
                belt orbit, far above the ~100 rule of thumb.
This is exact bookkeeping, not a shortcut on the planets: swarm members are
test particles, so the planets never need the asteroids' positions. Between
slow steps the asteroids' drawn positions lag by under a day, which is
invisible. Research codes use the same idea with many lanes.
"""

import numpy as np

from body import Body
from integrator import velocity_verlet_step
from physics import (
    G,
    accelerations,
    accelerations_from,
    relativity_correction,
    total_angular_momentum,
    total_energy,
    total_momentum,
)

SLOW_LANE_STEP = 86400.0   # seconds: the asteroid belt's own time step (1 day)


class Simulation:
    def __init__(self, bodies, dt, integrator=velocity_verlet_step):
        """
        bodies     : list of Body
        dt         : time step in seconds. It must be MUCH smaller than the
                     fastest orbit in the system (rule of thumb: about 1/100
                     of it or less). Earth's year = 3.2e7 s, the Moon's month
                     = 2.4e6 s, so 1 hour (3600 s) is safe for both.
        integrator : any function from integrator.py
        """
        self.bodies = list(bodies)
        self.dt = float(dt)
        self.integrator = integrator
        self.time = 0.0  # seconds since the start
        # Einstein's small correction (physics.relativity_correction). OFF by
        # default: it is switched on from the sidebar's Physics lab, so the
        # normal view does no extra work.
        self.relativity = False
        self._pack()

    # ---------------------------------------------------------------- setup
    def _pack(self):
        """Copy the Body objects into numpy arrays."""
        self.names = [b.name for b in self.bodies]
        self.positions = np.array([b.position for b in self.bodies], dtype=float)
        self.velocities = np.array([b.velocity for b in self.bodies], dtype=float)
        self.masses = np.array([b.mass for b in self.bodies], dtype=float)
        # Test particles are pulled by gravity but don't pull (see body.py).
        self.gravity_masses = np.where(
            [b.is_test_particle for b in self.bodies], 0.0, self.masses
        )
        self.acc = accelerations(self.positions, self.gravity_masses)

        # The two lanes (see the top of this file).
        in_swarm = np.array([bool(b.swarm) for b in self.bodies])
        if in_swarm.any() and np.any(self.gravity_masses[in_swarm]):
            raise ValueError("Swarm members must be test particles (mass 0)")
        self.fast = np.flatnonzero(~in_swarm)
        self.slow = np.flatnonzero(in_swarm)
        # The Sun = the heaviest body (for the relativity correction).
        self.sun = int(np.argmax(self.gravity_masses))
        self._sun_in_fast = int(np.flatnonzero(self.fast == self.sun)[0]) if self.sun in self.fast else None
        self.slow_every = max(1, round(SLOW_LANE_STEP / self.dt))  # fast steps per slow step
        self._fast_steps_done = 0
        self.slow_lag = 0.0          # seconds the slow lane is behind (see slow_lane_lag)
        # False once a body has been destroyed in a collision. Only experiments
        # (experiments.py) can cause that; the real Solar System has none.
        self.alive = np.ones(len(self.bodies), dtype=bool)

    def add_body(self, body: Body):
        """
        The way to bring new objects in: asteroids, comets, a rogue star...
        Can be called before running or in the middle of a run.
        """
        if body.name in self.names:
            raise ValueError(f"A body called {body.name!r} already exists")
        self.sync_bodies()  # save the current state before rebuilding the arrays
        self.bodies.append(body)
        self._pack()

    def index(self, name):
        return self.names.index(name)

    def set_dt(self, dt):
        """Change the time step mid-run (e.g. finer steps during a close flyby).
        The slow lane keeps how far behind it is, in seconds."""
        lag = self.slow_lag
        self.dt = float(dt)
        self.slow_every = max(1, round(SLOW_LANE_STEP / self.dt))
        self._fast_steps_done = min(round(lag / self.dt), self.slow_every - 1)
        self.slow_lag = self._fast_steps_done * self.dt

    def load_state(self, bodies, time):
        """
        "Time travel": replace every position and velocity with those of
        `bodies` (the SAME bodies in the same order, e.g. rebuilt from NASA
        data for another date) and set the clock to `time` seconds.
        """
        if [b.name for b in bodies] != self.names:
            raise ValueError("load_state needs exactly the same bodies, in the same order")
        self.positions = np.array([b.position for b in bodies], dtype=float)
        self.velocities = np.array([b.velocity for b in bodies], dtype=float)
        self.alive[:] = True
        self.time = float(time)
        self._fast_steps_done = 0
        self.slow_lag = 0.0
        self.move_to_center_of_mass()   # same convention as at start-up (see below)

    def move_to_center_of_mass(self):
        """
        Shift positions and velocities so the balance point of OUR bodies
        sits still at the origin.

        PHYSICS: NASA gives coordinates relative to the balance point of the
        WHOLE Solar System. If we only simulate Sun + Earth, Jupiter is
        missing. NASA's Sun is moving a little (Jupiter tugs it at about
        13 m/s), and nothing in our mini-universe explains that motion, so
        the whole pair would slowly drift off. Removing the centre-of-mass
        motion fixes it: total momentum becomes exactly zero.
        """
        m = self.gravity_masses[:, None]
        total = self.gravity_masses.sum()
        com_pos = (m * self.positions).sum(axis=0) / total
        com_vel = (m * self.velocities).sum(axis=0) / total
        self.positions -= com_pos
        self.velocities -= com_vel
        self.acc = accelerations(self.positions, self.gravity_masses)

    # ----------------------------------------------------------------- run
    def _accel(self, pos):
        acc = accelerations(pos, self.gravity_masses)
        if self.relativity:
            acc += self._relativity(pos, self.velocities, self.sun)
        return acc

    def _relativity(self, pos, vel, sun):
        """
        Einstein's correction (physics.py). It needs VELOCITIES, but the
        integrator only hands us positions, so we use the velocities from the
        start of the step. The correction is ~1/15,000,000 of the Sun's
        pull, so using a velocity that is one step old changes it by a
        negligible amount (this is the usual trick in simple codes).
        """
        return relativity_correction(pos, vel, sun, G * self.gravity_masses[self.sun])

    def step(self, n_steps=1):
        """Advance the simulation by n_steps * dt seconds."""
        if self.slow.size == 0:
            # Everyone in the fast lane: the simple, original loop.
            for _ in range(n_steps):
                self.positions, self.velocities, self.acc = self.integrator(
                    self.positions, self.velocities, self.acc, self._accel, self.dt
                )
                self.time += self.dt
            return

        f = self.fast
        gm_fast = self.gravity_masses[f]

        def accel_fast(pos):
            acc = accelerations(pos, gm_fast)
            if self.relativity and self._sun_in_fast is not None:
                acc += self._relativity(pos, self.velocities[f], self._sun_in_fast)
            return acc

        for _ in range(n_steps):
            pos, vel, acc = self.integrator(
                self.positions[f], self.velocities[f], self.acc[f], accel_fast, self.dt
            )
            self.positions[f], self.velocities[f], self.acc[f] = pos, vel, acc
            self.time += self.dt
            self._fast_steps_done += 1
            if self._fast_steps_done == self.slow_every:
                self._step_slow_lane()
                self._fast_steps_done = 0
        self.slow_lag = self._fast_steps_done * self.dt

    def slow_lane_lag(self):
        """How far (seconds) the slow lane is behind the fast lane right now (< 1 day)."""
        return self.slow_lag

    def _step_slow_lane(self, h=None):
        """
        One velocity Verlet step of length h for the swarm, done when the fast
        lane has just reached the END of that step. So the kicks use the
        planets' pull at the start (stored in self.acc) and at the end (now).
        h defaults to one slow-lane day.
        """
        s = self.slow
        h = self.slow_every * self.dt if h is None else h
        sources = np.flatnonzero(self.gravity_masses)
        half_vel = self.velocities[s] + 0.5 * h * self.acc[s]           # kick (old pull)
        self.positions[s] += h * half_vel                                 # drift
        self.acc[s] = accelerations_from(self.positions[s], self.positions[sources],
                                         self.gravity_masses[sources])    # new pull
        self.velocities[s] = half_vel + 0.5 * h * self.acc[s]            # kick (new pull)

    def sync_bodies(self):
        """Copy the live arrays back into the Body objects."""
        for i, b in enumerate(self.bodies):
            b.position = self.positions[i].copy()
            b.velocity = self.velocities[i].copy()

    # ------------------------------------------------------------- checks
    def energy(self):
        return total_energy(self.positions, self.velocities, self.gravity_masses)

    def momentum(self):
        return total_momentum(self.velocities, self.gravity_masses)

    def angular_momentum(self):
        return total_angular_momentum(self.positions, self.velocities, self.gravity_masses)
