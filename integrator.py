"""
integrator.py - moving time forward by one small step `dt`.

WHAT AN INTEGRATOR DOES
-----------------------
Gravity tells us the ACCELERATION right now. To find where everything will be
later, we take many small steps:

    acceleration --(changes)--> velocity --(changes)--> position

How you take that step matters a lot. Both methods below cost about the same
per step (one gravity calculation), but they behave very differently over
thousands of orbits.

Every integrator here has the same signature, so you can swap them freely:

    new_pos, new_vel, new_acc = step(pos, vel, acc, accel_func, dt)

`acc` is the acceleration at the CURRENT positions. It is passed in and
returned so we never compute gravity twice for the same positions.
"""


def forward_euler_step(pos, vel, acc, accel_func, dt):
    """
    The method from your Chapter 3 notebook. Kept here so you can compare.

        position += velocity     * dt   (uses the OLD velocity)
        velocity += acceleration * dt

    WHY IT FAILS FOR ORBITS: each step moves the body in a straight line along
    its current direction. A straight line tangent to a circle always ends up
    slightly OUTSIDE the circle. So every step adds a sliver of energy, and the
    orbit spirals outward forever. Smaller dt slows this down but never stops it.
    """
    new_pos = pos + vel * dt
    new_vel = vel + acc * dt
    new_acc = accel_func(new_pos)
    return new_pos, new_vel, new_acc


def velocity_verlet_step(pos, vel, acc, accel_func, dt):
    """
    Velocity Verlet, also called "leapfrog" or "kick-drift-kick" (Chapter 5 of the book).

        1. KICK  : half a step of velocity change, using the current force
        2. DRIFT : a full step of motion, at that halfway velocity
        3.         recompute gravity at the new positions
        4. KICK  : the other half of the velocity change, using the NEW force

    WHY IT WORKS: the force is "shared" between the start and the end of the
    step, so the method is time-symmetric. Run it backwards and you retrace
    your path exactly. That makes it SYMPLECTIC: its energy error does not
    pile up, it just wobbles slightly up and down forever. Orbits stay closed
    for millions of steps. That's why real planetary simulators use this
    family of methods.
    """
    half_vel = vel + 0.5 * dt * acc       # 1. kick
    new_pos = pos + dt * half_vel         # 2. drift
    new_acc = accel_func(new_pos)         # 3. new forces
    new_vel = half_vel + 0.5 * dt * new_acc  # 4. kick
    return new_pos, new_vel, new_acc


def rk4_step(pos, vel, acc, accel_func, dt):
    """
    Classic 4th-order Runge-Kutta (RK4), the workhorse of science and
    engineering. It "scouts ahead": it measures the slope (velocity and
    acceleration) at the start, twice at the middle and once at the end of
    the step, then moves with a weighted average (1, 2, 2, 1) / 6.

    VERY ACCURATE PER STEP: the error shrinks with dt^4 (halve the step and
    the error drops 16x; Verlet's drops 4x). But it is NOT symplectic: the
    tiny energy error always leans the same way, so over thousands of orbits
    it piles up and orbits slowly shrink or grow. Great for a short, precise
    run; wrong tool for millions of years.

    Cost: 4 gravity calculations per step (Verlet: 1).
    """
    k1v, k1a = vel, acc
    k2v = vel + 0.5 * dt * k1a
    k2a = accel_func(pos + 0.5 * dt * k1v)
    k3v = vel + 0.5 * dt * k2a
    k3a = accel_func(pos + 0.5 * dt * k2v)
    k4v = vel + dt * k3a
    k4a = accel_func(pos + dt * k3v)
    new_pos = pos + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    new_vel = vel + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a)
    return new_pos, new_vel, accel_func(new_pos)


# Yoshida's numbers (1990). w1 + w0 + w1 = 1, so the three sub-steps add up
# to one full step. w0 is NEGATIVE: the middle sub-step runs time BACKWARDS.
_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))     # = +1.3512...
_W0 = -(2.0 ** (1.0 / 3.0)) * _W1          # = -1.7024...


def yoshida4_step(pos, vel, acc, accel_func, dt):
    """
    Yoshida's 4th-order method: the best of both worlds.

    It is just THREE Verlet steps in a row, of lengths
        1.35 dt,  -1.70 dt (backwards in time!),  1.35 dt
    which add up to dt. Each Verlet step makes a small error; with these
    exact lengths the errors of the three cancel, up to dt^4. Because it is
    built only from Verlet steps (each of them symplectic), the result is
    symplectic too: 4th-order accuracy like RK4, AND energy that never drifts.
    Research codes (e.g. for planetary systems over billions of years) use
    this family of methods.

    Cost: 3 gravity calculations per step.
    """
    for w in (_W1, _W0, _W1):
        pos, vel, acc = velocity_verlet_step(pos, vel, acc, accel_func, w * dt)
    return pos, vel, acc


# Lets check_accuracy.py (and the Physics lab) pick an integrator by name.
INTEGRATORS = {
    "verlet": velocity_verlet_step,
    "euler": forward_euler_step,
    "rk4": rk4_step,
    "yoshida4": yoshida4_step,
}
# Names for the sidebar menu, and gravity calculations per step (the "cost").
INTEGRATOR_LABELS = {
    "verlet": "Velocity Verlet (default)",
    "yoshida4": "Yoshida, 4th order",
    "rk4": "Runge-Kutta 4 (RK4)",
    "euler": "Forward Euler (spirals out!)",
}
FORCE_CALLS_PER_STEP = {"verlet": 1, "euler": 1, "rk4": 4, "yoshida4": 3}
