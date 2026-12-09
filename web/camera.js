// camera.js - the free-flying "spaceship" camera, ported from camera.py.
//
// Same controls and the same physics of flight as the VPython view:
//   W/S forward/back, A/D left/right, E or Space / Q up/down, arrows turn,
//   hold the LEFT mouse button to steer toward the pointer, wheel = short
//   thrust bursts, Shift = 5x faster.
//
// INERTIA: keys set a TARGET velocity; the real velocity eases toward it,
//     velocity += (target - velocity) * (1 - exp(-dt / glide))
// (exponential smoothing), so the camera coasts instead of stopping dead.
// AUTOMATIC SPEED: top speed is proportional to the distance to the NEAREST
// surface, so you creep near a planet and race through empty space.
// See camera.py for the full explanation; only the drawing library differs.

import * as THREE from 'three';

const WORLD_UP = new THREE.Vector3(0, 1, 0);
const MAX_PITCH = THREE.MathUtils.degToRad(89);
const TURN_SPEED = THREE.MathUtils.degToRad(55);
const TURN_SMOOTHING = 0.2;
const STEER_GAIN = 2.0;
const STEER_DEADZONE = 0.03;
const SHIFT_BOOST = 5.0;
const WHEEL_BOOST = 1.5;       // see camera.py: kept modest, wheel thrust compounds
const WHEEL_PULSE = 0.12;      // seconds of thrust per wheel click (like a short PageUp press)
const MIN_SPEED_DISTANCE = 0.02;
const FLIGHT_TIME = 0.55;

const MOVE_KEYS = new Set(['w', 's', 'a', 'd', 'e', 'q', ' ']);
const TURN_KEYS = new Set(['arrowleft', 'arrowright', 'arrowup', 'arrowdown']);

const ease = (dt, tau) => (tau > 0 ? 1 - Math.exp(-dt / tau) : 1);
const wrap = (a) => ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;

export class FlyCamera {
  // isActive(): whether keys and the wheel steer the camera right now. The app's
  // camera always listens; the website's demo only after you click into it, so
  // the wheel still scrolls the page and the arrow keys still work there.
  constructor(camera, element, { isActive = () => true } = {}) {
    this.camera = camera;
    this.isActive = isActive;
    this.pos = new THREE.Vector3(0, 0, 10);
    this.yaw = -Math.PI / 2;
    this.pitch = 0;
    this.vel = new THREE.Vector3();
    this.yawRate = 0;
    this.pitchRate = 0;
    this.speedFactor = 1;
    this.glide = 0.45;
    this.steering = false;
    this.pointer = { x: 0, y: 0 };      // -1..1 across the view
    this.wheel = 0;                      // seconds of wheel thrust left (+ forward, - back)
    this.keys = new Set();
    this.target = null;                  // {pos: Vector3, radius} we ride along with
    this.targetLast = new THREE.Vector3();
    this.flight = null;
    this.home = { pos: new THREE.Vector3(0, 0, 10), look: new THREE.Vector3() };

    // Keys: ignore them while typing in a box of the sidebar.
    addEventListener('keydown', (e) => {
      if (e.target.closest && e.target.closest('input, select, textarea')) return;
      if (!this.isActive()) return;
      const k = e.key.toLowerCase();
      this.keys.add(k);
      if (MOVE_KEYS.has(k) || TURN_KEYS.has(k)) e.preventDefault();
    });
    addEventListener('keyup', (e) => this.keys.delete(e.key.toLowerCase()));
    addEventListener('blur', () => this.keys.clear());
    element.addEventListener('mousedown', (e) => { if (e.button === 0) this.steering = true; });
    addEventListener('mouseup', () => { this.steering = false; });
    element.addEventListener('mouseleave', () => { this.steering = false; });
    element.addEventListener('mousemove', (e) => {
      const r = element.getBoundingClientRect();
      this.pointer.x = ((e.clientX - r.left) / r.width) * 2 - 1;
      this.pointer.y = 1 - ((e.clientY - r.top) / r.height) * 2;
    });
    element.addEventListener('wheel', (e) => {
      if (!this.isActive()) return;
      e.preventDefault();
      this.wheel = (e.deltaY < 0 ? 1 : -1) * WHEEL_PULSE;
    }, { passive: false });
  }

  // ------------------------------------------------------------ directions
  forward() {
    const cp = Math.cos(this.pitch);
    return new THREE.Vector3(cp * Math.cos(this.yaw), Math.sin(this.pitch), cp * Math.sin(this.yaw));
  }
  right() { return new THREE.Vector3().crossVectors(this.forward(), WORLD_UP).normalize(); }
  up() { return new THREE.Vector3().crossVectors(this.right(), this.forward()); }

  anglesTowards(point) {
    const d = point.clone().sub(this.pos);
    if (d.lengthSq() === 0) return [this.yaw, this.pitch];
    d.normalize();
    return [Math.atan2(d.z, d.x), THREE.MathUtils.clamp(Math.asin(d.y), -MAX_PITCH, MAX_PITCH)];
  }

  // ------------------------------------------------------------ placement
  setHome(pos, look) { this.home = { pos: pos.clone(), look: look.clone() }; }
  jumpHome() {
    this.target = null; this.flight = null;
    this.pos.copy(this.home.pos);
    [this.yaw, this.pitch] = this.anglesTowards(this.home.look);
  }
  goHome() { this.target = null; this.startFlight({ goal: this.home.pos, look: this.home.look }); }

  follow(body) {
    // Park 8 radii away (from the side we're on), slightly above, looking at it.
    this.target = body;
    this.targetLast.copy(body.pos);
    const approach = this.pos.clone().sub(body.pos);
    if (approach.lengthSq() === 0) approach.copy(this.forward()).negate();
    approach.normalize();
    const offset = approach.multiplyScalar(8).add(WORLD_UP.clone().multiplyScalar(2.5)).multiplyScalar(body.radius);
    this.startFlight({ offset });
  }
  stopFollowing() { this.target = null; this.flight = null; }
  startFlight(f) { this.vel.set(0, 0, 0); this.yawRate = this.pitchRate = 0; this.flight = f; }

  // ------------------------------------------------------------ per frame
  update(dt, bodies) {
    const nearest = this.nearestSurface(bodies);
    const k = this.keys;
    const has = (key) => (k.has(key) ? 1 : 0);

    // 1. Ride along with the followed body.
    if (this.target) {
      this.pos.add(this.target.pos.clone().sub(this.targetLast));
      this.targetLast.copy(this.target.pos);
    }
    // Any flying input cancels an automatic flight: you take the controls.
    const flying = [...k].some((key) => MOVE_KEYS.has(key) || TURN_KEYS.has(key)) || this.steering || this.wheel;
    if (this.flight && flying) this.flight = null;

    // 2. Turning: a target turn rate, smoothed into the actual turn rate.
    let wantYaw = TURN_SPEED * (has('arrowright') - has('arrowleft'));
    let wantPitch = TURN_SPEED * (has('arrowup') - has('arrowdown'));
    if (this.steering) {
      // The pointer's ANGLE from the centre of the view (radians).
      const half = THREE.MathUtils.degToRad(this.camera.fov / 2);
      const sx = Math.atan(this.pointer.x * Math.tan(half) * this.camera.aspect);
      const sy = Math.atan(this.pointer.y * Math.tan(half));
      if (Math.abs(sx) > STEER_DEADZONE) wantYaw += STEER_GAIN * sx;
      if (Math.abs(sy) > STEER_DEADZONE) wantPitch += STEER_GAIN * sy;
    }
    const kt = ease(dt, TURN_SMOOTHING);
    this.yawRate += (wantYaw - this.yawRate) * kt;
    this.pitchRate += (wantPitch - this.pitchRate) * kt;
    this.yaw += this.yawRate * dt;
    this.pitch += this.pitchRate * dt;

    // 3. Thrust: a target velocity, smoothed into the actual velocity (inertia).
    const wheel = Math.sign(this.wheel) * WHEEL_BOOST;
    this.wheel = Math.sign(this.wheel) * Math.max(Math.abs(this.wheel) - dt, 0);
    const dir = this.forward().multiplyScalar(has('w') - has('s') + wheel)
      .add(this.right().multiplyScalar(has('d') - has('a')))
      .add(WORLD_UP.clone().multiplyScalar(Math.max(has('e'), has(' ')) - has('q')));
    let top = this.speedFactor * Math.max(nearest, MIN_SPEED_DISTANCE);
    if (k.has('shift')) top *= SHIFT_BOOST;
    const want = dir.multiplyScalar(top);
    this.vel.add(want.sub(this.vel).multiplyScalar(ease(dt, this.glide)));
    // Never let a coast carry us through a planet in one frame.
    const step = this.vel.clone().multiplyScalar(dt);
    if (step.length() > 0.5 * nearest) step.setLength(0.5 * nearest);
    this.pos.add(step);

    // 4. Automatic flight (Follow / Overview), if one is running.
    if (this.flight) this.fly(dt);

    this.pitch = THREE.MathUtils.clamp(this.pitch, -MAX_PITCH, MAX_PITCH);
    this.camera.position.copy(this.pos);
    this.camera.up.copy(WORLD_UP);
    this.camera.lookAt(this.pos.clone().add(this.forward()));
    return nearest;
  }

  fly(dt) {
    const f = this.flight;
    let goal, look;
    if (f.offset && this.target) {
      goal = this.target.pos.clone().add(f.offset);
      look = this.target.pos;
    } else {
      goal = f.goal; look = f.look;
    }
    const remaining = goal.clone().sub(this.pos);
    this.pos.add(remaining.clone().multiplyScalar(ease(dt, FLIGHT_TIME)));
    const [wy, wp] = this.anglesTowards(look);
    const a = ease(dt, FLIGHT_TIME * 0.6);
    this.yaw += wrap(wy - this.yaw) * a;
    this.pitch += (wp - this.pitch) * a;
    // "Close enough" is measured against the size of the view (goal to what it looks at),
    // not the distance from 0,0,0: another star system can be thousands of units out.
    const scale = f.offset ? f.offset.length() : Math.max(goal.distanceTo(look), 1e-9);
    if (remaining.length() < 0.005 * scale && Math.abs(wrap(wy - this.yaw)) < 0.01) this.flight = null;
  }

  nearestSurface(bodies) {
    let best = Infinity;
    for (const b of bodies) {
      if (!b.visible) continue;
      best = Math.min(best, b.pos.distanceTo(this.pos) - b.radius);
    }
    return Math.max(best, 1e-3);
  }
}
