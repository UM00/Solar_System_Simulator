// trails.js - orbit trails showing about the last TWO orbits of each body
// (or the full history), the same rules as trails.py:
//   - a point every 1/180 of the body's orbit (period from Kepler's third
//     law, worked out in Python), stamped with the SIMULATED time;
//   - points older than 2 orbits are dropped.
//
// Trails follow the DRAWN position, so a moon's trail spirals around its
// planet as both move on.
//
// FADING (Phase 2): every point keeps its time stamp, and a small shader
// (looks.trailMaterial) fades it with its age, so a trail is bright at the
// body and dissolves behind it, like a comet's tail. The graphics card does
// this for every point each frame; JavaScript only updates "now".
//
// Unlike VPython's tubes, WebGL lines are always 1 pixel wide at any distance,
// so trails.py's "perspective in reverse" width trick isn't needed here.
//
// FAST APPENDS: each trail is one big preallocated buffer. New points go at
// the end; old ones are skipped by moving the START of the drawn range.
// Only when the buffer is full are the live points copied back to the
// front (once in a while, not every point).

import * as THREE from 'three';
import { trailMaterial } from './looks.js';

const POINTS_PER_ORBIT = 180;
const ORBITS_SHOWN = 2;
const HISTORY_CAP = 20000;
const DAY = 86400;

class Trail {
  constructor(color, period, group) {
    this.period = period;
    this.every = period / POINTS_PER_ORBIT;
    this.next = 0;
    this.start = 0;     // first live point
    this.end = 0;       // one past the last point
    this.geometry = new THREE.BufferGeometry();
    this.allocate(2 * (POINTS_PER_ORBIT * ORBITS_SHOWN + 8));
    const c = new THREE.Color().setRGB(color[0], color[1], color[2], THREE.SRGBColorSpace);
    this.material = trailMaterial(c);
    this.material.uniforms.span.value = ORBITS_SHOWN * period / DAY;
    this.line = new THREE.Line(this.geometry, this.material);
    this.line.frustumCulled = false;   // its bounding box changes every point; just always draw it
    group.add(this.line);
  }

  allocate(size) {
    // (Re)create the buffers, keeping the live points.
    const pos = new Float32Array(size * 3);
    const stamp = new Float32Array(size);
    if (this.positions) {
      pos.set(this.positions.array.subarray(this.start * 3, this.end * 3));
      stamp.set(this.stamps.array.subarray(this.start, this.end));
      this.end -= this.start; this.start = 0;
    }
    this.capacity = size;
    this.positions = new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage);
    this.stamps = new THREE.BufferAttribute(stamp, 1).setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute('position', this.positions);
    this.geometry.setAttribute('stamp', this.stamps);
  }

  add(p, t, fullHistory) {
    if (t < this.next) return;
    this.next = t + this.every;
    if (this.end === this.capacity) {
      if (fullHistory && this.capacity < HISTORY_CAP) {
        this.allocate(Math.min(this.capacity * 2, HISTORY_CAP));
      } else {
        // Copy the live points to the front (in history mode at the cap: keep the newest half).
        const from = this.start > 0 ? this.start : this.end - Math.floor((this.end - this.start) / 2);
        this.positions.array.copyWithin(0, from * 3, this.end * 3);
        this.stamps.array.copyWithin(0, from, this.end);
        this.end -= from; this.start = 0;
      }
    }
    this.positions.array.set([p.x, p.y, p.z], this.end * 3);
    this.stamps.array[this.end] = t / DAY;
    this.end++;
    if (!fullHistory) this.trim(t);
    this.positions.needsUpdate = true;
    this.stamps.needsUpdate = true;
    this.geometry.setDrawRange(this.start, this.end - this.start);
  }

  trim(t) {
    const oldest = (t - ORBITS_SHOWN * this.period) / DAY;
    while (this.start < this.end && this.stamps.array[this.start] < oldest) this.start++;
    this.geometry.setDrawRange(this.start, this.end - this.start);
  }

  clear() { this.start = this.end = 0; this.next = 0; this.geometry.setDrawRange(0, 0); }
}

export class Trails {
  constructor(scene) {
    this.group = new THREE.Group();
    scene.add(this.group);
    this.trails = new Map();
    this.fullHistory = false;
  }
  add(name, color, period) { this.trails.set(name, new Trail(color, period, this.group)); }
  update(bodies, t) {
    for (const [name, trail] of this.trails) {
      const b = bodies.get(name);
      if (b && b.visible) trail.add(b.pos, t, this.fullHistory);
      trail.material.uniforms.now.value = t / DAY;
    }
  }
  setVisible(on) { this.group.visible = on; }
  setFullHistory(on, t) {
    this.fullHistory = on;
    for (const tr of this.trails.values()) {
      // Full history: old parts stay faintly visible instead of fading out.
      tr.material.uniforms.faintest.value = on ? 0.3 : 0.06;
      if (!on) tr.trim(t);
    }
  }
  clear() { for (const tr of this.trails.values()) tr.clear(); }
  remove(name) {
    const tr = this.trails.get(name);
    if (!tr) return;
    tr.line.removeFromParent();
    tr.geometry.dispose();
    tr.material.dispose();
    this.trails.delete(name);
  }
}
