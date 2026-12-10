// light.js - light curves (see transits.py): a live graph of a star's
// brightness, and the telescope that looks at the system from Earth.
//
// Python does the measuring (transits.LightMeter). This file only draws.

import * as THREE from 'three';

const DAY = 86400;
const SECONDS_SHOWN = 20;        // the graph shows what the last 20 real seconds simulated
const MAX_POINTS = 8000;

// ---------------------------------------------------------------- the graph
export class LightGraph {
  constructor(box) {
    this.box = box;
    this.canvas = box.querySelector('canvas');
    this.points = [];            // [time, brightness]; brightness null = don't draw a line across here
    this.on = false;
    this.depth = 0;              // the deepest dip any one planet makes (0.01 = 1%)
  }

  // state: {on, depth, reset} from Python.
  set(state, starName) {
    if (!state.on || !this.on || state.reset) this.points.length = 0;
    this.on = state.on;
    this.depth = state.depth || 0;
    this.box.hidden = !this.on;
    if (this.on) this.box.querySelector('#light-title').textContent = `Brightness of ${starName}, seen from Earth`;
  }

  add(points) {
    if (!this.on) return;
    for (const p of points) this.points.push(p);
    if (this.points.length > MAX_POINTS) this.points.splice(0, this.points.length - MAX_POINTS * 0.75);
  }

  draw(now, daysPerSecond) {
    if (!this.on) return;
    const c = this.canvas, g = c.getContext('2d');
    const ratio = Math.min(devicePixelRatio, 2), w = c.clientWidth, h = c.clientHeight;
    if (c.width !== Math.round(w * ratio)) { c.width = Math.round(w * ratio); c.height = Math.round(h * ratio); }
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, w, h);
    const left = 58, right = w - 8, top = 8, bottom = h - 20;
    const span = SECONDS_SHOWN * daysPerSecond * DAY, start = now - span;

    const shown = this.points.filter((p) => p[0] >= start);
    const values = shown.map((p) => p[1]).filter((v) => v !== null);
    // Two planets crossing together dip deeper than either alone: make room.
    const low = Math.min(1 - 1.3 * this.depth, values.reduce((a, b) => Math.min(a, b), 1) - 0.15 * this.depth);
    const high = 1 + 0.12 * (1 - low);
    const X = (t) => left + (t - start) / span * (right - left);
    const Y = (f) => bottom - (f - low) / (high - low) * (bottom - top);

    // Grid: full light, and evenly spaced steps below it.
    g.font = '11px "Segoe UI", sans-serif';
    g.lineWidth = 1;
    const step = niceStep((1 - low) / 3);
    const digits = Math.max(1, -Math.floor(Math.log10(100 * step)));
    g.textAlign = 'right'; g.textBaseline = 'middle';
    for (let f = 1; f > low; f -= step) {
      g.strokeStyle = 'rgba(140,170,255,0.16)';
      g.beginPath(); g.moveTo(left, Y(f)); g.lineTo(right, Y(f)); g.stroke();
      g.fillStyle = '#9aa6c2';
      g.fillText(`${(100 * f).toFixed(digits)}%`, left - 6, Y(f));
    }
    g.textBaseline = 'alphabetic'; g.textAlign = 'left';
    const ago = span < 2 * DAY ? `${(span / 3600).toFixed(1)} hours ago` : `${(span / DAY).toFixed(1)} days ago`;
    g.fillText(ago, left, h - 5);
    g.textAlign = 'right';
    g.fillText('now', right, h - 5);

    // The curve.
    g.strokeStyle = '#ffd9a8'; g.lineWidth = 1.6; g.lineJoin = 'round';
    g.beginPath();
    let pen = false;
    for (const [t, f] of shown) {
      if (f === null) { pen = false; continue; }
      if (pen) g.lineTo(X(t), Y(f)); else g.moveTo(X(t), Y(f));
      pen = true;
    }
    g.stroke();

    const last = values.length ? values[values.length - 1] : null;
    this.box.querySelector('#light-now').textContent = last === null ? '' : `${(100 * last).toFixed(3)}%`;
    // Mostly breaks: the planets move too far between two measurements.
    const breaks = shown.length - values.length;
    this.box.querySelector('#light-note').textContent =
      shown.length > 20 && breaks > 0.4 * values.length ? 'Time runs too fast to catch the dips: slow down.' : '';
  }
}

// 1, 2 or 5 times a power of ten: round numbers for the grid.
function niceStep(x) {
  if (!(x > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(x));
  return p * (x / p < 1.5 ? 1 : x / p < 3.5 ? 2 : x / p < 7.5 ? 5 : 10);
}

// ---------------------------------------------------------------- the telescope
// Looks at the star from Earth's direction, with every body at its TRUE size.
// (Elsewhere planets are drawn enlarged so you can find them: that would turn
// a 1% dip into an eclipse.) The camera stands 20 times farther out than the
// outermost planet with a very narrow view: from nearer, a planet would look
// bigger than it should, because it's closer to us than its star is.
export class Telescope {
  // extras(): other 3D objects to hide meanwhile (trails, distant stars, rings).
  constructor(camera, solar, extras) {
    this.camera = camera;
    this.solar = solar;
    this.extras = extras;
    this.on = false;
  }

  enter(toEarth) {
    if (this.on || !this.solar.order.length) return;
    this.star = this.solar.order.find((b) => b.info.star);
    if (!this.star) return;
    this.on = true;
    this.toEarth = new THREE.Vector3(...toEarth);
    let farthest = 0;
    for (const b of this.solar.order) farthest = Math.max(farthest, b.pos.distanceTo(this.star.pos));
    this.distance = 20 * farthest;
    this.fov = this.camera.fov;
    this.hidden = [];
    const hide = (o) => { if (o.visible) { o.visible = false; this.hidden.push(o); } };
    for (const b of this.solar.order) {
      b.mesh.scale.setScalar(b.info.trueRadius);
      for (const child of b.pivot.children) if (child !== b.mesh) hide(child);     // the star's glow
    }
    for (const o of this.extras()) hide(o);
    this.star.label.style.visibility = 'hidden';       // its name would cover the planet
    this.camera.fov = 2 * THREE.MathUtils.radToDeg(Math.atan(3.2 * this.star.info.trueRadius / this.distance));
    this.camera.updateProjectionMatrix();
  }

  // Every frame: the star wobbles as its planets pull on it, so keep aiming at it.
  aim() {
    this.camera.position.copy(this.star.pos).addScaledVector(this.toEarth, this.distance);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this.star.pos);
  }

  leave() {
    if (!this.on) return;
    this.on = false;
    for (const b of this.solar.order) b.mesh.scale.setScalar(b.info.radius);
    for (const o of this.hidden) o.visible = true;
    this.star.label.style.visibility = '';
    this.camera.fov = this.fov;
    this.camera.updateProjectionMatrix();
  }
}
