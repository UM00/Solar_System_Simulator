// player.js - plays back the recorded year (record_demo.py) on the website.
//
// The drawing is the app's own: bodies.js (globes, maps, rings, labels),
// camera.js (the flying camera), trails.js and looks.js, imported straight
// from the web/ folder. Only the SOURCE of the positions differs: here they
// come from a recording instead of from Python over a WebSocket.

import * as THREE from 'three';
import { SolarBodies, srgb } from '../../../web/bodies.js';
import { FlyCamera } from '../../../web/camera.js';
import { Trails } from '../../../web/trails.js';
import { dotMaterial, setAnisotropy } from '../../../web/looks.js';

const HOUR = 3600;
const WARM_UP_DAYS = 120;        // trails are drawn in for this many days before playing starts
const TRAIL_STEP_HOURS = 1;      // trail points at least this often, so fast moons' paths stay round

// A smooth curve through 4 saved points (Catmull-Rom spline): at t = 0 it is
// exactly at p1, at t = 1 exactly at p2, and in between it bends the way p0
// and p3 say the path is bending. So a moon saved 20 times an orbit still
// moves on a round path, not a polygon.
function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t;
  return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
}

export async function startDemo({ canvas, labels, base, onTime, isActive }) {
  const [meta, buffer] = await Promise.all([
    fetch(`${base}demo/demo.json`).then((r) => r.json()),
    fetch(`${base}demo/demo.bin`).then((r) => r.arrayBuffer()),
  ]);
  const data = new Float32Array(buffer);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  setAnisotropy(renderer.capabilities.getMaxAnisotropy());
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(60, 1, 1e-4, 2e5);
  const fly = new FlyCamera(camera, canvas, { isActive });
  scene.add(new THREE.AmbientLight(0xffffff, 0.12));
  const sunLight = new THREE.PointLight(0xffffff, 2.6, 0, 0);
  scene.add(sunLight);

  // Background stars on a huge sphere that moves with the camera (as in the app).
  const sky = new THREE.Group();
  {
    const n = 3000, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const v = new THREE.Vector3().randomDirection().multiplyScalar(5e4);
      pos.set([v.x, v.y, v.z], i * 3);
      const b = 0.35 + 0.65 * Math.random() ** 3;
      col.set([b, b, b * (0.9 + 0.2 * Math.random())], i * 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const stars = new THREE.Points(g, new THREE.PointsMaterial({ size: 1.6, sizeAttenuation: false, vertexColors: true }));
    stars.frustumCulled = false;
    sky.add(stars);
  }
  scene.add(sky);

  const trails = new Trails(scene);
  const solar = new SolarBodies(scene, trails, labels, { textureUrl: (u) => base + u });
  for (const info of meta.bodies) solar.add(info);
  solar.loadMaps();

  // The asteroid belt and Jupiter's trojans: one cloud of dots each.
  const swarms = [];
  let offset = 0;
  for (const s of meta.swarms) {
    const geometry = new THREE.BufferGeometry();
    const positions = new THREE.BufferAttribute(new Float32Array(s.count * 3), 3).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('position', positions);
    geometry.setAttribute('alive', new THREE.BufferAttribute(new Float32Array(s.count).fill(1), 1));
    const points = new THREE.Points(geometry, dotMaterial(srgb(s.color), 2.2 * renderer.getPixelRatio()));
    points.frustumCulled = false;
    scene.add(points);
    swarms.push({ ...s, offset, positions });
    offset += s.count;
  }
  const totalDots = offset;

  // ------------------------------------------------------------ where everything is at hour h
  function place(h, withAsteroids = true) {
    for (const b of solar.order) {
      const { everyHours: k, offset: o, samples } = b.info;
      const u = h / k, i = Math.min(Math.floor(u), samples - 2), t = u - i;
      const at = (j) => o + 3 * Math.max(0, Math.min(samples - 1, j));
      const a = at(i - 1), p = at(i), q = at(i + 1), c = at(i + 2);
      b.pos.set(
        catmullRom(data[a], data[p], data[q], data[c], t),
        catmullRom(data[a + 1], data[p + 1], data[q + 1], data[c + 1], t),
        catmullRom(data[a + 2], data[p + 2], data[q + 2], data[c + 2], t),
      );
    }
    solar.orientAll(h * HOUR);
    sunLight.position.copy(solar.sunPos);
    if (!withAsteroids) return;
    // Asteroids: a straight slide between two saves (they move ~2 degrees in 10 days).
    const u = Math.min(h / meta.swarmEveryHours, meta.swarmFrames - 1.000001);
    const i = Math.floor(u), t = u - i;
    const f0 = meta.swarmOffset + 3 * totalDots * i, f1 = f0 + 3 * totalDots;
    for (const s of swarms) {
      const arr = s.positions.array;
      for (let j = 0; j < 3 * s.count; j++) {
        const k = 3 * s.offset + j;
        arr[j] = data[f0 + k] + (data[f1 + k] - data[f0 + k]) * t;
      }
      s.positions.needsUpdate = true;
    }
  }

  // Draw the trails in by stepping quickly through the first days (no picture needed).
  function warmUp(fromHour, toHour) {
    trails.clear();
    for (let h = fromHour; h <= toHour; h += TRAIL_STEP_HOURS) {
      place(h, false);
      trails.update(solar.bodies, h * HOUR);
    }
  }

  // ------------------------------------------------------------ the camera's starting point
  let hour = WARM_UP_DAYS * 24;
  warmUp(0, hour);
  place(hour);
  const home = solar.homeDistance(camera.fov) * 0.2;        // closer than the app: out to Jupiter and its trojans
  fly.setHome(new THREE.Vector3(0, -0.5, -1).normalize().multiplyScalar(-home), new THREE.Vector3());
  fly.jumpHome();

  const state = { daysPerSecond: 6, paused: matchMedia('(prefers-reduced-motion: reduce)').matches };

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // On a wide screen the headline sits on the left, so draw the scene's middle
    // a little to the right of the screen's middle (shift the picture, not the camera).
    if (w > 900) camera.setViewOffset(w, h, -0.16 * w, 0, w, h);
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  // Only draw while the demo is on screen: no work for the graphics card while you read further down.
  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);

  let last = performance.now();
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.25);
    last = now;
    if (visible) {
      if (!state.paused) {
        const from = hour;
        hour += state.daysPerSecond * 24 * dt;
        if (hour >= meta.hours) {                   // the year is over: start again
          hour = WARM_UP_DAYS * 24;
          warmUp(0, hour);
        } else {
          // At 6 days/s one frame covers ~2.4 hours: add the trail points in between too.
          for (let h = from + TRAIL_STEP_HOURS; h < hour; h += TRAIL_STEP_HOURS) {
            place(h, false);
            trails.update(solar.bodies, h * HOUR);
          }
        }
        place(hour);
        trails.update(solar.bodies, hour * HOUR);
      }
      fly.update(dt, solar.order);
      sky.position.copy(camera.position);
      solar.placeLabels(camera, canvas.clientWidth, canvas.clientHeight);
      renderer.render(scene, camera);
      onTime(new Date(Date.parse(meta.startDate + 'T00:00:00Z') + hour * HOUR * 1000));
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  return {
    state,
    bodies: meta.bodies.map((b) => b.name),
    follow(name) { const b = solar.bodies.get(name); if (b) fly.follow(b); },
    overview() { fly.goHome(); },
    // For automated tests: a read-only peek.
    peek: () => ({ hour, bodies: solar.order.length, earthMap: !!solar.bodies.get('Earth').mapTexture }),
  };
}
