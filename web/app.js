// app.js - the web view's main program (see web_view.py for the big picture).
//
//   1. Connect to Python over a WebSocket.
//   2. The first message ("init", JSON) describes every body: build the scene.
//   3. Every later message is one binary FRAME of positions: remember it.
//   4. requestAnimationFrame: once per screen refresh, move the bodies to the
//      latest frame, fly the camera, place the labels, and draw.
//
// Python never waits for the drawing and the drawing never waits for Python:
// each side runs at its own pace, and the browser always draws the newest
// positions it has.

import * as THREE from 'three';
import { FlyCamera } from './camera.js';
import { Trails } from './trails.js';
import {
  atmosphere, dotMaterial, loadTexture, nightLights, saturnRings, setAnisotropy, starMaterial, sunGlow,
} from './looks.js';

const FRAME_HEADER = 5;          // time, days/s, paused, body count, asteroid count (see web_view.frame_message)
const DOT_SIZE = 2.2;            // asteroid dot size, pixels
const DAY = 86400;
const STAR_COUNT = 3000;
const SKY_RADIUS = 5e4;          // the star background's distance (screen units)

// ---------------------------------------------------------------- renderer
const canvas = document.getElementById('view');
// logarithmicDepthBuffer: sizes here range from 0.012 (a small moon) to
// 3,000 units (the Solar System). A normal depth buffer can't tell what's in
// front over such a range and things flicker ("z-fighting"); a logarithmic
// one spreads its precision evenly over every power of ten.
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
setAnisotropy(renderer.capabilities.getMaxAnisotropy());
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);
const camera = new THREE.PerspectiveCamera(60, 1, 1e-4, 2e5);
const fly = new FlyCamera(camera, canvas);

// The Sun is the only real light, so planets get a day side and a night
// side. A little ambient light keeps the night side faintly visible.
scene.add(new THREE.AmbientLight(0xffffff, 0.12));
const sunLight = new THREE.PointLight(0xffffff, 2.6, 0, 0);   // decay 0: as bright at Neptune as at Mercury
scene.add(sunLight);

function resize() {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- stars
// Random background stars on a huge sphere that travels WITH the camera, so
// they look infinitely far away (you can never fly closer to them).
const sky = new THREE.Group();
let simpleStars;
{
  const pos = new Float32Array(STAR_COUNT * 3);
  const col = new Float32Array(STAR_COUNT * 3);
  for (let i = 0; i < STAR_COUNT; i++) {
    const v = new THREE.Vector3().randomDirection().multiplyScalar(SKY_RADIUS);
    pos.set([v.x, v.y, v.z], i * 3);
    const b = 0.35 + 0.65 * Math.random() ** 3;     // most stars faint, a few bright
    col.set([b, b, b * (0.9 + 0.2 * Math.random())], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  simpleStars = new THREE.Points(g, new THREE.PointsMaterial({ size: 1.6, sizeAttenuation: false, vertexColors: true }));
  simpleStars.frustumCulled = false;
  sky.add(simpleStars);
}
scene.add(sky);

// ---------------------------------------------------------------- state
const bodies = new Map();        // name -> {mesh, pivot, pos, radius, visible, info, label}
let order = [];                  // bodies in the order of the frame's numbers
let latest = null;               // newest frame (Float64Array)
let simTime = 0, daysPerSecond = 1, paused = false;
let startDate = null;
let labelsOn = true;
const trails = new Trails(scene);
const sphereGeometry = new THREE.SphereGeometry(1, 64, 32);
const labelLayer = document.getElementById('labels');

function srgb(c) { return new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace); }

let texturesOn = true;
const UP = new THREE.Vector3(0, 1, 0);

function buildScene(init) {
  startDate = new Date(init.startDate + 'Z');
  daysPerSecond = init.daysPerSecond;
  paused = init.paused;
  order = [];
  for (const info of init.bodies) addBody(info);
  if (texturesOn) loadMaps();
  // The camera is placed when the first frame of POSITIONS arrives (see frame()):
  // right now every body is still at 0,0,0.
  needsCamera = true;
  syncControls();
  buildPanels(init);
}

function addBody(info) {
  // pivot: moved to the body's position (holds the non-spinning parts: rings, air, glow).
  // mesh : the globe itself, turned to its real spin axis and spun (see orient()).
  const pivot = new THREE.Group();
  const material = info.star
    ? new THREE.MeshBasicMaterial({ color: srgb(info.color) })          // a star glows; nothing lights it
    : new THREE.MeshLambertMaterial({ color: srgb(info.color) });
  const mesh = info.craft ? spacecraft(material) : new THREE.Mesh(sphereGeometry, material);
  mesh.scale.setScalar(info.radius);
  pivot.add(mesh);
  scene.add(pivot);
  const axis = new THREE.Vector3(...info.spinAxis);
  const tilt = new THREE.Quaternion().setFromUnitVectors(UP, axis);   // for the rings: equator plane only
  const label = document.createElement('div');
  label.className = 'label' + (info.star ? ' star' : '');
  label.textContent = info.label || info.name;
  labelLayer.appendChild(label);
  const body = {
    info, pivot, mesh, label, axis, ref: new THREE.Vector3(...info.spinRef),
    plain: material.color.clone(), pos: pivot.position, radius: info.radius, visible: true, layers: [],
  };
  bodies.set(info.name, body);
  order.push(body);
  labelOrder = null;              // sort the labels again (see placeLabels)
  if (info.star) pivot.add(sunGlow(info.radius));
  if (info.rings) {
    body.rings = saturnRings(info.rings);
    body.rings.quaternion.copy(tilt);
    pivot.add(body.rings);
  }
  if (info.trailPeriod) trails.add(info.name, info.color, info.trailPeriod);
  $('follow').add(new Option(info.label || info.name, info.name));
  return body;
}

// The Mission planner's spacecraft: a small box with two solar wings and a dish.
// Not to scale (a real one is a few metres): like the planets, it's drawn big enough to see.
function spacecraft(material) {
  const craft = new THREE.Group();
  material.emissive = new THREE.Color(0.25, 0.25, 0.3);     // a little self-lit, so it shows on the night side too
  craft.add(new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), material));
  const wing = new THREE.MeshLambertMaterial({ color: 0x2a4d8f, emissive: 0x0a1630, side: THREE.DoubleSide });
  for (const side of [-1, 1]) {
    const panel = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 0.5), wing);
    panel.position.x = side * 1.05;
    craft.add(panel);
  }
  const dish = new THREE.Mesh(new THREE.ConeGeometry(0.45, 0.25, 24, 1, true), material);
  dish.position.y = 0.42;
  craft.add(dish);
  return craft;
}

// ---------------------------------------------------------------- planet maps (lazy)
// Each map is only fetched when the "Planet maps" box is on, and only for
// bodies that are in the scene. Python downloads it the first time (see
// web_view._texture). Until it arrives the body keeps its plain colour.
let mapsRequested = false;
function loadMaps() {
  if (mapsRequested) return;
  mapsRequested = true;
  for (const b of order) {
    const t = b.info.textures;
    if (t.map) {
      loadTexture(t.map).then((tex) => {
        b.mapTexture = tex;
        if (texturesOn) showMap(b, true);
      }).catch(() => {});
    }
    if (t.night) {     // Earth's city lights: a second globe, a hair bigger, added on top
      loadTexture(t.night).then((tex) => {
        const night = new THREE.Mesh(sphereGeometry, nightLights(tex));
        night.scale.setScalar(1.001);
        b.mesh.add(night);
        b.night = night; night.visible = texturesOn; b.layers.push(night);
      }).catch(() => {});
    }
    if (t.clouds) {    // clouds: white where the picture is bright, see-through where it is dark
      loadTexture(t.clouds, false).then((tex) => {
        const clouds = new THREE.Mesh(sphereGeometry, new THREE.MeshLambertMaterial({
          color: 0xffffff, alphaMap: tex, transparent: true, depthWrite: false,
        }));
        clouds.scale.setScalar(1.008);
        b.mesh.add(clouds);
        b.clouds = clouds; clouds.visible = texturesOn; b.layers.push(clouds);
      }).catch(() => {});
      // The air: a thin glowing shell, not spinning (child of the pivot).
      const air = new THREE.Mesh(sphereGeometry, atmosphere());
      air.scale.setScalar(b.radius * 1.03);
      b.pivot.add(air);
      b.air = air; air.visible = texturesOn; b.layers.push(air);
    }
  }
}

function showMap(b, on) {
  const m = b.mesh.material;
  if (b.mapTexture) {
    m.map = on ? b.mapTexture : null;
    m.color.copy(on ? new THREE.Color(1, 1, 1) : b.plain);
    m.needsUpdate = true;
  }
  for (const layer of b.layers) layer.visible = on;
}

function setTextures(on) {
  texturesOn = on;
  if (on) loadMaps();
  for (const b of order) showMap(b, on);
}

// ---------------------------------------------------------------- spin
// Which way a globe is turned. "Longitude 0" (the middle of its map) points
// along   ref turned by (phase0 + 360 deg x time / spin period)  about the
// spin axis, eastward. ref = the spring-equinox direction flattened onto the
// equator, so for EARTH phase0 = sidereal time (web_view.sidereal_angle) and
// the right half of the real globe is in daylight. A tidally locked moon with
// a map (our Moon) instead keeps longitude 0 pointed at its planet: the
// near side we always see from Earth.
const basis = new THREE.Matrix4();
const meridian = new THREE.Vector3(), east = new THREE.Vector3();
function orient(b) {
  const info = b.info;
  const parent = info.facesParent && bodies.get(info.parent);
  if (parent) {
    meridian.copy(parent.pos).sub(b.pos);
    meridian.addScaledVector(b.axis, -meridian.dot(b.axis));     // flatten onto the equator
    if (meridian.lengthSq() < 1e-20) meridian.copy(b.ref);
  } else {
    const angle = info.spinPhase0 + (info.rotationPeriod ? 2 * Math.PI * simTime / info.rotationPeriod : 0);
    meridian.copy(b.ref).applyAxisAngle(b.axis, angle % (2 * Math.PI));
  }
  meridian.normalize();
  // The globe's own axes: x -> longitude 0, y -> north pole, z = x cross y.
  east.crossVectors(meridian, b.axis);
  basis.makeBasis(meridian, b.axis, east);
  b.mesh.quaternion.setFromRotationMatrix(basis);
  // Clouds drift slowly over the ground (a gentle extra turn, for life; not real weather).
  if (b.clouds) b.clouds.rotation.y = (simTime / DAY) * 0.05;
}
let needsCamera = false;

function fitHome() {
  // Overview: back off along a downward-slanted line until every PLANET's orbit
  // fits. (Fitting every body let far-out comets like Hale-Bopp decide, and the
  // planets and the belt shrank to a blob in the middle: found in testing.)
  // Planets = bodies with no parent, not the Sun, at least Mercury's drawn size.
  const MERCURY = 0.2 * Math.sqrt(2439.7 / 6371);
  let farthest = 0;
  for (const b of order) {
    if (!b.info.parent && !b.info.star && b.radius >= MERCURY * 0.99) farthest = Math.max(farthest, b.pos.length());
  }
  if (!farthest) for (const b of order) farthest = Math.max(farthest, b.pos.length());
  const distance = 1.15 * farthest / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const dir = new THREE.Vector3(0, -0.5, -1).normalize();
  fly.setHome(dir.clone().multiplyScalar(-distance), new THREE.Vector3());
  fly.jumpHome();
}

function applyFrame(buffer) {
  if (!buffer || !order.length) return;
  // Part 1: 64-bit numbers (header + the bodies). Part 2: 32-bit asteroid positions.
  const head = new Float64Array(buffer, 0, FRAME_HEADER);
  const n = head[3], m = head[4];
  const f = new Float64Array(buffer, 0, FRAME_HEADER + 4 * n);
  if (m) updateSwarms(new Float32Array(buffer, 8 * (FRAME_HEADER + 4 * n), 4 * m), m);
  simTime = f[0]; daysPerSecond = f[1]; paused = f[2] > 0;
  // A spacecraft may be added mid-run: never read past the bodies this page knows about.
  for (let i = 0; i < Math.min(n, order.length); i++) {
    const b = order[i];
    const o = FRAME_HEADER + 3 * i;
    b.pos.set(f[o], f[o + 1], f[o + 2]);
    const alive = f[FRAME_HEADER + 3 * n + i] > 0;   // experiments can destroy bodies
    if (alive !== b.visible) { b.visible = alive; b.pivot.visible = alive; }
    if (b.info.star) sunLight.position.copy(b.pos);
  }
  // Turn the globes AFTER every position is known (the Moon looks at Earth's new position).
  for (const b of order) {
    orient(b);
    if (b.night) b.night.material.uniforms.sunPos.value.copy(sunLight.position);
    if (b.air) b.air.material.uniforms.sunPos.value.copy(sunLight.position);
  }
  trails.update(bodies, simTime);
}

// ---------------------------------------------------------------- asteroid swarms
// Each swarm (main belt, Jupiter trojans) is ONE Points object. Python sends
// all their positions in one block every frame, in the order of init.swarms.
const swarms = [];
function buildSwarms(list) {
  let offset = 0;
  const box = $('swarm-boxes');
  for (const s of list) {
    const geometry = new THREE.BufferGeometry();
    const positions = new THREE.BufferAttribute(new Float32Array(s.count * 3), 3).setUsage(THREE.DynamicDrawUsage);
    const alive = new THREE.BufferAttribute(new Float32Array(s.count).fill(1), 1).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('position', positions);
    geometry.setAttribute('alive', alive);
    const points = new THREE.Points(geometry, dotMaterial(srgb(s.color), DOT_SIZE * renderer.getPixelRatio()));
    points.frustumCulled = false;     // the belt surrounds the Sun: always (partly) in view
    scene.add(points);
    swarms.push({ ...s, offset, points, positions, alive });
    offset += s.count;
    // Its own tickbox in the Display section.
    const label = document.createElement('label');
    label.className = 'check';
    label.innerHTML = `<input type="checkbox" checked> ${s.label} (${s.count.toLocaleString('en')} asteroids)`;
    label.querySelector('input').onchange = (e) => {
      points.visible = e.target.checked;
      // Every swarm hidden? Then Python stops sending their positions at all.
      send({ cmd: 'swarms', value: swarms.some((w) => w.points.visible) });
    };
    box.appendChild(label);
  }
}

function updateSwarms(data, m) {
  // data: x,y,z of all m asteroids, then m alive flags (32-bit numbers).
  for (const s of swarms) {
    if (!s.points.visible) continue;
    s.positions.array.set(data.subarray(3 * s.offset, 3 * (s.offset + s.count)));
    s.alive.array.set(data.subarray(3 * m + s.offset, 3 * m + s.offset + s.count));
    s.positions.needsUpdate = true;
    s.alive.needsUpdate = true;
  }
}

// ---------------------------------------------------------------- the real sky (lazy)
// Nothing is loaded until "Real sky (NASA)" is ticked. Then Python prepares
// it (realsky.py, in a separate process; the first time it downloads NASA's
// map, ~30 s) and sends the 9,096 stars; the Milky Way picture is fetched
// from /sky/milkyway.jpg. Both live in the same camera-following "sky" group
// as the simple stars, which are hidden while the real sky is shown.
let realSky = null;
let realSkyWanted = false;
let glow = 1.0;

function realSkyMessage(msg) {
  const out = $('realsky-status');
  if (msg.state === 'loading') {
    out.textContent = `Preparing the real sky… ${Math.round(100 * (msg.progress || 0))}% (the first time this downloads 36 MB from NASA)`;
  } else if (msg.state === 'failed') {
    out.textContent = `Could not prepare the real sky: ${msg.error}. Tick the box again to retry.`;
    $('realsky').checked = false; realSkyWanted = false;
  } else if (msg.state === 'ready' && !realSky) {
    buildRealSky(msg);
    out.textContent = `✓ ${msg.count.toLocaleString('en')} real stars and NASA's Milky Way. Credit: NASA/Goddard SVS ` +
      '(Deep Star Maps 2020), ESA/Gaia/DPAC; Yale Bright Star Catalogue.';
  }
}

function buildRealSky(msg) {
  realSky = new THREE.Group();
  // The Milky Way: NASA's picture on the inside of a huge sphere. The picture
  // was laid out (by realsky.py) for VPython's way of wrapping a sphere, which
  // starts a quarter turn later than Three.js's: offset.x = 0.25 lines them up
  // (checked: galactic centre bright, galactic poles dark).
  const glowSphere = new THREE.Mesh(new THREE.SphereGeometry(SKY_RADIUS, 64, 32),
    new THREE.MeshBasicMaterial({ side: THREE.BackSide, depthWrite: false, color: new THREE.Color(glow, glow, glow) }));
  loadTexture(msg.picture).then((tex) => {
    tex.wrapS = THREE.RepeatWrapping;
    tex.offset.x = 0.25;
    glowSphere.material.map = tex;
    glowSphere.material.needsUpdate = true;
  });
  glowSphere.renderOrder = -2;
  realSky.add(glowSphere);
  // The stars, a little inside the picture.
  const n = msg.count;
  const pos = new Float32Array(3 * n), tint = new Float32Array(3 * n);
  const c = new THREE.Color();
  for (let i = 0; i < n; i++) {
    pos.set([msg.directions[3 * i] * SKY_RADIUS * 0.95, msg.directions[3 * i + 1] * SKY_RADIUS * 0.95,
      msg.directions[3 * i + 2] * SKY_RADIUS * 0.95], 3 * i);
    c.setRGB(msg.colors[3 * i], msg.colors[3 * i + 1], msg.colors[3 * i + 2], THREE.SRGBColorSpace);
    tint.set([c.r, c.g, c.b], 3 * i);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('tint', new THREE.BufferAttribute(tint, 3));
  g.setAttribute('size', new THREE.BufferAttribute(new Float32Array(msg.sizes), 1));
  const stars = new THREE.Points(g, starMaterial());
  stars.frustumCulled = false;
  stars.renderOrder = -1;
  realSky.add(stars);
  realSky.stars = stars;
  realSky.glowSphere = glowSphere;
  sky.add(realSky);
  showSky();
}

function showSky() {
  // "Stars" switches the background on/off; "Real sky" chooses which one.
  const on = $('stars').checked;
  const real = on && realSkyWanted && realSky;
  if (realSky) realSky.visible = !!real;
  simpleStars.visible = on && !real;
}
// NO PILE-UPS: zoomed out, dozens of asteroids sit on the same few pixels and
// their names became an unreadable blob. So labels take turns BY SIZE: the
// Sun, then the biggest planets, then smaller bodies. A name is only shown
// if its box doesn't overlap a name already placed this frame. Zoom in and
// the bodies spread apart, so more names fit.
const tmp = new THREE.Vector3();
let labelOrder = null;
function placeLabels() {
  const w = innerWidth, h = innerHeight;
  if (!labelOrder) labelOrder = [...order].sort((a, b) => b.radius - a.radius);
  const placed = [];
  for (const b of labelOrder) {
    let show = labelsOn && b.visible;
    let x = 0, y = 0;
    if (show) {
      tmp.copy(b.pos).project(camera);
      show = tmp.z < 1 && Math.abs(tmp.x) < 1.1 && Math.abs(tmp.y) < 1.1;   // in front of the camera, on screen
      x = (tmp.x + 1) / 2 * w + 8; y = (1 - tmp.y) / 2 * h - 18;
    }
    if (show) {
      if (!b.labelWidth) b.labelWidth = b.label.offsetWidth || 7 * b.info.name.length;
      const box = [x, y, x + b.labelWidth, y + 14];
      show = !placed.some((p) => box[0] < p[2] && p[0] < box[2] && box[1] < p[3] && p[1] < box[3]);
      if (show) placed.push(box);
    }
    if (show !== b.labelShown) { b.label.style.display = show ? '' : 'none'; b.labelShown = show; }
    if (show) b.label.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
  }
}

// ---------------------------------------------------------------- HUD + controls
const $ = (id) => document.getElementById(id);
let following = null;

function send(msg) { if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(msg)); }

function followBody(name) {
  const b = bodies.get(name);
  if (!b) return;
  following = name;
  $('follow').value = name;
  fly.follow(b);
}

function syncControls() {
  $('pause').textContent = paused ? 'Play' : 'Pause';
  $('speed').value = Math.log10(daysPerSecond);
  $('speed-text').textContent = `${daysPerSecond.toFixed(2)} days / second`;
}

function updateHud() {
  if (!startDate) return;
  const now = new Date(startDate.getTime() + simTime * 1000);
  $('hud-date').textContent = now.toISOString().slice(0, 16).replace('T', ' ');
  const state = paused ? '❚❚ Paused' : `▶ ${daysPerSecond.toFixed(2)} days/s`;
  const name = following && bodies.get(following) ? bodies.get(following).label.textContent : following;
  $('hud-info').innerHTML = state + (following ? ` &nbsp;·&nbsp; following <b>${name}</b>` : '') + physicsNote;
}
let physicsNote = '';      // " · + Einstein", " · integrator: Euler" (from Python's badges message)

$('pause').onclick = () => { paused = !paused; send({ cmd: 'pause', value: paused }); syncControls(); };
$('speed').oninput = (e) => {
  daysPerSecond = 10 ** Number(e.target.value);
  send({ cmd: 'speed', value: daysPerSecond });
  $('speed-text').textContent = `${daysPerSecond.toFixed(2)} days / second`;
};
$('follow').onchange = (e) => {
  if (e.target.value) followBody(e.target.value);
  else { fly.stopFollowing(); following = null; }
};
$('home').onclick = () => { $('follow').value = ''; following = null; fly.goHome(); };
$('flight').oninput = (e) => { fly.speedFactor = 10 ** Number(e.target.value); $('flight-text').textContent = `${fly.speedFactor.toFixed(1)}×`; };
$('glide').oninput = (e) => { fly.glide = Number(e.target.value); $('glide-text').textContent = `${fly.glide.toFixed(2)} s`; };
$('trails').onchange = (e) => trails.setVisible(e.target.checked);
$('history').onchange = (e) => trails.setFullHistory(e.target.checked, simTime);
$('clear-trails').onclick = () => trails.clear();
$('labels-on').onchange = (e) => { labelsOn = e.target.checked; };
$('stars').onchange = () => showSky();
$('realsky').onchange = (e) => {
  realSkyWanted = e.target.checked;
  if (realSkyWanted && !realSky) send({ cmd: 'realsky' });    // lazy: only now is anything prepared
  showSky();
};
$('glow').oninput = (e) => {
  glow = Number(e.target.value);
  $('glow-text').textContent = glow.toFixed(2);
  if (realSky) realSky.glowSphere.material.color.setScalar(glow);
};
$('maps').onchange = (e) => setTextures(e.target.checked);
$('rings').onchange = (e) => { for (const b of order) if (b.rings) b.rings.visible = e.target.checked; };

const sidebar = $('sidebar');
$('menu-button').onclick = () => sidebar.classList.toggle('open');
addEventListener('keydown', (e) => {
  if (e.key.toLowerCase() === 'h' && !(e.target.closest && e.target.closest('input, select'))) sidebar.classList.toggle('open');
  if (e.key === ' ') e.preventDefault();
});
// After using a sidebar control, give the keyboard back to the 3D view (so W/A/S/D fly again).
sidebar.addEventListener('change', () => document.activeElement.blur());
sidebar.addEventListener('click', (e) => { if (e.target.tagName === 'BUTTON') e.target.blur(); });

// ---------------------------------------------------------------- the four panels
// Experiments, Real events, Physics lab, Mission planner. All the physics runs
// in Python (the same modules as the classic view): each button sends ONE
// command, and Python answers with messages:
//   {type:'out', id, html}  -> put a result (or "42%...") in that output box
//   {type:'exp', ...}       -> the experiment sliders' values
//   {type:'badges', ...}    -> the coloured boxes under the date
//   {type:'jump'}           -> the bodies jumped (time travel): clear the trails
//   {type:'addbody', body}  -> the spacecraft appears
//   {type:'follow', name}   -> ride along with a body (missions, "Show me")
function fillSelect(id, labels, values = labels.map((_, i) => i)) {
  const s = $(id);
  labels.forEach((label, i) => s.add(new Option(label, values[i])));
}

let panelsBuilt = false;
function buildPanels(init) {
  for (const [id, html] of Object.entries(init.outputs || {})) showOut(id, html);   // results from before a reload
  showExp(init.exp);
  if (panelsBuilt) return;
  panelsBuilt = true;
  const p = init.panels;
  fillSelect('preset', p.presets);
  fillSelect('exp-body', p.expBodies, p.expBodies);
  fillSelect('event', p.events);
  fillSelect('integrator', p.integrators.map((x) => x[1]), p.integrators.map((x) => x[0]));
  fillSelect('trip', p.missions);
  fillSelect('flyby', p.flybys);
  $('integrator').value = p.integrator;
  $('relativity').checked = p.relativity;
  $('evt-start').textContent = p.startDate;
}

function showOut(id, html) {
  const box = $(id);
  if (box) box.innerHTML = html;     // HTML written by our own Python modules (tables, notes, the porkchop picture)
}

function showExp(s) {
  if (!s) return;
  const busy = document.activeElement;      // don't move a slider the user is dragging
  $('exp-body').value = s.body;
  $('mass-text').innerHTML = s.massText;
  if (busy !== $('exp-mass')) $('exp-mass').value = s.massLog;
  $('g-text').textContent = s.gText;
  if (busy !== $('exp-g')) $('exp-g').value = s.gLog;
  $('preset').value = s.preset;
}

function showBadges(b) {
  for (const k of ['exp', 'evt', 'mis']) {
    const el = $(`badge-${k}`);
    el.hidden = !b[k];
    if (el.innerHTML !== b[k]) el.innerHTML = b[k];
  }
  showOut('exp-status', b.expStatus);
  physicsNote = b.physics;
}

// Experiments
$('preset').onchange = (e) => { if (e.target.value >= 0) send({ cmd: 'preset', index: Number(e.target.value) }); };
$('exp-body').onchange = (e) => send({ cmd: 'expbody', name: e.target.value });
$('exp-mass').oninput = (e) => send({ cmd: 'mass', value: 10 ** Number(e.target.value) });   // -2..3 -> 0.01x..1000x
$('exp-g').oninput = (e) => send({ cmd: 'g', value: 10 ** Number(e.target.value) });         // -1..1 -> 0.1x..10x
$('exp-reset').onclick = () => send({ cmd: 'expreset' });
for (const b of document.querySelectorAll('[data-mass]')) b.onclick = () => send({ cmd: 'mass', value: Number(b.dataset.mass) });
for (const b of document.querySelectorAll('[data-how]')) b.onclick = () => send({ cmd: 'expspeed', how: b.dataset.how });
// Real events
$('predict').onclick = () => send({ cmd: 'predict', index: Number($('event').value) });
$('showme').onclick = () => send({ cmd: 'showme', index: Number($('event').value) });
// Physics lab
$('relativity').onchange = (e) => send({ cmd: 'relativity', value: e.target.checked });
$('integrator').onchange = (e) => send({ cmd: 'integrator', key: e.target.value });
for (const b of document.querySelectorAll('[data-lab]')) b.onclick = () => send({ cmd: 'lab', name: b.dataset.lab, out: b.dataset.out });
// Mission planner
for (const b of document.querySelectorAll('[data-mission]')) {
  b.onclick = () => {
    const what = b.dataset.mission;
    const index = ['checkflyby', 'replay'].includes(what) ? $('flyby').value : $('trip').value;
    send({ cmd: 'mission', what, index: Number(index) });
  };
}
// Click a plot (the porkchop) to see it big; click again to close.
document.addEventListener('click', (e) => {
  const t = e.target;
  if (!t.classList || !t.classList.contains('ss-plot')) return;
  if (t.classList.contains('zoom')) { t.remove(); return; }
  const big = t.cloneNode(true);
  big.classList.add('zoom');
  big.title = 'Click to close';
  document.body.appendChild(big);
});

// ---------------------------------------------------------------- connection
const socket = new WebSocket(`ws://${location.host}/ws`);
socket.binaryType = 'arraybuffer';
socket.onmessage = (e) => {
  if (typeof e.data === 'string') {
    const msg = JSON.parse(e.data);
    if (msg.type === 'init') { buildScene(msg); buildSwarms(msg.swarms); }
    else if (msg.type === 'realsky') realSkyMessage(msg);
    else if (msg.type === 'out') showOut(msg.id, msg.html);
    else if (msg.type === 'exp') showExp(msg);
    else if (msg.type === 'badges') showBadges(msg);
    else if (msg.type === 'jump') trails.clear();
    else if (msg.type === 'follow') followBody(msg.name);
    else if (msg.type === 'addbody') addBody(msg.body);
    else if (msg.type === 'label' && bodies.get(msg.name)) {
      const b = bodies.get(msg.name);
      b.label.textContent = msg.text; b.labelWidth = 0;
      for (const o of $('follow').options) if (o.value === msg.name) o.text = msg.text;
    }
  } else {
    latest = e.data;        // an ArrayBuffer; read in applyFrame
  }
};
socket.onclose = () => { $('offline').hidden = false; };

// ---------------------------------------------------------------- frame loop
let last = performance.now();
let lastApplied = null;
function frame(now) {
  const dt = Math.min((now - last) / 1000, 0.25);   // real seconds since the last frame (capped after a hiccup)
  last = now;
  if (latest !== lastApplied) {
    applyFrame(latest);
    lastApplied = latest;
    if (needsCamera && order.length) {
      needsCamera = false;
      fitHome();
      followBody('Earth');     // start by following Earth, as the classic view does
    }
    if (!document.activeElement || document.activeElement === document.body) syncControls();
  }
  if (order.length) {
    fly.update(dt, order);
    sky.position.copy(camera.position);
    if (realSky) realSky.stars.material.uniforms.pxPerRad.value =
      renderer.domElement.height / THREE.MathUtils.degToRad(camera.fov);   // star sizes are angles
    placeLabels();
    updateHud();
  }
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// For automated tests: a small read-only peek at the state.
window.__solar = {
  bodies, camera, get simTime() { return simTime; }, get following() { return following; },
  realSkyPicture: () => !!(realSky && realSky.glowSphere.material.map),
};
