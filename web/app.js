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
import { SolarBodies, srgb } from './bodies.js';
import { LightGraph, Telescope } from './light.js';
import { Portal } from './portal.js';
import { dotMaterial, loadTexture, setAnisotropy, starMarker, starMaterial } from './looks.js';

const FRAME_HEADER = 6;          // time, days/s, paused, body count, asteroid count, generation (see web_view.frame_message)
const DOT_SIZE = 2.2;            // asteroid dot size, pixels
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
let latest = null;               // newest frame (Float64Array)
let simTime = 0, daysPerSecond = 1, paused = false;
let startDate = null;
const trails = new Trails(scene);
// The Sun, planets and moons: built, turned and labelled by bodies.js (shared with the website's demo).
const solar = new SolarBodies(scene, trails, document.getElementById('labels'), {
  onAdd: (b) => $('follow').add(new Option(b.info.label || b.info.name, b.info.name)),
});
const bodies = solar.bodies;     // name -> body
const order = solar.order;       // bodies in the order of the frame's numbers

// Light curves (light.js): the live brightness graph, and the view from Earth.
const lightGraph = new LightGraph(document.getElementById('light'));
const scope = new Telescope(camera, solar, () => [...markers.map((m) => m.sprite), trails.group, guides]);

function buildScene(init) {
  startDate = new Date(init.startDate + 'Z');
  daysPerSecond = init.daysPerSecond;
  paused = init.paused;
  system = init.system;
  generation = init.generation;
  systemOffset.fromArray(system.offset);          // where this system sits on the star map
  guides.position.copy(systemOffset);
  buildStarMap(init.starMap);
  if (arriving && arriving.key === system.key) arriving = null;
  document.body.dataset.system = system.key;     // style.css hides the Solar-System-only panels for other stars
  for (const info of init.bodies) solar.add(info);
  // Another star lights its planets in its own colour (a red dwarf's light is orange).
  const star = init.bodies.find((b) => b.star);
  sunLight.color.copy(system.key === 'solar' || !star ? new THREE.Color(0xffffff) : srgb(star.color));
  buildGuides(system.guides);
  trailHold = 4;
  // Maps are lazy: Python downloads each one the first time it's asked for (web_view._texture).
  if (solar.texturesOn) solar.loadMaps();
  // The camera is placed when the first frame of POSITIONS arrives (see frame()):
  // right now every body is still at 0,0,0.
  needsCamera = true;
  syncControls();
  buildPanels(init);
}
let needsCamera = false;
let cameraPlaced = false;
let system = { key: 'solar', name: 'Solar System', guides: [] };
let generation = 0;            // which set of bodies the frames must be for (web_view._attach)
// Trails start a few frames AFTER a scene is built: the first frames are slow
// (the graphics card is preparing the new objects), time runs on meanwhile,
// and TRAPPIST-1 b (a 1.5-day year) would get a straight line across its orbit.
let trailHold = 0;

// ANOTHER STAR SYSTEM: Python sends a NEW init message with other bodies.
// Empty the scene first (bodies, trails, asteroid clouds, comparison rings, menus).
let built = false;
function resetScene() {
  solar.clear();
  for (const s of swarms) { scene.remove(s.points); s.points.geometry.dispose(); }
  swarms.length = 0;
  $('swarm-boxes').innerHTML = '';
  const follow = $('follow');
  while (follow.options.length > 1) follow.remove(1);      // keep "(free flight)"
  setScope(false);
  lightState({ on: false });
  portal.armed = null;            // a new scene: don't open just because the camera starts near Earth
  fly.stopFollowing();
  following = null;
  latest = lastApplied = null;
}

// The comparison rings: our own planets' orbits (Mercury's, Earth's...) drawn
// faintly at the SAME scale as another star's planets.
const guides = new THREE.Group();
scene.add(guides);
const guideLabels = [];
function buildGuides(list) {
  for (const g of [...guides.children]) { g.removeFromParent(); g.geometry.dispose(); g.material.dispose(); }
  for (const el of guideLabels) el.remove();
  guideLabels.length = 0;
  for (const g of list || []) {
    const points = [];
    for (let i = 0; i < 256; i++) {
      const a = (i / 256) * 2 * Math.PI;
      points.push(new THREE.Vector3(g.radius * Math.cos(a), 0, g.radius * Math.sin(a)));   // in the orbits' plane
    }
    const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points),
      new THREE.LineDashedMaterial({ color: 0x7f8db0, dashSize: g.radius * 0.03, gapSize: g.radius * 0.03,
        transparent: true, opacity: 0.55 }));
    ring.computeLineDistances();
    guides.add(ring);
    const label = document.createElement('div');
    label.className = 'label guide';
    label.textContent = g.label;
    label.anchor = new THREE.Vector3(g.radius * Math.cos(0.6), 0, -g.radius * Math.sin(0.6));
    $('labels').appendChild(label);
    guideLabels.push(label);
  }
}
const guidePoint = new THREE.Vector3();
function placeGuideLabels() {
  for (const el of guideLabels) {
    guidePoint.copy(el.anchor).project(camera);
    const show = solar.labelsOn && !scope.on && guidePoint.z < 1 && Math.abs(guidePoint.x) < 1 && Math.abs(guidePoint.y) < 1;
    el.style.display = show ? '' : 'none';
    if (show) el.style.transform = `translate(${((guidePoint.x + 1) / 2 * innerWidth).toFixed(1)}px, ${((1 - guidePoint.y) / 2 * innerHeight).toFixed(1)}px)`;
  }
}

function fitHome(how) {
  // Overview: back off along a downward-slanted line until every planet's orbit fits,
  // centred on the star (another system sits thousands of units out on the star map).
  // how: 'jump' (the page just opened), 'fly' (picked in the menu) or 'stay' (you flew here yourself).
  const distance = solar.homeDistance(camera.fov);
  const dir = new THREE.Vector3(0, -0.5, -1).normalize();
  fly.setHome(solar.sunPos.clone().addScaledVector(dir, -distance), solar.sunPos.clone());
  if (how === 'jump') fly.jumpHome();
  else if (how === 'fly') fly.goHome();
}

// ---------------------------------------------------------------- the star map
// The other planetary systems, drawn as distant stars in their REAL directions
// (shortened distances: scene_scale.star_map_distance). Nothing about them is
// loaded until you fly close: then the page asks Python for that system, and
// the one you were in shrinks back to a star (the Sun becomes "home").
const APPROACH = 400;            // fly this close to a star (screen units) and its system loads
const APPROACH_HOME = 700;       // the Sun's system is bigger (Neptune's orbit is 300 units out)
const systemOffset = new THREE.Vector3();
const markers = [];              // {key, name, pos, sprite, label, radius, visible}
let flyTargets = [];             // the bodies + visible markers: the camera slows down near any of them
let arriving = null;             // {key, name, since}: asked Python for this system, waiting for it
let travelTo = null;             // picked in the menu: fly to its overview once it has loaded
function buildStarMap(list) {
  if (!markers.length) {
    for (const s of list) {
      const sprite = starMarker(srgb(s.color));
      sprite.position.fromArray(s.pos);
      scene.add(sprite);
      const label = document.createElement('div');
      label.className = 'label marker';
      label.textContent = s.key === 'solar' ? 'Sun · home' : `${s.name} · ${s.lightYears.toLocaleString('en', { maximumFractionDigits: 1 })} light-years`;
      $('labels').appendChild(label);
      markers.push({ key: s.key, name: s.name, pos: sprite.position, sprite, label, radius: 0, visible: true });
    }
  }
  // The system you're in is drawn for real; every other one is a star.
  // wasInside = null: "don't know yet". A system only loads when you ENTER its
  // neighbourhood, so the one you just left (you're still inside it as it turns
  // back into a star) doesn't load again at once.
  for (const m of markers) { m.visible = m.key !== system.key; m.sprite.visible = m.visible; m.wasInside = null; }
  flyTargets = null;             // rebuilt on the next frame (the bodies arrive with it)
}
function placeMarkerLabels() {
  for (const m of markers) {
    let show = m.visible && solar.labelsOn && !scope.on;
    if (show) {
      guidePoint.copy(m.pos).project(camera);
      show = guidePoint.z < 1 && Math.abs(guidePoint.x) < 1 && Math.abs(guidePoint.y) < 1;
    }
    m.label.style.display = show ? '' : 'none';
    if (show) m.label.style.transform = `translate(${((guidePoint.x + 1) / 2 * innerWidth + 10).toFixed(1)}px, ${((1 - guidePoint.y) / 2 * innerHeight - 8).toFixed(1)}px)`;
  }
}
// Fly close to another star: ask Python for its system (downloaded from NASA the first time).
function checkApproach(now) {
  if (arriving && now - arriving.since < 20000) return;   // still loading (retry after 20 s if nothing came)
  for (const m of markers) {
    if (!m.visible) continue;
    const inside = camera.position.distanceTo(m.pos) < (m.key === 'solar' ? APPROACH_HOME : APPROACH);
    const entered = inside && m.wasInside === false;
    m.wasInside = inside;
    if (entered) {
      arriving = { key: m.key, name: m.key === 'solar' ? 'the Solar System' : m.name, since: now };
      send({ cmd: 'system', key: m.key });
      return;
    }
  }
}

function applyFrame(buffer) {
  if (!buffer || !order.length) return;
  // Part 1: 64-bit numbers (header + the bodies). Part 2: 32-bit asteroid positions.
  const head = new Float64Array(buffer, 0, FRAME_HEADER);
  const n = head[3], m = head[4];
  if (head[5] !== generation) return;          // a late frame of the previous star system's bodies
  const f = new Float64Array(buffer, 0, FRAME_HEADER + 4 * n);
  if (m) updateSwarms(new Float32Array(buffer, 8 * (FRAME_HEADER + 4 * n), 4 * m), m);
  simTime = f[0]; daysPerSecond = f[1]; paused = f[2] > 0;
  // A spacecraft may be added mid-run: never read past the bodies this page knows about.
  const ox = systemOffset.x, oy = systemOffset.y, oz = systemOffset.z;
  for (let i = 0; i < Math.min(n, order.length); i++) {
    const b = order[i];
    const o = FRAME_HEADER + 3 * i;
    b.pos.set(f[o] + ox, f[o + 1] + oy, f[o + 2] + oz);     // + where this system sits on the star map
    solar.setAlive(b, f[FRAME_HEADER + 3 * n + i] > 0);   // experiments can destroy bodies
  }
  // Turn the globes AFTER every position is known (the Moon looks at Earth's new position).
  solar.orientAll(simTime);
  sunLight.position.copy(solar.sunPos);
  if (trailHold > 0) trailHold--;
  else trails.update(bodies, simTime);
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
// ---------------------------------------------------------------- HUD + controls
const $ = (id) => document.getElementById(id);
let following = null;

function send(msg) { if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(msg)); }

function followBody(name) {
  const b = bodies.get(name);
  if (!b) return;
  following = name;
  $('follow').value = name;
  setScope(false);
  fly.follow(b);
}

// "0.50 days/s", but "0.08 hours/s" during a crossing in slow motion.
function speedText(per) {
  return daysPerSecond < 0.05 ? `${(24 * daysPerSecond).toFixed(2)} hours${per}` : `${daysPerSecond.toFixed(2)} days${per}`;
}

function syncControls() {
  $('pause').textContent = paused ? 'Play' : 'Pause';
  $('speed').value = Math.log10(daysPerSecond);
  $('speed-text').textContent = speedText(' / second');
}

function updateHud() {
  if (!startDate) return;
  const now = new Date(startDate.getTime() + simTime * 1000);
  $('hud-date').textContent = now.toISOString().slice(0, 16).replace('T', ' ');
  const state = paused ? '❚❚ Paused' : `▶ ${speedText('/s')}`;
  const name = following && bodies.get(following) ? bodies.get(following).label.textContent : following;
  const where = system.key === 'solar' ? '' : `<b>${system.name}</b> &nbsp;·&nbsp; `;
  const loading = arriving ? ` &nbsp;·&nbsp; arriving at <b>${arriving.name}</b>: loading its planets...` : '';
  $('hud-info').innerHTML = where + state + loading + (following ? ` &nbsp;·&nbsp; following <b>${name}</b>` : '') + physicsNote;
}
let physicsNote = '';      // " · + Einstein", " · integrator: Euler" (from Python's badges message)

$('pause').onclick = () => { paused = !paused; send({ cmd: 'pause', value: paused }); syncControls(); };
$('speed').oninput = (e) => {
  daysPerSecond = 10 ** Number(e.target.value);
  send({ cmd: 'speed', value: daysPerSecond });
  $('speed-text').textContent = speedText(' / second');
};
$('follow').onchange = (e) => {
  if (e.target.value) followBody(e.target.value);
  else { fly.stopFollowing(); following = null; }
};
$('home').onclick = () => { setScope(false); $('follow').value = ''; following = null; fly.goHome(); };
$('flight').oninput = (e) => { fly.speedFactor = 10 ** Number(e.target.value); $('flight-text').textContent = `${fly.speedFactor.toFixed(1)}×`; };
$('glide').oninput = (e) => { fly.glide = Number(e.target.value); $('glide-text').textContent = `${fly.glide.toFixed(2)} s`; };
$('trails').onchange = (e) => trails.setVisible(e.target.checked);
$('history').onchange = (e) => trails.setFullHistory(e.target.checked, simTime);
$('clear-trails').onclick = () => trails.clear();
$('labels-on').onchange = (e) => { solar.labelsOn = e.target.checked; };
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
$('maps').onchange = (e) => solar.setTextures(e.target.checked);
$('rings').onchange = (e) => solar.setRings(e.target.checked);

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
  const p = init.panels;
  $('exp-body').innerHTML = '';                      // another star system has other bodies
  fillSelect('exp-body', p.expBodies, p.expBodies);
  showExp(init.exp);
  $('lc-planet').innerHTML = '';
  const planets = init.bodies.filter((b) => !b.star).map((b) => b.name);
  if (init.system.key !== 'solar') fillSelect('lc-planet', planets, planets);
  lightState(init.light);
  if (!panelsBuilt) {
    panelsBuilt = true;
    fillSelect('system', p.systems.map((x) => x[1]), p.systems.map((x) => x[0]));
    fillSelect('preset', p.presets);
    fillSelect('event', p.events);
    fillSelect('integrator', p.integrators.map((x) => x[1]), p.integrators.map((x) => x[0]));
    fillSelect('trip', p.missions);
    fillSelect('flyby', p.flybys);
    $('integrator').value = p.integrator;
    $('relativity').checked = p.relativity;
    $('evt-start').textContent = p.startDate;
  }
  $('system').value = init.system.key;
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
// Other star systems
// Picking a system in the menu = travel there: it loads, then the camera flies to it.
$('system').onchange = (e) => {
  const m = markers.find((x) => x.key === e.target.value);
  if (e.target.value === system.key) { setScope(false); fitHome('fly'); return; }   // already here: back to its overview
  travelTo = e.target.value;
  if (m && m.key !== system.key) arriving = { key: m.key, name: m.key === 'solar' ? 'the Solar System' : m.name, since: performance.now() };
  send({ cmd: 'system', key: e.target.value });
};
// The zoom portal to the Live Satellite Tracker (portal.js)
const portal = new Portal($('portal'));
portal.onOpen = () => { fly.stopFollowing(); following = null; $('follow').value = ''; };
portal.onClose = () => {
  const earth = bodies.get('Earth');
  if (earth) {          // step back from Earth, then ride along with it (it moves a whole
    fly.pos.copy(portal.backOut(fly.pos, earth));      // Earth-width a second at 1 day/s)
    fly.vel.set(0, 0, 0);
    [fly.yaw, fly.pitch] = fly.anglesTowards(earth.pos);
    followBody('Earth');
  }
  portal.armed = false;  // reopens only after you've flown away and back in
};
$('portal-on').onchange = (e) => { portal.enabled = e.target.checked; };
$('portal-open').onclick = () => { portal.armed = false; portal.enter(); };
addEventListener('keydown', (e) => { if (e.key === 'Escape') portal.close(); });
// Light curves
$('lc-report').onclick = () => send({ cmd: 'lcreport' });
$('lc-crossing').onclick = () => send({ cmd: 'lccrossing', name: $('lc-planet').value });
$('lc-live').onchange = (e) => send({ cmd: 'lclive', value: e.target.checked });
$('lc-scope').onchange = (e) => setScope(e.target.checked);
$('scope-exit').onclick = () => setScope(false);
addEventListener('keydown', (e) => { if (e.key === 'Escape') setScope(false); });
function setScope(on) {
  if (on && system.toEarth) scope.enter(system.toEarth);
  else scope.leave();
  $('scope').hidden = !scope.on;
  $('lc-scope').checked = scope.on;
}
function lightState(s) {
  lightGraph.set(s, system.name);
  $('lc-live').checked = s.on;
  if (s.scope) setScope(true);
}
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
    if (msg.type === 'init') {
      if (built) resetScene();                 // a second init: another star system
      built = true;
      buildScene(msg);
      buildSwarms(msg.swarms);
    }
    else if (msg.type === 'realsky') realSkyMessage(msg);
    else if (msg.type === 'out') showOut(msg.id, msg.html);
    else if (msg.type === 'exp') showExp(msg);
    else if (msg.type === 'badges') showBadges(msg);
    else if (msg.type === 'lightstate') lightState(msg);
    else if (msg.type === 'light') { if (msg.generation === generation) lightGraph.add(msg.points); }
    else if (msg.type === 'jump') trails.clear();
    else if (msg.type === 'follow') followBody(msg.name);
    else if (msg.type === 'addbody') { solar.add(msg.body); flyTargets = null; }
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
      if (!cameraPlaced) {               // the page just opened: jump straight in, following Earth
        cameraPlaced = true;
        fitHome('jump');
        if (system.key === 'solar') followBody('Earth');
      } else if (travelTo === system.key) {   // picked in the menu: fly over to it
        travelTo = null;
        fitHome('fly');
      } else {
        fitHome('stay');                 // you flew here yourself: the camera stays where it is
      }
    }
    if (!document.activeElement || document.activeElement === document.body) syncControls();
  }
  if (order.length) {
    if (!flyTargets) flyTargets = order.concat(markers);
    if (scope.on) scope.aim();         // at the telescope, the flying controls rest
    else {
      fly.update(dt, flyTargets);
      checkApproach(now);
      // Only when YOU fly in: not while riding along with something else (a spacecraft
      // leaving Earth, the Moon) or during an automatic flight (Overview, Follow).
      const flying = !fly.flight && (!following || following === 'Earth');
      if (system.key === 'solar') portal.check(camera.position, bodies.get('Earth'), flying);
    }
    lightGraph.draw(simTime, daysPerSecond);
    sky.position.copy(camera.position);
    if (realSky) realSky.stars.material.uniforms.pxPerRad.value =
      renderer.domElement.height / THREE.MathUtils.degToRad(camera.fov);   // star sizes are angles
    solar.placeLabels(camera, innerWidth, innerHeight);
    placeGuideLabels();
    placeMarkerLabels();
    updateHud();
  }
  if (!portal.covering) renderer.render(scene, camera);   // hidden under the tracker: don't draw
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// For automated tests: a small read-only peek at the state.
window.__solar = {
  bodies, camera, fly, markers, scope, portal, lightGraph, get system() { return system.key; }, get arriving() { return arriving; },
  get simTime() { return simTime; }, get following() { return following; },
  realSkyPicture: () => !!(realSky && realSky.glowSphere.material.map),
};
