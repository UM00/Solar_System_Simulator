// bodies.js - builds, turns and labels the Sun, planets and moons.
//
// Shared by the live web view (app.js, positions from Python over a
// WebSocket) and the project website's demo (site/, positions from a
// recording). Both hand it the same body descriptions
// (web_view.describe_bodies) and positions; this file decides how they LOOK.

import * as THREE from 'three';
import { atmosphere, loadTexture, nightLights, saturnRings, sunGlow } from './looks.js';

const DAY = 86400;
const UP = new THREE.Vector3(0, 1, 0);
const sphereGeometry = new THREE.SphereGeometry(1, 64, 32);

export function srgb(c) { return new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace); }

export class SolarBodies {
  // scene: the THREE.Scene. trails: a Trails (trails.js). labelLayer: the <div> for the names.
  // textureUrl: turns a map's path ("/textures/2k_earth_daymap.jpg") into the URL to fetch.
  // onAdd(body): called for each new body (e.g. to add it to a "Follow" menu).
  constructor(scene, trails, labelLayer, { textureUrl = (u) => u, onAdd = () => {} } = {}) {
    this.scene = scene;
    this.trails = trails;
    this.labelLayer = labelLayer;
    this.textureUrl = textureUrl;
    this.onAdd = onAdd;
    this.bodies = new Map();       // name -> {info, pivot, mesh, label, pos, radius, visible, ...}
    this.order = [];               // in the order of the position data
    this.texturesOn = true;
    this.mapsRequested = false;
    this.labelsOn = true;
    this.labelOrder = null;
    this.sunPos = new THREE.Vector3();
  }

  add(info) {
    // pivot: moved to the body's position (holds the non-spinning parts: rings, air, glow).
    // mesh : the globe itself, turned to its real spin axis and spun (see orient()).
    const pivot = new THREE.Group();
    const material = info.star
      ? new THREE.MeshBasicMaterial({ color: srgb(info.color) })          // a star glows; nothing lights it
      : new THREE.MeshLambertMaterial({ color: srgb(info.color) });
    const mesh = info.craft ? spacecraft(material) : new THREE.Mesh(sphereGeometry, material);
    mesh.scale.setScalar(info.radius);
    pivot.add(mesh);
    this.scene.add(pivot);
    const axis = new THREE.Vector3(...info.spinAxis);
    const tilt = new THREE.Quaternion().setFromUnitVectors(UP, axis);   // for the rings: equator plane only
    const label = document.createElement('div');
    label.className = 'label' + (info.star ? ' star' : '');
    label.textContent = info.label || info.name;
    this.labelLayer.appendChild(label);
    const body = {
      info, pivot, mesh, label, axis, ref: new THREE.Vector3(...info.spinRef),
      plain: material.color.clone(), pos: pivot.position, radius: info.radius, visible: true, layers: [],
    };
    this.bodies.set(info.name, body);
    this.order.push(body);
    this.labelOrder = null;              // sort the labels again (see placeLabels)
    // Our Sun has its own picture; another star's glow takes the star's colour.
    if (info.star) pivot.add(sunGlow(info.radius, info.textures.map ? null : srgb(info.color)));
    if (info.rings) {
      body.rings = saturnRings(info.rings);
      body.rings.quaternion.copy(tilt);
      pivot.add(body.rings);
    }
    if (info.trailPeriod) this.trails.add(info.name, info.color, info.trailPeriod);
    this.onAdd(body);
    return body;
  }

  // Remove every body (the web view is switching to another star system).
  // The lists are emptied IN PLACE: app.js holds on to this.bodies and this.order.
  clear() {
    for (const b of this.order) {
      this.scene.remove(b.pivot);
      b.label.remove();
      b.mesh.material.dispose();
      this.trails.remove(b.info.name);
    }
    this.bodies.clear();
    this.order.length = 0;
    this.labelOrder = null;
    this.mapsRequested = false;          // the next bodies' maps still have to be fetched
  }

  // ---------------------------------------------------------------- planet maps (lazy)
  // Each map is only fetched when maps are on, and only for bodies in the scene.
  // Until it arrives the body keeps its plain colour.
  loadMaps() {
    if (this.mapsRequested) return;
    this.mapsRequested = true;
    for (const b of this.order) {
      const t = b.info.textures;
      const url = (u) => this.textureUrl(u);
      if (t.map) {
        loadTexture(url(t.map)).then((tex) => {
          b.mapTexture = tex;
          if (this.texturesOn) this.showMap(b, true);
        }).catch(() => {});
      }
      if (t.night) {     // Earth's city lights: a second globe, a hair bigger, added on top
        loadTexture(url(t.night)).then((tex) => {
          const night = new THREE.Mesh(sphereGeometry, nightLights(tex));
          night.scale.setScalar(1.001);
          b.mesh.add(night);
          b.night = night; night.visible = this.texturesOn; b.layers.push(night);
        }).catch(() => {});
      }
      if (t.clouds) {    // clouds: white where the picture is bright, see-through where it is dark
        loadTexture(url(t.clouds), false).then((tex) => {
          const clouds = new THREE.Mesh(sphereGeometry, new THREE.MeshLambertMaterial({
            color: 0xffffff, alphaMap: tex, transparent: true, depthWrite: false,
          }));
          clouds.scale.setScalar(1.008);
          b.mesh.add(clouds);
          b.clouds = clouds; clouds.visible = this.texturesOn; b.layers.push(clouds);
        }).catch(() => {});
        // The air: a thin glowing shell, not spinning (child of the pivot).
        const air = new THREE.Mesh(sphereGeometry, atmosphere());
        air.scale.setScalar(b.radius * 1.03);
        b.pivot.add(air);
        b.air = air; air.visible = this.texturesOn; b.layers.push(air);
      }
    }
  }

  showMap(b, on) {
    const m = b.mesh.material;
    if (b.mapTexture) {
      m.map = on ? b.mapTexture : null;
      m.color.copy(on ? new THREE.Color(1, 1, 1) : b.plain);
      m.needsUpdate = true;
    }
    for (const layer of b.layers) layer.visible = on;
  }

  setTextures(on) {
    this.texturesOn = on;
    if (on) this.loadMaps();
    for (const b of this.order) this.showMap(b, on);
  }

  setRings(on) { for (const b of this.order) if (b.rings) b.rings.visible = on; }

  // ---------------------------------------------------------------- positions + spin
  setAlive(b, alive) { if (alive !== b.visible) { b.visible = alive; b.pivot.visible = alive; } }

  // Call after every position is known (the Moon looks at Earth's NEW position).
  orientAll(simTime) {
    for (const b of this.order) if (b.info.star) this.sunPos.copy(b.pos);
    for (const b of this.order) {
      this.orient(b, simTime);
      if (b.night) b.night.material.uniforms.sunPos.value.copy(this.sunPos);
      if (b.air) b.air.material.uniforms.sunPos.value.copy(this.sunPos);
    }
  }

  // Which way a globe is turned. "Longitude 0" (the middle of its map) points
  // along   ref turned by (phase0 + 360 deg x time / spin period)  about the
  // spin axis, eastward. ref = the spring-equinox direction flattened onto the
  // equator, so for EARTH phase0 = sidereal time (web_view.sidereal_angle) and
  // the right half of the real globe is in daylight. A tidally locked moon with
  // a map (our Moon) instead keeps longitude 0 pointed at its planet: the
  // near side we always see from Earth.
  orient(b, simTime) {
    const info = b.info;
    const parent = info.facesParent && this.bodies.get(info.parent);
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

  // Overview distance: back off until every PLANET's orbit (measured from the star) fits. (Fitting every
  // body let far-out comets like Hale-Bopp decide, and the planets shrank to a
  // blob: found in testing.) Planets = no parent, not the Sun, at least Mercury's size.
  homeDistance(fovDegrees) {
    const MERCURY = 0.2 * Math.sqrt(2439.7 / 6371);
    let farthest = 0;
    for (const b of this.order) {
      if (!b.info.parent && !b.info.star && b.radius >= MERCURY * 0.99) farthest = Math.max(farthest, b.pos.distanceTo(this.sunPos));
    }
    if (!farthest) for (const b of this.order) farthest = Math.max(farthest, b.pos.distanceTo(this.sunPos));
    return 1.15 * farthest / Math.tan(THREE.MathUtils.degToRad(fovDegrees / 2));
  }

  // NO PILE-UPS: zoomed out, dozens of asteroids sit on the same few pixels and
  // their names became an unreadable blob. So labels take turns BY SIZE: the
  // Sun, then the biggest planets, then smaller bodies. A name is only shown
  // if its box doesn't overlap a name already placed this frame. Zoom in and
  // the bodies spread apart, so more names fit.
  placeLabels(camera, width, height) {
    if (!this.labelOrder) this.labelOrder = [...this.order].sort((a, b) => b.radius - a.radius);
    const placed = [];
    for (const b of this.labelOrder) {
      let show = this.labelsOn && b.visible;
      let x = 0, y = 0;
      if (show) {
        tmp.copy(b.pos).project(camera);
        show = tmp.z < 1 && Math.abs(tmp.x) < 1.1 && Math.abs(tmp.y) < 1.1;   // in front of the camera, on screen
        x = (tmp.x + 1) / 2 * width + 8; y = (1 - tmp.y) / 2 * height - 18;
      }
      if (show) {
        if (!b.labelWidth) b.labelWidth = b.label.offsetWidth || 7 * b.label.textContent.length;
        const box = [x, y, x + b.labelWidth, y + 14];
        show = !placed.some((p) => box[0] < p[2] && p[0] < box[2] && box[1] < p[3] && p[1] < box[3]);
        if (show) placed.push(box);
      }
      if (show !== b.labelShown) { b.label.style.display = show ? '' : 'none'; b.labelShown = show; }
      if (show) b.label.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
    }
  }
}

const basis = new THREE.Matrix4();
const meridian = new THREE.Vector3(), east = new THREE.Vector3();
const tmp = new THREE.Vector3();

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
