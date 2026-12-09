// looks.js - the graphics of Phase 2: planet maps, Earth's night side,
// clouds and air, the Sun's glow and Saturn's rings.
//
// Everything here is LOOK only. Positions, sizes and spin axes all come from
// Python (web_view.py) exactly as before.
//
// SHADERS IN ONE PARAGRAPH: a shader is a tiny program the graphics card runs
// for every corner (vertex shader) and every pixel (fragment shader) of a
// shape, millions of times a second, all in parallel. Three.js writes them for
// ordinary materials; the few effects below need our own, so they're written
// out here (in GLSL, the graphics card's language). The "#include" lines pull
// in pieces of Three.js, e.g. the logarithmic depth buffer that app.js uses.

import * as THREE from 'three';

const loader = new THREE.TextureLoader();
let maxAnisotropy = 1;
export function setAnisotropy(n) { maxAnisotropy = n; }

/** Load a picture as a texture. colour = true for pictures of colours (as opposed to masks). */
export function loadTexture(url, colour = true) {
  return new Promise((resolve, reject) => {
    loader.load(url, (tex) => {
      if (colour) tex.colorSpace = THREE.SRGBColorSpace;
      // Anisotropic filtering keeps a map sharp when seen at a slant (near a planet's edge).
      tex.anisotropy = Math.min(8, maxAnisotropy);
      resolve(tex);
    }, undefined, reject);
  });
}

// ---------------------------------------------------------------- Earth's night lights
// City lights only on the NIGHT side. For each pixel: how much is it facing
// the Sun (dot product of the surface direction and the Sun's direction)?
// Facing away -> show the lights; facing the Sun -> hide them, with a soft
// band at dusk (smoothstep). Added on top of the planet (additive blending),
// so black parts of the picture change nothing.
export function nightLights(texture) {
  return new THREE.ShaderMaterial({
    uniforms: { map: { value: texture }, sunPos: { value: new THREE.Vector3() } },
    vertexShader: /* glsl */ `
      #include <common>
      #include <logdepthbuf_pars_vertex>
      varying vec2 vUv; varying vec3 vNormal; varying vec3 vWorld;
      void main() {
        vUv = uv;
        vNormal = normalize(mat3(modelMatrix) * normal);
        vec4 world = modelMatrix * vec4(position, 1.0);
        vWorld = world.xyz;
        gl_Position = projectionMatrix * viewMatrix * world;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */ `
      #include <logdepthbuf_pars_fragment>
      uniform sampler2D map; uniform vec3 sunPos;
      varying vec2 vUv; varying vec3 vNormal; varying vec3 vWorld;
      void main() {
        #include <logdepthbuf_fragment>
        float day = dot(normalize(vNormal), normalize(sunPos - vWorld));
        float night = smoothstep(0.08, -0.12, day);          // 1 on the night side, 0 in daylight
        vec3 lights = texture2D(map, vUv).rgb;
        gl_FragColor = vec4(lights * night * 1.4, 1.0);
        #include <colorspace_fragment>
      }`,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  });
}

// ---------------------------------------------------------------- the air around Earth
// Seen from space, Earth's atmosphere is a thin blue glow, brightest at the
// EDGE of the disc, where we look through the most air (a long slanting
// path). That edge-brightening is the "Fresnel" trick: the more a surface
// faces sideways to us, the brighter. Only the sunlit side glows.
export function atmosphere(color = new THREE.Color(0.35, 0.6, 1.0)) {
  return new THREE.ShaderMaterial({
    uniforms: { sunPos: { value: new THREE.Vector3() }, glow: { value: color } },
    vertexShader: /* glsl */ `
      #include <common>
      #include <logdepthbuf_pars_vertex>
      varying vec3 vNormal; varying vec3 vWorld;
      void main() {
        vNormal = normalize(mat3(modelMatrix) * normal);
        vec4 world = modelMatrix * vec4(position, 1.0);
        vWorld = world.xyz;
        gl_Position = projectionMatrix * viewMatrix * world;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */ `
      #include <logdepthbuf_pars_fragment>
      uniform vec3 sunPos; uniform vec3 glow;
      varying vec3 vNormal; varying vec3 vWorld;
      void main() {
        #include <logdepthbuf_fragment>
        vec3 n = normalize(vNormal);
        vec3 toEye = normalize(cameraPosition - vWorld);
        float edge = pow(1.0 - max(dot(n, toEye), 0.0), 3.0);    // 0 facing us, 1 at the rim
        float lit = smoothstep(-0.25, 0.35, dot(n, normalize(sunPos - vWorld)));
        gl_FragColor = vec4(glow * edge * lit * 1.3, 1.0);
        #include <colorspace_fragment>
      }`,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  });
}

// ---------------------------------------------------------------- the Sun's glow
// A real camera (and your eye) sees a bright halo around the Sun: light
// scattered inside the lens. Games often fake it with a full-screen "bloom"
// effect, which re-processes every pixel of every frame. Here it's ONE flat
// picture (a sprite: always faces the camera) with a soft radial gradient,
// added on top: almost free for the graphics card.
function glowTexture() {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0.0, 'rgba(255,245,220,1)');
  grad.addColorStop(0.12, 'rgba(255,225,160,0.85)');
  grad.addColorStop(0.3, 'rgba(255,170,70,0.28)');
  grad.addColorStop(0.6, 'rgba(255,120,30,0.07)');
  grad.addColorStop(1.0, 'rgba(255,100,20,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// tint: another star's colour (a red dwarf glows redder); none = the Sun's own warm glow.
export function sunGlow(radius, tint = null) {
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map: glowTexture(), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true,
  }));
  if (tint) sprite.material.color.copy(tint);
  sprite.scale.setScalar(radius * 9);
  return sprite;
}

// A distant star on the star map (another planetary system, or the Sun seen from
// far away): the same glow, but always the same size ON SCREEN however far it is
// (sizeAttenuation off), like a real star in the night sky.
export function starMarker(color) {
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map: glowTexture(), color, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true,
    sizeAttenuation: false,
  }));
  sprite.scale.setScalar(0.06);     // a fraction of the screen's height
  return sprite;
}

// ---------------------------------------------------------------- Saturn's rings
// One flat ring (a disc with a hole) whose see-through-ness changes with the
// distance from Saturn, painted from NASA's ring table (web_view.ring_bands):
// each band's OPACITY = 1 - e^(-optical depth) and its brightness from its
// albedo. The picture is a 1-pixel-tall strip, inner edge on the left, outer
// edge on the right; the ring's texture coordinates are set so "across the
// strip" means "outward from Saturn".
export function saturnRings(bands) {
  const inner = Math.min(...bands.map((b) => b.inner));
  const outer = Math.max(...bands.map((b) => b.outer));
  const width = 1024;
  const c = document.createElement('canvas');
  c.width = width; c.height = 1;
  const g = c.getContext('2d');
  const img = g.createImageData(width, 1);
  for (let x = 0; x < width; x++) {
    const r = inner + (outer - inner) * (x + 0.5) / width;
    const band = bands.find((b) => r >= b.inner && r <= b.outer);
    // Real rings aren't flat colours: a gentle ripple (fixed, not random) hints at the many ringlets.
    const ripple = 0.85 + 0.15 * Math.sin(r * 2400) * Math.sin(r * 370);
    if (band) {
      img.data.set([band.color[0] * 255 * ripple, band.color[1] * 255 * ripple, band.color[2] * 255 * ripple,
        Math.min(1, band.opacity * ripple) * 255], x * 4);
    }
  }
  g.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;

  const geometry = new THREE.RingGeometry(inner, outer, 256, 1);
  // Re-map texture coordinates: u = how far out (0 at the inner edge, 1 at the outer edge).
  const pos = geometry.attributes.position, uv = geometry.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const r = Math.hypot(pos.getX(i), pos.getY(i));
    uv.setXY(i, (r - inner) / (outer - inner), 0.5);
  }
  geometry.rotateX(-Math.PI / 2);   // RingGeometry lies in the x-y plane; the equator is the x-z plane
  // Lit by the Sun like everything else. In 2026 the Sun is only 4 deg below the
  // ring plane (measured from NASA's data: Saturn passed its ring-plane crossing in
  // 2025), so it barely lights the rings and they look dark, as in real photos
  // of 2026 (by 2032 it will be 27 deg). A little "exposure" (emissive) keeps
  // their structure readable even then.
  const material = new THREE.MeshLambertMaterial({
    map: tex, transparent: true, side: THREE.DoubleSide, depthWrite: false,
    emissive: 0xffffff, emissiveMap: tex, emissiveIntensity: 0.22,
  });
  return new THREE.Mesh(geometry, material);
}

// ---------------------------------------------------------------- asteroid dots
// A whole swarm (1,490 main-belt asteroids, say) is ONE object: one list of
// positions that the graphics card draws in a single step ("draw call").
// The classic view needed a send-budget and resize tricks for this; here
// every dot moves every frame at no extra cost.
// Dots have a fixed size in PIXELS, so the belt looks equally fine from close
// up or from the edge of the Solar System. Each dot is drawn round with a
// soft edge, and destroyed asteroids (experiments) are skipped.
export function dotMaterial(color, sizePx) {
  return new THREE.ShaderMaterial({
    uniforms: { color: { value: color }, size: { value: sizePx } },
    vertexShader: /* glsl */ `
      #include <common>
      #include <logdepthbuf_pars_vertex>
      attribute float alive;
      uniform float size;
      varying float vAlive;
      void main() {
        vAlive = alive;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = size;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */ `
      #include <logdepthbuf_pars_fragment>
      uniform vec3 color; varying float vAlive;
      void main() {
        #include <logdepthbuf_fragment>
        float r = length(gl_PointCoord - 0.5) * 2.0;     // 0 at the centre of the dot, 1 at its edge
        if (vAlive < 0.5 || r > 1.0) discard;
        gl_FragColor = vec4(color, 1.0 - smoothstep(0.55, 1.0, r));
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false,
  });
}

// ---------------------------------------------------------------- the real sky's stars
// 9,096 catalogue stars as ONE set of points (the classic view merged 9,096
// little boxes into one compound). Each star brings its own colour (from its
// temperature) and its own size (from its brightness), both worked out in
// Python with realsky.py's rules. The size comes as an ANGLE (radians of sky)
// and becomes pixels with pxPerRad = screen height / field of view.
export function starMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { pxPerRad: { value: 800 } },
    vertexShader: /* glsl */ `
      #include <common>
      #include <logdepthbuf_pars_vertex>
      attribute float size;
      attribute vec3 tint;
      uniform float pxPerRad;
      varying vec3 vTint;
      void main() {
        vTint = tint;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = max(size * pxPerRad * 1.6, 1.5);   // never smaller than ~1.5 pixels
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */ `
      #include <logdepthbuf_pars_fragment>
      varying vec3 vTint;
      void main() {
        #include <logdepthbuf_fragment>
        float r = length(gl_PointCoord - 0.5) * 2.0;
        if (r > 1.0) discard;
        gl_FragColor = vec4(vTint, 1.0 - smoothstep(0.35, 1.0, r));
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}

// ---------------------------------------------------------------- fading trails
// Each trail point carries the simulated time it was recorded ("stamp", in
// days). The shader fades it with its AGE: newest = full colour, oldest
// (2 orbits ago) = nearly gone. Doing it on the graphics card means nothing
// has to be recomputed in JavaScript as the trail ages.
export function trailMaterial(color) {
  return new THREE.ShaderMaterial({
    uniforms: {
      color: { value: color },
      now: { value: 0 },          // current simulated time, days
      span: { value: 1 },         // age at which a point has faded (days)
      faintest: { value: 0.06 },  // how faint the oldest part gets
    },
    vertexShader: /* glsl */ `
      #include <common>
      #include <logdepthbuf_pars_vertex>
      attribute float stamp;
      uniform float now; uniform float span; uniform float faintest;
      varying float vAlpha;
      void main() {
        float fresh = clamp(1.0 - (now - stamp) / span, 0.0, 1.0);
        vAlpha = mix(faintest, 1.0, fresh * fresh);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */ `
      #include <logdepthbuf_pars_fragment>
      uniform vec3 color; varying float vAlpha;
      void main() {
        #include <logdepthbuf_fragment>
        gl_FragColor = vec4(color, vAlpha);
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false,
  });
}
