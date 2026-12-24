// portal.js - the zoom portal to the Live Satellite Tracker (a separate project:
// https://um00.github.io/Live-Satellite-Tracker/).
//
// Fly close to Earth and the view fades into the tracker: the ISS, Hubble and
// every Starlink where they are RIGHT NOW. "Back to the Solar System" fades out
// again. The two projects stay separate programs, joined only by a web address,
// so each keeps working (and is updated) on its own.
//
// WHY "RIGHT NOW" AND NOT THE SIMULATION'S DATE: planets follow Newton's laws,
// which stay accurate for years. Satellites also feel air drag, and the ISS
// fires its engines now and then, so their orbit data goes stale within days.
// The tracker downloads fresh data and shows the real present. A satellite
// shown at a simulated date a year away would be a guess, so we don't.
//
// LAZY: nothing is loaded until the portal opens, and the tracker is removed
// from the page when you come back (it runs its own 3D view, which would
// otherwise keep the graphics card busy).

export const TRACKER_URL = 'https://um00.github.io/Live-Satellite-Tracker/';
const ENTER = 2.5;               // opens when you come within 2.5 drawn Earth radii of its centre...
const LEAVE = 4;                 // ...and only again after you've been out past 4 (so it doesn't reopen at once)
const BACK_OUT = 6;              // coming back, the camera is put 6 radii out
const FADE_MS = 600;             // the fade, as in style.css
const SLOW_MS = 20000;           // no answer after this long: offer a plain link instead

export class Portal {
  constructor(box) {
    this.box = box;
    this.frame = null;
    this.open = false;
    this.covering = false;       // fully faded in: the simulator can stop drawing underneath
    this.armed = null;           // null = don't know yet; false = inside the zone; true = may open
    this.enabled = true;         // the sidebar's tick box
    box.querySelector('#portal-back').onclick = () => this.close();
  }

  // Each frame (Solar System only): open when the camera ENTERS the zone round Earth.
  // byYou: false while the camera rides along with something else or flies by
  // itself (a spacecraft leaving Earth passes right through the zone).
  check(cameraPos, earth, byYou = true) {
    if (this.open || !earth) return;
    const d = cameraPos.distanceTo(earth.pos) / earth.radius;
    if (this.armed === null) this.armed = d > ENTER;      // starting inside doesn't count
    else if (d < ENTER && this.armed) { this.armed = false; if (byYou) this.enter(); }
    else if (d > LEAVE) this.armed = true;
  }

  enter() {
    if (this.open || !this.enabled) return;
    this.open = true;
    this.onOpen?.();
    const status = this.box.querySelector('#portal-status');
    this.box.hidden = false;
    if (!navigator.onLine) {
      status.textContent = 'The satellite tracker needs the internet (its orbit data comes from CelesTrak).';
    } else {
      status.textContent = 'Loading the Live Satellite Tracker…';
      const frame = document.createElement('iframe');
      frame.src = TRACKER_URL;
      frame.title = 'Live Satellite Tracker';
      // geolocation: the tracker may ask where you are, for passes over you. Your
      // location stays in the browser either way (see the tracker's README).
      frame.allow = 'geolocation; fullscreen';
      frame.referrerPolicy = 'no-referrer';
      frame.addEventListener('load', () => { status.textContent = ''; clearTimeout(this.slow); });
      this.slow = setTimeout(() => {
        status.innerHTML = `The tracker is taking a long time. <a href="${TRACKER_URL}" target="_blank" rel="noopener">Open it in a new tab</a>?`;
      }, SLOW_MS);
      this.box.querySelector('.portal-view').appendChild(frame);
      this.frame = frame;
    }
    requestAnimationFrame(() => this.box.classList.add('shown'));    // fade in (CSS transition)
    this.fade = setTimeout(() => { this.covering = true; }, FADE_MS);
  }

  close() {
    if (!this.open) return;
    this.covering = false;       // the simulator draws again, under the fading tracker
    clearTimeout(this.fade); clearTimeout(this.slow);
    this.onClose?.();
    this.box.classList.remove('shown');
    setTimeout(() => {
      this.box.hidden = true;
      this.frame?.remove();      // stop the tracker (and its 3D view) completely
      this.frame = null;
      this.open = false;
    }, FADE_MS);
  }

  // Where to put the camera on the way back: out along the line it came in on.
  backOut(cameraPos, earth) {
    const dir = cameraPos.clone().sub(earth.pos);
    if (dir.lengthSq() === 0) dir.set(0, 0.3, 1);
    return earth.pos.clone().addScaledVector(dir.normalize(), BACK_OUT * earth.radius);
  }
}
