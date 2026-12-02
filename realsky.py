"""
realsky.py - the REAL night sky: NASA's Milky Way and the ~9,100 stars you
can see with the naked eye, each where it really is.

Nothing here is loaded until "Real sky" is clicked in the sidebar.

TWO PARTS
---------
1. prepare()  - downloads and converts the data, ONCE (then it's cached in
                data/sky/). It runs in a separate process, so the 3D view
                keeps running while it works (see visualize._start_process_job).
2. RealSky    - draws it in the 3D view, like starfield.py but real.

WHERE THE DATA COMES FROM
-------------------------
* The Milky Way's glow: NASA's "Deep Star Maps 2020" (Goddard Space Flight
  Center Scientific Visualization Studio, from ESA's Gaia DR2, Hipparcos-2
  and Tycho-2: ~1.7 billion stars). We use the "Milky Way" version, which
  has the bright stars taken out, because we draw those ourselves (sharp).
  Credit: NASA/Goddard Space Flight Center Scientific Visualization Studio.
  Gaia DR2: ESA/Gaia/DPAC.
* The bright stars: the Yale Bright Star Catalogue (5th edition, catalogue
  V/50 at the CDS VizieR service): every star down to magnitude ~6.5, the
  faintest a sharp eye sees on a dark night.

THE COORDINATE PROBLEM
----------------------
Star catalogues use EQUATORIAL coordinates: right ascension (RA, the
sky's "longitude") and declination (Dec, its "latitude"), measured from
Earth's equator. Our simulation uses ECLIPTIC coordinates: measured from
the plane of Earth's orbit (that's what NASA Horizons gives us). The two
planes are tilted by Earth's axial tilt, the obliquity: 23.44 degrees. So
every star is turned by 23.44 degrees around the x axis (which points at
the spring equinox, where the two planes cross).

STAR COLOURS ARE TEMPERATURES
-----------------------------
A star glows like any hot object: red when "cool" (~3,000 K, Betelgeuse),
yellow-white like the Sun (5,800 K), blue-white when very hot (~12,000 K,
Rigel). Astronomers measure colour as "B-V": how much fainter a star is in
blue light than in yellow-green light. Bigger B-V = redder = cooler.
"""

import json
import math
import os
from pathlib import Path

import numpy as np

SKY_DIR = Path(__file__).parent / "data" / "sky"
MILKY_WAY_URL = "https://svs.gsfc.nasa.gov/vis/a000000/a004800/a004851/milkyway_2020_4k.exr"
MILKY_WAY_EXR = SKY_DIR / "milkyway_2020_4k.exr"      # NASA's file: 4096 x 2048, HDR, ~36 MB
MILKY_WAY_JPG = SKY_DIR / "milkyway_ecliptic.jpg"     # ours: turned to ecliptic coordinates, ~3 MB
STARS_FILE = SKY_DIR / "bright_stars.json"

# VizieR (the astronomers' catalogue service) has mirrors; if one is down, try the next.
VIZIER_MIRRORS = ["https://vizier.cds.unistra.fr", "https://vizier.cfa.harvard.edu",
                  "https://vizier.iucaa.in"]
BSC_QUERY = ("/viz-bin/asu-tsv?-source=V/50/catalog&-out=HR,Name,RAJ2000,DEJ2000,Vmag,B-V"
             "&-out.max=unlimited")

OBLIQUITY_DEG = 23.4392911     # Earth's axial tilt at J2000, the angle between equator and ecliptic
TEXTURE_SIZE = (4096, 2048)    # width x height of the picture we wrap around the sky
# Tone mapping (measured on NASA's map: darkest sky, at the galactic poles, ~0.004;
# median pixel 0.014; Cygnus 0.05; the galactic centre 0.11; brightest 0.1% above 0.41)
BLACK_FLUX = 0.004             # shown as black: the emptiest sky, so space looks dark, not grey
WHITE_FLUX = 0.25              # shown as full white: the bright core of the Milky Way and above
TONE_POWER = 1 / 1.5           # how much the faint glow is lifted (1 = not at all)

# Drawing (see camera.py: VPython only draws between d/100 and 10*d, d = look distance)
GLOW_RADIUS_FACTOR = 9.0       # the Milky Way sphere: just inside the far limit, so it hides nothing
STAR_RADIUS_FACTOR = 8.0       # stars: just in front of the glow
BASE_RADIUS = 1000.0           # stars are built at this radius, then rescaled (like starfield.py)
FAINTEST_MAG = 6.5             # the faintest stars in the catalogue
GLOW_BRIGHTNESS = 1.0          # default strength of the Milky Way's glow (0 = off, 1 = full)


# ---------------------------------------------------------------------------
# Part 1: preparing the data (runs once, in a separate process)
# ---------------------------------------------------------------------------
def prepare(progress=None):
    """Download and convert everything the real sky needs. Cached: instant next time."""
    progress = progress or (lambda f: None)
    SKY_DIR.mkdir(parents=True, exist_ok=True)
    if not MILKY_WAY_JPG.exists():
        if not MILKY_WAY_EXR.exists():
            _download(MILKY_WAY_URL, MILKY_WAY_EXR, lambda f: progress(0.75 * f))
        progress(0.78)
        _save_jpg(milky_way_texture(_read_exr(MILKY_WAY_EXR)), MILKY_WAY_JPG)
        MILKY_WAY_EXR.unlink()      # 36 MB we no longer need: the 2.5 MB picture is what we use
    progress(0.9)
    if not STARS_FILE.exists():
        stars = parse_bright_star_catalogue(_fetch_catalogue())
        STARS_FILE.write_text(json.dumps(stars), encoding="utf-8")
    progress(1.0)
    stars = json.loads(STARS_FILE.read_text(encoding="utf-8"))
    return {"stars": len(stars), "texture": MILKY_WAY_JPG.name}


def _download(url, path, progress):
    """Download a big file in pieces, reporting progress, and save it safely (see nasa_api)."""
    from urllib.request import Request, urlopen
    import nasa_api

    temp = path.with_name(path.name + ".part")
    with urlopen(Request(url, headers={"User-Agent": "solar-system-simulator"}), timeout=60) as response:
        total = int(response.headers.get("Content-Length", 0)) or None
        done = 0
        with open(temp, "wb") as out:
            while chunk := response.read(1 << 20):     # 1 MB at a time
                out.write(chunk)
                done += len(chunk)
                if total:
                    progress(done / total)
    nasa_api.replace_file(temp, path)


def _fetch_catalogue():
    """The Yale Bright Star Catalogue as text, from the first VizieR mirror that answers."""
    from urllib.request import Request, urlopen
    errors = []
    for mirror in VIZIER_MIRRORS:
        try:
            request = Request(mirror + BSC_QUERY, headers={"User-Agent": "solar-system-simulator"})
            with urlopen(request, timeout=60) as response:
                text = response.read().decode("utf-8", errors="replace")
            if "RAJ2000" in text:
                return text
            errors.append(f"{mirror}: unexpected answer")
        except Exception as e:      # this mirror is down: try the next one
            errors.append(f"{mirror}: {e}")
    raise RuntimeError("No VizieR mirror answered: " + "; ".join(errors))


def parse_bright_star_catalogue(text):
    """
    Turn VizieR's table into a list of stars: [ra_deg, dec_deg, magnitude, b_minus_v, name].

    Positions come as "05 55 10.3" (hours minutes seconds) and "+07 24 25"
    (degrees arcminutes arcseconds). One hour of RA = 15 degrees, because
    the sky turns 360 degrees in 24 hours.
    """
    stars = []
    for line in text.splitlines():
        cols = line.split("\t")
        if len(cols) < 6 or not cols[0].strip().isdigit():
            continue                     # header, units row, or comment
        ra, dec, vmag, bv = cols[2].split(), cols[3].split(), cols[4].strip(), cols[5].strip()
        if len(ra) != 3 or len(dec) != 3 or not vmag:
            continue                     # a few entries (novae, non-stars) have no position
        ra_deg = 15.0 * (float(ra[0]) + float(ra[1]) / 60 + float(ra[2]) / 3600)
        sign = -1.0 if dec[0].startswith("-") else 1.0
        dec_deg = sign * (abs(float(dec[0])) + float(dec[1]) / 60 + float(dec[2]) / 3600)
        stars.append([round(ra_deg, 5), round(dec_deg, 5), float(vmag),
                      float(bv) if bv else 0.6, " ".join(cols[1].split())])
    return stars


def _read_exr(path):
    """NASA's HDR picture as a (height, width, 3) array of LINEAR light (0 = black, 1 = brightest)."""
    import OpenEXR
    return np.asarray(OpenEXR.File(str(path)).channels()["RGB"].pixels, dtype=np.float32)


def _save_jpg(rgb, path):
    from PIL import Image
    import io
    import nasa_api
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, "JPEG", quality=90)
    temp = path.with_name(path.name + ".part")
    temp.write_bytes(buffer.getvalue())
    nasa_api.replace_file(temp, path)


def equatorial_to_ecliptic(v):
    """Turn (N, 3) unit vectors from equatorial to ecliptic axes: a 23.44-degree turn around x."""
    e = math.radians(OBLIQUITY_DEG)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([x, math.cos(e) * y + math.sin(e) * z, -math.sin(e) * y + math.cos(e) * z], axis=-1)


def ecliptic_to_equatorial(v):
    """The same turn backwards."""
    e = math.radians(OBLIQUITY_DEG)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([x, math.cos(e) * y - math.sin(e) * z, math.sin(e) * y + math.cos(e) * z], axis=-1)


def radec_to_vector(ra_deg, dec_deg):
    """Right ascension and declination (degrees) -> unit vector in equatorial axes."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def milky_way_texture(linear, size=TEXTURE_SIZE):
    """
    Re-draw NASA's map so it wraps correctly around a VPython sphere in OUR coordinates.

    NASA's map is a "plate carree" picture of the sky in equatorial
    coordinates: RA 0h in the middle, RA growing to the LEFT (as you see the
    sky from inside, looking out), north at the top.

    A VPython sphere wraps a picture like this (measured in a test: a picture
    whose colours encoded their own position, viewed from inside):
        across (u, 0..1): u = 0.5 + angle(x_screen, z_screen) / 360 degrees
        down   (v, 0..1): top = screen up (+y), bottom = down (-y)
    And our screen axes are (x, z, -y) of the ecliptic (see visualize.to_scene).

    So for EVERY pixel of the new picture we ask: which direction in the sky
    does this pixel show, and what colour does NASA's map have there? That
    is "reprojection", done for all 8 million pixels at once with NumPy.
    """
    width, height = size
    u = (np.arange(width) + 0.5) / width
    v = (np.arange(height) + 0.5) / height
    angle = (u[None, :] - 0.5) * 2 * np.pi          # around the screen's y axis
    lat = (0.5 - v[:, None]) * np.pi                # +90 deg at the top
    # Direction in SCREEN axes, then in ecliptic axes (screen = (x, z, -y) of the ecliptic)
    xs, ys, zs = np.cos(lat) * np.sin(angle), np.sin(lat) * np.ones_like(angle), np.cos(lat) * np.cos(angle)
    ecliptic = np.stack([xs, -zs, ys], axis=-1)
    q = ecliptic_to_equatorial(ecliptic)
    ra = np.degrees(np.arctan2(q[..., 1], q[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(q[..., 2], -1, 1)))
    # Where that RA/Dec is in NASA's picture (RA 0 in the middle, growing to the left)
    src_h, src_w = linear.shape[:2]
    col = ((180.0 - ra) / 360.0 * src_w - 0.5) % src_w
    row = np.clip((90.0 - dec) / 180.0 * src_h - 0.5, 0, src_h - 1)
    picture = _bilinear(linear, row, col)
    return tone_map(picture)


def _bilinear(img, row, col):
    """Sample img at fractional (row, col): blend the 4 nearest pixels (wraps around in col)."""
    h, w = img.shape[:2]
    r0 = np.floor(row).astype(int)
    c0 = np.floor(col).astype(int)
    fr, fc = (row - r0)[..., None], (col - c0)[..., None]
    r1, c1 = np.minimum(r0 + 1, h - 1), (c0 + 1) % w
    top = img[r0, c0] * (1 - fc) + img[r0, c1] * fc
    bottom = img[r1, c0] * (1 - fc) + img[r1, c1] * fc
    return top * (1 - fr) + bottom * fr


def tone_map(linear):
    """
    Light values -> screen colours (0..255), like developing a photo:
      * a BLACK POINT: the emptiest sky becomes black (otherwise the faint
        glow of millions of unresolved stars makes all of space look grey),
      * a WHITE POINT: the bright core of the Milky Way becomes white,
      * in between a power curve lifts the faint parts a little, because
        our eyes (and screens) are not linear: half the light looks much
        more than half as bright.
    """
    x = np.clip((linear - BLACK_FLUX) / (WHITE_FLUX - BLACK_FLUX), 0, 1)
    return (255 * x ** TONE_POWER).round().astype(np.uint8)


def star_color(b_minus_v):
    """
    A star's colour from its B-V index, in two steps:
    1. B-V -> surface temperature (Ballesteros 2012, a fit to blackbody light):
           T = 4600 K * (1/(0.92 BV + 1.7) + 1/(0.92 BV + 0.62))
    2. temperature -> RGB, with a standard fit to the colour of a glowing
       body (Tanner Helland's approximation of blackbody colours).
    Returns (r, g, b) in 0..1, brightest channel = 1.
    """
    bv = min(max(b_minus_v, -0.4), 2.0)
    t = 4600.0 * (1 / (0.92 * bv + 1.7) + 1 / (0.92 * bv + 0.62)) / 100.0
    r = 255.0 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * math.log(t) - 161.12 if t <= 66 else 288.12 * (t - 60) ** -0.0755
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.52 * math.log(t - 10) - 305.04)
    rgb = [min(max(c, 0.0), 255.0) for c in (r, g, b)]
    top = max(rgb)
    return tuple(c / top for c in rgb)


def star_temperature(b_minus_v):
    """Surface temperature in kelvin from B-V (step 1 of star_color)."""
    bv = min(max(b_minus_v, -0.4), 2.0)
    return 4600.0 * (1 / (0.92 * bv + 1.7) + 1 / (0.92 * bv + 0.62))


def star_directions(stars):
    """Unit vectors in ECLIPTIC axes for a list of catalogue stars."""
    arr = np.array([[s[0], s[1]] for s in stars])
    return equatorial_to_ecliptic(radec_to_vector(arr[:, 0], arr[:, 1]))


def star_look(magnitude):
    """
    (size factor, brightness) for a star of this magnitude.

    Magnitudes are backwards and logarithmic: 5 magnitudes = 100 times
    fainter, so each magnitude is 2.512 times fainter. Sirius is -1.46, the
    faintest here are 6.5: Sirius sends us ~1,500 times more light. A screen
    can't show that range, so it's squeezed: the size grows with the 8th
    root of the light, and the colour's brightness with a gentler curve.
    """
    flux = 10 ** (-0.4 * (magnitude - FAINTEST_MAG))          # 1 for the faintest star
    size = 0.0011 * flux ** 0.125
    brightness = min(1.0, 0.3 + 0.7 * (FAINTEST_MAG - magnitude) / 5.0)
    return size, brightness


# ---------------------------------------------------------------------------
# Part 2: drawing it (in the 3D view)
# ---------------------------------------------------------------------------
class RealSky:
    """
    The Milky Way picture on a big sphere around the camera, plus the bright
    stars as one compound of tiny glowing boxes in front of it. Both follow
    the camera (no parallax: real stars are far too far away to shift), like
    starfield.py's skybox.
    """

    def __init__(self, to_scene_direction):
        """to_scene_direction: function (N, 3) ecliptic unit vectors -> (N, 3) screen vectors."""
        from vpython import box, compound, sphere, vector

        stars = json.loads(STARS_FILE.read_text(encoding="utf-8"))
        self.count = len(stars)
        directions = to_scene_direction(star_directions(stars))
        parts = []
        for star, d in zip(stars, directions):
            size, brightness = star_look(star[2])
            r, g, b = star_color(star[3])
            s = BASE_RADIUS * size
            parts.append(box(pos=vector(*d) * BASE_RADIUS, size=vector(s, s, s),
                             color=vector(r, g, b) * brightness, emissive=True, shininess=0))
        self.stars = compound(parts, origin=vector(0, 0, 0))
        self.stars.emissive = True
        self.base_size = vector(self.stars.size)

        self.glow = sphere(pos=vector(0, 0, 0), radius=GLOW_RADIUS_FACTOR, texture=_texture_url(),
                           emissive=True, shininess=0, color=vector(1, 1, 1) * GLOW_BRIGHTNESS)
        self._d = None

    def follow(self, camera_pos, look_distance):
        """Keep the sky centred on the camera and just inside VPython's drawing range."""
        if not self.stars.visible:
            return
        if not self.stars.pos.equals(camera_pos):
            self.stars.pos = camera_pos
            self.glow.pos = camera_pos
        if self._d is None or abs(look_distance - self._d) > 0.03 * self._d:
            self._d = look_distance
            self.stars.size = self.base_size * (STAR_RADIUS_FACTOR * look_distance / BASE_RADIUS)
            self.glow.radius = GLOW_RADIUS_FACTOR * look_distance

    def set_glow(self, brightness):
        self.glow.color = vector_gray(brightness)

    @property
    def visible(self):
        return self.stars.visible

    @visible.setter
    def visible(self, value):
        self.stars.visible = value
        self.glow.visible = value
        self._d = None if value else self._d


def vector_gray(level):
    from vpython import vector
    return vector(level, level, level)


def _texture_url():
    """
    VPython's little web server looks for picture files relative to the
    folder Python was started from, so give the path from there.
    """
    try:
        rel = os.path.relpath(MILKY_WAY_JPG, os.getcwd())
    except ValueError:                     # a different drive (Windows)
        rel = str(MILKY_WAY_JPG)
    return rel.replace(os.sep, "/")


if __name__ == "__main__":
    print(prepare(progress=lambda f: print(f"  {f:.0%}", end="\r")))
