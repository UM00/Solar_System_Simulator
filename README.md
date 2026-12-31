# 🪐 Solar System Simulator

**A real-data N-body simulation of the Solar System in Python, from NASA's measurements to a 3D view you can fly through.**

The planets, moons, asteroid belt and Saturn's rings all start from **NASA/JPL's measured positions** on a chosen date, move under
**Newton's gravity**, and are **checked against where NASA says they really were**. After a simulated year, Earth lands about
**50–110 km** from its real position, out of a ~940-million-km journey.

**🌐 Website with a 3D demo you can fly through:** [um00.github.io/Solar_System_Simulator](https://um00.github.io/Solar_System_Simulator/)
(a recorded year of the real simulation, built with Astro from [`site/`](site/)).

**🛰️ Companion project:** [Live Satellite Tracker](https://um00.github.io/Live-Satellite-Tracker/)
([code](https://github.com/UM00/Live-Satellite-Tracker)): the ISS, Hubble and every Starlink where they are right now.
Fly close to Earth in the web view and it opens inside the simulator ([more below](#️-companion-project-live-satellite-tracker)).

![Inner Solar System with the asteroid belt](docs/images/overview.jpg)

<!-- AUTO:STATS -->
**29 Python files · 9,301 lines**, most of them comments explaining the physics for beginners.
<!-- /AUTO:STATS -->

---

## ✨ What it does

| | |
|---|---|
| 🌍 **Real starting data** | Positions and velocities from NASA JPL **Horizons**; masses as NASA's precisely measured **GM** values |
| 🧮 **N-body physics** | Every body pulls every other; **velocity Verlet** (symplectic) integrator keeps energy steady for millions of steps |
| 🌙 **Moons** | Any of ~460 moons NASA tracks (Galilean moons, Titan…), with tidally locked spin from Kepler's laws |
| ☄️ **Asteroid belt & Trojans** | ~1,800 real asteroids converted from NASA orbital elements with **Kepler's equation**; Kirkwood gaps and Jupiter's L4/L5 Trojans emerge from the data |
| 🪐 **Saturn's rings** | NASA's measured ring radii, optical depth (see-through-ness) and real ring-plane orientation |
| 🧭 **Real spin axes** | Every planet's axis from NASA pole data; reproduces Saturn's 2025 ring-plane crossings to within 0.04° |
| 🚀 **Free-flying camera** | Spaceship-style controls with inertia, follow any body, smooth flights |
| 🧪 **What-if experiments** | Change any body's mass, its speed, or the strength of gravity itself, or pick a preset ("what if Earth stopped?"): adaptive time steps and momentum-conserving collisions keep the results honest |
| 🔭 **Real events** | Predicts eclipses and the 2029 Apophis flyby from NASA's January 2026 positions, then compares with NASA: all four eclipses come out within 35 seconds |
| 🧮 **Physics lab** | Newton against Einstein for Mercury's orbit (our relativity gives 42.8″ per century, theory says 43.0″), four integrators raced against each other, and the butterfly effect |
| 🛰️ **Mission planner** | Plan a 2026 trip to Mars with a porkchop plot (60,551 possible trips), fly it in 3D, and replay the real Juno and New Horizons gravity assists |
| 🌠 **The real sky** | NASA's Milky Way and the 9,096 stars of the Yale Bright Star Catalogue, each where it really is |
| 🌌 **Other star systems** (web view) | TRAPPIST-1, TOI-178, 55 Cancri and five more from NASA's **Exoplanet Archive**: distant stars in their real sky directions; fly to one and its planets load (orbits from Kepler's third law, positions from transit times, the same Newtonian physics), with our own planets' orbits drawn alongside for scale |
| 📉 **Light curves** (web view) | Watch another star dim as a planet crosses in front of it, the way most planets are found: a live brightness graph, a true-size view from Earth, and a two-year report next to NASA's numbers (TRAPPIST-1's dips agree to within 0.004 percentage points) |
| 🛰️ **Live satellites** (web view) | Fly close to Earth and the view fades into the [Live Satellite Tracker](https://github.com/UM00/Live-Satellite-Tracker), a companion project: the ISS, Hubble and every Starlink where they are right now |
| ✅ **Self-checking** | `check_accuracy.py` measures energy conservation and compares against NASA |
| 📘 **A 90+ page guide** | [`docs/Solar_System_Simulator_Guide.pdf`](docs/Solar_System_Simulator_Guide.pdf) explains all the physics and code for beginners |

## 📸 Screenshots

| Saturn with its rings and moons | Jupiter and the Galilean moons |
|---|---|
| ![Saturn](docs/images/saturn.jpg) | ![Jupiter](docs/images/jupiter.jpg) |
| **Earth and the Moon** | **The control panel** (press <kbd>H</kbd>; web view shown) |
| ![Earth](docs/images/earth.jpg) | ![Controls](docs/images/web_controls.jpg) |
| **TRAPPIST-1's planets, with its live light curve** | **TRAPPIST-1 e crossing its star, seen from Earth** |
| ![TRAPPIST-1](docs/images/star_system.jpg) | ![A planet crossing its star](docs/images/transit_view.jpg) |
| **Every 2026 trip to Mars** (porkchop plot) | **Fly close to Earth: the Live Satellite Tracker** |
| ![Porkchop plot](docs/images/porkchop_2026.png) | ![The satellite tracker inside the simulator](docs/images/satellite_portal.jpg) |

## 🛰️ Companion project: Live Satellite Tracker

This simulator follows the planets for years with Newton's gravity. Its sister project zooms in on Earth and follows what's in orbit
around it **today**.

**[▶ Open it](https://um00.github.io/Live-Satellite-Tracker/)** · **[Code](https://github.com/UM00/Live-Satellite-Tracker)**

- 🌍 **A live 3D globe** with the ISS, Tiangong, Hubble and about 11,000 Starlinks where they are right now
- 🔭 **Passes over you**, in plain words: *"05:40, look south-east, as bright as Venus"*, with a chart of your sky
- ☀️ **The ISS crossing the Sun or the Moon**, and how far to travel to see it
- 🔎 **Any object in orbit**, found by name or catalogue number, down to old rocket stages
- 💥 **Close approaches** between satellites, with a live countdown

**How they connect.** In this simulator's web view (`python main.py --viewer web`), fly close to Earth and the screen fades into the
tracker; **← Back to the Solar System** (or <kbd>Esc</kbd>) brings you back, following Earth. The two stay separate programs, joined only by
the tracker's web address ([`web/portal.js`](web/portal.js)), so each keeps working and is updated on its own. The tick box
"🛰️ Live satellites when you fly close to Earth" in the Display section switches the portal off.

**Why "right now" and not the simulation's date.** Planets follow Newton's laws, which stay accurate for years. Satellites also feel the top
of the atmosphere, and the ISS fires its engines now and then, so their orbit data ([CelesTrak](https://celestrak.org)) is only good for a few
days. The tracker uses **SGP4**, the standard formula for predicting satellites from that data, and always shows the real present.

**What they share.** Both draw with Three.js 0.170 and use the same Earth maps. The tracker's sidereal time (how far Earth has turned),
its night-lights and air shaders, and its star catalogue all started in this project.

## 🚀 Quick start

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py --viewer web         # the web view (Three.js): everything, including other stars
python main.py                      # the classic view (VPython)
```

The first start downloads NASA's data, so it needs the internet and takes longer; after that the data is kept in `data/`.

| | Classic view (VPython) | Web view (Three.js) |
|---|:---:|:---:|
| Solar System, moons, asteroid belt, Saturn's rings | ✅ | ✅ |
| Experiments, real events, Physics lab, Mission planner, real sky | ✅ | ✅ |
| Planet maps: Earth's clouds and city lights, the Moon's face... | | ✅ |
| Other star systems, light curves, live satellites | | ✅ |

Without the 3D view, from the command line:

```powershell
python check_accuracy.py            # tests the physics against NASA
python exoplanets.py TRAPPIST-1     # another star's planets, and whether their orbits are stable
python transits.py TRAPPIST-1       # how that star dims as its planets cross it, next to NASA's numbers
python nasa_api.py                  # what NASA's data looks like
```

**Flying:** <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> thrust · <kbd>E</kbd>/<kbd>Q</kbd> up/down · arrows turn ·
hold the left mouse button to steer · mouse wheel to glide · <kbd>Shift</kbd> faster · <kbd>H</kbd> control panel.

## ⚙️ How it works

Every frame, the simulation steps forward with Newton's gravity, then the 3D view and camera catch up:

```mermaid
flowchart LR
    A["NASA data<br/>(positions, GM,<br/>orbital elements)"] --> B["Bodies"]
    B --> C["Newton's gravity<br/>a = G Σ m · r / |r|³"]
    C --> D["Velocity Verlet<br/>kick · drift · kick"]
    D --> C
    D --> E["3D view in the browser<br/>VPython or Three.js"]
    D --> F["Accuracy check<br/>vs NASA"]
```

How the files depend on each other. This diagram is **generated from the code's `import` lines**:

<!-- AUTO:ARCHITECTURE -->
```mermaid
flowchart LR
    NASA[("NASA / JPL<br/>Horizons · SBDB")]
    subgraph layer_Entry_points["Entry points"]
        main["main.py"]
        check_accuracy["check_accuracy.py"]
        record_demo["record_demo.py"]
    end
    subgraph layer_NASA_data["NASA data"]
        nasa_api["nasa_api.py"]
        data_sources["data_sources.py"]
        orbital_elements["orbital_elements.py"]
        exoplanets["exoplanets.py"]
    end
    subgraph layer_Physics_engine["Physics engine"]
        body["body.py"]
        physics["physics.py"]
        integrator["integrator.py"]
        simulation["simulation.py"]
        experiments["experiments.py"]
        events["events.py"]
        physics_lab["physics_lab.py"]
        mission_planner["mission_planner.py"]
        gravity_assist["gravity_assist.py"]
        transits["transits.py"]
    end
    subgraph layer_3D_view["3D view"]
        visualize["visualize.py"]
        camera["camera.py"]
        trails["trails.py"]
        starfield["starfield.py"]
        realsky["realsky.py"]
        swarm_view["swarm_view.py"]
        rings["rings.py"]
        ui_theme["ui_theme.py"]
        mission_view["mission_view.py"]
        scene_scale["scene_scale.py"]
        web_view["web_view.py"]
        menus["menus.py"]
    end
    check_accuracy --> data_sources
    check_accuracy --> integrator
    check_accuracy --> simulation
    data_sources --> body
    data_sources --> nasa_api
    data_sources --> orbital_elements
    data_sources --> physics
    data_sources -.-> NASA
    events --> data_sources
    events --> simulation
    exoplanets --> body
    exoplanets --> data_sources
    exoplanets --> nasa_api
    exoplanets --> orbital_elements
    exoplanets --> physics
    exoplanets --> scene_scale
    exoplanets --> simulation
    experiments --> physics
    experiments --> simulation
    gravity_assist --> body
    gravity_assist --> data_sources
    gravity_assist --> physics
    gravity_assist --> simulation
    main --> data_sources
    main --> simulation
    main --> visualize
    main --> web_view
    mission_planner --> body
    mission_planner --> data_sources
    mission_planner --> physics
    mission_planner --> simulation
    mission_view --> body
    mission_view --> data_sources
    mission_view --> gravity_assist
    mission_view --> mission_planner
    nasa_api -.-> NASA
    physics_lab --> data_sources
    physics_lab --> integrator
    physics_lab --> physics
    physics_lab --> simulation
    realsky --> nasa_api
    realsky -.-> NASA
    record_demo --> data_sources
    record_demo --> main
    record_demo --> scene_scale
    record_demo --> simulation
    record_demo --> web_view
    rings --> scene_scale
    scene_scale --> data_sources
    simulation --> body
    simulation --> integrator
    simulation --> physics
    trails --> data_sources
    trails --> physics
    transits --> data_sources
    transits --> exoplanets
    transits --> integrator
    transits --> nasa_api
    transits --> simulation
    visualize --> body
    visualize --> camera
    visualize --> data_sources
    visualize --> events
    visualize --> experiments
    visualize --> integrator
    visualize --> menus
    visualize --> mission_view
    visualize --> realsky
    visualize --> rings
    visualize --> scene_scale
    visualize --> starfield
    visualize --> swarm_view
    visualize --> trails
    visualize --> ui_theme
    web_view --> body
    web_view --> data_sources
    web_view --> events
    web_view --> exoplanets
    web_view --> experiments
    web_view --> integrator
    web_view --> menus
    web_view --> mission_view
    web_view --> nasa_api
    web_view --> physics
    web_view --> realsky
    web_view --> scene_scale
    web_view --> simulation
    web_view --> transits
    classDef nasa fill:#fdf3e2,stroke:#a3640b
    class NASA nasa
```
<!-- /AUTO:ARCHITECTURE -->

**Key ideas** (each explained in depth in the guide):

- **Symplectic integration.** Velocity Verlet's energy error stays bounded instead of drifting: ~1,000,000× better than forward Euler at the same cost.
- **GM, not kg.** Gravity only uses *G·M*, which NASA measures to ~11 digits; *G* alone is known to ~5. Storing kg cost 88,700 km of accuracy per year; GM fixed it.
- **Test particles and two clocks.** Asteroids feel gravity but don't pull (N×M instead of N² work, 144× faster), and move on a once-a-day "slow lane" while the moons need 25-minute steps.
- **Kepler's equation.** *M = E − e sin E*, solved by Newton's method, turns NASA's orbital elements into positions for thousands of asteroids at once.
- **Honest drawing.** Physics runs at true scale; only the picture is exaggerated (sizes, moon distances), and the guide says exactly how.

## ✅ Accuracy

Results of `check_accuracy.py`: start from NASA's real positions, simulate one year, then compare Earth's position with NASA's.

<!-- AUTO:VALIDATION -->
| Setup (start 2026-01-01, simulate 1 year) | Energy error | Earth vs NASA's real position |
|---|---:|---:|
| Sun + Earth, forward Euler | 9.33e-03 | **5,430,006 km** |
| Sun + Earth, velocity Verlet | 8.70e-09 | **1,159,713 km** |
| All 8 planets + Moon, velocity Verlet | 4.60e-09 | **109 km** |
| Same, 15-minute steps | 2.88e-10 | **50 km** |
<!-- /AUTO:VALIDATION -->

With only the Sun and Earth, real Earth is pulled by bodies the simulation doesn't contain. Adding them shrinks the error ~10,000×.
The last ~50 km is mostly **general relativity**, which a Newtonian model leaves out.

## 🛠️ Configuration

Everything you'd change lives at the top of [`main.py`](main.py): which planets, moons, asteroid swarms, the time step and the speed.
Current settings:

<!-- AUTO:SETTINGS -->
```python
# ============================== SETTINGS ===================================
START_DATE = "2026-01-01"   # real NASA positions on this date

# BODY_NAMES = ["Sun", "Earth"]
# BODY_NAMES = ["Sun", "Earth", "Moon"]
BODY_NAMES = ["Sun", "Mercury", "Venus", "Earth", "Moon", "Mars",
              "Jupiter", "Saturn", "Uranus", "Neptune"]

# Moons of other planets, fetched from NASA. For each planet, give:
#   a list of names  -> just those moons
#   "measured"       -> every moon whose mass JPL has measured (the big ones)
#   "all"            -> every moon NASA tracks (Saturn alone has ~290!)
# Try:  python -c "import nasa_api; print(nasa_api.list_moons('Saturn'))"
MOONS = {
    "Jupiter": ["Io", "Europa", "Ganymede", "Callisto"],   # the 4 Galilean moons
    "Saturn": ["Titan", "Rhea", "Iapetus"],
     "Mars": ["Phobos", "Deimos"],  # WARNING: Phobos orbits in 7.7 h -> tiny dt -> slow
     "Uranus": "measured",
     "Neptune": ["Triton"],
}

# Asteroid/comet searches in JPL's Small-Body Database (see nasa_api.py).
SMALL_BODY_QUERIES = [
    {"kind": "asteroid", "limit": 10},                        # the 10 biggest asteroids
     {"kind": "asteroid", "sb_class": "TJN", "limit": 20},    # Jupiter trojans
     {"kind": "asteroid", "near_earth": True, "limit": 20},   # biggest near-Earth asteroids
     {"kind": "comet", "limit": 5},                           # 5 biggest comets
]

# Hand-picked extras as (Horizons designation, display name).
SMALL_BODIES = [("99942", "Apophis")]

# Crowds of real asteroids, drawn as clouds of dots (see swarm_view.py).
# Orbits come from NASA in one request each; "count" = how many of the
# largest. Classes: IMB/MBA/OMB = inner/main/outer belt, TJN = Jupiter trojans.
# More dots = each dot is refreshed less often (swarm_view.py moves 4,500 dots
# a second, so 1,800 dots are all refreshed about 2.5 times a second).
SWARMS = [
    {"label": "Main belt", "sb_class": "IMB,MBA,OMB", "count": 1500},
    {"label": "Jupiter trojans", "sb_class": "TJN", "count": 300},
]
# SWARMS = []   # no belt

DT_HOURS = 1.0              # largest time step allowed. Made smaller automatically for fast moons
DAYS_PER_SECOND = 1.0       # starting animation speed (adjustable with the slider)

# Which 3D view: "vpython" (the classic view, all panels) or "web" (the new
# Three.js view in web/, also all panels plus other stars). The command line wins:
#     python main.py --viewer web
VIEWER = "vpython"
# ===========================================================================
```
<!-- /AUTO:SETTINGS -->

## 📁 Project structure

<!-- AUTO:MODULES -->
| File | What it does | Lines |
|---|---|---:|
| [`body.py`](body.py) | the one data type every object in the simulator shares. | 85 |
| [`camera.py`](camera.py) | a free-flying "spaceship" camera with inertia. | 321 |
| [`check_accuracy.py`](check_accuracy.py) | is the simulator right? Measure it, don't eyeball it. | 119 |
| [`data_sources.py`](data_sources.py) | real data from NASA, turned into Body objects. | 623 |
| [`events.py`](events.py) | predict REAL astronomical events with our simulation and check them against NASA's published answers. | 356 |
| [`exoplanets.py`](exoplanets.py) | other stars' planets, from NASA's Exoplanet Archive, as Bodies. | 393 |
| [`experiments.py`](experiments.py) | the "what if?" laboratory. | 300 |
| [`gravity_assist.py`](gravity_assist.py) | how spacecraft steal speed from planets ("slingshots"), checked against real missions. | 228 |
| [`integrator.py`](integrator.py) | moving time forward by one small step `dt`. | 132 |
| [`main.py`](main.py) | start the 3D Solar System. | 120 |
| [`menus.py`](menus.py) | the choices shown in the sidebar menus, shared by both 3D views (visualize.py and web_view.py). | 25 |
| [`mission_planner.py`](mission_planner.py) | plan a trip from Earth to Mars, then fly it. | 636 |
| [`mission_view.py`](mission_view.py) | fly a spacecraft to Mars in the live 3D view. | 286 |
| [`nasa_api.py`](nasa_api.py) | one simple doorway to NASA/JPL data on moons, asteroids and comets. | 502 |
| [`orbital_elements.py`](orbital_elements.py) | from the six numbers that describe an orbit to a position and velocity, by solving KEPLER'S EQUATION. | 122 |
| [`physics.py`](physics.py) | Newtonian gravity for any number of bodies. | 215 |
| [`physics_lab.py`](physics_lab.py) | three experiments behind the sidebar's "Physics lab" tab. | 283 |
| [`realsky.py`](realsky.py) | the REAL night sky: NASA's Milky Way and the ~9,100 stars you can see with the naked eye, each where it really is. | 384 |
| [`record_demo.py`](record_demo.py) | record one year of the REAL simulation for the project website's 3D demo (the site/ folder). | 132 |
| [`rings.py`](rings.py) | Saturn's rings, drawn from NASA's measured ring data. | 107 |
| [`scene_scale.py`](scene_scale.py) | the drawing scales, shared by BOTH 3D views (visualize.py for VPython and web_view.py for the browser), so they draw the same picture. | 170 |
| [`simulation.py`](simulation.py) | holds all the bodies and runs time forward. | 239 |
| [`starfield.py`](starfield.py) | a background of distant stars (and a faint Milky Way band). | 94 |
| [`swarm_view.py`](swarm_view.py) | draws crowds of thousands of asteroids (the asteroid belt, Jupiter's trojans) as clouds of dots. | 213 |
| [`trails.py`](trails.py) | orbit trails that show about the last TWO orbits of each body, or (optionally) the full history. | 151 |
| [`transits.py`](transits.py) | light curves: how a star dims when its planets cross in front of it. | 403 |
| [`ui_theme.py`](ui_theme.py) | restyles VPython's web page: full-window 3D view, a slide-out control sidebar, and a heads-up display (HUD) in the top-left corner. | 269 |
| [`visualize.py`](visualize.py) | the 3D view, drawn with VPython (opens in a browser tab). | 1130 |
| [`web_view.py`](web_view.py) | the NEW 3D view: Python does the physics, the BROWSER does all the drawing with Three.js (the files in the web/ folder). | 1263 |
<!-- /AUTO:MODULES -->

| Folder | What's in it |
|---|---|
| [`web/`](web/) | the web view's browser side: scene, camera, trails, planet looks, light-curve graph, satellite portal |
| [`site/`](site/) | the project website (Astro) with its recorded 3D demo |
| [`docs/`](docs/) | the PDF guide, its source, and the scripts that build the guide and this README |
| [`data/`](data/) | answers downloaded from NASA, kept so nothing is fetched twice |

## 🔄 This README updates itself

The blocks above marked as generated (statistics, architecture diagram, file table, settings, accuracy table) are rebuilt from the code by
[`docs/build_readme.py`](docs/build_readme.py):

- **On every push to GitHub**, a [GitHub Action](.github/workflows/readme.yml) regenerates them and commits the result if anything changed.
- **Locally:** `python docs/build_readme.py`. Add `--validate` to re-run the accuracy tests, `--screenshots` to retake the screenshots
  (needs `pip install playwright` and Edge or Chrome).

## 📚 Data sources & credits

- **NASA / JPL Solar System Dynamics:** [Horizons](https://ssd.jpl.nasa.gov/horizons/) (positions), [Small-Body Database](https://ssd-api.jpl.nasa.gov/doc/sbdb_query.html) (asteroids),
  [Planetary Satellite Physical Parameters](https://ssd.jpl.nasa.gov/sats/phys_par/) (moons), DE440 GM values.
- **Live satellites** (in the companion tracker): orbit data and close approaches from [CelesTrak](https://celestrak.org) (Dr. T.S. Kelso),
  SGP4 from [satellite.js](https://github.com/shashwatak/satellite-js).
- **NASA Exoplanet Archive** (Caltech/IPAC): [planets of other stars](https://exoplanetarchive.ipac.caltech.edu/) (the `pscomppars` table).
- **NASA NSSDCA fact sheets:** planetary physical data, pole directions and [Saturn's rings](https://nssdc.gsfc.nasa.gov/planetary/factsheet/satringfact.html).
- **Book:** *Moving Planets Around: An Introduction to N-Body Simulations Applied to Exoplanetary Systems* by J. Roa, A. S. Hamers, M. X. Cai
  and N. W. C. Leigh (MIT Press, 2020, open access), the course this project follows.
- **The real sky:** NASA/Goddard Scientific Visualization Studio (Deep Star Maps 2020), ESA/Gaia/DPAC; Yale Bright Star Catalogue.
- **Planet maps:** [Solar System Scope](https://www.solarsystemscope.com/textures/) (CC BY 4.0), based on NASA mission images.
- **3D graphics:** [VPython](https://vpython.org/) and [Three.js](https://threejs.org/); website built with [Astro](https://astro.build/).
