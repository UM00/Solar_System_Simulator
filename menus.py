"""
menus.py - the choices shown in the sidebar menus, shared by both 3D views
(visualize.py and web_view.py).

They are written out here, instead of being read from mission_planner.py or
gravity_assist.py, so that opening a view never loads the planner: those
modules are only imported when one of their buttons is clicked (lazy).
"""

# Mars trips from NASA's 2026 launch window (indices into mission_planner.NASA_2026, from NASA's handbook).
MISSION_CHOICES = [("Type II: 31 Oct 2026 -> 19 Aug 2027 (least energy)", 1),
                   ("Type I: 14 Nov 2026 -> 9 Aug 2027 (faster)", 0),
                   ("Type II: 6 Nov 2026 -> 8 Sep 2027 (gentlest arrival)", 2)]

# Real gravity assists (keys of gravity_assist.FLYBYS).
FLYBY_CHOICES = [("Juno at Earth, 9 Oct 2013", "juno"),
                 ("New Horizons at Jupiter, 28 Feb 2007", "new-horizons")]

# The Physics lab's experiments (functions in physics_lab.py) and what the sidebar says while each runs.
LAB_LABELS = {
    "mercury_relativity": "Running Sun + Mercury for 10 years, twice...",
    "mercury_planets": "Running all planets for 30 years...",
    "integrator_race": "Racing 6 runs for 1 year, then 4 runs for 300 years...",
    "butterfly": "Running the twins from 2026 to 2036...",
}
