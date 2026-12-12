"""Maya GeoTracker - Model-based 3D Object Tracker for Autodesk Maya 2026."""

import os
import sys

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(_PACKAGE_DIR)
os.environ["MAYA_GEOTRACKER_ROOT"] = ROOT_DIR
VENDOR_DIR = os.path.join(ROOT_DIR, "vendor")
PLUGIN_PATH = os.path.join(ROOT_DIR, "plug-ins", "maya_geotracker_plugin.py").replace("\\", "/")

for _p in (ROOT_DIR, VENDOR_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def ensure_plugin_loaded() -> None:
    """Load the Maya API 2.0 plugin if not already loaded."""
    import maya.cmds as cmds

    plugin_name = os.path.basename(PLUGIN_PATH)
    if not cmds.pluginInfo(plugin_name, query=True, loaded=True):
        cmds.loadPlugin(PLUGIN_PATH)


def show():
    """Load plugin and open the Maya GeoTracker UI window."""
    ensure_plugin_loaded()
    from maya_geotracker.ui import show_window
    return show_window()
