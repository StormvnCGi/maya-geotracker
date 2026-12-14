"""Paste this snippet into Maya Script Editor (Python tab) or drag to a Shelf."""

import sys

GEOTRACKER_ROOT = r"D:\AI Tools\maya-geotracker"
if GEOTRACKER_ROOT not in sys.path:
    sys.path.insert(0, GEOTRACKER_ROOT)

import maya_geotracker
maya_geotracker.show()
