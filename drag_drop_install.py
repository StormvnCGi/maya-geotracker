"""Drag-and-Drop Installer for Maya GeoTracker.

Usage:
    Drag and drop this file directly into the Autodesk Maya Viewport.
    It will:
      1. Install `opencv-python`, `scipy`, `onnxruntime`, and `flatbuffers` into `<tool_folder>/vendor/`
         using Maya's `mayapy` (leaving Maya's built-in NumPy untouched).
      2. Add a `GeoTracker` launch button to your currently active Maya Shelf.
      3. Launch Maya GeoTracker immediately.
"""

import importlib.util
import os
import subprocess
import sys

import maya.cmds as cmds
import maya.mel as mel


TOOL_ROOT = os.path.dirname(os.path.abspath(__file__))
VENDOR_DIR = os.path.join(TOOL_ROOT, "vendor")


def _find_mayapy() -> str:
    maya_loc = os.environ.get("MAYA_LOCATION", "")
    exe_name = "mayapy.exe" if sys.platform.startswith("win") else "mayapy"
    candidate = os.path.join(maya_loc, "bin", exe_name)
    if os.path.isfile(candidate):
        return candidate
    # Fallback relative to sys.executable
    alt = os.path.join(os.path.dirname(sys.executable), exe_name)
    if os.path.isfile(alt):
        return alt
    return ""


def _ensure_dependencies() -> bool:
    for p in (TOOL_ROOT, VENDOR_DIR):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    required = [
        ("cv2", "opencv-python<4.12"),
        ("scipy", "scipy<1.15"),
        ("onnxruntime", "onnxruntime<1.21"),
        ("flatbuffers", "flatbuffers"),
        ("ai_edge_litert", "ai-edge-litert"),
    ]
    missing_pkgs = [pip_spec for mod_name, pip_spec in required if importlib.util.find_spec(mod_name) is None]
    if not missing_pkgs:
        return True

    mayapy = _find_mayapy()
    if not mayapy:
        cmds.confirmDialog(
            title="Maya GeoTracker Installer",
            message=(
                "Could not locate `mayapy` automatically.\n"
                f"Please install {', '.join(missing_pkgs)} manually into:\n{VENDOR_DIR}"
            ),
            button=["OK"],
        )
        return False

    ans = cmds.confirmDialog(
        title="Maya GeoTracker - Install Dependencies",
        message=(
            f"Missing Python packages: {', '.join(missing_pkgs)}\n\n"
            f"Install compatible versions into:\n{VENDOR_DIR}\n"
            "(Will not modify Maya's built-in NumPy or C: drive user folder.)"
        ),
        button=["Install", "Cancel"],
        defaultButton="Install",
        cancelButton="Cancel",
    )
    if ans != "Install":
        return False

    os.makedirs(VENDOR_DIR, exist_ok=True)
    cmd = [
        mayapy,
        "-m",
        "pip",
        "install",
        "--target",
        VENDOR_DIR,
        "--no-deps",
        *missing_pkgs,
    ]
    print("[Maya GeoTracker] Running:", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            cmds.confirmDialog(
                title="Maya GeoTracker - Install Failed",
                message=f"pip exited with code {proc.returncode}:\n\n{proc.stderr[-800:]}",
                button=["OK"],
            )
            return False
    except Exception as exc:
        cmds.confirmDialog(
            title="Maya GeoTracker - Install Error",
            message=str(exc),
            button=["OK"],
        )
        return False

    if VENDOR_DIR not in sys.path:
        sys.path.insert(0, VENDOR_DIR)
    importlib.invalidate_caches()
    return True


def _create_shelf_button() -> None:
    root_escaped = TOOL_ROOT.replace("\\", "/")
    shelf_cmd = (
        "import sys\n"
        f"root = r'{root_escaped}'\n"
        "if root not in sys.path:\n"
        "    sys.path.insert(0, root)\n"
        "import maya_geotracker\n"
        "maya_geotracker.show()\n"
    )
    try:
        top_shelf = mel.eval("$tmpVar=$gShelfTopLevel")
        active_shelf = cmds.tabLayout(top_shelf, query=True, selectTab=True)
        # Avoid duplicate button on the same shelf
        existing = cmds.shelfLayout(active_shelf, query=True, childArray=True) or []
        for btn in existing:
            if cmds.shelfButton(btn, query=True, exists=True):
                if cmds.shelfButton(btn, query=True, label=True) == "GeoTracker":
                    cmds.deleteUI(btn)
        icon_path = os.path.join(TOOL_ROOT, "assets", "geotracker_icon.png").replace("\\", "/")
        has_icon = os.path.isfile(icon_path)
        cmds.shelfButton(
            parent=active_shelf,
            label="GeoTracker",
            imageOverlayLabel="" if has_icon else "GeoTrk",
            annotation="Launch Maya GeoTracker",
            image=icon_path if has_icon else "camera.svg",
            command=shelf_cmd,
            sourceType="python",
        )
    except Exception as exc:
        print(f"[Maya GeoTracker] Could not create shelf button: {exc}")


def onMayaDroppedPythonFile(*_args, **_kwargs):
    """Entry point automatically called by Maya when this file is dropped into the Viewport."""
    if not _ensure_dependencies():
        return

    _create_shelf_button()

    if TOOL_ROOT not in sys.path:
        sys.path.insert(0, TOOL_ROOT)
    import maya_geotracker
    maya_geotracker.show()
    cmds.inViewMessage(
        amg='<hl>Maya GeoTracker</hl> installed! Shelf button added.',
        pos="topCenter",
        fade=True,
    )


if __name__ == "__main__":
    onMayaDroppedPythonFile()
