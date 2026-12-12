"""3D Mesh Presets (Real Autodesk Human Head, Face Mask, Hand, Car, Primitives) for Maya GeoTracker."""

import os
import numpy as np
import maya.cmds as cmds
import maya.api.OpenMaya as om2

from maya_geotracker import camera_utils


PRESET_NAMES = [
    "Head (Human Base)",
    "Face Mask (Human Front)",
    "Hand (Human)",
    "Car (Sedan)",
    "Flat Plane (Screen / Sign)",
    "Box (Phone / Package)",
    "Cylinder (Bottle / Can)",
]


def _maya_example_mesh_path(rel_path: str) -> str:
    maya_loc = os.environ.get("MAYA_LOCATION", r"C:\Program Files\Autodesk\Maya2026")
    full = os.path.join(maya_loc, "Examples", "Modeling", "Sculpting_Base_Meshes", rel_path)
    return full.replace("\\", "/")


def _import_normalized_mesh(ma_path: str, target_name: str, target_height: float = 22.0) -> str:
    """Import a Maya .ma base mesh cleanly (no namespace), center at origin, and scale to `target_height`."""
    ns = "__gt_preset_tmp"
    if cmds.namespace(exists=ns):
        cmds.namespace(removeNamespace=ns, deleteNamespaceContent=True)

    new_nodes = cmds.file(ma_path, i=True, type="mayaAscii", namespace=ns, returnNewNodes=True)
    mesh_shapes = [n for n in new_nodes if cmds.nodeType(n) == "mesh"]
    if not mesh_shapes:
        if cmds.namespace(exists=ns):
            cmds.namespace(removeNamespace=ns, deleteNamespaceContent=True)
        raise RuntimeError(f"No polygon mesh found in {ma_path}")

    # Get unique parent transforms of imported mesh shapes
    xforms = []
    for s in mesh_shapes:
        parents = cmds.listRelatives(s, parent=True, fullPath=True) or []
        if parents and parents[0] not in xforms:
            xforms.append(parents[0])

    if len(xforms) > 1:
        mesh = cmds.polyUnite(xforms, ch=False, mergeUVSets=True, name=target_name)[0]
    else:
        mesh = cmds.duplicate(xforms[0], name=target_name)[0]

    # Ensure unparented at world root and remove temporary namespace
    parents = cmds.listRelatives(mesh, parent=True, fullPath=True) or []
    if parents:
        mesh = cmds.parent(mesh, world=True)[0]
    if cmds.namespace(exists=ns):
        cmds.namespace(removeNamespace=ns, deleteNamespaceContent=True)

    # Center bounding box at origin and normalize height
    bb = cmds.exactWorldBoundingBox(mesh)
    cx = 0.5 * (bb[0] + bb[3])
    cy = 0.5 * (bb[1] + bb[4])
    cz = 0.5 * (bb[2] + bb[5])
    cur_h = max(1e-4, bb[4] - bb[1])
    s = float(target_height) / cur_h

    cmds.move(-cx, -cy, -cz, mesh, relative=True, worldSpace=True)
    cmds.makeIdentity(mesh, apply=True, translate=True, rotate=True, scale=True)
    cmds.scale(s, s, s, mesh, absolute=True)
    cmds.makeIdentity(mesh, apply=True, translate=True, rotate=True, scale=True)
    cmds.xform(mesh, centerPivots=True)
    cmds.delete(mesh, ch=True)

    # Assign default Lambert so it displays cleanly if switched to Shaded
    try:
        cmds.sets(mesh, edit=True, forceElement="initialShadingGroup")
    except Exception:
        pass
    return mesh


def _create_human_head(name: str = "geoTrack_HumanHead") -> str:
    path = _maya_example_mesh_path(os.path.join("Bipeds", "BasicHead.ma"))
    if os.path.isfile(path):
        return _import_normalized_mesh(path, name, target_height=22.0)
    # Fallback if Maya Examples are not installed
    return cmds.polySphere(name=name, r=9.0, sx=24, sy=18, ch=False)[0]


def _create_human_face_mask(name: str = "geoTrack_FaceMask") -> str:
    """Create a clean front-only human face mask by slicing the back & lower neck of BasicHead."""
    mesh = _create_human_head(name=name)
    shape = cmds.listRelatives(mesh, shapes=True, type="mesh", fullPath=True)[0]
    dag = camera_utils.get_dag_path(shape)
    fn_mesh = om2.MFnMesh(dag)

    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    # Keep front facial region (forehead, eyes, nose, cheeks, lips, chin)
    faces_to_delete = []
    for f_idx in range(fn_mesh.numPolygons):
        verts = fn_mesh.getPolygonVertices(f_idx)
        n_v = float(len(verts))
        avg_y = sum(pts[v].y for v in verts) / n_v
        avg_z = sum(pts[v].z for v in verts) / n_v
        # BasicHead normalized to 22 cm: nose tip is around z=+7.3, ears around z=0, neck below y=-7.8
        if avg_z < 0.8 or avg_y < -8.2:
            faces_to_delete.append(f"{mesh}.f[{f_idx}]")

    if faces_to_delete:
        cmds.delete(faces_to_delete)

    # Re-center pivot on the remaining face mask
    cmds.delete(mesh, ch=True)
    bb = cmds.exactWorldBoundingBox(mesh)
    cx = 0.5 * (bb[0] + bb[3])
    cy = 0.5 * (bb[1] + bb[4])
    cz = 0.5 * (bb[2] + bb[5])
    cmds.move(-cx, -cy, -cz, mesh, relative=True, worldSpace=True)
    cmds.makeIdentity(mesh, apply=True, translate=True, rotate=True, scale=True)
    cmds.xform(mesh, centerPivots=True)
    return mesh


def _position_in_front_of_camera(mesh_transform: str, camera_transform: str, distance: float = 48.0) -> None:
    """Place `mesh_transform` centered in front of `camera_transform`, facing the camera."""
    if not camera_transform or not cmds.objExists(camera_transform):
        return
    M_cam = camera_utils.get_world_matrix_col(camera_transform)
    T_offset = np.eye(4, dtype=np.float64)
    T_offset[2, 3] = -abs(float(distance))
    M_obj = M_cam @ T_offset

    dag = camera_utils.get_dag_path(mesh_transform)
    fn_xform = om2.MFnTransform(dag)
    fn_xform.setTransformation(om2.MTransformationMatrix(camera_utils.col_np_to_mmatrix(M_obj)))


def create_preset_mesh(preset_name: str, camera_transform: str = "") -> str:
    """Create the requested 3D tracking preset and place it cleanly in front of `camera_transform`."""
    if preset_name == "Head (Human Base)":
        mesh = _create_human_head("geoTrack_HumanHead")
        dist = 48.0
    elif preset_name == "Face Mask (Human Front)":
        mesh = _create_human_face_mask("geoTrack_FaceMask")
        dist = 45.0
    elif preset_name == "Hand (Human)":
        path = _maya_example_mesh_path(os.path.join("Bipeds", "AnatomyHandHumanMale.ma"))
        mesh = _import_normalized_mesh(path, "geoTrack_Hand", target_height=18.0) if os.path.isfile(path) else cmds.polyCube(name="geoTrack_Hand")[0]
        dist = 45.0
    elif preset_name == "Car (Sedan)":
        path = _maya_example_mesh_path(os.path.join("Vehicles", "Sedan.ma"))
        mesh = _import_normalized_mesh(path, "geoTrack_Sedan", target_height=20.0) if os.path.isfile(path) else cmds.polyCube(name="geoTrack_Sedan")[0]
        dist = 65.0
    elif preset_name == "Flat Plane (Screen / Sign)":
        mesh = cmds.polyPlane(name="geoTrack_Plane", w=20.0, h=14.0, sx=4, sy=4, ax=(0, 0, 1), ch=False)[0]
        dist = 45.0
    elif preset_name == "Box (Phone / Package)":
        mesh = cmds.polyCube(name="geoTrack_Box", w=12.0, h=18.0, d=6.0, sx=2, sy=2, sz=2, ch=False)[0]
        dist = 45.0
    elif preset_name == "Cylinder (Bottle / Can)":
        mesh = cmds.polyCylinder(name="geoTrack_Cylinder", r=5.0, h=18.0, sx=20, sy=4, ch=False)[0]
        dist = 45.0
    else:
        mesh = _create_human_head("geoTrack_HumanHead")
        dist = 48.0

    _position_in_front_of_camera(mesh, camera_transform, distance=dist)
    cmds.select(mesh, replace=True)
    return mesh
