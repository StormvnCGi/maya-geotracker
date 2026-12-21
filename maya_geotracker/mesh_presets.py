"""3D Mesh Presets (Clean VFX ICT-FaceKit Head & Face Mask + Maya Base Meshes + Custom Library)."""

import json
import os
import shutil
from typing import Dict, List, Optional, Tuple

import numpy as np
import maya.cmds as cmds
import maya.api.OpenMaya as om2

from maya_geotracker import camera_utils


_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(_PKG_DIR)
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
CUSTOM_PRESETS_DIR = os.path.join(ASSETS_DIR, "custom")
ICT_HEAD_OBJ = os.path.join(ASSETS_DIR, "ict_vfx_head.obj")
ICT_FACS_NPZ = os.path.join(ASSETS_DIR, "ict_vfx_head_facs.npz")
ICT_IDENTITY_NPZ = os.path.join(ASSETS_DIR, "ict_vfx_head_identity.npz")
ICT_MP468_MAP_NPZ = os.path.join(ASSETS_DIR, "ict_mp468_map.npz")
YUNET_ONNX = os.path.join(ASSETS_DIR, "face_detection_yunet_2023mar.onnx")
PFLD_ONNX = os.path.join(ASSETS_DIR, "pfld_landmarks.onnx")
MEDIAPIPE_FACE_ONNX = os.path.join(ASSETS_DIR, "mediapipe_face_landmarker.onnx")
PPHUMANSEG_ONNX = os.path.join(ASSETS_DIR, "human_segmentation_pphumanseg_2023mar.onnx")
U2NETP_ONNX = os.path.join(ASSETS_DIR, "u2netp.onnx")
MOBILESAM_ENCODER_ONNX = os.path.join(ASSETS_DIR, "mobile_sam_image_encoder.onnx")
MOBILESAM_DECODER_ONNX = os.path.join(ASSETS_DIR, "sam_mask_decoder_multi.onnx")
XFEAT_ONNX = os.path.join(ASSETS_DIR, "xfeat.onnx")

PRESET_ID_ATTR = "geoTrackPresetId"
SOURCE_VERT_MAP_ATTR = "geoTrackSourceVertMap"

BUILTIN_PRESET_NAMES = [
    "Head (VFX Clean)",
    "Head (Google GNM)",
    "Head Clean (Google GNM)",
    "Face Mask (Google GNM)",
    "Face Mask (VFX Front)",
    "Hand (Human)",
    "Car (Sedan)",
    "Flat Plane (Screen / Sign)",
    "Box (Phone / Package)",
    "Cylinder (Bottle / Can)",
]
# Backward-compatible alias
PRESET_NAMES = BUILTIN_PRESET_NAMES

CUSTOM_EXTENSIONS = (".obj", ".fbx", ".ma", ".mb")


def _maya_example_mesh_path(rel_path: str) -> str:
    maya_loc = os.environ.get("MAYA_LOCATION", r"C:\Program Files\Autodesk\Maya2026")
    full = os.path.join(maya_loc, "Examples", "Modeling", "Sculpting_Base_Meshes", rel_path)
    return full.replace("\\", "/")


def _set_string_attr(node: str, attr_name: str, value: str) -> None:
    if not cmds.objExists(node):
        return
    if not cmds.attributeQuery(attr_name, node=node, exists=True):
        cmds.addAttr(node, longName=attr_name, dataType="string", hidden=True)
    cmds.setAttr(f"{node}.{attr_name}", value, type="string")


def _parse_obj(obj_path: str) -> Tuple[np.ndarray, np.ndarray, List[List[Tuple[int, int]]]]:
    """Parse vertices, UVs, and faces from a Wavefront .obj file."""
    verts: List[List[float]] = []
    uvs: List[List[float]] = []
    faces: List[List[Tuple[int, int]]] = []

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            cmd = parts[0]
            if cmd == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif cmd == "vt" and len(parts) >= 3:
                uvs.append([float(parts[1]), float(parts[2])])
            elif cmd == "f" and len(parts) >= 4:
                fv: List[Tuple[int, int]] = []
                n_v = len(verts)
                n_uv = len(uvs)
                for tok in parts[1:]:
                    sp = tok.split("/")
                    vi = int(sp[0])
                    vi = (vi - 1) if vi > 0 else (n_v + vi)
                    vti = -1
                    if len(sp) > 1 and sp[1]:
                        raw_vt = int(sp[1])
                        vti = (raw_vt - 1) if raw_vt > 0 else (n_uv + raw_vt)
                    fv.append((vi, vti))
                faces.append(fv)

    verts_np = np.array(verts, dtype=np.float64) if verts else np.empty((0, 3), dtype=np.float64)
    uvs_np = np.array(uvs, dtype=np.float64) if uvs else np.empty((0, 2), dtype=np.float64)
    return verts_np, uvs_np, faces


def _build_maya_mesh(
    verts_np: np.ndarray,
    uvs_np: np.ndarray,
    faces: List[List[Tuple[int, int]]],
    target_name: str,
) -> str:
    """Create a Maya polygon mesh directly via OpenMaya API 2.0 (preserves exact vertex order & UVs)."""
    m_pts = om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in verts_np])
    poly_counts = om2.MIntArray([len(fv) for fv in faces])
    poly_connects = om2.MIntArray([vi for fv in faces for vi, _vti in fv])

    fn_mesh = om2.MFnMesh()
    obj = fn_mesh.create(m_pts, poly_counts, poly_connects)
    dag = om2.MDagPath.getAPathTo(obj)
    xform_name = cmds.rename(dag.partialPathName(), target_name)

    # Assign UVs if present
    if len(uvs_np) > 0:
        has_all_uv = all(vti >= 0 for fv in faces for _vi, vti in fv)
        if has_all_uv:
            u_arr = om2.MFloatArray(uvs_np[:, 0].astype(np.float32).tolist())
            v_arr = om2.MFloatArray(uvs_np[:, 1].astype(np.float32).tolist())
            uv_counts = om2.MIntArray([len(fv) for fv in faces])
            uv_ids = om2.MIntArray([vti for fv in faces for _vi, vti in fv])
            fn_mesh.setUVs(u_arr, v_arr)
            fn_mesh.assignUVs(uv_counts, uv_ids)

    try:
        cmds.sets(xform_name, edit=True, forceElement="initialShadingGroup")
    except Exception:
        pass
    try:
        cmds.polySoftEdge(xform_name, angle=65.0, constructionHistory=False)
    except Exception:
        pass
    return xform_name


def _create_mesh_from_obj(
    obj_path: str,
    target_name: str,
    target_height: Optional[float] = None,
) -> str:
    """Load an .obj file cleanly into Maya via OpenMaya API 2.0."""
    verts_np, uvs_np, faces = _parse_obj(obj_path)
    if len(verts_np) == 0 or not faces:
        raise RuntimeError(f"Empty or invalid OBJ mesh: {obj_path}")

    if target_height is not None and target_height > 0.0:
        bmin = verts_np.min(axis=0)
        bmax = verts_np.max(axis=0)
        center = 0.5 * (bmin + bmax)
        cur_h = max(1e-4, float(bmax[1] - bmin[1]))
        sc = float(target_height) / cur_h
        verts_np = (verts_np - center) * sc

    return _build_maya_mesh(verts_np, uvs_np, faces, target_name)


def _import_normalized_mesh(
    file_path: str,
    target_name: str,
    target_height: float = 22.0,
    file_type: Optional[str] = None,
) -> str:
    """Import a Maya .ma/.mb or .fbx mesh cleanly (no namespace), center at origin, and scale to `target_height`."""
    ext = os.path.splitext(file_path)[1].lower()
    if file_type is None:
        if ext == ".fbx":
            if not cmds.pluginInfo("fbxmaya", query=True, loaded=True):
                cmds.loadPlugin("fbxmaya", quiet=True)
            file_type = "FBX"
        elif ext == ".mb":
            file_type = "mayaBinary"
        else:
            file_type = "mayaAscii"

    ns = "__gt_preset_tmp"
    if cmds.namespace(exists=ns):
        cmds.namespace(removeNamespace=ns, deleteNamespaceContent=True)

    new_nodes = cmds.file(file_path, i=True, type=file_type, namespace=ns, returnNewNodes=True)
    mesh_shapes = [n for n in new_nodes if cmds.nodeType(n) == "mesh"]
    if not mesh_shapes:
        if cmds.namespace(exists=ns):
            cmds.namespace(removeNamespace=ns, deleteNamespaceContent=True)
        raise RuntimeError(f"No polygon mesh found in {file_path}")

    xforms = []
    for s in mesh_shapes:
        parents = cmds.listRelatives(s, parent=True, fullPath=True) or []
        if parents and parents[0] not in xforms:
            xforms.append(parents[0])

    if len(xforms) > 1:
        mesh = cmds.polyUnite(xforms, ch=False, mergeUVSets=True, name=target_name)[0]
    else:
        mesh = cmds.duplicate(xforms[0], name=target_name)[0]

    parents = cmds.listRelatives(mesh, parent=True, fullPath=True) or []
    if parents:
        mesh = cmds.parent(mesh, world=True)[0]
    if cmds.namespace(exists=ns):
        cmds.namespace(removeNamespace=ns, deleteNamespaceContent=True)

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

    try:
        cmds.sets(mesh, edit=True, forceElement="initialShadingGroup")
    except Exception:
        pass
    return mesh


def _create_human_head(name: str = "geoTrack_HumanHead") -> str:
    if os.path.isfile(ICT_HEAD_OBJ):
        mesh = _create_mesh_from_obj(ICT_HEAD_OBJ, name)
        _set_string_attr(mesh, PRESET_ID_ATTR, "ict_vfx_head")
        return mesh

    path = _maya_example_mesh_path(os.path.join("Bipeds", "BasicHead.ma"))
    if os.path.isfile(path):
        return _import_normalized_mesh(path, name, target_height=22.0)
    return cmds.polySphere(name=name, r=9.0, sx=24, sy=18, ch=False)[0]


def _create_human_face_mask(name: str = "geoTrack_FaceMask") -> str:
    """Create a clean KeenTools-style front-only face mask with smooth edge-loop border and 1:1 FACS vert map."""
    if os.path.isfile(ICT_HEAD_OBJ):
        verts_np, uvs_np, faces = _parse_obj(ICT_HEAD_OBJ)
        if len(verts_np) > 0 and faces:
            front_faces: List[List[Tuple[int, int]]] = []
            used_v = set()
            used_uv = set()

            # Prefer curated topological edge-loop face IDs stored in ICT_IDENTITY_NPZ
            fm_face_indices = None
            if os.path.isfile(ICT_IDENTITY_NPZ):
                try:
                    with np.load(ICT_IDENTITY_NPZ, allow_pickle=False) as d:
                        if "facemask_face_ids" in d:
                            fm_face_indices = [int(i) for i in d["facemask_face_ids"].tolist() if 0 <= int(i) < len(faces)]
                except Exception:
                    fm_face_indices = None

            if fm_face_indices:
                for fi in fm_face_indices:
                    fv = faces[fi]
                    front_faces.append(fv)
                    for vi, vti in fv:
                        used_v.add(vi)
                        if vti >= 0:
                            used_uv.add(vti)
            else:
                for fv in faces:
                    vis = [vi for vi, _ in fv]
                    avg_z = float(np.mean(verts_np[vis, 2]))
                    avg_y = float(np.mean(verts_np[vis, 1]))
                    if avg_z >= 2.02 and avg_y >= -5.72:
                        front_faces.append(fv)
                        for vi, vti in fv:
                            used_v.add(vi)
                            if vti >= 0:
                                used_uv.add(vti)

            if front_faces:
                source_vert_map = sorted(used_v)
                old_to_new_v = {ov: nv for nv, ov in enumerate(source_vert_map)}
                uv_map = sorted(used_uv)
                old_to_new_uv = {ou: nu for nu, ou in enumerate(uv_map)}

                sub_verts = verts_np[source_vert_map].copy()
                bmin = sub_verts.min(axis=0)
                bmax = sub_verts.max(axis=0)
                sub_verts -= 0.5 * (bmin + bmax)
                sub_uvs = uvs_np[uv_map].copy() if uv_map else np.empty((0, 2), dtype=np.float64)
                remapped_faces = [
                    [(old_to_new_v[vi], old_to_new_uv[vti] if vti >= 0 else -1) for vi, vti in fv]
                    for fv in front_faces
                ]
                mesh = _build_maya_mesh(sub_verts, sub_uvs, remapped_faces, name)
                _set_string_attr(mesh, PRESET_ID_ATTR, "ict_vfx_face_mask")
                _set_string_attr(mesh, SOURCE_VERT_MAP_ATTR, json.dumps(source_vert_map))
                return mesh

    # Fallback to Maya BasicHead slice
    mesh = _create_human_head(name=name)
    shape = cmds.listRelatives(mesh, shapes=True, type="mesh", fullPath=True)[0]
    dag = camera_utils.get_dag_path(shape)
    fn_mesh = om2.MFnMesh(dag)

    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    faces_to_delete = []
    for f_idx in range(fn_mesh.numPolygons):
        verts = fn_mesh.getPolygonVertices(f_idx)
        n_v = float(len(verts))
        avg_y = sum(pts[v].y for v in verts) / n_v
        avg_z = sum(pts[v].z for v in verts) / n_v
        if avg_z < 0.8 or avg_y < -8.2:
            faces_to_delete.append(f"{mesh}.f[{f_idx}]")

    if faces_to_delete:
        cmds.delete(faces_to_delete)

    cmds.delete(mesh, ch=True)
    bb = cmds.exactWorldBoundingBox(mesh)
    cx = 0.5 * (bb[0] + bb[3])
    cy = 0.5 * (bb[1] + bb[4])
    cz = 0.5 * (bb[2] + bb[5])
    cmds.move(-cx, -cy, -cz, mesh, relative=True, worldSpace=True)
    cmds.makeIdentity(mesh, apply=True, translate=True, rotate=True, scale=True)
    cmds.xform(mesh, centerPivots=True)
    return mesh


def get_custom_preset_files() -> List[Tuple[str, str]]:
    """Scan `assets/custom/` for user-added .obj/.fbx/.ma/.mb presets."""
    if not os.path.isdir(CUSTOM_PRESETS_DIR):
        return []
    out: List[Tuple[str, str]] = []
    for entry in sorted(os.listdir(CUSTOM_PRESETS_DIR)):
        ext = os.path.splitext(entry)[1].lower()
        if ext in CUSTOM_EXTENSIONS:
            stem = os.path.splitext(entry)[0]
            out.append((f"[Custom] {stem}", os.path.join(CUSTOM_PRESETS_DIR, entry)))
    return out


def get_preset_names() -> List[str]:
    """Return built-in preset names followed by any `[Custom]` meshes in `assets/custom/`."""
    return list(BUILTIN_PRESET_NAMES) + [label for label, _path in get_custom_preset_files()]


def add_custom_preset_file(src_path: str) -> Tuple[bool, str, str]:
    """Copy a user-selected .obj/.fbx/.ma/.mb file into `assets/custom/`."""
    if not src_path or not os.path.isfile(src_path):
        return False, "", "Selected mesh file does not exist."
    ext = os.path.splitext(src_path)[1].lower()
    if ext not in CUSTOM_EXTENSIONS:
        return False, "", f"Unsupported mesh format '{ext}'. Use .obj, .fbx, .ma, or .mb."

    os.makedirs(CUSTOM_PRESETS_DIR, exist_ok=True)
    filename = os.path.basename(src_path)
    dst_path = os.path.join(CUSTOM_PRESETS_DIR, filename)
    if os.path.abspath(src_path) != os.path.abspath(dst_path):
        shutil.copy2(src_path, dst_path)

    label = f"[Custom] {os.path.splitext(filename)[0]}"
    return True, label, f"Added custom preset '{label}' to assets/custom/."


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
    custom_map: Dict[str, str] = dict(get_custom_preset_files())
    if preset_name in custom_map:
        c_path = custom_map[preset_name]
        stem = os.path.splitext(os.path.basename(c_path))[0]
        clean_name = "geoTrack_" + "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in stem)
        ext = os.path.splitext(c_path)[1].lower()
        if ext == ".obj":
            mesh = _create_mesh_from_obj(c_path, clean_name, target_height=20.0)
        else:
            mesh = _import_normalized_mesh(c_path, clean_name, target_height=20.0)
        dist = 48.0
    elif preset_name in ("Head (VFX Clean)", "Head (Human Base)"):
        mesh = _create_human_head("geoTrack_HumanHead")
        dist = 48.0
    elif preset_name == "Head (Google GNM)":
        from maya_geotracker import gnm_model
        mesh = gnm_model.create_gnm_head_mesh("geoTrack_GNMHead")
        dist = 48.0
    elif preset_name == "Head Clean (Google GNM)":
        from maya_geotracker import gnm_model
        mesh = gnm_model.create_gnm_clean_head_mesh("geoTrack_GNMHeadClean")
        dist = 48.0
    elif preset_name == "Face Mask (Google GNM)":
        from maya_geotracker import gnm_model
        mesh = gnm_model.create_gnm_face_mask_mesh("geoTrack_GNMFaceMask")
        dist = 45.0
    elif preset_name in ("Face Mask (VFX Front)", "Face Mask (Human Front)"):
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
