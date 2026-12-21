"""GitHub release checker & safe auto-updater for Maya GeoTracker (stdlib only)."""

import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from typing import Any, Callable, Dict, Optional, Tuple


CURRENT_VERSION = "1.4.0"
REPO_OWNER = "StormvnCGi"
REPO_NAME = "maya-geotracker"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}"
RELEASES_API_URL = f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases/latest"

# Folders never overwritten during an auto-update
_PROTECTED_TOP_DIRS = {"vendor", ".git", "__pycache__"}
_PROTECTED_REL_PREFIXES = ("assets/custom/", "vendor/")


def get_tool_root() -> str:
    env_root = os.environ.get("MAYA_GEOTRACKER_ROOT", "")
    if env_root and os.path.isdir(env_root):
        return env_root
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_version(tag: str) -> Tuple[int, ...]:
    """Parse a semantic version tag like 'v1.4.2' into (1, 4, 2)."""
    s = str(tag or "").strip().lstrip("vV")
    parts = []
    for token in s.split("."):
        num = ""
        for ch in token:
            if ch.isdigit():
                num += ch
            else:
                break
        if num:
            parts.append(int(num))
    return tuple(parts) if parts else (0,)


def is_newer_version(latest_tag: str, current_ver: str = CURRENT_VERSION) -> bool:
    return parse_version(latest_tag) > parse_version(current_ver)


def check_for_update(timeout: float = 6.0) -> Dict[str, Any]:
    """Query GitHub Releases API for the latest Maya GeoTracker release."""
    result: Dict[str, Any] = {
        "ok": False,
        "has_update": False,
        "current_version": CURRENT_VERSION,
        "latest_version": CURRENT_VERSION,
        "tag_name": f"v{CURRENT_VERSION}",
        "release_notes": "",
        "html_url": f"{REPO_URL}/releases",
        "zip_url": "",
        "error": "",
    }
    try:
        req = urllib.request.Request(
            RELEASES_API_URL,
            headers={
                "User-Agent": f"MayaGeoTracker/{CURRENT_VERSION}",
                "Accept": "application/vnd.github+json",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))

        tag_name = str(data.get("tag_name") or "").strip()
        if not tag_name:
            result["error"] = "No release tag found on GitHub."
            return result

        # Prefer the clean packaged release .zip asset, fall back to source zipball
        zip_url = ""
        for asset in data.get("assets") or []:
            name = str(asset.get("name") or "").lower()
            dl = str(asset.get("browser_download_url") or "")
            if name.endswith(".zip") and dl:
                zip_url = dl
                break
        if not zip_url:
            zip_url = str(data.get("zipball_url") or "")

        result["ok"] = True
        result["tag_name"] = tag_name
        result["latest_version"] = tag_name.lstrip("vV")
        result["release_notes"] = str(data.get("body") or "").strip()
        result["html_url"] = str(data.get("html_url") or f"{REPO_URL}/releases")
        result["zip_url"] = zip_url
        result["has_update"] = is_newer_version(tag_name, CURRENT_VERSION)
        return result
    except urllib.error.HTTPError as exc:
        result["error"] = f"GitHub API returned HTTP {exc.code}."
        return result
    except Exception as exc:
        result["error"] = str(exc)
        return result


def _is_protected_relpath(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    if not parts:
        return True
    if parts[0] in _PROTECTED_TOP_DIRS:
        return True
    for pref in _PROTECTED_REL_PREFIXES:
        if rel_posix.startswith(pref):
            return True
    return False


def download_and_install_update(
    zip_url: str,
    target_root: Optional[str] = None,
    timeout: float = 60.0,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[bool, str]:
    """Download a release zip from GitHub and safely extract over target_root.

    Preserves `vendor/` and `assets/custom/`. Protects against zip-slip paths.
    """
    if not zip_url:
        return False, "No downloadable release archive URL found."

    dest_root = os.path.abspath(target_root or get_tool_root())
    if not os.path.isdir(dest_root):
        return False, f"Install directory does not exist: {dest_root}"

    tmp_dir = tempfile.mkdtemp(prefix="geotracker_update_")
    try:
        zip_path = os.path.join(tmp_dir, "update.zip")
        if progress_cb:
            progress_cb("Downloading release archive from GitHub...")
        req = urllib.request.Request(zip_url, headers={"User-Agent": f"MayaGeoTracker/{CURRENT_VERSION}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(zip_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)

        extract_dir = os.path.join(tmp_dir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        if progress_cb:
            progress_cb("Extracting update package...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_path = os.path.normpath(os.path.join(extract_dir, member.filename))
                if not member_path.startswith(os.path.abspath(extract_dir) + os.sep) and member_path != os.path.abspath(extract_dir):
                    return False, f"Unsafe archive path detected: {member.filename}"
            zf.extractall(extract_dir)

        # Detect single top-level wrapper folder (standard for GitHub release zips & zipballs)
        src_root = extract_dir
        entries = [e for e in os.listdir(extract_dir) if e != "__MACOSX"]
        if len(entries) == 1:
            candidate = os.path.join(extract_dir, entries[0])
            if os.path.isdir(candidate):
                src_root = candidate

        if progress_cb:
            progress_cb("Installing updated files (preserving vendor/ and assets/custom/)...")

        copied = 0
        for dirpath, dirnames, filenames in os.walk(src_root):
            # Prune protected directories early
            rel_dir = os.path.relpath(dirpath, src_root).replace("\\", "/")
            if rel_dir != "." and _is_protected_relpath(rel_dir + "/"):
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git")]
            for fname in filenames:
                if fname.endswith(".pyc"):
                    continue
                src_file = os.path.join(dirpath, fname)
                rel_file = os.path.relpath(src_file, src_root).replace("\\", "/")
                if _is_protected_relpath(rel_file):
                    continue
                dst_file = os.path.join(dest_root, rel_file.replace("/", os.sep))
                os.makedirs(os.path.dirname(dst_file), exist_ok=True)
                shutil.copy2(src_file, dst_file)
                copied += 1

        if copied == 0:
            return False, "Update archive contained no installable files."
        return True, f"Updated {copied} files in {dest_root}.\nPlease restart Maya to finish loading the new version."
    except Exception as exc:
        return False, f"Update failed: {exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
