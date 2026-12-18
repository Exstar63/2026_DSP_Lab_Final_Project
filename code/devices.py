"""Find and open the camera and microphone by name (shared by the recorder and the app).

Windows renumbers USB devices when things are plugged in, so devices are matched by
name parts from config.CAM_PREFER / config.MIC_PREFER (w300 first, laptop as backup)."""
import os
import sys

import cv2
import sounddevice as sd

import config as C

_CAM_API = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY  # DSHOW: 720p30 with MJPG


# ---------------- camera ----------------
def list_cameras():
    """[(index, name)] for the DirectShow backend, or [] if names are unavailable."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras
        return [(c.index, c.name) for c in enumerate_cameras(_CAM_API)]
    except Exception:            # package missing or backend unsupported (e.g. Linux test VM)
        return []


def resolve_camera(spec=None):
    """spec: index, name part, or None (= config.CAM_PREFER, then CAM_INDEX).
    Returns (index, name)."""
    cams = list_cameras()
    if spec is not None and str(spec).isdigit():
        i = int(spec)
        return i, dict(cams).get(i, f"camera {i}")
    for part in ([spec] if spec is not None else list(C.CAM_PREFER)):
        for i, name in cams:
            if part.lower() in name.lower():
                return i, name
    if spec is not None:
        sys.exit(f"no camera matching '{spec}' (see --list-devices)")
    print(f"WARNING: no camera matching {C.CAM_PREFER}, using index {C.CAM_INDEX}")
    return C.CAM_INDEX, dict(cams).get(C.CAM_INDEX, f"camera {C.CAM_INDEX}")


def open_camera(spec=None):
    """Open the chosen camera at CAM_WIDTH x CAM_HEIGHT @ CAM_FPS. Returns (cap, name)."""
    index, name = resolve_camera(spec)
    cap = cv2.VideoCapture(index, _CAM_API)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, C.CAM_FPS)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera [{index}] {name}")
    return cap, f"[{index}] {name}"


# ---------------- microphone ----------------
def find_input(name_part):
    """Index of the first input device whose name contains name_part (or None)."""
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and name_part.lower() in d["name"].lower():
            return i
    return None


def resolve_mic(spec=None):
    """spec: index, name part, or None (= config.MIC_PREFER, then system default).
    Returns (index or None, name)."""
    if spec is not None:
        i = int(spec) if str(spec).isdigit() else find_input(spec)
        if i is None:
            sys.exit(f"no input device matching '{spec}' (see --list-devices)")
    else:
        i = next((j for j in (find_input(p) for p in C.MIC_PREFER) if j is not None), None)
        if i is None:
            print(f"WARNING: no mic matching {C.MIC_PREFER}, using the system default")
    name = sd.query_devices(i if i is not None else sd.default.device[0])["name"]
    return i, f"[{i if i is not None else 'default'}] {name}"


def list_devices():
    """Print cameras and input devices, marking what would be chosen automatically."""
    cam_i, _ = resolve_camera()
    print("cameras (DirectShow):")
    cams = list_cameras()
    for i, name in cams:
        print(f"{'>' if i == cam_i else ' '}{i:3d}  {name}")
    if not cams:
        print("   (names unavailable)")
    mic_i, _ = resolve_mic()
    apis = sd.query_hostapis()
    print("microphones:")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"{'>' if i == mic_i else ' '}{i:3d}  {d['name'][:45]:45s}  "
                  f"{apis[d['hostapi']]['name']:22s} {int(d['default_samplerate'])} Hz")
    print("> = chosen automatically (config.CAM_PREFER / MIC_PREFER)")
