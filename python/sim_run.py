"""
One command for a full SIM acquisition: show every pattern in a pattern set
on the DMD, capture each one, then reconstruct.

    python python/sim_run.py --patterns patterns/period_9.4cam_3ph

The pattern set must be the one flashed onto the LightCrafter, with flash
image i = manifest index i (the order sim_patterns.py writes the BMPs in).

Everything is saved to captures/sim_<timestamp>/:
    manifest.json                 copy of the pattern manifest used
    capture_info.json             exposure, settle time, camera, saturation
    raw/<pattern>.tif             one 16-bit capture per pattern (10-bit data << 6)
    raw/dark.tif                  all-mirrors-off frame (if the set has one)
    raw/stack.tif                 every raw capture as one ImageJ stack
    reconstruction/
        reconstruction.tif        SIM result (float32)
        widefield.tif             mean of the grating captures (float32)
        *.png                     8-bit previews, side-by-side, spectra
        reconstruction_params.json  fitted fringe vectors, modulation, cutoff

To reconstruct a capture folder again (e.g. with other settings), without
the hardware:
    python python/sim_run.py --from captures/sim_<timestamp> --wiener 0.2
"""
import argparse
import json
import os
import shutil
import time
from datetime import datetime

import numpy as np
import tifffile as tif

import sim_reconstruct as sr

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(FILE_DIR, ".."))
DLL_DIR = os.path.join(REPO_DIR, "dlls")
CAPTURE_ROOT = os.path.join(REPO_DIR, "captures")


# The dark frame is taken with the LEDs switched off, so it should be uniform.
# If it is brighter where the illumination falls, the LED was not fully off.
# (Mirrors-off dark frames measured 2026-12-01: clean 0.04 %; ones showing a
# copy of an earlier pattern 1.7-6 %.)
DARK_MAX_FRACTION = 0.005


def dark_fraction(dark, frames):
    """
    How much brighter a dark frame is inside the illuminated area than outside
    it, as a fraction of the same difference in the lit frames already
    captured. Uses the solid frame if there is one, else twice the first
    grating (a grating lights half the mirrors). Returns None if there is
    nothing to compare with.
    """
    solid = next((f for n, f in frames.items() if n.endswith("_solid.tif")), None)
    if solid is not None:
        ref = solid.astype(float)
    elif frames:
        ref = 2.0 * next(iter(frames.values())).astype(float)
    else:
        return None
    dark = dark.astype(float)
    top = np.percentile(ref, 99)
    lit, unlit = ref > 0.5 * top, ref < 0.05 * top
    if not lit.any():
        return None
    if unlit.sum() > 1000:
        d_bg, r_bg = dark[unlit].mean(), ref[unlit].mean()
    else:                        # illumination fills the frame: use the darkest pixels as background
        d_bg, r_bg = np.percentile(dark, 5), np.percentile(ref, 5)
    return float(max(dark[lit].mean() - d_bg, 0) / max(ref[lit].mean() - r_bg, 1e-9))


LIVE_DIR = os.path.join(CAPTURE_ROOT, "live")
_live_count = 0


def publish_preview(img, label, saturated=None, width=560):
    """
    Write a small 8-bit view of a camera frame and print a PREVIEW: line, which
    makes the GUI show it. Saturated pixels (bool mask) are drawn red.
    Alternates between two files and replaces each one in a single step, so the
    GUI never reads a half-written image.
    """
    import cv2
    global _live_count
    _live_count += 1
    os.makedirs(LIVE_DIR, exist_ok=True)
    path = os.path.join(LIVE_DIR, f"live_{_live_count % 2}.png")
    h, w = img.shape
    size = (width, max(1, round(h * width / w))) if w > width else (w, h)
    small = cv2.resize(img.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(small, [0.5, 99.8])
    view = np.clip((small - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    if saturated is not None:
        sat = cv2.resize(saturated.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        view[sat] = (0, 0, 255)
    cv2.putText(view, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(view, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    tmp = path + ".tmp.png"
    cv2.imwrite(tmp, view)
    try:
        os.replace(tmp, path)
    except OSError:              # the GUI is reading this file right now; skip this frame
        return
    print(f"PREVIEW: {path}", flush=True)


class StopRequested(Exception):
    """Raised between patterns when the user asks to stop (see stop_requested)."""


def stop_requested():
    """True once the file named by $SIM_STOP_FILE exists (the GUI creates it to stop a run)."""
    path = os.environ.get("SIM_STOP_FILE")
    return bool(path) and os.path.exists(path)


def acquire(pattern_dir, out_dir, exposure_us=14000, settle_ms=300,
            led_green=255, dark=True, show=True, preview=False):
    """
    Capture every grating (+ solid) pattern of a set into out_dir/raw, then
    (if dark) a dark frame with the LEDs switched off. A dark pattern in the
    set is not needed and not used. show opens an OpenCV window; preview sends
    each frame to the GUI's preview pane instead (see publish_preview).
    """
    # Hardware imports live here so --from works on a machine without the SDKs.
    try:
        os.add_dll_directory(DLL_DIR)
    except Exception as e:
        print(f"DLL directory not found at {DLL_DIR} ({e}). Follow the one-time setup in the README.")
    from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
    import camera
    import dmd_led
    from load_dlpc350 import DLPC350

    manifest = sr.load_manifest(pattern_dir)
    entries = [e for e in manifest["patterns"] if e["kind"] in ("grating", "solid")]
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    shutil.copy(os.path.join(pattern_dir, "manifest.json"), out_dir)

    if show:
        import cv2

    dmd = DLPC350()
    if not dmd.connectDLP():
        raise RuntimeError("Could not connect to the DLP LightCrafter over USB.")
    dmd_led.restore_if_needed(dmd)
    dmd.setLEDCurrent(r=0, g=led_green, b=0)

    frames, saturated = {}, {}
    with TLCameraSDK() as sdk:
        cams = sdk.discover_available_cameras()
        if not cams:
            raise RuntimeError("No cameras detected.")
        with sdk.open_camera(cams[0]) as tl_camera:
            camera.init_camera_triggered(tl_camera, exposure_time_us=exposure_us)
            full_scale = (2 ** getattr(tl_camera, "bit_depth", 10) - 1) << 6
            # The CS165MU clips at 1022, not 1023 (measured 2026-12-01), so count
            # anything within one count of full scale as saturated.
            sat_level = full_scale - (1 << 6)
            def keep(name, img, label):
                tif.imwrite(os.path.join(raw_dir, name), img, photometric="minisblack")
                frames[name] = img
                sat = float(np.mean(img >= sat_level))
                saturated[name] = sat
                print(f"[{label}] {name:28s} max {int(img.max()) >> 6:4d}/"
                      f"{full_scale >> 6}" + (f"  SATURATED {sat:.2%}" if sat > 1e-4 else ""))
                if show:
                    cv2.imshow("SIM capture", img)
                    cv2.waitKey(1)
                if preview:
                    publish_preview(img, f"[{label}] {os.path.splitext(name)[0]}  max "
                                    f"{int(img.max()) >> 6}/{full_scale >> 6}", img >= sat_level)

            try:
                for e in entries:
                    if stop_requested():
                        raise StopRequested
                    dmd.loadImage(e["index"])
                    time.sleep(settle_ms / 1000)       # flash load + buffer swap
                    keep(sr.capture_name(e), camera.capture_triggered(tl_camera, shift_left=True),
                         f"{e['index']:2d}")
                if dark and not stop_requested():
                    # The DMD keeps showing the last pattern, so any light that
                    # still gets through shows up in the uniformity check below.
                    with dmd_led.leds_off(dmd, settle_s=settle_ms / 1000):
                        img = camera.capture_triggered(tl_camera, shift_left=True)
                    frac = dark_fraction(img, frames)
                    name = "dark.tif"
                    if frac is not None and frac > DARK_MAX_FRACTION:
                        print(f"WARNING: the LED-off dark frame still shows the illumination "
                              f"({frac:.1%} of the lit frames), so the LED did not switch off "
                              "fully. Not using it.")
                        name = "dark_rejected.tif"
                    keep(name, img, "LED off")
            finally:
                tl_camera.disarm()
                dmd.loadImage(0)
    if show:
        cv2.destroyAllWindows()

    tif.imwrite(os.path.join(raw_dir, "stack.tif"), np.stack(list(frames.values())),
                photometric="minisblack", imagej=True)
    info = {"pattern_dir": os.path.abspath(pattern_dir), "exposure_us": exposure_us,
            "settle_ms": settle_ms, "led_green": led_green, "camera": str(cams[0]),
            "stack_order": list(frames), "saturated_fraction": saturated,
            "time": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(out_dir, "capture_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    # Only the grating frames go into the reconstruction; a saturated solid
    # frame is harmless (it is brighter than any grating at the same settings).
    grating_sat = [saturated[sr.capture_name(e)] for e in entries if e["kind"] == "grating"]
    if grating_sat and max(grating_sat) > 1e-3:
        print("WARNING: some grating captures are saturated; lower --exposure-us or --led-green. "
              "Saturation distorts the fringes and the reconstruction.")
    elif max(saturated.values()) > 1e-3:
        print("Note: the solid frame is saturated. It is not used in the reconstruction, "
              "so this does not affect the result.")


def main():
    p = argparse.ArgumentParser(description="Capture a SIM pattern set and reconstruct it.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--patterns", help="pattern folder (with manifest.json) that is flashed on the DMD")
    src.add_argument("--from", dest="from_dir", help="skip capture; reconstruct this capture folder")
    p.add_argument("--out", default=None, help="capture folder (default captures/sim_<timestamp>)")
    p.add_argument("--exposure-us", type=int, default=14000)
    p.add_argument("--settle-ms", type=int, default=300,
                   help="wait after each DMD pattern change before exposing (default 300)")
    p.add_argument("--led-green", type=int, default=255, help="green LED current 0-255")
    p.add_argument("--no-dark", action="store_true", help="do not capture the dark pattern")
    p.add_argument("--no-show", action="store_true", help="do not show captures in a window")
    p.add_argument("--no-reconstruct", action="store_true", help="capture only; skip reconstruction")
    sr.add_reconstruction_args(p)
    a = p.parse_args()

    if a.from_dir:
        out_dir = a.from_dir
    else:
        out_dir = a.out or os.path.join(
            CAPTURE_ROOT, "sim_" + datetime.now().strftime("%y-%m-%d_%H-%M-%S"))
        try:
            acquire(a.patterns, out_dir, exposure_us=a.exposure_us, settle_ms=a.settle_ms,
                    led_green=a.led_green, dark=not a.no_dark, show=not a.no_show)
        except StopRequested:
            print(f"Stopped by user. Partial captures are in {os.path.abspath(out_dir)}")
            return 2
        print(f"Saved captures to {os.path.abspath(out_dir)}")

    if not a.no_reconstruct:
        sr.reconstruct_dir(out_dir, **sr.reconstruction_kwargs(a))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
