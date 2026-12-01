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


def acquire(pattern_dir, out_dir, exposure_us=14000, settle_ms=300,
            led_green=255, dark=True, show=True):
    """Capture every grating (+ solid, + dark) pattern of a set into out_dir/raw."""
    # Hardware imports live here so --from works on a machine without the SDKs.
    try:
        os.add_dll_directory(DLL_DIR)
    except Exception as e:
        print(f"DLL directory not found at {DLL_DIR} ({e}). Follow the one-time setup in the README.")
    from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
    import camera
    from load_dlpc350 import DLPC350

    manifest = sr.load_manifest(pattern_dir)
    entries = [e for e in manifest["patterns"]
               if e["kind"] in ("grating", "solid") or (dark and e["kind"] == "dark")]
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    shutil.copy(os.path.join(pattern_dir, "manifest.json"), out_dir)

    if show:
        import cv2

    dmd = DLPC350()
    if not dmd.connectDLP():
        raise RuntimeError("Could not connect to the DLP LightCrafter over USB.")
    dmd.setLEDCurrent(r=0, g=led_green, b=0)

    frames, saturated = {}, {}
    with TLCameraSDK() as sdk:
        cams = sdk.discover_available_cameras()
        if not cams:
            raise RuntimeError("No cameras detected.")
        with sdk.open_camera(cams[0]) as tl_camera:
            camera.init_camera_triggered(tl_camera, exposure_time_us=exposure_us)
            full_scale = (2 ** getattr(tl_camera, "bit_depth", 10) - 1) << 6
            try:
                for e in entries:
                    dmd.loadImage(e["index"])
                    time.sleep(settle_ms / 1000)       # flash load + buffer swap
                    img = camera.capture_triggered(tl_camera, shift_left=True)
                    name = "dark.tif" if e["kind"] == "dark" else sr.capture_name(e)
                    tif.imwrite(os.path.join(raw_dir, name), img, photometric="minisblack")
                    frames[name] = img
                    sat = float(np.mean(img >= full_scale))
                    saturated[name] = sat
                    print(f"[{e['index']:2d}] {name:28s} max {int(img.max()) >> 6:4d}/"
                          f"{full_scale >> 6}" + (f"  SATURATED {sat:.2%}" if sat > 1e-4 else ""))
                    if show:
                        cv2.imshow("SIM capture", img)
                        cv2.waitKey(1)
            finally:
                tl_camera.disarm()
                dmd.loadImage(0)
    if show:
        cv2.destroyAllWindows()

    # If the flash has no dark image at that index the DMD keeps showing the
    # last pattern, so a "dark" frame as bright as the solid one is discarded.
    if "dark.tif" in frames:
        solid = next((frames[n] for n in frames if n.endswith("_solid.tif")), None)
        ref = solid if solid is not None else frames[next(iter(frames))]
        if frames["dark.tif"].mean() > 0.5 * ref.mean():
            print("WARNING: the dark frame is not dark (is the dark pattern flashed at "
                  "that index?). Not using it.")
            os.replace(os.path.join(raw_dir, "dark.tif"), os.path.join(raw_dir, "dark_rejected.tif"))
            frames["dark_rejected.tif"] = frames.pop("dark.tif")

    tif.imwrite(os.path.join(raw_dir, "stack.tif"), np.stack(list(frames.values())),
                photometric="minisblack", imagej=True)
    info = {"pattern_dir": os.path.abspath(pattern_dir), "exposure_us": exposure_us,
            "settle_ms": settle_ms, "led_green": led_green, "camera": str(cams[0]),
            "stack_order": list(frames), "saturated_fraction": saturated,
            "time": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(out_dir, "capture_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    if max(saturated.values()) > 1e-3:
        print("WARNING: some captures are saturated; lower --exposure-us or --led-green. "
              "Saturation distorts the fringes and the reconstruction.")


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
    sr.add_reconstruction_args(p)
    a = p.parse_args()

    if a.from_dir:
        out_dir = a.from_dir
    else:
        out_dir = a.out or os.path.join(
            CAPTURE_ROOT, "sim_" + datetime.now().strftime("%y-%m-%d_%H-%M-%S"))
        acquire(a.patterns, out_dir, exposure_us=a.exposure_us, settle_ms=a.settle_ms,
                led_green=a.led_green, dark=not a.no_dark, show=not a.no_show)
        print(f"Saved captures to {os.path.abspath(out_dir)}")

    sr.reconstruct_dir(out_dir, **sr.reconstruction_kwargs(a))


if __name__ == "__main__":
    main()
