"""
Small hardware commands for testing the camera and DMD one step at a time.
Used by sim_gui.py, and usable on their own:

    python python/hw_tools.py check
    python python/hw_tools.py show 3
    python python/hw_tools.py cycle --count 11 --delay 1
    python python/hw_tools.py capture --index 0 --exposure-us 16667 --led-green 70

Each command opens the devices, does its job and releases them, so a failure
never leaves the camera or DMD held by another program.
"""
import argparse
import os
import sys
import time
from datetime import datetime

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(FILE_DIR, ".."))
DLL_DIR = os.path.join(REPO_DIR, "dlls")

from sim_run import StopRequested, stop_requested


def _add_dlls():
    try:
        os.add_dll_directory(DLL_DIR)
    except Exception as e:
        print(f"DLL directory not found at {DLL_DIR} ({e}). Follow the one-time setup in the README.")


def _open_dmd(led_green=None):
    from load_dlpc350 import DLPC350
    dmd = DLPC350()
    if not dmd.connectDLP():
        raise RuntimeError("Could not connect to the DLP LightCrafter over USB. "
                           "Is it plugged in and powered, and is the TI GUI closed?")
    import dmd_led
    dmd_led.restore_if_needed(dmd)
    if led_green is not None:
        dmd.setLEDCurrent(r=0, g=led_green, b=0)
    return dmd


def cmd_check(a):
    ok = True
    _add_dlls()
    print("--- Camera")
    try:
        from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
        with TLCameraSDK() as sdk:
            cams = sdk.discover_available_cameras()
            if not cams:
                print("FAIL: no camera found. Is it plugged in, and is ThorCam closed?")
                ok = False
            else:
                with sdk.open_camera(cams[0]) as cam:
                    print(f"OK: {cam.model}, serial {cams[0]}, "
                          f"{cam.image_width_pixels} x {cam.image_height_pixels}, {cam.bit_depth}-bit")
    except Exception as e:
        print(f"FAIL: {e}")
        ok = False
    print("--- DMD")
    try:
        dmd = _open_dmd()
        src = dmd.getInputSource()
        print(f"OK: connected. Input source {src} "
              f"({'flash images' if src == 2 else 'NOT flash images; set it in the TI GUI'})")
        import dmd_led
        en = dmd_led.get_led_enable(dmd)
        print(f"    LED enable setting 0x{en:02x}"
              + ("  (all LEDs off! Power-cycle the LightCrafter or use the TI GUI to re-enable)"
                 if en & 0x0F == 0 else ""))
        if src != 2:
            ok = False
    except Exception as e:
        print(f"FAIL: {e}")
        ok = False
    print("All checks passed." if ok else "Some checks FAILED (see above).")
    return 0 if ok else 1


def cmd_show(a):
    dmd = _open_dmd(a.led_green)
    dmd.loadImage(a.index)
    print(f"DMD is showing flash image {a.index}.")
    return 0


def cmd_cycle(a):
    dmd = _open_dmd(a.led_green)
    try:
        for i in range(a.count):
            if stop_requested():
                raise StopRequested
            dmd.loadImage(i)
            print(f"Showing flash image {i}")
            time.sleep(a.delay)
    finally:
        dmd.loadImage(0)
    print("Done; back to image 0.")
    return 0


def cmd_capture(a):
    import cv2
    import numpy as np
    import tifffile as tif
    import camera
    _add_dlls()
    from thorlabs_tsi_sdk.tl_camera import TLCameraSDK

    dmd = _open_dmd(a.led_green)
    out_dir = a.out_dir or os.path.join(REPO_DIR, "captures", "single")
    os.makedirs(out_dir, exist_ok=True)
    with TLCameraSDK() as sdk:
        cams = sdk.discover_available_cameras()
        if not cams:
            raise RuntimeError("No camera found. Is it plugged in, and is ThorCam closed?")
        with sdk.open_camera(cams[0]) as cam:
            camera.init_camera_triggered(cam, exposure_time_us=a.exposure_us)
            try:
                dmd.loadImage(a.index)
                time.sleep(a.settle_ms / 1000)
                if a.led_off:
                    import dmd_led
                    with dmd_led.leds_off(dmd, settle_s=a.settle_ms / 1000):
                        img = camera.capture_triggered(cam)  # raw 10-bit values
                else:
                    img = camera.capture_triggered(cam)      # raw 10-bit values
            finally:
                cam.disarm()
    stem = (f"single_{datetime.now().strftime('%y-%m-%d_%H-%M-%S')}_img{a.index:02d}"
            + ("_ledoff" if a.led_off else ""))
    tif_path = os.path.join(out_dir, stem + ".tif")
    tif.imwrite(tif_path, (img << 6).astype(np.uint16), photometric="minisblack")

    sat = float(np.mean(img >= 1022))
    print(f"Flash image {a.index}, exposure {a.exposure_us} us, "
          + ("LEDs switched OFF" if a.led_off else f"LED {a.led_green}"))
    print(f"  mean {img.mean():.1f}   99.9th percentile {np.percentile(img, 99.9):.0f}   "
          f"max {img.max()}/1023   saturated {sat:.2%}")
    if sat > 1e-3:
        print("  WARNING: saturated. Lower the exposure or LED current.")
    elif np.percentile(img, 99.9) < 200:
        print("  Note: image is dim; a longer exposure or higher LED current would help.")
    lo, hi = np.percentile(img, [0.5, 99.8])
    prev = np.clip((img - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    png = os.path.join(out_dir, stem + ".png")
    cv2.imwrite(png, prev)
    print(f"Saved {tif_path}")
    print(f"PREVIEW: {png}")
    return 0


def fringe_contrast(frames, phases_deg, period_range):
    """
    Local fringe modulation from equally spaced phase images (1 = full
    contrast, 0 = none). The phase combination sum I_j exp(-i phi_j) is
    demodulated at the fringe frequency and then averaged over about 1.5
    fringe periods, so noise averages out instead of adding up.
    Returns (modulation map, mask of the illuminated area, fringe k, fringe contrast).
    """
    import cv2
    import numpy as np
    from recalibrate import find_fringe, phase_combination
    k, _, contrast = find_fringe(frames, phases_deg, period_range)
    z = phase_combination(frames, phases_deg)
    h, w = z.shape
    d = z * np.exp(-2j * np.pi * k[1] * np.arange(h))[:, None] * np.exp(-2j * np.pi * k[0] * np.arange(w))[None, :]
    sigma = 1.5 / np.linalg.norm(k)
    db = cv2.GaussianBlur(d.real, (0, 0), sigma) + 1j * cv2.GaussianBlur(d.imag, (0, 0), sigma)
    sb = cv2.GaussianBlur(sum(frames), (0, 0), sigma)
    m = 2 * np.abs(db) / np.maximum(sb, 1e-9)
    mask = sb > 0.3 * np.percentile(sb, 99)
    return m, mask, k, contrast


def cmd_contrast(a):
    import cv2
    import numpy as np
    import camera
    import sim_reconstruct as sr
    _add_dlls()
    from thorlabs_tsi_sdk.tl_camera import TLCameraSDK

    groups = sr.grating_groups(sr.load_manifest(a.patterns))
    if not 1 <= a.angle <= len(groups):
        raise SystemExit(f"--angle must be 1 to {len(groups)} for this pattern set.")
    g = groups[a.angle - 1]
    phases = [e["phase_deg"] for e in g["entries"]]
    # Search near the period the current calibration predicts. Recalibrate first
    # if the optics changed a lot; a wider window can lock onto stray peaks.
    p_nom = 1 / np.linalg.norm(g["k_cam"])
    period_range = (max(3.0, p_nom * 0.6), min(200.0, p_nom * 1.6))
    out_dir = os.path.join(REPO_DIR, "captures", "single")
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, "contrast_map.png")

    dmd = _open_dmd(a.led_green)
    print(f"Measuring fringe contrast at angle {g['angle']:g} ({len(phases)} phases)."
          + (" Repeating until Stop." if a.repeat else ""))
    print("Modulation map: white = full fringe contrast, black = none (fixed 0-1 scale).")
    n = 0
    with TLCameraSDK() as sdk:
        cams = sdk.discover_available_cameras()
        if not cams:
            raise RuntimeError("No camera found. Is it plugged in, and is ThorCam closed?")
        with sdk.open_camera(cams[0]) as cam:
            camera.init_camera_triggered(cam, exposure_time_us=a.exposure_us)
            try:
                while True:
                    frames = []
                    for e in g["entries"]:
                        if stop_requested():
                            raise StopRequested
                        dmd.loadImage(e["index"])
                        time.sleep(a.settle_ms / 1000)
                        frames.append(camera.capture_triggered(cam).astype(float))
                    top = max(f.max() for f in frames)
                    m, mask, k, contrast = fringe_contrast(frames, phases, period_range)
                    p10, p50, p90 = np.percentile(m[mask], [10, 50, 90]) if mask.any() else (0, 0, 0)
                    n += 1
                    per = 1 / np.linalg.norm(k)
                    print(f"#{n:3d}  modulation median {p50:.3f} (10-90%: {p10:.3f}-{p90:.3f})   "
                          f"fringe {per:.2f} px, contrast {contrast:.4f}   max {top:.0f}/1023"
                          + ("  SATURATED" if top >= 1022 else "")
                          + ("  (period far from the calibration; recalibrate)"
                             if abs(per / p_nom - 1) > 0.25 else ""))
                    view = np.clip(m, 0, 1) * 255
                    view = np.where(mask, view, view * 0.3).astype(np.uint8)
                    cv2.imwrite(png, cv2.resize(view, (720, int(720 * view.shape[0] / view.shape[1])),
                                                interpolation=cv2.INTER_AREA))
                    print(f"PREVIEW: {png}")
                    if not a.repeat:
                        break
            except StopRequested:
                if not a.repeat:
                    raise
                print("Stopped.")
            finally:
                cam.disarm()
                dmd.loadImage(0)
    return 0


def main():
    p = argparse.ArgumentParser(description="Camera and DMD test commands.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="check that the camera and DMD respond")
    s = sub.add_parser("show", help="show one flash image on the DMD")
    s.add_argument("index", type=int)
    s.add_argument("--led-green", type=int, default=None)
    c = sub.add_parser("cycle", help="step through flash images 0..count-1")
    c.add_argument("--count", type=int, default=11)
    c.add_argument("--delay", type=float, default=1.0)
    c.add_argument("--led-green", type=int, default=None)
    g = sub.add_parser("capture", help="show one flash image and capture one frame")
    g.add_argument("--index", type=int, default=0)
    g.add_argument("--exposure-us", type=int, default=16667)
    g.add_argument("--led-green", type=int, default=70)
    g.add_argument("--settle-ms", type=int, default=500)
    g.add_argument("--out-dir", default=None)
    g.add_argument("--led-off", action="store_true", help="switch the LEDs off for this frame (dark frame)")
    m = sub.add_parser("contrast", help="measure fringe contrast at one angle (for focusing)")
    m.add_argument("--patterns", required=True, help="pattern folder flashed on the DMD")
    m.add_argument("--angle", type=int, default=1, help="which angle of the set, 1 = first")
    m.add_argument("--repeat", action="store_true", help="keep measuring until stopped")
    m.add_argument("--exposure-us", type=int, default=16667)
    m.add_argument("--led-green", type=int, default=70)
    m.add_argument("--settle-ms", type=int, default=500)
    a = p.parse_args()
    try:
        return {"check": cmd_check, "show": cmd_show, "cycle": cmd_cycle,
                "capture": cmd_capture, "contrast": cmd_contrast}[a.cmd](a)
    except StopRequested:
        print("Stopped by user.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
