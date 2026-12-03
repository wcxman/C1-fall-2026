"""
One-step recalibration of the DMD -> camera mapping (DMD_TO_CAMERA in
sim_patterns.py). Run it after moving or refocusing any optics.

    python python/recalibrate.py --patterns patterns/period_6dmd_3ph
    python python/recalibrate.py --patterns patterns/period_6dmd_3ph --capture-dir captures/sim_...
    python python/recalibrate.py --patterns patterns/period_6dmd_3ph --capture-dir captures/sim_... --dry-run

Steps:
1. Capture the flashed pattern set (unless --capture-dir is given).
2. Find each angle's fringe anywhere in a wide range of periods. The phase
   images are combined so the sample cancels and only the fringe is left, so
   no starting guess is needed, even if the magnification changed a lot.
3. Fit a rough calibration, reconstruct with it, then fit the refined one
   from the reconstruction's fringe vectors.
4. Check the result. Nothing is changed if a check fails.
5. Write it into sim_patterns.py (backup: sim_patterns.py.bak) and update the
   pattern set's manifest.json (backup kept beside it). The bitmaps are never
   touched, so the DMD never needs to be flashed again after recalibrating.

--dry-run does steps 1-4 and reports, without changing sim_patterns.py or
the pattern set. (It does update the capture folder's own manifest copy and
reconstruction, keeping the original manifest as manifest_original.json.)
"""
import argparse
import json
import math
import os
import shutil
import sys
from datetime import datetime

import numpy as np
import tifffile as tif

import fit_calibration as fc
import sim_patterns as sp
import sim_reconstruct as sr

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(FILE_DIR, ".."))

# A fringe must pass both tests. Measured 2026-12-02 on a USAF capture: real
# fringes 362-982 and 0.015-0.041; noise-only frames 4.3 and 0.0005.
MIN_PEAK_STRENGTH = 30.0      # fringe peak / median of the search band
MIN_CONTRAST = 0.004          # fringe amplitude / mean brightness, 2|Z(k)| / S(0)
MAX_RESIDUAL = 0.05           # relative fit residual
MAX_SCALE_SPREAD = 0.10       # angles must agree on magnification to within this


class RecalibrationError(Exception):
    """A check failed; the message says what to do. Nothing has been changed."""


# ---------------------------------------------------------------------------
# Fringe finding
# ---------------------------------------------------------------------------
def phase_combination(frames, phases_deg):
    """sum_j I_j exp(-i phi_j): the sample cancels, leaving one fringe band."""
    return sum(f * np.exp(-1j * math.radians(p)) for f, p in zip(frames, phases_deg))


def fringe_candidates(frames, phases_deg, period_range, n=5):
    """
    The n strongest separate peaks in the phase combination with period inside
    period_range (camera px), strongest first, as (k in cycles/px,
    strength = peak / band median, contrast = fringe amplitude / mean brightness).
    """
    z = phase_combination(frames, phases_deg)
    h, w = z.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    F = np.abs(np.fft.fft2((z - z.mean()) * win))
    S0 = abs(np.sum(sum(frames) * win))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.hypot(fx, fy)
    band = (r >= 1.0 / period_range[1]) & (r <= 1.0 / period_range[0])
    med = max(np.median(F[band]), 1e-30)
    Fb = np.where(band, F, 0.0)
    out = []
    for _ in range(n):
        iy, ix = np.unravel_index(np.argmax(Fb), Fb.shape)
        if Fb[iy, ix] <= 0:
            break
        py, px = sr._parabolic_peak(F, iy, ix)
        py = py - h if py > h / 2 else py
        px = px - w if px > w / 2 else px
        out.append((np.array([px / w, py / h]), float(Fb[iy, ix] / med), float(2 * Fb[iy, ix] / max(S0, 1e-30))))
        # Blank this peak (5 bins around it, with wrap-around) before looking for the next.
        Fb[np.ix_(np.arange(iy - 5, iy + 6) % h, np.arange(ix - 5, ix + 6) % w)] = 0
    return out


def find_fringe(frames, phases_deg, period_range):
    """Strongest fringe peak; see fringe_candidates."""
    return fringe_candidates(frames, phases_deg, period_range, n=1)[0]


def pick_consistent(kd_list, candidates):
    """
    One candidate per angle, chosen so all angles agree on magnification
    (camera px per DMD column). Among combinations within MAX_SCALE_SPREAD,
    the one with the largest total log-strength wins. Returns (choice, spread),
    or (strongest per angle, its spread) if no combination agrees.
    """
    import itertools
    best = None
    for combo in itertools.product(*candidates):
        ratios = [np.linalg.norm(kd) / np.linalg.norm(c[0]) for kd, c in zip(kd_list, combo)]
        spread = (max(ratios) - min(ratios)) / np.mean(ratios)
        if spread > MAX_SCALE_SPREAD:
            continue
        score = sum(math.log(max(c[1], 1e-9)) for c in combo)
        if best is None or score > best[0]:
            best = (score, list(combo), spread)
    if best is not None:
        return best[1], best[2]
    combo = [c[0] for c in candidates]
    ratios = [np.linalg.norm(kd) / np.linalg.norm(c[0]) for kd, c in zip(kd_list, combo)]
    return combo, (max(ratios) - min(ratios)) / np.mean(ratios)


def load_groups(capture_dir, manifest):
    """[(angle, k_dmd, phases_deg, dark-subtracted frames)] for each grating angle."""
    raw = os.path.join(capture_dir, "raw")
    dark_path = os.path.join(raw, "dark.tif")
    dark = tif.imread(dark_path).astype(float) if os.path.exists(dark_path) else 0.0
    out = []
    for g in sr.grating_groups(manifest):
        frames = []
        for e in g["entries"]:
            p = os.path.join(raw, sr.capture_name(e))
            if not os.path.exists(p):
                raise RecalibrationError(f"Missing capture {p}. Was the capture stopped early?")
            frames.append(tif.imread(p).astype(float) - dark)
        out.append((g["angle"], np.array(g["entries"][0]["k_dmd_cycles_per_col"], dtype=float),
                    [e["phase_deg"] for e in g["entries"]], frames))
    return out


# ---------------------------------------------------------------------------
# Manifest and reporting helpers
# ---------------------------------------------------------------------------
def set_manifest_calibration(manifest, T):
    """Recompute every grating's camera-side fringe vector for calibration T (in place)."""
    T = np.asarray(T, dtype=float)
    manifest["dmd_to_camera"] = T.round(6).tolist()
    for e in manifest["patterns"]:
        if e["kind"] != "grating":
            continue
        k = sp.dmd_to_camera_k(e["k_dmd_cycles_per_col"], T)
        e["k_cam_cycles_per_px"] = k.round(8).tolist()
        e["period_cam_px"] = round(float(1 / np.linalg.norm(k)), 4)
        e["angle_cam_deg"] = round(math.degrees(math.atan2(k[1], k[0])), 3)
    return manifest


def scale(T):
    """Camera px per DMD column pitch (geometric mean of the two axes)."""
    return math.sqrt(abs(np.linalg.det(np.asarray(T, dtype=float))))


def same_gratings(m1, m2):
    key = lambda m: [(e["index"], e.get("A"), e.get("B"), e.get("N"), e.get("phase_deg"))
                     for e in m["patterns"] if e["kind"] == "grating"]
    return key(m1) == key(m2)


def _write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ---------------------------------------------------------------------------
# Main procedure
# ---------------------------------------------------------------------------
def recalibrate(pattern_dir, capture_dir, dry_run=False, period_range=None, recon_kw=None):
    pattern_manifest_path = os.path.join(pattern_dir, "manifest.json")
    pattern_manifest = sr.load_manifest(pattern_dir)
    cap_manifest_path = os.path.join(capture_dir, "manifest.json")
    original_path = os.path.join(capture_dir, "manifest_original.json")
    if not os.path.exists(original_path):
        shutil.copy(cap_manifest_path, original_path)
    manifest = sr.load_manifest(original_path)
    if not same_gratings(manifest, pattern_manifest):
        raise RecalibrationError(
            "The capture was taken with a different pattern set than the one selected. "
            "Select the pattern set that was flashed when this capture was taken.")
    T_old = np.array(manifest["dmd_to_camera"], dtype=float)

    # --- 1. Find the fringes with a wide search ---------------------------------
    groups = load_groups(capture_dir, manifest)
    if period_range is None:
        p_nom = np.median([1 / np.linalg.norm(sp.dmd_to_camera_k(kd, T_old)) for _, kd, _, _ in groups])
        period_range = (max(3.0, p_nom / 3), min(200.0, p_nom * 3))
    print(f"Searching for fringes with periods {period_range[0]:.1f}-{period_range[1]:.1f} camera px "
          "(old calibration predicts "
          f"{np.median([1 / np.linalg.norm(sp.dmd_to_camera_k(kd, T_old)) for _, kd, _, _ in groups]):.1f} px).")
    kd_list = [kd for _, kd, _, _ in groups]
    candidates = [fringe_candidates(frames, phases, period_range) for _, _, phases, frames in groups]
    if any(not c for c in candidates):
        raise RecalibrationError("No fringe peaks found in the search range. Try --period-range.")
    chosen, spread = pick_consistent(kd_list, candidates)
    kc_list, problems = [], []
    for (angle, _, _, _), (k, strength, contrast), cands in zip(groups, chosen, candidates):
        per = 1 / np.linalg.norm(k)
        note = "" if k is cands[0][0] else "  (not the strongest peak; chosen to agree with the other angles)"
        print(f"  angle {angle:6.1f}: fringe {per:6.2f} px at {math.degrees(math.atan2(k[1], k[0])):7.2f} deg, "
              f"strength {strength:6.0f}, contrast {contrast:.4f}{note}")
        if strength < MIN_PEAK_STRENGTH or contrast < MIN_CONTRAST:
            problems.append(f"angle {angle:g} (strength {strength:.0f}, contrast {contrast:.4f}; "
                            f"needs {MIN_PEAK_STRENGTH:.0f} and {MIN_CONTRAST})")
        kc_list.append(k)
    if problems:
        raise RecalibrationError(
            "Fringes too weak or not found at " + ", ".join(problems) + ". Check that the DMD image is "
            "in focus on the sample (use Measure fringe contrast), that the exposure is not too low, and "
            "that the selected pattern set is the one flashed on the DMD.")
    ratios = [np.linalg.norm(kd) / np.linalg.norm(kc) for kd, kc in zip(kd_list, kc_list)]
    if spread > MAX_SCALE_SPREAD:
        raise RecalibrationError(
            f"The angles disagree on magnification by {spread:.0%} (camera px per DMD column: "
            + ", ".join(f"{x:.2f}" for x in ratios) + "). One fringe was probably misidentified. "
            "Improve focus or exposure and try again, or give --period-range around the true period.")

    T_rough, res = sp.fit_dmd_to_camera(kd_list, kc_list)
    if np.sum(T_rough * T_old) < 0:
        T_rough = -T_rough
    rel_rough = res / np.linalg.norm(kc_list)
    print(f"Rough fit: {scale(T_rough):.3f} camera px per DMD column (was {scale(T_old):.3f}), "
          f"residual {rel_rough:.1%}.")
    if rel_rough > MAX_RESIDUAL:
        raise RecalibrationError(f"Rough fit residual {rel_rough:.1%} is above {MAX_RESIDUAL:.0%}: the "
                                 "fringes found do not match the pattern set's angles. Check that the "
                                 "selected pattern set is the one flashed, and check focus.")

    # --- 2. Reconstruct with the rough calibration, then refine -----------------
    _write_json(cap_manifest_path, set_manifest_calibration(manifest, T_rough))
    print("\nReconstructing with the rough calibration...")
    sr.reconstruct_dir(capture_dir, **(recon_kw or {}))
    print("\nRefining from the reconstruction:")
    T, rel, weak = fc.fit(capture_dir)
    if weak:
        raise RecalibrationError(f"Weak fringes at angle(s) {weak} in the reconstruction. Improve focus "
                                 "or exposure and recalibrate again.")
    if rel > MAX_RESIDUAL:
        raise RecalibrationError(f"Refined fit residual {rel:.1%} is above {MAX_RESIDUAL:.0%}.")
    if np.linalg.norm(T - T_rough) / np.linalg.norm(T_rough) > 0.05:
        raise RecalibrationError("The refined calibration differs from the rough one by more than 5%; "
                                 "the reconstruction may have locked onto the wrong fringes.")
    _write_json(cap_manifest_path, set_manifest_calibration(manifest, T))

    # --- 3. Report --------------------------------------------------------------
    print("\n=== Result")
    print(f"Magnification: {scale(T):.3f} camera px per DMD column (was {scale(T_old):.3f}, "
          f"change x{scale(T) / scale(T_old):.3f}). Fit residual {rel:.1%}"
          + ("  (a little high, but usable)" if rel > 0.02 else "") + ".")
    print("New DMD_TO_CAMERA = [[{:.4f}, {:.4f}], [{:.4f}, {:.4f}]]".format(*T.ravel()))
    print("Fringe periods on the camera with this pattern set:")
    seen = set()
    for e in set_manifest_calibration(json.loads(json.dumps(pattern_manifest)), T)["patterns"]:
        if e["kind"] == "grating" and e["nominal_angle_deg"] not in seen:
            seen.add(e["nominal_angle_deg"])
            print(f"  angle {e['nominal_angle_deg']:6.1f}: {e['period_cam_px']:.2f} px at {e['angle_cam_deg']:.2f} deg")

    if dry_run:
        print("\nDry run: sim_patterns.py and the pattern set were NOT changed.")
        return T

    # --- 4. Apply ----------------------------------------------------------------
    fc.apply_to_source(T, capture_dir, rel, hint=False)
    backup = os.path.join(pattern_dir, f"manifest_before_recal_{datetime.now().strftime('%y-%m-%d_%H-%M-%S')}.json")
    shutil.copy(pattern_manifest_path, backup)
    _write_json(pattern_manifest_path, set_manifest_calibration(pattern_manifest, T))
    print(f"Updated {pattern_manifest_path} (previous copy: {os.path.basename(backup)}).")
    print("The bitmaps are unchanged, so the DMD does not need to be flashed again.")
    print("Other pattern sets in patterns/ still use the old calibration; recalibrate with them "
          "selected, or regenerate them, before using them.")
    print("Recalibration complete.")
    return T


def main():
    p = argparse.ArgumentParser(description="Recalibrate the DMD -> camera mapping in one step.")
    p.add_argument("--patterns", required=True, help="pattern folder flashed on the DMD")
    p.add_argument("--capture-dir", default=None, help="use this capture instead of capturing now")
    p.add_argument("--dry-run", action="store_true", help="report only; change nothing outside the capture folder")
    p.add_argument("--period-range", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                   help="camera-px period range to search (default: 1/3x to 3x the old prediction)")
    p.add_argument("--exposure-us", type=int, default=16667)
    p.add_argument("--led-green", type=int, default=70)
    p.add_argument("--settle-ms", type=int, default=500)
    sr.add_reconstruction_args(p)
    a = p.parse_args()

    import sim_run
    try:
        cap = a.capture_dir
        if cap is None:
            cap = os.path.join(sim_run.CAPTURE_ROOT, "sim_" + datetime.now().strftime("%y-%m-%d_%H-%M-%S"))
            sim_run.acquire(a.patterns, cap, exposure_us=a.exposure_us, settle_ms=a.settle_ms,
                            led_green=a.led_green, dark=True, show=False, preview=True)
            print(f"Saved captures to {os.path.abspath(cap)}\n")
        recalibrate(a.patterns, cap, dry_run=a.dry_run,
                    period_range=tuple(a.period_range) if a.period_range else None,
                    recon_kw=sr.reconstruction_kwargs(a))
    except sim_run.StopRequested:
        print("Stopped by user. Nothing was changed.")
        return 2
    except RecalibrationError as e:
        print(f"\nRECALIBRATION FAILED: {e}\nNothing was changed in sim_patterns.py or the pattern set.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
