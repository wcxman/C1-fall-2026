"""
Re-fit the DMD -> camera calibration (DMD_TO_CAMERA in sim_patterns.py) from
a SIM capture folder that has already been reconstructed.

    python python/fit_calibration.py captures/sim_<timestamp>
    python python/fit_calibration.py captures/sim_<timestamp> --apply

Uses k_dmd from the folder's manifest.json and the fringe vectors fitted to
the data (k_used in reconstruction/reconstruction_params.json). Prints the new
matrix. With --apply it also writes it into sim_patterns.py (after saving a
copy as sim_patterns.py.bak). Afterwards, regenerate the pattern manifests.
"""
import argparse
import json
import os
import re
import shutil
import sys
from datetime import date

import numpy as np

import sim_patterns as sp

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_patterns.py")
BLOCK = re.compile(r"# DMD physical coordinates \(column pitches\) -> camera pixels\..*?"
                   r"DMD_TO_CAMERA = np\.array\(\[\[.*?\]\]\)", re.S)
MAX_APPLY_RESIDUAL = 0.05


def fit(cap):
    """Returns (T, relative residual, list of weak angles)."""
    with open(os.path.join(cap, "manifest.json")) as f:
        manifest = json.load(f)
    params_path = os.path.join(cap, "reconstruction", "reconstruction_params.json")
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"{params_path} not found. Reconstruct this capture first.")
    with open(params_path) as f:
        params = json.load(f)

    k_dmd = {}
    for e in manifest["patterns"]:
        if e["kind"] == "grating":
            k_dmd.setdefault(e["nominal_angle_deg"], e["k_dmd_cycles_per_col"])
    kd, kc, weak = [], [], []
    for a in params["angles"]:
        kd.append(k_dmd[a["nominal_angle_deg"]])
        kc.append(a["k_used"])
        print(f"angle {a['nominal_angle_deg']:6.1f}: modulation {a['plus_modulation']:.2f}, "
              f"overlap corr {a['plus_overlap_correlation']:.2f}")
        if a["plus_modulation"] < 0.05 or a["plus_overlap_correlation"] < 0.2:
            print("  WARNING: weak fringes at this angle; its fitted k may be wrong.")
            weak.append(a["nominal_angle_deg"])

    old = np.array(manifest["dmd_to_camera"])
    T, res = sp.fit_dmd_to_camera(kd, kc)
    if np.sum(T * old) < 0:      # T and -T give the same gratings; keep the old sign
        T = -T
    return T, res / np.linalg.norm(kc), weak


def apply_to_source(T, cap, rel, hint=True):
    with open(SRC, encoding="utf-8") as f:
        src = f.read()
    if not BLOCK.search(src):
        raise RuntimeError("Could not find the DMD_TO_CAMERA block in sim_patterns.py; edit it by hand.")
    prev = np.asarray(sp.DMD_TO_CAMERA).round(4).tolist()
    block = (
        "# DMD physical coordinates (column pitches) -> camera pixels. Fitted on\n"
        f"# {date.today().isoformat()} with python/fit_calibration.py from "
        f"captures/{os.path.basename(os.path.normpath(cap))}\n"
        f"# (fit residual {rel:.1%}). It includes the mirror flip (det < 0), rotation and\n"
        "# anisotropy of the relay optics.\n"
        f"# Previous value: {prev}.\n"
        "# Re-fit with python/fit_calibration.py after moving or refocusing any optics.\n"
        "DMD_TO_CAMERA = np.array([[{:.4f}, {:.4f}],\n"
        "                          [{:.4f}, {:.4f}]])".format(*T.ravel()))
    shutil.copy(SRC, SRC + ".bak")
    with open(SRC, "w", encoding="utf-8") as f:
        f.write(BLOCK.sub(lambda m: block, src, count=1))
    print(f"\nWrote the new DMD_TO_CAMERA into {SRC} (previous file saved as sim_patterns.py.bak).")
    if hint:
        print("Next: regenerate the pattern set(s) so their manifest.json uses it, or use\n"
              "python/recalibrate.py, which does all of this in one step.")


def main():
    p = argparse.ArgumentParser(description="Fit DMD_TO_CAMERA from a reconstructed SIM capture.")
    p.add_argument("capture_dir")
    p.add_argument("--apply", action="store_true", help="write the result into sim_patterns.py")
    a = p.parse_args()

    T, rel, weak = fit(a.capture_dir)
    print(f"\nCurrent DMD_TO_CAMERA in sim_patterns.py:\n{np.asarray(sp.DMD_TO_CAMERA).round(4)}")
    print(f"New DMD_TO_CAMERA (fit residual {rel:.2%}):\n{T.round(4)}")
    if rel > 0.02:
        print("WARNING: residual > 2 %; check the capture before using this.")
    print("\nDMD_TO_CAMERA = np.array([[{:.4f}, {:.4f}],\n"
          "                          [{:.4f}, {:.4f}]])".format(*T.ravel()))

    if a.apply:
        if weak:
            print(f"\nNOT applied: weak fringes at angle(s) {weak}. Fix focus/exposure and capture again.")
            return 1
        if rel > MAX_APPLY_RESIDUAL:
            print(f"\nNOT applied: residual {rel:.1%} is above {MAX_APPLY_RESIDUAL:.0%}.")
            return 1
        apply_to_source(T, a.capture_dir, rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
