"""
Binary SIM illumination patterns for the DLP LightCrafter 4500 (DLP4500 DMD).

Why patterns are drawn this way
-------------------------------
The DLP4500 has a diamond pixel array: 912 columns x 1140 rows. Every odd
row is offset sideways by half a column, and the row pitch (5.40 um) is half
the column pitch (10.8 um) (DLP4500 datasheet DLPS151B: active area
9855 um x 6161.4 um). A 912 x 1140 bitmap is written one pixel per mirror, so
a pattern drawn on a square grid is squashed 2:1 vertically on the DMD. That
is why the rotated gratings from square_grating() came out at ~8.5 camera px
instead of ~16, and at about +/-74 deg instead of +/-60 deg.

This module draws each grating in the DMD's physical coordinates instead:

* Period and angle are set where they matter, at the sample (camera) plane,
  through a measured DMD -> camera calibration (DMD_TO_CAMERA). That matrix
  also absorbs the relay optics' rotation, mirror flip and slight anisotropy.
* Phase steps are exact. Each pattern is a function of one integer per
  mirror, n = (A*i + B*j) mod N, where (i, j) are the mirror's coordinates on
  the diamond lattice and N is divisible by the number of phases. A phase
  step shifts n by exactly N / n_phases, so no bar positions are rounded.
* The duty cycle is exactly 50 % (N is even).
* The wavevector is chosen so that it is the shortest alias on the mirror
  lattice (no folding of the fundamental), and so that folded harmonics
  stay away from low spatial frequencies, where they would show up as
  spurious fringes (moire). Inside 2|k| matters most. Between 2|k| and 3|k|
  matters less, since every binary grating already has its own 3rd harmonic
  at 3|k| with 1/3 of the fundamental's amplitude.

Coordinates
-----------
DMD physical coordinates (x, y) are in units of the column pitch (10.8 um),
x along a row (increasing column), y down the array (increasing row).
Mirror (r, c) sits at x = c + ODD_ROW_SHIFT * (r % 2), y = r / 2.

Camera coordinates are pixels, x = column, y = row (image array order).
Angles of a wavevector k are atan2(ky, kx) in whichever frame is in use;
because y points down in images, positive angles turn clockwise on screen.

Usage
-----
    python python/sim_patterns.py --period 9.4
    python python/sim_patterns.py --period 6 --dmd-units

Writes 912 x 1140 BMPs (angle-major, then phase, then the solid field) and a
manifest.json describing every pattern into patterns/<name>/ at the repo
root.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

DMD_ROWS, DMD_COLS = 1140, 912
COLUMN_PITCH_UM = 9855.0 / 912     # 10.806 um
ROW_PITCH_UM = 6161.4 / 1140       # 5.405 um, half the column pitch

# Which way odd rows (0-based) sit relative to even rows, in column pitches
# (+0.5 = toward higher column numbers). The datasheet only says odd rows
# are offset by half a pixel, not in which direction, so this is UNVERIFIED.
# A wrong value does not move the fringes. It only lowers their contrast,
# by a factor |cos(pi * kx)| (kx in cycles per column pitch): about 0.87
# for a 6-column period along x, and 0.95 or better for 10+ columns.
ODD_ROW_SHIFT = 0.5

# DMD physical coordinates (column pitches) -> camera pixels. Fitted on
# 2026-12-01 with python/fit_calibration.py from captures/sim_26-12-01_17-03-55
# (period_6dmd_3ph set, USAF target; fit residual 2.0 %). It includes a mirror
# flip (det < 0), ~1.5 deg rotation and ~7 % anisotropy from the relay optics.
# Previous fit (2026-11-24, before the optics changed, 1.7x lower magnification):
# [[1.5704, -0.0278], [-0.0405, -1.5314]].
# Re-fit with python/fit_calibration.py after moving or refocusing any optics.
DMD_TO_CAMERA = np.array([[2.6999, -0.0817],
                          [-0.0063, -2.5307]])

# Reciprocal lattice of the mirror lattice (basis e1 = (1, 0), e2 = (1/2, 1/2)
# in column pitches): b1 = (1, -1), b2 = (0, 2).
_RECIP = np.array([m * np.array([1.0, -1.0]) + n * np.array([0.0, 2.0])
                   for m in range(-4, 5) for n in range(-3, 4)])


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def lattice_indices(odd_row_shift: float = ODD_ROW_SHIFT,
                    shape=(DMD_ROWS, DMD_COLS)):
    """
    Integer lattice coordinates (i, j) of every mirror, with
    x = i + j / 2 and y = j / 2 (column pitches), so that any integer
    combination A*i + B*j is linear in physical position.
    """
    r, c = np.mgrid[0:shape[0], 0:shape[1]]
    if odd_row_shift == 0.5:
        i = c - r // 2
    elif odd_row_shift == -0.5:
        i = c - (r + 1) // 2
    else:
        raise ValueError(f"odd_row_shift must be +0.5 or -0.5, got {odd_row_shift}.")
    return i, r


def mirror_positions(odd_row_shift: float = ODD_ROW_SHIFT,
                     shape=(DMD_ROWS, DMD_COLS)):
    """Physical (x, y) of every mirror centre, in column pitches."""
    r, c = np.mgrid[0:shape[0], 0:shape[1]]
    return c + odd_row_shift * (r % 2), r / 2.0


def shortest_alias(k):
    """The shortest frequency equivalent to k on the mirror lattice."""
    cands = np.asarray(k, dtype=float)[None, :] - _RECIP
    return cands[np.argmin(np.einsum("ij,ij->i", cands, cands))]


def dmd_to_camera_k(k_dmd, T=DMD_TO_CAMERA):
    """Wavevector in DMD units (cycles/column pitch) -> camera (cycles/px)."""
    return np.linalg.inv(T).T @ np.asarray(k_dmd, dtype=float)


def camera_to_dmd_k(k_cam, T=DMD_TO_CAMERA):
    """Wavevector in camera units (cycles/px) -> DMD (cycles/column pitch)."""
    return T.T @ np.asarray(k_cam, dtype=float)


def fit_dmd_to_camera(k_dmd_list, k_cam_list):
    """
    Least-squares fit of DMD_TO_CAMERA from pairs of wavevectors: k_dmd from
    a manifest, k_cam measured from the captured fringes. Each measured k_cam
    may carry either sign (a grating's k is only defined up to sign); the
    combination of signs that fits best is used. Needs at least two
    non-parallel gratings, ideally all three angles.
    """
    Kd = np.asarray(k_dmd_list, dtype=float)
    Kc0 = np.asarray(k_cam_list, dtype=float)
    best = None
    for bits in range(2 ** (len(Kd) - 1)):   # first sign fixed: global sign is free
        signs = np.array([1] + [(-1) ** ((bits >> b) & 1) for b in range(len(Kd) - 1)])
        Kc = Kc0 * signs[:, None]
        G, *_ = np.linalg.lstsq(Kd, Kc, rcond=None)   # Kc ~= Kd @ G, G = inv(T)
        res = np.linalg.norm(Kd @ G - Kc)
        if best is None or res < best[0]:
            best = (res, G)
    return np.linalg.inv(best[1]), best[0]


# ---------------------------------------------------------------------------
# Grating design
# ---------------------------------------------------------------------------
def _harmonic_amplitude(s, N):
    """|DFT coefficient s| of a 50 % square wave of N samples, relative to s = 1."""
    return abs(math.sin(math.pi * s / 2) / math.sin(math.pi * s / N)) * math.sin(math.pi / N)


def worst_spurious_harmonic(A, B, N, radius=2.0):
    """
    Strongest odd harmonic that folds (aliases on the mirror lattice) to within
    `radius` * |k| of zero frequency, as (relative amplitude, s, folded k).
    True harmonics s*k that do not fold are not counted: they sit on the line
    of k, where the reconstruction expects them.
    """
    k = np.array([A, 2 * B - A], dtype=float) / N
    s = np.arange(3, N // 2 + 1, 2)
    if s.size == 0:
        return (0.0, None, None)
    sk = s[:, None] * k                                   # (ns, 2)
    cands = sk[:, None, :] - _RECIP[None, :, :]           # (ns, nG, 2)
    d2 = np.einsum("ijk,ijk->ij", cands, cands)
    f = cands[np.arange(len(s)), d2.argmin(1)]            # folded frequencies
    folded = ~np.all(np.isclose(f, sk), axis=1)
    near = np.linalg.norm(f, axis=1) < radius * np.linalg.norm(k)
    amp = np.abs(np.sin(np.pi * s / 2) / np.sin(np.pi * s / N)) * math.sin(math.pi / N)
    amp = np.where(folded & near, amp, 0.0)
    w = int(amp.argmax())
    if amp[w] == 0:
        return (0.0, None, None)
    return (float(amp[w]), int(s[w]), f[w])


def design_grating(k_target, n_phases=3, n_max=600, tol=0.02):
    """
    Pick integers (A, B, N) for a lattice-exact grating close to k_target
    (cycles per column pitch). N is a multiple of lcm(2, n_phases), so both the
    50 % duty cycle and the phase steps are exact.

    Among candidates within `tol` relative error of k_target, the one with the
    weakest folded harmonic inside 2|k| wins, then the weakest inside 3|k|,
    then the smaller N. The achieved k is exact and is recorded, so a small error
    against the target costs nothing in reconstruction. Even 2 % is about 1
    degree in angle.

    Returns a dict with A, B, N, the achieved k, its relative error and the
    worst spurious harmonic.
    """
    kt = np.asarray(k_target, dtype=float)
    ktn = np.linalg.norm(kt)
    if not np.allclose(shortest_alias(kt), kt):
        raise ValueError(
            f"Target |k| = {ktn:.3f} cycles/column pitch is past the mirror lattice's "
            "Nyquist limit in that direction. Use a longer period.")
    step = 2 * n_phases // math.gcd(2, n_phases)
    best = None
    for N in range(step, n_max + 1, step):
        a0, b0 = N * kt[0], N * (kt[0] + kt[1]) / 2
        for A in {math.floor(a0), math.ceil(a0)}:
            for B in {math.floor(b0), math.ceil(b0)}:
                if math.gcd(math.gcd(A, B), N) != 1:
                    continue        # pattern would repeat every N/g and steps would not be exact
                k = np.array([A, 2 * B - A], dtype=float) / N
                err = np.linalg.norm(k - kt) / ktn
                if err > tol or not np.allclose(shortest_alias(k), k):
                    continue
                spur = worst_spurious_harmonic(A, B, N, radius=2.0)
                if best is not None and round(spur[0], 3) > best[0][0]:
                    continue
                spur3 = worst_spurious_harmonic(A, B, N, radius=3.0)
                key = (round(spur[0], 3), round(spur3[0], 3), N, err)
                if best is None or key < best[0]:
                    best = (key, {"A": A, "B": B, "N": N, "k_dmd": k, "error": err,
                                  "spurious": spur, "spurious_3k": spur3})
    if best is None:
        raise RuntimeError(f"No lattice grating within {tol:.1%} of the target; raise tol or n_max.")
    return best[1]


def render(grating, phase_index, n_phases=3, odd_row_shift=ODD_ROW_SHIFT):
    """
    912 x 1140 uint8 bitmap (0 / 255) of one grating at one phase.
    Phase index m advances the fringe phase by exactly 360 * m / n_phases
    degrees along +k.
    """
    A, B, N = grating["A"], grating["B"], grating["N"]
    i, j = lattice_indices(odd_row_shift)
    n = (A * i + B * j + phase_index * (N // n_phases)) % N
    return np.where(n < N // 2, 255, 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Pattern set
# ---------------------------------------------------------------------------
def make_pattern_set(period, angles=(0, 120, 240), n_phases=3, dmd_units=False,
                     T=DMD_TO_CAMERA, odd_row_shift=ODD_ROW_SHIFT,
                     tol=0.02, n_max=600):
    """
    Design one grating per angle.

    period, angles : in camera pixels / camera-frame degrees, or, with
                     dmd_units=True, in column pitches / DMD-frame degrees.
    """
    out = []
    for ang in angles:
        u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))]) / period
        k_target = u if dmd_units else camera_to_dmd_k(u, T)
        g = design_grating(k_target, n_phases=n_phases, n_max=n_max, tol=tol)
        k_cam = dmd_to_camera_k(g["k_dmd"], T)
        g.update({
            "nominal_angle_deg": ang,
            "k_cam": k_cam,
            "period_cam_px": 1 / np.linalg.norm(k_cam),
            "angle_cam_deg": math.degrees(math.atan2(k_cam[1], k_cam[0])),
            "period_dmd_cols": 1 / np.linalg.norm(g["k_dmd"]),
            "angle_dmd_deg": math.degrees(math.atan2(g["k_dmd"][1], g["k_dmd"][0])),
            # Contrast left if ODD_ROW_SHIFT has the wrong sign.
            "contrast_if_row_shift_wrong": abs(math.cos(math.pi * g["k_dmd"][0])),
        })
        out.append(g)
    return out


def make_best_pattern_set(period, angles=(0, 120, 240), step_deg=1.0, **kw):
    """
    make_pattern_set(), but with the whole set rotated by the common offset
    (0 to 60 deg; a set of three gratings 120 deg apart repeats every 60 deg)
    that gives the weakest folded harmonic inside 2|k|, then inside 3|k|,
    then the closest periods across angles, then the smallest rotation. Rotating the whole set has no effect
    on SIM, but some rotations fall on much cleaner lattice gratings.
    Returns (gratings, offset_deg).
    """
    best = None
    for off in np.arange(0.0, 60.0, step_deg):
        try:
            gs = make_pattern_set(period, [a + off for a in angles], **kw)
        except RuntimeError:
            continue
        per = [g["period_cam_px"] for g in gs]
        key = (round(max(g["spurious"][0] for g in gs), 3),
               round(max(g["spurious_3k"][0] for g in gs), 3),
               round((max(per) - min(per)) / np.mean(per), 3),
               min(off, 60 - off))
        if best is None or key < best[0]:
            best = (key, gs, float(off))
    if best is None:
        raise RuntimeError("No usable pattern set found at any rotation.")
    return best[1], best[2]


def write_pattern_set(gratings, out_dir, n_phases=3, solid=True, dark=False,
                      rgb24=False, odd_row_shift=ODD_ROW_SHIFT, T=DMD_TO_CAMERA):
    """Write the BMPs and manifest.json. Returns the manifest dict."""
    os.makedirs(out_dir, exist_ok=True)
    phase_deg = [360 * m / n_phases for m in range(n_phases)]

    def _save(name, img):
        if rgb24:
            img = np.dstack([img] * 3)
        path = os.path.join(out_dir, name)
        if not cv2.imwrite(path, img):
            raise IOError(f"Could not write {path}.")

    entries, idx = [], 0
    for g in gratings:
        for m, ph in enumerate(phase_deg):
            name = f"{idx:02d}_angle{g['nominal_angle_deg']:03.0f}_phase{ph:03.0f}.bmp"
            _save(name, render(g, m, n_phases, odd_row_shift))
            entries.append({
                "index": idx, "file": name, "kind": "grating",
                "nominal_angle_deg": g["nominal_angle_deg"], "phase_deg": ph,
                "A": g["A"], "B": g["B"], "N": g["N"], "phase_step_n": m * (g["N"] // n_phases),
                "k_dmd_cycles_per_col": g["k_dmd"].round(8).tolist(),
                "k_cam_cycles_per_px": g["k_cam"].round(8).tolist(),
                "period_cam_px": round(g["period_cam_px"], 4),
                "angle_cam_deg": round(g["angle_cam_deg"], 3),
                "folded_harmonic_within_2k": round(g["spurious"][0], 4),
                "folded_harmonic_within_3k": round(g["spurious_3k"][0], 4),
                "contrast_if_row_shift_wrong": round(g["contrast_if_row_shift_wrong"], 3),
            })
            idx += 1
    if solid:
        _save(f"{idx:02d}_solid.bmp", np.full((DMD_ROWS, DMD_COLS), 255, np.uint8))
        entries.append({"index": idx, "file": f"{idx:02d}_solid.bmp", "kind": "solid"})
        idx += 1
    if dark:
        _save(f"{idx:02d}_dark.bmp", np.zeros((DMD_ROWS, DMD_COLS), np.uint8))
        entries.append({"index": idx, "file": f"{idx:02d}_dark.bmp", "kind": "dark"})

    manifest = {
        "dmd": {"rows": DMD_ROWS, "cols": DMD_COLS, "column_pitch_um": COLUMN_PITCH_UM,
                "row_pitch_um": ROW_PITCH_UM, "odd_row_shift": odd_row_shift},
        "dmd_to_camera": np.asarray(T).tolist(),
        "n_phases": n_phases,
        "phase_convention": ("Intensity ~ 0.5 + (2/pi) cos(2 pi k.x + phi0 + phase_deg), "
                             "x = mirror position; phase_deg steps are exact."),
        "patterns": entries,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _summary(gratings):
    lines = [f"{'angle':>6} {'period(cam)':>11} {'angle(cam)':>10} {'period(DMD)':>11} "
             f"{'A':>4} {'B':>4} {'N':>4} {'k err':>8} {'moire<2k':>8} {'moire<3k':>8} {'wrong-shift':>11}"]
    for g in gratings:
        lines.append(f"{g['nominal_angle_deg']:6.0f} {g['period_cam_px']:11.3f} "
                     f"{g['angle_cam_deg']:10.2f} {g['period_dmd_cols']:11.3f} "
                     f"{g['A']:4d} {g['B']:4d} {g['N']:4d} {g['error']:8.1e} "
                     f"{g['spurious'][0]:8.3f} {g['spurious_3k'][0]:8.3f} "
                     f"{g['contrast_if_row_shift_wrong']:11.2f}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--period", type=float, required=True,
                   help="fringe period in camera px (or column pitches with --dmd-units)")
    p.add_argument("--angles", type=float, nargs="+", default=[0, 120, 240])
    p.add_argument("--phases", type=int, default=3)
    p.add_argument("--dmd-units", action="store_true",
                   help="period/angles in DMD column pitches and DMD frame, ignoring the camera calibration")
    p.add_argument("--odd-row-shift", type=float, default=ODD_ROW_SHIFT, choices=[0.5, -0.5])
    p.add_argument("--tol", type=float, default=0.02, help="max relative error in k")
    p.add_argument("--fixed-angles", action="store_true",
                   help="use the angles as given instead of rotating the set for cleaner gratings")
    p.add_argument("--dark", action="store_true", help="also write an all-off frame")
    p.add_argument("--no-solid", action="store_true")
    p.add_argument("--rgb24", action="store_true", help="write 24-bit BMPs instead of 8-bit")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    kw = dict(n_phases=a.phases, dmd_units=a.dmd_units, odd_row_shift=a.odd_row_shift, tol=a.tol)
    if a.fixed_angles:
        gratings = make_pattern_set(a.period, a.angles, **kw)
    else:
        gratings, off = make_best_pattern_set(a.period, a.angles, **kw)
        if off:
            print(f"Rotated the set by {off:g} deg for the cleanest lattice gratings "
                  "(use --fixed-angles to keep the given angles).")
    worst = max(g["spurious"][0] for g in gratings)
    if worst > 0.02:
        print(f"WARNING: a folded harmonic reaches {worst:.0%} of the fundamental; expect "
              "faint moire. Periods under ~5 DMD columns cannot avoid this.")
    unit = "dmd" if a.dmd_units else "cam"
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "patterns",
                                f"period_{a.period:g}{unit}_{a.phases}ph")
    write_pattern_set(gratings, out, a.phases, solid=not a.no_solid, dark=a.dark,
                      rgb24=a.rgb24, odd_row_shift=a.odd_row_shift)
    print(_summary(gratings))
    print(f"\nWrote {len(os.listdir(out)) - 1} bitmaps and manifest.json to {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
