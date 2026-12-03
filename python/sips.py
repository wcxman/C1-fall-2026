"""
SIPS: Structured-Illumination Point-Separation microscopy.

Estimates the orientation of pairs of fluorescent tags (e.g. the two tags on a
collagen monomer) spaced below the resolution limit, following
    Z. Azizi, "Determination of collagen monomer by SIPS (Structured-
    Illumination Point-Separation Microscopy)", PhD thesis, Northeastern
    University, 2025. https://doi.org/10.17760/D20776347

Method (thesis section numbers in brackets)
-------------------------------------------
1. Complex image [3.1, eq. 3-6]. For one pattern angle, the N phase images
   I_n taken at fringe phases phi_n are combined as
       C(x, y) = sum_n I_n(x, y) * exp(-i phi_n).
   For phi_n equally spaced (0/120/240 deg, or 6 phases at 60 deg) the
   uniform part and the -k part cancel, leaving
       C = (N B / 2) * PSF (*) [S(x) exp(i 2 pi k.x)].
   For an isolated point at x_a this is PSF(r - r_a) * exp(i 2 pi k.x_a):
   the phase is constant across the PSF and set by where the point sits in
   the fringe [eq. 8, 6.5].
2. Phase image [4.1]. angle(C) in a region around the object. Where two
   tags overlap, each pixel takes the phase of the dominant (nearest) tag,
   so the phase image splits into two regions whose boundary roughly bisects
   the line joining the tags at right angles.
3. Fourier transform of the phase image [3.1, 5.2]. The sharp boundary
   produces two lobes in the spectrum separated by a dark line.
4. Radon transform of that spectrum [5.1, 5.2]. The slice through the
   centre (x' = 0), R(0, theta), integrates the spectrum along the line
   through its centre perpendicular to theta. Its minimum falls where that
   line lies on the dark line, and that theta is the tag orientation
   [5.2, 6.2, 8.4].
   The thesis also gives a weighted circular mean,
       alpha = 1/2 * arg(sum W(theta) exp(i 2 theta) / sum W)      [eq. 11],
   which this script reports too, with W = max(R0) - R0 (the valley).
5. Separation along the fringe [6.5.1, 8.4]: x = D * dphi / (2 pi), where
   D is the fringe period on the sample and dphi is the phase difference
   between the two regions.
6. Orientation is unobservable when the tags are perpendicular to k
   (no phase difference) [4.3], so every pattern angle is analysed and the
   per-angle results are combined.

Additions that are NOT in the thesis (each can be switched off)
---------------------------------------------------------------
* The phase is measured relative to the region's mean phase before the
  FFT, so a region whose phase sits near +/-pi does not wrap into
  salt-and-pepper noise (--no-rereference).
* Pixels where |C| < 0.2 * max|C| get the mean phase (--mask 0 to
  switch off). On a real camera the spot covers only a few pixels of the
  region, and the phase of the background pixels is pure noise that
  otherwise dominates the spectrum. The thesis simulations used 7.7 nm
  pixels, where the spot fills the frame, so this never came up there.
* The phase region is multiplied by a Hann window before the FFT, so that
  the region's edges do not add a bright cross at 0/90 deg to the spectrum
  that would bias the Radon minimum toward those angles (--no-window).
* The FFT is zero-padded (--pad) only to sample the spectrum more finely
  for the Radon transform. This adds no information.
* The Radon slice integrates over the inscribed circle only, so all angles
  integrate the same line length. MATLAB's radon over the full square
  favours the diagonals.
* The minimum is refined between angle samples by a parabolic fit.
* Combining pattern angles: a circular mean of 2*theta, weighted by each
  angle's valley depth x |phase difference between the two regions|.
* Spot detection, for real images containing many molecules.
* The thesis simulations use sinusoidal illumination. Our DMD patterns are
  binary; the weighted sum cancels their 3rd harmonic, and the 5th and
  higher lie beyond the optical cutoff for the patterns we use.

Coordinates: orientations are in degrees counter-clockwise from +x as the
image is displayed (y up), the convention used in the thesis figures,
range [0, 180).

Usage
-----
    # analyse a capture folder written by sim_run.py
    python python/sips.py captures/sim_26-12-01_14-00-00
    python python/sips.py captures/sim_... --center 512 300 --roi 16

    # no data yet: simulate two tags (thesis-style) and analyse them
    python python/sips.py --simulate --separation-nm 150 --angle 30 --trials 20
"""
import argparse
import csv
import json
import math
import os

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Step 1: complex image
# ---------------------------------------------------------------------------
def complex_image(images, phases_deg):
    """C = sum_n I_n exp(-i phi_n)  [thesis eq. 3]."""
    C = np.zeros(np.shape(images[0]), dtype=np.complex128)
    for img, ph in zip(images, phases_deg):
        C += np.asarray(img, dtype=np.float64) * np.exp(-1j * math.radians(ph))
    return C


# ---------------------------------------------------------------------------
# Steps 2-4: phase image -> spectrum -> Radon -> orientation
# ---------------------------------------------------------------------------
def phase_image(C_roi, rereference=True, mask_frac=0.0):
    """
    Phase of the complex image, optionally relative to the region's mean
    phase, with pixels below mask_frac * max|C| set to the mean phase so
    that background pixels, whose phase is pure noise, stay flat.
    """
    ref = C_roi.sum()
    fill = 0.0
    if rereference and abs(ref) > 0:
        C_roi = C_roi * np.conj(ref) / abs(ref)
    elif abs(ref) > 0:
        fill = float(np.angle(ref))
    P = np.angle(C_roi)
    if mask_frac > 0:
        mag = np.abs(C_roi)
        P = np.where(mag >= mask_frac * mag.max(), P, fill)
    return P


def phase_spectrum(P, window=True, pad=4, log=False):
    """|FFT| of the (mean-removed, optionally windowed) phase image, centred."""
    P = P - P.mean()
    if window:
        P = P * np.outer(np.hanning(P.shape[0]), np.hanning(P.shape[1]))
    n = (P.shape[0] * pad, P.shape[1] * pad)
    F = np.abs(np.fft.fftshift(np.fft.fft2(P, s=n)))
    return np.log1p(F) if log else F


def radon(F, angles_deg, radius=None):
    """
    Radon transform R(s, theta) of F about its centre (MATLAB convention:
    s = x cos(theta) + y sin(theta) with y up; R integrates F along the line
    at offset s perpendicular to theta). Only the inscribed circle of radius
    `radius` is used, so every line through the centre has the same length.
    Returns (R, s) with R of shape (len(s), len(angles)).
    """
    h, w = F.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    radius = int(min(h, w) // 2 - 1) if radius is None else int(radius)
    s = np.arange(-radius, radius + 1, dtype=np.float32)
    S, T = np.meshgrid(s, s, indexing="ij")         # S: offset, T: along the line
    inside = (S ** 2 + T ** 2) <= radius ** 2
    R = np.zeros((len(s), len(angles_deg)))
    src = F.astype(np.float32)
    for j, th in enumerate(np.deg2rad(angles_deg)):
        # Unit vectors in (col, row) coordinates; screen y up means row = -y.
        ux, uy = math.cos(th), -math.sin(th)        # along s (theta direction)
        vx, vy = math.sin(th), math.cos(th)         # along the integration line
        map_x = (cx + S * ux + T * vx).astype(np.float32)
        map_y = (cy + S * uy + T * vy).astype(np.float32)
        samp = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        R[:, j] = np.where(inside, samp, 0).sum(axis=1)
    return R, s


def _parabolic_min(y, i):
    """Sub-sample offset of a minimum at index i of a periodic 1-D array."""
    n = len(y)
    a, b, c = y[(i - 1) % n], y[i], y[(i + 1) % n]
    d = a - 2 * b + c
    return 0.0 if d <= 0 else 0.5 * (a - c) / d


def orientation_from_slice(R0, angles_deg):
    """
    Orientation from the centre slice R(0, theta):
      * argmin (thesis 5.2/6.2/8.4), refined by a parabola,
      * the weighted circular mean of eq. 11 with W = max(R0) - R0,
      * the valley depth (median - min) / median, a confidence measure.
    """
    step = angles_deg[1] - angles_deg[0]
    i = int(np.argmin(R0))
    theta_min = (angles_deg[i] + _parabolic_min(R0, i) * step) % 180
    W = R0.max() - R0
    th2 = np.deg2rad(2 * np.asarray(angles_deg))
    z = np.sum(W * np.exp(1j * th2)) / max(W.sum(), 1e-30)
    theta_mean = (math.degrees(np.angle(z)) / 2) % 180
    med = float(np.median(R0))
    depth = float((med - R0[i]) / med) if med > 0 else 0.0
    return float(theta_min), float(theta_mean), depth


def separation_along_k(C_roi, theta_deg, k_cam, mag_frac=0.3):
    """
    Tag separation from the phase difference between the two regions
    [thesis 6.5.1, 8.4]: the region is split by the line through the
    magnitude-weighted centroid perpendicular to theta, and
    d = dphi / (2 pi k.u) px, u = unit vector along theta.
    Each side's phase still mixes both tags when they overlap, so for
    separations below the PSF width this UNDERESTIMATES d. It is
    meaningless when k is nearly perpendicular to the tags (returns nan).
    """
    h, w = C_roi.shape
    mag = np.abs(C_roi)
    rr, cc = np.mgrid[0:h, 0:w]
    wsum = mag.sum()
    if wsum <= 0:
        return float("nan"), float("nan")
    r0, c0 = (mag * rr).sum() / wsum, (mag * cc).sum() / wsum
    th = math.radians(theta_deg)
    ux, uy = math.cos(th), -math.sin(th)              # (col, row)
    side = (cc - c0) * ux + (rr - r0) * uy
    strong = mag > mag_frac * mag.max()
    za = C_roi[strong & (side > 0)].sum()
    zb = C_roi[strong & (side < 0)].sum()
    dphi = float(np.angle(za * np.conj(zb)))          # wrapped to (-pi, pi]
    ku = k_cam[0] * ux + k_cam[1] * uy                 # cycles/px along u
    if abs(ku) < 0.2 * np.linalg.norm(k_cam):
        return dphi, float("nan")
    return dphi, float(abs(dphi / (2 * math.pi * ku)))


def analyse_roi(C_roi, k_cam=None, angles_deg=None, window=True, pad=4,
                log=False, rereference=True, mask_frac=0.2):
    """Run steps 2-5 on one region of one pattern angle's complex image."""
    if angles_deg is None:
        angles_deg = np.arange(0.0, 180.0, 0.5)
    P = phase_image(C_roi, rereference, mask_frac)
    F = phase_spectrum(P, window=window, pad=pad, log=log)
    R, s = radon(F, angles_deg)
    R0 = R[len(s) // 2]
    theta_min, theta_mean, depth = orientation_from_slice(R0, angles_deg)
    out = {"theta_deg": theta_min, "theta_eq11_deg": theta_mean, "valley_depth": depth,
           "phase": P, "spectrum": F, "radon": R, "radon_offsets": s,
           "radon_angles": np.asarray(angles_deg), "radon_center": R0}
    if k_cam is not None:
        out["dphi_rad"], out["separation_px"] = separation_along_k(C_roi, theta_min, k_cam)
        # How visible this orientation is to this pattern: |cos(theta - angle(k))|.
        k_angle = math.degrees(math.atan2(-k_cam[1], k_cam[0]))   # screen CCW
        out["k_angle_deg"] = k_angle % 180
        out["sensitivity"] = abs(math.cos(math.radians(theta_min - k_angle)))
    return out


def combine_angles(results):
    """
    Circular mean of 2*theta over pattern angles, weighted by valley depth
    x |phase difference between the two regions|. A pattern nearly
    perpendicular to the tags sees almost no phase difference, so it gets
    almost no weight (this weighting beat valley depth alone in simulation).
    """
    w = np.array([max(r["valley_depth"], 0.0) * abs(r.get("dphi_rad", 1.0)) for r in results])
    th = np.deg2rad(2 * np.array([r["theta_deg"] for r in results]))
    if w.sum() <= 0:
        w = np.ones_like(w)
    z = np.sum(w * np.exp(1j * th)) / w.sum()
    return float((math.degrees(np.angle(z)) / 2) % 180), float(abs(z))


# ---------------------------------------------------------------------------
# Spot detection
# ---------------------------------------------------------------------------
def detect_spots(widefield, roi, threshold=6.0, max_spots=50):
    """
    Bright, isolated spots in the widefield image (mean of all frames):
    local maxima above median + threshold * robust sigma, at least roi/2
    apart and a full region away from the border. Returns [(row, col)].
    """
    img = cv2.GaussianBlur(widefield.astype(np.float32), (0, 0), 1.0)
    med = float(np.median(img))
    sigma = 1.4826 * float(np.median(np.abs(img - med)))
    k = max(3, (roi // 2) | 1)
    peaks = (img == cv2.dilate(img, np.ones((k, k), np.uint8))) & (img > med + threshold * sigma)
    h, w = img.shape
    half = roi // 2
    rows, cols = np.nonzero(peaks)
    keep = [(img[r, c], r, c) for r, c in zip(rows, cols)
            if half <= r < h - half and half <= c < w - half]
    keep.sort(reverse=True)
    return [(int(r), int(c)) for _, r, c in keep[:max_spots]]


def crop(a, center, roi):
    r, c = center
    half = roi // 2
    return a[r - half:r - half + roi, c - half:c - half + roi]


# ---------------------------------------------------------------------------
# Simulation (no datasets yet): two tags, thesis-style
# ---------------------------------------------------------------------------
def otf_model(r, cutoff):
    q = np.asarray(r, dtype=float) / cutoff
    out = np.zeros(q.shape)
    m = q < 1
    out[m] = (2 / np.pi) * (np.arccos(q[m]) - q[m] * np.sqrt(1 - q[m] ** 2))
    return out


def illumination(arg, binary=False, k_norm=None, excitation_cutoff=None):
    """
    Fringe intensity at fringe phase `arg` (radians). Sinusoidal: 0.5(1+cos).
    Binary (50 % duty, as our DMD patterns): the square wave's odd harmonics
    up to the excitation optics' cutoff, since harmonics beyond it never
    reach the sample: 0.5 + sum_h (2/(pi h)) (-1)^((h-1)/2) cos(h arg).
    """
    if not binary:
        return 0.5 * (1 + math.cos(arg))
    h_max = 99 if excitation_cutoff is None else int(excitation_cutoff / k_norm)
    v = 0.5
    for h in range(1, max(h_max, 1) + 1, 2):
        v += 2 / (math.pi * h) * (-1) ** ((h - 1) // 2) * math.cos(h * arg)
    return v


def simulate_pair(separation_px, angle_deg, k_cam, phases_deg, cutoff, size=64,
                  photons=3e5, background=0.0, binary=False, brightness_ratio=1.0,
                  rng=None, center_offset=(0.0, 0.0), excitation_cutoff=None):
    """
    Phase images of two point tags (sub-pixel positions, band-limited exactly
    through the OTF) under fringe illumination, with Poisson noise.
    photons: expected total signal photons per image (thesis: 3e5 per image).
    Returns (list of images, tag positions as (col, row)).
    """
    rng = np.random.default_rng() if rng is None else rng
    th = math.radians(angle_deg)
    c0 = (size - 1) / 2 + center_offset[0]
    r0 = (size - 1) / 2 + center_offset[1]
    d = np.array([math.cos(th), -math.sin(th)]) * separation_px / 2   # (col, row)
    tags = [np.array([c0, r0]) + d, np.array([c0, r0]) - d]
    amps = [1.0, brightness_ratio]
    fx = np.fft.fftfreq(size)[None, :]
    fy = np.fft.fftfreq(size)[:, None]
    H = otf_model(np.hypot(fx, fy), cutoff)
    psfs = [np.real(np.fft.ifft2(np.exp(-2j * np.pi * (fx * t[0] + fy * t[1])) * H)) for t in tags]
    # One scale for every phase image: `photons` is the expected total under
    # the mean illumination (0.5). Scaling each image separately would erase
    # the brightness change between phases that SIPS measures.
    scale = photons / max(0.5 * sum(a * p.sum() for a, p in zip(amps, psfs)), 1e-30)
    images = []
    for ph in phases_deg:
        img = np.zeros((size, size))
        for t, a, p in zip(tags, amps, psfs):
            arg = 2 * np.pi * (k_cam[0] * t[0] + k_cam[1] * t[1]) + math.radians(ph)
            ex = illumination(arg, binary, np.linalg.norm(k_cam), excitation_cutoff)
            img += a * ex * p
        img = np.clip(img * scale, 0, None)
        images.append(rng.poisson(img + background).astype(np.float64))
    return images, tags


def error_ellipse(angles_deg):
    """
    Thesis 6.2: plot 2*theta on the unit circle, take the covariance of the
    points, and report sqrt of its eigenvalues and the angular span
    (alpha_min, alpha_max) of the 1-sigma ellipse seen from the origin,
    converted back to orientation degrees.
    """
    t = np.deg2rad(2 * np.asarray(angles_deg))
    X, Y = np.cos(t), np.sin(t)
    x0, y0 = X.mean(), Y.mean()
    M = np.cov(np.vstack([X, Y]), bias=True)
    lam, V = np.linalg.eigh(M)
    lam = np.clip(lam[::-1], 0, None)
    V = V[:, ::-1]
    tt = np.linspace(0, 2 * np.pi, 361)
    ex = x0 + V[0, 0] * np.sqrt(lam[0]) * np.cos(tt) + V[0, 1] * np.sqrt(lam[1]) * np.sin(tt)
    ey = y0 + V[1, 0] * np.sqrt(lam[0]) * np.cos(tt) + V[1, 1] * np.sqrt(lam[1]) * np.sin(tt)
    centre = math.atan2(y0, x0)
    rel = np.angle(np.exp(1j * (np.arctan2(ey, ex) - centre)))
    return {"mean_deg": (math.degrees(centre) / 2) % 180,
            "sqrt_lambda1": float(np.sqrt(lam[0])), "sqrt_lambda2": float(np.sqrt(lam[1])),
            "alpha_min_deg": float((math.degrees(centre + rel.min()) / 2)),
            "alpha_max_deg": float((math.degrees(centre + rel.max()) / 2)),
            "span_deg": float(math.degrees(rel.max() - rel.min()) / 2)}


# ---------------------------------------------------------------------------
# Figures and I/O
# ---------------------------------------------------------------------------
def save_figure(path, C_roi, res, title=""):
    """Thesis Fig. 16 layout for one region and one pattern angle."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(16, 3.6), layout="constrained")
    ax = fig.subplots(1, 5)
    ax[0].imshow(np.abs(C_roi), cmap="gray"); ax[0].set_title("|C| (magnitude)")
    pm = max(float(np.abs(res["phase"]).max()), 1e-6)   # phase steps are often << pi
    ax[1].imshow(res["phase"], cmap="RdBu_r", vmin=-pm, vmax=pm)
    ax[1].set_title(f"phase of C (+/-{pm:.2f} rad)")
    ax[2].imshow(np.log1p(res["spectrum"]), cmap="gray"); ax[2].set_title("FFT of phase (log)")
    ang, s = res["radon_angles"], res["radon_offsets"]
    ax[3].imshow(res["radon"], aspect="auto", cmap="viridis",
                 extent=(ang[0], ang[-1], s[-1], s[0]))
    ax[3].set_title("Radon of FFT"); ax[3].set_xlabel("theta (deg)"); ax[3].set_ylabel("x'")
    ax[4].plot(ang, res["radon_center"]); ax[4].axvline(res["theta_deg"], color="r", ls="--")
    ax[4].set_title(f"R(x'=0): min at {res['theta_deg']:.1f} deg"); ax[4].set_xlabel("theta (deg)")
    for a in ax[:3]:
        a.set_xticks([]); a.set_yticks([])
    if title:
        fig.suptitle(title)
    fig.savefig(path, dpi=90)


def grating_groups(manifest):
    groups = {}
    for e in manifest["patterns"]:
        if e["kind"] == "grating":
            groups.setdefault(e["nominal_angle_deg"], []).append(e)
    return groups


def analyse_capture(capture_dir, out_dir=None, centers=None, roi=32, threshold=6.0,
                    max_spots=50, figures=20, **kw):
    import tifffile as tif
    with open(os.path.join(capture_dir, "manifest.json")) as f:
        manifest = json.load(f)
    raw_dir = os.path.join(capture_dir, "raw")
    out_dir = out_dir or os.path.join(capture_dir, "sips")
    os.makedirs(out_dir, exist_ok=True)

    groups = grating_groups(manifest)
    complex_images, frames = {}, []
    for ang, entries in groups.items():
        imgs = [tif.imread(os.path.join(raw_dir, os.path.splitext(e["file"])[0] + ".tif")).astype(np.float64)
                for e in entries]
        frames += imgs
        C = complex_image(imgs, [e["phase_deg"] for e in entries])
        complex_images[ang] = (C, np.array(entries[0]["k_cam_cycles_per_px"]))
        tif.imwrite(os.path.join(out_dir, f"complex_angle{ang:03.0f}_magnitude.tif"),
                    np.abs(C).astype(np.float32))
        tif.imwrite(os.path.join(out_dir, f"complex_angle{ang:03.0f}_phase.tif"),
                    np.angle(C).astype(np.float32))
    widefield = np.mean(frames, axis=0)

    if centers is None:
        centers = detect_spots(widefield, roi, threshold, max_spots)
        print(f"Detected {len(centers)} spots (threshold {threshold} sigma, roi {roi} px).")
    rows = []
    for n, (r, c) in enumerate(centers):
        per_angle = []
        for ang, (C, k) in complex_images.items():
            C_roi = crop(C, (r, c), roi)
            if C_roi.shape != (roi, roi):
                continue
            res = analyse_roi(C_roi, k_cam=k, **kw)
            res["pattern_angle"] = ang
            per_angle.append(res)
            if n < figures:
                save_figure(os.path.join(out_dir, f"spot{n:03d}_angle{ang:03.0f}.png"), C_roi, res,
                            f"spot {n} at (row {r}, col {c}), pattern {ang:g} deg")
        if not per_angle:
            continue
        theta, coherence = combine_angles(per_angle)
        row = {"spot": n, "row": r, "col": c, "orientation_deg": round(theta, 2),
               "angle_agreement": round(coherence, 3)}
        for res in per_angle:
            a = f"{res['pattern_angle']:g}"
            row[f"theta_{a}"] = round(res["theta_deg"], 2)
            row[f"theta_eq11_{a}"] = round(res["theta_eq11_deg"], 2)
            row[f"valley_{a}"] = round(res["valley_depth"], 4)
            row[f"sensitivity_{a}"] = round(res["sensitivity"], 3)
            row[f"separation_px_{a}"] = round(res["separation_px"], 3)
        rows.append(row)
        print(f"spot {n:3d} (row {r:4d}, col {c:4d}): orientation {theta:6.1f} deg, "
              f"agreement across pattern angles {coherence:.2f}")
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with open(os.path.join(out_dir, "sips_results.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
    print(f"Saved SIPS results to {os.path.abspath(out_dir)}")
    return rows


def run_simulation(a, analysis_kw):
    """Thesis-style simulation: two tags, known orientation, repeated trials."""
    rng = np.random.default_rng(a.seed)
    px_nm = a.pixel_nm
    sep_px = a.separation_nm / px_nm
    cutoff = 2 * a.na / a.wavelength_nm * px_nm          # incoherent cutoff, cycles/px
    period_px = a.pattern_period_nm / px_nm
    phases = list(np.arange(a.phases) * 360.0 / a.phases)
    pattern_angles = a.pattern_angles
    print(f"Simulating: separation {a.separation_nm:g} nm ({sep_px:.2f} px), tags at {a.angle:g} deg, "
          f"pixel {px_nm:g} nm, NA {a.na:g}, emission {a.wavelength_nm:g} nm "
          f"(cutoff {cutoff:.3f} cycles/px, resolution ~{0.61 * a.wavelength_nm / a.na:.0f} nm), "
          f"pattern period {a.pattern_period_nm:g} nm at {pattern_angles} deg, {a.phases} phases, "
          f"{a.photons:g} photons/image, {a.trials} trials.")
    if cutoff > 0.5:
        print("WARNING: the optical cutoff is above the camera Nyquist (0.5 cycles/px); images are aliased.")
    est = {pa: [] for pa in pattern_angles}
    combined, last = [], None
    for t in range(a.trials):
        per_angle = []
        for pa in pattern_angles:
            th = math.radians(pa)
            k = np.array([math.cos(th), -math.sin(th)]) / period_px   # (col,row), screen CCW angle pa
            imgs, _ = simulate_pair(sep_px, a.angle, k, phases, cutoff, size=a.roi,
                                    photons=a.photons, background=a.background,
                                    binary=a.binary, brightness_ratio=a.brightness_ratio,
                                    rng=rng, center_offset=tuple(rng.uniform(-0.5, 0.5, 2)))
            C = complex_image(imgs, phases)
            res = analyse_roi(C, k_cam=k, **analysis_kw)
            res["pattern_angle"] = pa
            est[pa].append(res["theta_deg"])
            per_angle.append(res)
            last = (C, res, pa)
        combined.append(combine_angles(per_angle)[0])

    def err(x):
        return float(abs((np.asarray(x) - a.angle + 90) % 180 - 90).mean())
    summary = {"true_angle_deg": a.angle, "separation_nm": a.separation_nm, "per_pattern_angle": {}}
    for pa in pattern_angles:
        e = error_ellipse(est[pa])
        e["mean_abs_error_deg"] = err(est[pa])
        summary["per_pattern_angle"][str(pa)] = e
        print(f"  pattern {pa:6.1f} deg: mean {e['mean_deg']:6.1f} deg, mean |error| "
              f"{e['mean_abs_error_deg']:5.1f} deg, sqrt(lambda1) {e['sqrt_lambda1']:.3f}, "
              f"span {e['span_deg']:.1f} deg")
    if len(pattern_angles) > 1:
        e = error_ellipse(combined)
        e["mean_abs_error_deg"] = err(combined)
        summary["combined"] = e
        print(f"  combined         : mean {e['mean_deg']:6.1f} deg, mean |error| "
              f"{e['mean_abs_error_deg']:5.1f} deg, sqrt(lambda1) {e['sqrt_lambda1']:.3f}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        C, res, pa = last
        save_figure(os.path.join(a.out, "simulation_last_trial.png"), C, res,
                    f"simulated pair: {a.separation_nm:g} nm at {a.angle:g} deg, pattern {pa:g} deg")
        with open(os.path.join(a.out, "simulation_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved simulation figure and summary to {os.path.abspath(a.out)}")
    return summary


def main():
    p = argparse.ArgumentParser(description="SIPS orientation analysis (Azizi 2025).")
    p.add_argument("capture_dir", nargs="?", help="capture folder from sim_run.py")
    p.add_argument("--out", default=None)
    p.add_argument("--roi", type=int, default=16, help="region size in camera px (default 16)")
    p.add_argument("--center", type=int, nargs=2, action="append", metavar=("COL", "ROW"),
                   help="analyse a region centred here (repeatable); default: detect spots")
    p.add_argument("--threshold", type=float, default=6.0, help="spot detection threshold in sigma")
    p.add_argument("--max-spots", type=int, default=50)
    p.add_argument("--figures", type=int, default=20, help="save figures for the first N spots")
    p.add_argument("--pad", type=int, default=4, help="FFT zero-padding factor (default 4)")
    p.add_argument("--log-spectrum", action="store_true", help="Radon of log(1+|FFT|) instead of |FFT|")
    p.add_argument("--no-window", action="store_true", help="no Hann window before the FFT (as in the thesis)")
    p.add_argument("--no-rereference", action="store_true", help="use the raw phase (as in the thesis)")
    p.add_argument("--mask", type=float, default=0.2,
                   help="flatten the phase where |C| < MASK * max|C| (default 0.2; 0 = off, as in the thesis)")
    p.add_argument("--thesis", action="store_true",
                   help="exactly the thesis processing: no window, raw phase, no mask")
    s = p.add_argument_group("simulation (no data needed)")
    s.add_argument("--simulate", action="store_true")
    s.add_argument("--separation-nm", type=float, default=150.0)
    s.add_argument("--angle", type=float, default=30.0, help="true tag orientation (deg)")
    s.add_argument("--pixel-nm", type=float, default=130.0, help="camera pixel on the sample (thesis: 5.2 um / 40x)")
    s.add_argument("--na", type=float, default=0.75)
    s.add_argument("--wavelength-nm", type=float, default=565.0, help="emission wavelength")
    s.add_argument("--pattern-period-nm", type=float, default=1724.0, help="fringe period on the sample (thesis: 0.58 cycles/um)")
    s.add_argument("--pattern-angles", type=float, nargs="+", default=[0.0], help="fringe k directions (deg)")
    s.add_argument("--phases", type=int, default=3, help="3 or 6 equally spaced phases")
    s.add_argument("--photons", type=float, default=3e5, help="signal photons per image")
    s.add_argument("--background", type=float, default=0.0, help="background photons per pixel")
    s.add_argument("--brightness-ratio", type=float, default=1.0, help="tag 2 / tag 1 brightness")
    s.add_argument("--binary", action="store_true", help="binary instead of sinusoidal fringes")
    s.add_argument("--trials", type=int, default=8, help="noise realisations (thesis: 8)")
    s.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    kw = dict(window=not a.no_window, pad=a.pad, log=a.log_spectrum,
              rereference=not a.no_rereference, mask_frac=a.mask)
    if a.thesis:
        kw.update(window=False, rereference=False, mask_frac=0.0)
    if a.simulate:
        run_simulation(a, kw)
    elif a.capture_dir:
        centers = [(row, col) for col, row in a.center] if a.center else None
        analyse_capture(a.capture_dir, a.out, centers, a.roi, a.threshold, a.max_spots,
                        a.figures, **kw)
    else:
        p.error("give a capture folder, or --simulate")


if __name__ == "__main__":
    main()
