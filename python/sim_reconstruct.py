"""
SIM reconstruction of real captures (3 angles x 3 phases, or any n_phases >= 3).

Generalises the partial reconstruction in reconstruction/test_sim_reconstruction.py
(Eric Hall, after Chen et al.) from one simulated angle to real captures:

1. Separate each angle's phase images into the 0 and +/-1 bands with the
   inverse of the phase matrix (the same M_inverse step as the MATLAB code).
2. Find the exact fringe wavevector. Start from the k in the pattern
   manifest, then refine it on the data, since the DMD -> camera calibration
   drifts whenever the optics move.
3. Shift the +/-1 bands back to the origin. This is done by multiplying by
   exp(-+ i 2 pi k.x) in real space, which is an exact sub-pixel shift, in
   place of imtranslate.
4. Fit each shifted band's complex scale (fringe phase and modulation depth)
   against the 0 band, where the two overlap. This replaces the DC-only phase
   correction in the MATLAB code.
5. Combine all bands with a generalised Wiener filter over a model OTF, then
   apodize. The weights are 1/(number of overlapping bands) in the MATLAB
   code; the Wiener filter does the same job but also accounts for the OTF
   falling off.

Usage (reconstruct a folder written by sim_run.py, no hardware needed):
    python python/sim_reconstruct.py captures/sim_26-12-01_14-00-00
"""
import argparse
import json
import math
import os

import cv2
import numpy as np
import tifffile as tif


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------
def load_manifest(path):
    """Load manifest.json from a pattern folder, a capture folder or the file itself."""
    if os.path.isdir(path):
        path = os.path.join(path, "manifest.json")
    with open(path) as f:
        return json.load(f)


def grating_groups(manifest):
    """
    Group the grating entries of a manifest by angle, in manifest order.
    Returns a list of {"angle", "k_cam", "entries"} dicts.
    """
    groups = {}
    for e in manifest["patterns"]:
        if e["kind"] != "grating":
            continue
        g = groups.setdefault(e["nominal_angle_deg"], {
            "angle": e["nominal_angle_deg"],
            "k_cam": np.array(e["k_cam_cycles_per_px"], dtype=float),
            "entries": []})
        g["entries"].append(e)
    for g in groups.values():
        if len(g["entries"]) < 3:
            raise ValueError(f"Angle {g['angle']} has {len(g['entries'])} phases; SIM needs at least 3.")
    return list(groups.values())


def capture_name(entry):
    """File name a pattern's capture is saved under, e.g. 00_angle059_phase000.tif."""
    return os.path.splitext(entry["file"])[0] + ".tif"


# ---------------------------------------------------------------------------
# Fourier helpers
# ---------------------------------------------------------------------------
def otf_model(r, cutoff):
    """Incoherent OTF of a circular pupil at radial frequency r (same units as cutoff)."""
    q = np.asarray(r, dtype=float) / cutoff
    out = np.zeros(q.shape)
    m = q < 1                      # most of the grid is outside the passband
    qm = q[m]
    out[m] = (2 / np.pi) * (np.arccos(qm) - qm * np.sqrt(1 - qm * qm))
    return out


def edge_taper(shape, fraction=0.06):
    """Separable cosine taper that fades the outer `fraction` of each side to zero."""
    def win(n):
        w = np.ones(n)
        m = max(1, int(round(n * fraction)))
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
        w[:m] = ramp
        w[n - m:] = ramp[::-1]
        return w
    return win(shape[0])[:, None] * win(shape[1])[None, :]


def freq_grid(shape, upsample=1):
    """
    Frequencies (cycles per *camera* pixel) of an unshifted FFT on a grid that
    is `upsample` times finer than the camera.
    """
    h, w = shape
    fy = np.fft.fftfreq(h * upsample, d=1.0 / upsample)[:, None]
    fx = np.fft.fftfreq(w * upsample, d=1.0 / upsample)[None, :]
    return fx, fy


def zero_pad_spectrum(F, upsample):
    """Zero-pad an unshifted spectrum so its inverse FFT is `upsample` x finer."""
    if upsample == 1:
        return F
    h, w = F.shape
    out = np.zeros((h * upsample, w * upsample), dtype=F.dtype)
    Fs = np.fft.fftshift(F)
    top, left = (h * upsample - h) // 2, (w * upsample - w) // 2
    out[top:top + h, left:left + w] = Fs
    # Scale so that real-space intensities are preserved.
    return np.fft.ifftshift(out) * upsample ** 2


def estimate_cutoff(image, noise_ratio=3.0):
    """
    Estimate the OTF cutoff (cycles/px) from a widefield image: the highest
    radial frequency whose power is still noise_ratio x above the noise floor.
    """
    img = image - image.mean()
    P = np.abs(np.fft.fft2(img * edge_taper(img.shape))) ** 2
    fx, fy = freq_grid(img.shape)
    r = np.hypot(fx, fy)
    edges = np.arange(0.0, 0.5 + 1e-9, 0.005)
    idx = np.digitize(r.ravel(), edges) - 1
    prof = np.array([np.median(P.ravel()[idx == i]) if np.any(idx == i) else 0
                     for i in range(len(edges) - 1)])
    centres = edges[:-1] + 0.0025
    noise = np.median(P[(r > 0.45) & (r <= 0.5)])
    above = np.nonzero(prof[centres > 0.01] > noise_ratio * noise)[0]
    if above.size == 0:
        return None
    return float(centres[centres > 0.01][above.max()])


def _parabolic_peak(mag, iy, ix):
    """Sub-pixel location of a peak in a (wrapped) 2-D array by 1-D parabolas."""
    h, w = mag.shape

    def offset(a, b, c):
        a, b, c = np.log(a + 1e-30), np.log(b + 1e-30), np.log(c + 1e-30)
        d = a - 2 * b + c
        return 0.0 if d >= 0 else 0.5 * (a - c) / d
    dx = offset(mag[iy, (ix - 1) % w], mag[iy, ix], mag[iy, (ix + 1) % w])
    dy = offset(mag[(iy - 1) % h, ix], mag[iy, ix], mag[(iy + 1) % h, ix])
    return iy + dy, ix + dx


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------
class _Grid:
    """Frequency and real-space coordinates of one (possibly upsampled) FFT grid."""

    def __init__(self, shape, upsample):
        self.upsample = upsample
        self.fx, self.fy = freq_grid(shape, upsample)
        self.shape = (self.fy.shape[0], self.fx.shape[1])
        self.x = (np.arange(self.shape[1]) / upsample)[None, :]   # camera px
        self.y = (np.arange(self.shape[0]) / upsample)[:, None]

    def otf(self, cutoff, shift=(0.0, 0.0)):
        return otf_model(np.hypot(self.fx + shift[0], self.fy + shift[1]), cutoff)

    def shift_band(self, real_band, k, sign):
        """FFT of real_band * exp(-sign 2 pi i k.x): moves a band at sign*k to the origin."""
        ex = np.exp(-sign * 2j * np.pi * k[0] * self.x)   # separable: two 1-D ramps
        ey = np.exp(-sign * 2j * np.pi * k[1] * self.y)
        return np.fft.fft2(real_band * ey * ex)

    def fit_scale(self, S0, B, k, sign, cutoff):
        """
        Complex a with B ~= a * S0 where the 0 band and the shifted band overlap,
        both weighted by the other's OTF. Returns (a, normalised correlation, OTF of B).
        """
        H0, Hs = self.otf(cutoff), self.otf(cutoff, (sign * k[0], sign * k[1]))
        m = (H0 > 0.05) & (Hs > 0.05)
        A_, B_ = (S0 * Hs)[m], (B * H0)[m]
        aa, bb, ab = np.vdot(A_, A_).real, np.vdot(B_, B_).real, np.vdot(A_, B_)
        a = ab / max(aa, 1e-30)
        corr = abs(ab) / math.sqrt(max(aa * bb, 1e-30))
        return a, corr, Hs


def _half_overlap_imbalance(grid, S0, B, k, cutoff):
    """
    log |a_near / a_far|, where a is the +1 band's scale fitted separately on
    the two halves of the overlap region (nearer the origin / nearer -k). Both
    halves agree only when the model OTF matches the real one. Too small a
    cutoff gives a positive value, too large a negative one.
    """
    H0, Hs = grid.otf(cutoff), grid.otf(cutoff, (k[0], k[1]))
    m = (H0 > 0.05) & (Hs > 0.05)
    along = (grid.fx * k[0] + grid.fy * k[1]) / np.dot(k, k)   # 0 at origin, -1 at -k
    out = []
    for half in (m & (along > -0.5), m & (along < -0.5)):
        A_, B_ = (S0 * Hs)[half], (B * H0)[half]
        out.append(abs(np.vdot(A_, B_)) / max(np.vdot(A_, A_).real, 1e-30))
    return math.log(max(out[0], 1e-30) / max(out[1], 1e-30))


def calibrate_cutoff(grid, bands, lo, hi, iters=12):
    """
    Bisect for the OTF cutoff at which the +1 bands match the 0 bands equally
    well across their whole overlap. bands: list of (S0, shifted +1 band, k).
    Returns None if the imbalance has no sign change between lo and hi.
    """
    def f(c):
        return float(np.median([_half_overlap_imbalance(grid, S0, B, k, c)
                                for S0, B, k in bands]))
    f_lo, f_hi = f(lo), f(hi)
    if not (f_lo > 0 > f_hi):
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _peak_near(F, k, search_px):
    """(value, row, col) of the largest |F| within search_px FFT bins of frequency k."""
    h, w = F.shape
    cy, cx = int(round(k[1] * h)), int(round(k[0] * w))
    rows = np.arange(cy - search_px, cy + search_px + 1) % h
    cols = np.arange(cx - search_px, cx + search_px + 1) % w
    patch = np.abs(F[np.ix_(rows, cols)])
    iy, ix = np.unravel_index(np.argmax(patch), patch.shape)
    return patch[iy, ix], rows[iy], cols[ix]


def _refine_k(grid, S0, Sp, k_nom, cutoff, search_px):
    """Fringe vector from the +1 band: spectral peak, then maximise overlap correlation."""
    h, w = Sp.shape
    _, iy, ix = _peak_near(Sp, k_nom, search_px)
    py, px = _parabolic_peak(np.abs(Sp), iy, ix)
    # Unwrap to the alias nearest the nominal frequency.
    py -= h * round((py - k_nom[1] * h) / h)
    px -= w * round((px - k_nom[0] * w) / w)
    k = np.array([px / w, py / h])

    sp_real = np.fft.ifft2(Sp)

    def score(kk):
        return grid.fit_scale(S0, grid.shift_band(sp_real, kk, +1), kk, +1, cutoff)[1]
    step = 0.25 / np.array([w, h])
    best = score(k)
    while step[0] > 0.02 / w:
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cand = k + np.array(d) * step
            s = score(cand)
            if s > best:
                best, k = s, cand
                break
        else:
            step = step / 2
    return k


WIENER_DEFAULT = {"modulation": 0.01, "equal": 0.1}


def reconstruct(images, manifest, dark=None, cutoff=None, wiener=None,
                upsample="auto", refine_k=True, search_px=4, weighting="equal",
                attenuation=0.0, attenuation_width=0.15, normalize=False,
                widefield_wiener=0.1, log=print):
    """
    images   : dict mapping manifest pattern index -> 2-D camera image
    manifest : pattern manifest (see sim_patterns.py)
    dark     : optional dark frame, subtracted from every image
    cutoff   : OTF cutoff in cycles/camera px; fitted to the data if None
    wiener   : Wiener parameter (larger = smoother, less noise); None = the
               default for the weighting (0.01 modulation, 0.1 equal)
    upsample : 1, 2 or "auto" (2 only if the extended passband passes camera Nyquist)
    weighting: how the side bands are combined.
               "equal" (default, the original method): each band is divided by
               its modulation, then weighted like the 0 band. This strongly
               amplifies weakly modulated angles.
               "modulation" (opt-in "standard" method): generalised Wiener
               filter; each band is weighted by its fitted modulation, so a
               weakly modulated angle adds little noise or artifact.
    attenuation, attenuation_width:
               OTF attenuation (notch), off by default. Each side band is
               suppressed near its own centre, where it only repeats the 0 band
               and carries most of the residual-fringe ("honeycomb") error.
               Strength 0-1 (0 = off), Gaussian width as a fraction of the cutoff.
    normalize: scale the frames of each angle to the same mean brightness
               before separating the bands (off by default).
    widefield_wiener: Wiener parameter for the widefield comparison image only.

    Returns a dict with "sim", "widefield" (both on the output grid),
    "widefield_raw" (camera grid), their spectra, and "params" (what was fitted).
    """
    if weighting not in WIENER_DEFAULT:
        raise ValueError(f"weighting must be one of {list(WIENER_DEFAULT)}, got {weighting!r}.")
    if wiener is None:
        wiener = WIENER_DEFAULT[weighting]
    groups = grating_groups(manifest)
    shape = next(iter(images.values())).shape
    dark = 0.0 if dark is None else dark.astype(np.float64)
    raw = {e["index"]: images[e["index"]].astype(np.float64) - dark
           for g in groups for e in g["entries"]}
    widefield = np.mean(list(raw.values()), axis=0)
    brightness_spread = {}
    if normalize:
        for g in groups:
            means = {e["index"]: raw[e["index"]].mean() for e in g["entries"]}
            target = np.mean(list(means.values()))
            for i, m in means.items():
                raw[i] = raw[i] * (target / m)
            brightness_spread[g["angle"]] = float((max(means.values()) - min(means.values())) / target)

    # Fade every image to the same constant at its edges, so the FFT sees no
    # jump at the wrap-around (which would put a bright cross in the spectrum).
    taper, offset = edge_taper(shape), widefield.mean()

    def tapered_fft(a):
        return np.fft.fft2((a - offset) * taper + offset)

    # --- Pass 1, camera grid: separate bands and fit each fringe vector ------
    k_max_nom = max(np.linalg.norm(g["k_cam"]) for g in groups)
    small = _Grid(shape, 1)
    first_cutoff = cutoff
    if first_cutoff is None:
        est = estimate_cutoff(widefield)
        first_cutoff = float(np.clip(1.5 * k_max_nom if est is None else est, 1.1 * k_max_nom, 0.5))

    seps = []
    for g in groups:
        # Band separation (M_inverse in the MATLAB code).
        phases = np.deg2rad([e["phase_deg"] for e in g["entries"]])
        D = np.stack([tapered_fft(raw[e["index"]]) for e in g["entries"]])
        M = np.stack([np.ones_like(phases), np.exp(1j * phases), np.exp(-1j * phases)], axis=1)
        S0, Sp, Sn = np.tensordot(np.linalg.pinv(M), D, axes=1)

        # The +1 band should peak at +k. If it peaks at -k, the phase steps run
        # the other way on the camera (e.g. a mirror flip the manifest missed).
        k_nom = g["k_cam"]
        flipped = _peak_near(Sp, -k_nom, search_px)[0] > _peak_near(Sp, k_nom, search_px)[0]
        if flipped:
            Sp, Sn = Sn, Sp
        k = _refine_k(small, S0, Sp, k_nom, first_cutoff, search_px) if refine_k else k_nom.copy()
        seps.append({"g": g, "S0": S0, "Sp": Sp, "Sn": Sn, "k": k, "flipped": flipped})
    k_max = max(np.linalg.norm(s["k"]) for s in seps)

    # --- OTF cutoff ----------------------------------------------------------
    if cutoff is None:
        bands = [(s["S0"], small.shift_band(np.fft.ifft2(s["Sp"]), s["k"], +1), s["k"])
                 for s in seps]
        cutoff = calibrate_cutoff(small, bands, 1.02 * k_max, 0.5)
        if cutoff is None:
            cutoff = first_cutoff
            log(f"OTF cutoff: {cutoff:.3f} cycles/px, from the widefield noise floor "
                "(band matching did not converge). Override with --cutoff.")
        else:
            log(f"OTF cutoff: {cutoff:.3f} cycles/px, fitted to the data "
                f"(fringe frequency {k_max:.3f}). Override with --cutoff.")
    if upsample == "auto":
        upsample = 2 if cutoff + k_max > 0.5 else 1
    upsample = int(upsample)
    big = _Grid(shape, upsample)
    H0 = big.otf(cutoff)

    num = np.zeros(big.shape, dtype=np.complex128)
    den = np.zeros(big.shape)
    params = {"cutoff_cycles_per_px": cutoff, "wiener": wiener,
              "upsample": upsample, "dark_subtracted": not np.isscalar(dark),
              "weighting": weighting, "attenuation": attenuation,
              "attenuation_width": attenuation_width, "normalize": normalize,
              "frame_brightness_spread": brightness_spread,
              "widefield_wiener": widefield_wiener, "angles": []}
    sigma = attenuation_width * cutoff
    log(f"Combining bands: {weighting} weighting, Wiener {wiener:g}, "
        + (f"OTF attenuation {attenuation:g} (width {attenuation_width:g} x cutoff)" if attenuation > 0
           else "no OTF attenuation")
        + (", frame brightness equalised (spread " + ", ".join(f"{v:.1%}" for v in brightness_spread.values()) + ")"
           if normalize else ", no brightness equalisation") + ".")

    # --- Pass 2, output grid: shift, scale and accumulate --------------------
    for s in seps:
        g, k, k_nom, flipped = s["g"], s["k"], s["g"]["k_cam"], s["flipped"]
        info = {"nominal_angle_deg": g["angle"], "k_manifest": k_nom.tolist(),
                "k_used": k.tolist(), "period_px": float(1 / np.linalg.norm(k)),
                "angle_deg": float(math.degrees(math.atan2(k[1], k[0]))),
                "phase_direction_flipped": bool(flipped)}

        S0u = zero_pad_spectrum(s["S0"], upsample)
        num += H0 * S0u
        den += H0 ** 2
        for name, band, sign in (("plus", s["Sp"], +1), ("minus", s["Sn"], -1)):
            B = big.shift_band(np.fft.ifft2(zero_pad_spectrum(band, upsample)), k, sign)
            a, corr, Hs = big.fit_scale(S0u, B, k, sign, cutoff)
            if attenuation > 0:
                d2 = (big.fx + sign * k[0]) ** 2 + (big.fy + sign * k[1]) ** 2
                Hs = Hs * (1 - attenuation * np.exp(-d2 / (2 * sigma ** 2)))
            if weighting == "modulation":    # B ~= a * Hs * S: weight by conj(a Hs)
                num += np.conj(a) * Hs * B
                den += (abs(a) * Hs) ** 2
            else:                            # original: rescale to the 0 band, equal weight
                num += Hs * (B / a)
                den += Hs ** 2
            info[f"{name}_modulation"] = float(2 * abs(a))
            info[f"{name}_phase_deg"] = float(np.degrees(np.angle(a)))
            info[f"{name}_overlap_correlation"] = float(corr)
        params["angles"].append(info)
        log(f"angle {g['angle']:6.1f}: period {info['period_px']:.3f} px at "
            f"{info['angle_deg']:7.2f} deg (manifest {1 / np.linalg.norm(k_nom):.3f} px at "
            f"{math.degrees(math.atan2(k_nom[1], k_nom[0])):.2f} deg), "
            f"modulation {info['plus_modulation']:.2f}, "
            f"overlap corr {info['plus_overlap_correlation']:.2f}"
            + (", phase steps reversed" if flipped else ""))
        if info["plus_modulation"] < 0.05 or info["plus_overlap_correlation"] < 0.2:
            log(f"  WARNING: fringes at angle {g['angle']} are weak or k is wrong; this angle "
                + ("adds little resolution" if weighting == "modulation" else "will add mostly noise")
                + ". Check focus, exposure and the pattern set.")

    # --- Combine and apodize ------------------------------------------------
    apod = big.otf(cutoff + k_max)
    S = num / (den + wiener ** 2 * len(groups)) * apod
    sim = np.real(np.fft.ifft2(S))

    # Widefield on the same grid, Wiener-filtered the same way, for comparison.
    WF = zero_pad_spectrum(tapered_fft(widefield), upsample)
    WF = WF * H0 / (H0 ** 2 + widefield_wiener ** 2) * big.otf(cutoff)
    widefield_up = np.real(np.fft.ifft2(WF))

    return {"sim": sim, "widefield": widefield_up, "widefield_raw": widefield,
            "sim_spectrum": S, "widefield_spectrum": WF, "params": params}


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def _to_uint8(a, lo_pct=0.5, hi_pct=99.8):
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    return np.clip((a - lo) / max(hi - lo, 1e-12) * 255, 0, 255).astype(np.uint8)


def _save_spectra(spectra, upsample, path):
    """
    Plot centred log-magnitude spectra side by side, with frequency axes in
    cycles per camera pixel, and save them as one PNG.

    spectra: list of (title, unshifted spectrum) on the same grid, which is
    `upsample` times finer than the camera.
    """
    from matplotlib.figure import Figure  # Agg canvas; no GUI backend needed

    h, w = spectra[0][1].shape
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=1.0 / upsample))
    fy = np.fft.fftshift(np.fft.fftfreq(h, d=1.0 / upsample))
    dfx, dfy = fx[1] - fx[0], fy[1] - fy[0]
    # Row 0 is the most negative fy; keep y increasing downwards to match the image.
    extent = (fx[0] - dfx / 2, fx[-1] + dfx / 2, fy[-1] + dfy / 2, fy[0] - dfy / 2)

    panel_in = min(max(h, w), 900) / 100
    fig = Figure(figsize=(len(spectra) * (panel_in + 1.2), panel_in + 0.9), dpi=100,
                 layout="constrained")
    axes = fig.subplots(1, len(spectra), squeeze=False)[0]
    for ax, (title, S) in zip(axes, spectra):
        mag = np.log1p(np.abs(np.fft.fftshift(S)))
        lo, hi = np.percentile(mag, [1, 99.99])
        im = ax.imshow(mag, cmap="gray", vmin=lo, vmax=hi, extent=extent,
                       interpolation="antialiased")
        ax.set_title(title)
        ax.set_xlabel(r"$f_x$ (cycles / camera px)")
        ax.set_ylabel(r"$f_y$ (cycles / camera px)")
        fig.colorbar(im, ax=ax, shrink=0.8, label="log(1 + |F|)")
    fig.savefig(path)


def save_results(result, out_dir):
    """Write the reconstruction, the widefield comparison and their spectra."""
    os.makedirs(out_dir, exist_ok=True)
    sim, wf = result["sim"], result["widefield"]
    tif.imwrite(os.path.join(out_dir, "reconstruction.tif"), sim.astype(np.float32),
                photometric="minisblack")
    tif.imwrite(os.path.join(out_dir, "widefield.tif"), result["widefield_raw"].astype(np.float32),
                photometric="minisblack")
    cv2.imwrite(os.path.join(out_dir, "reconstruction.png"), _to_uint8(sim))
    cv2.imwrite(os.path.join(out_dir, "widefield.png"), _to_uint8(wf))
    gap = np.full((sim.shape[0], 8), 255, np.uint8)
    cv2.imwrite(os.path.join(out_dir, "comparison_widefield_vs_sim.png"),
                np.hstack([_to_uint8(wf), gap, _to_uint8(sim)]))
    _save_spectra([("Widefield spectrum", result["widefield_spectrum"]),
                   ("SIM spectrum", result["sim_spectrum"])],
                  result["params"]["upsample"],
                  os.path.join(out_dir, "spectra_widefield_vs_sim.png"))
    with open(os.path.join(out_dir, "reconstruction_params.json"), "w") as f:
        json.dump(result["params"], f, indent=2)


def load_capture_dir(capture_dir):
    """Read manifest.json, every grating capture and dark.tif (if present) from a capture folder."""
    manifest = load_manifest(capture_dir)
    raw_dir = os.path.join(capture_dir, "raw")
    images = {}
    for g in grating_groups(manifest):
        for e in g["entries"]:
            images[e["index"]] = tif.imread(os.path.join(raw_dir, capture_name(e)))
    dark_path = os.path.join(raw_dir, "dark.tif")
    dark = tif.imread(dark_path) if os.path.exists(dark_path) else None
    return images, manifest, dark


def reconstruct_dir(capture_dir, out_dir=None, **kw):
    images, manifest, dark = load_capture_dir(capture_dir)
    result = reconstruct(images, manifest, dark=dark, **kw)
    out_dir = out_dir or os.path.join(capture_dir, "reconstruction")
    save_results(result, out_dir)
    print(f"Saved reconstruction to {os.path.abspath(out_dir)}")
    return result


def add_reconstruction_args(p):
    p.add_argument("--cutoff", type=float, default=None,
                   help="OTF cutoff in cycles/camera px (default: estimated from the data)")
    p.add_argument("--wiener", type=float, default=None,
                   help="Wiener parameter; raise it if the result is noisy "
                        "(default 0.1, or 0.01 with --standard / --weighting modulation)")
    p.add_argument("--upsample", default="auto", choices=["auto", "1", "2"])
    p.add_argument("--no-refine-k", action="store_true",
                   help="use the manifest's fringe vectors as-is instead of fitting them")
    p.add_argument("--standard", action="store_true",
                   help="opt-in method against honeycomb artifacts: modulation weighting, "
                        "OTF attenuation 0.99 and brightness equalisation (Wiener 0.01 unless given)")
    p.add_argument("--weighting", choices=["equal", "modulation"], default=None,
                   help="side-band weighting: equal (default, original method) or modulation")
    p.add_argument("--attenuation", type=float, default=None,
                   help="OTF attenuation strength 0-1 (default 0 = off; 0.99 with --standard)")
    p.add_argument("--attenuation-width", type=float, default=0.15,
                   help="OTF attenuation width as a fraction of the cutoff (default 0.15)")
    p.add_argument("--normalize", action="store_true",
                   help="equalise frame brightness within each angle (on with --standard)")


def reconstruction_kwargs(a):
    std = a.standard
    return dict(cutoff=a.cutoff, wiener=a.wiener,
                upsample=a.upsample if a.upsample == "auto" else int(a.upsample),
                refine_k=not a.no_refine_k,
                weighting=a.weighting or ("modulation" if std else "equal"),
                attenuation=a.attenuation if a.attenuation is not None else (0.99 if std else 0.0),
                attenuation_width=a.attenuation_width, normalize=a.normalize or std)


def main():
    p = argparse.ArgumentParser(description="Reconstruct a SIM capture folder written by sim_run.py.")
    p.add_argument("capture_dir")
    p.add_argument("--out", default=None, help="output folder (default <capture_dir>/reconstruction)")
    add_reconstruction_args(p)
    a = p.parse_args()
    reconstruct_dir(a.capture_dir, a.out, **reconstruction_kwargs(a))


if __name__ == "__main__":
    main()
