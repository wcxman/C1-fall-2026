"""
Python port of cos_grating.m

Generates a rotated cosine grating, center-cropped to a requested size.
"""
import math

import cv2
import numpy as np
import itertools


def _imrotate_nearest_loose(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Equivalent of MATLAB's imrotate(image, angle) with its defaults:
    nearest-neighbour interpolation, 'loose' bounding box (output grows to
    hold the whole rotated image), zero fill. Positive angle = counterclockwise.
    """
    # MATLAB special-cases multiples of 90 degrees with rot90 (exact, no
    # interpolation). np.rot90 is also counterclockwise for positive k.
    if angle % 90 == 0:
        return np.rot90(image, k=int(angle // 90) % 4).copy()

    h, w = image.shape[:2]
    theta = math.radians(angle)
    cos_t, sin_t = abs(math.cos(theta)), abs(math.sin(theta))

    # Size of the 'loose' bounding box (small tolerance guards against
    # floating-point error pushing ceil() up by one pixel).
    new_w = int(math.ceil(w * cos_t + h * sin_t - 1e-9))
    new_h = int(math.ceil(w * sin_t + h * cos_t - 1e-9))

    # Rotate about the image centre, then shift so the result is centred in
    # the enlarged output canvas.
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rot_mat[0, 2] += (new_w - 1) / 2.0 - center[0]
    rot_mat[1, 2] += (new_h - 1) / 2.0 - center[1]

    return cv2.warpAffine(image, rot_mat, (new_w, new_h),
                          flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def _center_crop(image: np.ndarray, output_size) -> np.ndarray:
    """
    Equivalent of imcrop(image, centerCropWindow2d(size(image), output_size)).
    output_size is (rows, cols), the same order as numpy's .shape.
    """
    out_h, out_w = int(output_size[0]), int(output_size[1])
    in_h, in_w = image.shape[:2]
    if out_h > in_h or out_w > in_w:
        raise ValueError(f"Crop size {(out_h, out_w)} is larger than image size {(in_h, in_w)}.")

    top = (in_h - out_h) // 2
    left = (in_w - out_w) // 2
    return image[top:top + out_h, left:left + out_w]


def cos_grating(angle: float,
                output_size,
                grating_wavelength: float,
                phase_shift: float) -> np.ndarray:
    """
    Parameters
    ----------
    angle              : grating rotation in degrees (counterclockwise)
    output_size        : (rows, cols) of the returned image, e.g. image.shape
    grating_wavelength : period of the grating in pixels
    phase_shift        : phase offset of the grating in radians

    Returns
    -------
    float64 array of shape output_size with values in [0, 1]
    """
    n = 5000

    # MATLAB's index = 1:5000 is 1-based; keep it 1-based so the grating
    # phase at every pixel matches the MATLAB output exactly.
    index = np.arange(1, n + 1)
    i_cos = 0.5 + 0.5 * np.cos((2 * np.pi * index) / grating_wavelength + phase_shift)

    # Every row is the same 1-D cosine profile (replaces the MATLAB for-loop).
    i_full = np.tile(i_cos, (n, 1))

    i_rotated = _imrotate_nearest_loose(i_full, angle)
    return _center_crop(i_rotated, output_size)


def square_grating(angle: float,
                   output_size,
                   grating_wavelength: float,
                   phase_shift: float,
                   duty_cycle: float = 0.5) -> np.ndarray:
    """
    Binary (square-wave) counterpart of cos_grating, with the same
    conventions: same 1-based index, rotation, cropping, and phase
    reference. Each "on" bar is centred on a peak of the equivalent
    cos_grating, so phase_shift moves the bars exactly as it moves the
    cosine.

    Parameters
    ----------
    angle              : grating rotation in degrees (counterclockwise)
    output_size        : (rows, cols) of the returned image, e.g. image.shape
    grating_wavelength : period of the grating in pixels
    phase_shift        : phase offset of the grating in radians
    duty_cycle         : fraction of each period that is on (default 0.5)

    Returns
    -------
    float64 array of shape output_size with values in {0, 1}

    Notes
    -----
    Bars can only fall on whole pixels. For an exact duty cycle and exact
    phase steps, grating_wavelength * duty_cycle and
    grating_wavelength * (phase step / 2*pi) should be whole numbers, e.g.
    wavelength 6 with 120 degree steps gives 3 on / 3 off, shifted 2 px.
    """
    if not 0 < duty_cycle < 1:
        raise ValueError(f"duty_cycle must be between 0 and 1, got {duty_cycle}.")

    n = 5000

    # Same 1-based index as cos_grating so both gratings share a phase reference.
    index = np.arange(1, n + 1)

    # Position within each period, in cycles: 0 at a cosine peak.
    # Shifting by duty_cycle / 2 centres the on-region on that peak.
    # Rounding guards against floating-point error flipping pixels that sit
    # exactly on a bar edge (e.g. 1/3 is not exact in binary).
    cycles = np.round(index / grating_wavelength
                      + phase_shift / (2 * np.pi)
                      + duty_cycle / 2, 9)
    frac = cycles - np.floor(cycles)
    i_square = (frac < duty_cycle).astype(np.float64)

    # Every row is the same 1-D profile.
    i_full = np.tile(i_square, (n, 1))

    i_rotated = _imrotate_nearest_loose(i_full, angle)
    return _center_crop(i_rotated, output_size)


# Only when run directly: importing cos_grating (e.g. from
# test_sim_reconstruction.py) used to write these BMPs into the current folder.
# NOTE: these are drawn on a square grid, so on the DLP4500's diamond array the
# 120/240 deg gratings come out squashed 2:1 vertically. Use
# python/sim_patterns.py to generate patterns for the DMD.
if __name__ == "__main__":
    for phase, angle in itertools.product((0, 120, 240), repeat=2):
        im = square_grating(angle=angle, output_size=(1140, 912),
                            grating_wavelength=10,
                            phase_shift=np.deg2rad(phase)) * 255
        cv2.imwrite(f"phase_{phase}_angle_{angle}_square.bmp",
                    np.round(im).astype(np.uint8))