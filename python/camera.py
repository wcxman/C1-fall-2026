import os
import numpy as np
from datetime import datetime

import tifffile as tif

from thorlabs_tsi_sdk.tl_camera import TLCamera

def init_camera(camera           : TLCamera,
                exposure_time_us : int  = 14000, 
                timeout_ms       : int  = 1000):
    camera.exposure_time_us = exposure_time_us # Default 14 ms exposure time
    camera.frames_per_trigger_zero_for_unlimited = 0  # start camera in continuous mode
    camera.image_poll_timeout_ms = timeout_ms  # Default 1 second polling timeout
    camera.arm(2)
    camera.issue_software_trigger()


def capture_image(camera     : TLCamera, 
                  shift_left : bool = False) -> np.ndarray:
    frame = camera.get_pending_frame_or_null()
    if frame is not None:
        image_buffer_copy = np.copy(frame.image_buffer)
        numpy_shaped_image = image_buffer_copy.reshape(camera.image_height_pixels, camera.image_width_pixels)
        nd_image_array = np.full((camera.image_height_pixels, camera.image_width_pixels), 0, dtype=np.uint16)
        nd_image_array[:,:] = numpy_shaped_image

        if shift_left: 
            nd_image_array = nd_image_array << 6
            print("Max:", np.max(nd_image_array)) #!TODO: Remove this print statement after we figure out saturating problem

        return nd_image_array
                            

def init_camera_triggered(camera           : TLCamera,
                          exposure_time_us : int = 14000,
                          timeout_ms       : int = 2000):
    """
    Arm the camera for one frame per software trigger. Unlike init_camera's
    continuous mode, a frame from capture_triggered() is always exposed after
    the call, so it can never show the previous DMD pattern.
    """
    camera.exposure_time_us = exposure_time_us
    camera.frames_per_trigger_zero_for_unlimited = 1
    camera.image_poll_timeout_ms = max(timeout_ms, exposure_time_us // 1000 + 500)
    camera.arm(2)


def capture_triggered(camera     : TLCamera,
                      shift_left : bool = False,
                      retries    : int  = 3) -> np.ndarray:
    """Trigger one exposure and return it (camera must be armed with init_camera_triggered)."""
    for _ in range(retries):
        camera.issue_software_trigger()
        frame = camera.get_pending_frame_or_null()
        if frame is not None:
            image = np.copy(frame.image_buffer).reshape(
                camera.image_height_pixels, camera.image_width_pixels).astype(np.uint16)
            return image << 6 if shift_left else image
    raise TimeoutError(f"Camera returned no frame after {retries} triggers.")


def save_image(input : np.ndarray,
               capture_dir) -> str:
    try:
        filename = "capture_" + datetime.now().strftime("%y-%m-%d_%H-%M-%S-%f") + ".tif"
        im_path = os.path.join(capture_dir, filename)
        tif.imwrite(im_path, input, photometric='minisblack')
        return im_path
    except: 
        raise Exception(f"Failed to write to {capture_dir}. Double check that this is a valid filepath?")

def save_stack(input : list[np.ndarray], 
               capture_dir) -> str:
    try:
        filename = "stack_" + datetime.now().strftime("%y-%m-%d_%H-%M-%S-%f") + ".tif"
        im_path = os.path.join(capture_dir, filename)
        tif.imwrite(im_path, input, photometric='minisblack', imagej=True)
        return im_path
    except: 
        raise Exception(f"Failed to write to {capture_dir}. Double check that this is a valid filepath?")