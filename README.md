# SYSTEM REQUIREMENTS
* 64-bit Windows Installation
* (Python 3.8 to Python 3.14)[https://www.python.org/downloads/] (NOT 3.15!)
* (git)[https://git-scm.com/install/] installed
* Ability to connect two USB-A peripherals to your device

# ONE-TIME SETUP INSTRUCTIONS
1. If you haven't already, open powershell and download this project with `git clone --recurse-submodules https://github.com/wcxman/C1-fall-2026.git` in the folder you would like to download the project to. 
2. Go to https://www.thorlabs.com/software-pages/ThorCam and navigate to the `Programming Interfaces` tab. From there, download the Windows SDK. 
3. After downloading and unzipping `scientific_camera_interfaces-[VERSION_NUMBER]-[DATE]`, navigate to `scientific_camera_interfaces-[VERSION_NUMBER]-[DATE]\Scientific Camera Interfaces\SDK\Python Toolkit`. In this folder there will be a zip file named `thorlabs_tsi_camera_python_sdk_package.zip`. Copy that zip file into this repository. Do not unzip it. The copied zip file's path should be: `C:\\Path\To\C1-fall-2026\thorlabs_tsi_camera_python_sdk_package.zip`. 
4. Copy the DLL files found in `scientific_camera_interfaces-[VERSION_NUMBER]-[DATE]\Scientific Camera Interfaces\SDK\Native Toolkit\dlls\Native_64_lib` into the `dlls` folder in this repository. Do not copy the entire folder, just the `.dll` files that are inside the folder. 
5. In powershell, navigate to this directory with `cd C:\\Path\To\C1-fall-2026`. Next, run `py -[VERSION NUMBER] -m venv .venv`. For example, with python 3.14, `py -3.14 -m venv .venv` This initializes a python virtual environment.
6. Activate the virtual environment by running `.\.venv\Scripts\Activate.ps1` in powershell. After running that command, you will be in the virtual environment. Run `pip install -r requirements.txt` in powershell to install the correct dependency versions in the virtual environment. If this does not work, try `python -m pip install -r requirements.txt`. 

# HOW TO USE
1. Make sure that the above one-time instructions have been completed.
2. In powershell, navigate to this directory with `cd C:\\Path\To\C1-fall-2026` and activate the python virtual environment with `.\.venv\Scripts\Activate.ps1`.
3. Run `python python/capture.py` to capture ten images in series. These images will be saved in `captures/capture_[yr]-[mo]-[day]_[hr]-[min]-[sec]-[usec].tif`. 

## GUI
```
python python/sim_gui.py
```
A simple window for the whole workflow. **Close ThorCam and the TI LightCrafter GUI first**.

| Tab | What it does |
|---|---|
| **End to end** | Capture, reconstruct and (optionally) check the calibration, in one go. |
| **Devices** | Check that the camera and DMD respond; show one flash image; step through the whole set; capture one test frame (prints brightness and saturation); measure fringe contrast for focusing. |
| **Patterns** | Generate a pattern set (BMPs + `manifest.json`) in `patterns/`. |
| **Capture** | Capture the pattern set only, into a new `captures/sim_<timestamp>/` folder. |
| **Reconstruct** | Reconstruct the selected capture folder. No hardware needed. The method is original by default; standard is optional. See [Reconstruction method](#reconstruction-method). |
| **Calibrate** | Recalibrate after the optics change. See [Recalibrating](#recalibrating). |

Each step runs one of the scripts in `python/` in a separate process. **Stop** ends a capture cleanly after the current frame and releases the devices. The log pane is also saved to `captures/gui_log.txt`, warnings are shown in red, and settings are saved in `gui_settings.json`. The preview pane shows the latest test frame, contrast map or reconstruction.

## A typical session
1. **Devices → Check camera and DMD.** Both should report OK, and the DMD should report its input source as flash images.
2. **Devices → Capture one frame** of the solid image (the index after the gratings, e.g. 9). Adjust exposure or LED current until it is bright but not saturated.
3. If you moved or refocused anything: **Devices → Measure fringe contrast** while you focus (see [Focusing](#focusing-the-dmd-image)), then **Calibrate → Recalibrate now**.
4. **End to end → Run.** Check the modulation printed for each angle and the comparison image in the preview pane.

## Pattern sets
Generate a set with the **Patterns** tab or `python python/sim_patterns.py`. The BMPs must then be flashed onto the LightCrafter **in filename order** with the TI LightCrafter 4500 GUI, so that flash image `i` is file `i`. If the TI tool rejects the 8-bit BMPs, generate them as 24-bit.

Prefer sets with the period given in **DMD mirrors** and **fixed angles** (e.g. `--period 6 --dmd-units --fixed-angles --angles 30 150 270`, the gratings of the `period_6dmd_3ph` set). Their bitmaps do not depend on the calibration, so they never need flashing again after the optics change. Sets given in camera pixels are drawn using the current calibration and must be regenerated and flashed again after each recalibration to keep their period.

## Focusing the DMD image
The fringes must be sharp on the sample for SIM to work. **Devices → Measure fringe contrast** (or `python python/hw_tools.py contrast --patterns <set> --repeat`) shows the three phases of one angle and prints the median fringe modulation over the illuminated area. With **Keep measuring until Stop** ticked it repeats every few seconds, so you can adjust focus and watch the number. Higher is better. Compare readings with each other: the absolute value depends on the sample. The preview shows a modulation map (white = high contrast), which also shows whether part of the field is out of focus. If the printed period is far from what the calibration predicts, it says so; recalibrate first.

## Recalibrating
The software needs to know how the DMD maps onto the camera (`DMD_TO_CAMERA` in `python/sim_patterns.py`). **Recalibrate after moving, refocusing or swapping any optics.** 

* GUI: **Calibrate → Recalibrate now (capture, fit, apply)**, with the flashed pattern set selected.
* Command line: `python python/recalibrate.py --patterns patterns/period_6dmd_3ph`

It captures the pattern set, finds each angle's fringes, fits the calibration, refines it from a full reconstruction and checks the result. If every check passes, it writes the new matrix into `sim_patterns.py` (old file kept as `sim_patterns.py.bak`, old value in a comment) and updates the pattern set's `manifest.json` (old copy kept beside it with a date). The bitmaps don't change, so **the DMD does not need to be flashed again**. 

To recalibrate from an existing capture, use **Recalibrate from the selected capture folder** (or add `--capture-dir captures/sim_...`). **Check calibration only** (or `--dry-run`) reports without changing anything.

Error messages if one or more checks fail:

| Message | What to do |
|---|---|
| Fringes too weak or not found at angle ... | Focus the DMD image on the sample (see above), raise the exposure, and check that the selected pattern set is the one flashed. Use a sample with some flat or bright area. |
| The angles disagree on magnification ... | One fringe was misidentified. Improve focus or exposure and try again. If the magnification changed by more than 3x, give `--period-range MIN MAX` (camera px) around the true fringe period. |
| Rough / refined fit residual ... above 5% | The fringes found don't match the pattern set's geometry. Check that the right pattern set is selected. |
| The capture was taken with a different pattern set ... | Select the pattern set that was flashed when the capture was taken. |
| Weak fringes at angle(s) ... in the reconstruction | As for weak fringes above. |

A residual of 2-5% is accepted with a note. Other pattern sets in `patterns/` keep the old calibration until you recalibrate with them selected or regenerate them.

## Capture settings
* **Exposure 16667 us (one DMD video frame) or a multiple of it.** The LightCrafter builds each image over a 16.7 ms frame, so we need the exposure to capture the frame.
* **Lower the LED current rather than the exposure** to avoid saturation (LED 70 at 16.67 ms worked on the USAF target). The camera clips at 1022; saturated lines are marked `SATURATED`.
* **Settle time 500 ms.** The DMD takes 100-200 ms to switch images after a load command.
* **Dark frame.** The dark frame (camera offset and room light, subtracted from every image) is taken with the LightCrafter's LEDs **switched off**. If the dark frame still shows illumination, the capture warns, saves it as `dark_rejected.tif` and does not use it. If a run is killed while the LEDs are off, the next script that connects to the DMD switches them back on. Pattern sets therefore do not need a dark image.

## Capture + SIM reconstruction in one command
```
python python/sim_run.py --patterns patterns/period_6dmd_3ph --exposure-us 16667 --led-green 70 --settle-ms 500
```
`--patterns` must be the pattern folder (made by `python/sim_patterns.py`) whose BMPs are flashed on the LightCrafter, in order, so that flash image `i` is manifest index `i`. The script shows each pattern, takes one software-triggered exposure per pattern (so a frame can never catch the previous pattern), then reconstructs. Everything goes in `captures/sim_[yr]-[mo]-[day]_[hr]-[min]-[sec]/`:
* `raw/`: one `.tif` per pattern, `dark.tif`, and `stack.tif` with all of them
* `reconstruction/`: `reconstruction.tif` (SIM, float32), `widefield.tif`, PNG previews, a widefield-vs-SIM comparison, their spectra, and `reconstruction_params.json` (fitted fringe period/angle, modulation depth and OTF cutoff for each angle)

Check the printed modulation and overlap correlation for each angle. If they are low (the script warns), the fringes were not resolved, and that angle adds little resolution. Useful options: `--exposure-us`, `--led-green`, `--settle-ms`, `--wiener` (raise it if the result is noisy), `--cutoff` (OTF cutoff in cycles/px; by default it is fitted to the data), `--no-reconstruct` (capture only). To re-run only the reconstruction on an existing capture, without hardware: `python python/sim_run.py --from captures/sim_...` 

## Reconstruction method
Each reconstruction uses only the 9 grating frames of one capture (3 angles x 3 phases), minus the dark frame. Nothing is averaged across captures. The fringe vector, phase and modulation of each angle and the OTF cutoff are fitted from that capture's own data. The method and every fitted value are saved in `reconstruction/reconstruction_params.json`, and the log prints a "Combining bands" line saying which method was used.

**Original (default):** each side band is divided by its fitted modulation and weighted equally with the 0 band, with Wiener 0.1.

**Standard (optional):** `--standard`, or Method = "standard (less honeycomb)" in the GUI. It changes three things:
* **Modulation-weighted Wiener filter.** Each angle's side bands are weighted by that angle's fitted fringe modulation (the standard generalised Wiener filter). An angle with weak fringes then contributes little, instead of having its noise and errors amplified. Wiener parameter 0.01 unless given.
* **OTF attenuation** (`--attenuation 0.99`, `--attenuation-width 0.15`). Each side band is suppressed near its own centre, where it only repeats the 0 band and carries most of the residual-fringe error. This is what removes the "honeycomb" artifact.
* **Frame brightness equalisation** (`--normalize`). The three phase frames of each angle are scaled to the same mean brightness before the bands are separated.

The three can also be used separately (`--weighting modulation`, `--attenuation`, `--normalize`).

Measured on the foil capture `captures/sim_26-12-02_17-36-46` (fringe modulation 0.30 / 0.27 / 0.08), 10-90 % rise across the horizontal foil edge:

| | edge 10-90 % | overshoot | honeycomb |
|---|---|---|---|
| widefield | 35.3 px | 0.6 % | none |
| original | 22.8 px | 15.7 % | strong |
| standard | 26.8 px | 0.6 % | almost gone |

Part of the original method's sharper edge is ringing (the 15.7 % overshoot) from over-amplifying the weakest angle. A horizontal edge is sharpened mostly by the angle whose fringes run parallel to it, so edges in different directions gain differently. Improving the weakest angle's fringe contrast sharpens its edges more.

## SIPS (tag-pair orientation)
`python/sips.py` implements Structured-Illumination Point-Separation microscopy (Z. Azizi, PhD thesis, Northeastern 2025, https://doi.org/10.17760/D20776347). It estimates the orientation of two fluorescent tags spaced below the resolution limit, such as the two tags on a collagen monomer. It uses the same raw captures as SIM (`sim_run.py --no-reconstruct` is enough):
```
python python/sips.py captures/sim_...                      # detect spots, analyse each
python python/sips.py captures/sim_... --center 512 300     # one region (col row)
```
For each pattern angle, the three phase frames are combined into one complex image, `C = sum I_n exp(-i phi_n)`, whose phase records where each tag sits along the fringe. The phase is taken in a 16 px region around a spot and Fourier-transformed. The minimum of the Radon transform through the spectrum's centre gives the tag orientation. Results from the three pattern angles are then combined; a pattern whose fringes run parallel to the tag pair cannot see its orientation. Output goes to `captures/sim_.../sips/`: complex magnitude and phase per angle (`.tif`), one figure per spot and angle (in the layout of thesis Fig. 16), and `sips_results.csv` (orientation in degrees, counter-clockwise from horizontal as displayed).

The processing adds three steps the thesis does not have, each of which can be switched off: the phase is re-referenced to the region's mean, low-signal pixels are flattened (`--mask`), and a Hann window is applied before the FFT. `--thesis` uses exactly the thesis processing. In simulation, the additions reduce the error at 100 nm separation from 13-35 deg to 5-18 deg.

**No real data has been analysed yet.** To test without data, `--simulate` generates thesis-style two-tag images. For example, `python python/sips.py --simulate --separation-nm 100 --angle 30 --pattern-angles 0 120 240 --trials 20` prints the error-ellipse statistics of thesis section 6.2. In simulation (NA 0.75, 130 nm pixels, the 9.4 px binary patterns, random orientation), the mean orientation error is:

| photons per image | 50 nm | 100 nm | 200 nm | 300 nm |
|---|---|---|---|---|
| 1,000 | 41 deg | 16 deg | 5 deg | 3 deg |
| 10,000 | 21 deg | 7 deg | 3 deg | 2 deg |
| 300,000 (thesis) | 7 deg | 6 deg | 3 deg | 2 deg |

A random guess averages 45 deg. Below about 100 nm, accuracy depends strongly on the photon count.

## Scripts
| Script | Purpose |
|---|---|
| `sips.py` | SIPS orientation analysis of tag pairs, plus a simulator (see above). |
| `sim_gui.py` | The GUI. |
| `sim_run.py` | Capture a pattern set and reconstruct it. |
| `sim_reconstruct.py` | Reconstruct a capture folder. |
| `sim_patterns.py` | Generate pattern sets; holds the calibration `DMD_TO_CAMERA`. |
| `recalibrate.py` | One-step recalibration (see above). |
| `fit_calibration.py` | Lower-level: fit the calibration from a capture whose fringes the reconstruction already found. |
| `hw_tools.py` | `check`, `show`, `cycle`, `capture` (add `--led-off` for a dark frame) and `contrast` commands for testing the devices. |
| `dmd_led.py` | Switches the LightCrafter's LEDs fully off and back on, for dark frames. |
| `capture.py`, `dmd.py` | Original simple test scripts. |

Note: Because the ThorLabs camera has a 10 bit sensor but most image processing softwares don't accept 10-bit .tif files, we instead cast our 10 bits of data into a 16-bit .tif file. If `shift_left` is passed as true to `capture_image()`, these 10 bits of data will occupy bits 6-15 of a 16-bit pixel value. Otherwise, they will occupy bits 0-9, which results in what appears to be an all-black image. If this image is put into photoshop or another image processing software and auto-contrasted, the expected data will appear.

# CONTRIBUTING
Thank you for contributing to this project! Some guidelines are given below:
* If new python code adds dependencies, reflect this in `requirements.txt`. Run `pip freeze > requirements2.txt` to generate a new requirements text file, then replace everything but the line containing `./thorlabs_tsi_camera_python_sdk_package.zip` with every line in `requirements2.txt` except the line containing that zip file. Afterwards, make sure to delete `requirements2.txt` or whatever intermediate file you use. 
* Any artifacts from code execution, such as captures, cache files, etc. should be added to `.gitignore` so they are not pushed to the repository. This keeps the repository clean!

# Acknowledgements 
- First and foremost, we would like to thank Dr. Charles DiMarzio for overlooking this project and his valuable insight throughout the entire process. 
- Eric Hall for all of his help in the lab and with the reconstruction algorithm.
- Francesco Valla for their dlpc350 library, which we are using under LGPL v3. 