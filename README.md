# Automatic Document Scanner Using Classical Computer Vision

A university-course MVP: photograph -> manual Gaussian/Sobel -> OpenCV Canny ->
ranked quadrilateral -> projective rectification. Local Python with a headless
CLI and an optional small desktop viewer; no learning, pretrained models, OCR,
or cloud APIs.

**Current evidence is synthetic only.** A deterministic, explicitly labeled
synthetic scene and its actual scanner outputs are included. No real-document
photographs were available or evaluated. This is a working partial implementation,
not a claim of general real-world robustness.

## Quick start: Windows PowerShell

The workspace already contains an installed `.venv`. To run it without activation:

```powershell
Set-Location 'C:\CV Project'
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe samples\generate_synthetic.py
& .\.venv\Scripts\python.exe main.py --input samples\synthetic_document.jpg --output outputs\scan.jpg --debug
```

For a **fresh checkout**, create an isolated environment with Python 3.11 or newer:

```powershell
Set-Location 'C:\CV Project'
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe samples\generate_synthetic.py
& .\.venv\Scripts\python.exe main.py --input samples\synthetic_document.jpg --output outputs\scan.jpg --debug
```

If 3.11 is not installed, substitute an installed Python 3.11+ version in the
environment-creation command. Do not recreate an environment currently in use.
No execution-policy change or PowerShell activation is needed.

To use the requested `python main.py ...` form, optionally activate first:

```powershell
.\.venv\Scripts\Activate.ps1
# First place your own real photograph at samples\document.jpg.
python main.py --input samples\document.jpg --output outputs\real_scan.jpg --debug
```

Activation may be blocked by local policy; use the explicit interpreter form
above instead. The repository does **not** supply a real `document.jpg`.

### VS Code

1. Open this folder in VS Code and install the Microsoft Python extension if needed.
2. Run **Python: Select Interpreter** and choose `.venv\Scripts\python.exe`.
3. Use **Terminal: New Terminal** and run the explicit interpreter commands above.
4. Open `outputs\scan_intermediates\contact_sheet.png` for the whole pipeline;
   open `PRESENTATION_NOTES.md` for the five-minute presentation.
5. To debug, set a breakpoint in `find_document` or `rectify_document`, select
   **Python Debugger: Debug Python File**, and supply the same CLI arguments.

## Optional desktop interface

```powershell
& .\.venv\Scripts\python.exe gui.py
# Or start with the included synthetic image already selected:
& .\.venv\Scripts\python.exe gui.py --input samples\synthetic_document.jpg
```

Click **Choose image...**, then **Scan**. The window shows the original and
corrected images side by side, plus an intermediate preview. The dropdown
selects grayscale, manual Gaussian blur, manual Sobel magnitude, Canny edges,
or the detected boundary. Resizing fits previews without stretching them.

The interface uses standard-library Tkinter and Pillow (already a Matplotlib
dependency, now explicitly declared). Standard Windows Python installations
include Tkinter; if yours omits it, modify that Python installation to include
Tcl/Tk. Do not replace headless OpenCV: the interface does not use OpenCV windows.

Scanning runs the unchanged CLI in a child process so the window stays
responsive. Each scan saves a new persistent folder under `outputs\gui\` and
displays its path. No previous corrected image is shown after a failed scan.
On failure, completed intermediate stages remain selectable (for example,
grayscale, blur, Sobel, and Canny when no boundary is found). Unproduced stages
are excluded from the dropdown, and the corrected preview stays empty. The
dialog/status show the failure reason and saved-stage directory rather than
the entire subprocess log; full diagnostic logs are printed in the terminal.
Automatic detection and its thresholds are unchanged.
Wait for processing to finish
before closing the window. The desktop preview adds no detection algorithms
and does not change the synthetic-only validation caveat.

Desktop validation: four Tkinter tests exercise a real synthetic scanner
subprocess, every intermediate selection, clearing stale previews, invalid
input, and failed detection with inspectable partial stages and concise errors,
including failure after a previous successful boundary preview.
These plus the five pipeline regression tests
passed on the existing Windows environment. The dialogs are mocked in tests;
the native file picker and visual layout still need a manual check on your
display. GUI tests require Tk and a desktop session. On a headless machine,
run only the CLI tests:

```powershell
& .\.venv\Scripts\python.exe -m unittest tests.test_preprocessing_edges tests.test_geometry tests.test_pipeline -v
```

## CLI and saved results

```powershell
& .\.venv\Scripts\python.exe main.py --help
& .\.venv\Scripts\python.exe main.py --input samples\synthetic_document.jpg --output outputs\scan.jpg --max-size 1000 --debug
```

`--input` and `--output` are required. `--max-size` defaults to 1000 (minimum 64)
and never upscales the processing image. `--debug` adds a Matplotlib contact
sheet and verbose logging; **all seven individual images save without it**.
Parent output directories are created automatically.

For `--output outputs\scan.jpg`:

| File in `outputs\scan_intermediates\` | Resolution/content |
|---|---|
| `01_original.png` | Decoded original, lossless PNG copy |
| `02_grayscale.png` | Processing-size grayscale |
| `03_blurred.png` | Processing-size Gaussian result, rounded/clipped for display |
| `04_sobel_magnitude.png` | Processing-size magnitude, normalized to 0..255 for display only |
| `05_canny_edges.png` | Processing-size binary edge map |
| `06_detected_quadrilateral.png` | Original-resolution boundary, labeled TL/TR/BR/BL |
| `07_corrected_document.png` | Original-image perspective warp, lossless PNG |
| `report.json` | Sizes, scales, corners, candidate statistics, H, parameters, versions, Sobel errors |
| `contact_sheet.png` | All seven stages; only with `--debug` |

The corrected document is also encoded at the exact requested output path.
For instance, `scan.jpg` is JPEG; the intermediate PNG avoids JPEG artifacts.
The debug directory is always `<output-stem>_intermediates` next to the output.

Missing/undecodable images, inputs smaller than 32x32, absent plausible
quadrilaterals, degenerate geometry, unsafe warp sizes, invalid homographies,
and file-write errors produce an explicit error and exit code 1. Successful
runs exit 0. Completed intermediate stages survive later detection failures.
No fallback corners or fabricated scan are substituted.

Existing same-named results are overwritten as their stages complete, not
transactionally. A failed rerun may leave older later-stage files/report/scan:
**only a successful current run establishes a new result**. Use a new output
stem per photograph/experiment. Input overwrite and input paths inside the
intermediate directory are rejected.

## Algorithms and mathematical choices

### 1. Preprocessing and coordinate preservation

OpenCV loads BGR, downsamples with area interpolation, and converts to grayscale.
The aspect-preserving resize rounds width and height independently. We retain
the exact ratios `sx = original_width / processing_width` and
`sy = original_height / processing_height`, not one approximate scalar.
Detected pixel centers map back by `(p + 0.5) * [sx, sy] - 0.5`. Warping samples
the **original-resolution** image rather than the reduced grayscale image.

### 2. Manual Gaussian convolution

`scanner/preprocessing.py` explicitly builds a 5x5 kernel:

```text
G(x,y) = exp(-(x*x + y*y)/(2*sigma*sigma)) / sum(all sampled weights)
sigma = 1.4
(I * K)[y,x] = sum_i sum_j K[i,j] I[y-i,x-j]
```

`convolve2d` flips the kernel and accumulates shifted image slices using NumPy;
it calls neither OpenCV filtering nor SciPy. It loops over kernel coefficients,
not individual pixels. `np.pad(..., mode="reflect")` reflects without repeating
the edge pixel, matching `cv2.BORDER_REFLECT_101`. All convolution arithmetic is
float64; uint8 is used only for I/O, visualization, and Canny.

### 3. Manual Sobel and reference comparison

The familiar **correlation** masks are:

```text
Kx = [-1  0  1]      Ky = [-1 -2 -1]
     [-2  0  2]           [ 0  0  0]
     [-1  0  1]           [ 1  2  1]
```

Our true-convolution function uses their 180-degree rotations, explicitly
defined in `scanner/edges.py`, so signs agree with OpenCV: intensity increasing
right/down gives positive gx/gy. No division by 8 is applied. A unit horizontal
ramp has interior gx=8. Signed float64 prevents negative-gradient uint8 wrap.
Magnitude is `sqrt(gx*gx + gy*gy)`; orientation is conceptually `atan2(gy,gx)`.
Only the saved magnitude picture is normalized.

Every scan compares both manual signed components to `cv2.Sobel` on the **same
float64 blurred input**, ksize=3, scale=1, delta=0, BORDER_REFLECT_101, including
border pixels. It reports MAE, RMSE, and maximum absolute error over both
components. Comparing display-normalized magnitudes would not establish
numerical equivalence.

### 4. OpenCV Canny, not manual Canny

The application performs Gaussian smoothing first. `cv2.Canny` receives its
rounded uint8 result, using thresholds 50/150, apertureSize=3, L2gradient=True:

1. Internally compute Sobel derivatives and gradient strength/direction.
2. Non-maximum suppression keeps local gradient maxima along the gradient
   direction, thinning thick responses.
3. Double thresholding marks strong edges above the high threshold and weak
   candidates between the thresholds; lower responses are discarded.
4. Hysteresis retains weak pixels only when connected through 8-neighbor edge
   candidates to a strong edge.

OpenCV's Canny call does **not** add our Gaussian smoothing and does **not**
consume our manual Sobel arrays. It recomputes derivatives internally, with its
own implementation/border details and quantized input. The standalone
manual-vs-library Sobel comparison is deliberately separate and border-matched.
The output is therefore accurately described as a hybrid pipeline.

### 5. Boundary candidates, not "largest contour wins"

OpenCV extracts all contours (`RETR_LIST`) and applies polygon approximation
(`approxPolyDP`, epsilon 1.5%, 2.5%, and 4% of contour perimeter). Rejections:

- Not four vertices, not convex, duplicate/collinear/tiny geometry.
- Polygon area outside 3%-95% of the processing image.
- Boundary approaching at least three image sides (likely image frame).
- Edge length below max(12 pixels, 3% of the shorter image dimension).
- Extreme corner angles (`abs(cos(angle)) > 0.85`).
- Area / minimum-area-rectangle area below 0.5.
- Less than 65% edge support within 2 pixels of sampled polygon edges.

For survivors:

```text
score = .35*sqrt(area_fraction) + .25*rectangularity
        + .20*(1 - mean(abs(cos(angle))))
        + .15*edge_support + .05*centrality
```

Centrality decreases with normalized distance from the image center. Nearby
duplicate candidates are merged; candidates need score >=0.55 and the highest
score wins. These fixed heuristics are explainable but **not** calibrated
confidence or semantic document recognition. A larger rectangular distractor
can still win. The test suite verifies that a larger strongly skewed contour
does not beat a more plausible smaller page.

Corner ordering sorts around the centroid, then starts at minimum x+y, with
topmost/leftmost tie-breaking: TL, TR, BR, BL in image coordinates. It does not
independently choose four sum/difference extrema (which can duplicate vertices).
It also cannot infer reading orientation from geometry alone.

### 6. Homography and warp

Four corresponding corners determine a 3x3 homography H up to scale (8 degrees
of freedom): `[u,v,1]^T ~ H [x,y,1]^T`. OpenCV computes H and resamples via
`warpPerspective` with bilinear interpolation. Output width/height use the
longest opposing edge lengths; this is a common image-size heuristic, **not**
recovery of true physical paper aspect ratio.

The code validates finite, distinct, strictly convex corners; non-tiny output
dimensions; a 12,000-pixel maximum side and 40-megapixel output limit; finite
full-rank H; nonzero same-sign projective denominators; and corner reprojection
error <=0.05 pixels before warping. It assumes a flat page and neglects lens
distortion, curling, and occlusion.

## Actual validation results

Executed locally on Windows with Python **3.14.7**, NumPy **2.5.5**,
opencv-python-headless **4.14.0.94** (`cv2.__version__`: 4.14.0), and
Matplotlib **3.11.2**. Source targets Python 3.11+; other Python versions
were not executed. Dependency ranges allow pip to choose compatible releases
for older supported interpreters; they are not a bit-for-bit lockfile.

- **19 unittest tests passed**: Gaussian/reference agreement; true convolution;
  constant/ramp/step/random/impulse Sobel including borders; invalid parameters;
  all 24 corner permutations; diamond ties; invalid corner geometry; known
  projective mapping and four colored marker positions; exact resize scaling;
  unsafe allocations; invalid H rejection; empty/tiny/frame detections;
  ranking against a larger distractor; synthetic end-to-end accuracy/output
  files; CLI missing/corrupt/blank/small inputs; and input-overwrite protection.
- Actual CLI demo ran with `--debug`, produced all seven stages, the numerical
  report, contact sheet, and decoded 914x832 corrected image.
- Synthetic original 1400x1000 -> processing 1000x714.
- Known-corner errors (TL, TR, BR, BL) in original pixels:
  **2.8205, 3.0895, 2.2507, 2.4902**; mean **2.6627**, maximum **3.0895**.
  The end-to-end regression requires maximum error <6 pixels.
- Sobel component MAE **1.7265e-14**, RMSE **2.9610e-14**, maximum absolute
  error **1.7053e-13**: floating-point accumulation-level differences.
- The generated contact sheet was visually inspected: the selected polygon
  follows the page and the warp straightens its boundaries. The rectified
  aspect ratio differs from the original flat synthetic page, as expected
  from unknown physical aspect ratio.

The generator is deterministic (seed 42) and writes the scene, flat reference
page, and known corner JSON under `samples/`. This verifies controlled geometry
and plumbing, not performance on photographs. No photo accuracy, recall,
illumination robustness, or real-time performance claim is made.

## Structure

```text
main.py                         CLI, orchestration, images/report/contact sheet
gui.py                          optional Tkinter before/after/stage viewer
scanner/
  preprocessing.py              manual Gaussian/convolution, resize scaling
  edges.py                      manual Sobel, comparison, OpenCV Canny
  detection.py                  contour filtering, candidate ranking
  geometry.py                   validated ordering and perspective transform
samples/
  generate_synthetic.py          deterministic labeled scene and known corners
  synthetic_document.jpg        generated scene (NOT a real photograph)
  synthetic_document.json       ground-truth corners
  synthetic_document_flat.png   original flat page
outputs/
  scan.jpg
  scan_intermediates/
tests/                          standard-library unittest suite
requirements.txt
PRESENTATION_NOTES.md
```

## Limitations and future work (not implemented)

Fixed thresholds and heuristic ranking favor fully visible, relatively large,
flat pages with clear contrast and moderate perspective. Shadows, weak edges,
clutter, nested rectangles, glare, severe perspective, curled paper, occlusion,
and cropped pages can defeat detection. The code may reject a real page
rather than claim success; conversely a plausible non-document rectangle may
pass. No binarization, illumination correction, or OCR is included.

Future work only:

1. Implement manual Canny stages (direction, NMS, thresholds, hysteresis).
2. Adaptive thresholding for a higher-contrast scan after rectification.
3. Robustness to shadows and clutter; tune on separate development data.
4. Evaluate real document photographs with annotated corners: detection
   precision/recall, polygon IoU, normalized corner error, and failure examples.
5. Optional OCR as a downstream extension, not part of the CV MVP.

Before asserting real-world performance, collect varied photographs with consent,
label corners, and report successful **and failed** cases on held-out examples.
