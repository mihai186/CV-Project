# Five-minute presentation: Automatic Document Scanner

## 0:00-0:35 - Problem, scope, and honest status

"I want to turn an oblique photograph of a flat paper document into a top-down
image using classical computer vision. This partial implementation is local
Python with NumPy, OpenCV, and Matplotlib. There are no learned models or OCR.
The working demonstration uses a clearly labeled synthetic image with known
corners. I have not yet evaluated real document photographs."

Show [the actual contact sheet](outputs/scan_intermediates/contact_sheet.png).
Pipeline: load/resize -> grayscale -> Gaussian -> Sobel/Canny -> boundary
candidates -> corner ordering -> homography -> corrected scan.

## 0:35-1:25 - Manual convolution, smoothing, and gradients

"My Gaussian and Sobel filters are implemented manually with NumPy.
Convolution forms a weighted sum of neighboring intensities. Gaussian weights
follow exp(-(x squared + y squared)/(2 sigma squared)), normalized to sum to
one, so constant brightness is preserved. I use a 5x5 kernel with sigma 1.4.
Smoothing reduces noise that would otherwise be amplified by differentiation."

Show [grayscale](outputs/scan_intermediates/02_grayscale.png),
[blurred](outputs/scan_intermediates/03_blurred.png), and
[Sobel magnitude](outputs/scan_intermediates/04_sobel_magnitude.png).

"Sobel combines a small derivative in one direction with smoothing in the
other. The usual x correlation mask has rows [-1,0,1], [-2,0,2], [-1,0,1];
the y mask is its transpose. My function performs true convolution, so its
explicit kernels are rotated to match OpenCV's derivative sign.
I keep signed float64 values; using uint8 would lose negative gradients.
Magnitude is sqrt(gx squared + gy squared), direction is atan2(gy,gx).
Reflected borders do not repeat the edge pixel, matching REFLECT_101."

## 1:25-2:10 - Canny edge detection and the library boundary

Show [Canny edges](outputs/scan_intermediates/05_canny_edges.png).

"Sobel magnitude alone produces thick responses, including weak noisy ones.
I use OpenCV Canny for the MVP, after my manual smoothing.
Internally it computes derivatives, suppresses values that are not maxima
along the gradient direction, and uses low/high thresholds of 50 and 150.
High responses start strong edges. Intermediate responses survive only if
connected to strong edges through 8-neighbor candidates: hysteresis.
This keeps coherent boundaries while discarding isolated weak responses."

"Canny is not my manual implementation. It recomputes Sobel from the rounded
blurred image; it does not consume my float64 derivative arrays. Its output
is used for detection, while my Sobel is independently visualized and tested."

## 2:10-2:55 - Document boundary and consistent corners

Show [the actual detected overlay](outputs/scan_intermediates/06_detected_quadrilateral.png).

"OpenCV extracts contours and approximates them with polygons at several
perimeter-relative tolerances. I do not simply choose the largest contour.
I require four convex, well-separated vertices, enough area and edge support,
and reasonable angles. I reject image-frame-like and tiny contours.
Survivors are ranked by area, rectangularity, angles, edge support, and
centrality. A test checks that a larger skewed distractor loses to a smaller,
more plausible page. The score is a heuristic, not document confidence."

"Corners are cyclically sorted and start at a deterministic upper-left
vertex, producing TL, TR, BR, BL without duplicated corner selections.
Text orientation is not inferred."

## 2:55-3:40 - Scaling, homography, and output

Show [the corrected scan](outputs/scan.jpg) next to
[the synthetic input](samples/synthetic_document.jpg).

"Four point correspondences determine a projective transformation with eight
degrees of freedom. In homogeneous coordinates, destination is proportional
to H times source; division by the third coordinate gives image coordinates.
OpenCV computes H and uses bilinear resampling to warp the original photograph."

"Detection happens at 1000x714 instead of 1400x1000. I preserve separate exact
x and y scale ratios after rounding and map pixel centers back before warping.
I validate the corner geometry, output allocation, finite full-rank H, and
corner reprojection. Failure reports an error, never a made-up scan."

"Output dimensions use opposing edge lengths. Without a known paper aspect
ratio, the image is straightened but its physical proportions are not recovered."

## 3:40-4:25 - What actually works and what was tested

Show [the actual numerical report](outputs/scan_intermediates/report.json).

"The saved synthetic run produces a 914x832 scan, all seven stage images, and
this report. Relative to the known synthetic corners, mean error is 2.66
original-image pixels and maximum error is 3.09 pixels. My manual and OpenCV
Sobel derivatives have RMSE about 2.96 times ten to the minus fourteen.
That comparison uses the same float64 input, unnormalized derivatives, 3x3
kernels, and matching reflected borders, including boundary pixels."

"Nineteen unit tests passed on Windows with Python 3.14.7. They cover
synthetic filters and derivative signs, permutations and degenerate corners,
known projective mapping and colored markers, scaling, candidate ranking,
invalid transforms, end-to-end output/corner accuracy, and CLI failures.
These establish controlled correctness, not real-photo generalization."

## 4:25-5:00 - Limitations and future work

"The current MVP assumes a visible flat page, clear contrast, and moderate
perspective. Fixed Canny thresholds can fail with shadows or weak boundaries.
Other rectangular objects can win the heuristic ranking. Curved pages and
occluded corners violate the geometry. The synthetic example is intentionally
controlled, and its aspect ratio is not physically restored."

"Next I would implement Canny's individual stages manually, add adaptive
thresholding, address shadows and clutter, and evaluate annotated real
photographs using detection rates, polygon IoU, and normalized corner errors.
OCR is only an optional later extension. None of those extensions are claimed
as implemented today."

## Live-demo checklist / fallback screenshots

From the VS Code PowerShell terminal:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe samples\generate_synthetic.py
& .\.venv\Scripts\python.exe main.py --input samples\synthetic_document.jpg --output outputs\scan.jpg --debug
```

Keep the already-generated images open as a fallback:

For an interactive desktop alternative, run the following, click **Scan**,
and select stages from the dropdown while keeping the before/after visible:

```powershell
& .\.venv\Scripts\python.exe gui.py --input samples\synthetic_document.jpg
```

The viewer uses Tkinter/Pillow and invokes the same scanner CLI, not a different
algorithm. Each GUI scan saves to a new folder under `outputs\gui\`.

1. [Contact sheet](outputs/scan_intermediates/contact_sheet.png): whole pipeline.
2. [Sobel](outputs/scan_intermediates/04_sobel_magnitude.png) vs
   [Canny](outputs/scan_intermediates/05_canny_edges.png): thick vs thinned/linked responses.
3. [Overlay](outputs/scan_intermediates/06_detected_quadrilateral.png):
   actual selected corners, not ground-truth corners substituted for detection.
4. [Corrected document](outputs/scan_intermediates/07_corrected_document.png):
   straightened boundaries, with the aspect-ratio caveat.
5. [Report](outputs/scan_intermediates/report.json): actual parameters and errors.

If asked what is manual: NumPy convolution, Gaussian weights/smoothing, Sobel
derivatives/magnitude, candidate scoring, corner ordering, and scale mapping.
OpenCV handles image codecs, resizing/grayscale, Canny, contour extraction,
polygon approximation/geometric measurements, H estimation, and warping.
Matplotlib only builds the optional headless contact sheet.

If a real photograph fails: show saved grayscale/Canny stages, state that
no plausible boundary passed the heuristic, and discuss the failure rather
than presenting synthetic success as evidence of real-world reliability.
