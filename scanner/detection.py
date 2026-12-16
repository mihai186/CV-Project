"""OpenCV contours/polygons plus conservative, explainable candidate ranking."""

from dataclasses import dataclass

import cv2
import numpy as np

from scanner.geometry import order_corners
from scanner.preprocessing import ByteImage, FloatImage


class DetectionError(ValueError):
    """No plausible document boundary exists under the MVP heuristics."""


@dataclass(frozen=True)
class Candidate:
    corners: FloatImage
    score: float
    area_fraction: float
    rectangularity: float
    angle_quality: float
    edge_support: float


def _edge_support(corners: FloatImage, edges: ByteImage) -> float:
    """Fraction of sampled polygon boundary points within 2 pixels of an edge."""
    fractions = np.linspace(0.0, 1.0, 100)
    samples = np.concatenate([
        start + fractions[:, None] * (end - start)
        for start, end in zip(corners, np.roll(corners, -1, axis=0))
    ])
    xy = np.rint(samples).astype(int)
    supported = np.zeros(len(samples), dtype=bool)
    height, width = edges.shape
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = xy[:, 0] + dx, xy[:, 1] + dy
            valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            supported[valid] |= edges[y[valid], x[valid]] > 0
    return float(supported.mean())


def find_document(edges: ByteImage) -> tuple[Candidate, int]:
    """Rank convex four-sided contours, not simply the largest contour.

    Reject tiny, near-frame, extremely skewed, and weakly supported candidates.
    Score = .35*sqrt(area fraction) + .25*rectangularity + .20*angle quality
            + .15*edge support + .05*centrality.
    This is a geometric heuristic, not a document classifier or probability.
    """
    if edges.ndim != 2 or edges.dtype != np.uint8:
        raise ValueError("Contour input must be a 2-D uint8 edge map.")
    height, width = edges.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[Candidate] = []
    image_area = height * width
    for contour in contours:
        if cv2.contourArea(contour) < 0.03 * image_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        for epsilon in (0.015, 0.025, 0.04):
            polygon = cv2.approxPolyDP(contour, epsilon * perimeter, True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            try:
                corners = order_corners(polygon.reshape(4, 2))
            except ValueError:
                continue  # Expected rejection of tiny/degenerate candidates.
            area = float(cv2.contourArea(corners.astype(np.float32)))
            area_fraction = area / image_area
            if not 0.03 <= area_fraction <= 0.95:
                continue
            margin = max(2, round(0.005 * min(height, width)))
            near_sides = (
                np.any(corners[:, 0] <= margin),
                np.any(corners[:, 0] >= width - 1 - margin),
                np.any(corners[:, 1] <= margin),
                np.any(corners[:, 1] >= height - 1 - margin),
            )
            if sum(near_sides) >= 3:
                continue
            vectors = np.roll(corners, -1, axis=0) - corners
            lengths = np.linalg.norm(vectors, axis=1)
            if lengths.min() < max(12, 0.03 * min(height, width)):
                continue
            previous = np.roll(vectors, 1, axis=0)
            cosines = np.abs(np.sum(-previous * vectors, axis=1) /
                             (np.roll(lengths, 1) * lengths))
            if cosines.max() > 0.85:
                continue
            (_, _), (rect_width, rect_height), _ = cv2.minAreaRect(
                corners.astype(np.float32)
            )
            rectangularity = min(1.0, area / (rect_width * rect_height))
            if rectangularity < 0.5:
                continue
            angle_quality = float(1 - cosines.mean())
            support = _edge_support(corners, edges)
            if support < 0.65:
                continue
            center_offset = np.linalg.norm(
                (corners.mean(axis=0) - [width / 2, height / 2]) / [width, height]
            )
            centrality = max(0.0, 1 - float(center_offset) / np.sqrt(0.5))
            score = (0.35 * np.sqrt(area_fraction) + 0.25 * rectangularity
                     + 0.20 * angle_quality + 0.15 * support + 0.05 * centrality)
            if score >= 0.55:
                if not any(np.max(np.linalg.norm(c.corners - corners, axis=1)) < 5
                           for c in candidates):
                    candidates.append(Candidate(corners, float(score), area_fraction,
                                                rectangularity, angle_quality, support))
    if not candidates:
        raise DetectionError(
            "No plausible four-corner document found. Use a fully visible page "
            "with contrast against its background; inspect saved Canny edges."
        )
    return max(candidates, key=lambda item: item.score), len(candidates)
