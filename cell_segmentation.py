"""Heuristic cell proposals, not a trained parasite detector."""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed


def detect_cells(image, diameter=64, sensitivity=0, exclude_border=True, limit=200):
    """Return bounded, row-ordered proposals in original-image coordinates.

    LAB chroma separates stained cells from white/green background. Filled masks
    and distance-transform watershed split adjacent objects. This cannot reliably
    distinguish leukocytes, debris or overlapping RBCs; users review proposals.
    """
    if not 12 <= diameter <= 600 or not -30 <= sensitivity <= 30:
        raise ValueError('Invalid cell extraction parameters')
    if not 1 <= limit <= 200:
        raise ValueError('Cell limit must be between 1 and 200')
    rgb = np.asarray(image.convert('RGB'))
    height, width = rgb.shape[:2]
    scale = min(1., 1600 / max(width, height))
    work = cv2.resize(rgb, (round(width * scale), round(height * scale)))
    d = max(6., diameter * scale)
    chroma = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)[:, :, 1]
    chroma = cv2.GaussianBlur(chroma, (5, 5), 0)
    threshold, _ = cv2.threshold(chroma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.ptp(chroma) < 3:
        return {'cells': [], 'total_candidates': 0, 'truncated': False}
    mask = (chroma > max(0, min(254, threshold - sensitivity))).astype('uint8')
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV)
    mask &= (hsv[:, :, 2] > 30).astype('uint8')
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = ndi.binary_fill_holes(mask)
    distance = ndi.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=max(3, round(d * .45)),
                           threshold_abs=max(2, d * .16), labels=mask,
                           exclude_border=False)
    # Round-cell edge proposals provide seeds in dense clusters where a filled
    # mask's distance peaks alone merge many adjacent cells into one object.
    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                              minDist=max(6, d*.60), param1=60, param2=25,
                              minRadius=max(3, round(d*.30)), maxRadius=max(4, round(d*.74)))
    seeds = []
    seed_radii = []
    if circles is not None:
        for x, y, radius in circles[0]:
            iy, ix = round(float(y)), round(float(x))
            if 0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1] and distance[iy, ix] > d*.12:
                seeds.append((iy, ix))
                seed_radii.append(max(float(radius), d*.42))
    for y, x in peaks:
        if not any((y-sy)**2+(x-sx)**2 < (d*.55)**2 for sy, sx in seeds):
            seeds.append((int(y), int(x)))
            seed_radii.append(None)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (y, x) in enumerate(seeds, 1):
        markers[y, x] = i
    labels = watershed(-distance, markers, mask=mask, compactness=1.)
    expected_area = math.pi * (d / 2) ** 2
    cells = []
    for region in regionprops(labels):
        y0, x0, y1, x1 = region.bbox
        rh, rw = y1 - y0, x1 - x0
        if not (.22 * expected_area <= region.area <= 2.4 * expected_area):
            continue
        if min(rh, rw) / max(rh, rw) < .45 or region.solidity < .65:
            continue
        radius = seed_radii[region.label-1]
        if radius is not None:
            cy, cx = seeds[region.label-1]
            x0, y0 = max(0, math.floor(cx-radius)), max(0, math.floor(cy-radius))
            x1, y1 = min(mask.shape[1], math.ceil(cx+radius)), min(mask.shape[0], math.ceil(cy+radius))
        if exclude_border and (x0 == 0 or y0 == 0 or x1 == mask.shape[1] or y1 == mask.shape[0]):
            continue
        bbox = [max(0, int(x0 / scale)), max(0, int(y0 / scale)),
                min(width, math.ceil(x1 / scale)), min(height, math.ceil(y1 / scale))]
        # Square, padded crops avoid stretching; shift the square at image edges.
        side = min(min(width, height), math.ceil(max(bbox[2]-bbox[0], bbox[3]-bbox[1]) * 1.16))
        if side < max(bbox[2]-bbox[0], bbox[3]-bbox[1]):
            continue
        left = max(0, min(width-side, round((bbox[0]+bbox[2]-side)/2)))
        top = max(0, min(height-side, round((bbox[1]+bbox[3]-side)/2)))
        cells.append({'bbox': bbox, 'crop_box': [left, top, left+side, top+side]})
    cells.sort(key=lambda c: (c['bbox'][1] // max(1, round(diameter)), c['bbox'][0], c['bbox'][1]))
    total = len(cells)
    cells = cells[:limit]
    for i, cell in enumerate(cells, 1):
        cell['id'] = i
    return {'cells': cells, 'total_candidates': total, 'truncated': total > limit}


def crop_cells(image, cells):
    return [image.crop(tuple(c['crop_box'])).convert('RGB') for c in cells]


def annotated_cells(image, cells, predictions=None):
    """IDs match table/crops; red/teal denotes model predictions, not truth."""
    preview = image.convert('RGB').copy()
    draw = ImageDraw.Draw(preview)
    width = max(2, round(max(image.size)/500))
    for cell in cells:
        pred = None if predictions is None else predictions.get(cell['id'])
        color = '#267b9c' if pred is None else ('#b5432d' if pred else '#258475')
        x0, y0, x1, y1 = cell['bbox']
        draw.rectangle((x0, y0, x1-1, y1-1), outline=color, width=width)
        label = str(cell['id'])
        draw.rectangle((x0, y0, x0+8*len(label)+6, y0+16), fill=color)
        draw.text((x0+3, y0+2), label, fill='white')
    return preview
