"""Shared character preprocessing for Task 7 (used by both CNN and non-CNN).

Problem: the training dataset and the chip characters look different.

    dataset (data/<class>/*.png)        chip characters (Task 6 output)
    128 x 128, square                   ~100 x 140, not square
    BLACK character on WHITE            WHITE character on BLACK
    character size/position varies      tight crop with 8 px padding

`normalize_char` maps BOTH sources to the same canonical form:

    1. foreground white (value 255) on black (0)  -> invert dataset images
    2. crop to the bounding box of the character
    3. pad to a square, keeping the aspect ratio (no stretching)
    4. add a fixed margin and resize to out_size x out_size
    5. optionally binarise (Otsu)

Because the same function is applied to training, test and chip images,
any difference left between them is a real difference in the characters
(e.g. stroke thickness), not an artefact of the preprocessing.
"""

import cv2
import numpy as np


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def to_white_foreground(img, dark_text_on_light):
    """Return uint8 image with the character bright (255) and background dark (0)."""
    return 255 - img if dark_text_on_light else img.copy()


def normalize_char(img, out_size=64, margin=0.12, binarize=False, fg_thresh=40,
                   keep_aspect=True, crop=True):
    """Canonicalise a white-on-black character image.

    img         : uint8, character bright on dark background
    out_size    : side length of the square output
    margin      : empty border as a fraction of out_size on each side
    binarize    : if True, apply Otsu threshold to the output (pure 0/255)
    fg_thresh   : pixels brighter than this count as character for the crop
    keep_aspect : True  -> PAD the shorter side (character keeps its shape)
                  False -> STRETCH the crop to a square (width/height ratio removed)
    crop        : True  -> crop to the character's bounding box first, then add `margin`
                  False -> use the whole image as given (no crop, `margin` ignored);
                           dataset images keep their own white border, chip crops
                           keep the 8 px padding from Task 6

    Why keep_aspect is worth testing: in the dataset, digits are narrow
    (w/h ~0.72) and the letters A/D/H are wide (~1.0), but on the chip every
    character has the same narrow width (~0.7, condensed font).
    """
    ys, xs = np.nonzero(img > fg_thresh)
    if len(xs) == 0:                       # blank image: nothing to crop
        return cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_AREA)
    if crop:
        region = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    else:
        region, margin = img, 0.0

    h, w = region.shape
    side = max(h, w)
    if keep_aspect:
        # pad the shorter side so the region becomes square (character stays centred)
        top, left = (side - h) // 2, (side - w) // 2
        square = np.zeros((side, side), np.uint8)
        square[top:top + h, left:left + w] = region
    else:
        square = cv2.resize(region, (side, side), interpolation=cv2.INTER_LINEAR)

    # resize so the character fills (1 - 2*margin) of the output
    inner = max(1, int(round(out_size * (1 - 2 * margin))))
    interp = cv2.INTER_AREA if side > inner else cv2.INTER_LINEAR
    char = cv2.resize(square, (inner, inner), interpolation=interp)
    out = np.zeros((out_size, out_size), np.uint8)
    off = (out_size - inner) // 2
    out[off:off + inner, off:off + inner] = char

    if binarize:
        _, out = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def load_dataset_char(path, **kw):
    """Dataset image (black on white) -> canonical form."""
    return normalize_char(to_white_foreground(load_gray(path), dark_text_on_light=True), **kw)


def load_chip_char(path, **kw):
    """Task 6 chip character (white on black) -> canonical form."""
    return normalize_char(to_white_foreground(load_gray(path), dark_text_on_light=False), **kw)
