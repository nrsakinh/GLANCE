import numpy as np

def CropImg(img, x, y, w, h):
    """
    Simple crop: clamp to image bounds and return the region.
    """
    x = int(max(0, x))
    y = int(max(0, y))
    w = int(w)
    h = int(h)

    h_img, w_img = img.shape[:2]
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)

    return img[y:y2, x:x2]
