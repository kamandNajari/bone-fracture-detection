import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent / 'models'
CONFIG = json.loads((BASE_DIR / 'config.json').read_text())
SIZE = int(CONFIG['img_size'])
THRESHOLD = float(CONFIG['threshold'])

_w = np.load(BASE_DIR / 'head_weights.npz')
W1, B1, W2 = _w['w1'], _w['b1'], _w['w2'][:, 0]

SESSION = ort.InferenceSession(str(BASE_DIR / 'fracture_cam.onnx'),
                               providers=['CPUExecutionProvider'])
INPUT_NAME = SESSION.get_inputs()[0].name


def to_gray(img, rgb=False):
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        lo, hi = np.percentile(img, (0.5, 99.5))
        img = (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        code = cv2.COLOR_RGB2GRAY if rgb else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    return img


def preprocess(gray):
    h, w = gray.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    sq = cv2.copyMakeBorder(gray, top, side - h - top, left, side - w - left,
                            cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def analyze(gray):
    sq = preprocess(gray)
    x = np.repeat(sq[None, :, :, None], 3, axis=-1).astype(np.float32)
    outputs = SESSION.run(None, {INPUT_NAME: x})
    prob = next(o for o in outputs if o.ndim == 2)
    feat = next(o for o in outputs if o.ndim == 4)[0]
    probability = float(prob.ravel()[0])

    pooled = feat.mean(axis=(0, 1))
    mask = ((pooled @ W1 + B1) > 0).astype(np.float32)
    alpha = W1 @ (mask * W2)
    cam = np.maximum((feat * alpha).sum(axis=-1), 0)
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (SIZE, SIZE))

    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(cv2.cvtColor(sq, cv2.COLOR_GRAY2BGR), 0.55, heat, 0.45, 0)
    return {'probability': probability,
            'fracture_suspected': probability >= THRESHOLD,
            'overlay': overlay}
