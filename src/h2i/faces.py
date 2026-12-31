"""Keep the person who is singing in frame: local face detection, no cloud call.

assets/face_detection_yunet_2023mar.onnx is YuNet from opencv_zoo (MIT License, Copyright (c) 2020 Shiqi Yu).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_DETECTOR = cv2.FaceDetectorYN.create(str(Path(__file__).parent / "assets" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.75)
MIN_FACE = 0.07  # face height as a share of the frame height


def largest_face(img: np.ndarray) -> tuple[int, int, int, int] | None:
    height, width = img.shape[:2]
    _DETECTOR.setInputSize((width, height))
    _, found = _DETECTOR.detect(img)
    faces = [f[:4].astype(int) for f in (found if found is not None else []) if f[3] >= height * MIN_FACE]
    if not faces:
        return None
    x, y, w, h = (int(v) for v in max(faces, key=lambda f: f[2] * f[3]))
    return max(0, x), max(0, y), w, h


def picture_area(img: np.ndarray) -> tuple[int, int]:
    """(top, bottom) rows without the letterbox bars."""
    rows = np.where(img.mean(axis=(1, 2)) > 18)[0]
    return (int(rows[0]), int(rows[-1]) + 1) if len(rows) > img.shape[0] // 4 else (0, img.shape[0])


def portrait_window(img: np.ndarray, face: tuple | None) -> tuple[int, int, int, int]:
    """9:16 window (x, y, w, h): head and shoulders around the face, else the middle of the picture."""
    height, width = img.shape[:2]
    top, bottom = picture_area(img)
    h = bottom - top if face is None else int(np.clip(face[3] * 4.0, (bottom - top) * 0.45, bottom - top))
    w = min(width, int(h * 9 / 16))
    cx, cy = (width / 2, (top + bottom) / 2) if face is None else (face[0] + face[2] / 2, face[1] + face[3] * 1.1)
    return int(np.clip(cx - w / 2, 0, width - w)), int(np.clip(cy - h / 2, top, bottom - h)), w, h


def look(img: np.ndarray, face: tuple) -> np.ndarray | None:
    """Colour signature of what the person wears (chest under the face)."""
    x, y, w, h = face
    chest = img[y + int(h * 1.2): y + int(h * 2.6), x + int(w * 0.2): x + int(w * 0.8)]
    if chest.size == 0:
        return None
    hist = cv2.calcHist([cv2.cvtColor(chest, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).astype(np.float32)


def same_look(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    return a is not None and b is not None and cv2.compareHist(a, b, cv2.HISTCMP_CORREL) > 0.55


def main_person(video: str, step_s: float = 0.2) -> tuple[np.ndarray | None, list[tuple[int, bool]]]:
    """(look of the most frequent face, [(time_ms, is that person on screen)]) sampled along the video."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    every = max(1, int(round(fps * step_s)))
    seen: list[tuple[int, np.ndarray | None]] = []
    i = 0
    while cap.grab():
        if i % every == 0:
            ok, img = cap.retrieve()
            if ok:
                face = largest_face(img)
                seen.append((int(i * 1000 / fps), look(img, face) if face else None))
        i += 1
    cap.release()
    looks = [h for _, h in seen if h is not None]
    main = max(looks, key=lambda a: sum(same_look(a, b) for b in looks)) if looks else None
    return main, [(t, same_look(main, h)) for t, h in seen]


def shot_windows(paths: list, main: np.ndarray | None = None) -> list[tuple[int, int, int, int]]:
    """One steady portrait window per frame: the median face of its shot (the main person's, when known)."""
    frames = [cv2.imread(str(p)) for p in paths]
    small = [cv2.resize(f, (64, 36)).astype(np.float32) for f in frames]
    cuts = [0] + [i for i in range(1, len(frames)) if np.abs(small[i] - small[i - 1]).mean() > 28] + [len(frames)]
    out: list[tuple[int, int, int, int]] = []
    for a, b in zip(cuts, cuts[1:]):
        found = [(i, largest_face(frames[i])) for i in range(a, b, 3)]
        mine = [f for i, f in found if f and main is not None and same_look(main, look(frames[i], f))]
        faces = mine or [f for _, f in found if f]
        face = tuple(int(v) for v in np.median(np.array(faces), axis=0)) if faces else None
        out += [portrait_window(frames[a], face)] * (b - a)
    return out


def write_portrait(path, window: tuple[int, int, int, int]) -> None:
    x, y, w, h = window
    cv2.imwrite(str(path), cv2.resize(cv2.imread(str(path))[y:y + h, x:x + w], (720, 1280), interpolation=cv2.INTER_LANCZOS4))
