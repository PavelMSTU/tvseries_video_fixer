"""
dop_compare.md

Create at 29.11.2026 13:19
~//dop_compare.py
"""

__author__ = 'pavelmstu'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261129"

# __status__ = "Develop"
__status__ = "Production"

# video_compare.py
import os
import cv2
import numpy as np

PURPLE_BGR = (240, 32, 160)   # фиолетовый для динамической части

# --- Чтение и анализ видео -------------------------------------------------

def _read_frames(path, max_side=480):
    """Читает кадры, уменьшая до max_side по большей стороне."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale) or 1, int(h * scale) or 1),
                               interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    if len(frames) < 3:
        raise RuntimeError(f"Слишком мало кадров ({len(frames)}) в {path}")
    return frames


def _motion_map(frames):
    """Карта движения: максимальный перепад яркости между соседними кадрами."""
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    diffs = [cv2.absdiff(grays[i], grays[i - 1]) for i in range(1, len(grays))]
    return np.max(diffs, axis=0)


def _dynamic_mask(motion, noise_level=15.0):
    """Маска динамики: порог по карте движения + морфологическая очистка."""
    m = motion.astype(np.float32)
    thr = max(noise_level, 0.08 * float(m.max()))
    mask = (m > thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel)
    mask = cv2.medianBlur(mask, 5)
    return mask


def _static_frame(frames):
    """Статичная картинка: медиана по всем кадрам."""
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def _build_picture(frames, mask):
    """Статика показывает фон, динамика закрашена фиолетовым."""
    static = _static_frame(frames)
    h, w = static.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    pic = static.copy()
    pic[mask > 0] = PURPLE_BGR
    return pic, static

# --- Метрики сравнения ------------------------------------------------------

def _phash(img, hash_size=8, highfreq_factor=4):
    """Перцептивный хеш: DCT 32x32 -> порог по медиане низких частот."""
    size = hash_size * highfreq_factor
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(gray) / 255.0)
    low = dct[:hash_size, :hash_size]
    return low.flatten() > np.median(low)


def _phash_similarity(h1, h2):
    return 1.0 - int(np.count_nonzero(h1 != h2)) / h1.size


def _mask_iou(m1, m2, shape):
    """Пересечение/объединение масок динамики."""
    a = cv2.resize(m1, shape, interpolation=cv2.INTER_NEAREST) > 0
    b = cv2.resize(m2, shape, interpolation=cv2.INTER_NEAREST) > 0
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 1.0


def _contour_similarity(m1, m2, shape):
    """Похожесть очертания динамической части (моменты Ху)."""
    a = cv2.resize(m1, shape, interpolation=cv2.INTER_NEAREST)
    b = cv2.resize(m2, shape, interpolation=cv2.INTER_NEAREST)
    ca, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cb, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not ca or not cb:
        return 1.0 if (not ca and not cb) else 0.0
    ca, cb = max(ca, key=cv2.contourArea), max(cb, key=cv2.contourArea)
    return float(np.exp(-cv2.matchShapes(ca, cb, cv2.CONTOURS_MATCH_I1, 0.0)))


def _static_similarity(s1, s2, shape):
    """Похожесть статических частей (корреляция после вычитания среднего)."""
    a = cv2.cvtColor(cv2.resize(s1, shape, interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(cv2.resize(s2, shape, interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    a -= a.mean(); b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a.ravel() @ b.ravel() / denom) if denom else 1.0

# --- Публичный API ----------------------------------------------------------

def compare_videos(mkv_path, avi_path, save_pictures=None, noise_level=15.0):
    """
    Сравнивает два видео (mkv и avi) через анализ статичной/динамичной части.

    Возвращает (result, pic_a, pic_b), где
      result = {
        "confidence":        0..1 — общая похожесть,
        "dynamic_percent_a": % динамической части picA (mkv),
        "dynamic_percent_b": % динамической части picB (avi),
        "details":           разбор по метрикам.
      }
    pic_a / pic_b — RGB-подобные массивы BGR; статика видна, динамика фиолетовая.
    save_pictures — папка, куда сохранить picA.png и picB.png (опционально).
    """
    frames_a = _read_frames(mkv_path)
    frames_b = _read_frames(avi_path)

    mask_a = _dynamic_mask(_motion_map(frames_a), noise_level)
    mask_b = _dynamic_mask(_motion_map(frames_b), noise_level)
    pic_a, static_a = _build_picture(frames_a, mask_a)
    pic_b, static_b = _build_picture(frames_b, mask_b)

    shape = pic_a.shape[1::-1]  # (w, h) первого видео

    ph_sim   = _phash_similarity(_phash(pic_a), _phash(pic_b))
    iou      = _mask_iou(mask_a, mask_b, shape)
    cont_sim = _contour_similarity(mask_a, mask_b, shape)
    stat_sim = _static_similarity(static_a, static_b, shape)

    confidence = float(0.35 * ph_sim + 0.20 * iou + 0.25 * cont_sim + 0.20 * stat_sim)

    result = {
        "confidence": round(confidence, 3),
        "dynamic_percent_a": round(float((mask_a > 0).mean() * 100), 2),
        "dynamic_percent_b": round(float((mask_b > 0).mean() * 100), 2),
        "details": {
            "phash_similarity": round(ph_sim, 3),
            "mask_iou": round(iou, 3),
            "contour_similarity": round(cont_sim, 3),
            "static_similarity": round(stat_sim, 3),
        },
    }

    if save_pictures:
        os.makedirs(save_pictures, exist_ok=True)
        cv2.imwrite(os.path.join(save_pictures, "picA.png"), pic_a)
        cv2.imwrite(os.path.join(save_pictures, "picB.png"), pic_b)

    return result, pic_a, pic_b

# ---------------------------
# Обёртка вокруг compare_videos

def compare_videos_proba(mkv_path, avi_path, save_pictures=None, noise_level=15.0):
    result, _, _ = compare_videos(
        mkv_path,
        avi_path,
        save_pictures=save_pictures,
        noise_level= noise_level,
    )

    confidence = result['confidence']
    dynamic_a =  result['dynamic_percent_a'] * 0.01
    dynamic_b = result['dynamic_percent_b'] * 0.01

    print(f"compare_videos_proba: ({confidence}); {dynamic_a}, {dynamic_b})")
    if abs(dynamic_a - dynamic_b) >= 0.4:
        # более чем на 30% расхождения...
        return 0.0

    def func_coef1(value):
        # Опорные точки: x — исходное значение, y — желаемый результат
        _X = np.array([-1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 10.0])
        _Y = np.array([ 1.0, 1.0, 0.8, 0.5, 0.1, 0.0,  0.0])
        return float(np.interp(value, _X, _Y))

    coef1 = func_coef1(abs(dynamic_a - dynamic_b))

    def func_coef2(value):
        # Опорные точки: x — исходное значение, y — желаемый результат
        _X = np.array([-1.0, 0.0, 0.5, 0.6, 0.7, 0.8, 0.9,  1.0, 10.0])
        _Y = np.array([ 1.0, 1.0, 1.0, 0.9, 0.7, 0.5, 0.25, 0.0,  0.0])
        return float(np.interp(value, _X, _Y))

    coef2 = func_coef2(max(dynamic_a, dynamic_b))

    proba_ = confidence * coef1 * coef2
    return round(proba_, 3)

if __name__ == '__main__':
    mkv_path = 'build/scene_a_0002.avi'
    avi_path = 'build/scene_v_0010.mkv'
    proba_ = compare_videos_proba(mkv_path, avi_path)

    print(f"""
compare_videos_proba(
    "{mkv_path}",
    "{avi_path}"
) == {proba_}
    """)