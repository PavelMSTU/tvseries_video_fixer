"""
Create at 28.11.2026 14:44
~//find_times2.py
"""

__author__ = 'pavelmstu'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"

# __status__ = "Develop"
__status__ = "Production"

import cv2
import numpy as np
import subprocess, json


# ---------- вспомогательные функции ----------

def _probe(path):
    """Длительность (сек) и fps видеопотока."""
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True).stdout
    info = json.loads(out)
    duration = float(info["format"]["duration"])
    fps = None
    for s in info["streams"]:
        if s.get("codec_type") == "video":
            n, d = s["avg_frame_rate"].split("/")
            fps = float(n) / float(d)
    return duration, fps


def _read_frame(cap, t):
    """Кадр по времени, None если не прочитался."""
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
    ok, frame = cap.read()
    return frame if ok else None


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _motion_profile(path, duration, sample_fps=4.0):
    """
    Профиль движения по градиентам (устойчив к кропу, пережатию и логотипу).
    Возвращает (профиль по 1-секундным корзинам, fps источника).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(src_fps / sample_fps)))
    n_bins = int(duration) + 2
    sums, counts = np.zeros(n_bins), np.zeros(n_bins)
    prev = None
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            g = _gray(frame)
            g = cv2.resize(g, (160, 90)).astype(np.float32)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
            grad = cv2.magnitude(gx, gy)
            grad = grad / (grad.mean() + 1e-6)          # нормировка яркости/контраста
            t = idx / src_fps
            if prev is not None:
                b = min(int(t), n_bins - 1)
                sums[b] += np.abs(grad - prev).mean()
                counts[b] += 1
            prev = grad
        idx += 1
    cap.release()
    prof = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    prof = prof - prof.mean()
    return prof / (prof.std() + 1e-6), src_fps


def _find_peaks(prof_query, prof_target, top=10):
    """Топ позиций, где профиль AVI лучше всего ложится на профиль MKV."""
    corr = np.correlate(prof_target, prof_query, mode="valid")
    corr = corr / (np.linalg.norm(prof_query) * np.linalg.norm(prof_target) + 1e-9)
    order = np.argsort(corr)[::-1]
    peaks, taken = [], np.zeros_like(corr, dtype=bool)
    for i in order:
        if any(taken[max(0, i - 5):i + 6]):
            continue
        peaks.append(i)
        taken[max(0, i - 5):i + 6] = True
        if len(peaks) >= top:
            break
    return peaks, corr


_ORB = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=10)
_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def _match_frames(frame_avi, frame_mkv):
    """
    Сопоставление двух кадров через ORB + гомография (RANSAC).
    Возвращает (число инлайеров, гомография AVI->MKV).
    """
    if frame_avi is None or frame_mkv is None:
        return 0, None
    k1, d1 = _ORB.detectAndCompute(_gray(frame_avi), None)
    k2, d2 = _ORB.detectAndCompute(_gray(frame_mkv), None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return 0, None
    matches = _MATCHER.knnMatch(d1, d2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0, None
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    return inliers, H


def _similarity(cap_avi, t_avi, cap_mkv, t_mkv, times=(0.5, 2.0, 4.0, 6.0)):
    """Суммарное число инлайеров ORB-сопоставлений в нескольких точках времени."""
    total = 0
    for dt in times:
        fa = _read_frame(cap_avi, t_avi + dt)
        fb = _read_frame(cap_mkv, t_mkv + dt)
        inl, _ = _match_frames(fa, fb)
        total += inl
    return total


def _crop_info(H, avi_shape, mkv_shape):
    """Человекочитаемое описание взаимного расположения кадров."""
    h_a, w_a = avi_shape[:2]
    h_m, w_m = mkv_shape[:2]
    corners = np.float32([[0, 0], [w_a, 0], [0, h_a], [w_a, h_a]]).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    x0, y0 = proj.min(axis=0)
    x1, y1 = proj.max(axis=0)
    return (f"кадр AVI {w_a}x{h_a} проецируется в область MKV "
            f"({x0:.0f},{y0:.0f})–({x1:.0f},{y1:.0f}) на кадре {w_m}x{h_m}")


def _expand(cap_avi, cap_mkv, t_mkv, dur_avi, dur_mkv, tol_inliers=15):
    """Двигаем границы с точностью до 1/16 секунды, пока ORB-сопоставление держится."""

    def holds(t_avi, t_mkv):
        fa = _read_frame(cap_avi, t_avi)
        fb = _read_frame(cap_mkv, t_mkv)
        inl, _ = _match_frames(fa, fb)
        return inl >= tol_inliers

    def refine(base_avi, base_mkv, direction, limit_avi, limit_mkv):
        t = base_mkv
        while 0 <= t + direction < limit_mkv:
            step = 1.0
            while step >= 0.0625:
                t_avi = base_avi + abs(t + step * direction - base_mkv)
                if t_avi < 0 or t_avi > limit_avi:
                    return t
                if holds(max(t_avi, 0), max(t + step * direction, 0)):
                    t += step * direction
                    break
                step /= 2
            else:
                break
        return t

    start = refine(0.0, t_mkv, -1, dur_avi, dur_mkv)
    end = refine(dur_avi - 0.2, t_mkv + dur_avi - 0.2, +1, dur_avi, dur_mkv)
    return start, end


def _fmt(x):
    return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}"


# ---------- главная функция ----------

def find_avi_in_mkv(avi_path, mkv_path, window=None,
                    min_inliers=30, verbose=True):
    """
    Определяет, является ли AVI фрагментом MKV (допускаются кроп, смена
    разрешения, пережатие и логотип), и находит границы фрагмента.

    Параметры:
        avi_path    — путь к AVI (кандидат).
        mkv_path    — путь к MKV (источник).
        window      — окно поиска в MKV: None, (start,) или (start, end) в секундах.
        min_inliers — минимальное число инлайеров ORB на паре кадров,
                      при котором совпадение считается подтверждённым.
        verbose     — печатать промежуточную информацию.

    Возвращает:
        (start, end) — границы сцены в MKV в секундах;
        (None, None) — если совпадение не найдено.
    """
    dur_mkv, fps_mkv = _probe(mkv_path)
    dur_avi, fps_avi = _probe(avi_path)

    if dur_avi > dur_mkv:
        if verbose:
            print("AVI длиннее MKV — подсценой быть не может.")
        return None, None

    if window is None:
        win_start, win_end = 0.0, dur_mkv
    else:
        win_start = max(0.0, float(window[0]))
        win_end = min(dur_mkv, float(window[1]) if len(window) > 1 else dur_mkv)
    if win_start >= win_end:
        raise ValueError("Окно поиска пустое: start >= end.")
    if dur_avi > win_end - win_start:
        if verbose:
            print(f"AVI ({dur_avi:.1f} с) длиннее окна поиска "
                  f"({win_end - win_start:.1f} с).")
        return None, None

    if verbose:
        print(f"Окно поиска в MKV: {_fmt(win_start)} — {_fmt(win_end)}")

    prof_mkv, _ = _motion_profile(mkv_path, dur_mkv)
    prof_avi, _ = _motion_profile(avi_path, dur_avi)
    sub = prof_mkv[int(win_start):int(np.ceil(win_end))].copy()
    peaks, corr = _find_peaks(prof_avi, sub, top=10)
    peaks = [p + int(win_start) for p in peaks]

    cap_mkv = cv2.VideoCapture(mkv_path)
    cap_avi = cv2.VideoCapture(avi_path)

    found = None
    for p in peaks:
        s = _similarity(cap_avi, 0.0, cap_mkv, float(p))
        if verbose:
            print(f"Кандидат t={p} с: корреляция профилей={corr[p - int(win_start)]:.3f}, "
                  f"инлайеры ORB={s}")
        if s >= min_inliers and (found is None or s > found[1]):
            found = (float(p), s)

    if found is None:
        cap_avi.release(); cap_mkv.release()
        if verbose:
            print("Совпадение не найдено — AVI, скорее всего, не является частью MKV.")
        return None, None

    t0, _ = found
    start, end = _expand(cap_avi, cap_mkv, t0, dur_avi, dur_mkv)

    if verbose:
        # покажем, как кадр AVI ложится на кадр MKV (кроп/масштаб)
        fa = _read_frame(cap_avi, 1.0)
        fb = _read_frame(cap_mkv, t0 + 1.0)
        _, H = _match_frames(fa, fb)
        if H is not None:
            print("Геометрия совпадения: " + _crop_info(H, fa.shape, fb.shape))
        print(f"\n✔ AVI является подсценой MKV.")
        print(f"Начало в MKV: {_fmt(start)}")
        print(f"Конец в MKV:  {_fmt(end)}")

    cap_avi.release(); cap_mkv.release()
    return start, end
