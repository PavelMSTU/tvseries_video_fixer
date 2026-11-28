"""
Create at 28.11.2026 14:24
~//step2.py
"""

__author__ = 'pavelmstu'
__copyright__ = 'Free'
__license__ = 'Free, Russia'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"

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


def _motion_profile(path, duration, sample_fps=4.0):
    """Профиль движения: интенсивность изменений картинки по 1-секундным корзинам."""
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
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray = cv2.resize(gray, (64, 36))
            gray = (gray - gray.mean()) / (gray.std() + 1e-6)
            t = idx / src_fps
            if prev is not None:
                b = min(int(t), n_bins - 1)
                sums[b] += np.abs(gray - prev).mean()
                counts[b] += 1
            prev = gray
        idx += 1
    cap.release()
    prof = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    prof = prof - prof.mean()
    return prof / (prof.std() + 1e-6), src_fps


def _find_peaks(prof_query, prof_target, top=5):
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


def _frame_at(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        return None
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, (48, 27))
    return (g - g.mean()) / (g.std() + 1e-6)


def _similarity(cap_a, t_a, cap_b, t_b, times=(0.5, 2.0, 4.0, 6.0)):
    """Средняя нормализованная корреляция кадров в нескольких точках."""
    scores = []
    for dt in times:
        fa, fb = _frame_at(cap_a, t_a + dt), _frame_at(cap_b, t_b + dt)
        if fa is None or fb is None:
            continue
        scores.append(float((fa * fb).mean()))
    return np.mean(scores) if scores else -1.0


def _expand(cap_avi, t_avi, cap_mkv, t_mkv, dur_avi, dur_mkv, tol=0.35):
    """Расширяем границы совпадения с точностью до 1/16 секунды."""
    def refine(base_avi, base_mkv, direction, limit):
        t = base_mkv
        while 0 <= t + direction < limit:
            step = 1.0
            while step >= 0.0625:
                s = _similarity(cap_avi,
                                max(min(t_avi + abs(t - base_mkv) + step, dur_avi - 0.3), 0.0),
                                cap_mkv,
                                max(min(t + step * direction, limit - 0.3), 0.0),
                                times=(0.2,))
                if s > tol:
                    t += step * direction
                    break
                step /= 2
            else:
                break
        return t

    start = refine(t_mkv, t_mkv, -1, dur_mkv) if t_mkv > 0 else 0.0
    end = refine(t_mkv + dur_avi, t_mkv + dur_avi, +1, dur_mkv) if t_mkv + dur_avi < dur_mkv \
        else dur_mkv
    return start, end


def _fmt(x):
    return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}"


# ---------- главная функция ----------

def find_avi_in_mkv(avi_path, mkv_path, window=None, frame_sim_threshold=0.35,
                    verbose=True):
    """
    Определяет, является ли AVI фрагментом MKV, и находит границы фрагмента.

    Параметры:
        avi_path   — путь к файлу AVI (кандидат).
        mkv_path   — путь к файлу MKV (источник).
        window     — окно поиска в MKV: None, (start,) или (start, end) в секундах.
                     None — искать по всему файлу.
        frame_sim_threshold — порог подтверждения совпадения кадров (0..1).
        verbose    — печатать промежуточную информацию.

    Возвращает:
        (start, end) — время начала и конца сцены в MKV в секундах;
        (None, None) — если совпадение не найдено или фрагмент не помещается.
    """
    dur_mkv, fps_mkv = _probe(mkv_path)
    dur_avi, fps_avi = _probe(avi_path)

    if dur_avi > dur_mkv:
        if verbose:
            print("AVI длиннее MKV — подсценой быть не может.")
        return None, None

    # Окно поиска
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
                  f"({win_end - win_start:.1f} с) — подсценой быть не может.")
        return None, None

    if verbose:
        print(f"Окно поиска в MKV: {_fmt(win_start)} — {_fmt(win_end)}")

    # Грубый поиск по профилю движения
    prof_mkv, _ = _motion_profile(mkv_path, dur_mkv)
    prof_avi, _ = _motion_profile(avi_path, dur_avi)
    sub = prof_mkv[int(win_start):int(np.ceil(win_end))].copy()
    peaks, corr = _find_peaks(prof_avi, sub)
    peaks = [p + int(win_start) for p in peaks]

    # Точная проверка кадров
    cap_mkv = cv2.VideoCapture(mkv_path)
    cap_avi = cv2.VideoCapture(avi_path)
    found = None
    for p in peaks:
        s = _similarity(cap_avi, 0.0, cap_mkv, float(p))
        if verbose:
            print(f"Кандидат t={p} с: корреляция профилей={corr[p - int(win_start)]:.3f}, "
                  f"сходство кадров={s:.3f}")
        if s > frame_sim_threshold and (found is None or s > found[1]):
            found = (float(p), s)

    if found is None:
        if verbose:
            print("Совпадение не найдено — AVI, скорее всего, не является частью MKV.")
        return None, None

    t0, _ = found
    start, end = _expand(cap_avi, 0.0, cap_mkv, t0, dur_avi, dur_mkv)
    cap_avi.release()
    cap_mkv.release()

    if verbose:
        print(f"\n✔ AVI является подсценой MKV.")
        print(f"Начало в MKV: {_fmt(start)}")
        print(f"Конец в MKV:  {_fmt(end)}")
    return start, end
