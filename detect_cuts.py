"""
Create at 28.11.2026 20:59
~//detect_cuts.py
"""

__author__ = 'pavelmstu'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"

__status__ = "Develop"


import cv2
import numpy as np
import subprocess, json


# ---------- базовые утилиты ----------

def _probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True).stdout
    info = json.loads(out)
    duration = float(info["format"]["duration"])
    fps = 25.0
    for s in info["streams"]:
        if s.get("codec_type") == "video":
            n, d = s["avg_frame_rate"].split("/")
            if float(d) > 0:
                fps = float(n) / float(d)
    return duration, fps


_POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def _hamming(h1, h2):
    x = np.uint64(h1) ^ np.uint64(h2)
    return int(_POP16[x & 0xFFFF] + _POP16[(x >> 16) & 0xFFFF] +
               _POP16[(x >> 32) & 0xFFFF] + _POP16[(x >> 48) & 0xFFFF])


_D32 = None
def _dct32():
    global _D32
    if _D32 is None:
        k = np.arange(32, dtype=np.float64)
        D = np.cos(np.pi * (2 * k[:, None] + 1) * k[None, :] / (2 * 32))
        D[0] *= 1 / np.sqrt(2)
        _D32 = D * np.sqrt(2 / 32)
    return _D32


def _phash(gray):
    small = cv2.resize(gray, (32, 32)).astype(np.float64)
    D = _dct32()
    f = D @ small @ D.T
    block = f[:8, :8].flatten()
    bits = block > np.median(block[1:])
    return np.packbits(bits.astype(np.uint8)).view(np.uint64)[0]


# ---------- первый проход: признаки всех кадров ----------

def _scan(path):
    """
    Один проход по файлу. Для каждого кадра сохраняет:
    время, 64-битный pHash, маленькое изображение и HSV-гистограмму.
    Возвращает (times, hashes, smalls, hists, fps).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    times, hashes, smalls, hists = [], [], [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (48, 27)).astype(np.float32) / 255.0
            hsv = cv2.cvtColor(cv2.resize(frame, (96, 54)),
                               cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None,
                                [16, 16, 16], [0, 180, 0, 256, 0, 256])
            cv2.normalize(hist, hist)
            times.append(t)
            hashes.append(_phash(gray))
            smalls.append(small)
            hists.append(hist)
    finally:
        cap.release()
    if len(times) < 3:
        raise RuntimeError("Слишком мало кадров для анализа.")
    return (np.array(times, dtype=np.float64),
            np.array(hashes, dtype=np.uint64),
            np.array(smalls, dtype=np.float32),
            np.array(hists, dtype=np.float32),
            fps)


def _diff_scores(smalls, hists):
    """
    Мера отличия кадра i от кадра i-1: 0 — идентичны, 1 — полностью разные.
    Комбинация корреляции гистограмм (устойчива к шуму сжатия)
    и разницы яркости (чувствительна к тёмным/белым вспышкам).
    """
    n = len(smalls)
    d = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        corr = cv2.compareHist(hists[i - 1], hists[i],
                               cv2.HISTCMP_CORREL)
        corr = corr if corr == corr else 0.0            # NaN -> 0
        motion = np.abs(smalls[i] - smalls[i - 1]).mean()
        d[i] = 0.6 * (1.0 - max(corr, 0.0)) + 0.4 * min(motion / 0.12, 1.0)
    return d


def _detect_cuts(d, fps, local_win=15):
    """
    Индексы кадров, начинающих новую сцену.
    Порог адаптивный: скачок должен превышать локальную медиану
    отличий вокруг него (движение в сцене не даёт ложных склеек).
    """
    global_med = np.median(d[1:]) + 1e-9
    cand = np.where(d > max(0.20, 3.0 * global_med))[0]
    cuts = []
    for i in cand:
        lo, hi = max(1, i - local_win), min(len(d), i + local_win + 1)
        local = np.concatenate([d[lo:max(lo, i - 1)],
                                d[min(i + 2, len(d)):hi]])
        local_med = np.median(local) if len(local) else global_med
        if d[i] > max(0.22, 4.0 * local_med):
            if not cuts or i - cuts[-1] > 1:
                cuts.append(int(i))
    return cuts


# ---------- главная функция ----------

def find_inserts(mkv_path, max_insert_s=0.12, min_confidence=0.7, verbose=True):
    """
    Находит короткие вклейки (до max_insert_s секунд) внутри MKV.

    Возвращает список записей с ключами start, end, frames, verified,
    confidence. По умолчанию оставляет только подтверждённые хешами
    события (min_confidence=0.7); уменьшите порог, чтобы видеть и слабых
    кандидатов.
    """
    dur, _ = _probe(mkv_path)
    if verbose:
        print(f"Файл: {mkv_path}, длительность {dur:.1f} с. Читаю кадры...")
    times, hashes, smalls, hists, fps = _scan(mkv_path)
    max_gap = max(1, int(round(max_insert_s * fps)))
    if verbose:
        print(f"Кадров: {len(times)}, fps={fps:.2f}")

    d = _diff_scores(smalls, hists)
    cuts = _detect_cuts(d, fps)
    if verbose:
        print(f"Найдено резких смен картинки (склеек): {len(cuts)}")

    results = []
    cuts_arr = np.asarray(cuts, dtype=np.int64)
    win = max(3, int(0.5 * fps))

    for c1, c2 in zip(cuts[:-1], cuts[1:]):
        gap = c2 - c1
        if gap > max_gap:
            continue

        h_before, h_after = hashes[c1 - 1], hashes[c2]
        d_in_before = max(_hamming(h, h_before) for h in hashes[c1:c2])
        d_in_after = max(_hamming(h, h_after) for h in hashes[c1:c2])
        d_out = _hamming(h_before, h_after)
        verified = d_in_before >= 12 and d_in_after >= 12 and d_out <= 12

        # Плотность склеек в окне ±0.5 с: настоящая вклейка — изолированное
        # событие, а серия склеек подряд — быстрая динамика в сцене
        density = (np.searchsorted(cuts_arr, c2 + win) -
                   np.searchsorted(cuts_arr, c1 - win))
        if not verified and density > 6:
            continue

        spike = min(d[c1], d[c2])
        confidence = 0.4 * min(1.0, spike / 0.5) + 0.6 * (1.0 if verified else 0.0)
        rec = {
            "start": round(times[c1], 3),
            "end": round(times[c2], 3),
            "frames": gap,
            "verified": verified,
            "confidence": round(confidence, 2),
        }
        results.append(rec)
        if verbose:
            mark = "✔ подтверждена хешами" if verified else "⚠ по разнице кадров"
            print(f"Вклейка {times[c1]:.3f} — {times[c2]:.3f} с "
                  f"({gap} кадр.), {mark}, confidence={confidence:.2f}")

    strong = [r for r in results if r["confidence"] >= min_confidence]
    if verbose:
        print(f"\nИтог: {len(strong)} вклеек с confidence >= {min_confidence} "
              f"(отброшено {len(results) - len(strong)} слабых кандидатов)")
    return strong


def find_inserts_OLD(mkv_path, max_insert_s=0.12, verbose=True):
    """
    Находит короткие вклейки (до max_insert_s секунд) внутри MKV.

    Возвращает список записей:
        [{"start": t_start, "end": t_end, "frames": N, "confidence": 0..1}, ...]
    где t_start — время первого кадра вклейки, t_end — время первого
    нормального кадра после вклейки (граница, «до» — не включительно).
    """
    dur, _ = _probe(mkv_path)
    if verbose:
        print(f"Файл: {mkv_path}, длительность {dur:.1f} с. Читаю кадры...")
    times, hashes, smalls, hists, fps = _scan(mkv_path)
    n = len(times)
    max_gap = max(1, int(round(max_insert_s * fps)))

    if verbose:
        print(f"Кадров: {n}, fps={fps:.2f}")

    d = _diff_scores(smalls, hists)
    cuts = _detect_cuts(d, fps)
    if verbose:
        print(f"Найдено резких смен картинки (склеек): {len(cuts)}")

    results = []
    for c1, c2 in zip(cuts[:-1], cuts[1:]):
        gap = c2 - c1
        if gap > max_gap:
            continue   # обычная склейка сцен, не вклейка

        # Проверка по хешам: вклейка отличается от окружения,
        # а кадры до и после похожи (сцена продолжается)
        h_before, h_after = hashes[c1 - 1], hashes[c2]
        d_in_before = max(_hamming(h, h_before) for h in hashes[c1:c2])
        d_in_after = max(_hamming(h, h_after) for h in hashes[c1:c2])
        d_out = _hamming(h_before, h_after)

        verified = d_in_before >= 12 and d_in_after >= 12 and d_out <= 12
        spike = min(d[c1], d[c2])

        confidence = 0.4 * min(1.0, spike / 0.5) + 0.6 * (1.0 if verified else 0.0)
        results.append({
            "start": round(times[c1], 3),
            "end": round(times[c2], 3),
            "frames": gap,
            "confidence": round(confidence, 2),
        })
        if verbose:
            mark = "✔ подтверждена хешами" if verified else "⚠ по разнице кадров"
            print(f"Вклейка {times[c1]:.3f} — {times[c2]:.3f} с "
                  f"({gap} кадр.), {mark}, confidence={confidence:.2f}")

    if not results:
        if verbose:
            print("Вклеек не найдено.")
    return results


if __name__ == "__main__":
    find_inserts("../1_серия_первый_out.mkv")