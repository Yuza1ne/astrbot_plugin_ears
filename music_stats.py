"""音乐分析：节拍、调性、段落。

给「耳朵」用的扩展模块。诚实原则：
- numpy 和 librosa 全部可选；缺依赖、读不出或估不出时返回 {"error": ...}。
- 检出节拍才给半速和倍速候选；没检出不等于速度是 0 BPM。
- confidence 是启发式参考分，不是正确率；段落切点也不是主歌、副歌标签。
"""

from __future__ import annotations

from pathlib import Path

try:
    import numpy as np
except Exception:  # noqa: BLE001
    np = None

try:
    import librosa
except Exception:  # noqa: BLE001
    librosa = None


_SR = 22050
_HOP = 512
_LAG = 8

_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _missing() -> dict | None:
    if np is None or librosa is None:
        return {
            "error": "缺依赖：需要 numpy 和 librosa",
            "how": "pip install numpy librosa",
        }
    return None


def _bpm_from_audio(y, sr: int) -> dict:
    try:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=_HOP)
        values = np.asarray(tempo).ravel()
        if not values.size or not np.size(beats):
            return {"error": "未检测到节拍"}
        bpm = float(values[0])
        if not np.isfinite(bpm) or bpm <= 0:
            return {"error": "未检测到节拍"}

        conf = None      # None = 拍点太少，给不出稳定性；0.0 才是「算出来但不稳」
        if np.size(beats) >= 4:
            intervals = np.diff(beats)
            if np.all(intervals > 0):
                conf = float(np.clip(1.0 - intervals.std() / intervals.mean(), 0, 1))
        return {
            "bpm": round(bpm, 1),
            "bpm_half": round(bpm / 2, 1),
            "bpm_double": round(bpm * 2, 1),
            "confidence": None if conf is None else round(conf, 2),
            "note": "分数只看拍点间隔是否稳定；不足四个拍点不给稳定性分。即使间隔很稳，也可能数成半速或倍速。",
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"BPM 估计失败：{exc}"}


def estimate_bpm(path: str | Path) -> dict:
    """估计速度（BPM）；检出节拍时同时给半速、倍速候选。"""
    return _analyze_file(path, _bpm_from_audio)


def _key_from_audio(y, sr: int) -> dict:
    try:
        if not np.any(y):
            return {"error": "无法判调：音频为空或静音"}

        chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1, dtype=np.float64)
        chroma -= chroma.mean()
        norm = np.linalg.norm(chroma)
        if not np.isfinite(norm) or norm <= 1e-8:
            return {"error": "无法判调：十二个音级的平均强度没有可辨别的差异"}
        chroma /= norm

        scores = []
        for mode, template in (("major", _MAJOR), ("minor", _MINOR)):
            profile = np.asarray(template, dtype=np.float64)
            profile -= profile.mean()
            profile /= np.linalg.norm(profile)
            for shift, name in enumerate(_NAMES):
                # 两边都已中心化且单位化，点积即皮尔逊相关系数。
                corr = float(np.dot(chroma, np.roll(profile, shift)))
                scores.append((corr, f"{name} {mode}"))

        scores.sort(key=lambda item: item[0], reverse=True)
        best, key = scores[0]
        gap = best - scores[1][0]
        # 并列时不给可信度；分差达到 0.2 后不再折扣最高相关分。
        conf = float(np.clip(best, 0, 1)) * min(1.0, gap / 0.2)
        return {
            "key": key,
            "confidence": round(conf, 2),
            "note": "只报全曲平均色度最接近的大小调。前两名接近时分数会低；关系大小调可能混淆，转调也会被平均掉。",
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"调性估计失败：{exc}"}


def estimate_key(path: str | Path) -> dict:
    """估计全曲调性；比较色度与大小调模板的皮尔逊相关。"""
    return _analyze_file(path, _key_from_audio)


def _sections_from_audio(y, sr: int, max_sections: int = 8) -> dict:
    try:
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=_HOP)
        if mfcc.shape[1] < _LAG + 3:
            return {"error": "无法检测局部峰：相隔八帧比较后不足三个样本"}

        # 只算相隔八帧的余弦相似度，不构造帧数平方大小的矩阵。
        mfcc /= np.maximum(np.linalg.norm(mfcc, axis=0, keepdims=True), 1e-9)
        novelty = 1.0 - np.einsum("ft,ft->t", mfcc[:, :-_LAG], mfcc[:, _LAG:])
        threshold = novelty.mean() + novelty.std()
        mid = novelty[1:-1]
        peaks = 1 + np.flatnonzero(
            (mid > threshold) & (mid >= novelty[:-2]) & (mid > novelty[2:])
        )
        # 峰 i 描述帧 i 与 i+8 的差异；中点只是切点估计，不是精确起拍。
        times = librosa.frames_to_time(peaks + _LAG // 2, sr=sr, hop_length=_HOP)
        duration = float(librosa.get_duration(y=y, sr=sr))
        cuts: list[float] = []
        for t in times:
            if len(cuts) >= max_sections - 1:
                break
            # 起手 4 秒内不切：那里通常是前奏，切出来只会得到一小截
            if 4.0 < t < duration - 4.0 and (not cuts or t - cuts[-1] > 8):
                cuts.append(float(t))

        bounds = [0.0, *cuts, duration]
        return {
            "sections": [
                {"start": round(start, 1), "end": round(end, 1), "label": f"段{i}"}
                for i, (start, end) in enumerate(zip(bounds, bounds[1:]), start=1)
            ],
            "confidence": 0.4 if cuts else 0.2,
            "note": "只按音色突变粗切，过近的切点只留前一个。只返回一段不代表全曲没有结构变化。",
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"段落切分失败：{exc}"}


def sections(path: str | Path, max_sections: int = 8) -> dict:
    """按音色突变粗分段落；max_sections 是段数上限，至少为 1。"""
    bad = _missing()
    if bad:
        return bad
    if (
        isinstance(max_sections, bool)
        or not isinstance(max_sections, (int, np.integer))
        or max_sections < 1
    ):
        return {"error": "参数错误：max_sections 必须是大于等于 1 的整数"}
    return _analyze_file(path, _sections_from_audio, int(max_sections))


def _analyze_file(path, analyzer, *args) -> dict:
    """统一读为单声道；汇总分析时也只解码一次。"""
    bad = _missing()
    if bad:
        return bad
    try:
        y, sr = librosa.load(str(path), sr=_SR, mono=True)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"读不出音频：{exc}"}
    return analyzer(y, sr, *args)


def _summary_from_audio(y, sr: int) -> dict:
    return {
        "duration": round(len(y) / sr, 1),
        "bpm": _bpm_from_audio(y, sr),
        "key": _key_from_audio(y, sr),
        "sections": _sections_from_audio(y, sr),
        "separation": {"error": "未实现：人声分离不在当前分析范围内"},
        "note": "各项独立估计；估不出的那一项单独报错。这套只给参考，不能当作制谱依据。",
    }


def analyze_song(path: str | Path) -> dict:
    """汇总时长、节拍、调性与段落；人声分离暂未实现。"""
    return _analyze_file(path, _summary_from_audio)
