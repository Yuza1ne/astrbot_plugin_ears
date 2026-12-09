"""音频统计：响度、低电平区间、粗略人声占比、语速。

思路参照 dsh-better-ears（Destinhue）与 dsh-soundtry（CixiSVesper）：
- 统计全部本地算，不上传音频；
- 报告先说明「哪里不可信」，再给数字。

注意：这里的量与「语义」不同——
- LUFS 是门控综合响度，不是对白响度；
- silencedetect 测的是低电平，不是「没人说话」；
- 能量 + 零穿越率只能粗估人声活动，不能可靠地区分说话、音乐和噪声。
"""

from __future__ import annotations

import asyncio
import re
import wave
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

SILENCE_DB = -35
SILENCE_MIN = 0.6


async def _run(cmd: list[str], timeout: float = 600) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()  # kill 之后要 wait，否则留僵尸
        return 1, ""
    return proc.returncode or 0, (err or b"").decode("utf-8", "replace") + (
        out or b""
    ).decode("utf-8", "replace")


async def loudness(ffmpeg: str, wav: Path) -> dict:
    """整体响度（LUFS）与真峰值（dBTP）。"""
    code, log = await _run(
        [
            ffmpeg, "-hide_banner", "-nostats", "-i", str(wav),
            "-af", "ebur128=peak=true", "-f", "null", "-",
        ]
    )
    if code != 0:
        return {"error": "ebur128 失败"}
    lufs = dbtp = None
    # 只取 Summary 段，避免把过程值当成最终值
    idx = log.rfind("Summary:")
    tail = log[idx:] if idx >= 0 else log
    m = re.search(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", tail)
    if m:
        lufs = float(m.group(1))
    p = re.search(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", tail)
    if p:
        dbtp = float(p.group(1))
    return {"lufs": lufs, "dbtp": dbtp}


async def silences(ffmpeg: str, wav: Path, duration: float | None = None) -> list[dict]:
    """低电平区间。按日志顺序配对，尾段用已知终点补闭。"""
    code, log = await _run(
        [
            ffmpeg, "-hide_banner", "-nostats", "-i", str(wav),
            "-af", f"silencedetect=noise={SILENCE_DB}dB:d={SILENCE_MIN}",
            "-f", "null", "-",
        ]
    )
    if code != 0:
        raise RuntimeError("silencedetect 失败")
    out: list[dict] = []
    open_start: float | None = None
    for line in log.splitlines():
        m = re.search(r"silence_start:\s*(-?\d+(?:\.\d+)?)", line)
        if m:
            open_start = float(m.group(1))
            continue
        m = re.search(r"silence_end:\s*(-?\d+(?:\.\d+)?)", line)
        if m and open_start is not None:
            end = float(m.group(1))
            out.append({"start": open_start, "end": end, "dur": max(0.0, end - open_start)})
            open_start = None
    if open_start is not None and duration:
        out.append({"start": open_start, "end": duration, "dur": max(0.0, duration - open_start)})
    return out


def rough_voice_ratio(wav: Path) -> float | None:
    """16kHz 单声道 PCM：25ms 帧、10ms 帧移，返回疑似人声时长占比。"""
    if np is None:
        return None

    frame, hop = 400, 160
    with wave.open(str(wav), "rb") as src:
        if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (16000, 1, 2):
            raise ValueError("粗 VAD 需要 16kHz 单声道 16bit PCM")
        total = src.getnframes()
        if not total:
            return None

        # 分批读，保留下一批所需的重叠部分，不把长音频展开成一个大帧矩阵。
        carry = np.empty(0, dtype=np.float32)
        voiced = pos = 0
        while pos < total:
            count = min(1024, (total - pos + hop - 1) // hop)
            needed = (count - 1) * hop + frame
            raw = src.readframes(needed - carry.size)
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            buf = np.concatenate((carry, samples))
            if buf.size < needed:
                buf = np.pad(buf, (0, needed - buf.size))

            frames = np.lib.stride_tricks.sliding_window_view(buf, frame)[::hop]
            energy = np.mean(frames * frames, axis=1)
            signs = frames < 0
            zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
            # 经验阈值，不是训练出的分类器：约 -45 dBFS 以上且过零率适中。
            active = (energy >= 10 ** (-45 / 10)) & (zcr >= 0.005) & (zcr <= 0.35)

            # 每帧只代表一个帧移；末帧按剩余真实采样点计时，不计补零。
            weights = np.minimum(hop, total - pos - np.arange(count) * hop)
            voiced += int(weights[active].sum())
            pos += count * hop
            carry = buf[count * hop:]
    return voiced / total


def speech_rate(chars: int, total_seconds: float, silence_seconds: float | None) -> dict:
    """语速仍按「非低电平时长」算，不把粗 VAD 当成真实对白时长。"""
    if total_seconds <= 0:
        return {"chars": chars, "chars_per_min": None, "note": "时长未知，不可估"}
    if silence_seconds is None:
        return {"chars": chars, "chars_per_min": None, "note": "低电平统计失败，不可估"}
    silence_seconds = max(0.0, min(silence_seconds, total_seconds))
    speaking = total_seconds - silence_seconds
    result = {
        "chars": chars,
        "chars_per_min": None,
        "silence_ratio": silence_seconds / total_seconds,
    }
    if speaking < 1.0:
        result["note"] = "非低电平时长不足 1 秒，语速不可估"
    elif chars:
        result.update(
            speaking_seconds=round(speaking, 1),
            chars_per_min=round(chars / speaking * 60, 1),
        )
    else:
        result["note"] = "没有转写文字，语速不可估"
    return result



def _mmss(sec: float) -> str:
    """秒 → mm:ss，用于报告里的人类可读时间。"""
    total = int(round(max(0.0, sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"

def report(
    loud: dict,
    gaps: list[dict],
    rate: dict,
    duration: float,
    window: tuple[float, float] | None = None,
    voice_ratio: float | None = None,
) -> str:
    """照 better-ears 的风格：先说不可信的地方，再给数字。"""
    lines = ["【声音概况】"]
    if window:
        a, b = window
        lines.append(f"· 统计区间：{_mmss(a)} – {_mmss(b)}（本次转写区间）")

    caveats = ["低电平不等于没人说话；伴奏会盖住停顿，影响语速估算"]
    if voice_ratio is not None:
        caveats.append("人声占比只是能量和零穿越率的粗估，音乐、噪声也可能被算作人声")
    if rate.get("chars_per_min") and rate["chars_per_min"] > 420:
        caveats.append("语速偏快，转写可能有吞字")
    lines.append("· 先说不准的地方：" + "；".join(caveats))

    if loud.get("lufs") is not None:
        parts = [f"{loud['lufs']:.1f} LUFS"]
        if loud.get("dbtp") is not None:
            parts.append(f"真峰值 {loud['dbtp']:.1f} dBTP")
        lines.append("· 响度：" + "，".join(parts))
    elif loud.get("error"):
        lines.append("· 响度：测不出来（ebur128 失败）")

    if rate.get("silence_ratio") is not None:
        lines.append(f"· 低电平时长占比：{rate['silence_ratio']:.1%}")
    if voice_ratio is not None:
        lines.append(f"· 有人声的时长占比（粗估）：{voice_ratio:.1%}")
    else:
        reason = "未安装 numpy" if np is None else "粗 VAD 无结果"
        lines.append(f"· 人声占比：未估算（{reason}）；低电平占比不能替代人声占比")

    if rate.get("chars_per_min") is not None:
        lines.append(
            f"· 语速：{rate['chars_per_min']:.0f} 字/分，"
            f"按非低电平时长 {rate['speaking_seconds']} 秒估算"
        )
    elif rate.get("note"):
        lines.append(f"· 语速：{rate['note']}")

    if gaps:
        top = sorted(gaps, key=lambda g: -g["dur"])[:3]
        lines.append(
            "· 最长低电平段：" + "、".join(f"{g['start']:.0f}s 处 {g['dur']:.1f} 秒" for g in top)
        )
    return "\n".join(lines)
