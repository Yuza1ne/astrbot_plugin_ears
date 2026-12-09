"""耳朵：把视频/音频里的说话转成文字。

DeepSeek ASR（POST /v1/tools/asr）的限制：
- 只收 16 位 PCM WAV 或 Ogg Opus
- 单次最长 120 秒、8 MiB
所以长音频必须切段。这里按 110 秒切，留一点余量。

计费按音频时长，0.39 元/小时（限时五折价）。
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

from astrbot.api import llm_tool, logger
from astrbot.api.event import AstrMessageEvent
from astrbot.api.star import Context, Star

from .audio_stats import loudness, report as audio_report, rough_voice_ratio, silences, speech_rate

try:  # 音乐分析是可选的，缺 librosa 就让 hear_video 报「缺依赖」而不是崩掉
    from .music_stats import analyze_song
except Exception:  # noqa: BLE001
    analyze_song = None

import sys

TOOL_NAME = "hear_video"
DEFAULT_TOOLS_DIR = Path(r"C:\Users\FattyFish\Desktop\Yuzaine\tools")
RUNS_DIR = Path(__file__).parent / "data" / "runs"
ASR_URL = "https://api.deepseek.com/v1/tools/asr"
CHUNK_SECONDS = 110


def _exe(tools_dir: Path, name: str) -> str:
    for candidate in (tools_dir / name, tools_dir / f"{name}.exe"):
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"找不到 {name}")


async def _run(cmd: list[str], timeout: float = 1800) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 1, "命令超时"
    return proc.returncode or 0, (out or b"").decode("utf-8", "replace")


def _fmt(sec: float) -> str:
    """mm:ss；不足一秒的部分四舍五入掉，别把 91.068687 摆给人看。"""
    total = int(round(max(0.0, sec)))
    minutes, seconds = divmod(total, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _interval(start: float, end: float) -> str:
    return f"[{_fmt(start)}–{_fmt(end)}]"


def _asr_post(path: Path, api_key: str, timeout: float = 120) -> str:
    boundary = "----yuzaine" + uuid.uuid4().hex
    data = path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        ASR_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    # 保持默认 TLS 校验：关掉证书验证会让音频和 key 一起暴露
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8", "replace"))
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise ValueError("ASR 响应缺少有效的 text 字段")
    return payload["text"].strip()


async def _separate_vocals(scope: Path, work: Path) -> Path | None:
    """用 demucs 分离人声；失败或没装就返回 None（不阻断主流程）。

    CPU 上大约 1.2 秒音频/秒（90 秒的歌要 1.5 分钟），只在 music=True 时启用。
    """
    out_dir = work / "sep"
    out_dir.mkdir(parents=True, exist_ok=True)
    code, log = await _run(
        [
            sys.executable, "-m", "demucs", "--two-stems=vocals",
            "-n", "htdemucs", "-o", str(out_dir), str(scope),
        ],
        timeout=1800,
    )
    found = list(out_dir.rglob("vocals.wav"))
    if not found:
        logger.warning(f"[ears] demucs 没产出 vocals.wav；日志尾部：{log[-300:]}")
        return None
    return found[0]


class Ears(Star):
    def __init__(self, context: Context, config: dict | None = None):
        super().__init__(context)
        self.config = config or {}
        self.tools_dir = Path(self.config.get("tools_dir") or DEFAULT_TOOLS_DIR)

    @llm_tool(name=TOOL_NAME)
    async def hear_video(
        self,
        event: AstrMessageEvent,
        source: str,
        api_key: str = "",
        max_minutes: int = 30,
        music: bool = False,
    ) -> str:
        """听一个视频或音频，把里面的说话转成带块级时间区间的文字。

        用于理解「说了什么」；画面另外用 watch_video 看。本地路径或网页链接都行。

        Args:
            source(string): 本地音视频绝对路径，或网页视频链接。
            api_key(string): DeepSeek API Key；留空则读插件配置。
            max_minutes(number): 最多转写多少分钟，默认 30，防止一次烧太多。
            music(bool): 是否额外做音乐分析和人声分离。
                什么时候开：歌、MV、带 BGM 的短视频、想扒节拍调性时。
                什么时候别开：纯口播、课堂录音、语音消息——分离在 CPU 上要约 1.2 秒/秒音频，白白等待。
                开了会先用 demucs 分离人声，转写与静音统计改用干净人声，节拍调性仍用原曲。
        """
        key = (api_key or self.config.get("api_key") or "").strip()
        if not key:
            return "缺 API Key：在插件配置里填 api_key，或调用时传进来。"

        try:
            ffmpeg = _exe(self.tools_dir, "ffmpeg")
            ffprobe = _exe(self.tools_dir, "ffprobe")
        except FileNotFoundError as exc:
            return f"没装好工具：{exc}"

        try:
            work = RUNS_DIR / uuid.uuid4().hex[:12]
            work.mkdir(parents=True, exist_ok=True)
            if re.match(r"^https?://", source.strip(), re.I):
                ytdlp = _exe(self.tools_dir, "yt-dlp")
                code, out = await _run(
                    [
                        ytdlp, "-f", "bestaudio/best", "--no-playlist",
                        "-x", "--audio-format", "wav", "-o", str(work / "src.%(ext)s"),
                        source.strip(),
                    ],
                    timeout=1800,
                )
                found = sorted(work.glob("src.*"))
                if code != 0 or not found:
                    return f"音频没抓下来。{out[-300:]}"
                media = found[0]
            else:
                media = Path(source.strip().strip('"'))
                if not media.exists():
                    return f"找不到这个文件：{media}"

            # 统一成 16k 单声道 16bit
            wav = work / "audio.wav"
            code, out = await _run(
                [
                    ffmpeg, "-y", "-i", str(media), "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", str(wav),
                ],
                timeout=1800,
            )
            if code != 0 or not wav.exists():
                return f"抽音轨失败。{out[-300:]}"

            # 时长
            code, out = await _run(
                [
                    ffprobe, "-v", "error", "-show_entries", "format=duration",
                    "-of", "default=nw=1:nk=1", str(wav),
                ],
                timeout=120,
            )
            try:
                duration = float(out.strip().splitlines()[0])
            except (IndexError, ValueError):
                duration = 0.0

            limit = max(1, int(max_minutes or 30)) * 60
            total = min(duration, limit) if duration > 0 else limit

            # 先裁出「实际要转写的那一段」——统计和切块都只认它，
            # 免得标题写 30:00、低电平和响度却统计整段 40 分钟。
            scope = work / "scope.wav"
            code, out = await _run(
                [
                    ffmpeg, "-y", "-i", str(wav), "-t", f"{total:.6f}",
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(scope),
                ],
                timeout=1800,
            )
            if code != 0 or not scope.exists():
                return f"裁取转写区间失败。{out[-300:]}"
            # 以裁后文件的真实采样数定末块终点，不把时长上限当作实际时长。
            with wave.open(str(scope), "rb") as src:
                total = src.getnframes() / src.getframerate()
            if total <= 0:
                return "裁取的转写区间为空。"
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[ears] 出错：{exc}")
            return f"出错了：{exc}"

        try:
            # music=True 时先分离人声：转写和 VAD 都用干净人声，音乐只留给节拍/调性
            asr_src = scope
            sep_note = ""
            if music:
                vocals = await _separate_vocals(scope, work)
                if vocals is not None:
                    asr_src = vocals
                    sep_note = "（已用人声分离后的音轨）"
                else:
                    sep_note = "（demucs 没跑起来，退回原音轨）"

            lines: list[str] = []
            failures: list[str] = []
            chars = idx = 0
            cursor = 0.0
            time_note = "时间说明：[起点–终点] 是整块音频的区间，不是句级时间戳。"

            while cursor < total:
                end = min(cursor + CHUNK_SECONDS, total)
                span = _interval(cursor, end)
                chunk = work / f"c{idx:03d}.wav"
                stage = "切块"
                try:
                    code, out = await _run(
                        [
                            ffmpeg, "-y", "-ss", f"{cursor:.6f}", "-i", str(asr_src),
                            "-t", f"{end - cursor:.6f}", "-ac", "1", "-ar", "16000",
                            "-c:a", "pcm_s16le", str(chunk),
                        ],
                        timeout=600,
                    )
                    if code != 0 or not chunk.exists():
                        raise RuntimeError(out[-300:] or "没有生成块文件")
                    with wave.open(str(chunk), "rb") as src:
                        frames = src.getnframes()
                        rate_hz = src.getframerate() or 16000
                        if not frames:
                            raise ValueError("块文件没有音频采样")
                        # 用真实帧数算终点，别拿计划区间冒充（审查第二轮第 2 条）
                        real_end = min(cursor + frames / rate_hz, total)
                        span = _interval(cursor, real_end)

                    stage = "转写"
                    text = await asyncio.to_thread(_asr_post, chunk, key)
                except Exception as exc:  # noqa: BLE001
                    reason = f"HTTP {exc.code}：{exc.reason}" if isinstance(
                        exc, urllib.error.HTTPError
                    ) else str(exc)
                    failures.append(f"第 {idx + 1} 块 {span}｜{stage}失败：{reason}")
                    lines.append(f"{span} （第 {idx + 1} 块失败，已跳过）")
                    cursor = end
                    idx += 1
                    continue

                # 空文本也是已完成的块；占位说明和时间标签都不计入语速。
                lines.append(f"{span} {text or '（未识别到文字）'}")
                chars += len(text)
                cursor = end
                idx += 1
                try:
                    chunk.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning(f"[ears] 临时块文件未删除：{exc}")

            # 声学统计只算这条区间（本地，不上传）。中断时不拿全段算部分语速。
            try:
                loud = await loudness(ffmpeg, asr_src)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[ears] 响度统计失败：{exc}")
                loud = {"error": "ebur128 失败"}

            try:
                gaps = await silences(ffmpeg, asr_src, duration=total)
                silence_seconds = sum(g["dur"] for g in gaps)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[ears] 低电平统计失败：{exc}")
                gaps, silence_seconds = [], None

            try:
                voice_ratio = await asyncio.to_thread(rough_voice_ratio, asr_src)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[ears] 粗 VAD 失败：{exc}")
                voice_ratio = None

            rate = speech_rate(chars, total, silence_seconds)
            stats = audio_report(
                loud, gaps, rate, total, window=(0.0, total), voice_ratio=voice_ratio
            )
            head = f"音频转写完成｜时长 {_fmt(total)}｜{idx} 块{sep_note}"
            if failures:
                head += f"｜{len(failures)} 块失败：\n" + "\n".join(f"· {x}" for x in failures)
            music_block = ""
            if music:
                if analyze_song is None:
                    music_block = "\n\n【音乐分析】没装 librosa，跳过（pip install numpy soundfile librosa）"
                else:
                    try:
                        m = await asyncio.to_thread(analyze_song, str(scope))
                        if m.get("error"):
                            music_block = f"\n\n【音乐分析】{m['error']}"
                        else:
                            b = m.get("bpm", {})
                            k = m.get("key", {})
                            secs = m.get("sections", {}).get("sections", [])
                            parts = []
                            if b.get("bpm"):
                                parts.append(f"速度 {b['bpm']} BPM（半速 {b.get('bpm_half')} / 倍速 {b.get('bpm_double')}）")
                            if k.get("key"):
                                parts.append(f"调性 {k['key']}")
                            if secs:
                                parts.append("段落 " + "、".join(f"{s['start']:.0f}–{s['end']:.0f}s" for s in secs))
                            notes = [x for x in (b.get("note"), k.get("note"), m.get("note")) if x]
                            music_block = "\n\n【音乐分析】" + "；".join(parts)
                            if notes:
                                music_block += "\n" + "\n".join(f"· {n}" for n in notes)
                    except Exception as exc:  # noqa: BLE001
                        music_block = f"\n\n【音乐分析】失败：{exc}"

            return stats + music_block + "\n\n" + head + "\n" + time_note + "\n\n" + "\n".join(lines)
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[ears] 出错：{exc}")
            return f"出错了：{exc}"
        finally:
            # 成功、失败、提前返回都清；否则整份音轨会一直留在盘上（审查第二轮第 3 条）
            shutil.rmtree(work, ignore_errors=True)
