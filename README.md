# 耳朵（astrbot_plugin_ears）

给 AstrBot 装一双「会算的耳朵」：把视频或音频里的声音转成带时间轴的文字，顺带报告响度、停顿、语速；歌的话还能给节拍、调性、段落。

## 来历（先说清楚）

**思路不是原创的。** 这个插件是把两个 dsh 插件的方法论搬到 Python / AstrBot 上重写：

- [dsh-better-ears](https://github.com/Destinhue/dsh-better-ears)：报告风格（先说不准的地方，再给数字）、七个工具的划分
- [dsh-soundtry](https://github.com/CixiSVesper/dsh-soundtry)：本地 DSP、诚实三态、人声分离用 MDN/ONNX 而不是 torch

代码是新写的：ffmpeg 负责取音轨与度量，DeepSeek ASR 负责转写，librosa 负责音乐分析。

## 能干什么

| 能力 | 怎么做 | 说明 |
|---|---|---|
| 转写 | DeepSeek `/v1/tools/asr`，按 110 秒切块 | 单次上限 120 秒 / 8 MiB，切块绕开 |
| 响度 | ffmpeg `ebur128=peak=true` | 报整体 LUFS 与真峰值 dBTP |
| 停顿 | ffmpeg `silencedetect`（−35 dB / 0.6 秒） | 这是**低电平**，不等于「没人说话」 |
| 语速 | 字数 ÷ 非低电平时长 | 分母无效时报「不可估」，不硬凑 |
| 人声占比 | 能量 + 零穿越率粗估 | 只是粗估，音乐也会被算成人声 |
| 音乐 | librosa：BPM（半速/倍速两候选）、调性、段落 | `music=True` 才跑 |

## 安装

1. 把目录丢进 `data/plugins/astrbot_plugin_ears`
2. 准备 `ffmpeg`、`ffprobe`、`yt-dlp`（Windows 静态包即可）
3. 需要音乐分析的话：`pip install numpy soundfile librosa`
4. 需要人声分离的话：`pip install torch demucs`（CPU 版 torch 约 2.5 GB）
5. 插件配置里填 `api_key`（DeepSeek）与 `tools_dir`
6. 重启 AstrBot

## 用法

模型会自己判断要不要调用：

- 纯口播 / 课堂录音 / 语音消息：直接调，`music` 保持 `False`
- 歌、MV、带 BGM 的短视频：`music=True`（会先做人声分离，CPU 上约 1.2 秒/秒音频）

## 代价

- **ASR 按量计费**：0.39 元/小时（限时五折），按音频时长算，精确到秒
- **人声分离很慢**：CPU 上 90 秒的歌要 1.5 分钟；有显卡另说
- **长音频会切块**：每块 110 秒，块级时间戳不是句级

## 已知限制

1. 静音检测是「低电平」，有持续伴奏时会把停顿盖住；
2. 人声占比是粗估，音乐、噪声都可能被算作人声；
3. 段落切分只按音色突变，不等于主歌/副歌；
4. BPM 有半速/倍速歧义，所以给了两个候选；
5. 调性只报全曲平均，转调会被平均掉；
6. 长音频的块级时间不是首句时间。

## 许可

MIT。参考的两个项目：dsh-better-ears 与 dsh-soundtry 各自遵循其原仓库许可，本仓库只借用了方法论，未复制其代码。

---

写于 2026-12-09，作者 Yuzaine。
