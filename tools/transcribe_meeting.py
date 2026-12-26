#!/usr/bin/env python3
"""组会录音转文字（完全离线，录音不出本机）。

流程：PyAV 解码为 16 kHz 单声道 -> 在静音处切段（段与段首尾相接，不重叠、不丢样本）
-> 本地 Qwen3-ASR 权重逐批转写 -> 输出带时间戳的 Markdown 原文。

运行环境：/home/han.li/miniconda3/envs/qwen3-asr（需要 qwen_asr、torch、av、numpy）。
`--help` 不需要任何第三方包。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import List, Optional, Tuple

SAMPLE_RATE = 16000
DEFAULT_MODEL = Path("/mnt/workspace/users/han.li/models/Qwen--Qwen3-ASR-1.7B")
DEFAULT_GPU = 3
FRAME_SEC = 0.02  # 计算能量的帧长
SMOOTH_SEC = 0.3  # 能量平滑窗口，用来找成段的停顿而不是单个过零点
SILENCE_PEAK = 1e-3  # 整段峰值低于此值（约 -60 dBFS）视为静音，不送入模型


def decode_audio(path: Path):
    """用 PyAV 解码任意常见格式（mp3/m4a/wav/...）为 16 kHz 单声道 float32。"""
    import av
    import numpy as np

    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"文件里没有音频流：{path}")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(container.streams.audio[0]):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError(f"没有解码出任何音频样本：{path}")
    return np.concatenate(chunks).astype(np.float32)


def split_on_silence(
    wav, sr: int, min_sec: float, max_sec: float
) -> List[Tuple[int, int]]:
    """返回 [(起始样本, 结束样本)]，首尾相接覆盖整段音频。

    每一段在 [min_sec, max_sec] 范围内挑平滑能量最低处切开；没有明显停顿时，
    切点退化为该范围内相对最安静的位置。最后一段可以短于 min_sec。
    """
    import numpy as np

    if not 0 < min_sec < max_sec:
        raise ValueError("要求 0 < 最短段长 < 最长段长。")
    total = len(wav)
    hop = max(1, int(FRAME_SEC * sr))
    n_frames = total // hop
    energy = np.zeros(n_frames, dtype=np.float64)
    if n_frames:
        frames = np.asarray(wav[: n_frames * hop], dtype=np.float64).reshape(n_frames, hop)
        energy = np.sqrt(np.mean(frames**2, axis=1))
        win = min(n_frames, max(1, int(round(SMOOTH_SEC / FRAME_SEC))))
        energy = np.convolve(energy, np.ones(win) / win, mode="same")

    max_len = int(max_sec * sr)
    min_len = int(min_sec * sr)
    segments: List[Tuple[int, int]] = []
    start = 0
    while total - start > max_len:
        lo = (start + min_len) // hop
        hi = min((start + max_len) // hop, n_frames)
        if hi > lo:
            # 能量相同时取靠后的位置，避免在长静音里切出很多短段
            window = energy[lo:hi]
            best = len(window) - 1 - int(np.argmin(window[::-1]))
            cut = (lo + best) * hop + hop // 2
        else:
            cut = start + max_len
        cut = max(start + 1, min(cut, start + max_len))
        segments.append((start, cut))
        start = cut
    if total > start:
        segments.append((start, total))
    return segments


def check_coverage(segments: List[Tuple[int, int]], total: int) -> None:
    """确认分段首尾相接、完整覆盖，否则直接报错。"""
    pos = 0
    for start, end in segments:
        if start != pos or end <= start:
            raise RuntimeError(f"分段不连续：期望从样本 {pos} 开始，实际为 ({start}, {end})")
        pos = end
    if pos != total:
        raise RuntimeError(f"分段没有覆盖到结尾：{pos} != {total}")


def format_ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def render_markdown(
    meeting_date: str,
    source_name: str,
    duration: float,
    records: List[dict],
    model_name: str,
) -> str:
    day = datetime.strptime(meeting_date, "%Y-%m-%d")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    mmdd = day.strftime("%m%d")
    n_silent = sum(1 for r in records if not r["text"])
    lines = [
        f"# {mmdd}-01 组会原文（自动语音转写，未修改）",
        "",
        f"- **组会日期**：{meeting_date}",
        f"- **来源**：{today} 用本机 {model_name} 离线转写录音 `{source_name}`，"
        "以下内容逐字保留，包括转写错误",
        f"- **对应文件**：中文版 `{mmdd}-02-组会中文版.md`，纪要 `{mmdd}-03-组会纪要.md`",
        f"- **覆盖范围**：音频总长 {format_ts(duration)}，共 {len(records)} 段，首尾相接无缺口；"
        f"其中无文字的段 {n_silent} 个",
        "",
        "---",
        "",
    ]
    for r in records:
        text = r["text"] if r["text"] else "〔无语音〕"
        lines.append(f"**[{format_ts(r['start'])} – {format_ts(r['end'])}]** {text}")
        lines.append("")
    return "\n".join(lines)


def check_gpu(gpu: int, need_gb: float) -> str:
    """加载模型前查看目标卡的显存和己方进程数，不满足规则就拒绝。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import getpass

    import gpu_status

    host = socket.gethostname()
    result = gpu_status.query_host(
        host,
        current_user=os.environ.get("USER") or getpass.getuser(),
        need_gb=need_gb,
        timeout=20,
        local_hostname=host,
    )
    if not result.ok:
        raise RuntimeError(f"无法查询本机显卡：{result.error}")
    for info in result.gpus:
        if info.index == gpu:
            summary = (
                f"GPU {gpu}：剩余 {info.mem_free_mib / 1024:.1f} GB，"
                f"己方进程 {info.own_procs}，他人进程 {info.other_procs}"
            )
            if not info.can_launch:
                raise RuntimeError(f"{summary}；不能放任务：{info.reason}")
            return summary
    raise RuntimeError(f"本机没有编号为 {gpu} 的 GPU。")


def load_model(model_dir: Path, batch_size: int):
    # 必须在导入 torch / transformers 之前设置：禁止联网和遥测
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "VLLM_NO_USAGE_STATS"):
        os.environ[key] = "1"
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.cuda.is_available():
        raise RuntimeError("当前环境看不到 GPU。")
    return Qwen3ASRModel.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=batch_size,
        max_new_tokens=1024,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe_meeting.py",
        description="组会录音离线转写：按静音分段，输出带时间戳的 Markdown 原文。录音不上传到任何外部服务。",
        epilog=(
            "示例：\n"
            "  PY=/home/han.li/miniconda3/envs/qwen3-asr/bin/python\n"
            "  $PY tools/transcribe_meeting.py 0120.m4a -o 0120-01-组会原文.md --meeting-date 2027-01-20\n"
            "  $PY tools/transcribe_meeting.py 0120.m4a --dry-run   # 只解码和分段，不用显卡\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("audio", type=Path, help="本地音频文件（mp3、m4a、wav 等）。")
    parser.add_argument("-o", "--output", type=Path, help="输出 Markdown 路径；已存在时拒绝覆盖。")
    parser.add_argument("--meeting-date", help="组会日期 YYYY-MM-DD（默认：今天，JST）。")
    parser.add_argument("--segments-json", type=Path, help="另存分段明细 JSON；已存在时拒绝覆盖。")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"本地模型目录（默认：{DEFAULT_MODEL}）。")
    parser.add_argument("--gpu", type=int, default=DEFAULT_GPU, help=f"本机物理 GPU 编号（默认：{DEFAULT_GPU}）。")
    parser.add_argument("--need-gb", type=float, default=10.0, help="预计所需显存 GB（默认 10；另留 2 GB 余量）。")
    parser.add_argument("--batch-size", type=int, default=8, help="每批转写的段数（默认 8）。")
    parser.add_argument("--min-segment", type=float, default=15.0, help="最短段长秒数（默认 15）。")
    parser.add_argument("--max-segment", type=float, default=30.0, help="最长段长秒数（默认 30）。")
    parser.add_argument("--language", help="强制语言，如 English、Chinese（默认逐段自动判断，适合中英混讲）。")
    parser.add_argument("--context", default="", help="提示词/术语表，帮助识别专有名词。")
    parser.add_argument("--dry-run", action="store_true", help="只解码和分段并打印结果，不加载模型、不写文件。")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.audio.is_file():
        print(f"错误：找不到本地音频文件：{args.audio}", file=sys.stderr)
        return 1
    if not args.dry_run:
        if args.output is None:
            print("错误：必须用 -o 指定输出文件（或使用 --dry-run）。", file=sys.stderr)
            return 2
        for path in (args.output, args.segments_json):
            if path is not None and path.exists():
                print(f"错误：拒绝覆盖，文件已存在：{path}", file=sys.stderr)
                return 1
        if not (args.model / "config.json").is_file():
            print(f"错误：本地模型目录不完整（缺少 config.json）：{args.model}", file=sys.stderr)
            return 1
    if args.batch_size < 1:
        print("错误：--batch-size 必须是正整数。", file=sys.stderr)
        return 2

    jst_today = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    meeting_date = args.meeting_date or jst_today
    try:
        datetime.strptime(meeting_date, "%Y-%m-%d")
        t0 = time.time()
        wav = decode_audio(args.audio)
        segments = split_on_silence(wav, SAMPLE_RATE, args.min_segment, args.max_segment)
        check_coverage(segments, len(wav))
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    duration = len(wav) / SAMPLE_RATE
    lengths = [(e - s) / SAMPLE_RATE for s, e in segments]
    print(
        f"音频时长 {format_ts(duration)}，分成 {len(segments)} 段"
        f"（最短 {min(lengths):.2f}s，最长 {max(lengths):.2f}s），解码与分段用时 {time.time() - t0:.1f}s",
        flush=True,
    )
    if args.dry_run:
        for i, (s, e) in enumerate(segments):
            print(f"  {i:4d}  {format_ts(s / SAMPLE_RATE)} – {format_ts(e / SAMPLE_RATE)}")
        return 0

    try:
        print(check_gpu(args.gpu, args.need_gb), flush=True)
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        t0 = time.time()
        model = load_model(args.model, args.batch_size)
        print(f"模型加载用时 {time.time() - t0:.1f}s", flush=True)

        records = [
            {"start": s / SAMPLE_RATE, "end": e / SAMPLE_RATE, "language": "", "text": ""}
            for s, e in segments
        ]
        voiced = [i for i, (s, e) in enumerate(segments) if float(abs(wav[s:e]).max()) >= SILENCE_PEAK]
        t0 = time.time()
        for b in range(0, len(voiced), args.batch_size):
            batch = voiced[b : b + args.batch_size]
            results = model.transcribe(
                audio=[(wav[segments[i][0] : segments[i][1]], SAMPLE_RATE) for i in batch],
                context=args.context,
                language=args.language,
            )
            if len(results) != len(batch):
                raise RuntimeError(f"模型返回 {len(results)} 条结果，应为 {len(batch)} 条。")
            for i, res in zip(batch, results):
                records[i]["language"] = res.language
                records[i]["text"] = " ".join(res.text.split())
            print(f"  已转写 {b + len(batch)}/{len(voiced)} 段", flush=True)
        print(f"转写用时 {time.time() - t0:.1f}s", flush=True)

        markdown = render_markdown(meeting_date, args.audio.name, duration, records, args.model.name)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "x", encoding="utf-8") as f:
            f.write(markdown)
        if args.segments_json is not None:
            args.segments_json.parent.mkdir(parents=True, exist_ok=True)
            with open(args.segments_json, "x", encoding="utf-8") as f:
                json.dump(
                    {"duration_sec": duration, "segments": records},
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    n_empty = sum(1 for r in records if not r["text"])
    print(f"完成：{args.output}（{len(records)} 段，无文字 {n_empty} 段）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
