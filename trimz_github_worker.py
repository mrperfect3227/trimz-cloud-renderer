#!/usr/bin/env python3
"""Stateless GitHub Actions worker for Trimz 22-layer compilation rendering."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ffprobe_info(path: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,codec_name,duration,width,height,r_frame_rate,sample_rate",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def lufs(path: Path, a: float | None = None, b: float | None = None) -> float | None:
    cmd = ["ffmpeg", "-v", "info"]
    if a is not None and b is not None:
        cmd += ["-ss", str(a), "-t", str(b - a)]
    cmd += ["-i", str(path), "-af", "loudnorm=I=-14:TP=-1:print_format=json", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    m = re.search(r'"input_i"\s*:\s*"?(-?[\d.]+)', err)
    return float(m.group(1)) if m else None


def esc_path(p: Path | str) -> str:
    return str(p).replace("\\", "/").replace(":", "\\:")


def fmt_ass(sec: float) -> str:
    sec = max(0.0, sec)
    cs = int(round(sec * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def wrap_lines(words_list: list[str], max_chars: int = 38) -> str:
    lines, cur = [], []
    for w in words_list:
        if sum(len(x) + 1 for x in cur) + len(w) > max_chars and cur:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return r"\N".join(lines[:2])


def run_worker(job_dir: Path, work_dir: Path, out_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    series_title = meta["series_title"]
    series_slug = meta["series_slug"]
    part_num = int(meta["part_num"])
    ep_start = int(meta["ep_start"])
    ep_end = int(meta["ep_end"])
    speed = float(meta.get("speed", 1.04))
    bgm_ratio = float(meta.get("bgm_ratio", 0.20))

    log(f"=== Trimz 22-Layer GitHub Worker: {series_title} Part {part_num} (Ep {ep_start}-{ep_end}) ===")

    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if not os.path.exists(font):
        font = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
    assert os.path.exists(font), "Bold font missing"

    ep_files = []
    bgm_file = None
    for root, _, files in os.walk(job_dir):
        for f in files:
            p = Path(root) / f
            if f.lower().endswith((".mp4", ".mkv")):
                m = re.search(r"ep(\d+)", f, re.I)
                idx = int(m.group(1)) if m else 9999
                ep_files.append((idx, p))
            elif f.lower().endswith(".mp3") and bgm_file is None:
                bgm_file = p

    ep_files.sort(key=lambda x: x[0])
    # Zero-upload mode: download episode MP4s directly on GitHub's gigabit network if not bundled
    if not ep_files and meta.get("episode_urls"):
        import urllib.request
        from concurrent.futures import ThreadPoolExecutor

        dl_dir = work_dir / "dl_clips"
        dl_dir.mkdir(parents=True, exist_ok=True)
        ep_items = list(meta["episode_urls"])
        log(f"[zero-upload] Downloading {len(ep_items)} episode clips directly from CDN in parallel...")

        def _fetch_ep(item):
            ep_num = int(item["ep"])
            ep_url = str(item["url"])
            dest = dl_dir / f"ep{ep_num:03d}_raw.mp4"
            last_err = None
            for attempt in range(1, 5):
                try:
                    req = urllib.request.Request(
                        ep_url,
                        headers={"User-Agent": "Mozilla/5.0 Chrome/131.0", "Referer": "https://trimz.tv/"},
                    )
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        data = resp.read()
                    if len(data) < 50_000:
                        raise ValueError(f"ep{ep_num} too small ({len(data)} B)")
                    dest.write_bytes(data)
                    return (ep_num, dest)
                except Exception as exc:
                    last_err = exc
                    time.sleep(2 * attempt)
            raise RuntimeError(f"CDN download failed for ep{ep_num}: {last_err}")

        t_dl = time.time()
        with ThreadPoolExecutor(max_workers=6) as pool:
            ep_files = sorted(pool.map(_fetch_ep, ep_items), key=lambda x: x[0])
        total_mb = sum(p.stat().st_size for _, p in ep_files) / (1024 * 1024)
        log(f"[zero-upload] Downloaded {len(ep_files)} clips ({total_mb:.1f} MB) in {time.time() - t_dl:.1f}s")

    ep_paths = [p for _, p in ep_files]
    log(f"[input] {len(ep_paths)} episode clips found | BGM={bgm_file}")
    assert len(ep_paths) > 0, "No episode MP4s found in job_dir"

    # 1. Merge sequential episodes
    merged_raw = work_dir / "merged_raw.mp4"
    total_raw_dur = 0.0
    filter_inputs = []
    concat_chains = []
    for i, ep_path in enumerate(ep_paths):
        info = ffprobe_info(ep_path)
        dur = float(info["format"]["duration"])
        total_raw_dur += dur
        filter_inputs += ["-i", str(ep_path)]
        concat_chains.append(
            f"[{i}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
            f"pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps=24,format=yuv420p[v{i}];"
            f"[{i}:a]aresample=48000:async=1,aformat=sample_fmts=fltp:channel_layouts=stereo[a{i}]"
        )

    v_refs = "".join(f"[v{i}][a{i}]" for i in range(len(ep_paths)))
    fc = ";".join(concat_chains) + f";{v_refs}concat=n={len(ep_paths)}:v=1:a=1[vm][am]"
    fc_file = work_dir / "merge_fc.txt"
    fc_file.write_text(fc, encoding="utf-8")

    t0 = time.time()
    cmd = [
        "ffmpeg", "-y", "-v", "error", *filter_inputs,
        "-filter_complex_script", str(fc_file),
        "-map", "[vm]", "-map", "[am]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        str(merged_raw),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"Merge failed: {r.stderr[-600:]}"
    merged_dur = float(ffprobe_info(merged_raw)["format"]["duration"])
    log(f"[merge] {len(ep_paths)} episodes -> {merged_dur:.2f}s raw (sum={total_raw_dur:.2f}s) in {time.time()-t0:.1f}s")

    # 2. Extract audio & Demucs vocal isolation (CPU)
    audio_full = work_dir / "audio_full.wav"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(merged_raw),
        "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(audio_full),
    ], check=True)
    log(f"[audio] extracted {audio_full.stat().st_size/1e6:.1f} MB")

    t0 = time.time()
    dc = [
        sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
        "-d", "cpu", "--segment", "5", "--overlap", "0.1", "-j", "4",
        "-o", str(work_dir / "demucs"), str(audio_full),
    ]
    res = subprocess.run(dc, capture_output=True, text=True)
    assert res.returncode == 0, f"Demucs failed: {res.stderr[-500:]}"

    vocals = other = None
    for rt, _, fs in os.walk(work_dir / "demucs"):
        if "vocals.wav" in fs:
            vocals = Path(rt) / "vocals.wav"
        if "no_vocals.wav" in fs:
            other = Path(rt) / "no_vocals.wav"
    assert vocals and other, "Demucs stems missing"
    log(f"[demucs] completed in {time.time()-t0:.1f}s")

    # Harmonic song/singing detection across vocals vs accompaniment
    sr2, nfft, hop = 22050, 4096, 512

    def load_f32(p: Path) -> np.ndarray:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(sr2), "-f", "f32le", "-"],
            capture_output=True, check=True,
        ).stdout
        return np.frombuffer(raw, dtype=np.float32).astype(np.float64)

    v = load_f32(vocals)
    inst = load_f32(other)
    n = min(len(v), len(inst))
    v, inst = v[:n], inst[:n]
    nf = 1 + (len(v) - nfft) // hop
    win = np.hanning(nfft)
    fv = np.lib.stride_tricks.as_strided(v, (nf, nfft), (v.strides[0] * hop, v.strides[0])) * win
    fi = np.lib.stride_tricks.as_strided(inst, (nf, nfft), (inst.strides[0] * hop, inst.strides[0])) * win
    tt = np.arange(nf) * hop / sr2

    V = np.abs(np.fft.rfft(fv, axis=1))
    fr = np.fft.rfftfreq(nfft, 1 / sr2)
    vr = np.sqrt((fv ** 2).sum(axis=1))
    ir = np.sqrt((fi ** 2).sum(axis=1))
    ratio = (ir + 1e-12) / (vr + 1e-12)
    band = (fr >= 70) & (fr <= 600)
    harm = V[:, band].max(axis=1) / (V[:, band].sum(axis=1) + 1e-12)
    flux = np.concatenate([[0.0], np.abs(np.diff(np.log1p(V[:, :3000]), axis=0)).sum(axis=1)])
    vdb = 20 * np.log10(np.sqrt((fv ** 2).mean(axis=1)) + 1e-12)
    floor = np.percentile(vdb, 20)

    voiced = vdb > floor
    sung = voiced & (harm >= 0.092) & (ratio >= 0.95) & (flux <= 165)
    wlen = int(0.5 * sr2 / hop)
    slide = int(0.1 * sr2 / hop)
    regs, cur = [], None
    for s in range(0, len(sung) - wlen, slide):
        e = s + wlen
        duty = sung[s:e].mean()
        if duty < 0.65:
            if cur:
                regs.append(cur)
                cur = None
            continue
        t0_r, t1_r = float(tt[s]), float(tt[e])
        if cur and t0_r - cur["end"] <= 0.30:
            cur["end"] = t1_r
        else:
            if cur:
                regs.append(cur)
            cur = {"start": round(t0_r, 2), "end": round(t1_r, 2)}
    if cur:
        regs.append(cur)

    mute = []
    for r in [x for x in regs if (x["end"] - x["start"]) >= 2.5]:
        s0, e0 = max(0.0, r["start"] - 0.15), min(merged_dur, r["end"] + 0.15)
        if mute and s0 <= mute[-1][1] + 0.10:
            mute[-1][1] = max(mute[-1][1], e0)
        else:
            mute.append([s0, e0])
    log(f"[song-mute] {len(mute)} singing/music regions detected ({sum(e-s for s,e in mute):.1f}s total)")

    af_voice = (
        "asetrate=46185,atempo=0.95484,atempo=1.04,"
        "equalizer=f=300:width_type=o:width=2:g=-2,"
        "equalizer=f=2500:width_type=o:width=1.5:g=3,"
        "highpass=f=70,lowpass=f=14000,volume=1.0,alimiter=limit=0.95"
    )
    if mute:
        expr = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in mute)
        af_voc_cmd = f"volume=0:enable='({expr})':eval=frame," + af_voice
    else:
        af_voc_cmd = af_voice

    voc_proc = work_dir / "vocals_processed_104.wav"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(vocals),
        "-af", af_voc_cmd, "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(voc_proc),
    ], check=True)
    log(f"[voice] processed 1.04x track ready ({voc_proc.stat().st_size/1e6:.1f} MB)")

    voice_lufs = lufs(voc_proc, 20.0, min(200.0, merged_dur / speed - 5.0))
    bgm_lufs = lufs(bgm_file) if bgm_file else None
    if voice_lufs and bgm_lufs:
        target = voice_lufs + 20 * math.log10(bgm_ratio)
        bgm_gain = round(10 ** ((target - bgm_lufs) / 20), 4)
        log(f"[bgm] voice={voice_lufs:.2f} LUFS | bgm={bgm_lufs:.2f} LUFS -> gain={bgm_gain} ({int(bgm_ratio*100)}% ratio)")
    else:
        bgm_gain = 0.20
        log(f"[bgm] fallback gain={bgm_gain}")

    # 3. Burned-in English ASS subtitles via faster-whisper (CPU int8)
    from faster_whisper import WhisperModel

    ass_file = work_dir / "subtitles_solo_style.ass"
    t_w0 = time.time()
    # Decode audio via ffmpeg -> 16 kHz mono float32 numpy array (bypasses PyAV metadata_errors mismatch completely)
    pcm_raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(voc_proc), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, check=True,
    ).stdout
    audio_np = np.frombuffer(pcm_raw, dtype=np.float32)

    wmodel = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=4)
    segments_gen, _ = wmodel.transcribe(
        audio_np,
        language="en",
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.55,
    )
    segs = []
    for seg in segments_gen:
        segs.append({
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text,
            "words": [
                {"word": w.word, "start": float(w.start), "end": float(w.end)}
                for w in (seg.words or [])
            ],
        })
    log(f"[whisper] transcribed {len(segs)} segments (word_timestamps=True) in {time.time()-t_w0:.1f}s")

    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,36,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2.5,1,2,45,45,575,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for seg in segs:
        words_meta = seg.get("words") or []
        if words_meta:
            chunk = []
            for wm in words_meta:
                wtxt = wm.get("word", "").strip()
                if not wtxt:
                    continue
                chunk.append(wm)
                if len(chunk) >= 7 or (wtxt.endswith((".", "!", "?")) and len(chunk) >= 3):
                    st = float(chunk[0]["start"])
                    en = max(st + 0.35, float(chunk[-1]["end"]))
                    txt = wrap_lines([c["word"].strip() for c in chunk])
                    events.append(f"Dialogue: 0,{fmt_ass(st)},{fmt_ass(en)},Default,,0,0,0,,{txt}")
                    chunk = []
            if chunk:
                st = float(chunk[0]["start"])
                en = max(st + 0.35, float(chunk[-1]["end"]))
                txt = wrap_lines([c["word"].strip() for c in chunk])
                events.append(f"Dialogue: 0,{fmt_ass(st)},{fmt_ass(en)},Default,,0,0,0,,{txt}")
        else:
            txt = seg.get("text", "").strip().replace("\n", " ")
            if not txt or len(txt) < 2:
                continue
            st = max(0.0, float(seg["start"]))
            en = max(st + 0.35, float(seg["end"]))
            events.append(f"Dialogue: 0,{fmt_ass(st)},{fmt_ass(en)},Default,,0,0,0,,{wrap_lines(txt.split())}")

    ass_file.write_text(ass_header + "\n".join(events) + "\n", encoding="utf-8")
    log(f"[whisper] wrote {len(events)} exact-word ASS subtitle cues -> {ass_file.name}")
    assert len(events) > 10, f"Too few Whisper subtitle cues generated ({len(events)})"

    # 4. 22-Layer Final Render (CPU libx264)
    font_esc = esc_path(font)
    ass_esc = esc_path(ass_file)
    fg_parts = [
        "[0:v]setpts=PTS/1.04",
        "fps=27",
        "hflip",
        "rotate=0.00524:c=black@0:ow=iw:oh=ih",
        "crop=w=in_w*0.92:h=in_h*0.92:x='(in_w-out_w)/2+5*sin(2*PI*t/60)':y='(in_h-out_h)/2+3*cos(2*PI*t/90)'",
        "eq=contrast=1.02:brightness=0.01:saturation=1.05",
        "noise=alls=2:allf=t+u",
        "scale=1080:-2:flags=lanczos",
        "pad=1080:1920:0:(oh-ih)/2:black",
    ]
    video_graph = (
        ",".join(fg_parts) + ","
        f"ass='{ass_esc}',"
        f"drawtext=text='Part {part_num}':fontfile='{font_esc}':fontsize=64:fontcolor=white:borderw=4:bordercolor=black:x=(w-text_w)/2:y=280,"
        f"drawtext=text='Follow for More >>':fontfile='{font_esc}':fontsize=48:fontcolor=0x1CB7FF:borderw=3:bordercolor=black:x=(w-text_w)/2:y=1540,"
        f"drawtext=text='MODERN ART':fontfile='{font_esc}':fontsize=28:fontcolor=white@0.45:borderw=1:bordercolor=black@0.4:x=w-text_w-36:y=36,"
        "crop=w=in_w*0.995:h=in_h*0.995:x='(in_w-out_w)/2+2*sin(2*PI*t/120)':y='(in_h-out_h)/2+1*cos(2*PI*t/180)',"
        "crop=w=in_w-2:h=in_h-2:x=1:y=1,"
        "scale=1080:1920:flags=lanczos,"
        "tblend=all_mode=average:all_opacity=0.03,"
        "unsharp=5:5:0.5:5:5:0.0,"
        "colorbalance=rs=0.005:gs=0.005:bs=0.005[vout]"
    )

    final_out = out_dir / f"{series_slug}_part_{part_num:02d}_22layer.mp4"
    if bgm_file and bgm_file.exists():
        fg = (
            f"{video_graph};"
            f"[2:a]volume={bgm_gain},extrastereo=m=1.15[bg_a];"
            f"[1:a][bg_a]amix=inputs=2:duration=first:dropout_transition=2,alimiter=limit=0.95[aout]"
        )
        inputs = ["-i", str(merged_raw), "-i", str(voc_proc), "-stream_loop", "-1", "-i", str(bgm_file)]
    else:
        fg = f"{video_graph};[1:a]alimiter=limit=0.95[aout]"
        inputs = ["-i", str(merged_raw), "-i", str(voc_proc)]

    fg_file = work_dir / "render_fc.txt"
    fg_file.write_text(fg, encoding="utf-8")

    t0 = time.time()
    cmd = [
        "ffmpeg", "-y", "-v", "error", *inputs,
        "-filter_complex_script", str(fg_file),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21",
        "-maxrate", "10M", "-bufsize", "20M",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-r", "27",
        "-map_metadata", "-1", "-map_chapters", "-1",
        "-movflags", "+faststart", str(final_out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"Final render failed: {r.stderr[-800:]}"
    log(f"[render] DONE in {time.time()-t0:.1f}s -> {final_out.name} ({final_out.stat().st_size/1e6:.1f} MB)")

    j = ffprobe_info(final_out)
    vs = [s for s in j["streams"] if s["codec_type"] == "video"][0]
    as_ = [s for s in j["streams"] if s["codec_type"] == "audio"][0]
    fmt_dur = float((j.get("format") or {}).get("duration") or 0.0)
    vd = float(vs.get("duration") or fmt_dur)
    ad = float(as_.get("duration") or fmt_dur)
    final_lufs = lufs(final_out)
    sync_ok = abs(vd - ad) < 1.0
    dur_ok = 480.0 <= vd <= 720.0

    report = {
        "series": series_title,
        "part": part_num,
        "episodes": f"{ep_start}-{ep_end}",
        "ep_start": ep_start,
        "ep_end": ep_end,
        "series_slug": series_slug,
        "video_file": final_out.name,
        "size_mb": round(final_out.stat().st_size / 1e6, 2),
        "video_duration_s": round(vd, 2),
        "audio_duration_s": round(ad, 2),
        "resolution": f"{vs['width']}x{vs['height']}",
        "fps": vs["r_frame_rate"],
        "video_codec": vs.get("codec_name", "h264"),
        "audio_codec": as_.get("codec_name", "aac"),
        "lufs": final_lufs,
        "sync_ok": sync_ok,
        "target_7_to_8_min_ok": dur_ok,
        "target_8_to_12_min_ok": dur_ok,
        "muted_song_regions": mute,
        "bgm_ratio": bgm_ratio,
        "bgm_gain": bgm_gain,
        "subtitle_cues": len(events),
    }
    (out_dir / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[qa] {json.dumps(report)}")
    assert sync_ok, f"A/V sync mismatch: {vd} vs {ad}"
    assert dur_ok, f"Duration outside 480-720 seconds: {vd}"

    sample_times = [12, int(vd * 0.5), int(vd - 15)]
    if events and segs:
        mid_seg = segs[len(segs) // 2]
        sample_times[1] = max(5, int((float(mid_seg["start"]) + float(mid_seg["end"])) / 2.0))

    for tag, ts in zip(["start", "mid", "end"], sample_times):
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-ss", str(ts), "-i", str(final_out),
            "-frames:v", "1", str(out_dir / f"qa_frame_{tag}.jpg"),
        ], check=True)

    shutil.rmtree(work_dir, ignore_errors=True)
    log("[qa] preview frames extracted & work dir cleaned")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    run_worker(Path(args.job_dir), Path(args.work_dir), Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
