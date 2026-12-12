"""Story cut: a horizontal edit of N minutes, planned as a story, from long footage.

The clip pipeline finds 15-60 s moments to post one by one. A story cut keeps the
source's 16:9 frame and strings many shots into one video with a hook, a rise, a
climax near the end and a short resolution, mostly by cutting.

1. Read the footage cheaply: a frame every few seconds described by the vision
   model (what happens, text on screen, whether the frame is a menu, a desktop or
   a loading screen), the transcript, and loudness and motion per second.
2. The LLM reads that timeline once and plans the arc as a list of shots.
3. Code makes every cut land in a measured speech pause, drops frames the vision
   pass marked unusable, and ends the sound in a pause before the picture holds
   and fades out.
4. ffmpeg renders the shots at 1920x1080 and concatenates them.

A YouTube source is downloaded as a light copy for reading, and only the windows
around the chosen shots come in full quality (light_source.py).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
from pydantic import BaseModel

import llm_backend
import transcribe_backends
from ffmpeg_utils import METADATA_SCRUB, QUALITY, video_encode_args
from recut import transcript_words

MAX_ROWS = 720
FRAMES_PER_CALL = 8
MIN_PAUSE = 0.15
CUT_MARGIN = 0.1
SNAP_REACH = 2.5
MIN_SHOT = 1.5
SILENCE_DB = -50.0
END_HOLD = 2.0
FPS = 30
TRANSIENT = ("LLM server 429 ", "LLM server 500 ", "LLM server 502 ", "LLM server 503 ", "LLM server 504 ")


def patient(call, *args, **kwargs):
    """``call`` retried on rate limits and busy servers. A hosted model plan limits
    requests per window, and a long source sends hundreds of them, so we wait it out."""
    attempt = 0
    while True:
        try:
            return call(*args, **kwargs)
        except RuntimeError as e:
            if attempt == 5 or not str(e).startswith(TRANSIENT):
                raise
            wait = min(120, 15 * 2 ** attempt)
            attempt += 1
            print(f"⚠️ [story] {str(e)[:60]}; retrying in {wait}s", flush=True)
            time.sleep(wait)


class FrameNote(BaseModel):
    index: int
    caption: str
    on_screen_text: str
    unusable: bool


class FrameNotes(BaseModel):
    frames: list[FrameNote]


class Shot(BaseModel):
    start: float
    end: float
    role: Literal["hook", "setup", "rise", "turn", "build", "climax", "resolution"]
    why: str


class Plan(BaseModel):
    logline: str
    shots: list[Shot]


def _run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def media_duration(path):
    out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "csv=p=0", path], text=True).stdout
    return float(out.strip())


def row_step(duration):
    """Seconds between two described frames, so a timeline never exceeds MAX_ROWS."""
    return max(4, math.ceil(duration / MAX_ROWS))


def loudness_per_tenth(path):
    """Loudness in dBFS of every 0.1 s of the source's audio."""
    raw = _run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1",
                "-ar", "16000", "-f", "s16le", "-"]).stdout
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    tenths = len(pcm) // 1600
    if not tenths:
        return np.zeros(0)
    rms = np.sqrt(np.mean(pcm[:tenths * 1600].reshape(tenths, 1600) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))


def scan_video(path, step, out_dir):
    """One decode of the video gives two things: the mean frame change per second
    on a tiny grey copy (0 still, ~1 hard cut), and a frame every ``step`` seconds
    as jpg. We decode once because a 4K source takes a long time per pass."""
    raw = _run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-an", "-filter_complex",
                f"[0:v]split=2[a][b];[a]fps=2,scale=64:36,format=gray[m];[b]fps=1/{step},scale=512:-2[f]",
                "-map", "[m]", "-f", "rawvideo", "pipe:1",
                "-map", "[f]", "-q:v", "5", os.path.join(out_dir, "%06d.jpg")]).stdout
    frames = sorted(os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(".jpg"))
    grey = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 36, 64).astype(np.float32)
    if len(grey) < 2:
        return np.zeros(0), frames
    diff = np.abs(np.diff(grey, axis=0)).mean(axis=(1, 2)) / 255.0
    diff = np.concatenate([[0.0], diff])
    seconds = len(diff) // 2
    return diff[:seconds * 2].reshape(seconds, 2).max(axis=1), frames


def describe_frames(frames, step, brief):
    """One FrameNote per frame, FRAMES_PER_CALL frames per vision call."""
    def call(first):
        batch = frames[first:first + FRAMES_PER_CALL]
        stamps = ", ".join(f"{i}: {clock((first + i) * step)}" for i in range(len(batch)))
        prompt = (
            f"These are {len(batch)} frames from footage, in order ({stamps}). "
            f"What the footage is: {brief or 'unknown'}.\n"
            "For each frame give: a caption of what happens in one short sentence, "
            "the words visible on screen (chat bubbles, subtitles, signs; empty if none), and "
            "unusable=true when the frame shows a pause or settings menu, a desktop or another "
            "app's window, a loading or black screen, or anything that is not the footage itself.")
        images = []
        for p in batch:
            with open(p, "rb") as f:
                images.append(f.read())
        if llm_backend.vision_active():
            notes = patient(llm_backend.generate_vision_json, prompt, images, FrameNotes)
        else:
            notes, _ = patient(llm_backend.generate_json, prompt, FrameNotes, images=images)
        by_index = {n["index"]: n for n in notes["frames"]}
        return [by_index.get(i, {"caption": "", "on_screen_text": "", "unusable": False})
                for i in range(len(batch))]

    workers = int(os.environ.get("STORY_CUT_VISION_WORKERS", "4"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = pool.map(call, range(0, len(frames), FRAMES_PER_CALL))
    return [note for part in parts for note in part]


def spoken_words(transcript, loudness):
    """Transcript words minus those spoken over silence, where ASR models invent text."""
    kept = []
    for w in transcript_words(transcript):
        lo, hi = int(w["s"] * 10), max(int(w["s"] * 10) + 1, int(math.ceil(w["e"] * 10)))
        span = loudness[lo:hi]
        if len(span) and span.max() > SILENCE_DB:
            kept.append(w)
    return kept


def clock(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def timeline_rows(notes, words, motion, loudness, step):
    rows = []
    for i, note in enumerate(notes):
        t0, t1 = i * step, (i + 1) * step
        said = " ".join(w["w"] for w in words if t0 <= w["s"] < t1)
        move = motion[t0:t1]
        loud = loudness[t0 * 10:t1 * 10]
        parts = [f"[{clock(t0)}]", note["caption"]]
        if note["on_screen_text"]:
            parts.append(f'text: "{note["on_screen_text"]}"')
        if said:
            parts.append(f'says: "{said}"')
        parts.append(f"motion {move.mean():.2f}" if len(move) else "motion 0")
        parts.append(f"loud {loud.max():.0f}dB" if len(loud) else "silent")
        if note["unusable"]:
            parts.append("UNUSABLE")
        rows.append(" | ".join(parts))
    return rows


def plan_prompt(rows, duration, target, brief, feedback=""):
    return f"""You are a film editor. Cut this footage into one horizontal video of about {target:.0f} seconds that tells a story, mostly by cutting.

What the footage is: {brief or "unknown, work it out from the timeline"}.
The source runs {duration:.0f} seconds. Each timeline row below starts at the time shown and lasts until the next row.

Plan the arc before choosing shots:
- hook (first 2-5 s): the strongest or strangest moment, often a flash-forward from the climax.
- setup: who and where, and plant something that pays off later.
- rise: escalating moments, keeping source order.
- turn: the moment things change.
- build and climax: the biggest moment lands at 85-90% of the runtime.
- resolution: a short calm beat that ends on a finished thought.
Rules:
- Shots are 3-25 seconds, about {max(6, int(target / 9))} to {max(10, int(target / 5))} of them, totalling {target * 0.95:.0f}-{target * 1.05:.0f} seconds.
- Except the hook, keep shots in source order and never overlap them.
- Skip rows marked UNUSABLE, dead air, repetition and anything that needs context the video does not show.
- Prefer moments with reactions in speech or on-screen text, big motion or a visible payoff.
- Start and end shots between sentences, never in the middle of what someone says.
Give start and end in seconds of the source.{feedback}

Timeline:
""" + "\n".join(rows)


def plan_shots(rows, duration, target, brief):
    model = os.environ.get("STORY_CUT_MODEL") or None
    feedback = ""
    attempts = 0
    while True:
        attempts += 1
        plan, _ = patient(llm_backend.generate_json,
                          plan_prompt(rows, duration, target, brief, feedback), Plan, model=model)
        total = sum(max(0.0, s["end"] - s["start"]) for s in plan["shots"])
        if abs(total - target) <= 0.12 * target or attempts == 3:
            return plan
        feedback = (f"\nYour last plan totalled {total:.0f} seconds; the target is "
                    f"{target:.0f}. Add or remove shots to reach it.")


def pauses(words, duration):
    """[(start, end)] stretches with no word, at least MIN_PAUSE long."""
    gaps = []
    edge = 0.0
    for w in words:
        if w["s"] - edge >= MIN_PAUSE:
            gaps.append((edge, w["s"]))
        edge = max(edge, w["e"])
    if duration - edge >= MIN_PAUSE:
        gaps.append((edge, duration))
    return gaps


def snap(t, gaps, prefer):
    """A point inside a pause near ``t``, searching SNAP_REACH seconds.

    We keep CUT_MARGIN seconds between a cut and the nearest word, so the audio
    fades at each cut never touch speech. A cut inside speech moves toward
    ``prefer`` (-1 earlier for a start, +1 later for an end) so the shot keeps the
    whole sentence, and the other way only when no pause is in reach that way.
    None when no pause is in reach at all.
    """
    best = {}
    for a, b in gaps:
        margin = min(CUT_MARGIN, (b - a) / 2)
        if a <= t <= b:
            return min(max(t, a + margin), b - margin)
        point, side = (b - margin, -1) if b < t else (a + margin, +1)
        if abs(point - t) <= SNAP_REACH and abs(point - t) < abs(best.get(side, math.inf) - t):
            best[side] = point
    return best.get(prefer, best.get(-prefer))


def pause_points(gaps, lo, hi):
    """Cut points inside every pause that lies within [lo, hi]."""
    points = []
    for a, b in gaps:
        margin = min(CUT_MARGIN, (b - a) / 2)
        point = min(max(lo, a + margin), b - margin)
        if a < hi and b > lo and lo <= point <= hi:
            points.append(point)
    return points


def usable_span(start, end, notes, step):
    """The longest part of [start, end] that touches no frame marked unusable."""
    bad = [i * step for i, n in enumerate(notes) if n["unusable"]]
    pieces, edge = [], start
    for b in bad:
        if b + step <= start or b >= end:
            continue
        if b > edge:
            pieces.append((edge, b))
        edge = max(edge, b + step)
    if edge < end:
        pieces.append((edge, end))
    return max(pieces, key=lambda p: p[1] - p[0], default=None)


def finalize(plan, words, notes, step, duration):
    """Shots with every cut in a pause and no frame marked unusable. A cut with no
    pause in reach shrinks the shot to the pauses inside it, which is also how a
    source that ends mid-sentence ends in the pause before."""
    gaps = pauses(words, duration)
    shots = []
    for shot in plan["shots"]:
        span = usable_span(max(0.0, shot["start"]), min(duration, shot["end"]), notes, step)
        if span is None:
            continue
        inside = pause_points(gaps, *span)
        start = snap(span[0], gaps, -1)
        if start is None and inside:
            start = inside[0]
        end = snap(span[1], gaps, +1)
        if end is None and inside:
            end = inside[-1]
        if start is None or end is None or end - start < MIN_SHOT:
            continue
        shots.append({**shot, "start": round(start, 2), "end": round(end, 2)})
    if not shots:
        raise ValueError("no shot survived snapping to pauses")
    return shots


FRAME = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1"


def render(shots, source_for, out_path, work):
    """Each shot with short audio fades, the last one holding its frame in silence
    for END_HOLD seconds while it fades to black, then one loudness-normalised file."""
    video = video_encode_args(QUALITY)
    parts = []
    for i, shot in enumerate(shots, 1):
        path, offset = source_for(shot["start"], shot["end"])
        start = shot["start"] - offset
        picture = shot["end"] - shot["start"]
        part = os.path.join(work, f"{i:03d}.mkv")
        if i < len(shots):
            vf = f"{FRAME},fps={FPS}"
            af = f"aresample=48000,afade=t=in:d=0.08,afade=t=out:st={picture - 0.1:.3f}:d=0.1"
            length = picture
        else:
            length = picture + END_HOLD
            vf = (f"trim=duration={picture:.3f},{FRAME},fps={FPS},"
                  f"tpad=stop_mode=clone:stop_duration={END_HOLD:.3f},"
                  f"fade=t=out:st={picture + 0.3:.3f}:d={END_HOLD - 0.3:.3f}")
            af = (f"aresample=48000,atrim=duration={picture:.3f},afade=t=in:d=0.08,"
                  f"afade=t=out:st={picture - 0.1:.3f}:d=0.1,apad,atrim=duration={length:.3f}")
        _run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", path,
              "-t", f"{length:.3f}", "-vf", vf, "-af", af, *video,
              "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", part])
        parts.append(part)
    listing = os.path.join(work, "parts.txt")
    with open(listing, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
    _run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing,
          "-c:v", "copy", "-af",
          "acompressor=threshold=-24dB:ratio=3:attack=10:release=200,loudnorm=I=-16:TP=-1.5:LRA=11",
          "-c:a", "aac", "-b:a", "192k", *METADATA_SCRUB, "-movflags", "+faststart", out_path])


def local_source(path):
    return lambda start, end: (path, 0.0)


def youtube_source(url, work):
    """A light copy to read, and a function that hands each shot its full-quality
    window. When the windows cannot be fetched we download the whole source, as the
    clip pipeline does."""
    # main loads the detection models on import, so we import it only for YouTube sources.
    import main
    light = {}
    path, _title = main.download_youtube_video(url, work, light=True, light_out=light)
    if light.get("mode") != "light":
        return path, local_source(path), None
    found = {}

    def fetch(shots):
        windows = main.fetch_light_windows(url, light.get("handle"), path, shots,
                                           media_duration(path), work)
        if windows is None:
            full, _ = main.download_youtube_video(url, os.path.join(work, "full"))
            found["full"] = full
        found["windows"] = windows

    def source_for(start, end):
        if "full" in found:
            return found["full"], 0.0
        window = found["windows"].locate(start, end)
        if window is None:
            raise RuntimeError(f"no full-quality window holds {start:.1f}-{end:.1f}s")
        return window

    return path, source_for, fetch


def story_cut(source, out_path, minutes=5.0, brief="", work=None):
    """Plan and render the story cut of ``source`` (a file or a YouTube URL) to
    ``out_path``. Returns the plan with the final shots; the timeline it was planned
    from and the plan are written beside the video."""
    work = work or tempfile.mkdtemp(prefix="storycut_")
    if source.startswith(("http://", "https://")):
        path, source_for, fetch = youtube_source(source, work)
    else:
        path, source_for, fetch = source, local_source(source), None
    duration = media_duration(path)
    target = min(minutes * 60, duration * 0.8)
    step = row_step(duration)
    print(f"🎬 [story] {duration / 60:.0f} min source, a frame every {step}s, target {target:.0f}s", flush=True)

    loudness = loudness_per_tenth(path)
    frame_dir = os.path.join(work, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    motion, frames = scan_video(path, step, frame_dir)
    print(f"🎬 [story] scanned {len(frames)} frames; transcribing", flush=True)
    try:
        transcript = transcribe_backends.transcribe_media(path)
    except transcribe_backends.NoAudioError:
        transcript = {"segments": []}
    finally:
        transcribe_backends.release_models()
    words = spoken_words(transcript, loudness)
    print(f"🎬 [story] {len(words)} words; describing frames", flush=True)
    notes = describe_frames(frames, step, brief)
    rows = timeline_rows(notes, words, motion, loudness, step)
    print(f"🎬 [story] timeline of {len(rows)} rows, {len(words)} words; planning", flush=True)

    plan = plan_shots(rows, duration, target, brief)
    shots = finalize(plan, words, notes, step, duration)
    if fetch:
        fetch(shots)
    render(shots, source_for, out_path, work)

    result = {"logline": plan["logline"], "shots": shots,
              "seconds": round(media_duration(out_path), 2)}
    stem = os.path.splitext(out_path)[0]
    with open(stem + ".plan.json", "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    with open(stem + ".timeline.txt", "w") as f:
        f.write("\n".join(rows))
    shutil.rmtree(frame_dir, ignore_errors=True)
    print(f"🎬 [story] {len(shots)} shots, {result['seconds']:.0f}s -> {out_path}", flush=True)
    return result


def main_cli(argv=None):
    parser = argparse.ArgumentParser(description="Cut long footage into a story of N minutes.")
    parser.add_argument("source", help="video file or YouTube URL")
    parser.add_argument("out", help="output .mp4")
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--brief", default="", help="what the footage is, in a sentence")
    parser.add_argument("--work", default=None, help="working directory to keep")
    args = parser.parse_args(argv)
    story_cut(args.source, args.out, args.minutes, args.brief, args.work)


if __name__ == "__main__":
    sys.exit(main_cli())
