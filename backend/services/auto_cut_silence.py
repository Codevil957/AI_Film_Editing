pip install moviepy webrtcvad pydub numpy tqdm
#!/usr/bin/env python3
"""
smart_trim.py

Usage:
    python smart_trim.py input_video.mp4 output_video.mp4

Description:
    - Extracts audio from input_video.mp4
    - Uses webrtcvad to detect speech segments robustly
    - Keeps speech segments with configurable padding, merges close segments
    - Cuts and concatenates video segments using moviepy
    - Optional: crossfade between segments

Configuration parameters are at the top of the file.
"""

import os
import sys
import wave
import contextlib
import subprocess
from dataclasses import dataclass
from typing import List, Tuple
import math

import numpy as np
import webrtcvad
from moviepy.editor import VideoFileClip, concatenate_videoclips
from tqdm import tqdm

# CONFIG -------------------------------------------------------
VAD_MODE = 1                # 0-3 (3 = most aggressive speech detection)
FRAME_DURATION_MS = 30      # frame size for VAD: 10, 20 or 30 ms recommended
SAMPLE_RATE = 16000         # VAD needs 8k, 16k, 32k or 48k. We'll use 16k.
MIN_SPEECH_LEN_SEC = 0.2    # ignore extremely short speech segments (< this)
PAD_BEFORE = 0.5           # seconds to pad before a speech segment
PAD_AFTER = 0.5            # seconds to pad after a speech segment
MERGE_GAP_SEC = 1.0         # if gaps between speech segments <= this, merge them
APPLY_CROSSFADE = True      # apply short crossfade between final clips
CROSSFADE_DURATION = 0.12   # seconds of crossfade
# --------------------------------------------------------------

@dataclass
class Frame:
    timestamp: float
    duration: float
    bytes: bytes

# ---------- Helpers: audio extraction & wave reading ----------
def extract_audio_to_wav(input_video: str, out_wav: str, sample_rate: int = SAMPLE_RATE):
    """
    Use ffmpeg to produce a mono 16-bit PCM WAV at sample_rate.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", input_video,
        "-ac", "1",                # mono
        "-ar", str(sample_rate),   # sample rate
        "-vn",                     # no video
        "-f", "wav",
        out_wav
    ]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def read_wave(path: str):
    """Return PCM audio data and sample rate from a WAV file."""
    with contextlib.closing(wave.open(path, 'rb')) as wf:
        num_channels = wf.getnchannels()
        assert num_channels == 1, "Audio must be mono"
        sample_width = wf.getsampwidth()
        assert sample_width == 2, "Expect 16-bit PCM"
        sample_rate = wf.getframerate()
        pcm_data = wf.readframes(wf.getnframes())
        return pcm_data, sample_rate

# ---------- Frame generation for webrtcvad ----------
def frame_generator(frame_duration_ms: int, audio: bytes, sample_rate: int):
    n = int(sample_rate * (frame_duration_ms / 1000.0) * 2)  # *2 because 16-bit = 2 bytes/frame sample
    offset = 0
    timestamp = 0.0
    duration = (float(n) / (sample_rate * 2))
    while offset + n <= len(audio):
        yield Frame(timestamp=timestamp, duration=duration, bytes=audio[offset:offset + n])
        timestamp += duration
        offset += n

def vad_collector(sample_rate: int, frame_duration_ms: int, padding_ms: int,
                  vad: webrtcvad.Vad, frames: List[Frame]):
    """
    Adapted from the WebRTC VAD example.
    Returns list of (start_time, end_time) speech intervals.
    `padding_ms` is internal parameter here but we will handle padding externally.
    """
    speech_frames = []
    triggered = False
    voiced_frames = []
    start_time = 0.0

    for frame in frames:
        is_speech = vad.is_speech(frame.bytes, sample_rate)
        if not triggered:
            if is_speech:
                triggered = True
                start_time = frame.timestamp
                voiced_frames = [frame]
        else:
            voiced_frames.append(frame)
            if not is_speech:
                # end of voiced region
                end_time = voiced_frames[-1].timestamp + voiced_frames[-1].duration
                speech_frames.append((start_time, end_time))
                triggered = False
                voiced_frames = []
    # if we're still triggered at the end, close it
    if triggered and voiced_frames:
        end_time = voiced_frames[-1].timestamp + voiced_frames[-1].duration
        speech_frames.append((start_time, end_time))

    return speech_frames

# ---------- Postprocess intervals ----------
def merge_and_pad_intervals(intervals: List[Tuple[float, float]],
                            pad_before: float, pad_after: float,
                            merge_gap: float, min_speech_len: float) -> List[Tuple[float, float]]:
    if not intervals:
        return []

    # sort
    intervals = sorted(intervals, key=lambda x: x[0])

    # apply padding
    intervals = [(max(0.0, s - pad_before), e + pad_after) for s, e in intervals]

    # merge close intervals
    merged = []
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s - cur_e <= merge_gap:
            cur_e = max(cur_e, e)
        else:
            if cur_e - cur_s >= min_speech_len:
                merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    # last
    if cur_e - cur_s >= min_speech_len:
        merged.append((cur_s, cur_e))

    return merged

# ---------- Main logic ----------
def detect_speech_intervals(wav_path: str) -> List[Tuple[float, float]]:
    audio, sr = read_wave(wav_path)
    if sr not in (8000, 16000, 32000, 48000):
        raise ValueError("webrtcvad supported sample rates: 8000,16000,32000,48000")

    vad = webrtcvad.Vad(VAD_MODE)
    frames = list(frame_generator(FRAME_DURATION_MS, audio, sr))
    raw_intervals = vad_collector(sr, FRAME_DURATION_MS, 300, vad, frames)
    processed = merge_and_pad_intervals(raw_intervals, PAD_BEFORE, PAD_AFTER, MERGE_GAP_SEC, MIN_SPEECH_LEN_SEC)
    return processed

def cut_video_keep_intervals(input_video: str, intervals: List[Tuple[float, float]], output_video: str):
    print(f"Loading video {input_video}")
    clip = VideoFileClip(input_video)
    kept_clips = []
    for start, end in intervals:
        # clamp to duration
        start_clamped = max(0, min(start, clip.duration))
        end_clamped = max(0, min(end, clip.duration))
        if end_clamped - start_clamped <= 0.01:
            continue
        kept_clips.append(clip.subclip(start_clamped, end_clamped))

    if not kept_clips:
        print("No speech segments detected — creating a short silent video (1s).")
        # create 1s silent clip (moviepy generator)
        blank = clip.subclip(0, min(1.0, clip.duration))
        blank.write_videofile(output_video, codec="libx264", audio_codec="aac")
        clip.close()
        return

    # apply crossfade if requested
    if APPLY_CROSSFADE and len(kept_clips) > 1:
        # moviepy concatenate_videoclips supports crossfade argument (duration in seconds)
        final = concatenate_videoclips(kept_clips, method="compose", padding=-CROSSFADE_DURATION)
        # alternative: use crossfadein on all but first. padding negative amounts to overlap for crossfade.
    else:
        final = concatenate_videoclips(kept_clips, method="compose")

    # write final
    print("Exporting final video — this may take a while depending on length and codec.")
    final.write_videofile(output_video, codec="libx264", audio_codec="aac", threads=4, verbose=False)

    clip.close()
    final.close()

# ---------- Simple fallback using pydub amplitude method ----------
def detect_intervals_pydub_amplitude(wav_path: str, min_silence_len=600, silence_thresh_db=-35):

    """
    Simpler amplitude-based approach using pydub.
    Returns list of (start_sec, end_sec) non-silent intervals.
    """
    from pydub import AudioSegment, silence
    audio = AudioSegment.from_wav(wav_path)
    nonsilent_ranges = silence.detect_nonsilent(audio, min_silence_len=min_silence_len, silence_thresh=silence_thresh_db)
    # nonsilent_ranges: list of [start_ms, end_ms]
    intervals = [(s / 1000.0, e / 1000.0) for s, e in nonsilent_ranges]
    intervals = merge_and_pad_intervals(intervals, PAD_BEFORE, PAD_AFTER, MERGE_GAP_SEC, MIN_SPEECH_LEN_SEC)
    return intervals
def process_video(input_video, output_video):
    tmp_wav = "tmp/tmp_extracted_audio.wav"

    if not os.path.exists(input_video):
        raise FileNotFoundError(f"Input video not found: {input_video}")

    print("Step 1 — extracting audio to WAV")
    extract_audio_to_wav(input_video, tmp_wav)

    print("Step 2 — detecting speech")
    intervals = detect_intervals_pydub_amplitude(tmp_wav)

    print("Step 3 — trimming video")
    cut_video_keep_intervals(input_video, intervals, output_video)

    try:
        os.remove(tmp_wav)
    except Exception:
        pass

    print(f"✅ Done. Output saved to: {output_video}")
