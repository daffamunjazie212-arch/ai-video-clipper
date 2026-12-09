import json
import os
import subprocess
from faster_whisper import WhisperModel
from google import genai
from google.genai import types

VIDEO_URL = os.environ.get("VIDEO_URL", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()


def format_srt_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def download_video(url: str, output_path: str = "input.mp4") -> None:
    print(f"Mengunduh video dari: {url}")
    cmd = [
        "yt-dlp",
        "-f",
        "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "-o",
        output_path,
        url,
    ]
    subprocess.run(cmd, check=True)


def transcribe_video(video_path: str):
    print("Membuat transkrip audio dengan faster-whisper...")
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments_gen, _ = model.transcribe(video_path)
    return list(segments_gen)


def select_clips_with_gemini(segments) -> list:
    print("Menganalisis konteks video dengan Gemini...")
    transcript_lines = [
        f"[{seg.start:.2f} - {seg.end:.2f}] {seg.text.strip()}"
        for seg in segments
    ]
    full_transcript = "\n".join(transcript_lines)

    prompt = f"""
Kamu adalah editor video pendek (TikTok/Reels/Shorts) profesional.
Baca transkrip ber-timestamp berikut, lalu pilih 2 sampai 3 bagian terbaik yang paling menarik, punya hook kuat, atau berisi poin utama yang utuh (tidak terpotong di tengah kalimat).

Aturan:
- Durasi tiap klip wajib antara 20 sampai 55 detik.
- Gunakan angka detik (float) yang sesuai dengan timestamp transkrip.
- Output harus berupa JSON array dengan format persis seperti ini:
[
  {{"title": "judul_singkat_klip", "start": 12.5, "end": 45.0}}
]

Transkrip:
{full_transcript}
"""

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
        ),
    )
    return json.loads(response.text)


def create_srt_for_clip(segments, start_time: float, end_time: float, srt_path: str) -> None:
    idx = 1
    with open(srt_path, "w", encoding="utf-8") as f:
        for seg in segments:
            if seg.end <= start_time or seg.start >= end_time:
                continue
            rel_start = max(0.0, seg.start - start_time)
            rel_end = min(end_time - start_time, seg.end - start_time)
            if rel_end - rel_start < 0.2:
                continue

            f.write(f"{idx}\n")
            f.write(f"{format_srt_time(rel_start)} --> {format_srt_time(rel_end)}\n")
            f.write(f"{seg.text.strip()}\n\n")
            idx += 1


def render_clips(video_path: str, segments, clips: list) -> None:
    os.makedirs("output_clips", exist_ok=True)
    for i, clip in enumerate(clips, start=1):
        start = float(clip["start"])
        end = float(clip["end"])
        srt_file = f"clip_{i}.srt"
        out_file = f"output_clips/clip_{i}.mp4"

        create_srt_for_clip(segments, start, end, srt_file)

        vf_filter = (
            "scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,"
            f"subtitles={srt_file}:force_style='FontName=DejaVu Sans,FontSize=14,"
            "Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            "BorderStyle=1,Outline=2,Alignment=2,MarginV=55'"
        )

        print(f"Merender {out_file} ({start:.1f}s - {end:.1f}s)...")
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(start),
            "-to",
            str(end),
            "-i",
            video_path,
            "-vf",
            vf_filter,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            out_file,
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    if not VIDEO_URL or not GEMINI_API_KEY:
        raise ValueError("VIDEO_URL dan GEMINI_API_KEY wajib diisi.")

    download_video(VIDEO_URL, "input.mp4")
    segments = transcribe_video("input.mp4")
    clips = select_clips_with_gemini(segments)
    print("Klip terpilih:", json.dumps(clips, indent=2))
    render_clips("input.mp4", segments, clips)
    print("Selesai! Semua klip berhasil dirender.")
