import json
import os
import subprocess
import time
from faster_whisper import WhisperModel
from google import genai
from google.genai import types

VIDEO_URL = os.environ.get("VIDEO_URL", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
CAM_POSITION = os.environ.get("CAM_POSITION", "bottom-left").strip().lower()

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

CAM_CROP_MAP = {
    "bottom-left": "crop=0.28*iw:0.33*ih:0.01*iw:0.65*ih",
    "bottom-right": "crop=0.28*iw:0.33*ih:0.71*iw:0.65*ih",
    "top-left": "crop=0.28*iw:0.33*ih:0.01*iw:0.02*ih",
    "top-right": "crop=0.28*iw:0.33*ih:0.71*iw:0.02*ih",
}


def build_ass_header(margin_v: int) -> str:
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Montserrat,42,&H00FFFFFF,&H0000FFFF,&H00141414,&H70000000,-1,0,0,0,100,100,0.4,0,1,2.5,1.2,2,90,90,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    if centis == 100:
        secs += 1
        centis = 0
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"


def escape_ass_text(text: str) -> str:
    clean = " ".join(text.strip().split())
    return clean.replace("{", "(").replace("}", ")")


def download_video(url: str, output_path: str = "input.mp4") -> None:
    print(f"Mengunduh video dari: {url}")
    cmd = [
        "yt-dlp",
        "-f",
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        output_path,
    ]
    if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0:
        cmd.extend(["--cookies", "cookies.txt"])
    cmd.append(url)
    subprocess.run(cmd, check=True)


def extract_audio(video_path: str, audio_path: str = "audio.wav") -> None:
    print("Mengekstrak audio 16kHz untuk transkrip...")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        audio_path,
    ]
    subprocess.run(cmd, check=True)


def transcribe_audio(audio_path: str) -> list:
    print("Membuat transkrip per-kata dengan faster-whisper (small)...")
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments_gen, _ = model.transcribe(audio_path, word_timestamps=True)
    return list(segments_gen)


def build_short_captions(segments: list, max_words: int = 6, max_chars: int = 38) -> list:
    captions = []
    sentence_endings = (".", ",", "!", "?", ";", ":")

    for seg in segments:
        words = getattr(seg, "words", None)
        if not words:
            text = escape_ass_text(seg.text)
            if text:
                captions.append({"start": seg.start, "end": seg.end, "text": text})
            continue

        chunk = []
        char_count = 0

        for w in words:
            word_text = w.word.strip()
            if not word_text:
                continue

            chunk.append(w)
            char_count += len(word_text) + 1

            hit_punctuation = word_text.endswith(sentence_endings)
            hit_limit = len(chunk) >= max_words or char_count >= max_chars

            if hit_punctuation or hit_limit:
                line_text = escape_ass_text(" ".join(item.word.strip() for item in chunk))
                if line_text:
                    captions.append(
                        {
                            "start": chunk[0].start,
                            "end": chunk[-1].end,
                            "text": line_text,
                        }
                    )
                chunk = []
                char_count = 0

        if chunk:
            line_text = escape_ass_text(" ".join(item.word.strip() for item in chunk))
            if line_text:
                captions.append(
                    {
                        "start": chunk[0].start,
                        "end": chunk[-1].end,
                        "text": line_text,
                    }
                )

    return captions


def call_gemini_with_fallback(prompt: str) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    last_error = None

    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 4):
            try:
                print(f"Meminta analisis ke model {model_name} (percobaan {attempt}/3)...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )
                if response.text:
                    print(f"Berhasil mendapatkan respons dari {model_name}!")
                    return response.text
            except Exception as err:
                last_error = err
                err_msg = str(err)
                print(f"Gagal di {model_name} (percobaan {attempt}): {err_msg}")
                if "404" in err_msg or "NOT_FOUND" in err_msg:
                    break
                time.sleep(attempt * 5)

    raise RuntimeError(f"Semua model Gemini sedang sibuk/gagal: {last_error}")


def select_clips_with_gemini(segments: list) -> list:
    print("Menganalisis momen terbaik dengan Gemini...")
    if not segments:
        print("Peringatan: Tidak ada suara/dialog terdeteksi.")
        return []

    total_duration = segments[-1].end
    print(f"Total durasi dialog: {total_duration:.1f} detik ({len(segments)} segmen)")

    transcript_lines = [
        f"[{seg.start:.2f} - {seg.end:.2f}] {seg.text.strip()}"
        for seg in segments
    ]
    full_transcript = "\n".join(transcript_lines)

    prompt = f"""
Kamu adalah editor klip gaming & livestreaming (TikTok/Reels/Shorts) profesional.
Total durasi video ini adalah {total_duration:.1f} detik.
Baca transkrip ber-timestamp berikut, lalu pilih 2 sampai 4 momen paling pecah, lucu, panik, rage, plot twist, atau berisi obrolan paling menarik yang alurnya utuh (tidak terpotong di tengah kalimat).

Aturan:
- Durasi tiap klip antara 15 sampai 55 detik (menyesuaikan total durasi video).
- Wajib memilih minimal 1 klip terbaik meskipun videonya pendek.
- Gunakan angka detik (float) yang sesuai dengan timestamp transkrip.
- Output harus berupa JSON array persis seperti format ini:
[
  {{"title": "judul_singkat_klip", "start": 12.5, "end": 48.0}}
]

Transkrip:
{full_transcript}
"""

    raw_json = call_gemini_with_fallback(prompt)
    clips = json.loads(raw_json)

    if not clips and total_duration >= 4.0:
        clips = [{"title": "highlight_utama", "start": 0.0, "end": min(55.0, total_duration)}]

    return clips


def create_ass_for_clip(
    captions: list, start_time: float, end_time: float, ass_path: str, margin_v: int
) -> None:
    anim_tag = r"{\fscx88\fscy88\t(0,110,\fscx100\fscy100)\fad(70,50)}"

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(build_ass_header(margin_v))
        for cap in captions:
            if cap["end"] <= start_time or cap["start"] >= end_time:
                continue

            rel_start = max(0.0, cap["start"] - start_time)
            rel_end = min(end_time - start_time, cap["end"] - start_time)
            if rel_end - rel_start < 0.15:
                continue

            f.write(
                f"Dialogue: 0,{format_ass_time(rel_start)},{format_ass_time(rel_end)},"
                f"Default,,0,0,0,,{anim_tag}{cap['text']}\n"
            )


def build_video_filter(ass_file: str, fade_dur: float, fade_out_start: float) -> str:
    cam_crop = CAM_CROP_MAP.get(CAM_POSITION)

    if cam_crop:
        # Layout Split-Screen: Atas Gameplay (1080x1156 + garis 4px), Bawah Facecam (1080x760)
        return (
            "[0:v]split=2[v_game][v_cam];"
            "[v_game]scale=1080:1156:force_original_aspect_ratio=increase,"
            "crop=1080:1156,pad=1080:1160:0:0:color=black[top];"
            f"[v_cam]{cam_crop},scale=1080:760:force_original_aspect_ratio=increase,"
            "crop=1080:760[bottom];"
            "[top][bottom]vstack=inputs=2,"
            f"ass={ass_file},"
            f"fade=t=in:st=0:d={fade_dur},"
            f"fade=t=out:st={fade_out_start:.2f}:d={fade_dur}[outv]"
        )

    # Layout Full Center (Non-Split)
    return (
        "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,"
        f"ass={ass_file},"
        f"fade=t=in:st=0:d={fade_dur},"
        f"fade=t=out:st={fade_out_start:.2f}:d={fade_dur}[outv]"
    )


def render_clips(video_path: str, captions: list, clips: list) -> None:
    os.makedirs("output_clips", exist_ok=True)
    fade_dur = 0.35
    is_split = CAM_POSITION in CAM_CROP_MAP
    margin_v = 745 if is_split else 210

    for i, clip in enumerate(clips, start=1):
        start = float(clip["start"])
        end = float(clip["end"])
        clip_duration = max(0.5, end - start)
        fade_out_start = max(0.0, clip_duration - fade_dur)

        ass_file = f"clip_{i}.ass"
        out_file = f"output_clips/clip_{i}.mp4"

        create_ass_for_clip(captions, start, end, ass_file, margin_v)
        filter_complex = build_video_filter(ass_file, fade_dur, fade_out_start)
        af_filter = (
            f"afade=t=in:st=0:d={fade_dur},"
            f"afade=t=out:st={fade_out_start:.2f}:d={fade_dur}"
        )

        print(
            f"Merender {out_file} [{CAM_POSITION}] "
            f"({start:.1f}s - {end:.1f}s, durasi {clip_duration:.1f}s)..."
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(start),
            "-t",
            str(clip_duration),
            "-i",
            video_path,
            "-filter_complex",
            filter_complex,
            "-af",
            af_filter,
            "-map",
            "[outv]",
            "-map",
            "0:a",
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
    extract_audio("input.mp4", "audio.wav")
    segments = transcribe_audio("audio.wav")
    captions = build_short_captions(segments, max_words=6, max_chars=38)
    clips = select_clips_with_gemini(segments)
    print("Klip terpilih:", json.dumps(clips, indent=2))
    render_clips("input.mp4", captions, clips)
    print("Selesai! Semua klip berhasil dirender.")
