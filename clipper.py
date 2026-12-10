import json
import os
import re
import statistics
import subprocess
import time
import cv2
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

SPLIT_CAM_MODES = {"bottom-left", "bottom-right", "top-left", "top-right", "auto"}


def build_ass_header(margin_v: int) -> str:
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Montserrat,54,&H00FFFFFF,&H0000FFFF,&H00101010,&H75000000,-1,0,0,0,100,100,0.5,0,1,3.2,1.5,2,80,80,{margin_v},1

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


def sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return cleaned[:40] if cleaned else "klip"


def get_video_duration(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return (frames / fps) if fps > 0 else 0.0


def download_video(url: str, output_path: str = "input.mp4") -> None:
    print(f"Mengunduh video dari: {url}")
    has_cookies = os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0
    fmt = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"

    attempts = []
    if has_cookies:
        attempts.append([
            "yt-dlp",
            "--cookies", "cookies.txt",
            "-f", fmt,
            "--merge-output-format", "mp4",
            "-o", output_path,
            url,
        ])

    attempts.append([
        "yt-dlp",
        "-f", fmt,
        "--merge-output-format", "mp4",
        "-o", output_path,
        url,
    ])

    attempts.append([
        "yt-dlp",
        "--extractor-args", "youtube:player_client=tv,android_vr,web_safari",
        "-f", fmt,
        "--merge-output-format", "mp4",
        "-o", output_path,
        url,
    ])

    last_err = None
    for idx, cmd in enumerate(attempts, start=1):
        try:
            print(f"Percobaan download ke-{idx}...")
            subprocess.run(cmd, check=True)
            return
        except subprocess.CalledProcessError as err:
            last_err = err
            print(f"Percobaan ke-{idx} gagal, mencoba jalur alternatif...")

    raise last_err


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
    print("Membuat transkrip per-kata dengan faster-whisper (small, int8, vad)...")
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments_gen, _ = model.transcribe(
        audio_path,
        word_timestamps=True,
        beam_size=1,
        vad_filter=True,
    )
    return list(segments_gen)


def build_short_captions(segments: list, max_words: int = 5, max_chars: int = 32) -> list:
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


def parse_clips_json(raw_text: str, max_duration: float) -> list:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
        parsed = parsed.get("clips") or next((v for v in parsed.values() if isinstance(v, list)), [])

    valid_clips = []
    for item in parsed:
        if not isinstance(item, dict) or "start" not in item or "end" not in item:
            continue
        try:
            s = max(0.0, float(item["start"]))
            e = float(item["end"])
            if max_duration > 0:
                e = min(max_duration, e)
            if e - s >= 5.0:
                valid_clips.append(
                    {
                        "category": str(item.get("category", "Highlight")),
                        "title": str(item.get("title", "klip_pilihan")),
                        "start": s,
                        "end": e,
                    }
                )
        except (TypeError, ValueError):
            continue

    return valid_clips


def analyze_transcript_block(transcript_block: str, block_duration: float, target_count: str) -> list:
    prompt = f"""
Kamu adalah editor klip viral (TikTok/Reels/Shorts) profesional untuk konten gaming, livestreaming, dan obrolan.
Baca potongan transkrip ber-timestamp berikut, lalu pilih {target_count} momen paling menarik dan layak viral dari berbagai kategori berikut:
1. EPIC / CLUTCH: Momen menang dramatis, plot twist, berhasil melewati rintangan sulit, atau klimaks permainan.
2. LUCU / NGAKAK: Lawakan spontan, interaksi kocak dengan penonton/chat, reaksi konyol, atau kejadian absurd.
3. MARAH / RAGE / PANIK: Momen kesal, teriak panik kena jumpscare, kena troll/bug, atau frustrasi yang menghibur.
4. EDUKASI / STORYTELLING: Momen bercerita pengalaman, teori/bedah cerita, nasihat positif, atau penjelasan mendalam.

Aturan Pemilihan:
- Sertakan 3-5 detik konteks awal (build-up) sebelum puncak reaksi, dan akhiri setelah punchline/reaksi selesai agar alurnya utuh.
- Durasi tiap klip antara 18 sampai 58 detik.
- Wajib memilih minimal 1 klip terbaik dari blok transkrip ini.
- Gunakan angka detik (float) persis sesuai timestamp transkrip.
- Output WAJIB berupa JSON array murni seperti format ini (tanpa pembungkus object):
[
  {{"category": "Epic", "title": "judul_singkat_klip", "start": 12.5, "end": 48.0}}
]

Transkrip:
{transcript_block}
"""
    raw_json = call_gemini_with_fallback(prompt)
    return parse_clips_json(raw_json, block_duration)


def select_clips_with_gemini(segments: list, video_path: str = "input.mp4") -> list:
    print("Menganalisis momen terbaik (Epic, Lucu, Rage, Edukasi) dengan Gemini...")
    video_duration = get_video_duration(video_path)

    if not segments:
        print("Peringatan: Tidak ada dialog terdeteksi oleh Whisper.")
        if video_duration >= 5.0:
            return [
                {
                    "category": "Highlight",
                    "title": "highlight_utama",
                    "start": 0.0,
                    "end": min(45.0, video_duration),
                }
            ]
        return []

    total_duration = max(segments[-1].end, video_duration)
    print(f"Total durasi video: {total_duration:.1f} detik ({len(segments)} segmen dialog)")

    transcript_lines = [
        f"[{seg.start:.2f} - {seg.end:.2f}] {seg.text.strip()}"
        for seg in segments
    ]

    clips = []
    if len(transcript_lines) > 650:
        chunk_size = 550
        for idx in range(0, len(transcript_lines), chunk_size):
            block = "\n".join(transcript_lines[idx : idx + chunk_size])
            print(f"Menganalisis bagian transkrip ke-{(idx // chunk_size) + 1}...")
            clips.extend(analyze_transcript_block(block, total_duration, "1 sampai 2"))
    else:
        full_transcript = "\n".join(transcript_lines)
        target = "2 sampai 3" if total_duration < 1200 else "3 sampai 5"
        clips = analyze_transcript_block(full_transcript, total_duration, target)

    if not clips and total_duration >= 5.0:
        print("Gemini tidak mengembalikan klip valid, memakai fallback klip utama...")
        clips = [
            {
                "category": "Highlight",
                "title": "highlight_utama",
                "start": 0.0,
                "end": min(55.0, total_duration),
            }
        ]

    return clips[:6]


def get_quadrant_bounds(width: int, height: int, position: str) -> tuple:
    quadrants = {
        "bottom-left": (0, int(0.55 * height), int(0.36 * width), height),
        "bottom-right": (int(0.64 * width), int(0.55 * height), width, height),
        "top-left": (0, 0, int(0.36 * width), int(0.45 * height)),
        "top-right": (int(0.64 * width), 0, width, int(0.45 * height)),
    }
    return quadrants.get(position, quadrants["bottom-left"])


def fallback_cam_crop(width: int, height: int, position: str) -> str:
    target_ar = 1080.0 / 760.0
    ch = int(round(0.31 * height))
    cw = int(round(ch * target_ar))
    cw = min(cw, width)

    margin_x = int(0.012 * width)
    margin_y = int(0.018 * height)

    if position == "bottom-right":
        x1 = max(0, width - cw - margin_x)
        y1 = max(0, height - ch - margin_y)
    elif position == "top-left":
        x1 = margin_x
        y1 = margin_y
    elif position == "top-right":
        x1 = max(0, width - cw - margin_x)
        y1 = margin_y
    else:
        x1 = margin_x
        y1 = max(0, height - ch - margin_y)

    return f"crop={cw}:{ch}:{x1}:{y1}"


def detect_facecam_crop(
    video_path: str, start_time: float, end_time: float, cam_position: str
) -> str:
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return fallback_cam_crop(1920, 1080, cam_position)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        if not hasattr(cv2, "CascadeClassifier"):
            cap.release()
            return fallback_cam_crop(width, height, cam_position)

        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        face_cascade = cv2.CascadeClassifier(cascade_path)

        candidate_positions = (
            ["bottom-left", "bottom-right", "top-left", "top-right"]
            if cam_position == "auto"
            else [cam_position]
        )

        detections_by_pos = {pos: [] for pos in candidate_positions}
        sample_count = 16
        duration = max(1.0, end_time - start_time)

        for idx in range(sample_count):
            ts = start_time + (duration * (idx + 0.5) / sample_count)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            for pos in candidate_positions:
                qx1, qy1, qx2, qy2 = get_quadrant_bounds(width, height, pos)
                roi = gray[qy1:qy2, qx1:qx2]
                faces = face_cascade.detectMultiScale(
                    roi,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(40, 40),
                )
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda box: box[2] * box[3])
                    detections_by_pos[pos].append((qx1 + fx, qy1 + fy, fw, fh))

        cap.release()

        best_pos = max(candidate_positions, key=lambda p: len(detections_by_pos[p]))
        best_faces = detections_by_pos[best_pos]

        if not best_faces:
            print(f"Wajah tidak terdeteksi otomatis, memakai crop preset [{best_pos}].")
            return fallback_cam_crop(width, height, best_pos)

        med_fx = statistics.median(f[0] for f in best_faces)
        med_fy = statistics.median(f[1] for f in best_faces)
        med_fw = statistics.median(f[2] for f in best_faces)
        med_fh = statistics.median(f[3] for f in best_faces)

        face_cx = med_fx + (med_fw / 2.0)
        face_cy = med_fy + (med_fh / 2.0)

        target_ar = 1080.0 / 760.0
        crop_h = int(round(max(med_fh * 3.0, 0.24 * height)))
        crop_h = min(crop_h, int(0.42 * height))
        crop_w = int(round(crop_h * target_ar))

        if crop_w > width:
            crop_w = width
            crop_h = int(round(crop_w / target_ar))

        x1 = int(round(face_cx - (crop_w / 2.0)))
        y1 = int(round(face_cy - (crop_h * 0.44)))

        x1 = max(0, min(width - crop_w, x1))
        y1 = max(0, min(height - crop_h, y1))

        print(
            f"Facecam locked [{best_pos}] ({len(best_faces)}/{sample_count} frame): "
            f"crop={crop_w}:{crop_h}:{x1}:{y1}"
        )
        return f"crop={crop_w}:{crop_h}:{x1}:{y1}"
    except Exception as err:
        print(f"Deteksi wajah fallback karena error: {err}")
        return fallback_cam_crop(1920, 1080, cam_position)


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


def build_video_filter(cam_crop: str | None, ass_file: str, fade_dur: float, fade_out_start: float) -> str:
    if cam_crop:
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
    is_split = CAM_POSITION in SPLIT_CAM_MODES
    margin_v = 745 if is_split else 210

    for i, clip in enumerate(clips, start=1):
        start = float(clip["start"])
        end = float(clip["end"])
        clip_duration = max(0.5, end - start)
        fade_out_start = max(0.0, clip_duration - fade_dur)

        cat_slug = sanitize_filename(clip.get("category", "klip"))
        title_slug = sanitize_filename(clip.get("title", f"part_{i}"))
        ass_file = f"clip_{i}.ass"
        out_file = f"output_clips/clip_{i}_{cat_slug}_{title_slug}.mp4"

        create_ass_for_clip(captions, start, end, ass_file, margin_v)
        cam_crop = (
            detect_facecam_crop(video_path, start, end, CAM_POSITION)
            if is_split
            else None
        )
        filter_complex = build_video_filter(cam_crop, ass_file, fade_dur, fade_out_start)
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
    captions = build_short_captions(segments, max_words=5, max_chars=32)
    clips = select_clips_with_gemini(segments, "input.mp4")
    print("Klip terpilih:", json.dumps(clips, indent=2))
    render_clips("input.mp4", captions, clips)
    print("Selesai! Semua klip berhasil dirender.")
