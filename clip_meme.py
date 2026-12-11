import json
import os
import re
import subprocess
import textwrap
import time
import urllib.request
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ==========================================
# KONFIGURASI DARI FORM GITHUB ACTIONS
# ==========================================
VIDEO_URL = os.environ.get("VIDEO_URL", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
BRIEF = os.environ.get(
    "BRIEF",
    "Konten livestreaming / masak / IRL seru. Cari momen paling lucu, jahil, panik, atau reaksi pecah.",
).strip()
CLIP_COUNT = max(1, min(15, int(os.environ.get("CLIP_COUNT", "5") or "5")))
MANUAL_CLIPS = os.environ.get("MANUAL_CLIPS", "").strip()
DEFAULT_CROP_X = float(os.environ.get("CROP_X", "0.0") or "0.0")
LOGO_MODE = os.environ.get("LOGO_MODE", "on").strip().lower()

OUTPUT_DIR = "hasil_clip"
FONT_PATH = "Anton-Regular.ttf"

# Dimensi Kanvas 9:16 + Kotak Meme 1:1 + Header Putih
CANVAS_W, CANVAS_H = 1080, 1920
HEADER_H = 210
VIDEO_SIZE = 1080
CARD_TOP_Y = (CANVAS_H - (HEADER_H + VIDEO_SIZE)) // 2  # Y = 315
VIDEO_TOP_Y = CARD_TOP_Y + HEADER_H                     # Y = 525
VIDEO_BOTTOM_Y = VIDEO_TOP_Y + VIDEO_SIZE               # Y = 1605

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]


def ensure_font(font_path: str) -> str:
    """Unduh font Anton tebal secara otomatis jika belum ada."""
    if os.path.exists(font_path):
        return font_path
    url = "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf"
    try:
        urllib.request.urlretrieve(url, font_path)
        return font_path
    except Exception:
        for fallback in [
            "/usr/share/fonts/truetype/montserrat/Montserrat-ExtraBold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]:
            if os.path.exists(fallback):
                return fallback
        raise FileNotFoundError("Font tidak ditemukan.")


def sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return cleaned[:40] if cleaned else "klip_meme"


def prepare_watermark(output_png: str = "prepared_meme_wm.png") -> bool:
    """Cari watermark.png atau logo.png, potong area kosong transparan, dan beri bayangan halus."""
    valid_exts = (".png", ".jpg", ".jpeg", ".webp")
    candidates = []

    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("output_clips", OUTPUT_DIR)]
        for fname in files:
            lower = fname.lower()
            if lower.startswith(("prepared_", "temp_")):
                continue
            if lower.endswith(valid_exts) and ("watermark" in lower or "logo" in lower):
                full_path = os.path.join(root, fname)
                priority = 0 if "watermark" in lower else 1
                candidates.append((priority, full_path))

    if not candidates:
        print("PERINGATAN: File logo.png / watermark.png tidak ditemukan.")
        return False

    candidates.sort(key=lambda item: item[0])
    chosen_path = candidates[0][1]
    print(f"Memakai watermark dari file: {chosen_path}")

    img = Image.open(chosen_path).convert("RGBA")

    # Potong ruang kosong transparan di pinggir logo agar ukurannya tidak menyusut
    alpha = img.getchannel("A")
    bbox = alpha.point(lambda p: 255 if p > 12 else 0).getbbox()
    if bbox:
        img = img.crop(bbox)

    # Ukuran pas di pojok kanan bawah dalam kotak video 1:1
    target_max_w, target_max_h = 260, 115
    scale = min(target_max_w / max(1, img.width), target_max_h / max(1, img.height))
    new_w = max(1, int(round(img.width * scale)))
    new_h = max(1, int(round(img.height * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    pad = 12
    canvas = Image.new("RGBA", (new_w + pad * 2, new_h + pad * 2), (0, 0, 0, 0))
    shadow_mask = img.getchannel("A")
    shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 185))
    shadow_canvas = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow_canvas.paste(shadow_layer, (pad, pad + 2), mask=shadow_mask)
    shadow_canvas = shadow_canvas.filter(ImageFilter.GaussianBlur(radius=5))

    canvas = Image.alpha_composite(canvas, shadow_canvas)
    canvas.paste(img, (pad, pad), mask=img)
    canvas.save(output_png, "PNG")
    return True


def create_header_image(headline: str, temp_png: str, font_path: str) -> None:
    """Membuat bar putih atas dengan teks hitam tebal lowercase rata tengah."""
    text = " ".join(headline.strip().lower().split())
    if not text:
        text = "momen paling kocak di live ini"

    img = Image.new("RGB", (CANVAS_W, HEADER_H), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    max_width = CANVAS_W - 90
    font_size = 76
    font = ImageFont.truetype(font_path, font_size)

    while font_size > 44:
        font = ImageFont.truetype(font_path, font_size)
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            break
        font_size -= 2

    bbox = draw.textbbox((0, 0), text, font=font)
    if (bbox[2] - bbox[0]) > max_width:
        lines = textwrap.wrap(text, width=26)[:2]
        rendered_text = "\n".join(lines)
        bbox = draw.multiline_textbbox((0, 0), rendered_text, font=font, align="center", spacing=8)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (CANVAS_W - tw) / 2 - bbox[0]
        y = (HEADER_H - th) / 2 - bbox[1]
        draw.multiline_text((x, y), rendered_text, fill=(0, 0, 0), font=font, align="center", spacing=8)
    else:
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (CANVAS_W - tw) / 2 - bbox[0]
        y = (HEADER_H - th) / 2 - bbox[1]
        draw.text((x, y), text, fill=(0, 0, 0), font=font)

    img.save(temp_png, "PNG")


def get_yt_base_cmd() -> list[str]:
    cmd = ["yt-dlp", "--no-playlist"]
    if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0:
        cmd.extend(["--cookies", "cookies.txt"])
    return cmd


def download_full_video(url: str, output_path: str = "input.mp4") -> None:
    print(f"Mengunduh video penuh dari: {url}")
    fmt = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
    attempts = [
        get_yt_base_cmd() + ["-f", fmt, "--merge-output-format", "mp4", "-o", output_path, url],
        get_yt_base_cmd() + [
            "--extractor-args", "youtube:player_client=tv,android_vr,web_safari",
            "-f", fmt, "--merge-output-format", "mp4", "-o", output_path, url,
        ],
    ]
    last_err = None
    for idx, cmd in enumerate(attempts, start=1):
        try:
            print(f"Percobaan download ke-{idx}...")
            subprocess.run(cmd, check=True)
            return
        except subprocess.CalledProcessError as err:
            last_err = err
    raise last_err


def download_segment(url: str, start_time: str, end_time: str, temp_raw: str) -> None:
    """Unduh khusus potongan detik tertentu untuk mode manual cepat."""
    fmt = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
    cmd = get_yt_base_cmd() + [
        "-f", fmt,
        "--merge-output-format", "mp4",
        "--download-sections", f"*{start_time}-{end_time}",
        "--force-keyframes-at-cuts",
        "-o", temp_raw,
        url,
    ]
    subprocess.run(cmd, check=True)


def get_video_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def extract_audio(video_path: str, audio_path: str = "audio.wav") -> None:
    print("Mengekstrak audio untuk transkrip AI...")
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path],
        check=True,
    )


def transcribe_audio(audio_path: str, brief_context: str) -> list:
    print("Membuat transkrip dengan faster-whisper...")
    model = WhisperModel("small", device="cpu", compute_type="int8")
    keywords = ", ".join(dict.fromkeys(re.findall(r"\b[A-Za-z0-9.]{3,}\b", brief_context)))[:300]
    prompt = f"Transkrip Bahasa Indonesia percakapan livestreaming. Kata kunci: {keywords}."
    segments_gen, _ = model.transcribe(
        audio_path,
        language="id",
        initial_prompt=prompt,
        beam_size=5,
        vad_filter=True,
    )
    return list(segments_gen)


def call_gemini_with_fallback(prompt: str) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    last_error = None
    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 4):
            try:
                print(f"Meminta analisis momen ke {model_name} (percobaan {attempt}/3)...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                if response.text:
                    return response.text
            except Exception as err:
                last_error = err
                if "404" in str(err) or "NOT_FOUND" in str(err):
                    break
                time.sleep(attempt * 4)
    raise RuntimeError(f"Semua model Gemini gagal: {last_error}")


def select_meme_clips_with_ai(segments: list, video_path: str, brief_context: str, desired_count: int) -> list[dict]:
    total_duration = max((segments[-1].end if segments else 0.0), get_video_duration(video_path))
    transcript_lines = [f"[{s.start:.2f} - {s.end:.2f}] {s.text.strip()}" for s in segments]

    # Ambil sampel maksimal 650 baris jika video sangat panjang
    if len(transcript_lines) > 650:
        step = len(transcript_lines) / 650.0
        transcript_lines = [transcript_lines[int(i * step)] for i in range(650)]

    full_transcript = "\n".join(transcript_lines)
    prompt = f"""
Kamu adalah editor klip viral TikTok/Reels/Shorts dengan konsep Minimalist Meme (kotak video 1:1 dengan judul singkat huruf kecil di bar putih atas).
BRIEF VIDEO:
"{brief_context}"

Pilih hingga {desired_count} momen paling lucu, jahil, panik, canggung, atau pecah dari transkrip berikut (tanpa tumpang tindih timestamp).
ATURAN KETAT:
1. Durasi tiap klip 20 sampai 38 detik (mulai tepat 0.5-1 detik sebelum aksi/reaksi lucu terjadi, potong bersih saat tawa selesai).
2. Buat `headline`: kalimat pendek bergaya celetukan tongkrongan Indonesia, HURUF KECIL SEMUA (lowercase), 4 sampai 6 kata saja, memancing penasaran tanpa membocorkan akhir klip (contoh: "dikerjain loh ya si botak", "niatnya bantuin malah rusuh", "panik banget mukanya anjir").
3. Output WAJIB JSON array murni:
[
  {{
    "slug": "dikerjain_si_botak",
    "headline": "dikerjain loh ya si botak",
    "start": 120.5,
    "end": 149.0
  }}
]

Transkrip:
{full_transcript}
"""
    raw_json = call_gemini_with_fallback(prompt)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json.strip(), flags=re.IGNORECASE).strip()
    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
        parsed = parsed.get("clips") or next((v for v in parsed.values() if isinstance(v, list)), [])

    results = []
    for idx, item in enumerate(parsed[:desired_count], start=1):
        s = max(0.0, float(item["start"]))
        e = min(total_duration, float(item["end"])) if total_duration > 0 else float(item["end"])
        if e - s < 5.0:
            continue
        headline = str(item.get("headline", "momen paling kocak hari ini")).strip().lower()
        slug = sanitize_filename(item.get("slug", headline))
        results.append({
            "index": idx,
            "output_name": f"clip_{idx:02d}_{slug}.mp4",
            "start": s,
            "end": e,
            "headline": headline,
            "crop_x": DEFAULT_CROP_X,
            "is_timestamp_str": False,
        })
    return results


def parse_manual_clips(raw_input: str) -> list[dict]:
    """Format: mulai-selesai|headline  (pisahkan dengan ; untuk banyak klip)."""
    clips = []
    entries = [x.strip() for x in raw_input.replace("\n", ";").split(";") if x.strip()]
    for idx, entry in enumerate(entries, start=1):
        parts = [p.strip() for p in entry.split("|")]
        if len(parts) < 2 or "-" not in parts[0]:
            raise ValueError(f"Format klip ke-{idx} salah: '{entry}'. Contoh benar: 01:39:40-01:40:08|dikerjain loh ya si botak")
        s_str, e_str = [t.strip() for t in parts[0].split("-", 1)]
        headline = parts[1].lower()
        crop_x = float(parts[2]) if len(parts) >= 3 and parts[2] else DEFAULT_CROP_X
        slug = sanitize_filename(headline)
        clips.append({
            "index": idx,
            "output_name": f"clip_{idx:02d}_{slug}.mp4",
            "start": s_str,
            "end": e_str,
            "headline": headline,
            "crop_x": crop_x,
            "is_timestamp_str": True,
        })
    return clips


def render_single_clip(source_video: str, clip_cfg: dict, font_path: str, has_wm: bool, wm_path: str) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, clip_cfg["output_name"])
    temp_header = f"temp_header_{clip_cfg['index']}.png"

    create_header_image(clip_cfg["headline"], temp_header, font_path)

    crop_x = max(-1.0, min(1.0, float(clip_cfg["crop_x"])))
    crop_x_expr = f"(iw-{VIDEO_SIZE})/2 + ((iw-{VIDEO_SIZE})/2)*{crop_x}"

    base_filter = (
        f"[0:v]scale='if(gt(iw/ih,1),-2,{VIDEO_SIZE})':'if(gt(iw/ih,1),{VIDEO_SIZE},-2)',"
        f"crop={VIDEO_SIZE}:{VIDEO_SIZE}:{crop_x_expr}:(ih-{VIDEO_SIZE})/2,"
        f"pad={CANVAS_W}:{CANVAS_H}:0:{VIDEO_TOP_Y}:black[canvas];"
        f"[canvas][1:v]overlay=0:{CARD_TOP_Y}[with_header]"
    )

    cmd = ["ffmpeg", "-y"]
    if clip_cfg["is_timestamp_str"]:
        cmd.extend(["-i", source_video])
    else:
        dur = max(1.0, float(clip_cfg["end"]) - float(clip_cfg["start"]))
        cmd.extend(["-ss", str(clip_cfg["start"]), "-t", str(dur), "-i", source_video])

    cmd.extend(["-i", temp_header])

    if has_wm:
        cmd.extend(["-i", wm_path])
        wm_filter = (
            f";[2:v]format=rgba,colorchannelmixer=aa=0.92[wm];"
            f"[with_header][wm]overlay={CANVAS_W}-w-28:{VIDEO_BOTTOM_Y}-h-24[outv]"
        )
        filter_complex = base_filter + wm_filter
    else:
        filter_complex = base_filter.replace("[with_header]", "[outv]")

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-map", "0:a?",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "21",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        out_path,
    ])

    try:
        print(f"Merender {out_path} | Headline: '{clip_cfg['headline']}'...")
        subprocess.run(cmd, check=True)
    finally:
        if os.path.exists(temp_header):
            os.remove(temp_header)


if __name__ == "__main__":
    if not VIDEO_URL:
        raise ValueError("VIDEO_URL wajib diisi.")

    active_font = ensure_font(FONT_PATH)
    wm_file = "prepared_meme_wm.png"
    has_watermark = (LOGO_MODE != "off") and prepare_watermark(wm_file)

    if MANUAL_CLIPS:
        # Mode Manual Timestamp (Cepat)
        clip_items = parse_manual_clips(MANUAL_CLIPS)
        for item in clip_items:
            temp_seg = f"temp_seg_{item['index']}.mp4"
            try:
                download_segment(VIDEO_URL, item["start"], item["end"], temp_seg)
                render_single_clip(temp_seg, item, active_font, has_watermark, wm_file)
            finally:
                if os.path.exists(temp_seg):
                    os.remove(temp_seg)
    else:
        # Mode Otomatis AI (Whisper + Gemini)
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY wajib ada untuk mode otomatis AI.")
        download_full_video(VIDEO_URL, "input.mp4")
        extract_audio("input.mp4", "audio.wav")
        segments = transcribe_audio("audio.wav", BRIEF)
        clip_items = select_meme_clips_with_ai(segments, "input.mp4", BRIEF, CLIP_COUNT)
        print("Klip AI terpilih:", json.dumps(clip_items, indent=2))
        for item in clip_items:
            render_single_clip("input.mp4", item, active_font, has_watermark, wm_file)

    print("Selesai! Semua klip meme berhasil dirender.")
