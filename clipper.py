import difflib
import json
import os
import re
import statistics
import subprocess
import textwrap
import time
import cv2
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFilter, ImageFont

VIDEO_URL = os.environ.get("VIDEO_URL", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
BRIEF = os.environ.get(
    "BRIEF",
    "Konten gaming/livestreaming seru. Cari momen epic, lucu, plot twist, atau reaksi pecah dengan gaya hook ala Dunia Games.",
).strip()
CLIP_COUNT = max(1, min(15, int(os.environ.get("CLIP_COUNT", "5") or "5")))
CAM_POSITION = os.environ.get("CAM_POSITION", "bottom-right").strip().lower()
CUSTOM_CAM_BOX = os.environ.get("CUSTOM_CAM_BOX", "").strip()
LOGO_POSITION = os.environ.get("LOGO_POSITION", "top-center").strip().lower()

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

SPLIT_CAM_MODES = {"bottom-left", "bottom-right", "top-left", "top-right", "auto"}
HOOK_DURATION = 3.5


def build_ass_header(margin_v: int) -> str:
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Montserrat,60,&H00FFFFFF,&H0000D7FF,&H000B0B0B,&H85000000,-1,0,0,0,100,100,0.6,0,1,4.0,2.0,2,70,70,{margin_v},1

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


def load_montserrat_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/montserrat/Montserrat-ExtraBold.ttf",
        "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def find_and_prepare_logo(output_png: str = "prepared_logo.png") -> bool:
    """Mencari logo, memotong ruang kosong transparan di pinggirnya, lalu memperbesar & memberi bayangan kontras."""
    valid_exts = (".png", ".jpg", ".jpeg", ".webp")
    candidates = []

    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "output_clips"]
        for fname in files:
            lower = fname.lower()
            if lower == "prepared_logo.png" or lower.startswith("hook_"):
                continue
            if lower.endswith(valid_exts) and ("logo" in lower or "watermark" in lower):
                full_path = os.path.join(root, fname)
                priority = 0 if full_path in ("./logo.png", "logo.png") else 1
                candidates.append((priority, full_path))

    if not candidates:
        root_files = [f for f in os.listdir(".") if not f.startswith(".")]
        print(f"PERINGATAN: File logo tidak ditemukan! Daftar file di repo: {root_files}")
        return False

    candidates.sort(key=lambda item: item[0])
    chosen_path = candidates[0][1]
    print(f"File logo ditemukan: {chosen_path}")

    img = Image.open(chosen_path).convert("RGBA")

    # Potong area transparan kosong di sekeliling objek logo agar tidak mengecil
    alpha = img.getchannel("A")
    bbox = alpha.point(lambda p: 255 if p > 12 else 0).getbbox()
    if bbox:
        img = img.crop(bbox)

    # Ubah ukuran objek logo asli agar proporsional dan besar di layar (lebar maks 440px, tinggi maks 190px)
    target_max_w, target_max_h = 440, 190
    scale = min(target_max_w / max(1, img.width), target_max_h / max(1, img.height))
    new_w = max(1, int(round(img.width * scale)))
    new_h = max(1, int(round(img.height * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Tambahkan bayangan gelap lembut agar teks putih logo terbaca jelas di atas background terang
    pad = 18
    canvas = Image.new("RGBA", (new_w + pad * 2, new_h + pad * 2), (0, 0, 0, 0))
    shadow_mask = img.getchannel("A")
    shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 195))
    shadow_canvas = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow_canvas.paste(shadow_layer, (pad, pad + 3), mask=shadow_mask)
    shadow_canvas = shadow_canvas.filter(ImageFilter.GaussianBlur(radius=7))

    canvas = Image.alpha_composite(canvas, shadow_canvas)
    canvas.paste(img, (pad, pad), mask=img)
    canvas.save(output_png, "PNG")

    print(f"Logo selesai dipotong & diperbesar menjadi {canvas.width}x{canvas.height} px -> {output_png}")
    return True


def create_hook_card_png(hook_title: str, sub_label: str, output_png: str) -> None:
    """Kartu judul pembuka (tampil 0 - 3.5 detik awal klip)."""
    width, height = 1080, 1920
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    title_font = load_montserrat_font(52)
    sub_font = load_montserrat_font(26)

    raw_title = " ".join(hook_title.strip().upper().split())
    if not raw_title:
        raw_title = "MOMEN PALING PECAH DI VIDEO INI!"

    wrapped_lines = textwrap.wrap(raw_title, width=24)[:4]
    clean_sub = " ".join(sub_label.strip().upper().split())[:42]

    line_heights = []
    line_widths = []
    for line in wrapped_lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        line_widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])

    sub_w, sub_h = 0, 0
    if clean_sub:
        sbbox = draw.textbbox((0, 0), clean_sub, font=sub_font)
        sub_w = sbbox[2] - sbbox[0]
        sub_h = sbbox[3] - sbbox[1]

    line_spacing = 15
    total_text_h = sum(line_heights) + line_spacing * max(0, len(wrapped_lines) - 1)
    if clean_sub:
        total_text_h += 26 + sub_h

    pad_x = 50
    pad_y = 40
    box_w = min(960, max(max(line_widths, default=400), sub_w) + pad_x * 2)
    box_h = total_text_h + pad_y * 2

    box_x1 = (width - box_w) // 2
    box_y1 = int(height * 0.54) - (box_h // 2)
    box_x2 = box_x1 + box_w
    box_y2 = box_y1 + box_h

    draw.rounded_rectangle(
        [box_x1 + 6, box_y1 + 10, box_x2 + 6, box_y2 + 10],
        radius=26,
        fill=(0, 0, 0, 130),
    )
    draw.rounded_rectangle(
        [box_x1, box_y1, box_x2, box_y2],
        radius=26,
        fill=(14, 16, 22, 232),
        outline=(255, 255, 255, 150),
        width=3,
    )

    cur_y = box_y1 + pad_y
    for idx, line in enumerate(wrapped_lines):
        lw = line_widths[idx]
        lx = (width - lw) // 2
        is_highlight = ('"' in line or "“" in line) or (
            idx == len(wrapped_lines) - 1 and len(wrapped_lines) > 1
        )
        text_color = (255, 214, 51, 255) if is_highlight else (255, 255, 255, 255)

        draw.text((lx + 2, cur_y + 3), line, font=title_font, fill=(0, 0, 0, 210))
        draw.text((lx, cur_y), line, font=title_font, fill=text_color)
        cur_y += line_heights[idx] + line_spacing

    if clean_sub:
        cur_y += 10
        sx = (width - sub_w) // 2
        draw.text((sx, cur_y), clean_sub, font=sub_font, fill=(255, 214, 51, 255))

    img.save(output_png, "PNG")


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


def transcribe_audio(audio_path: str, brief_context: str) -> list:
    print("Membuat transkrip akurat dengan faster-whisper (small, beam_size=5)...")
    model = WhisperModel("small", device="cpu", compute_type="int8")
    keywords = ", ".join(
        dict.fromkeys(re.findall(r"\b[A-Za-z0-9.]{3,}\b", brief_context))
    )[:350]
    context_prompt = (
        f"Transkrip Bahasa Indonesia. Istilah penting dalam video: {keywords}. "
        "Istilah umum: topup, gacha, frame, stat langka, reward, event, skill, "
        "true ending, canon ending, voting, viewer, cutscene, livestream, guys, bro."
    )
    segments_gen, _ = model.transcribe(
        audio_path,
        language="id",
        initial_prompt=context_prompt,
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=True,
        vad_filter=True,
    )
    return list(segments_gen)


def extract_word_tokens(segments: list) -> list:
    """Mengambil daftar token kata lengkap dengan timestamp presisi."""
    tokens = []
    for seg in segments:
        words = getattr(seg, "words", None)
        if not words:
            clean = escape_ass_text(seg.text).upper()
            if clean:
                tokens.append({"start": seg.start, "end": seg.end, "text": clean})
            continue

        for w in words:
            clean = escape_ass_text(w.word).upper()
            if clean:
                tokens.append({"start": w.start, "end": w.end, "text": clean})
    return tokens


def group_tokens_into_captions(tokens: list, max_words: int = 4, max_chars: int = 24) -> list:
    """Mengelompokkan token kata menjadi potongan 2-4 kata yang padat untuk subtitle."""
    captions = []
    sentence_endings = (".", ",", "!", "?", ";", ":")
    chunk = []
    char_count = 0

    for tok in tokens:
        word_text = tok["text"]
        if chunk and (tok["start"] - chunk[-1]["end"] > 0.75):
            captions.append(
                {
                    "start": chunk[0]["start"],
                    "end": chunk[-1]["end"],
                    "words": chunk,
                }
            )
            chunk = []
            char_count = 0

        chunk.append(tok)
        char_count += len(word_text) + 1

        hit_punctuation = word_text.endswith(sentence_endings)
        hit_limit = len(chunk) >= max_words or char_count >= max_chars

        if hit_punctuation or hit_limit:
            captions.append(
                {
                    "start": chunk[0]["start"],
                    "end": chunk[-1]["end"],
                    "words": chunk,
                }
            )
            chunk = []
            char_count = 0

    if chunk:
        captions.append(
            {
                "start": chunk[0]["start"],
                "end": chunk[-1]["end"],
                "words": chunk,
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
                        "hook_title": str(
                            item.get("hook_title", item.get("title", "MOMEN EPIC VIDEO INI"))
                        ),
                        "sub_label": str(
                            item.get("sub_label", f"MOMEN {item.get('category', 'PILIHAN')}")
                        ),
                        "start": s,
                        "end": e,
                    }
                )
        except (TypeError, ValueError):
            continue

    return valid_clips


def analyze_transcript_block(
    transcript_block: str, block_duration: float, target_count: int, brief_context: str
) -> list:
    prompt = f"""
Kamu adalah editor klip viral (TikTok/Reels/Shorts) profesional.
Ikuti BRIEF KHUSUS VIDEO INI sebagai panduan utama pemilihan momen, sudut pandang (clip angle), dan gaya penulisan judul:
BRIEF:
"{brief_context}"

Baca potongan transkrip ber-timestamp berikut, lalu pilih hingga {target_count} momen paling kuat, menarik, dan sesuai dengan poin-poin pada brief di atas (tanpa tumpang tindih timestamp).

Aturan Pemilihan & Judul Hook:
- Jika brief mencantumkan daftar konteks dan Klip Angle, sesuaikan pemilihan momen dan `hook_title` dengan angle tersebut.
- Sertakan 3-5 detik konteks awal (build-up) sebelum puncak momen, dan akhiri setelah punchline selesai.
- Durasi tiap klip antara 20 sampai 58 detik.
- Buat `hook_title`: judul pembuka singkat (maksimal 10 kata, huruf kapital, memancing rasa penasaran, gunakan tanda kutip untuk inti ucapan/kejadian).
- Buat `sub_label`: tag singkat 2-4 kata untuk baris bawah kartu judul (contoh: `MOMEN EPIC • KOF LEGEND`).
- Output WAJIB berupa JSON array murni seperti format ini:
[
  {{
    "category": "Epic",
    "title": "gacha_dapat_orochi",
    "hook_title": "GACHA WINDAH BERUNTUNG?! LANGSUNG DAPAT \\"OROCHI\\"",
    "sub_label": "MOMEN GACHA • KOF LEGEND",
    "start": 12.5,
    "end": 48.0
  }}
]

Transkrip:
{transcript_block}
"""
    raw_json = call_gemini_with_fallback(prompt)
    return parse_clips_json(raw_json, block_duration)


def select_clips_with_gemini(segments: list, video_path: str, brief_context: str, desired_count: int) -> list:
    print(f"Menganalisis momen terbaik sesuai brief (target {desired_count} klip)...")
    video_duration = get_video_duration(video_path)

    if not segments:
        if video_duration >= 5.0:
            return [
                {
                    "category": "Highlight",
                    "title": "highlight_utama",
                    "hook_title": "MOMEN PALING PECAH DI VIDEO INI!",
                    "sub_label": "HIGHLIGHT • PILIHAN",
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
        num_blocks = max(1, (len(transcript_lines) + chunk_size - 1) // chunk_size)
        per_block = max(1, (desired_count + num_blocks - 1) // num_blocks)
        for idx in range(0, len(transcript_lines), chunk_size):
            block = "\n".join(transcript_lines[idx : idx + chunk_size])
            print(f"Menganalisis bagian transkrip ke-{(idx // chunk_size) + 1}...")
            clips.extend(analyze_transcript_block(block, total_duration, per_block, brief_context))
    else:
        full_transcript = "\n".join(transcript_lines)
        clips = analyze_transcript_block(full_transcript, total_duration, desired_count, brief_context)

    if not clips and total_duration >= 5.0:
        clips = [
            {
                "category": "Highlight",
                "title": "highlight_utama",
                "hook_title": "MOMEN PALING PECAH DI VIDEO INI!",
                "sub_label": "HIGHLIGHT • PILIHAN",
                "start": 0.0,
                "end": min(55.0, total_duration),
            }
        ]

    return clips[:desired_count]


def refine_clip_tokens_with_gemini(clip_tokens: list, brief_context: str) -> list:
    """Mengoreksi kata-kata yang salah dengar oleh Whisper sambil menjaga timestamp per-kata tetap sinkron."""
    if not clip_tokens:
        return clip_tokens

    raw_sentence = " ".join(tok["text"] for tok in clip_tokens)
    prompt = f"""
Kamu adalah korektor subtitle Bahasa Indonesia & istilah gaming/pop-culture.
Konteks video: "{brief_context[:500]}"

Tugasmu: Perbaiki HANYA kata-kata yang salah dengar/typo akibat transkrip otomatis (misalnya istilah Inggris, nama karakter/game, atau bahasa gaul Indonesia yang meleset bunyinya).
ATURAN KETAT:
- JANGAN meringkas, menambah penjelasan, atau mengubah urutan kalimat.
- Pertahankan jumlah kata semirip mungkin dengan teks asli agar sinkronisasi waktu per-kata tidak bergeser.
- Output WAJIB JSON object: {{"corrected_text": "..."}}

Teks transkrip asli:
{raw_sentence}
"""
    try:
        raw_res = call_gemini_with_fallback(prompt)
        cleaned = raw_res.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
        parsed = json.loads(cleaned)
        corrected_str = str(parsed.get("corrected_text", "")).strip()
        if not corrected_str:
            return clip_tokens

        corr_words = [escape_ass_text(w).upper() for w in corrected_str.split() if escape_ass_text(w)]
        if not corr_words:
            return clip_tokens

        if abs(len(corr_words) - len(clip_tokens)) > max(3, int(len(clip_tokens) * 0.35)):
            return clip_tokens

        raw_words = [tok["text"] for tok in clip_tokens]
        matcher = difflib.SequenceMatcher(None, raw_words, corr_words)
        aligned_tokens = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    src = clip_tokens[i1 + offset]
                    aligned_tokens.append(
                        {"start": src["start"], "end": src["end"], "text": corr_words[j1 + offset]}
                    )
            elif tag == "replace":
                span_start = clip_tokens[i1]["start"]
                span_end = clip_tokens[i2 - 1]["end"]
                count = j2 - j1
                if count == (i2 - i1):
                    for offset in range(count):
                        src = clip_tokens[i1 + offset]
                        aligned_tokens.append(
                            {"start": src["start"], "end": src["end"], "text": corr_words[j1 + offset]}
                        )
                else:
                    step = max(0.05, (span_end - span_start) / max(1, count))
                    for offset in range(count):
                        w_s = span_start + offset * step
                        w_e = span_end if offset == count - 1 else (w_s + step)
                        aligned_tokens.append({"start": w_s, "end": w_e, "text": corr_words[j1 + offset]})
            elif tag == "insert":
                ref_idx = min(i1, len(clip_tokens) - 1)
                ref_tok = clip_tokens[ref_idx]
                for offset in range(j2 - j1):
                    aligned_tokens.append(
                        {"start": ref_tok["start"], "end": ref_tok["end"], "text": corr_words[j1 + offset]}
                    )
            elif tag == "delete":
                continue

        return aligned_tokens if aligned_tokens else clip_tokens
    except Exception as err:
        print(f"Lewati koreksi subtitle (pakai hasil Whisper langsung): {err}")
        return clip_tokens


def parse_custom_cam_box(width: int, height: int, custom_box: str) -> str | None:
    """Mengubah input koordinat manual persen (x,y,w,h) menjadi crop presisi 1080:840."""
    if not custom_box:
        return None
    try:
        parts = [float(p.strip().replace("%", "")) for p in custom_box.split(",")]
        if len(parts) != 4:
            return None
        xp, yp, wp, hp = parts
        cx = ((xp + wp / 2.0) / 100.0) * width
        cy = ((yp + hp / 2.0) / 100.0) * height
        raw_h = max(0.15 * height, (hp / 100.0) * height)
        target_ar = 1080.0 / 840.0
        crop_h = int(round(min(height, raw_h)))
        crop_w = int(round(crop_h * target_ar))
        if crop_w > width:
            crop_w = width
            crop_h = int(round(crop_w / target_ar))

        x1 = max(0, min(width - crop_w, int(round(cx - crop_w / 2.0))))
        y1 = max(0, min(height - crop_h, int(round(cy - crop_h / 2.0))))
        print(f"Memakai koordinat facecam manual: crop={crop_w}:{crop_h}:{x1}:{y1}")
        return f"crop={crop_w}:{crop_h}:{x1}:{y1}"
    except Exception:
        return None


def get_corner_bounds(width: int, height: int, position: str) -> tuple:
    corners = {
        "bottom-right": (int(0.70 * width), int(0.56 * height), width, height),
        "bottom-left": (0, int(0.56 * height), int(0.30 * width), height),
        "top-right": (int(0.70 * width), 0, width, int(0.44 * height)),
        "top-left": (0, 0, int(0.30 * width), int(0.44 * height)),
    }
    return corners.get(position, corners["bottom-right"])


def fallback_cam_crop(width: int, height: int, position: str) -> str:
    pos = "bottom-right" if position == "auto" else position
    target_ar = 1080.0 / 840.0
    ch = int(round(0.26 * height))
    cw = int(round(ch * target_ar))
    cw = min(cw, width)

    margin_x = int(0.01 * width)
    margin_y = int(0.005 * height)

    if pos == "bottom-left":
        x1 = margin_x
        y1 = max(0, height - ch - margin_y)
    elif pos == "top-left":
        x1 = margin_x
        y1 = margin_y
    elif pos == "top-right":
        x1 = max(0, width - cw - margin_x)
        y1 = margin_y
    else:
        x1 = max(0, width - cw - margin_x)
        y1 = max(0, height - ch - margin_y)

    return f"crop={cw}:{ch}:{x1}:{y1}"


def detect_global_facecam_crop(video_path: str, cam_position: str, custom_box: str = "") -> str:
    """Memindai 60 frame di seluruh video dengan filter outlier agar facecam pas di semua klip."""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return fallback_cam_crop(1920, 1080, cam_position)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

        manual_crop = parse_custom_cam_box(width, height, custom_box)
        if manual_crop:
            cap.release()
            return manual_crop

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        total_dur = (total_frames / fps) if fps > 0 else 0.0

        if not hasattr(cv2, "CascadeClassifier") or total_dur <= 1.0:
            cap.release()
            return fallback_cam_crop(width, height, cam_position)

        cascades = []
        for xml_name in (
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_frontalface_default.xml",
            "haarcascade_profileface.xml",
        ):
            xml_path = os.path.join(cv2.data.haarcascades, xml_name)
            if os.path.exists(xml_path):
                cascades.append((xml_name, cv2.CascadeClassifier(xml_path)))

        candidate_positions = (
            ["bottom-right", "bottom-left", "top-right", "top-left"]
            if cam_position == "auto"
            else [cam_position]
        )

        detections_by_pos = {pos: [] for pos in candidate_positions}
        sample_count = 60
        min_face_w = max(36, int(0.036 * width))
        min_face_h = max(36, int(0.055 * height))

        for idx in range(sample_count):
            ts = total_dur * (0.04 + 0.92 * (idx / max(1, sample_count - 1)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            for pos in candidate_positions:
                qx1, qy1, qx2, qy2 = get_corner_bounds(width, height, pos)
                roi = gray[qy1:qy2, qx1:qx2]
                roi_h, roi_w = roi.shape[:2]

                found_box = None
                for xml_name, detector in cascades:
                    faces = detector.detectMultiScale(
                        roi,
                        scaleFactor=1.08,
                        minNeighbors=4,
                        minSize=(min_face_w, min_face_h),
                    )
                    if len(faces) > 0:
                        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                        found_box = (qx1 + fx, qy1 + fy, fw, fh)
                        break

                    if "profileface" in xml_name:
                        flipped_roi = cv2.flip(roi, 1)
                        faces_flip = detector.detectMultiScale(
                            flipped_roi,
                            scaleFactor=1.08,
                            minNeighbors=4,
                            minSize=(min_face_w, min_face_h),
                        )
                        if len(faces_flip) > 0:
                            fx_f, fy, fw, fh = max(faces_flip, key=lambda b: b[2] * b[3])
                            fx = roi_w - fx_f - fw
                            found_box = (qx1 + fx, qy1 + fy, fw, fh)
                            break

                if found_box:
                    detections_by_pos[pos].append(found_box)

        cap.release()

        summary = {p: len(detections_by_pos[p]) for p in candidate_positions}
        print(f"Hasil pemindaian wajah per sudut: {summary}")

        best_pos = max(candidate_positions, key=lambda p: len(detections_by_pos[p]))
        best_faces = detections_by_pos[best_pos]

        if not best_faces:
            print(f"Wajah belum terdeteksi otomatis, memakai crop aman [{best_pos}].")
            return fallback_cam_crop(width, height, best_pos)

        med_fw_raw = statistics.median(f[2] for f in best_faces)
        filtered_faces = [
            f for f in best_faces if 0.65 * med_fw_raw <= f[2] <= 1.50 * med_fw_raw
        ] or best_faces

        med_fx = statistics.median(f[0] for f in filtered_faces)
        med_fy = statistics.median(f[1] for f in filtered_faces)
        med_fw = statistics.median(f[2] for f in filtered_faces)
        med_fh = statistics.median(f[3] for f in filtered_faces)

        face_cx = med_fx + (med_fw / 2.0)
        face_cy = med_fy + (med_fh / 2.0)

        target_ar = 1080.0 / 840.0
        crop_h = int(round(max(med_fh * 2.55, 0.24 * height)))
        crop_h = min(crop_h, int(0.32 * height))
        crop_w = int(round(crop_h * target_ar))

        if crop_w > width:
            crop_w = width
            crop_h = int(round(crop_w / target_ar))

        x1 = int(round(face_cx - (crop_w / 2.0)))
        y1 = int(round(face_cy - (crop_h * 0.43)))

        x1 = max(0, min(width - crop_w, x1))
        y1 = max(0, min(height - crop_h, y1))

        print(
            f"Facecam terkunci presisi di [{best_pos}] ({len(filtered_faces)}/{sample_count} frame): "
            f"crop={crop_w}:{crop_h}:{x1}:{y1}"
        )
        return f"crop={crop_w}:{crop_h}:{x1}:{y1}"
    except Exception as err:
        print(f"Deteksi wajah fallback karena error: {err}")
        return fallback_cam_crop(1920, 1080, cam_position)


def create_ass_for_clip(
    captions: list, start_time: float, end_time: float, ass_path: str, margin_v: int, skip_until: float = 0.0
) -> None:
    """Subtitle viral dengan sorotan kuning emas pada kata yang sedang aktif diucapkan."""
    pop_tag = r"{\fscx92\fscy92\t(0,90,\fscx100\fscy100)}"

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(build_ass_header(margin_v))
        for cap in captions:
            words = cap.get("words", [])
            if not words:
                continue

            if cap["end"] <= start_time or cap["start"] >= end_time:
                continue

            for idx, active_w in enumerate(words):
                w_start = max(0.0, active_w["start"] - start_time)
                w_end = min(end_time - start_time, active_w["end"] - start_time)

                if w_end <= skip_until:
                    continue
                w_start = max(w_start, skip_until)

                if w_end - w_start < 0.06:
                    continue

                rendered_tokens = []
                for j, token in enumerate(words):
                    if j == idx:
                        rendered_tokens.append(
                            r"{\c&H0000D7FF&\fscx108\fscy108}"
                            + token["text"]
                            + r"{\c&H00FFFFFF&\fscx100\fscy100}"
                        )
                    else:
                        rendered_tokens.append(token["text"])

                line_str = " ".join(rendered_tokens)
                prefix = pop_tag if idx == 0 else ""
                f.write(
                    f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},"
                    f"Default,,0,0,0,,{prefix}{line_str}\n"
                )


def get_logo_overlay_coords(position: str) -> str:
    coords = {
        "top-center": "(W-w)/2:42",
        "top-right": "W-w-36:90",
        "top-left": "36:90",
        "bottom-right": "W-w-145:H-h-120",
        "bottom-left": "36:H-h-220",
    }
    return coords.get(position, "(W-w)/2:42")


def build_video_filter(
    cam_crop: str | None,
    ass_file: str,
    fade_dur: float,
    fade_out_start: float,
    hook_end: float,
    has_logo: bool,
    logo_pos: str,
) -> str:
    if cam_crop:
        # Crop simetris 60% tengah (buang 20% kiri & 20% kanan) agar gameplay di tengah & bebas ujung facecam
        base_chain = (
            "[0:v]split=3[v_game_bg][v_game_fg][v_cam];"
            "[v_game_bg]scale=1080:1076:force_original_aspect_ratio=increase,"
            "crop=1080:1076,gblur=sigma=30,eq=brightness=-0.04:saturation=1.18[g_bg];"
            "[v_game_fg]crop=iw*0.60:ih:iw*0.20:0,scale=1080:-2[g_fg];"
            "[g_bg][g_fg]overlay=(W-w)/2:(H-h)/2,pad=1080:1080:0:0:color=#14161C[top];"
            f"[v_cam]{cam_crop},scale=1080:840:force_original_aspect_ratio=increase,"
            "crop=1080:840[bottom];"
            "[top][bottom]vstack=inputs=2,"
            f"ass={ass_file}[v_sub];"
        )
    else:
        base_chain = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,"
            f"ass={ass_file}[v_sub];"
        )

    card_chain = (
        f"[1:v]format=rgba,fade=t=in:st=0:d=0.25:alpha=1,fade=t=out:st={hook_end - 0.35:.2f}:d=0.35:alpha=1[card];"
        "[v_sub][card]overlay=0:0:eof_action=pass[v_card];"
    )

    if has_logo:
        xy = get_logo_overlay_coords(logo_pos)
        logo_chain = (
            "[2:v]format=rgba[logo];"
            f"[v_card][logo]overlay={xy},"
            f"fade=t=in:st=0:d={fade_dur},"
            f"fade=t=out:st={fade_out_start:.2f}:d={fade_dur}[outv]"
        )
    else:
        logo_chain = (
            f"[v_card]fade=t=in:st=0:d={fade_dur},"
            f"fade=t=out:st={fade_out_start:.2f}:d={fade_dur}[outv]"
        )

    return base_chain + card_chain + logo_chain


def render_clips(video_path: str, all_tokens: list, clips: list) -> None:
    os.makedirs("output_clips", exist_ok=True)
    fade_dur = 0.35
    is_split = CAM_POSITION in SPLIT_CAM_MODES
    margin_v = 815 if is_split else 240

    prepared_logo = "prepared_logo.png"
    has_logo = (LOGO_POSITION != "none") and find_and_prepare_logo(prepared_logo)

    if has_logo:
        print(f"Logo aktif di posisi [{LOGO_POSITION}].")
    else:
        print("Render tanpa logo.")

    global_cam_crop = (
        detect_global_facecam_crop(video_path, CAM_POSITION, CUSTOM_CAM_BOX)
        if is_split
        else None
    )

    for i, clip in enumerate(clips, start=1):
        start = float(clip["start"])
        end = float(clip["end"])
        clip_duration = max(0.5, end - start)
        fade_out_start = max(0.0, clip_duration - fade_dur)
        hook_end = min(HOOK_DURATION, max(1.5, clip_duration * 0.4))

        cat_slug = sanitize_filename(clip.get("category", "klip"))
        title_slug = sanitize_filename(clip.get("title", f"part_{i}"))
        ass_file = f"clip_{i}.ass"
        hook_png = f"hook_{i}.png"
        out_file = f"output_clips/clip_{i}_{cat_slug}_{title_slug}.mp4"

        raw_clip_tokens = [
            tok for tok in all_tokens if tok["end"] > start and tok["start"] < end
        ]
        refined_tokens = refine_clip_tokens_with_gemini(raw_clip_tokens, BRIEF)
        clip_captions = group_tokens_into_captions(refined_tokens, max_words=4, max_chars=24)

        create_hook_card_png(
            clip.get("hook_title", ""),
            clip.get("sub_label", ""),
            hook_png,
        )
        create_ass_for_clip(clip_captions, start, end, ass_file, margin_v, skip_until=hook_end)
        filter_complex = build_video_filter(
            global_cam_crop, ass_file, fade_dur, fade_out_start, hook_end, has_logo, LOGO_POSITION
        )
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
            "-loop",
            "1",
            "-t",
            f"{hook_end:.2f}",
            "-i",
            hook_png,
        ]
        if has_logo:
            cmd.extend([
                "-loop",
                "1",
                "-t",
                f"{clip_duration:.2f}",
                "-i",
                prepared_logo,
            ])

        cmd.extend([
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
        ])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    if not VIDEO_URL or not GEMINI_API_KEY:
        raise ValueError("VIDEO_URL dan GEMINI_API_KEY wajib diisi.")

    download_video(VIDEO_URL, "input.mp4")
    extract_audio("input.mp4", "audio.wav")
    segments = transcribe_audio("audio.wav", BRIEF)
    all_tokens = extract_word_tokens(segments)
    clips = select_clips_with_gemini(segments, "input.mp4", BRIEF, CLIP_COUNT)
    print("Klip terpilih:", json.dumps(clips, indent=2))
    render_clips("input.mp4", all_tokens, clips)
    print("Selesai! Semua klip berhasil dirender.")
