name: AI Video Clipper

on:
  workflow_dispatch:
    inputs:
      video_url:
        description: "Link video YouTube atau file Google Drive publik"
        required: true
        type: string
      cam_position:
        description: "Posisi Facecam Streamer ('auto' deteksi otomatis, 'center' untuk non-gaming)"
        required: true
        default: "bottom-left"
        type: choice
        options:
          - bottom-left
          - bottom-right
          - top-left
          - top-right
          - auto
          - center

jobs:
  clip-video:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: "pip"

      - name: Setup Deno (JS Runtime untuk yt-dlp)
        uses: denoland/setup-deno@v2

      - name: Install FFmpeg & Font Montserrat
        run: sudo apt-get update && sudo apt-get install -y ffmpeg fonts-montserrat

      - name: Install Python dependencies
        run: pip install -U -r requirements.txt

      - name: Jalankan PO Token Server (Anti-Bot YouTube)
        run: docker run --name bgutil-provider -d --init -p 127.0.0.1:4416:4416 brainicism/bgutil-ytdlp-pot-provider

      - name: Siapkan Cookies YouTube
        env:
          YT_COOKIES: ${{ secrets.YT_COOKIES }}
        run: |
          if [ -n "$YT_COOKIES" ]; then
            printf '%s' "$YT_COOKIES" > cookies.txt
          fi

      - name: Jalankan AI Clipper
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          VIDEO_URL: ${{ github.event.inputs.video_url }}
          CAM_POSITION: ${{ github.event.inputs.cam_position }}
        run: python clipper.py

      - name: Upload hasil klip
        uses: actions/upload-artifact@v4
        with:
          name: hasil-klip-ai
          path: output_clips/*.mp4
