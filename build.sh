#!/bin/bash
set -e
# Piper TTS Bahasa Indonesia (id_ID-news_tts-medium, suara pria, ~64 MB).
# Kalau unduhan gagal, server tetap jalan dan memakai speechSynthesis browser
# sebagai fallback sementara — jawaban tetap dari Groq LLM yang real.
#
# Lokasi Piper: PIPER_DIR. Default ./piper di dalam repo — cocok untuk Glitch
# yang tidak bisa menulis ke /opt. Untuk Render/Koyeb jalankan dengan
# PIPER_DIR=/opt/piper ./build.sh (Dockerfile sudah begitu).
PIPER_DIR="${PIPER_DIR:-$PWD/piper}"
npm install
mkdir -p "$PIPER_DIR"
cd "$PIPER_DIR"
if [ ! -f piper ] || [ ! -d espeak-ng-data ]; then
  curl -L -o piper.tar.gz https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz || true
  # Ekstrak ke folder SEMENTARA di luar PIPER_DIR, lalu salin isinya.
  # JANGAN ekstrak langsung di PIPER_DIR: folder hasil ekstrak bernama
  # 'piper' dan 'cp -a piper/. .' menabrak binary 'piper' dengan error
  # "cannot overwrite directory './piper' with non-directory" (deploy gagal).
  EXTRACT_TMP="$(mktemp -d)"
  tar -xzf piper.tar.gz -C "$EXTRACT_TMP" || true
  # JANGAN hanya menyalin binary-nya: Piper butuh seluruh isi tarball —
  # file .so pendamping (libpiper_phonemize, libespeak-ng) + espeak-ng-data.
  # Tanpa itu binary gagal jalan diam-diam dan server jatuh ke suara browser.
  rm -rf ./piper
  if [ -d "$EXTRACT_TMP/piper" ]; then cp -a "$EXTRACT_TMP/piper/." . ; fi
  rm -rf "$EXTRACT_TMP" || true
  chmod +x ./piper || true
  rm -f piper.tar.gz || true
fi
if [ ! -f id_ID-news_tts-medium.onnx ]; then
  curl -L -o id_ID-news_tts-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx || true
  curl -L -o id_ID-news_tts-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx.json || true
fi
echo "PIPER_BIN=$PIPER_DIR/piper" >> $RENDER_ENV_FILE 2>/dev/null || true
ls -lh "$PIPER_DIR" || true
