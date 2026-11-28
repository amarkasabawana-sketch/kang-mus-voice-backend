#!/bin/bash
set -e
npm install
# Piper TTS Bahasa Indonesia (id_ID-news_tts-medium, suara pria, ~64 MB).
# Kalau unduhan gagal, server tetap jalan dan memakai speechSynthesis browser
# sebagai fallback sementara — jawaban tetap dari Groq LLM yang real.
mkdir -p /opt/piper
cd /opt/piper
if [ ! -f piper ]; then
  curl -L -o piper.tar.gz https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz || true
  tar -xzf piper.tar.gz || true
  find . -name piper -type f | head -1 | xargs -I{} cp {} ./piper || true
  chmod +x ./piper || true
fi
if [ ! -f id_ID-news_tts-medium.onnx ]; then
  curl -L -o id_ID-news_tts-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx || true
  curl -L -o id_ID-news_tts-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx.json || true
fi
echo "PIPER_BIN=/opt/piper/piper" >> $RENDER_ENV_FILE 2>/dev/null || true
ls -lh /opt/piper || true
