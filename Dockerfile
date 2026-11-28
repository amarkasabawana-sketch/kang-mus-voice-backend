# Kang Mus voice backend — image untuk Koyeb (Free, tanpa kartu).
# Koyeb menjalankan image ini dari repo GitHub kang-mus-voice-backend.
# Piper TTS Bahasa Indonesia diunduh saat build lewat build.sh ke /opt/piper.
FROM node:20-slim

WORKDIR /app

# curl + tar dibutuhkan build.sh untuk mengunduh Piper.
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates tar \
    && rm -rf /var/lib/apt/lists/*

COPY package.json ./
RUN npm install --omit=dev

COPY server.js build.sh README.md ./

RUN chmod +x build.sh && ./build.sh

# Piper sudah ada di dalam image; server.js membacanya dari env ini.
ENV PIPER_BIN=/opt/piper/piper
ENV PIPER_MODEL=/opt/piper/id_ID-news_tts-medium.onnx
# PORT diisi otomatis oleh Koyeb saat runtime; server.js memakai process.env.PORT.

EXPOSE 8000

CMD ["node", "server.js"]
