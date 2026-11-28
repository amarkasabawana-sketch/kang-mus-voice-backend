# Kang Mus Voice Backend — REAL, bukan demo

Backend suara realtime untuk dashboard avatar Kang Mus.

**Alur:** mic (Vivaldi) → WebSocket `/voice` → Groq Whisper `whisper-large-v3` (`language=id`) → Groq Llama (`llama-3.1-8b-instant`, system prompt persona Kang Mus, Bahasa Indonesia) → Piper TTS `id_ID-news_tts-medium` → browser memutar audio, mulut avatar digerakkan dari amplitudo audio ASLI.

**Aturan keras:** kalau backend mati atau Groq gagal, dashboard WAJIB menampilkan error, bukan menjawab sendiri. Tidak ada jawaban demo lokal di kode ini, dan tidak ada kunci API di frontend.

## Jalankan lokal (PC, tanpa Render sleep)

```bash
node -v   # butuh Node >= 20
npm install
GROQ_API_KEY=gsk_... node server.js
# buka http://localhost:3000 — frontend diarahkan ke ws://localhost:3000/voice
```

Cek kesehatan: `GET /health` → `{"ok":true,"groqConfigured":true,...}`

## Deploy Render Free

1. Push folder ini ke GitHub (repo baru, mis. `kang-mus-voice-backend`).
2. Render → New → Web Service → pilih repo → plan Free.
3. Environment Variables: `GROQ_API_KEY=gsk_...` (dari console.groq.com, gratis, tanpa kartu) dan `GROQ_LLM_MODEL=llama-3.1-8b-instant`.
4. Deploy. URL backend: `https://kang-mus-voice-backend.onrender.com` — cek `/health`.
5. Frontend: ganti URL WebSocket dashboard ke `wss://kang-mus-voice-backend.onrender.com/voice`, hapus semua kode jawaban demo lokal.

## Batas gratis

- Groq `llama-3.1-8b-instant`: 500.000 token/hari. Whisper: 2.000 req/hari.
- Render Free: 750 jam/bulan, 512 MB, tidur setelah 15 menit idle, bangun ~1 menit.
- Piper: gratis, offline, suara pria newsreader Bahasa Indonesia.

## Uji "real bukan demo"

1. Tanya sesuatu yang hanya LLM live bisa jawab (hitung, berita hari ini, lanjutkan percakapan sebelumnya).
2. Matikan backend — dashboard harus menampilkan error, bukan menjawab.
3. Cek log Render: harus ada request Groq tiap giliran bicara.
