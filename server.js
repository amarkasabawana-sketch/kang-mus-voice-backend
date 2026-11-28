// Kang Mus voice backend — REAL, bukan demo.
// Alur: browser kirim audio (WebM/Opus) lewat WebSocket /voice
//   -> Groq Whisper Large v3 (language=id) -> teks
//   -> Groq llama-3.1-8b-instant (system prompt persona Kang Mus, Bahasa Indonesia, streaming)
//   -> Piper id_ID-news_tts-medium (server-side) -> audio WAV -> browser
//   -> browser memutar audio dan menggerakkan mulut dari amplitudo audio ASLI.
// Mode teks: browser kirim JSON {type:'text', text} lewat WebSocket yang sama
//   dan menjalani pipeline yang persis sama, hanya tanpa langkah Whisper.
// Kalau GROQ_API_KEY tidak ada atau Groq gagal, server mengirim {type:'error'}
// dan TIDAK menjawab sendiri. Dashboard wajib menampilkan error itu, bukan demo.
//
// Env yang wajib (di Render: Environment Variables, jangan pernah di-commit):
//   GROQ_API_KEY=gsk_...
//   GROQ_LLM_MODEL=openai/gpt-oss-20b   (opsional; llama-3.1-8b-instant sudah tidak tersedia untuk akun gratis sejak Nov 2026 — Groq mengembalikannya 404 model_not_found)
//   PORT (diisi Render otomatis)
// Piper: binary + model diunduh saat build (lihat render.yaml / build.sh).
//   PIPER_BIN=/opt/piper/piper  PIPER_MODEL=/opt/piper/id_ID-news_tts-medium.onnx
// Kalau Piper belum terpasang, server tetap jalan tapi mengirim teks + flag
// tts:'browser' supaya browser memakai speechSynthesis id-ID sebagai fallback
// sementara — dan itu tetap suara dari jawaban LLM yang real, bukan demo lokal.

const express = require('express');
const http = require('http');
const { WebSocketServer } = require('ws');
const { execFile } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const PORT = process.env.PORT || 3000;
const GROQ_API_KEY = process.env.GROQ_API_KEY || '';
const GROQ_LLM_MODEL = process.env.GROQ_LLM_MODEL || 'openai/gpt-oss-20b';
const _piperLocal = path.join(__dirname, 'piper');
// Piper dicari otomatis: env hanya dipakai kalau filenya benar-benar ada,
// lalu ./piper di dalam repo (easyhost/Glitch), lalu /opt/piper (Render/Koyeb).
// Kalau tidak ada, server tetap jalan dengan fallback speechSynthesis browser.
const _envBin = process.env.PIPER_BIN;
const _envModel = process.env.PIPER_MODEL;
const PIPER_BIN = (_envBin && fs.existsSync(_envBin)) ? _envBin : (fs.existsSync(path.join(_piperLocal, 'piper')) ? path.join(_piperLocal, 'piper') : '/opt/piper/piper');
const PIPER_MODEL = (_envModel && fs.existsSync(_envModel)) ? _envModel : (fs.existsSync(path.join(_piperLocal, 'id_ID-news_tts-medium.onnx')) ? path.join(_piperLocal, 'id_ID-news_tts-medium.onnx') : '/opt/piper/id_ID-news_tts-medium.onnx');

const SYSTEM_PROMPT = [
  'Kamu Kang Mus, asisten pribadi Chandra, asisten suara di dashboard avatar robot wireframe.',
  'Jawab selalu dalam Bahasa Indonesia, singkat, jelas, dan hangat.',
  'Kamu berbicara lewat suara, jadi hindari markdown, tabel, dan daftar panjang; pakai kalimat lisan yang natural.',
  'Kalau tidak tahu, katakan tidak tahu, jangan mengarang.',
  'Panggil pengguna dengan nama Chandra.',
].join(' ');

const app = express();
// Dashboard di workers.dev memanggil /health dari origin lain — izinkan CORS.
app.use((req, res, next) => { res.set('Access-Control-Allow-Origin', '*'); if (req.method === 'OPTIONS') return res.sendStatus(204); next(); });
app.get('/health', (req, res) => {
  res.json({
    ok: true,
    groqConfigured: Boolean(GROQ_API_KEY),
    piperConfigured: Boolean(PIPER_BIN && PIPER_MODEL && fs.existsSync(PIPER_BIN) && fs.existsSync(PIPER_MODEL)),
    model: GROQ_LLM_MODEL,
  });
});

const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: '/voice' });

async function groqTranscribe(audioBuffer, mime) {
  const FormData = require('form-data');
  const form = new FormData();
  form.append('file', audioBuffer, { filename: 'audio.webm', contentType: mime || 'audio/webm' });
  form.append('model', 'whisper-large-v3');
  form.append('language', 'id');
  form.append('response_format', 'json');
  const r = await fetch('https://api.groq.com/openai/v1/audio/transcriptions', {
    method: 'POST',
    headers: { Authorization: `Bearer ${GROQ_API_KEY}`, ...form.getHeaders() },
    body: form,
  });
  if (!r.ok) throw new Error(`Groq STT gagal: ${r.status} ${await r.text()}`);
  const j = await r.json();
  return (j.text || '').trim();
}

async function groqChat(history, onToken) {
  const r = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: { Authorization: `Bearer ${GROQ_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: GROQ_LLM_MODEL,
      stream: true,
      messages: [{ role: 'system', content: SYSTEM_PROMPT }, ...history],
    }),
  });
  if (!r.ok) throw new Error(`Groq LLM gagal: ${r.status} ${await r.text()}`);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  let full = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const parts = buf.split('\n\n');
    buf = parts.pop();
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') continue;
      try {
        const tok = JSON.parse(data).choices?.[0]?.delta?.content || '';
        if (tok) { full += tok; onToken(tok); }
      } catch (_) { /* abaikan baris parsial */ }
    }
  }
  return full.trim();
}

function piperSpeak(text) {
  return new Promise((resolve) => {
    if (!PIPER_BIN || !PIPER_MODEL || !fs.existsSync(PIPER_BIN) || !fs.existsSync(PIPER_MODEL)) {
      return resolve(null); // fallback: browser speechSynthesis id-ID
    }
    const out = path.join(os.tmpdir(), `kangmus-${Date.now()}.wav`);
    // Binary Piper butuh file .so pendamping + data espeak-ng yang ada di
    // sebelah binary-nya (lihat build.sh: seluruh isi tarball disalin).
    const piperDir = path.dirname(PIPER_BIN);
    const espeakData = path.join(piperDir, 'espeak-ng-data');
    const args = ['--model', PIPER_MODEL, '--output_file', out];
    if (fs.existsSync(espeakData)) args.push('--espeak_data', espeakData);
    const child = execFile(PIPER_BIN, args, {
      env: { ...process.env, LD_LIBRARY_PATH: piperDir + (process.env.LD_LIBRARY_PATH ? ':' + process.env.LD_LIBRARY_PATH : '') },
    }, (err, stdout, stderr) => {
      if (err) { console.error('Piper gagal:', err.message, (stderr || '').slice(0, 500)); return resolve(null); }
      try { const wav = fs.readFileSync(out); fs.unlinkSync(out); resolve(wav); }
      catch (_) { resolve(null); }
    });
    child.stdin.write(text);
    child.stdin.end();
  });
}

/* Satu turn penuh dari teks pengguna: Groq chat (streaming token) -> reply
   -> Piper WAV (atau flag browser bila Piper tidak ada). Dipakai turn suara
   (setelah Whisper) dan turn teks — pipeline yang sama, tanpa duplikasi. */
async function runTurn(ws, history, userText) {
  history.push({ role: 'user', content: userText });
  if (history.length > 20) history.splice(0, history.length - 20);
  ws.send(JSON.stringify({ type: 'state', state: 'PROCESSING' }));
  const reply = await groqChat(history, (tok) => {
    ws.send(JSON.stringify({ type: 'token', text: tok }));
  });
  history.push({ role: 'assistant', content: reply });
  ws.send(JSON.stringify({ type: 'reply', text: reply }));
  const wav = await piperSpeak(reply);
  ws.send(JSON.stringify({ type: 'state', state: 'SPEAKING' }));
  if (wav) {
    ws.send(JSON.stringify({ type: 'audio', format: 'wav', base64: wav.toString('base64') }));
  } else {
    ws.send(JSON.stringify({ type: 'audio', format: 'browser', text: reply }));
  }
  ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
}

wss.on('connection', (ws) => {
  const history = []; // [{role, content}] max 10 turn terakhir
  ws.send(JSON.stringify({ type: 'ready', model: GROQ_LLM_MODEL }));

  ws.on('message', async (raw) => {
    // Pesan teks JSON = kontrol; pesan binary = audio.
    if (typeof raw === 'string' || (Buffer.isBuffer(raw) && raw[0] === 0x7b)) {
      try {
        const msg = JSON.parse(raw.toString());
        if (msg.type === 'ping') { ws.send(JSON.stringify({ type: 'pong' })); return; }
        if (msg.type === 'text' && typeof msg.text === 'string' && msg.text.trim()) {
          if (!GROQ_API_KEY) {
            ws.send(JSON.stringify({ type: 'error', message: 'Backend belum dikonfigurasi: GROQ_API_KEY tidak ada. Ini bukan demo — tidak ada jawaban lokal.' }));
            return;
          }
          try {
            ws.send(JSON.stringify({ type: 'state', state: 'THINKING' }));
            await runTurn(ws, history, msg.text.trim());
          } catch (e) {
            ws.send(JSON.stringify({ type: 'error', message: String(e.message || e) }));
            ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
          }
        }
      } catch (_) {}
      return;
    }
    if (!GROQ_API_KEY) {
      ws.send(JSON.stringify({ type: 'error', message: 'Backend belum dikonfigurasi: GROQ_API_KEY tidak ada. Ini bukan demo — tidak ada jawaban lokal.' }));
      return;
    }
    try {
      ws.send(JSON.stringify({ type: 'state', state: 'THINKING' }));
      const text = await groqTranscribe(raw, 'audio/webm');
      if (!text) {
        ws.send(JSON.stringify({ type: 'error', message: 'Suara tidak terdengar jelas. Coba bicara lagi.' }));
        return;
      }
      ws.send(JSON.stringify({ type: 'transcript', text }));
      await runTurn(ws, history, text);
    } catch (e) {
      ws.send(JSON.stringify({ type: 'error', message: String(e.message || e) }));
      ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
    }
  });
});

server.listen(PORT, () => {
  console.log(`Kang Mus voice backend jalan di port ${PORT} — groq: ${Boolean(GROQ_API_KEY)}, piper: ${fs.existsSync(PIPER_BIN) && fs.existsSync(PIPER_MODEL)} (${PIPER_BIN})`);
});
