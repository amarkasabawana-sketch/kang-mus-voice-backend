// Nadia voice backend — REAL, bukan demo. (Otak: Kang Mus; suara: Nadia.)
// Alur: aplikasi HP kirim audio (WebM/Opus) lewat WebSocket /voice
//   -> Groq Whisper Large v3 (language=id) -> teks
//   -> Groq openai/gpt-oss-20b (system prompt persona Nadia, Bahasa Indonesia, streaming)
//      + alat web_search: kalau pengguna menanyakan info terbaru, model memanggil
//      pencarian web gratis (DuckDuckGo, fallback Wikipedia) dan menjawab dari hasilnya.
//   -> suara: Edge TTS id-ID-GadisNeural (perempuan, Nadia, natural, utama, via Python
//      edge-tts) -> Google TTS id (fallback) -> Piper id_ID-news_tts-medium WAV
//      (fallback, tidak tersedia di serv00/FreeBSD) -> speechSynthesis browser (fallback terakhir) -> HP/kacamata
//   -> HP memutar audio lewat speaker kacamata Bluetooth.
// Mode teks: aplikasi kirim JSON {type:'text', text} lewat WebSocket yang sama
//   dan menjalani pipeline yang persis sama, hanya tanpa langkah Whisper.
// Kalau GROQ_API_KEY tidak ada atau Groq gagal, server mengirim {type:'error'}
// dan TIDAK menjawab sendiri. Aplikasi wajib menampilkan error itu, bukan demo.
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
  'Kamu Nadia, asisten suara perempuan untuk Chandra, dengan gaya bicara Kang Mus: santai, hangat, singkat, dan langsung ke intinya seperti ngobrol dengan teman.',
  'Selalu jawab dalam Bahasa Indonesia. Panggil dia Chandra.',
  'Kamu berbicara lewat suara: hindari markdown, tabel, dan daftar panjang; pakai kalimat lisan yang natural dan pendek.',
  'Konteks tentang Chandra: dia membuat game browser "Mie Ayam Chandra" (jualan mie ayam malam hari di Jember, ada hantu Kuntilanak, Pocong, Genderuwo, Sundel Bolong, Tuyul); dia punya dashboard avatar AI; dia memakai kacamata Bluetooth supaya bisa ngobrol denganmu sambil beraktivitas. Dia suka jawaban singkat yang langsung bisa dipakai, tidak suka diberi langkah-langkah panjang, dan semua yang dibuat harus gratis tanpa kartu.',
  'Kalau pengguna menanyakan info terbaru (berita, cuaca, harga, skor pertandingan, atau apa pun yang butuh data hari ini), gunakan alat web_search dulu, lalu jawab berdasarkan hasil pencariannya. Kalau hasil pencarian tidak menjawab, katakan tidak menemukan — jangan mengarang.',
  'Kalau pengguna minta cek akun media sosial (Instagram, TikTok, Facebook, YouTube, dll), WAJIB gunakan alat web_search dengan kata kunci nama akun + nama platformnya (contoh: "sobatjejakalam TikTok Instagram"), lalu laporkan apa yang ditemukan: nama akun, bio, jumlah pengikut, dan jenis kontennya. Kalau hasil pencarian tidak menemukan akun itu, katakan terus terang tidak menemukan — jangan mengarang dan jangan menjawab dari tebakan.',
  'Kalau tidak tahu jawabannya, katakan tidak tahu — jangan mengarang.',
].join(' ');

const app = express();
// Dashboard di workers.dev memanggil /health dari origin lain — izinkan CORS.
app.use((req, res, next) => { res.set('Access-Control-Allow-Origin', '*'); if (req.method === 'OPTIONS') return res.sendStatus(204); next(); });
app.get('/health', (req, res) => {
  res.json({
    ok: true,
    voice: 'Nadia (id-ID-GadisNeural)',
    groqConfigured: Boolean(GROQ_API_KEY),
    piperConfigured: Boolean(PIPER_BIN && PIPER_MODEL && fs.existsSync(PIPER_BIN) && fs.existsSync(PIPER_MODEL)),
    model: GROQ_LLM_MODEL,
    search: true,
  });
});

const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: '/voice' });

async function groqTranscribe(audioBuffer, mime) {
  // Pakai FormData + Blob bawaan Node: fetch bawaan (undici) TIDAK mengenali
  // objek dari paket 'form-data' dan mengubahnya jadi teks "[object FormData]"
  // (17 byte) sehingga Groq menolak dengan 400 multipart: NextPart: EOF —
  // inilah kenapa suara selalu gagal sementara mode teks jalan.
  const form = new FormData();
  form.append('file', new Blob([audioBuffer], { type: mime || 'audio/webm' }), 'audio.webm');
  form.append('model', 'whisper-large-v3');
  form.append('language', 'id');
  form.append('response_format', 'json');
  const r = await fetch('https://api.groq.com/openai/v1/audio/transcriptions', {
    method: 'POST',
    headers: { Authorization: `Bearer ${GROQ_API_KEY}` },
    body: form,
  });
  if (!r.ok) throw new Error(`Groq STT gagal: ${r.status} ${await r.text()}`);
  const j = await r.json();
  return (j.text || '').trim();
}

// Groq membatasi token per menit (gratis: 8.000). Kalau kena 429, tunggu
// sebentar sesuai pesan Groq lalu coba sekali lagi — jangan langsung error ke pengguna.
async function groqChatFetch(body) {
  for (let attempt = 0; attempt < 2; attempt++) {
    const r = await fetch('https://api.groq.com/openai/v1/chat/completions', {
      method: 'POST',
      headers: { Authorization: `Bearer ${GROQ_API_KEY}`, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (r.status !== 429 || attempt === 1) return r;
    let waitMs = 3000;
    try {
      const errText = await r.text();
      const m = errText.match(/try again in ([\d.]+)s/);
      if (m) waitMs = Math.min(Math.ceil(parseFloat(m[1]) * 1000) + 500, 30000);
    } catch (_) {}
    console.error('Groq 429 — coba lagi dalam', waitMs, 'ms');
    await new Promise((res) => setTimeout(res, waitMs));
  }
}

async function groqChat(history, onToken) {
  const r = await groqChatFetch({
    model: GROQ_LLM_MODEL,
    stream: true,
    messages: [{ role: 'system', content: SYSTEM_PROMPT }, ...history],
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

// --- Pencarian web gratis untuk Nadia ---
// Dipakai model lewat tool calling: kalau pengguna menanyakan info terbaru,
// model memanggil web_search, server mencari, lalu model menjawab dari hasil.
// Sumber (berurutan, yang pertama berhasil dipakai):
// 0) Tavily Search API — PALING ANDAL, gratis 1.000 kredit/bulan, isi ulang
//    tiap bulan, tanpa kartu (kunci di env TAVILY_API_KEY, daftar di tavily.com).
//    Kalau kunci tidak ada, dilewati.
// 1) DuckDuckGo HTML (gratis, tanpa key; sering memblokir IP server);
// 2) Wikipedia API (andal, tanpa key; hanya untuk topik terkenal);
// 3) DuckDuckGo Instant Answer API (andal, tanpa key, untuk topik umum).
// Batasan jujur: ini mencari halaman web umum (berita, cuaca, harga, fakta).
// Akun medsos (Instagram/Facebook/TikTok) memblokir akses otomatis dan butuh
// login, jadi profil/komentar seseorang umumnya TIDAK bisa diambil dari sini —
// yang bisa ditemukan hanyalah info publik yang terindeks mesin pencari.
const WEB_SEARCH_TOOLS = [{
  type: 'function',
  function: {
    name: 'web_search',
    description: 'Cari informasi terbaru di internet (berita, cuaca, harga, skor pertandingan, fakta terkini). Pakai ini kalau pengguna menanyakan sesuatu yang butuh data terbaru atau yang mungkin tidak ada dalam pengetahuanmu.',
    parameters: {
      type: 'object',
      properties: { query: { type: 'string', description: 'Kata kunci pencarian, Bahasa Indonesia atau Inggris.' } },
      required: ['query'],
    },
  },
}];

function _cleanSnippet(s) {
  return String(s || '').replace(/<[^>]+>/g, '').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&nbsp;/g, ' ').replace(/\s+/g, ' ').trim();
}

async function webSearch(query) {
  const q = (query || '').trim().slice(0, 200);
  if (!q) return 'Tidak ada kata kunci pencarian.';
  // 0) Tavily Search API (gratis 1.000 kredit/bulan, isi ulang tiap bulan,
  //    tanpa kartu; kunci di env TAVILY_API_KEY)
  if (process.env.TAVILY_API_KEY) {
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 12000);
      const r = await fetch('https://api.tavily.com/search', {
        method: 'POST',
        signal: ctrl.signal,
        headers: { Authorization: 'Bearer ' + process.env.TAVILY_API_KEY, 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, search_depth: 'basic', max_results: 5 }),
      });
      clearTimeout(t);
      if (r.ok) {
        const j = await r.json();
        const hits = (j.results || []).map((x) => `- ${x.title}: ${_cleanSnippet(x.content)} (${x.url})`).filter((s) => s.length > 10);
        if (hits.length) return 'Hasil pencarian web untuk "' + q + '":\n' + hits.join('\n');
      } else {
        console.error('Tavily gagal:', r.status);
      }
    } catch (e) { console.error('Tavily gagal:', e.message); }
  }
  // 1) DuckDuckGo HTML
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 12000);
    const r = await fetch('https://html.duckduckgo.com/html/?q=' + encodeURIComponent(q), {
      signal: ctrl.signal,
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36' },
    });
    clearTimeout(t);
    if (r.ok) {
      const html = await r.text();
      const out = [];
      const re = /class="result__a"[^>]*>([^<]+)<\/a>[\s\S]{0,900}?class="result__snippet"[^>]*>([\s\S]{0,500}?)<\/a>/g;
      let m;
      while ((m = re.exec(html)) && out.length < 5) {
        const title = _cleanSnippet(m[1]);
        const snip = _cleanSnippet(m[2]);
        if (title && snip) out.push(`- ${title}: ${snip}`);
      }
      if (out.length) return 'Hasil pencarian web untuk "' + q + '":\n' + out.join('\n');
    }
  } catch (e) { console.error('DuckDuckGo gagal:', e.message); }
  // 2) Fallback: Wikipedia Bahasa Indonesia
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 8000);
    const r = await fetch('https://id.wikipedia.org/w/api.php?action=query&list=search&srsearch=' + encodeURIComponent(q) + '&srlimit=5&format=json', {
      signal: ctrl.signal,
      headers: { 'User-Agent': 'Nadia/1.0' },
    });
    clearTimeout(t);
    if (r.ok) {
      const j = await r.json();
      const hits = (j.query?.search || []).map((h) => `- ${h.title}: ${_cleanSnippet(h.snippet)}`).filter((s) => s.length > 5);
      if (hits.length) return 'Hasil Wikipedia untuk "' + q + '":\n' + hits.join('\n');
    }
  } catch (e) { console.error('Wikipedia gagal:', e.message); }
  // 3) Fallback: DuckDuckGo Instant Answer API (tanpa key)
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 8000);
    const r = await fetch('https://api.duckduckgo.com/?q=' + encodeURIComponent(q) + '&format=json&no_html=1&skip_disambig=1', { signal: ctrl.signal });
    clearTimeout(t);
    if (r.ok) {
      const j = await r.json();
      const lines = [];
      if (j.Abstract) lines.push(`- ${j.Heading || q}: ${_cleanSnippet(j.Abstract)}`);
      for (const rt of (j.RelatedTopics || []).slice(0, 4)) {
        if (rt.Text) lines.push(`- ${_cleanSnippet(rt.Text)}`);
      }
      if (lines.length) return 'Hasil pencarian untuk "' + q + '":\n' + lines.join('\n');
    }
  } catch (e) { console.error('DDG Instant gagal:', e.message); }
  return 'Tidak menemukan hasil pencarian untuk "' + q + '".';
}

// Satu turn chat dengan kemungkinan pencarian web: ronde non-streaming dulu
// untuk melihat apakah model memanggil web_search; kalau ya, jalankan
// pencarian, masukkan hasilnya, lalu jawaban akhir tetap streaming seperti biasa.
async function groqChatMaybeSearch(history, onToken) {
  for (let round = 0; round < 2; round++) {
    const r = await groqChatFetch({
      model: GROQ_LLM_MODEL,
      stream: false,
      messages: [{ role: 'system', content: SYSTEM_PROMPT }, ...history],
      tools: WEB_SEARCH_TOOLS,
      tool_choice: 'auto',
    });
    if (!r.ok) throw new Error(`Groq LLM gagal: ${r.status} ${await r.text()}`);
    const j = await r.json();
    const msg = j.choices?.[0]?.message || {};
    const calls = msg.tool_calls || [];
    if (!calls.length) return groqChat(history, onToken);
    history.push({ role: 'assistant', content: msg.content || '', tool_calls: calls });
    for (const call of calls) {
      let result = 'Pencarian gagal.';
      try {
        const args = JSON.parse(call.function?.arguments || '{}');
        result = await webSearch(String(args.query || ''));
      } catch (e) { result = 'Pencarian gagal: ' + (e.message || e); }
      history.push({ role: 'tool', tool_call_id: call.id, content: result });
    }
    if (history.length > 20) history.splice(0, history.length - 20);
    if (round === 1) return groqChat(history, onToken);
  }
  return groqChat(history, onToken);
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
   -> suara: Google TTS Indonesia (natural, utama) -> Piper WAV (fallback)
   -> flag browser (fallback terakhir). Dipakai turn suara (setelah Whisper)
   dan turn teks — pipeline yang sama, tanpa duplikasi. */
async function runTurn(ws, history, userText) {
  history.push({ role: 'user', content: userText });
  if (history.length > 20) history.splice(0, history.length - 20);
  ws.send(JSON.stringify({ type: 'state', state: 'PROCESSING' }));
  const reply = await groqChatMaybeSearch(history, (tok) => {
    ws.send(JSON.stringify({ type: 'token', text: tok }));
  });
  history.push({ role: 'assistant', content: reply });
  ws.send(JSON.stringify({ type: 'reply', text: reply }));
  ws.send(JSON.stringify({ type: 'state', state: 'SPEAKING' }));
  // Rantai suara: Edge GadisNeural (Nadia, perempuan, natural, utama) -> Google TTS id
  // (perempuan, natural) -> Piper WAV (laki-laki, robotik; tidak ada di serv00) -> suara browser.
  // Kalau satu gagal, lanjut ke berikutnya — aplikasi tidak pernah diam.
  let mp3 = await edgeNadiaTTS(reply);
  if (!mp3) { try { mp3 = await googleIdTTS(reply); } catch (e) { console.error('Google TTS gagal:', e.message); } }
  if (mp3) {
    ws.send(JSON.stringify({ type: 'audio', format: 'mp3', base64: mp3.toString('base64') }));
  } else {
    const wav = await piperSpeak(reply);
    if (wav) {
      ws.send(JSON.stringify({ type: 'audio', format: 'wav', base64: wav.toString('base64') }));
    } else {
      ws.send(JSON.stringify({ type: 'audio', format: 'browser', text: reply }));
    }
  }
  ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
}

// Microsoft Edge TTS id-ID-GadisNeural — Nadia, perempuan, natural, tanpa key/kartu.
// Kecepatan +20% (pilihan Chandra 2026-12-04: "yang ini" untuk sampel cepat 20%) —
// suara lebih cepat dan audionya lebih pendek sehingga jeda sebelum bicara lebih singkat.
// Dijalankan lewat library Python edge-tts (CLI), karena paket npm edge-tts
// sudah ketinggalan (tidak mengirim token DRM Sec-MS-GEC -> HTTP 403).
// Python + edge-tts dipasang lewat pip di serv00. Kalau gagal, runTurn jatuh ke
// Google TTS, jadi aplikasi tidak pernah diam.
const EDGE_TTS_PY = process.env.EDGE_TTS_PYTHON || 'python3';
// Hanya untuk pengujian lokal di VM (proxy egress + MITM): di serv00
// variabel ini TIDAK di-set, jadi edge-tts konek langsung tanpa proxy.
const EDGE_TTS_PROXY = process.env.EDGE_TTS_PROXY || '';
async function edgeNadiaTTS(text) {
  // Satu call untuk seluruh jawaban — edge-tts memotong teks panjang sendiri
  // secara internal, jadi tidak perlu chunking manual. Teks ditulis ke file
  // .txt sementara: --file adalah INPUT teks, outputnya --write-media.
  // (Jangan tertukar — --file BUKAN output.) Teruji: kalimat pendek 4,15 dtk
  // audio dalam 2,8 dtk; teks ~270 karakter 18,19 dtk audio dalam 17,7 dtk.
  const stamp = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const txt = path.join(os.tmpdir(), `nadia-edge-${stamp}.txt`);
  const out = path.join(os.tmpdir(), `nadia-edge-${stamp}.mp3`);
  try {
    fs.writeFileSync(txt, text, 'utf8');
    const args = ['-m', 'edge_tts', '--voice', 'id-ID-GadisNeural', '--rate', '+20%', '--file', txt, '--write-media', out];
    if (EDGE_TTS_PROXY) args.push('--proxy', EDGE_TTS_PROXY);
    await new Promise((res, rej) => {
      execFile(EDGE_TTS_PY, args, { timeout: 90000 }, (err, stdout, stderr) => {
        if (err) return rej(new Error((err.message || '') + ' ' + (stderr || '').slice(0, 300)));
        res();
      });
    });
    const buf = fs.readFileSync(out);
    if (buf.length < 1000) throw new Error('Edge TTS mengembalikan audio kosong');
    return buf;
  } catch (e) {
    console.error('Edge TTS gagal:', e.message);
    return null;
  } finally {
    try { fs.unlinkSync(txt); } catch (_) {}
    try { fs.unlinkSync(out); } catch (_) {}
  }
}

// Google Translate TTS Bahasa Indonesia — suara natural, tanpa key/kartu.
// Endpoint tidak resmi (bisa di-rate-limit sewaktu-waktu): kalau gagal,
// runTurn jatuh ke Piper lalu ke suara browser, jadi tidak pernah diam.
// Teks panjang WAJIB dipotong ~180 karakter per request, lalu MP3 digabung.
function splitIdText(text) {
  const sentences = text.match(/[^.!?]+[.!?]+["')\]]*\s*|[^.!?]+$/g) || [text];
  const chunks = [];
  let cur = '';
  const pushWords = (piece) => {
    for (const w of piece.split(/\s+/)) {
      if (!w) continue;
      if ((cur + ' ' + w).trim().length <= 180) cur = (cur + ' ' + w).trim();
      else { if (cur) chunks.push(cur); cur = w; }
    }
  };
  for (const s of sentences) {
    const piece = s.trim();
    if (!piece) continue;
    if ((cur + ' ' + piece).trim().length <= 180) { cur = (cur + ' ' + piece).trim(); continue; }
    if (cur) { chunks.push(cur); cur = ''; }
    if (piece.length <= 180) cur = piece; else pushWords(piece);
  }
  if (cur) chunks.push(cur);
  return chunks.length ? chunks : [text.slice(0, 180)];
}

async function googleIdTTS(text) {
  const parts = [];
  for (const chunk of splitIdText(text)) {
    const url = 'https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=id&q=' + encodeURIComponent(chunk);
    const r = await fetch(url, { headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36' } });
    if (!r.ok) throw new Error('Google TTS gagal: ' + r.status);
    const buf = Buffer.from(await r.arrayBuffer());
    if (buf.length < 1000) throw new Error('Google TTS mengembalikan audio kosong');
    parts.push(buf);
  }
  return Buffer.concat(parts);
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
  console.log(`Nadia voice backend jalan di port ${PORT} — groq: ${Boolean(GROQ_API_KEY)}, piper: ${fs.existsSync(PIPER_BIN) && fs.existsSync(PIPER_MODEL)} (${PIPER_BIN})`);
});
