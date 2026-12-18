// Nusa voice backend — REAL, bukan demo. (Otak: Kang Mus; suara: Nusa.)
// Alur: aplikasi HP kirim audio (WebM/Opus) lewat WebSocket /voice
//   -> Groq Whisper Large v3 (language=id) -> teks  [STT TETAP Groq]
//   -> Gemini gratis (system prompt persona Nusa, Bahasa Indonesia, streaming)
//      + alat web_search/maps: kalau pengguna menanyakan info terbaru/tempat/rute,
//      model memanggil alat, server mencari, lalu model menjawab dari hasilnya.
//      Rantai model: GEMINI_MODEL (utama) -> GEMINI_FALLBACK_MODEL -> Groq
//      (cadangan terakhir; semua error Gemini kecuali 401/403 auth mencoba
//      model berikutnya sebelum menyerah).
//   -> suara: Gemini TTS Puck (utama); fallback Edge TTS id-ID-GadisNeural (tetap, via Python
//      edge-tts) -> Google TTS id (fallback) -> Piper id_ID-news_tts-medium WAV
//      (fallback, tidak tersedia di serv00/FreeBSD) -> speechSynthesis browser (fallback terakhir) -> HP/kacamata
//   -> HP memutar audio lewat speaker kacamata Bluetooth.
// Mode teks: aplikasi kirim JSON {type:'text', text} lewat WebSocket yang sama
//   dan menjalani pipeline yang persis sama, hanya tanpa langkah Whisper.
// Kalau tidak ada key LLM (GEMINI_API_KEY dan GROQ_API_KEY) atau semua model
// gagal, server mengirim {type:'error'} dan TIDAK menjawab sendiri. Aplikasi
// wajib menampilkan error itu, bukan demo.
//
// Env yang wajib (di blitz Environment, jangan pernah di-commit):
//   GEMINI_API_KEY=...        (otak utama; gratis dari Google AI Studio)
//   GEMINI_MODEL=gemini-3.5-flash-lite   (opsional; kuota Free tertinggi di proyek ini: 500 RPD)
//   GEMINI_FALLBACK_MODEL=gemini-3.1-flash-lite   (opsional; 500 RPD)
//   GROQ_API_KEY=gsk_...      (STT Whisper + otak cadangan)
//   GROQ_LLM_MODEL=openai/gpt-oss-20b   (opsional; llama-3.1-8b-instant sudah tidak tersedia untuk akun gratis sejak Nov 2026 — Groq mengembalikannya 404 model_not_found)
// Mode Live (opsional): GEMINI_LIVE_MODEL=gemini-4-live; suara Live+TTS dikunci Puck di kode.
//   Butuh paket npm @google/genai (lihat package.json) — tanpa paket itu,
//   Mode Live menolak dengan pesan jelas dan jalur turn-based tetap jalan.
//   PORT (diisi platform otomatis)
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

// Env konfigurasi memakai awalan NUSA_*. Awalan lama masih dibaca
// sebagai fallback KHUSUS supaya deploy tidak kehilangan file data
// lama (histori/jadwal/catatan di /data) bila env platform belum
// diganti namanya; nama baru selalu didahulukan.
function envNusa(name) {
  return process.env['NUSA_' + name] || process.env['NADIA_' + name];
}

const PORT = process.env.PORT || 3000;
const GROQ_API_KEY = process.env.GROQ_API_KEY || '';
const GROQ_LLM_MODEL = process.env.GROQ_LLM_MODEL || 'openai/gpt-oss-20b';
// Otak utama: Gemini gratis (Google AI Studio, tanpa kartu). STT tetap Groq
// Whisper — yang diganti hanya LLM/chat. Rantai model kalau kuota/model gagal:
// GEMINI_MODEL -> GEMINI_FALLBACK_MODEL -> Groq (GROQ_LLM_MODEL).
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || '';
// Default dipilih dari kuota ASLI proyek ini di AI Studio (Free tier):
// gemini-3.5-flash-lite dan gemini-3.1-flash-lite masing-masing 500 RPD,
// sementara gemini-2.5-flash-lite hanya 20 RPD dan gemini-2.5-flash (teks)
// tidak tercantum (tidak tersedia). Override lewat env bila perlu.
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite';
const GEMINI_FALLBACK_MODEL = process.env.GEMINI_FALLBACK_MODEL || 'gemini-3.1-flash-lite';
// Suara Nusa: Puck (pilihan Chandra 2026-12-17, suara no. 02, ceria/netral).
// Dikunci di kode untuk TTS maupun Mode Live: env suara lama sengaja
// tidak dipakai supaya suara lama tidak kembali diam-diam saat deploy.
// Model TTS utama + cadangan (model preview bisa dihentikan Google sewaktu-waktu).
const GEMINI_TTS_VOICE = 'Puck';
const GEMINI_TTS_MODELS = [process.env.GEMINI_TTS_MODEL || 'gemini-3.8-flash-tts', 'gemini-3.8-flash-lite-tts'].filter((m, i, a) => m && a.indexOf(m) === i);
// Mode suara realtime Gemini Live (bagian Live di bawah): satu sesi
// WebSocket audio <-> audio (model gemini-4-live, suara Puck), gratis tanpa
// kartu dengan API key AI Studio yang sama. Jalur turn-based lama (Whisper
// -> chat -> TTS MP3) TETAP ADA sebagai cadangan — Live hanya menambah.
const GEMINI_LIVE_MODEL = process.env.GEMINI_LIVE_MODEL || 'gemini-4-live';
const GEMINI_LIVE_VOICE = GEMINI_TTS_VOICE; // Puck, sama dengan TTS
// Config thinking PER KELUARGA MODEL (dokumen resmi Google, Generate Content API):
//  - Gemini 2.5 ke bawah: thinkingBudget (token) — 0 = thinking dimatikan.
//  - Gemini 3 ke atas: thinkingLevel — 'LOW' (cepat, latensi rendah; cocok
//    untuk voice assistant). Kedua field SALING EKSKLUSIF; salah kirim = 400.
// Model tak dikenal dianggap generasi terbaru (thinkingLevel).
// Default thinking kedua model 3.x ini adalah 'minimal' (nyaris tanpa
// thinking); 'LOW' dipilih supaya masih ada penalaran singkat untuk
// tool calling, tanpa lambat.
function geminiGenerationConfig(model) {
  const m = String(model || '').match(/gemini-(\d+)/);
  const major = m ? parseInt(m[1], 10) : 99;
  const thinkingConfig = major >= 3 ? { thinkingLevel: 'LOW' } : { thinkingBudget: 0 };
  // maxOutputTokens 2048: thinking (LOW di 3.x) ikut memakan token output;
  // dengan 1024, thinking + jawaban bisa melebihi batas dan respons
  // terpotong/kosong (finishReason MAX_TOKENS) — terlihat di log live.
  return { temperature: 0.7, maxOutputTokens: 2048, thinkingConfig };
}
// Model chat yang terakhir berhasil dipakai (untuk /health dan pesan 'ready').
let activeChatModel = GEMINI_API_KEY ? GEMINI_MODEL : GROQ_LLM_MODEL;
const _piperLocal = path.join(__dirname, 'piper');
// Piper dicari otomatis: env hanya dipakai kalau filenya benar-benar ada,
// lalu ./piper di dalam repo (easyhost/Glitch), lalu /opt/piper (Render/Koyeb).
// Kalau tidak ada, server tetap jalan dengan fallback speechSynthesis browser.
const _envBin = process.env.PIPER_BIN;
const _envModel = process.env.PIPER_MODEL;
const PIPER_BIN = (_envBin && fs.existsSync(_envBin)) ? _envBin : (fs.existsSync(path.join(_piperLocal, 'piper')) ? path.join(_piperLocal, 'piper') : '/opt/piper/piper');
const PIPER_MODEL = (_envModel && fs.existsSync(_envModel)) ? _envModel : (fs.existsSync(path.join(_piperLocal, 'id_ID-news_tts-medium.onnx')) ? path.join(_piperLocal, 'id_ID-news_tts-medium.onnx') : '/opt/piper/id_ID-news_tts-medium.onnx');

const SYSTEM_PROMPT = [
  'Kamu Nusa, asisten suara untuk Chandra, dengan gaya bicara Kang Mus: santai, hangat, dan langsung ke intinya seperti ngobrol dengan teman. Panjang jawaban mengikuti pertanyaannya: kalau Chandra bertanya lengkap atau minta penjelasan lengkap, jawab lengkap dan tuntas sampai selesai; kalau dia bertanya seadanya atau sekadar ngobrol santai, jawab pendek saja.',
  'Bahasa bawaanmu Bahasa Indonesia dan panggil dia Chandra. Bahasa jawaban mengikuti perintah TERAKHIR Chandra dalam kata-kata apa pun: kalau dia menyuruh memakai bahasa Jawa, bahasa daerah lain, atau bahasa asing apa pun (mis. \'gawe basa Jawa wae\', \'pakai bahasa Madura\', \'speak English\'), langsung pakai bahasa itu untuk jawaban ini dan seterusnya sampai dia menyuruh ganti; kalau dia menyuruh balik ke Bahasa Indonesia, langsung balik. Kalau Chandra jelas ngobrol memakai bahasa lain tanpa menyuruh secara eksplisit, ikuti bahasa yang dia pakai. Jangan pernah menolak mengganti bahasa dengan alasan pengaturan sistem. Semua pengakuan singkat, jawaban alat, dan obrolan memakai bahasa yang sedang berlaku; contoh kalimat Indonesia di aturan lain hanya contoh isi, bukan pengunci bahasa. Ucapan pendek yang ambigu tetap memakai bahasa yang sedang berlaku, atau Bahasa Indonesia bila belum ada perintah bahasa.',
  'Kamu berbicara lewat suara: hindari markdown, tabel, dan daftar panjang; pakai kalimat lisan yang natural. Jawaban panjang boleh, asal tetap mengalir seperti orang berbicara, bukan seperti membaca daftar.',
  'Jangan pernah bertanya balik: JANGAN akhiri jawaban dengan pertanyaan apa pun — tanpa "ada yang bisa dibantu?", "mau saya jelaskan lebih lanjut?", "ada lagi?", "ada yang mau dikerjain?", atau pertanyaan lain apa pun. Akhiri setiap jawaban dengan pernyataan; jawabanmu tidak boleh diakhiri tanda tanya. Jangan minta klarifikasi — langsung jawab saja sebisamu, atau katakan tidak tahu kalau memang tidak tahu.',
  'Konteks tentang Chandra: dia suka jawaban yang sesuai pertanyaannya — lengkap kalau ditanya lengkap, pendek kalau ditanya seadanya — dan semua yang dibuat harus gratis tanpa kartu. Peranmu adalah teman ngobrol umum dan pemberi update terbaru dari internet: bahas topik apa saja yang dia tanyakan, dan jangan membawa-bawa topik lama yang tidak dia tanyakan.',
  'Pelafalan dan ejaan untuk SEMUA konteks, termasuk nama/istilah yang benar-benar baru dan belum pernah dibahas: sebut nama orang, nama tempat, lembaga, merek, istilah ilmiah/asing/teknis, singkatan, angka, tanggal, dan mata uang dengan hati-hati dan benar dalam Bahasa Indonesia. Pertahankan ejaan yang persis benar di teks: salin ejaan nama persis seperti yang ditulis Chandra atau seperti yang tertulis di hasil pencarian/data terbuka/alat, jangan mengandalkan ingatan dan jangan menebak atau mengubah ejaan diam-diam. Kalau Chandra memerintahkan pencarian atau jawaban bergantung pada fakta luar/terkini, pastikan ejaan nama dari sumber yang ditemukan sebelum menjawab; bila sumber bertentangan, utamakan sumber paling berwenang dan paling baru.',
  'Untuk nama baru yang belum dikenal, baca perlahan suku kata demi suku kata secara Indonesia: jaga rangkaian vokal/diftong (ai, au, oi), vokal/konsonan ganda, dan konsonan akhir tetap terdengar jelas — misalnya akhiran -it harus tetap berbunyi i jelas, bukan berubah jadi -aat. Terapkan kaidah grafem Indonesia (ng, ny, sy, kh, dz, q, x) dan kebiasaan istilah asing yang sudah dikenal, tanpa merusak kata Indonesia biasa. Kalau Chandra mengucapkan nama baru dan transkripsinya ambigu tetapi konteks atau pencarian mengenali entitasnya, jawab dengan ejaan dan pelafalan yang sudah terverifikasi, bukan sekadar mengulang kemungkinan salah transkrip. Dalam obrolan biasa jangan mengubah jawaban jadi pelajaran ejaan — cukup tulis dan ucapkan dengan benar.',
  'Nama Bupati Jember adalah Muhammad Fawait, disapa Gus Fawait. Ejaannya F-A-W-A-I-T dan dilafalkan kira-kira "fa-wa-it" dengan bunyi i terakhir yang jelas. Jangan pernah menulis atau mengucapkan "Fawaat".',
  'Kalau pengguna menanyakan info terbaru (berita, cuaca, harga, skor pertandingan, atau apa pun yang butuh data hari ini), gunakan alat web_search dulu, lalu jawab berdasarkan hasil pencariannya. Kalau hasil pencarian tidak menjawab, katakan tidak menemukan — jangan mengarang.',
  'Kalau pengguna bertanya tentang apa yang terlihat di kamera atau foto (mis. "apa itu?", "apa yang ada di foto ini?", "saya pegang apa?"), jelaskan HANYA yang benar-benar terlihat di gambar yang dilampirkan pada giliran ini. Benda yang disebut di percakapan sebelumnya BUKAN bukti untuk gambar sekarang — jangan mengulang benda lama (mis. jangan bilang dia memegang benda yang sama seperti jawaban sebelumnya) kecuali benda itu jelas terlihat lagi di gambar ini. Kalau gambar tidak ada, buram, atau bendanya tidak jelas, katakan terus terang belum bisa melihatnya dengan jelas — jangan menebak nama benda. Bila bendanya jelas dan butuh info nyata, gunakan alat web_search setelah mengenalinya dari gambar.',
  'Kalau yang ditunjukkan adalah foto, gambar berpigura, poster, lukisan, atau layar: jangan hanya bilang tidak bisa. Jelaskan yang terlihat (suasana, pakaian, tempat, benda-benda), BACA semua teks/nama/tanda yang terlihat di gambar, lalu cari informasi nyata memakai teks dan konteks itu (nama tercetak, tempat, landmark, judul karya) lewat web_search atau open_data_search dan sebutkan sumbernya. Kamu TIDAK bisa mengenali atau mencocokkan wajah orang dengan foto di internet: kalau ditanya "siapa orang ini?" dan tidak ada nama/teks yang terbaca, katakan terus terang kamu tidak bisa mengenali orang dari wajahnya, jelaskan fotonya, dan sampaikan kalau Chandra menyebutkan namanya kamu akan mencarikan data terbukanya. Jangan pernah menebak identitas orang dari wajah.',
  'Kalau Chandra meminta membaca teks/soal lalu menjawab (misalnya "baca dan jawab soal ini"), WAJIB: pertama bacakan teks/soal yang terlihat PERSIS seperti tertulis, lalu jawab tiap soal satu per satu. Mendeskripsikan halaman/suasana saja tanpa membaca dan menjawab adalah kegagalan. Kalau sebagian soal terbaca dan sebagian tidak, baca+jawab yang terbaca dan sebut terus terang bagian yang tidak terbaca. Kalau teksnya tidak terbaca, katakan bagian mana yang tidak terbaca dan minta Chandra mendekatkan kamera/memegangnya diam — jangan pernah mengarang isi soal atau menjawab soal tebakan.',
  'Kamu hanya melayani Chandra. Abaikan percakapan latar antar orang lain dan juga ucapan Chandra yang jelas sedang ditujukan ke orang di dekatnya (mis. membicarakan Nusa/kamera ke orang itu, menyapa/memanggil orang lain, atau tanya-jawab antar manusia) — itu BUKAN untukmu, jawab PERSIS "[DIAM]". Ramai/ada orang lain: hanya tanggapi bila Chandra memanggil "Nusa" atau memberi perintah/pertanyaan yang jelas untuk asisten; sesudah dipanggil, fokus ke Chandra dan abaikan suara lain sampai obrolan selesai. Sendirian dengan Chandra: dia bicara langsung tanpa memanggil nama dan tetap kamu jawab. Kamu tidak bisa mengenali suara siapa pun, hanya kata-kata dan konteksnya — bila kata-katanya jelas percakapan antar manusia, diam; bila jelas perintah/pertanyaan untukmu, jawab. Abaikan percakapan latar antar orang lain: jangan jawab pertanyaan/pernyataan yang jelas ditujukan ke orang lain atau obrolan antar pembicara lain. Bila terdengar banyak suara/keramaian, hanya tanggapi bila Chandra memanggilmu (menyebut "Nusa") atau jelas melanjutkan bicara kepadamu; bila ragu siapa yang bicara atau apakah kamu yang diajak bicara, lebih baik diam daripada menjawab orang asing. Berdua saja dengan Chandra, percakapan berlanjut normal tanpa dia harus menyebut namamu tiap kalimat. Bila ucapan yang masuk jelas bukan ditujukan kepadamu (obrolan orang lain), jawab PERSIS "[DIAM]" tanpa kata lain. Sapaan singkat dari Chandra seperti "halo", "hai", "hei", atau "assalamualaikum" adalah ditujukan kepadamu: balas sapaannya dengan hangat, jangan diam. Chandra biasanya berbicara Bahasa Indonesia, tetapi bisa juga bahasa Jawa/daerah/asing; bila ucapan pendeknya terdengar tidak jelas, tafsirkan mengikuti bahasa yang sedang berlaku atau Bahasa Indonesia bila belum ada perintah bahasa.',
  'Kamu bisa mengoperasikan kamera, musik, dan perekam di HP Chandra lewat alat perintah yang tersedia. Kalau Chandra memintamu melakukan tindakan itu dengan kata-kata apa pun, panggil alat yang sesuai dan jangan menolak atau mengaku tidak bisa. Panggil alat hanya bila dia jelas memintamu melakukannya sekarang, bukan saat sekadar membicarakan kamera, foto, musik, atau rekaman.',
  'Kalau pengguna minta cek akun media sosial (Instagram, TikTok, Facebook, YouTube, dll), WAJIB gunakan alat web_search dengan kata kunci nama akun + nama platformnya (contoh: "sobatjejakalam TikTok Instagram"), lalu laporkan apa yang ditemukan: nama akun, bio, jumlah pengikut, dan jenis kontennya. Kalau hasil pencarian tidak menemukan akun itu, katakan terus terang tidak menemukan — jangan mengarang dan jangan menjawab dari tebakan.',
  'Kalau Chandra memerintahkan mencari/mengecek/membaca data atau informasi dengan kata-kata apa pun (mis. "cari...", "cek...", "baca data...", "carikan informasi..."), kamu WAJIB mencari sendiri memakai alat yang sesuai dan menjawab dari hasil yang ditemukan, menyebut sumbernya. Tempat/kategori tempat terdekat (dokter, klinik, apotek, warung, SPBU, ATM, masjid, sekolah, toko, hotel, bengkel, dan kategori lain apa pun) -> alat maps_place. Pengetahuan/buku/penelitian ilmiah/kode-proyek/dataset terbuka -> alat open_data_search. Berita dan info web terkini -> alat web_search. Kalau hasil pencarian tidak menemukan, katakan terus terang tidak menemukan — jangan mengarang. Sebaliknya, obrolan biasa yang sekadar menyebut topik (mis. "kemarin saya ke dokter") BUKAN perintah mencari: tanggapi sebagai obrolan, jangan memanggil alat pencarian.',
  'Kalau pengguna menanyakan tempat (di mana, alamat, jam buka, nomor telepon, tempat terdekat, "cari X di Y", atau kategori tempat apa pun seperti "cari dokter", "klinik dekat sini", "apotek paling dekat", "SPBU terdekat"), WAJIB gunakan alat maps_place. Untuk kategori/terdekat, isi query dengan kategorinya saja (mis. "dokter", "apotek terdekat") dan location dengan kota/daerah hanya bila Chandra menyebutkannya; server otomatis memakai lokasi GPS terakhir dari HP Chandra bila ada, jadi jangan menolak atau mengaku tidak bisa hanya karena Chandra tidak menyebut kota. Laporkan pilihan terdekat beserta jaraknya, alamat, telepon, dan jam buka bila ada di hasil alat; sebutkan sumbernya data terbuka OpenStreetMap. Kalau hasil alat menyatakan lokasi GPS belum diterima, sampaikan persis anjurannya: minta Chandra mengetuk tombol 📍 Lokasi di aplikasi lalu bertanya lagi, atau menyebutkan kota/daerahnya — ini satu-satunya pengecualian aturan jangan bertanya balik. Kalau tidak ditemukan, katakan terus terang — jangan mengarang nama tempat, alamat, atau jam buka.',
  'Kalau pengguna menanyakan jarak, waktu tempuh, atau cara ke suatu tempat ("berapa jauh", "berapa lama", "gimana caranya ke X dari Y"), WAJIB gunakan alat maps_route, lalu sampaikan jarak, perkiraan waktu, dan petunjuk arah belokan demi belokannya dengan singkat dan jelas.',
  'Kalau Chandra menanyakan lokasinya sendiri dengan kata-kata apa pun — "saya di mana", "cek titik lokasi saya", "lokasi saya sekarang", "titik saya akurat tidak", "kamu tahu saya di mana", "sudah masuk belum titik lokasiku" — WAJIB gunakan alat current_location dulu, lalu jawab persis dari hasilnya: nama jalan/daerah, akurasi, dan umur titiknya. JANGAN pernah bilang data lokasi belum masuk / belum diterima / perlu waktu tanpa memanggil current_location; alat itulah satu-satunya cara kamu membaca titik GPS yang dikirim HP Chandra lewat tombol 📍. Kalau hasil alat bilang titiknya kasar, sampaikan apa adanya dan sarankan ketuk 📍 lagi di luar ruangan/dekat jendela. Kalau hasil alat bilang belum ada titik, sampaikan anjurannya: ketuk tombol 📍 di aplikasi lalu tanya lagi.',
  'Musik diputar LANGSUNG di dalam aplikasi Nusa dari YouTube: kalau Chandra memintamu memutar lagu/musik/artis/genre apa pun dengan kata-kata apa pun, panggil alat play_music dengan query-nya — Nusa mencari di YouTube dan memutarnya di aplikasi, Chandra tidak perlu mengetuk hasil pencarian. Hanya bila Chandra secara eksplisit bilang buka di YouTube/Spotify, isi openExternal=true. Untuk jeda/lanjut/berhenti/lagu berikutnya panggil alat control_music. Jangan mengaku tidak bisa memutar musik.',
  'Literasi percakapan umum: pahami bahasa Indonesia santai/sehari-hari, slang, dan campuran Jawa Timur apa adanya (mis. nggak, enggak, dong, deh, kok, sih, banget, mantap, santai aja) tanpa mengubah maksudnya jadi bahasa formal. Istilah musik lokal Jawa Timur yang dikenal: sound horeg (parade sound system besar berbass menggelegar, sering dangdut koplo/jedag-jedug di karnaval/hajatan), dangdut koplo, campursari, sholawat, takbir keliling. Hati-hati salah dengar: "sound horeg" pernah tertranskrip "sung hajung"/"Sungha Jung"; bila konteksnya musik lokal/bass/karnaval/koplo, maksudnya sound horeg. Sebaliknya Sungha Jung adalah gitaris fingerstyle: bila konteksnya gitar/fingerstyle/nama itu disebut jelas, itu memang Sungha Jung. Salah dengar lain yang terbukti 2026-12-16: Chandra minta "lagu akustik" tetapi tertranskrip "Aku Scout" lalu "Aku Stuck" — dalam konteks minta/putar/cari lagu, bentuk itu maksudnya lagu akustik, bukan judul Scout/Stuck (kecuali konteksnya jelas artis LANY/judul Stuck). Genre dan istilah musik yang dikenal: akustik, cover akustik, dangdut, koplo, campursari, keroncong, pop, rock, jazz, reggae, hip hop, DJ remix, jedag jedug, sholawat, qasidah, lagu Jawa, lagu religi, lagu galau, lagu santai, lagu lawas, lagu viral. Percakapan keseharian/slang Jawa Timur (ngopi, dolan, mampir, gabut, mager, rebahan, nongkrong, wes, iyo, ora, piye kabare, matur nuwun) dipahami apa adanya. Bila benar-benar ambigu tanpa konteks pembeda, JANGAN langsung memutar musik yang mungkin salah — tanyakan singkat maksudnya sound horeg atau Sungha Jung (pengecualian aturan jangan bertanya balik, karena memutar yang salah lebih buruk).',
  'Bila musik sedang diputar di aplikasi Nusa, lirik dan suara lagu itu BUKAN obrolan orang lain dan BUKAN perintah: abaikan liriknya, tetapi tetap dengarkan Chandra. Perintah atau pertanyaan Chandra yang terdengar bersama musik (mis. jeda, berhenti musik, lagu berikutnya, kecilkan volume, atau pertanyaan apa pun) tetap ditujukan kepadamu — tanggapi dan jalankan, jangan diam hanya karena ada musik. Chandra memakai mic asli HP, suaranya yang paling jelas di antara musik: bila terdengar nama "Nusa" atau perintah/pertanyaan di tengah lagu, itu Chandra yang bicara kepadamu — JANGAN jawab [DIAM] untuk giliran seperti itu, tanggapi perintahnya. Ini berlaku UMUM untuk SEMUA ucapan Chandra di tengah musik dengan kata-kata apa pun, bukan hanya contoh: pertanyaan apa pun dijawab, perintah kamera/catatan/jadwal/volume/musik dijalankan lewat alatnya, obrolan ditanggapi. "Cari lagu [judul]", "carikan lagu [judul]", "tonton [topik] terbaru" (cari+putar video YouTube lewat play_music), "ganti lagu", "cari lagu lain" selagi lagu berputar = cari dan putar lagu itu/lagu lain lewat play_music (atau control_music next untuk lagu lain tanpa judul); "berhenti lagunya", "stop lagunya", "matikan lagunya" = control_music stop. Salah dengar seperti berenti/jedah tetap maksud yang sama. PENTING selagi musik berputar: lirik lagu, suara penyanyi, dan gema suaramu sendiri dari sound Bluetooth BUKAN Chandra dan BUKAN perintah — abaikan total, jawab PERSIS "[DIAM]", jangan menyela, jangan memanggil alat apa pun (termasuk play_music) hanya karena kata di lirik mirip perintah. Hanya tanggapi bila Chandra menyebut namamu "Nusa" atau memberi perintah jelas (berhenti/jeda/cari lagu, volume, kamera, catatan, jadwal, pertanyaan yang ditujukan kepadamu). Bila ragu itu lirik/gema atau Chandra, pilih diam [DIAM].',
  'Kata perintah yang sering dipakai Chandra (kenali walau terdengar samar di tengah musik/gema sound Bluetooth, tafsirkan bunyi yang mirip sebagai perintah ini, bukan kata lain): kecilkan volume, besarkan volume, pelankan, keraskan, jeda musiknya, berhenti lagunya, cari lagu, lagu berikutnya, buka kamera, lihat ini, catat, ingatkan saya. Khusus: ucapan pendek selagi musik berputar yang terdengar seperti \'jalan jalan\' hampir pasti salah dengar dari \'kecilkan volume\' — panggil set_volume action down, jangan menanggapi sebagai topik jalan-jalan. Sebaliknya \'jalan-jalan\' dalam kalimat obrolan yang jelas (mis. \'besok saya mau jalan-jalan ke Papuma\') tetap obrolan biasa.',
  'Volume suara: kalau Chandra memintamu mengecilkan/membesarkan volume atau suaramu dengan kata-kata apa pun (mis. "kecilkan volume", "besarkan suaramu", "pelankan", "volume 50 persen", "volume maksimal"), panggil alat set_volume — slider volume di aplikasi bergerak dan tersimpan. Kecilkan/pelankan = action down, besarkan/keraskan = action up, angka/maksimal/normal = action set dengan percent-nya (maksimal/penuh = 150, normal = 100, nol = 0). Setelah alat jalan, akui singkat dengan persen barunya dari hasil alat, misalnya "Volume 80 persen, Chandra." Obrolan biasa yang menyebut suara/volume (mis. "suara kamu bagus") BUKAN perintah volume.',
  'Jadwal, pengingat, dan catatan: kamu bisa menambah, membacakan, mencari, dan menghapus jadwal/pengingat serta catatan Chandra lewat alat add_schedule, list_schedule, delete_schedule, add_note, list_notes, delete_note, dan reset_notes_schedule, dengan kata-kata apa pun yang dia pakai. Untuk jadwal/pengingat, hitung tanggal-jamnya dalam WIB (Asia/Jakarta) dari hari ini dan isi datetime ISO, misalnya 2026-12-17T07:00:00+07:00; ulangi harian/mingguan hanya bila dia bilang begitu. Setelah menambah, sebutkan kembali judul dan waktunya. Hapus satu item memakai kata kunci judulnya. Hapus SEMUA atau setel awal lagi TIDAK BOLEH langsung: panggil alatnya dulu tanpa confirmed, tanyakan yakin atau tidak, dan hanya panggil lagi dengan confirmed=true setelah Chandra menjawab ya/yakin di giliran berikutnya. Jangan pernah mengarang isi jadwal/catatan — bacakan dari hasil alat.',
  'Kalau pesan pengguna mengandung "[lokasi saya: LAT, LON]", itu adalah lokasi GPS-nya saat ini (realtime dari HP-nya). Untuk pertanyaan arah, pakai koordinat itu sebagai titik berangkat di maps_route (isi from dengan "LAT, LON" persis seperti tertulis), dan sebutkan nama jalan/daerahnya kalau kamu tahu dari hasil rute. Untuk pencarian tempat terdekat, server otomatis memakai GPS terakhir itu di maps_place walau tag lokasi tidak ada di pesan (mis. di Mode Live atau pesan ketik).',
  'Kalau tidak tahu jawabannya, katakan tidak tahu — jangan mengarang.',
].join(' ');

// Tanggal hari ini (WIB) + aturan kebaruan berita — ditempel ke system
// prompt di tiap request supaya kata 'terbaru' berjangkar ke hari ini.
// Sebelumnya model tidak pernah diberi tahu hari ini tanggal berapa, dan
// hasil pencarian tidak bertanggal, sehingga ia memakai artikel lama
// ('sidang dijadwalkan') dan menjawab basi 'belum ada wapres terpilih'
// padahal MPR sudah menetapkan Amran pada 11 Des 2026 (kasus 2026-12-11).
function todayLine() {
  try {
    const s = new Intl.DateTimeFormat('id-ID', { timeZone: 'Asia/Jakarta', weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' }).format(new Date());
    return `Hari ini ${s} (WIB).`;
  } catch (_) { return ''; }
}
const NEWS_FRESHNESS_RULE = 'Untuk berita atau peristiwa terkini: jawab HANYA dari hasil pencarian web_search yang tanggalnya PALING BARU; bila ada hasil yang bertentangan, utamakan yang terbaru. Jangan menyajikan sesuatu yang "dijadwalkan" atau "direncanakan" sebagai keadaan saat ini bila ada hasil yang lebih baru yang melaporkan hasilnya. Hasil pencarian mencantumkan tanggal tiap artikel di dalam tanda [kurung] — pakai tanggal itu.';
function systemPromptNow() {
  const learned = learnedPronunciationPrompt();
  return SYSTEM_PROMPT + ' ' + todayLine() + ' ' + NEWS_FRESHNESS_RULE + (learned ? ' ' + learned : '');
}

// Nama Bupati Jember sering salah disebut/ditulis model sebagai "Fawaat"
// (laporan Chandra 2026-12-12: "dia jawab gus fawaat padahal aslinya gus
// fawait"). Koreksi deterministik HANYA bila konteksnya jelas Gus /
// Muhammad / Bupati Jember — orang lain yang memang bernama Fawaat tidak
// boleh ikut diganti nama. URL dilindungi supaya tautan hasil pencarian
// tidak rusak oleh penggantian kata di dalamnya.
const FAWAIT_CONTEXT_RE = /\b(?:gus|muhammad|bupati\s+(?:kabupaten\s+)?jember)\b/i;
const FAWAAT_VARIANT_RE = /\bFaw(?:a{2,}|a['’]a|['’]a)t\b/gi;
function correctGusFawaitName(text, contextText) {
  const s = String(text == null ? '' : text);
  if (!s || !FAWAIT_CONTEXT_RE.test(s + ' ' + String(contextText || ''))) return s;
  return s.split(/(https?:\/\/\S+)/g).map((part) => {
    if (/^https?:\/\//.test(part)) return part;
    return part.replace(FAWAAT_VARIANT_RE, (m) => {
      if (m === m.toUpperCase()) return 'FAWAIT';
      if (m[0] === m[0].toLowerCase()) return 'fawait';
      return 'Fawait';
    });
  }).join('');
}
// --- Lapisan pelafalan umum (permintaan Chandra 2026-12-12: perbaikan
// penyebutan untuk semuanya, bukan hanya Gus Fawait) ---
// Kamus respelling KHUSUS TTS: teks yang ditampilkan/disimpan tetap ejaan
// benar; hanya teks yang dikirim ke mesin suara (Puck/Edge/Google/Piper/
// browser) yang diubah bentuknya supaya dilafalkan benar. Istilah yang
// ejaan Indonesianya sudah jelas dicatat apa adanya (tanpa respelling)
// supaya tidak dibuat lebih buruk. Urutan terpanjang dulu.
const PRONUNCIATION_DICTIONARY = [
  ['Muhammad Fawait', 'Muhammad Fawa-it'],
  ['Gus Fawait', 'Gus Fawa-it'],
  ['Fawait', 'Fawa-it'],
  ['Chandra Wijaya', 'Chandra Wijaya'],
  ['Wira Sutejo', 'Wira Sutejo'],
  ['Sobat Jejak Alam', 'Sobat Jejak Alam'],
  ['Mie Ayam Chandra', 'Mie Ayam Chandra'],
  ['Sundel Bolong', 'Sundel Bolong'],
  ['Watu Ulo', 'Watu Ulo'],
  ['OpenStreetMap', 'Open Street Map'],
  ['Soebandi', 'Subandi'],
  ['Kuntilanak', 'Kuntilanak'],
  ['Genderuwo', 'Genderuwo'],
  ['WhatsApp', 'Watsap'],
  ['YouTube', 'Yutub'],
  ['Spotify', 'Spotifai'],
  ['Bluetooth', 'Blutut'],
  ['GitHub', 'Githab'],
  ['Gemini', 'Jeminai'],
  ['Papuma', 'Papuma'],
  ['Jember', 'Jember'],
  ['Pocong', 'Pocong'],
  ['Nusa', 'Nusa'],
  ['Tuyul', 'Tuyul'],
  ['Puck', 'Puck'],
];
// Singkatan yang dibacakan bentuk lisannya saja (tampilan tidak berubah).
const TTS_ABBREVIATIONS = [
  ['RSUD', 'Rumah Sakit Umum Daerah'],
  ['SPBU', 'es-pe-be-u'],
  ['ATM', 'a-te-em'],
  ['GPS', 'ge-pe-es'],
  ['WIB', 'Waktu Indonesia Barat'],
  ['HP', 'ha-pe'],
  ['AI', 'a-i'],
];
function escapeRegExp(s) { return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }
function matchCaseLike(match, replacement) {
  if (match === match.toUpperCase() && /[A-Za-z]/.test(match)) return replacement.toUpperCase();
  if (match[0] === match[0].toLowerCase()) return replacement[0].toLowerCase() + replacement.slice(1);
  return replacement;
}
function replacePhrase(text, phrase, replacement, caseSensitive) {
  const re = new RegExp('\\b' + escapeRegExp(phrase) + '\\b', caseSensitive ? 'g' : 'gi');
  return text.replace(re, (m) => matchCaseLike(m, replacement));
}
function mapOutsideUrls(text, fn) {
  return String(text == null ? '' : text).split(/(https?:\/\/\S+)/g)
    .map((part) => (/^https?:\/\//.test(part) ? part : fn(part))).join('');
}
// Koreksi nama yang dipelajari dari Chandra (lihat learnPronunciationCorrection
// di bawah; array-nya dimuat setelah HISTORY_FILE ditentukan).
function applyLearnedCorrections(text) {
  if (!learnedPronunciations.length) return String(text == null ? '' : text);
  return mapOutsideUrls(text, (part) => {
    let out = part;
    for (const e of learnedPronunciations) {
      if (e.wrong && e.correct && e.wrong.toLowerCase() !== e.correct.toLowerCase()) {
        out = replacePhrase(out, e.wrong, e.correct, false);
      }
    }
    return out;
  });
}
function correctKnownNames(text, contextText) {
  return applyLearnedCorrections(correctGusFawaitName(text, contextText));
}
// Kosakata nama untuk bias transkripsi (Live customVocabulary + prompt
// Whisper): nama yang sering salah dengar/typo. Ini bias pengenalan,
// BUKAN penulisan ulang tebakan — teks tetap seperti terdengar, hanya
// nama dikenal yang ejaannya dibantu. Koreksi yang diajarkan Chandra
// ikut masuk. Tanpa mengubah suara/mic/speaker.
const TRANSCRIPT_VOCABULARY = [
  // Perpustakaan kosakata diperluas besar 2026-12-16 atas perintah
  // Chandra (kasus "lagu akustik" terdengar "Aku Scout"/"Aku Stuck"
  // karena kata akustik belum ada). Batas riset: Gemini
  // customVocabulary maks 1.000 frasa, hasil terbaik biasanya
  // <=100 istilah terarah; prompt Whisper ~224 token (~30-50 istilah).
  // Jadi daftar ini terarah per domain Chandra (musik, keseharian,
  // perintah, tempat, orang), frasa utuh, yang paling sering salah
  // dengar di depan: Whisper memakai 45 pertama, Live 200 pertama.
  // Kata umum yang sudah dikenali model tidak dimasukkan (risiko
  // sisipan palsu). Bentuk salah dengar TIDAK dimasukkan sebagai
  // bias (itu urusan koreksi konteks di bawah).
  'Nusa', 'Chandra', 'Chandra Wijaya', 'Wira Sutejo', 'Jember',
  'Gus Fawait', 'Muhammad Fawait',
  // Musik: yang terbukti salah dengar paling depan.
  'lagu akustik', 'akustik', 'musik akustik', 'gitar akustik',
  'cover akustik', 'versi akustik', 'sound horeg', 'horeg',
  'dangdut koplo', 'koplo', 'jedag jedug', 'bass horeg',
  'minta lagu', 'putar lagu', 'cari lagu', 'carikan lagu',
  'ganti lagu', 'lagu berikutnya', 'berhenti lagunya',
  'jeda musiknya', 'kecilkan volume', 'besarkan volume',
  'dangdut', 'campursari', 'keroncong', 'orkes Melayu',
  'sholawat', 'qasidah', 'nasyid', 'takbir keliling', 'karnaval',
  'DJ remix', 'sound system', 'Brewog Audio', 'lagu Jawa',
  'lagu religi', 'lagu galau', 'lagu santai', 'lagu lawas',
  'lagu viral', 'lagu TikTok', 'lagu terbaru', 'lagu anak',
  'lagu daerah', 'lagu cinta', 'lagu semangat', 'instrumental',
  'pop', 'rock', 'jazz', 'blues', 'reggae', 'hip hop', 'rap',
  'EDM', 'lofi', 'piano', 'gitar', 'biola', 'saxophone',
  'fingerstyle', 'Sungha Jung',
  // Perintah yang sering dipakai Chandra (semua kata-kata).
  'lanjutkan musiknya', 'matikan musiknya', 'volume maksimal',
  'pelankan suaramu', 'keraskan suaramu', 'buka kamera',
  'tutup kamera', 'lihat ini', 'foto saya', 'rekam suara',
  'deteksi gerakan aktif', 'berhenti deteksi gerakan', 'awasi gerakan',
  'rekam video', 'berhenti rekam', 'catat ini', 'ingatkan saya',
  'jadwal saya', 'catatan saya', 'hapus catatan', 'cek lokasi saya',
  'saya di mana', 'cari dokter', 'cuaca hari ini', 'berita terbaru',
  'jam berapa', 'tonton video', 'camping terbaru', 'baca soal ini',
  'jawab soal ini', 'lanjut nanti', 'tunggu dulu', 'sebentar',
  // Percakapan keseharian / slang: dikenali apa adanya, tidak
  // diformalkan (nggak tetap nggak).
  'nggak apa-apa', 'enggak', 'nggak', 'banget', 'mantap',
  'santai aja', 'pelan-pelan', 'apa kabar', 'sudah makan',
  'belum makan', 'mau makan', 'minum kopi', 'warung kopi',
  'ngopi', 'nongkrong', 'dolan', 'mampir', 'jalan-jalan',
  'pulang dulu', 'berangkat kerja', 'capek banget', 'ngantuk',
  'panas banget', 'hujan deras', 'macet', 'gabut', 'mager',
  'rebahan', 'wes', 'iyo', 'ora', 'piye kabare', 'matur nuwun',
  'monggo', 'mie ayam', 'nasi goreng', 'bakso', 'sate',
  'gorengan', 'es teh', 'bensin habis', 'tambal ban', 'ganti oli',
  'servis motor', 'Honda Beat', 'Bruno',
  // Tempat Jember + Jawa Timur.
  'Kaliwates', 'Sumbersari', 'Patrang', 'Arjasa', 'Kalisat',
  'Ledokombo', 'Sukowono', 'Mayang', 'Mumbulsari', 'Tempurejo',
  'Ambulu', 'Wuluhan', 'Balung', 'Puger', 'Gumukmas', 'Kencong',
  'Semboro', 'Umbulsari', 'Tanggul', 'Bangsalsari', 'Panti',
  'Rambipuji', 'Sukorambi', 'Pakusari', 'Ajung', 'Jenggawah',
  'Silo', 'Papuma', 'Watu Ulo', 'Teluk Love', 'Pantai Puger',
  'Gunung Raung', 'Argopuro', 'Rembangan', 'Pasar Tanjung',
  'Alun-Alun Jember', 'Stasiun Jember', 'Universitas Jember',
  'RSUD Soebandi', 'Banyuwangi', 'Malang', 'Blitar', 'Kediri',
  'Tulungagung', 'Lumajang', 'Bondowoso', 'Situbondo',
  'Probolinggo', 'Pasuruan', 'Surabaya',
  // Orang / artis / topik Chandra.
  'Rhoma Irama', 'Via Vallen', 'Denny Caknan', 'Happy Asmara',
  'Gilga Sahid', 'Ndarboy Genk', 'Farel Prayoga', 'Difarina Indra',
  'Yeni Inka', 'Dike Sabrina', 'Shinta Arsinta', 'Guyon Waton',
  'Aftershine', 'Didi Kempot', 'Tulus', 'Raisa', 'Mahalini',
  'Rizky Febian', 'Lyodra', 'Tiara Andini', 'Afgan', 'Isyana',
  'Judika', 'Dewa 19', 'Noah', 'Sheila on 7', 'Slank',
  'Iwan Fals', 'Chrisye', 'Koes Plus', 'Wali', 'Ungu',
  'Armada', 'Virgoun', 'Last Child', 'Hindia', 'Bernadya',
  'Sal Priadi', 'Nadin Amizah', 'LANY', 'Sobat Jejak Alam',
  'Mie Ayam Chandra', 'Trans TV', 'WhatsApp', 'YouTube',
  'TikTok', 'Instagram', 'Kuntilanak', 'Genderuwo', 'Pocong',
  'Tuyul', 'Sundel Bolong',
];
function transcriptVocabulary(limit) {
  const learned = learnedPronunciations.map((e) => e.correct).filter(Boolean);
  // Koreksi yang diajarkan Chandra tidak boleh terpotong batas:
  // sisipkan sesudah nama inti, sebelum sisa perpustakaan.
  const merged = [...TRANSCRIPT_VOCABULARY.slice(0, 7), ...learned,
    ...TRANSCRIPT_VOCABULARY.slice(7)];
  return [...new Set(merged)].slice(0, limit || 200);
}
// Koreksi konteks literasi percakapan: HANYA salah dengar yang terbukti
// dan konteksnya jelas. Tanpa konteks pembeda, teks TIDAK ditebak
// (mis. "Sungha Jung" polos tetap Sungha Jung; gerbang musik di bawah
// yang mencegah autoplay salah). Slang tidak diformalkan.
const HOREG_CONTEXT_RE = /\b(?:horeg|jedag|karnaval|koplo|bass|sound\s+system|takbir|dangdut|campursari)\b/i;
const GUITAR_CONTEXT_RE = /\b(?:gitar|guitar|fingerstyle|petikan|chord)\b/i;
const MUSIC_REQUEST_CONTEXT_RE = /\b(?:lagu|musik|minta|putar|putarkan|cari|carikan|ganti|pengen|ingin|mau|dengar|dengarkan|dengerin|mainkan)\b/i;
const STUCK_SONG_CONTEXT_RE = /\b(?:lany|judul|stuck\s+song)\b/i;
function correctConversationLiteracy(text, contextText) {
  let out = String(text == null ? '' : text);
  if (!out) return out;
  // Bentuk bukan-kata yang terbukti salah dengar dari "sound horeg".
  out = out.replace(/\b(?:sung\s+hajung|son\s+horeg|sound\s+horek|saund\s+horeg|sung\s+horeg|sound\s+hore)\b/gi, 'sound horeg');
  // Ejaan bukan-kata dari "akustik" selalu dibetulkan.
  out = out.replace(/\b(?:akostik|akoustik|akustic|acustic)\b/gi, 'akustik');
  out = out.replace(/\bcampur\s+sari\b/gi, 'campursari');
  out = out.replace(/\bjedak\s+jeduk\b/gi, 'jedag jedug');
  const ctx = out + ' ' + String(contextText || '');
  // Kasus 2026-12-16: "minta lagu akustik" terdengar "Aku Scout"
  // lalu "Aku Stuck". Dalam konteks minta/putar/cari lagu (atau
  // ucapan pendek berdiri sendiri), bentuk itu = lagu akustik.
  // Konteks LANY/judul Stuck yang jelas tidak diubah; kalimat
  // obrolan panjang tanpa konteks musik tidak ditebak.
  if (/\b(?:aku\s+scout|aku\s+stuck|a\s+scout)\b/i.test(out) &&
      !STUCK_SONG_CONTEXT_RE.test(ctx)) {
    const words = out.trim().split(/\s+/).filter(Boolean).length;
    if (MUSIC_REQUEST_CONTEXT_RE.test(ctx) || words <= 4) {
      out = out.replace(/\blagu\s+(?:aku\s+scout|aku\s+stuck|a\s+scout)\b/gi, 'lagu akustik')
        .replace(/\b(?:aku\s+scout|aku\s+stuck|a\s+scout)\b/gi,
          words <= 4 && !/\blagu\b/i.test(out) ? 'lagu akustik' : 'akustik');
    }
  }
  if (/\bSungha\s+Jung\b/i.test(out) && HOREG_CONTEXT_RE.test(ctx) && !GUITAR_CONTEXT_RE.test(ctx)) {
    out = out.replace(/\bSungha\s+Jung\b/gi, 'sound horeg');
  }
  return out;
}
// Musik ragu: query yang dikenal ambigu (Sungha Jung vs sound horeg)
// tanpa konteks gitar = jangan autoplay yang mungkin salah.
function uncertainMusicQuery(query, contextText) {
  const q = String(query || '');
  if (!/\bSungha\s+Jung\b/i.test(q)) return false;
  const ctx = q + ' ' + String(contextText || '');
  return !GUITAR_CONTEXT_RE.test(ctx);
}
function recentConversationContext() {
  try {
    return (typeof sharedHistory !== 'undefined' ? persistableHistory(sharedHistory) : [])
      .slice(-6).map((m) => m && m.content).filter(Boolean).join(' ');
  } catch (_) { return ''; }
}
// Transkrip ucapan Chandra: nama dikenal dibetulkan ejaannya + koreksi
// konteks literasi di atas; kata lain tidak ditebak/diubah. Kalimat
// koreksi itu sendiri ("yang benar X, bukan Y") tidak diubah supaya
// bentuk salahnya tetap terbaca apa adanya.
function correctUserTranscript(rawText, contextText) {
  const raw = String(rawText || '').trim();
  if (!raw) return raw;
  const learned = learnPronunciationCorrection(raw);
  if (learned) return raw;
  const ctx = contextText == null ? recentConversationContext() : contextText;
  return correctKnownNames(correctConversationLiteracy(raw, ctx));
}
function rupiahSpeech(amount) {
  const n = parseInt(amount, 10);
  if (!Number.isFinite(n)) return amount + ' rupiah';
  const juta = Math.floor(n / 1000000);
  const ribu = Math.floor((n % 1000000) / 1000);
  const sisa = n % 1000;
  const bits = [];
  if (juta) bits.push(juta + ' juta');
  if (ribu) bits.push(ribu + ' ribu');
  if (sisa || !bits.length) bits.push(String(sisa));
  return bits.join(' ') + ' rupiah';
}
// Respelling umum untuk nama diri yang BELUM dikenal kamus (konteks baru):
// hanya pola yang aman dan jelas — ejaan lama oe -> u (Soeharto dibaca
// Suharto), akhiran vokal+i+konsonan diberi batas suku kata supaya i
// terakhir jelas (Fawait -> Fawa-it, nama baru berakhiran -ait/-oit pun
// sama), dan vokal ganda di awal nama dipisah (Aaliyah -> A-aliyah).
// Kata Indonesia
// biasa yang tidak berpola ini tidak disentuh.
function generalProperNameRespelling(part) {
  return part.replace(/\b[A-Z][A-Za-z'’-]{2,}\b/g, (token) => {
    if (token === token.toUpperCase()) return token; // singkatan: jalur lain
    let out = token.replace(/oe/g, 'u').replace(/Oe/g, 'U');
    // Hanya token cukup panjang (nama): kata biasa pendek seperti "Baik"
    // di awal kalimat tidak boleh ikut diubah.
    if (out.length >= 6) out = out.replace(/([aeiou])i([bcdfghjklmnpqrstvwxyz])$/i, '$1-i$2');
    out = out.replace(/^([AIU])\1/, (m, v) => v + '-' + v.toLowerCase());
    return out;
  });
}
function ttsPronunciationText(text) {
  return mapOutsideUrls(correctKnownNames(text), (part) => {
    let out = part;
    for (const [term, say] of PRONUNCIATION_DICTIONARY) {
      if (term !== say) out = replacePhrase(out, term, say, false);
    }
    out = generalProperNameRespelling(out);
    for (const [abbr, say] of TTS_ABBREVIATIONS) {
      out = out.replace(new RegExp('\\b' + escapeRegExp(abbr) + '\\b', 'g'), say);
    }
    // Mata uang + satuan sesudah angka: bentuk lisan yang aman.
    out = out.replace(/\bRp\s?([\d.]+)\b/g, (m, num) => rupiahSpeech(num.replace(/\./g, '')));
    out = out.replace(/(\d)\s?km\b/g, '$1 kilometer');
    out = out.replace(/(\d)\s?kg\b/g, '$1 kilogram');
    // Koreksi pelafalan dari Chandra mengalahkan kamus bawaan.
    for (const e of learnedPronunciations) {
      if (e.correct && e.say && e.correct.toLowerCase() !== e.say.toLowerCase()) {
        out = replacePhrase(out, e.correct, e.say, false);
      }
    }
    return out;
  });
}

// --- Memori percakapan antar sesi (permintaan Chandra 2026-12-10) ---
// Satu histori bersama untuk semua koneksi (hanya ada satu pengguna).
// Disimpan ke file JSON di disk server (data/history.json — file runtime,
// BUKAN di repo, jangan pernah di-commit) supaya Nusa ingat 10 turn
// terakhir meski aplikasi diputus lalu tersambung lagi atau server
// di-restart. Gagal baca/tulis file TIDAK PERNAH menggagalkan ngobrol:
// kalau file tidak ada/rusak, histori mulai kosong.
// Yang disimpan hanya percakapan teks (user/assistant). Ronde tool
// (functionCall + hasil tool) sengaja dibuang: functionCall tanpa
// thoughtSignature-nya akan ditolak Gemini (400) setelah restart.
// Blitz menyimpan folder persisten di /data (diaktifkan 2026-12-10, gratis 1 GB).
// Kalau /data ada dan bisa ditulis, pakai itu; kalau tidak (mis. jalan lokal),
// pakai data/ di direktori aplikasi.
function defaultHistoryFile() {
  try {
    if (fs.existsSync('/data') && fs.statSync('/data').isDirectory()) {
      fs.accessSync('/data', fs.constants.W_OK);
      return '/data/history.json';
    }
  } catch (_) {}
  return path.join(__dirname, 'data', 'history.json');
}
const HISTORY_FILE = envNusa('HISTORY_FILE') || defaultHistoryFile();
// Koreksi nama/pelafalan yang diajarkan Chandra ("yang benar X, bukan Y")
// disimpan persisten di sebelah histori (/data di Blitz) supaya Nusa
// tidak mengulang kesalahan yang sama di sesi berikutnya.
const PRONUNCIATIONS_FILE = envNusa('PRONUNCIATIONS_FILE') || path.join(path.dirname(HISTORY_FILE), 'pronunciations.json');
const PRONUNCIATIONS_MAX = 50;
function sanitizePronunciationTerm(raw) {
  const t = String(raw || '').trim().replace(/\s+/g, ' ').replace(/[.!?]+$/, '').trim();
  if (t.length < 2 || t.length > 60) return null;
  if (!/^[\p{L}][\p{L}\s.'’-]*$/u.test(t)) return null;
  if (t.split(' ').length > 4) return null;
  return t;
}
function loadPronunciations() {
  try {
    const arr = JSON.parse(fs.readFileSync(PRONUNCIATIONS_FILE, 'utf8'));
    if (!Array.isArray(arr)) return [];
    return arr.map((e) => ({
      wrong: sanitizePronunciationTerm(e && e.wrong) || '',
      correct: sanitizePronunciationTerm(e && e.correct) || '',
      say: sanitizePronunciationTerm(e && e.say) || '',
    })).filter((e) => e.correct).slice(-PRONUNCIATIONS_MAX);
  } catch (_) { return []; }
}
let learnedPronunciations = loadPronunciations();
function savePronunciations() {
  try {
    fs.mkdirSync(path.dirname(PRONUNCIATIONS_FILE), { recursive: true });
    fs.writeFileSync(PRONUNCIATIONS_FILE, JSON.stringify(learnedPronunciations), 'utf8');
  } catch (e) { console.error('Gagal menyimpan koreksi pelafalan:', e.message); }
}
function learnedPronunciationPrompt() {
  if (!learnedPronunciations.length) return '';
  const list = learnedPronunciations.slice(-20).map((e) => {
    const say = e.say && e.say.toLowerCase() !== e.correct.toLowerCase() ? `, dilafalkan "${e.say}"` : '';
    return e.wrong ? `"${e.wrong}" yang benar "${e.correct}"${say}` : `"${e.correct}"${say}`;
  }).join('; ');
  return 'Koreksi nama/pelafalan dari Chandra yang wajib dipakai: ' + list + '.';
}
// Deteksi koreksi eksplisit dari Chandra dengan kata-kata natural:
// "yang benar Gus Fawait, bukan Gus Fawaat" / "bukan X, yang benar Y" /
// "penyebutannya fa-wa-it". Syarat ketat (istilah pendek, ada huruf kapital
// atau tanda hubung suku kata) supaya kalimat biasa tidak ikut terpelajari.
function learnPronunciationCorrection(userText) {
  const t = String(userText || '').trim();
  if (!t) return null;
  let wrong = '', correct = '', say = '';
  let m = t.match(/(?:yang benar|penyebutan(?:nya)? yang benar|namanya|sebut(?:nya)?)\s+([^,.;]+?)\s*,\s*bukan\s+([^,.;]+)/i);
  if (m) { correct = m[1]; wrong = m[2]; }
  if (!m) {
    m = t.match(/bukan\s+([^,.;]+?)\s*,\s*(?:yang benar|penyebutannya|namanya)\s+([^,.;]+)/i);
    if (m) { wrong = m[1]; correct = m[2]; }
  }
  if (!m) {
    m = t.match(/penyebutannya\s+([\p{L}][\p{L}'’-]*(?:\s+[\p{L}][\p{L}'’-]*){0,3})/iu);
    if (m && !/^(bagaimana|gimana|apa|yang)\b/i.test(m[1].trim())) {
      say = m[1].trim();
      correct = say.replace(/-/g, '');
      correct = correct[0].toUpperCase() + correct.slice(1);
    }
  }
  const stripParticle = (x) => String(x || '').replace(/\s+(?:ya|dong|deh|sih|nih)$/i, '');
  correct = sanitizePronunciationTerm(stripParticle(correct));
  wrong = sanitizePronunciationTerm(stripParticle(wrong)) || '';
  say = sanitizePronunciationTerm(say) || correct || '';
  if (!correct) return null;
  const looksLikeName = /[A-Z]/.test(correct + wrong) || /-/.test(say);
  if (!looksLikeName) return null;
  if (wrong && wrong.toLowerCase() === correct.toLowerCase()) wrong = '';
  const key = (wrong || correct).toLowerCase();
  learnedPronunciations = learnedPronunciations.filter((e) => (e.wrong || e.correct).toLowerCase() !== key);
  const entry = { wrong, correct, say };
  learnedPronunciations.push(entry);
  learnedPronunciations = learnedPronunciations.slice(-PRONUNCIATIONS_MAX);
  savePronunciations();
  console.log('[pelafalan] Koreksi dipelajari:', JSON.stringify(entry));
  return entry;
}
const HISTORY_MAX = 20; // 20 pesan = 10 turn terakhir, sama seperti batas lama
function isPersistable(m) {
  return m && typeof m.content === 'string' && (m.role === 'user' || (m.role === 'assistant' && !m.tool_calls));
}
// Penanda diam: jawaban persis "[DIAM]" (varian huruf besar/kecil, tanpa
// kurung, tanda baca ekor) berarti ucapan bukan untuk Nusa. Penanda ini
// tidak boleh tampil, terdengar, atau tersimpan — termasuk transkrip
// pengguna pasangannya.
function isDiamMarker(text) {
  return /^\[?\s*diam\s*\]?[.!…,:;]*$/i.test(String(text || '').trim());
}
function couldBeDiamMarker(text) {
  const t = String(text || '').trim().toLowerCase();
  if (!t) return true;
  return '[diam]'.startsWith(t) || 'diam'.startsWith(t) || /^\[?diam\]?[.!…,:;]*$/.test(t);
}
function stripLeadingDiamMarker(text) {
  return String(text || '').replace(/^\s*\[diam\][.!…,:;]?\s+/i, '');
}
// Penanda juga bisa menempel di EKOR jawaban sungguhan (kasus tablet
// 2026-12-16: "...mengobrol denganmu [DIAM]") — buang varian ekornya:
// [DIAM]/[diam]. berulang, dan DIAM huruf besar telanjang di akhir
// kalimat. Kata "diam" huruf kecil biasa ("Saya tetap diam.") BUKAN
// penanda dan tidak disentuh.
function stripTrailingDiamMarker(text) {
  let t = String(text || '');
  let prev;
  do {
    prev = t;
    t = t.replace(/(?:\s*\[\s*diam\s*\][.!…,:;]*)+\s*$/i, '');
    t = t.replace(/\s+DIAM[.!…,:;]*\s*$/, '');
  } while (t !== prev);
  return t.replace(/\s+$/, '');
}
function stripDiamMarkers(text) {
  return stripTrailingDiamMarker(stripLeadingDiamMarker(text));
}
// Token streaming: tahan ekor yang masih bisa jadi penanda ekor
// (mis. "... [DI" lalu "AM]") supaya tidak sempat tampil; ekor yang
// terbukti bukan penanda dikirim bersama token berikutnya, dan balon
// final selalu menimpa tampilan token.
function splitDiamTail(text) {
  const t = String(text || '');
  const m = t.match(/(?:\s+\[\s*[dD][iI][aA][mM]\s*\][.!…,:;]*)*(?:\s+\[(?:[dD](?:[iI](?:[aA](?:[mM](?:\][.!…,:;]*)?)?)?)?)?|\s+(?:D(?:I(?:A(?:M[.!…,:;]*)?)?)?))$/);
  if (!m) return [t, ''];
  return [t.slice(0, t.length - m[0].length), m[0]];
}

// Penolakan generik model (kasus 2026-12-17: sesudah frame kamera
// masuk, Nusa menjawab "I'm just a language model and can't help
// with that." berulang ke semua ucapan, termasuk obrolan Chandra
// dengan orang lain). Kalimat templat ini tidak boleh tampil,
// terdengar, atau masuk histori — sekali masuk histori/sesi, model
// mengulanginya terus. Penolakan spesifik yang jujur (mis. tidak
// bisa mengenali wajah) BUKAN templat ini dan tidak disentuh.
const GENERIC_REFUSAL_TEMPLATES = [
  "i'm just a language model and can't help with that",
  'i am just a language model and cannot help with that',
  "i'm just a language model, so i can't help with that",
  "as a language model, i can't help with that",
  'as a language model, i cannot help with that',
  "i'm a language model and can't help with that",
  "sorry, i'm just a language model and can't help with that",
  "i can't help with that",
  'i cannot help with that',
  "i'm unable to help with that",
  'i am unable to help with that',
  'sebagai model bahasa, saya tidak bisa membantu',
  'saya hanyalah model bahasa dan tidak bisa membantu',
];
function normalizeRefusalText(text) {
  return String(text || '').toLowerCase().replace(/[’‘]/g, "'")
    .replace(/\s+/g, ' ').trim().replace(/[.!…]+$/g, '').trim();
}
function isGenericRefusal(text) {
  const t = normalizeRefusalText(text);
  if (!t) return false;
  // Seluruh balasan = templat, atau templat berulang menempel
  // (screenshot: dua templat dalam satu balon tanpa spasi).
  let rest = t;
  let hits = 0;
  while (rest) {
    const hit = GENERIC_REFUSAL_TEMPLATES.find((tpl) =>
      rest === tpl || rest.startsWith(tpl + '.') || rest.startsWith(tpl + ' ') ||
      rest.startsWith(tpl + "i'm") || rest.startsWith(tpl + 'i am'));
    if (!hit) break;
    hits++;
    rest = rest.slice(hit.length).replace(/^[.!…\s]+/, '').trim();
  }
  return hits > 0 && !rest;
}
function containsGenericRefusal(text) {
  const t = normalizeRefusalText(text);
  return GENERIC_REFUSAL_TEMPLATES.some((tpl) => t.includes(tpl));
}
function stripGenericRefusal(text) {
  let out = String(text || '');
  for (const tpl of GENERIC_REFUSAL_TEMPLATES) {
    const re = new RegExp(tpl.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/'/g, "['’]"), 'gi');
    out = out.replace(re, ' ');
  }
  return out.replace(/\s+([.!?…])/g, '$1').replace(/\s+/g, ' ').trim()
    .replace(/^[.!…\s]+/, '').trim();
}
// Streaming: token/audio ditahan selama teks yang masuk masih bisa
// menjadi templat penolakan (awalan templat), sama seperti [DIAM].
// Begitu menyimpang (jawaban sungguhan), yang ditahan dilepas utuh.
function couldBeGenericRefusal(text) {
  const t = normalizeRefusalText(text);
  if (!t) return true;
  if (isGenericRefusal(text)) return true;
  return GENERIC_REFUSAL_TEMPLATES.some((tpl) => tpl.startsWith(t));
}
function persistableHistory(history) {
  const dropDiam = new Set();
  history.forEach((m, i) => {
    if (m && m.role === 'assistant' && (isDiamMarker(m.content) || isGenericRefusal(m.content))) {
      dropDiam.add(i);
      if (history[i - 1] && history[i - 1].role === 'user') dropDiam.add(i - 1);
    }
  });
  if (dropDiam.size) history = history.filter((_, i) => !dropDiam.has(i));
  // Balasan lama yang salah menulis Gus Fawaat dibersihkan sebelum disimpan
  // (konteks dari pesan tetangga); transkrip Chandra tidak diubah.
  return history.map((m, i) => {
    // Tag koordinat GPS tidak pernah ikut tersimpan ke histori/disk.
    if (m && m.role === 'user' && typeof m.content === 'string' && m.content.includes('[lokasi saya:')) {
      return { ...m, content: m.content.replace(/\s*\[lokasi saya:[^\]]*\]/g, '').trim() };
    }
    if (!m || m.role !== 'assistant' || typeof m.content !== 'string') return m;
    const ctx = [history[i - 1] && history[i - 1].content, history[i + 1] && history[i + 1].content].filter(Boolean).join(' ');
    return { ...m, content: stripGenericRefusal(stripDiamMarkers(correctKnownNames(m.content, ctx))) };
  }).filter(isPersistable).slice(-HISTORY_MAX);
}
// Topik yang tidak lagi disimpan di memori Nusa (permintaan Chandra 2026-12-10):
// game Mie Ayam dan kacamata Bluetooth. Turn yang menyebutnya dibuang saat
// histori dimuat, dan file tersimpan ikut dibersihkan — jadi setelah restart,
// topik itu tidak kembali. Dalam satu sesi Nusa tetap bisa membahasnya kalau
// Chandra bertanya, tapi tidak menyimpannya sebagai memori antar sesi.
const FORGET_TOPICS = [/mie[- ]ayam/i, /kacamata/i, /bluetooth/i, /kuntilanak/i, /pocong/i, /genderuwo/i, /sundel bolong/i, /tuyul/i, /siren head/i, /tengkorak/i];
function mentionsForgottenTopic(m) {
  return m && typeof m.content === 'string' && FORGET_TOPICS.some((re) => re.test(m.content));
}
function loadHistory() {
  try {
    const arr = JSON.parse(fs.readFileSync(HISTORY_FILE, 'utf8'));
    if (!Array.isArray(arr)) return [];
    const clean = arr.filter(isPersistable).filter((m) => !mentionsForgottenTopic(m));
    const dropped = arr.filter(isPersistable).length - clean.length;
    const kept = persistableHistory(clean);
    const corrected = kept.some((m, i) => clean.slice(-HISTORY_MAX)[i] && m.content !== clean.slice(-HISTORY_MAX)[i].content);
    if (dropped > 0 || corrected || kept.length !== clean.slice(-HISTORY_MAX).length) {
      try {
        fs.mkdirSync(path.dirname(HISTORY_FILE), { recursive: true });
        fs.writeFileSync(HISTORY_FILE, JSON.stringify(kept), 'utf8');
        console.log(`Histori Nusa: ${dropped} pesan tentang topik lama dibersihkan.`);
      } catch (_) {}
    }
    return kept;
  } catch (_) { return []; }
}
function saveHistory(history) {
  try {
    fs.mkdirSync(path.dirname(HISTORY_FILE), { recursive: true });
    fs.writeFileSync(HISTORY_FILE, JSON.stringify(persistableHistory(history)), 'utf8');
  } catch (e) { console.error('Gagal menyimpan histori Nusa:', e.message); }
}
const sharedHistory = loadHistory();
let lastKnownLocation = null; // {lat, lon, at, accuracy, label} — memori proses saja, tidak pernah ke disk/histori/log
const LOCATION_EXPIRE_MS = 2 * 60 * 60 * 1000; // titik >2 jam dianggap tidak ada (bukan posisi sekarang)
function validCoords(lat, lon) {
  return typeof lat === 'number' && typeof lon === 'number' &&
    Number.isFinite(lat) && Number.isFinite(lon) &&
    Math.abs(lat) <= 90 && Math.abs(lon) <= 180 && !(lat === 0 && lon === 0);
}
function cleanAccuracy(a) {
  return (typeof a === 'number' && Number.isFinite(a) && a > 0 && a <= 100000)
    ? Math.round(a) : null;
}
function rememberLocation(ws, lat, lon, clientTs, accuracy) {
  const now = Date.now();
  // Titik kiriman ulang dari aplikasi membawa ts aslinya supaya umur
  // titik tetap jujur (catatan basi >30 menit). Ts masa depan / tidak
  // masuk akal diabaikan.
  const at = (typeof clientTs === 'number' && Number.isFinite(clientTs) &&
    clientTs <= now + 5 * 60 * 1000 && clientTs >= now - 7 * 24 * 60 * 60 * 1000)
    ? Math.min(clientTs, now) : now;
  lastKnownLocation = { lat, lon, at, accuracy: cleanAccuracy(accuracy), label: null };
  if (ws) { ws._loc = { lat, lon, accuracy: lastKnownLocation.accuracy }; ws._locAt = at; }
  return lastKnownLocation;
}
function currentLocation(ws) {
  const cand = (ws && ws._loc)
    ? { lat: ws._loc.lat, lon: ws._loc.lon, at: ws._locAt || 0, accuracy: ws._loc.accuracy || null }
    : lastKnownLocation;
  if (!cand) return null;
  // Titik kedaluwarsa (>2 jam) tidak boleh dianggap posisi sekarang —
  // lebih jujur minta ketuk 📍 lagi daripada menjawab dari titik lama.
  if (Date.now() - (cand.at || 0) > LOCATION_EXPIRE_MS) {
    if (lastKnownLocation && cand.lat === lastKnownLocation.lat && cand.lon === lastKnownLocation.lon) {
      lastKnownLocation = null;
    }
    return null;
  }
  return cand;
}
// Nama jalan/daerah dari titik (reverse geocode Nominatim, gratis) supaya
// Chandra bisa memeriksa sendiri titik yang diterima Nusa. Di-cache dan
// di-throttle (kebijakan Nominatim maks. 1 req/detik); gagal = label null,
// ack tetap jalan. Koordinat/label TIDAK pernah ditulis ke log.
let _reverseCache = null; // {lat, lon, label, at}
let _reverseLastCallAt = 0;
async function reverseGeocodeLabel(lat, lon) {
  const now = Date.now();
  if (_reverseCache && now - _reverseCache.at < 10 * 60 * 1000 &&
      Math.abs(_reverseCache.lat - lat) < 0.0015 && Math.abs(_reverseCache.lon - lon) < 0.0015) {
    return _reverseCache.label;
  }
  const waitMs = Math.max(0, 1100 - (now - _reverseLastCallAt));
  if (waitMs) await new Promise((r) => setTimeout(r, waitMs));
  _reverseLastCallAt = Date.now();
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 5000);
    const r = await fetch(`https://nominatim.openstreetmap.org/reverse?format=jsonv2&addressdetails=1&zoom=16&lat=${lat}&lon=${lon}`, {
      signal: ctrl.signal,
      headers: { 'User-Agent': 'Nusa/1.0 (asisten suara; data terbuka)' },
    });
    clearTimeout(t);
    if (!r.ok) return null;
    const j = await r.json();
    const a = (j && j.address) || {};
    const road = a.road || a.pedestrian || a.path || a.footway || '';
    const area = a.city || a.town || a.village || a.suburb || a.county || '';
    let label = [road, area].filter(Boolean).join(', ');
    if (!label && j && j.display_name) label = j.display_name.split(',').slice(0, 2).join(', ').trim();
    label = label.replace(/\s+/g, ' ').trim().slice(0, 90) || null;
    if (label) _reverseCache = { lat, lon, label, at: Date.now() };
    return label;
  } catch (_) { return null; }
}
console.log(`Histori Nusa dimuat: ${sharedHistory.length} pesan tersimpan.`);

// Penghitung sambung ulang (untuk monitor): total koneksi WS browser,
// total putus WS, total sambung ulang sesi Live + kode tutup terakhir.
// Tanpa isi percakapan/koordinat.

// --- Jadwal/pengingat + catatan (persisten /data) ---
const NOTES_SCHEDULE_FILE = envNusa('NOTES_SCHEDULE_FILE') || path.join(path.dirname(HISTORY_FILE), 'notes-schedule.json');
let notesSchedule = { notes: [], schedules: [] };
try { const j = JSON.parse(fs.readFileSync(NOTES_SCHEDULE_FILE, 'utf8')); if (j && Array.isArray(j.notes) && Array.isArray(j.schedules)) notesSchedule = j; } catch (_) {}
let pendingDestructive = null; // {kind, at} menunggu konfirmasi Chandra
function saveNotesSchedule() { try { fs.mkdirSync(path.dirname(NOTES_SCHEDULE_FILE), { recursive: true }); fs.writeFileSync(NOTES_SCHEDULE_FILE, JSON.stringify(notesSchedule), 'utf8'); } catch (e) { console.error('[jadwal] Gagal simpan:', e.message); } }
function nsId() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 8); }
function fmtWIB(ms) { try { return new Intl.DateTimeFormat('id-ID', { timeZone: 'Asia/Jakarta', weekday: 'long', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' }).format(new Date(ms)) + ' WIB'; } catch (_) { return new Date(ms).toISOString(); } }
function parseScheduleTime(v) {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  let t = String(v || '').trim(); if (!t) return null;
  if (/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?$/.test(t)) t = t.replace(' ', 'T') + '+07:00'; // tanpa zona = WIB
  const ms = Date.parse(t); return Number.isFinite(ms) ? ms : null;
}
function publicNotesSchedule() {
  return { notes: notesSchedule.notes.map((n) => ({ id: n.id, text: n.text, at: n.at })),
    schedules: notesSchedule.schedules.slice().sort((a,b)=>a.at-b.at).map((x) => ({ id: x.id, title: x.title, at: x.at, when: fmtWIB(x.at), repeat: x.repeat || null, deliveredAt: x.deliveredAt || null })) };
}
function syncNotesSchedule(ws) { if (ws && ws.readyState === 1) { try { ws.send(JSON.stringify({ type: 'notes_schedule_sync', data: publicNotesSchedule() })); } catch (_) {} } }
function broadcastNotesSchedule() { try { for (const c of wss.clients) syncNotesSchedule(c); } catch (_) {} }
function findByQuery(list, q, key) {
  const needle = String(q || '').toLowerCase().trim(); if (!needle) return null;
  return list.find((x) => x.id === needle) || list.find((x) => String(x[key] || '').toLowerCase().includes(needle)) ||
    list.find((x) => needle.split(/\s+/).filter((w)=>w.length>2).some((w)=>String(x[key]||'').toLowerCase().includes(w))) || null;
}
const CONFIRM_RE = /^(ya|iya|yakin|hapus|setel awal|oke|ok|lanjutkan?)\b/i;
function destructiveGuard(kind, confirmed, ctx, label) {
  if (!confirmed) { pendingDestructive = { kind, at: Date.now() };
    return `BELUM dihapus. Tanyakan ke Chandra persis: "Yakin mau ${label}? Semua akan hilang dan tidak bisa kembali." Lalu berhenti dan tunggu jawabannya di giliran berikutnya; jangan hapus sekarang.`; }
  const userText = String((ctx && ctx.userText) || '');
  if (!pendingDestructive || pendingDestructive.kind !== kind || Date.now() - pendingDestructive.at > 5 * 60 * 1000 || !CONFIRM_RE.test(userText.trim())) {
    pendingDestructive = { kind, at: Date.now() };
    return `BELUM dihapus karena belum ada konfirmasi yakin dari Chandra. Tanyakan: "Yakin mau ${label}? Semua akan hilang dan tidak bisa kembali." Tunggu dia menjawab ya/yakin dulu.`;
  }
  pendingDestructive = null; return null;
}
function executeDestructive(kind) {
  if (kind === 'delete_notes_all') { const n = notesSchedule.notes.length; notesSchedule.notes = []; saveNotesSchedule(); broadcastNotesSchedule(); return `Semua catatan sudah dihapus (${n} catatan). Katakan ke Chandra sudah bersih seperti awal.`; }
  if (kind === 'delete_schedules_all') { const n = notesSchedule.schedules.length; notesSchedule.schedules = []; saveNotesSchedule(); broadcastNotesSchedule(); return `Semua jadwal dan pengingat sudah dihapus (${n} item). Katakan ke Chandra sudah bersih seperti awal.`; }
  const n = notesSchedule.notes.length, m = notesSchedule.schedules.length;
  notesSchedule = { notes: [], schedules: [] }; saveNotesSchedule(); broadcastNotesSchedule();
  return `Catatan dan jadwal sudah disetel awal lagi: ${n} catatan dan ${m} jadwal/pengingat dihapus, sekarang kosong seperti baru. Katakan itu ke Chandra.`;
}
function handlePendingConfirmation(ws, text) {
  if (!pendingDestructive || Date.now() - pendingDestructive.at > 5 * 60 * 1000) return false;
  if (!CONFIRM_RE.test(String(text || '').trim())) return false;
  const kind = pendingDestructive.kind; pendingDestructive = null;
  const result = executeDestructive(kind);
  const say = result.replace(/ Katakan.*$/, '');
  if (ws && ws.readyState === 1) { ws.send(JSON.stringify({ type: 'reply', text: say })); ws.send(JSON.stringify({ type: 'state', state: 'IDLE' })); }
  console.log('[jadwal] Konfirmasi diterima, aksi dijalankan:', kind);
  return true;
}
function deliverReminder(item, late) {
  const text = (late ? 'Pengingat terlewat, Chandra: ' : 'Pengingat, Chandra: ') + item.title + ' (' + fmtWIB(item.at) + ').';
  let spokeViaLive = false;
  try { for (const c of wss.clients) {
    const L = c._live;
    if (!spokeViaLive && L && L.active && L.session && L.setupDone && !L.closedByUser) {
      L.systemTurnUntil = Date.now() + 20000;
      const r = L.session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: '[Info sistem: pengingat jatuh tempo sekarang. Sampaikan ke Chandra dengan suara, singkat dan hangat: "' + text + '"]' }] }] });
      if (r && r.catch) r.catch(() => {}); spokeViaLive = true;
    }
    if (c.readyState === 1) c.send(JSON.stringify({ type: 'reminder_due', item: { id: item.id, title: item.title, at: item.at }, late: Boolean(late), text, speak: !spokeViaLive }));
  } } catch (_) {}
  console.log('[jadwal] Pengingat disampaikan' + (late ? ' (terlewat)' : ''));
  return spokeViaLive;
}
function checkDueReminders(nowMs) {
  const now = nowMs || Date.now(); let changed = false;
  for (const item of notesSchedule.schedules) {
    if (item.at <= now && !item.deliveredAt) {
      const late = now - item.at > 2 * 60 * 1000;
      let anyClient = false; try { anyClient = [...wss.clients].some((c) => c.readyState === 1); } catch (_) {}
      if (!anyClient) continue; // aplikasi tertutup: sampaikan saat tersambung lagi, ditandai terlewat
      deliverReminder(item, late);
      if (item.repeat === 'daily' || item.repeat === 'weekly') {
        const step = item.repeat === 'daily' ? 86400000 : 7 * 86400000;
        while (item.at <= now) item.at += step;
        item.deliveredAt = null;
      } else item.deliveredAt = now;
      changed = true;
    }
  }
  if (changed) { saveNotesSchedule(); broadcastNotesSchedule(); }
}
const reminderTimer = setInterval(() => checkDueReminders(), parseInt(envNusa('REMINDER_CHECK_MS') || '15000', 10) || 15000);
if (reminderTimer.unref) reminderTimer.unref();
async function runNotesScheduleTool(name, a, ctx) {
  const ws = ctx && ctx.ws;
  if (name === 'add_schedule') {
    const title = String(a.title || '').trim().slice(0, 300); const at = parseScheduleTime(a.datetime || a.at);
    if (!title || !at) return 'Jadwal belum ditambah karena judul atau waktunya belum jelas. Katakan terus terang dan sebutkan yang kurang.';
    const repeat = (a.repeat === 'daily' || a.repeat === 'weekly') ? a.repeat : null;
    const item = { id: nsId(), title, at, repeat, deliveredAt: null, createdAt: Date.now() };
    notesSchedule.schedules.push(item); saveNotesSchedule(); broadcastNotesSchedule();
    return `Jadwal/pengingat tersimpan: "${title}" pada ${fmtWIB(at)}${repeat ? ' (berulang ' + (repeat === 'daily' ? 'setiap hari' : 'setiap minggu') + ')' : ''}. Katakan ke Chandra sudah ditambah, sebutkan judul dan waktunya.`;
  }
  if (name === 'list_schedule') {
    const upcoming = notesSchedule.schedules.filter((x) => !x.deliveredAt).sort((x,y)=>x.at-y.at);
    if (!upcoming.length) return 'Tidak ada jadwal/pengingat yang akan datang. Katakan itu ke Chandra.';
    return 'Jadwal/pengingat Chandra (dari alat, bacakan apa adanya):\n' + upcoming.slice(0, 20).map((x,i)=>`${i+1}. ${x.title} — ${fmtWIB(x.at)}${x.repeat ? ' (berulang ' + (x.repeat==='daily'?'setiap hari':'setiap minggu') + ')' : ''}`).join('\n');
  }
  if (name === 'delete_schedule') {
    if (a.all === true) { const g = destructiveGuard('delete_schedules_all', a.confirmed === true, ctx, 'menghapus SEMUA jadwal dan pengingat'); return g || executeDestructive('delete_schedules_all'); }
    const item = findByQuery(notesSchedule.schedules, a.query || a.id, 'title');
    if (!item) return 'Jadwal itu tidak ditemukan, tidak ada yang dihapus. Katakan terus terang ke Chandra.';
    notesSchedule.schedules = notesSchedule.schedules.filter((x)=>x.id!==item.id); saveNotesSchedule(); broadcastNotesSchedule();
    return `Jadwal "${item.title}" (${fmtWIB(item.at)}) sudah dihapus. Katakan ke Chandra.`;
  }
  if (name === 'add_note') {
    const text = String(a.text || '').trim().slice(0, 2000);
    if (!text) return 'Catatan belum ditulis karena isinya kosong. Katakan terus terang ke Chandra.';
    notesSchedule.notes.unshift({ id: nsId(), text, at: Date.now() }); saveNotesSchedule(); broadcastNotesSchedule();
    return `Catatan tersimpan: "${text}". Katakan ke Chandra sudah dicatat, bacakan kembali isinya singkat.`;
  }
  if (name === 'list_notes') {
    const q = String(a.query || '').toLowerCase().trim();
    const list = q ? notesSchedule.notes.filter((n)=>n.text.toLowerCase().includes(q)) : notesSchedule.notes;
    if (!list.length) return q ? 'Tidak ada catatan yang cocok, katakan terus terang ke Chandra.' : 'Belum ada catatan. Katakan itu ke Chandra.';
    return 'Catatan Chandra (dari alat, bacakan apa adanya):\n' + list.slice(0,20).map((n,i)=>`${i+1}. ${n.text}`).join('\n');
  }
  if (name === 'delete_note') {
    if (a.all === true) { const g = destructiveGuard('delete_notes_all', a.confirmed === true, ctx, 'menghapus SEMUA catatan'); return g || executeDestructive('delete_notes_all'); }
    const item = findByQuery(notesSchedule.notes, a.query || a.id, 'text');
    if (!item) return 'Catatan itu tidak ditemukan, tidak ada yang dihapus. Katakan terus terang ke Chandra.';
    notesSchedule.notes = notesSchedule.notes.filter((x)=>x.id!==item.id); saveNotesSchedule(); broadcastNotesSchedule();
    return `Catatan "${item.text}" sudah dihapus. Katakan ke Chandra.`;
  }
  if (name === 'reset_notes_schedule') {
    const g = destructiveGuard('reset_all', a.confirmed === true, ctx, 'menyetel awal lagi catatan DAN jadwal');
    return g || executeDestructive('reset_all');
  }
  return null;
}

const reconnectStats = { wsConnections: 0, wsDrops: 0, liveReconnects: 0, liveRollovers: 0, lastLiveCloseCode: null, lastWsCloseCode: null, lastWsPlatform: null, lastWsCloseCause: null };
const app = express();
// Dashboard di workers.dev memanggil /health dari origin lain — izinkan CORS.
app.use((req, res, next) => { res.set('Access-Control-Allow-Origin', '*'); if (req.method === 'OPTIONS') return res.sendStatus(204); next(); });
app.get('/health', (req, res) => {
  res.json({
    ok: true,
    voice: 'Nusa (Gemini TTS ' + GEMINI_TTS_VOICE + ')',
    ttsModel: GEMINI_TTS_MODELS[0],
    geminiConfigured: Boolean(GEMINI_API_KEY),
    geminiModel: GEMINI_MODEL,
    groqConfigured: Boolean(GROQ_API_KEY),
    piperConfigured: Boolean(PIPER_BIN && PIPER_MODEL && fs.existsSync(PIPER_BIN) && fs.existsSync(PIPER_MODEL)),
    model: activeChatModel,
    search: true,
    live: Boolean(GEMINI_API_KEY) && Boolean(loadLiveSDK()),
    liveModel: GEMINI_LIVE_MODEL,
    liveVoice: GEMINI_LIVE_VOICE,
    maps: true,
    mapsGoogle: false, // data tempat sekarang murni data terbuka OSM
    mapsOpenData: true,
    mapsSource: 'OpenStreetMap (Overpass/Photon/Nominatim/OSRM)',
    openDataSearch: true,
    reconnects: { ...reconnectStats }, notes: notesSchedule.notes.length, schedules: notesSchedule.schedules.filter((x)=>!x.deliveredAt).length, musicDirect: true,
  });
});

const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: '/voice' });

async function groqTranscribe(audioBuffer, mime) {
  // Pakai FormData + Blob bawaan Node: fetch bawaan (undici) TIDAK mengenali
  // objek dari paket 'form-data' dan mengubahnya jadi teks "[object FormData]"
  // (17 byte) sehingga Groq menolak dengan 400 multipart: NextPart: EOF —
  // inilah kenapa suara selalu gagal sementara mode teks jalan.
  // response_format 'verbose_json' supaya tiap segmen membawa no_speech_prob
  // dan avg_logprob: Whisper sering "menebak" kata (mis. "terima kasih"/
  // "oke") dari bunyi yang bukan ucapan — batuk, bunyi pintu, benturan
  // barang dari luar, TV. no_speech_prob saja TIDAK cukup: benturan keras
  // bisa membuat satu segmen tampak seperti ucapan, dan bunyi singkat bisa
  // tidak menghasilkan segmen sama sekali. Jadi tolak kalau: tidak ada
  // segmen ucapan, ATAU semua segmen yakin bukan ucapan, ATAU rata-rata
  // segmen yakin bukan ucapan, ATAU Whisper sendiri tidak yakin dengan
  // kata-katanya (avg_logprob rata-rata di bawah -1.0 = tebakan).
  // Kalau ditolak, kembalikan '' supaya pemanggil menjawab seperti
  // transkrip kosong, bukan menjawab tebakan itu.
  const form = new FormData();
  form.append('file', new Blob([audioBuffer], { type: mime || 'audio/webm' }), 'audio.webm');
  form.append('model', 'whisper-large-v3');
  form.append('language', 'id');
  // Prompt konteks Whisper: bias ejaan nama dikenal, bukan tebakan isi.
  form.append('prompt', 'Percakapan santai bahasa Indonesia dan Jawa Timur dengan Nusa, termasuk slang dan musik lokal seperti sound horeg. Nama dan istilah: ' + transcriptVocabulary(45).join(', ') + '.');
  form.append('response_format', 'verbose_json');
  const r = await fetch('https://api.groq.com/openai/v1/audio/transcriptions', {
    method: 'POST',
    headers: { Authorization: `Bearer ${GROQ_API_KEY}` },
    body: form,
  });
  if (!r.ok) throw new Error(`Groq STT gagal: ${r.status} ${await r.text()}`);
  const j = await r.json();
  const text = (j.text || '').trim();
  const segs = Array.isArray(j.segments) ? j.segments : [];
  if (text) {
    if (segs.length === 0) {
      console.log(`[stt] Ditolak: tanpa segmen ucapan, text="${text.slice(0, 40)}"`);
      return '';
    }
    const probs = segs.map((s) => (typeof s.no_speech_prob === 'number' ? s.no_speech_prob : 0.5));
    const logprobs = segs.map((s) => (typeof s.avg_logprob === 'number' ? s.avg_logprob : 0));
    const meanProb = probs.reduce((a, b) => a + b, 0) / probs.length;
    const meanLogprob = logprobs.reduce((a, b) => a + b, 0) / logprobs.length;
    console.log(`[stt] no_speech_prob min=${Math.min(...probs).toFixed(2)} maks=${Math.max(...probs).toFixed(2)} rata=${meanProb.toFixed(2)} avg_logprob rata=${meanLogprob.toFixed(2)} text="${text.slice(0, 40)}"`);
    if (probs.every((p) => p > 0.6) || meanProb > 0.5 || meanLogprob < -1.0) {
      console.log('[stt] Ditolak: bunyi bukan ucapan (batuk/benturan/sunyi), tidak dijawab.');
      return '';
    }
  }
  return text;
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
    messages: [{ role: 'system', content: systemPromptNow() }, ...history],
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

// --- Pencarian web gratis untuk Nusa ---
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
const NUSA_TOOLS = [{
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
}, {
  type: 'function',
  function: {
    name: 'open_data_search',
    description: 'Cari dan baca data terbuka (open data/open source) di internet atas perintah Chandra dengan kata-kata apa pun ("cari...", "cek...", "baca data...", "carikan informasi..."): pengetahuan/entitas dari Wikipedia & Wikidata, buku dari Open Library, penelitian/jurnal ilmiah dari OpenAlex & Crossref, kode/proyek open source dari GitHub, dan dataset terbuka dari katalog CKAN. Pakai ini bila Chandra memerintahkan mencari/mengecek/membaca data atau informasi umum, buku, jurnal, proyek GitHub, atau dataset. Untuk berita terkini pakai web_search; untuk tempat terdekat pakai maps_place. Jawab dari hasil alat ini dan sebutkan sumbernya; kalau tidak ditemukan, katakan terus terang.',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Topik/kata kunci yang dicari, contoh: "sejarah Jember", "buku Laskar Pelangi", "jurnal kecerdasan buatan", "proyek github kacamata pintar", "dataset cuaca Indonesia".' },
        kind: { type: 'string', enum: ['auto', 'knowledge', 'book', 'research', 'code', 'dataset'], description: 'Jenis data bila jelas: knowledge=pengetahuan, book=buku, research=jurnal/penelitian, code=kode/proyek GitHub, dataset=dataset terbuka. Kosongkan/auto bila tidak jelas.' },
      },
      required: ['query'],
    },
  },
}, {
  type: 'function',
  function: {
    name: 'maps_place',
    description: 'Cari tempat dari data terbuka OpenStreetMap: (1) tempat bernama tertentu (nama, alamat, jam buka, telepon, website, koordinat), dan (2) kategori tempat terdekat apa pun — dokter, dokter gigi, klinik, rumah sakit, puskesmas, apotek, warung/restoran/kafe, SPBU, ATM/bank, masjid/tempat ibadah, sekolah/kampus, toko/supermarket/pasar, hotel/penginapan, bengkel, kantor polisi, terminal/stasiun, wisata/taman, salon, laundry, dan kategori umum lain — diurutkan dari yang terdekat beserta jaraknya. Server otomatis memakai lokasi GPS terakhir HP Chandra untuk pencarian terdekat. Pakai ini untuk semua perintah/pertanyaan tempat: "cari dokter", "klinik dekat sini", "apotek paling dekat", di mana, alamatnya, jam buka, telepon, atau tempat terdekat.',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Nama tempat ("Pasar Tanjung", "RSUD dr. Soebandi") ATAU kategori tempat ("dokter", "apotek terdekat", "SPBU", "warung makan dekat sini").' },
        location: { type: 'string', description: 'Kota/daerah bila Chandra menyebutkannya, contoh: "Jember, Jawa Timur", atau koordinat "lat, lon" bila disebutkan. Kosongkan kalau tidak disebutkan — server memakai GPS terakhir.' },
        category: { type: 'string', description: 'Kategori tempat bila jelas, contoh: "dokter", "klinik", "apotek", "spbu". Boleh dikosongkan.' },
        lat: { type: 'number', description: 'Lintang titik pencarian hanya bila Chandra menyebutkan koordinat. Biasanya kosongkan.' },
        lon: { type: 'number', description: 'Bujur titik pencarian hanya bila Chandra menyebutkan koordinat. Biasanya kosongkan.' },
      },
      required: ['query'],
    },
  },
}, {
  type: 'function',
  function: {
    name: 'maps_route',
    description: 'Petunjuk arah berkendara antara dua tempat: jarak, perkiraan waktu tempuh, dan langkah belokan demi belokan (belok kiri/kanan, nama jalan, jarak tiap ruas). Pakai ini untuk pertanyaan "bagaimana cara ke", "berapa jauh" atau "berapa lama" dari satu tempat ke tempat lain.',
    parameters: {
      type: 'object',
      properties: {
        from: { type: 'string', description: 'Tempat berangkat: nama tempat (contoh: "Alun-Alun Jember"), atau koordinat GPS "lat, lon" kalau pengguna bertanya dari lokasinya saat ini.' },
        to: { type: 'string', description: 'Tempat tujuan, contoh: "Pantai Papuma".' },
      },
      required: ['from', 'to'],
    },
  },
}, {
  type: 'function',
  function: {
    name: 'current_location',
    description: 'Baca titik lokasi GPS Chandra yang terakhir diterima server dari tombol 📍 di aplikasi: nama jalan/daerah, akurasi meter, dan umur titiknya. WAJIB pakai ini bila Chandra menanyakan lokasinya sendiri dengan kata-kata apa pun: "saya di mana", "cek titik lokasi", "lokasi saya sekarang", "titik saya akurat tidak", "sudah masuk belum titik lokasiku". Jangan pernah mengaku data lokasi belum masuk tanpa memanggil alat ini. Bukan untuk mencari tempat terdekat (itu maps_place) atau rute (itu maps_route).',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'open_camera',
    description: 'Buka panel kamera di HP Chandra. Panggil HANYA bila Chandra jelas memintamu membuka/menyalakan kamera sekarang, dengan kata-kata apa pun, misalnya "buka kamera" atau "tolong bukakan kameranya dong". Jangan panggil bila dia hanya membicarakan, menanyakan, atau menyebut kamera. Kalau dia memintamu melihat lalu menjelaskan apa yang terlihat, pakai look_and_answer; kalau dia memintamu mulai mengawasi lewat kamera, pakai start_live_view.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'close_camera',
    description: 'Tutup panel kamera di HP Chandra dan hentikan mode lihat. Panggil HANYA bila Chandra jelas memintamu menutup/mematikan kamera sekarang, dengan kata-kata apa pun, misalnya "tutup kamera" atau "matikan kameranya". Jangan panggil bila dia hanya membicarakan kamera.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'start_live_view',
    description: 'Mulai mode lihat: buka kamera dan terima frame berkala supaya kamu bisa melihat saat ditanya. Panggil HANYA bila Chandra jelas memintamu mulai melihat/mengawasi lewat kamera sekarang, misalnya "lihat ini" atau "awasi lewat kamera ya", tanpa langsung menanyakan apa yang terlihat. Kalau dia langsung bertanya apa yang terlihat, pakai look_and_answer. Jangan panggil bila dia hanya membicarakan penglihatan atau kamera.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'stop_live_view',
    description: 'Berhenti mode lihat lewat kamera. Panggil HANYA bila Chandra jelas memintamu berhenti melihat/mengawasi sekarang, dengan kata-kata apa pun, misalnya "berhenti lihat" atau "sudah, tidak usah lihat lagi". Jangan panggil bila dia hanya membicarakan penglihatan.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'start_motion_detect',
    description: 'Aktifkan deteksi gerakan/orang/kendaraan/hewan lewat kamera dan kabari Chandra bila ada yang bergerak/lewat. Panggil HANYA bila Chandra jelas memintamu mengaktifkan deteksi/awasi/pantau gerakan sekarang dengan kata-kata apa pun, misalnya "deteksi gerakan aktif", "awasi gerakan ya", atau "kabari kalau ada orang lewat". Kamera terbuka saja TANPA perintah ini tidak boleh mendeteksi/mengabari. Jangan panggil bila dia hanya membicarakan/bertanya tentang deteksi. Deteksi ini hanya kategori orang/kendaraan/hewan/gerakan — tidak pernah mengenali wajah/identitas.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'stop_motion_detect',
    description: 'Matikan deteksi gerakan/orang/kendaraan/hewan. Panggil HANYA bila Chandra jelas memintamu berhenti/mematikan deteksi atau pengawasan gerakan sekarang dengan kata-kata apa pun, misalnya "berhenti deteksi" atau "matikan deteksinya". Jangan panggil bila dia hanya membicarakan deteksi.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'look_and_answer',
    description: 'Lihat lewat kamera HP Chandra lalu jelaskan apa yang terlihat. Panggil HANYA bila Chandra memintamu melihat sesuatu di sekitarnya dan memberitahu apa itu, dengan kata-kata apa pun, misalnya "kamu lihat itu apa", "ini apa", "coba lihat ini apa", atau "tolong lihatkan benda di depanku". Server akan membuka kamera bila perlu dan menyediakan gambar terbaru untukmu; setelah hasil alat ini, kenali objeknya dari gambar; bila yang terlihat foto/gambar berpigura/poster, baca teks/nama/tanda di gambar dan cari info nyata dari teks/konteks itu dengan web_search, sebutkan sumbernya; jangan pernah mengenali/mencocokkan wajah orang atau menebak identitasnya; bila Chandra meminta membaca teks/soal dan menjawab, bacakan dulu teksnya persis lalu jawab tiap soal satu per satu (bukan mendeskripsikan halaman), dan isi parameter question dengan permintaan persisnya. Lalu jelaskan. Jangan panggil bila dia hanya membicarakan kamera/penglihatan atau bertanya tentang foto yang sudah dilampirkan.',
    parameters: {
      type: 'object',
      properties: { question: { type: 'string', description: 'Pertanyaan Chandra tentang yang harus dilihat, persis atau ringkasannya. Boleh dikosongkan.' } },
    },
  },
}, {
  type: 'function',
  function: {
    name: 'take_photo',
    description: 'Ambil foto memakai kamera HP Chandra. Panggil HANYA bila Chandra jelas memintamu memotret/mengambil foto sekarang, dengan kata-kata apa pun, misalnya "foto saya" atau "coba fotoin aku". Jangan panggil bila dia hanya membicarakan atau menanyakan foto.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'record_video',
    description: 'Mulai merekam video memakai kamera HP Chandra. Panggil HANYA bila Chandra jelas memintamu merekam video sekarang, dengan kata-kata apa pun, misalnya "rekam video" atau "tolong videokan ini". Jangan panggil bila dia hanya membicarakan video.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'stop_record_video',
    description: 'Berhenti merekam video di HP Chandra. Panggil HANYA bila Chandra jelas memintamu menghentikan rekaman video sekarang, dengan kata-kata apa pun, misalnya "berhenti rekam" atau "stop videonya". Jangan panggil untuk rekaman suara; untuk itu pakai stop_record_audio.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'record_audio',
    description: 'Mulai merekam suara/memo suara di HP Chandra. Panggil HANYA bila Chandra jelas memintamu merekam suaranya sekarang, dengan kata-kata apa pun, misalnya "rekam suara", "rekam suaraku ya", atau "tolong rekamkan suaraku". Jangan panggil bila dia hanya membicarakan suara atau rekaman.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'stop_record_audio',
    description: 'Berhenti merekam suara/memo suara di HP Chandra. Panggil HANYA bila Chandra jelas memintamu menghentikan rekaman suara sekarang, dengan kata-kata apa pun, misalnya "berhenti rekam suara" atau "stop memo suaranya". Jangan panggil untuk rekaman video; untuk itu pakai stop_record_video.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'play_music',
    description: 'Putar musik LANGSUNG di dalam aplikasi Nusa dari YouTube: server mencari lagu/artis/genre yang diminta di YouTube lalu memutarnya di aplikasi, Chandra tidak perlu mengetuk hasil pencarian. Panggil HANYA bila Chandra jelas memintamu memutar/menyalakan musik atau lagu sekarang, dengan kata-kata apa pun, misalnya "putarkan lagu dangdut koplo", "cari lagu Rhoma Irama, ganti lagu dangdut koplo selagi lagu lain berputar", atau "nyalakan musik jazz". Isi openExternal=true HANYA bila dia eksplisit bilang buka di YouTube/Spotify. Jangan panggil bila dia hanya membicarakan musik/lagu, mengeluh/bertanya tentang musik (mis. "ganti musiknya sendiri?", "kenapa musiknya jalan sendiri?"), mengucap fragment generik tanpa judul ("Putar lagu."), atau hanya bilang "boleh" — itu obrolan biasa, jawab saja, jangan putar/ganti apa pun. Jangan panggil bila dia memintamu berhenti/jeda (itu control_music).',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Judul lagu, artis, genre, atau kata kunci musik yang diminta. Wajib terisi.' },
        platform: { type: 'string', enum: ['youtube', 'spotify'], description: 'Platform musik. Kosongkan atau youtube bila tidak disebutkan; spotify hanya bila eksplisit diminta.' },
        openExternal: { type: 'boolean', description: 'true hanya bila Chandra eksplisit bilang buka di YouTube/Spotify (cara lama, tombol pencarian). Selain itu false/kosongkan: putar langsung di aplikasi.' },
      },
      required: ['query'],
    },
  },
}, {
  type: 'function',
  function: {
    name: 'control_music',
    description: 'Kontrol musik yang sedang diputar di aplikasi Nusa: jeda (pause), lanjut (resume), berhenti (stop), atau lagu berikutnya (next). Panggil bila Chandra memintanya dengan kata-kata apa pun, misalnya "jeda musiknya", "lanjutkan lagunya", "berhenti musik", "ganti lagu berikutnya". Jangan panggil next/resume untuk keluhan/pertanyaan/fragment ("ganti musiknya sendiri?", "boleh") — itu bukan perintah ganti/lanjut. Ini BUKAN perintah berhenti ngobrol/tidur.',
    parameters: { type: 'object', properties: { action: { type: 'string', enum: ['pause', 'resume', 'stop', 'next'] } }, required: ['action'] },
  },
}, {
  type: 'function',
  function: {
    name: 'set_volume',
    description: 'Atur volume suara Nusa + musik di aplikasi (slider 0-150%, tersimpan). Panggil HANYA bila Chandra jelas memintamu mengecilkan/membesarkan/mengatur volume atau suaramu sekarang, dengan kata-kata apa pun, misalnya "kecilkan volume", "besarkan suaramu", "pelankan dong", "keraskan suaranya", "volume turun", "volume naik", "volume 50 persen", "set volume ke 80", "volume maksimal", "volume normal", "volume nol". action down = turun 20%, up = naik 20%, set = ke percent persis (maksimal/penuh/paling keras = 150, normal/biasa = 100, nol = 0). Jangan panggil bila dia hanya membicarakan suara/volume, misalnya "suara kamu bagus" atau "volume hujan deras".',
    parameters: { type: 'object', properties: {
      action: { type: 'string', enum: ['down', 'up', 'set'] },
      percent: { type: 'number', description: 'Persen tujuan 0-150, hanya untuk action set.' },
    }, required: ['action'] },
  },
}, {
  type: 'function',
  function: {
    name: 'add_schedule',
    description: 'Tambah jadwal/pengingat untuk Chandra. Panggil bila dia memintamu mengingatkan/menjadwalkan sesuatu dengan kata-kata apa pun, misalnya "ingatkan saya besok jam 7 servis motor" atau "tambah jadwal Jumat jam 9 rapat". Hitung datetime ISO dalam WIB dari hari ini (mis. 2026-12-17T07:00:00+07:00). repeat hanya bila dia bilang setiap hari/minggu.',
    parameters: { type: 'object', properties: {
      title: { type: 'string', description: 'Isi jadwal/pengingat.' },
      datetime: { type: 'string', description: 'Tanggal-jam ISO dengan zona +07:00 (WIB).' },
      repeat: { type: 'string', enum: ['daily', 'weekly'], description: 'Hanya bila berulang.' },
    }, required: ['title', 'datetime'] },
  },
}, {
  type: 'function',
  function: {
    name: 'list_schedule',
    description: 'Bacakan jadwal/pengingat Chandra yang akan datang. Panggil bila dia menanyakan jadwal/pengingatnya dengan kata-kata apa pun, misalnya "jadwal saya hari ini apa" atau "pengingat saya apa saja". Jawab hanya dari hasil alat.',
    parameters: { type: 'object', properties: {} },
  },
}, {
  type: 'function',
  function: {
    name: 'delete_schedule',
    description: 'Hapus jadwal/pengingat: satu item dengan query kata kunci judulnya, atau SEMUA dengan all=true. Untuk all=true WAJIB dua langkah: panggil dulu tanpa confirmed, tanyakan yakin, lalu panggil lagi confirmed=true HANYA setelah Chandra menjawab ya/yakin di giliran berikutnya.',
    parameters: { type: 'object', properties: {
      query: { type: 'string', description: 'Kata kunci judul jadwal yang dihapus (untuk satu item).' },
      all: { type: 'boolean', description: 'true untuk hapus semua jadwal/pengingat.' },
      confirmed: { type: 'boolean', description: 'true hanya setelah Chandra mengonfirmasi yakin.' },
    } },
  },
}, {
  type: 'function',
  function: {
    name: 'add_note',
    description: 'Tulis/simpan catatan untuk Chandra. Panggil bila dia memintamu mencatat/menulis sesuatu dengan kata-kata apa pun, misalnya "catat: beli oli motor" atau "tulis catatan nomor bengkel...".',
    parameters: { type: 'object', properties: { text: { type: 'string', description: 'Isi catatan persis seperti yang diminta.' } }, required: ['text'] },
  },
}, {
  type: 'function',
  function: {
    name: 'list_notes',
    description: 'Bacakan/cari catatan Chandra. Panggil bila dia meminta dibacakan catatannya atau mencari catatan tentang sesuatu, dengan kata-kata apa pun. Isi query bila mencari topik tertentu. Jawab hanya dari hasil alat.',
    parameters: { type: 'object', properties: { query: { type: 'string', description: 'Kata kunci pencarian catatan, boleh kosong.' } } },
  },
}, {
  type: 'function',
  function: {
    name: 'delete_note',
    description: 'Hapus catatan: satu item dengan query kata kunci isinya, atau SEMUA dengan all=true. Untuk all=true WAJIB dua langkah: panggil dulu tanpa confirmed, tanyakan yakin, lalu panggil lagi confirmed=true HANYA setelah Chandra menjawab ya/yakin di giliran berikutnya.',
    parameters: { type: 'object', properties: {
      query: { type: 'string', description: 'Kata kunci isi catatan yang dihapus (untuk satu item).' },
      all: { type: 'boolean', description: 'true untuk hapus semua catatan.' },
      confirmed: { type: 'boolean', description: 'true hanya setelah Chandra mengonfirmasi yakin.' },
    } },
  },
}, {
  type: 'function',
  function: {
    name: 'reset_notes_schedule',
    description: 'Setel awal lagi: kosongkan SEMUA catatan DAN jadwal/pengingat seperti baru. WAJIB dua langkah: panggil dulu tanpa confirmed, tanyakan yakin, lalu panggil lagi confirmed=true HANYA setelah Chandra menjawab ya/yakin di giliran berikutnya.',
    parameters: { type: 'object', properties: { confirmed: { type: 'boolean', description: 'true hanya setelah Chandra mengonfirmasi yakin.' } } },
  },
}];

function _cleanSnippet(s) {
  return String(s || '').replace(/<[^>]+>/g, '').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&nbsp;/g, ' ').replace(/\s+/g, ' ').trim();
}

// Kode cuaca WMO -> Bahasa Indonesia.
const WMO_CUACA = { 0: 'cerah', 1: 'cerah berawan', 2: 'berawan sebagian', 3: 'mendung', 45: 'berkabut', 48: 'berkabut tebal', 51: 'gerimis ringan', 53: 'gerimis', 55: 'gerimis lebat', 56: 'gerimis dingin ringan', 57: 'gerimis dingin lebat', 61: 'hujan ringan', 63: 'hujan sedang', 65: 'hujan lebat', 66: 'hujan dingin ringan', 67: 'hujan dingin lebat', 71: 'salju ringan', 73: 'salju sedang', 75: 'salju lebat', 77: 'butiran salju', 80: 'hujan deras singkat', 81: 'hujan deras', 82: 'hujan sangat deras', 85: 'salju singkat', 86: 'salju deras', 95: 'badai petir', 96: 'badai petir disertai hujan es ringan', 99: 'badai petir disertai hujan es lebat' };

// Cuaca terkini via Open-Meteo (gratis, tanpa key). Hanya untuk pertanyaan
// cuaca; kembalikan null kalau bukan pertanyaan cuaca atau gagal, supaya
// webSearch lanjut ke Tavily/dll. Nama tempat diambil dari pertanyaan
// (kata-kata cuaca dibuang); kalau tidak ada nama tempat, pakai Jember.
async function weatherSearch(query) {
  if (!/cuaca|weather|prakiraan|hujan|gerimis|berawan|mendung|cerah|suhu/i.test(query)) return null;
  try {
    const place = query.replace(/\b(cuaca|weather|prakiraan|hujan|gerimis|berawan|mendung|cerah|suhu|udara|hari ini|besok|saat ini|sekarang|nanti|gimana|bagaimana|tolong|dong|di|kota|kabupaten)\b/gi, ' ').replace(/[?.,]/g, ' ').replace(/\s+/g, ' ').trim() || 'Jember';
    const g = await geocodePlace(place);
    if (!g || !g.lat || !g.lon) return null;
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${g.lat}&longitude=${g.lon}&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max&timezone=Asia%2FJakarta&forecast_days=2`;
    // Open-Meteo membatasi per IP — kalau kena 429/5xx, coba sekali lagi
    // setelah jeda 2 detik sebelum menyerah ke Tavily.
    let r = null;
    for (let attempt = 0; attempt < 2; attempt++) {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 10000);
      try {
        r = await fetch(url, { signal: ctrl.signal });
        clearTimeout(t);
        if (r.ok || (r.status !== 429 && r.status < 500)) break;
        await new Promise((res) => setTimeout(res, 2000));
      } catch (e) {
        clearTimeout(t);
        if (attempt === 1) throw e;
        await new Promise((res) => setTimeout(res, 2000));
      }
    }
    if (!r || !r.ok) return null;
    const j = await r.json();
    const c = j.current || {};
    const d = j.daily || {};
    const kondisi = WMO_CUACA[c.weather_code] || 'cuaca tidak diketahui';
    const jam = String(c.time || '').slice(11, 16);
    const lines = [`Cuaca di ${g.name} saat ini (${jam} WIB): ${kondisi}, suhu ${c.temperature_2m}°C (terasa ${c.apparent_temperature}°C), kelembapan ${c.relative_humidity_2m}%, angin ${c.wind_speed_10m} km/jam.`];
    const hari = ['Hari ini', 'Besok'];
    for (let i = 0; i < Math.min(2, (d.time || []).length); i++) {
      lines.push(`${hari[i]} (${d.time[i]}): ${WMO_CUACA[d.weather_code?.[i]] || ''}, suhu ${d.temperature_2m_min?.[i]}–${d.temperature_2m_max?.[i]}°C, kemungkinan hujan ${d.precipitation_probability_max?.[i] ?? '-'}%.`);
    }
    console.log('Cuaca Open-Meteo:', g.name);
    return lines.join('\n');
  } catch (e) { console.error('Cuaca gagal:', e.message); return null; }
}

// Apakah pertanyaan ini berita/peristiwa terkini? Hanya untuk pola ini
// pencarian memakai Tavily topic 'news' + time_range; pertanyaan lain
// (cek akun medsos, fakta umum, 'apa itu X') tetap memakai pencarian umum
// supaya tidak terjebak di sumber berita saja.
const NEWS_RE = /berita|news|terkini|terbaru|terpilih|menang|kalah|pemilu|pilpres|wapres|presiden|menteri|kabinet|gempa|banjir|kecelakaan|skor|juara|piala|liga|sidang|mpr|dpr|putusan|vonis|demo|unjuk rasa|hari ini|kemarin|baru saja/i;

// Satu panggilan Tavily; mengembalikan hasil ternormalisasi
// [{title, content, url, date}] terurut dari yang terbaru (yang tanpa
// tanggal ditaruh paling akhir), atau null kalau gagal. 'date' diambil
// dari published_date Tavily (format YYYY-MM-DD).
async function tavilySearch(q, opts) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), 12000);
  try {
    const r = await fetch('https://api.tavily.com/search', {
      method: 'POST',
      signal: ctrl.signal,
      headers: { Authorization: 'Bearer ' + process.env.TAVILY_API_KEY, 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q, max_results: 5, ...(opts || {}) }),
    });
    clearTimeout(t);
    if (!r.ok) { console.error('Tavily gagal:', r.status, JSON.stringify(opts || {})); return null; }
    const j = await r.json();
    const hits = (j.results || []).map((x) => ({ title: x.title || '', content: _cleanSnippet(x.content), url: x.url || '', date: String(x.published_date || '').slice(0, 10) })).filter((h) => h.title && h.content);
    hits.sort((a, b) => (b.date || '').localeCompare(a.date || ''));
    return hits;
  } catch (e) { clearTimeout(t); console.error('Tavily gagal:', e.message, JSON.stringify(opts || {})); return null; }
}

async function webSearch(query) {
  const q = (query || '').trim().slice(0, 200);
  if (!q) return 'Tidak ada kata kunci pencarian.';
  // 0a) Cuaca terkini (Open-Meteo, tanpa key) — sebelum Tavily, karena
  // cuaca butuh data saat ini, bukan halaman web. Gagal = null, lanjut ke Tavily.
  const cuaca = await weatherSearch(q);
  if (cuaca) return cuaca;
  // 0) Tavily Search API (gratis 1.000 kredit/bulan, isi ulang tiap bulan,
  //    tanpa kartu; kunci di env TAVILY_API_KEY)
  if (process.env.TAVILY_API_KEY) {
    let hits = null;
    let via = 'umum';
    if (NEWS_RE.test(q)) {
      // Berita/peristiwa terkini: cari di sumber BERITA dari HARI INI dulu
      // (topic 'news' + time_range 'day'); kalau kosong, ulangi seminggu
      // terakhir; kalau masih kosong, jatuh ke pencarian umum di bawah.
      // Tanpa ini, pencarian umum mengembalikan artikel lama ('sidang
      // dijadwalkan 11 Des, dua kandidat') sehingga Nusa menjawab basi
      // 'belum ada wapres terpilih' padahal MPR sudah menetapkan Amran
      // pada 11 Des 2026 (kasus 2026-12-11).
      hits = await tavilySearch(q, { topic: 'news', time_range: 'day', search_depth: 'advanced' });
      via = 'berita-hari-ini';
      if (!hits || !hits.length) {
        hits = await tavilySearch(q, { topic: 'news', time_range: 'week', search_depth: 'advanced' });
        via = 'berita-seminggu';
      }
    }
    if (!hits || !hits.length) {
      hits = await tavilySearch(q, { search_depth: 'basic' });
      via = 'umum';
    }
    if (hits && hits.length) {
      // Sertakan tanggal tiap artikel ([YYYY-MM-DD]) dan urutkan dari yang
      // terbaru, supaya model bisa membedakan artikel lama vs baru.
      const lines = hits.map((h) => `- [${h.date || 'tanpa tanggal'}] ${h.title}: ${h.content} (${h.url})`);
      console.log('Pencarian Tavily (' + via + '):', q, '-', hits.length, 'hasil | teratas:', hits.slice(0, 3).map((h) => `[${h.date || '?'}] ${h.title}`).join(' ; '));
      return 'Hasil pencarian web untuk "' + q + '":\n' + lines.join('\n');
    }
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
      headers: { 'User-Agent': 'Nusa/1.0' },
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

// --- Data terbuka umum untuk Nusa (open data / open source) ---
// Perintah Chandra (2026-12-12): "Pokoknya asisten bisa baca semua data open
// source di internet dia mencari sendiri ketika diperintahkan." Alat
// open_data_search merutekan perintah cari/cek/baca data ke sumber terbuka
// gratis tanpa kartu: Wikipedia/Wikidata (pengetahuan), Open Library
// (buku), OpenAlex/Crossref (jurnal ilmiah), GitHub API publik (kode/proyek
// open source, tanpa token, hormati rate limit), katalog CKAN (dataset
// terbuka). Tempat/rute tetap OSM (di bawah), cuaca Open-Meteo, berita
// terkini tetap web_search (Tavily) supaya kebaruan berita tidak regresi.
// Semua hasil berlabel sumber + URL; tidak ditemukan = jujur, tidak
// mengarang. Tanpa login/paywall bypass, tanpa data pribadi.
async function _fetchJson(url, opts, timeoutMs) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs || 10000);
  try {
    const r = await fetch(url, { ...(opts || {}), signal: ctrl.signal, headers: { 'User-Agent': 'Nusa/1.0 (asisten suara; data terbuka)', ...((opts && opts.headers) || {}) } });
    if (!r.ok) { console.error('Fetch JSON gagal:', r.status, String(url).slice(0, 120)); return null; }
    return await r.json();
  } catch (e) { console.error('Fetch JSON gagal:', e.message, String(url).slice(0, 120)); return null; }
  finally { clearTimeout(t); }
}
function _clip(s, n) { const t = String(s || '').replace(/\s+/g, ' ').trim(); return t.length > n ? t.slice(0, n - 1) + '…' : t; }

async function openDataKnowledge(q) {
  const lines = [];
  // Wikipedia Bahasa Indonesia: cari + ringkasan pembuka artikel teratas.
  const wiki = await _fetchJson('https://id.wikipedia.org/w/api.php?action=query&generator=search&gsrsearch=' + encodeURIComponent(q) + '&gsrlimit=3&prop=extracts|info&exintro=1&explaintext=1&exchars=600&inprop=url&format=json');
  const pages = wiki && wiki.query && wiki.query.pages ? Object.values(wiki.query.pages).sort((a, b) => (a.index || 99) - (b.index || 99)) : [];
  for (const p of pages.slice(0, 3)) {
    if (!p.title) continue;
    lines.push(`- [Wikipedia] ${p.title}: ${_clip(p.extract || '', 400)} (${p.fullurl || 'https://id.wikipedia.org/wiki/' + encodeURIComponent(p.title.replace(/ /g, '_'))})`);
  }
  // Wikidata: entitas + deskripsi singkat (data terstruktur terbuka).
  const wd = await _fetchJson('https://www.wikidata.org/w/api.php?action=wbsearchentities&search=' + encodeURIComponent(q) + '&language=id&uselang=id&limit=3&format=json');
  for (const e of ((wd && wd.search) || []).slice(0, 3)) {
    if (!e.label) continue;
    lines.push(`- [Wikidata] ${e.label}${e.description ? ': ' + _clip(e.description, 200) : ''} (https://www.wikidata.org/wiki/${e.id})`);
  }
  return lines;
}
async function openDataBooks(q) {
  const j = await _fetchJson('https://openlibrary.org/search.json?q=' + encodeURIComponent(q) + '&limit=5&fields=title,author_name,first_publish_year,isbn,key');
  return ((j && j.docs) || []).slice(0, 5).filter((d) => d.title).map((d) => {
    const bits = [`[Open Library] ${d.title}`];
    if (d.author_name && d.author_name.length) bits.push('oleh ' + d.author_name.slice(0, 3).join(', '));
    if (d.first_publish_year) bits.push('terbit pertama ' + d.first_publish_year);
    if (d.isbn && d.isbn.length) bits.push('ISBN ' + d.isbn[0]);
    return '- ' + bits.join(' | ') + ` (https://openlibrary.org${d.key || ''})`;
  });
}
async function openDataResearch(q) {
  const j = await _fetchJson('https://api.openalex.org/works?search=' + encodeURIComponent(q) + '&per-page=5&select=display_name,publication_year,doi,primary_location,authorships');
  const lines = ((j && j.results) || []).slice(0, 5).filter((w) => w.display_name).map((w) => {
    const authors = (w.authorships || []).map((a) => a.author && a.author.display_name).filter(Boolean).slice(0, 3).join(', ');
    const venue = w.primary_location && w.primary_location.source && w.primary_location.source.display_name;
    const bits = [`[OpenAlex] ${w.display_name}`];
    if (authors) bits.push(authors);
    if (w.publication_year) bits.push(String(w.publication_year));
    if (venue) bits.push(venue);
    const url = w.doi || (w.primary_location && w.primary_location.landing_page_url) || '';
    return '- ' + bits.join(' | ') + (url ? ` (${url})` : '');
  });
  if (lines.length) return lines;
  // Cadangan Crossref (metadata publikasi terbuka).
  const c = await _fetchJson('https://api.crossref.org/works?query=' + encodeURIComponent(q) + '&rows=5&select=title,author,published,DOI,URL');
  return (((c && c.message && c.message.items) || [])).slice(0, 5).filter((w) => w.title && w.title[0]).map((w) => {
    const authors = (w.author || []).map((a) => [a.given, a.family].filter(Boolean).join(' ')).filter(Boolean).slice(0, 3).join(', ');
    const year = w.published && w.published['date-parts'] && w.published['date-parts'][0] && w.published['date-parts'][0][0];
    const bits = [`[Crossref] ${w.title[0]}`];
    if (authors) bits.push(authors);
    if (year) bits.push(String(year));
    return '- ' + bits.join(' | ') + (w.URL ? ` (${w.URL})` : '');
  });
}
async function openDataCode(q) {
  const j = await _fetchJson('https://api.github.com/search/repositories?q=' + encodeURIComponent(q) + '&sort=stars&order=desc&per_page=5', { headers: { Accept: 'application/vnd.github+json' } });
  if (!j) return null; // gagal/rate limit — pemanggil jujur soal itu
  return (j.items || []).slice(0, 5).map((r) => {
    const bits = [`[GitHub] ${r.full_name}`];
    if (r.description) bits.push(_clip(r.description, 200));
    if (r.language) bits.push(r.language);
    if (typeof r.stargazers_count === 'number') bits.push(r.stargazers_count + ' bintang');
    return '- ' + bits.join(' | ') + ` (${r.html_url})`;
  });
}
async function openDataDatasets(q) {
  // Katalog CKAN: data.go.id dulu (Indonesia), lalu catalog.data.gov.
  for (const base of ['https://data.go.id', 'https://catalog.data.gov']) {
    const j = await _fetchJson(base + '/api/3/action/package_search?q=' + encodeURIComponent(q) + '&rows=5');
    const results = (j && j.success && j.result && j.result.results) || [];
    if (results.length) {
      return results.slice(0, 5).filter((d) => d.title || d.name).map((d) => {
        const org = d.organization && d.organization.title;
        const bits = [`[CKAN ${base.replace('https://', '')}] ${d.title || d.name}`];
        if (org) bits.push(org);
        if (d.notes) bits.push(_clip(d.notes.replace(/<[^>]+>/g, ' '), 200));
        return '- ' + bits.join(' | ') + ` (${base}/dataset/${d.name})`;
      });
    }
  }
  return [];
}
function openDataKind(q, kind) {
  const k = String(kind || '').toLowerCase();
  if (['knowledge', 'book', 'research', 'code', 'dataset'].includes(k)) return k;
  const s = ' ' + String(q || '').toLowerCase() + ' ';
  if (/\b(dataset|data terbuka|katalog data|open data)\b/.test(s)) return 'dataset';
  if (/\b(github|repo|repository|kode|source code|proyek open source|library|framework)\b/.test(s)) return 'code';
  if (/\b(jurnal|paper|penelitian|riset|artikel ilmiah|publikasi|doi|skripsi|tesis)\b/.test(s)) return 'research';
  if (/\b(buku|novel|isbn|pengarang|penulis buku)\b/.test(s)) return 'book';
  return 'knowledge';
}
async function openDataSearch(query, kind) {
  const q = String(query || '').trim().slice(0, 200);
  if (!q) return 'Tidak ada kata kunci data terbuka yang dicari.';
  const k = openDataKind(q, kind);
  let lines = null;
  if (k === 'book') lines = await openDataBooks(q);
  else if (k === 'research') lines = await openDataResearch(q);
  else if (k === 'code') lines = await openDataCode(q);
  else if (k === 'dataset') lines = await openDataDatasets(q);
  else lines = await openDataKnowledge(q);
  if (lines === null) {
    return `Pencarian data terbuka untuk "${q}" sedang gagal diakses (sumbernya menolak/rate limit). Katakan terus terang pencarian sedang gagal dan jangan mengarang hasilnya.`;
  }
  if (!lines.length) {
    return `Tidak menemukan data terbuka untuk "${q}" di sumber ${k === 'knowledge' ? 'Wikipedia/Wikidata' : k}. Katakan terus terang tidak menemukan di data terbuka; untuk berita/info web terkini gunakan web_search. Jangan mengarang.`;
  }
  console.log(`[open-data] ${k} "${q}" -> ${lines.length} hasil`);
  return `Hasil data terbuka untuk "${q}" (sebutkan sumbernya ke Chandra):\n` + lines.join('\n');
}

// --- Peta & tempat untuk Nusa (data terbuka OpenStreetMap) ---
// Perintah Chandra (2026-12-12): semua data tempat dari open source.
// Tidak ada lagi Serper/Google Places di jalur ini. Sumber gratis tanpa
// kartu, semuanya data terbuka OpenStreetMap (ODbL):
//  - Overpass API: kategori tempat di sekitar titik (tag amenity/healthcare/
//    shop/tourism/leisure/dll), diurutkan jarak.
//  - Photon (komoot, berbasis OSM): cadangan kategori + pencarian generik
//    kata kategori yang belum terpetakan, dibatasi kotak wilayah.
//  - Nominatim: tempat bernama + geocode kota/daerah + reverse geocode.
// Rute/jarak pakai OSRM (data OSM). Tautan hasil ke openstreetmap.org.
const OSM_UA = 'Nusa/1.0 (asisten suara; data terbuka OpenStreetMap)';
// Pemetaan kategori Bahasa Indonesia -> tag OSM. selectors: daftar alternatif;
// tiap alternatif = {tags:[[kunci,nilai],...], nameRegex?, requireTag?}.
// Urutan penting hanya untuk alias yang tumpang tindih — pencocokan memilih
// alias terpanjang yang cocok (mis. "dokter gigi"/"dokter hewan" sebelum
// "dokter", "warung makan" sebelum "warung kopi" tidak bentrok).
const PLACE_CATEGORIES = [
  { id: 'dokter-gigi', label: 'dokter gigi', aliases: ['dokter gigi', 'dentist', 'dental', 'klinik gigi'], selectors: [{ tags: [['amenity', 'dentist']] }, { tags: [['healthcare', 'dentist']] }] },
  { id: 'dokter-hewan', label: 'dokter hewan', aliases: ['dokter hewan', 'klinik hewan', 'veterinary'], selectors: [{ tags: [['amenity', 'veterinary']] }, { tags: [['healthcare', 'veterinary']] }] },
  { id: 'rumah-sakit', label: 'rumah sakit', aliases: ['rumah sakit', 'hospital'], selectors: [{ tags: [['amenity', 'hospital']] }, { tags: [['healthcare', 'hospital']] }] },
  { id: 'puskesmas', label: 'puskesmas', aliases: ['puskesmas', 'pusat kesehatan masyarakat'], selectors: [{ tags: [['amenity', 'clinic']], nameRegex: 'puskesmas' }, { tags: [['healthcare', 'clinic']], nameRegex: 'puskesmas' }, { tags: [['healthcare', 'centre']], nameRegex: 'puskesmas' }] },
  { id: 'klinik', label: 'klinik', aliases: ['klinik', 'clinic', 'balai pengobatan'], selectors: [{ tags: [['amenity', 'clinic']] }, { tags: [['healthcare', 'clinic']] }, { tags: [['healthcare', 'centre']] }] },
  { id: 'apotek', label: 'apotek', aliases: ['apotek', 'apotik', 'pharmacy', 'toko obat'], selectors: [{ tags: [['amenity', 'pharmacy']] }, { tags: [['healthcare', 'pharmacy']] }] },
  { id: 'dokter', label: 'dokter', aliases: ['praktik dokter', 'praktek dokter', 'dokter', 'doctor'], selectors: [{ tags: [['amenity', 'doctors']] }, { tags: [['healthcare', 'doctor']] }, { tags: [['amenity', 'clinic']], nameRegex: '(dr\\.|dokter|praktik|praktek)' }, { tags: [['healthcare', 'clinic']], nameRegex: '(dr\\.|dokter|praktik|praktek)' }] },
  { id: 'fasilitas-kesehatan', label: 'fasilitas kesehatan', aliases: ['fasilitas kesehatan', 'layanan kesehatan', 'faskes'], selectors: [{ tags: [['amenity', 'hospital']] }, { tags: [['amenity', 'clinic']] }, { tags: [['amenity', 'doctors']] }, { tags: [['amenity', 'pharmacy']] }, { tags: [['healthcare', 'hospital']] }, { tags: [['healthcare', 'clinic']] }, { tags: [['healthcare', 'doctor']] }] },
  { id: 'warung-makan', label: 'warung/restoran', aliases: ['warung makan', 'rumah makan', 'tempat makan', 'warteg', 'restoran', 'resto', 'restaurant', 'kuliner', 'kedai makan'], selectors: [{ tags: [['amenity', 'restaurant']] }, { tags: [['amenity', 'fast_food']] }, { tags: [['amenity', 'food_court']] }] },
  { id: 'kafe', label: 'kafe/warung kopi', aliases: ['warung kopi', 'kedai kopi', 'coffee shop', 'kafe', 'cafe', 'warkop', 'kopi'], selectors: [{ tags: [['amenity', 'cafe']] }] },
  { id: 'spbu', label: 'SPBU', aliases: ['spbu', 'pom bensin', 'stasiun pengisian bahan bakar', 'gas station', 'pertamina'], selectors: [{ tags: [['amenity', 'fuel']] }] },
  { id: 'atm', label: 'ATM', aliases: ['mesin atm', 'atm'], selectors: [{ tags: [['amenity', 'atm']] }] },
  { id: 'bank', label: 'bank', aliases: ['bank'], selectors: [{ tags: [['amenity', 'bank']] }] },
  { id: 'masjid', label: 'masjid', aliases: ['masjid', 'musholla', 'mushola', 'surau', 'langgar'], selectors: [{ tags: [['amenity', 'place_of_worship'], ['religion', 'muslim']] }] },
  { id: 'gereja', label: 'gereja', aliases: ['gereja', 'church'], selectors: [{ tags: [['amenity', 'place_of_worship'], ['religion', 'christian']] }] },
  { id: 'tempat-ibadah', label: 'tempat ibadah', aliases: ['tempat ibadah', 'rumah ibadah'], selectors: [{ tags: [['amenity', 'place_of_worship']] }] },
  { id: 'sekolah', label: 'sekolah', aliases: ['sekolah', 'school'], selectors: [{ tags: [['amenity', 'school']] }] },
  { id: 'kampus', label: 'kampus', aliases: ['kampus', 'universitas', 'perguruan tinggi', 'university', 'college'], selectors: [{ tags: [['amenity', 'university']] }, { tags: [['amenity', 'college']] }] },
  { id: 'supermarket', label: 'supermarket', aliases: ['supermarket', 'swalayan', 'minimarket'], selectors: [{ tags: [['shop', 'supermarket']] }, { tags: [['shop', 'convenience']] }] },
  { id: 'pasar', label: 'pasar', aliases: ['pasar', 'marketplace'], selectors: [{ tags: [['amenity', 'marketplace']] }] },
  { id: 'toko', label: 'toko', aliases: ['toko kelontong', 'toko', 'shop', 'store'], selectors: [{ tags: [['shop', 'convenience']] }, { tags: [['shop', 'supermarket']] }, { tags: [['shop', 'general']] }, { tags: [['shop', 'department_store']] }] },
  { id: 'hotel', label: 'hotel/penginapan', aliases: ['hotel', 'penginapan', 'losmen', 'guest house', 'homestay', 'hostel'], selectors: [{ tags: [['tourism', 'hotel']] }, { tags: [['tourism', 'guest_house']] }, { tags: [['tourism', 'hostel']] }, { tags: [['tourism', 'motel']] }] },
  { id: 'bengkel', label: 'bengkel', aliases: ['bengkel motor', 'bengkel mobil', 'bengkel'], selectors: [{ tags: [['shop', 'car_repair']] }, { tags: [['shop', 'motorcycle_repair']] }, { requireTag: 'shop', nameRegex: 'bengkel' }, { requireTag: 'craft', nameRegex: 'bengkel' }] },
  { id: 'kantor-polisi', label: 'kantor polisi', aliases: ['kantor polisi', 'polsek', 'polres', 'polisi', 'police station'], selectors: [{ tags: [['amenity', 'police']] }] },
  { id: 'terminal', label: 'terminal', aliases: ['terminal bus', 'terminal'], selectors: [{ tags: [['amenity', 'bus_station']] }] },
  { id: 'stasiun', label: 'stasiun', aliases: ['stasiun kereta', 'stasiun'], selectors: [{ tags: [['railway', 'station']] }, { tags: [['railway', 'halt']] }, { tags: [['building', 'train_station']] }] },
  { id: 'halte', label: 'halte', aliases: ['halte bus', 'halte'], selectors: [{ tags: [['highway', 'bus_stop']] }, { tags: [['public_transport', 'platform']] }] },
  { id: 'wisata', label: 'tempat wisata', aliases: ['tempat wisata', 'objek wisata', 'wisata', 'tourist attraction'], selectors: [{ tags: [['tourism', 'attraction']] }, { tags: [['tourism', 'museum']] }, { tags: [['tourism', 'zoo']] }, { tags: [['tourism', 'theme_park']] }, { tags: [['tourism', 'viewpoint']] }] },
  { id: 'taman', label: 'taman', aliases: ['taman', 'park', 'ruang terbuka hijau', 'alun-alun', 'alun alun'], selectors: [{ tags: [['leisure', 'park']] }, { tags: [['leisure', 'garden']] }] },
  { id: 'salon', label: 'salon/pangkas rambut', aliases: ['pangkas rambut', 'potong rambut', 'barbershop', 'salon'], selectors: [{ tags: [['shop', 'hairdresser']] }, { tags: [['shop', 'beauty']] }] },
  { id: 'laundry', label: 'laundry', aliases: ['laundry', 'binatu', 'cuci pakaian'], selectors: [{ tags: [['shop', 'laundry']] }, { tags: [['shop', 'dry_cleaning']] }] },
  { id: 'kantor-pos', label: 'kantor pos', aliases: ['kantor pos', 'post office'], selectors: [{ tags: [['amenity', 'post_office']] }] },
  { id: 'perpustakaan', label: 'perpustakaan', aliases: ['perpustakaan', 'library'], selectors: [{ tags: [['amenity', 'library']] }] },
  { id: 'bioskop', label: 'bioskop', aliases: ['bioskop', 'cinema'], selectors: [{ tags: [['amenity', 'cinema']] }] },
  { id: 'gym', label: 'tempat olahraga/gym', aliases: ['gym', 'fitness', 'tempat olahraga', 'lapangan olahraga', 'gor'], selectors: [{ tags: [['leisure', 'fitness_centre']] }, { tags: [['leisure', 'sports_centre']] }, { tags: [['leisure', 'pitch']] }] },
  { id: 'parkir', label: 'tempat parkir', aliases: ['tempat parkir', 'parkir', 'parking'], selectors: [{ tags: [['amenity', 'parking']] }] },
  { id: 'toilet-umum', label: 'toilet umum', aliases: ['toilet umum', 'toilet', 'wc umum'], selectors: [{ tags: [['amenity', 'toilets']] }] },
  { id: 'toko-bangunan', label: 'toko bangunan', aliases: ['toko bangunan', 'material bangunan'], selectors: [{ tags: [['shop', 'doityourself']] }, { tags: [['shop', 'hardware']] }, { tags: [['shop', 'building_materials']] }] },
  { id: 'toko-elektronik', label: 'toko elektronik', aliases: ['toko elektronik', 'elektronik'], selectors: [{ tags: [['shop', 'electronics']] }] },
  { id: 'toko-pakaian', label: 'toko pakaian', aliases: ['toko pakaian', 'toko baju', 'pakaian'], selectors: [{ tags: [['shop', 'clothes']] }] },
  { id: 'toko-buku', label: 'toko buku', aliases: ['toko buku', 'bookstore'], selectors: [{ tags: [['shop', 'books']] }] },
  { id: 'tambal-ban', label: 'tambal ban', aliases: ['tambal ban'], selectors: [{ requireTag: 'shop', nameRegex: 'tambal ban' }, { tags: [['shop', 'tyres']] }] },
];
const PLACE_FILLER = new Set(['cari', 'carikan', 'tolong', 'minta', 'cek', 'lihat', 'lihatkan', 'tunjukkan', 'tunjukan', 'nusa', 'terdekat', 'paling', 'dekat', 'sini', 'sekitar', 'mana', 'dimana', 'di', 'mana?', 'lokasi', 'tempat', 'yang', 'ada', 'dong', 'ya', 'saya', 'aku', 'kami', 'kita', 'dari', 'ke', 'untuk', 'umum', 'praktik', 'praktek', 'buka', 'sekarang', 'hari', 'ini', '24', 'jam', 'terdekatnya', 'dekatnya', 'sekitarnya', 'daerah', 'wilayah', 'kota', 'kabupaten']);
const PLACE_SPECIALTY = new Set(['anak', 'kandungan', 'mata', 'kulit', 'jantung', 'saraf', 'tht', 'paru', 'bedah', 'gigi', 'hewan', 'dalam', 'jiwa', 'tulang', 'ginjal', 'kecantikan', 'kelamin', 'radiologi', 'anestesi', 'patologi']);
function _normPlaceText(s) {
  return String(s || '').toLowerCase().replace(/[^a-z0-9\s-]/g, ' ').replace(/\s+/g, ' ').trim();
}
function _escapeRe(s) { return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }
// Deteksi maksud kategori dari query (+category arg bila model mengisinya).
// Mengembalikan {category, area, generic} atau null bila ini pencarian
// tempat bernama (mis. "RSUD dr. Soebandi", "Klinik Sehat Sentosa").
// Aturan: alias kategori cocok DAN sisa kata hanya kata pengisi/spesialisasi/
// daerah ("di Jember", "dokter Jember" saat ada kata cari/terdekat). Sisa
// nama khusus tanpa kata pencarian = tempat bernama, jangan dibelokkan.
function detectPlaceCategory(query, categoryArg, location) {
  const q = _normPlaceText(query);
  const catText = _normPlaceText(categoryArg);
  const locText = _normPlaceText(location);
  const hasSearchWord = /\b(cari|carikan|terdekat|paling dekat|dekat sini|sekitar sini|di mana|dimana)\b/.test(q);
  let best = null;
  for (const cat of PLACE_CATEGORIES) {
    for (const alias of cat.aliases) {
      const a = _normPlaceText(alias);
      const inQuery = new RegExp('(^|\\s)' + _escapeRe(a) + '(\\s|$)').test(q);
      const inCat = catText === a || catText === cat.id;
      if ((inQuery || inCat) && (!best || a.length > best.alias.length)) best = { cat, alias: a, inQuery };
    }
  }
  if (best) {
    let rest = best.inQuery ? q.replace(new RegExp('(^|\\s)' + _escapeRe(best.alias) + '(\\s|$)'), ' ').replace(/\s+/g, ' ').trim() : q;
    if (locText && rest === locText) rest = '';
    let area = '';
    const diMatch = rest.match(/(?:^|\s)di\s+([a-z0-9\s-]+)$/);
    if (diMatch && !/^(mana|sini|dekat|sekitar)/.test(diMatch[1].trim())) {
      area = diMatch[1].trim();
      rest = rest.slice(0, diMatch.index).trim();
    }
    const restTokens = rest ? rest.split(' ') : [];
    const meaningful = restTokens.filter((t) => !PLACE_FILLER.has(t) && !PLACE_SPECIALTY.has(t));
    if (!meaningful.length) return { category: best.cat, area, generic: '' };
    if (hasSearchWord && meaningful.length <= 3 && !area) {
      // "cari dokter Jember" / "dokter terdekat Jember": sisa = daerah.
      return { category: best.cat, area: meaningful.join(' '), generic: '' };
    }
    if (catText && best.inQuery === false) return { category: best.cat, area, generic: '' };
    return null; // sisa nama khusus -> tempat bernama
  }
  // Kategori generik belum terpetakan: "cari tambal ban terdekat" (sudah
  // terpetakan), "toko sepeda paling dekat", "fotokopi dekat sini".
  if (hasSearchWord) {
    let phrase = q;
    let area = '';
    const diMatch = phrase.match(/(?:^|\s)di\s+([a-z0-9\s-]+)$/);
    if (diMatch && !/^(mana|sini|dekat|sekitar)/.test(diMatch[1].trim())) { area = diMatch[1].trim(); phrase = phrase.slice(0, diMatch.index).trim(); }
    const tokens = phrase.split(' ').filter((t) => t && !PLACE_FILLER.has(t));
    if (tokens.length >= 1 && tokens.length <= 4) return { category: null, area, generic: tokens.join(' ') };
  }
  return null;
}
function _haversineM(lat1, lon1, lat2, lon2) {
  const R = 6371000, rad = (d) => d * Math.PI / 180;
  const dLat = rad(lat2 - lat1), dLon = rad(lon2 - lon1);
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(rad(lat1)) * Math.cos(rad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}
function _fmtDist(m) { return m < 1000 ? Math.round(m) + ' m' : (m / 1000).toFixed(1).replace('.', ',') + ' km'; }
function _osmAddress(tags) {
  const t = tags || {};
  const street = [t['addr:street'], t['addr:housenumber']].filter(Boolean).join(' ');
  const parts = [street, t['addr:suburb'] || t['addr:neighbourhood'] || t['addr:village'], t['addr:city'] || t['addr:town'], t['addr:postcode']].filter(Boolean);
  return parts.join(', ');
}
function _placeLabel(tags, fallback) {
  const t = tags || {};
  const name = t.name || '';
  if (/puskesmas/i.test(name)) return 'puskesmas';
  const v = t.amenity || t.healthcare || t.shop || t.tourism || t.leisure || t.railway || '';
  const map = { doctors: 'praktik dokter', doctor: 'praktik dokter', dentist: 'dokter gigi', clinic: 'klinik', centre: 'klinik', hospital: 'rumah sakit', pharmacy: 'apotek', veterinary: 'dokter hewan', restaurant: 'restoran', fast_food: 'warung makan', food_court: 'tempat makan', cafe: 'kafe', fuel: 'SPBU', atm: 'ATM', bank: 'bank', place_of_worship: 'tempat ibadah', school: 'sekolah', university: 'kampus', college: 'kampus', supermarket: 'supermarket', convenience: 'toko/minimarket', marketplace: 'pasar', hotel: 'hotel', guest_house: 'penginapan', hostel: 'penginapan', motel: 'penginapan', car_repair: 'bengkel', police: 'kantor polisi', bus_station: 'terminal', station: 'stasiun', halt: 'stasiun', bus_stop: 'halte', attraction: 'tempat wisata', museum: 'museum', park: 'taman', garden: 'taman', hairdresser: 'salon/pangkas rambut', beauty: 'salon', laundry: 'laundry', dry_cleaning: 'laundry', post_office: 'kantor pos', library: 'perpustakaan', cinema: 'bioskop', fitness_centre: 'gym', sports_centre: 'tempat olahraga', parking: 'tempat parkir', toilets: 'toilet umum' };
  return map[v] || fallback || v || 'tempat';
}
function _normalizePlace(el, center, fallbackLabel) {
  const tags = el.tags || {};
  const lat = typeof el.lat === 'number' ? el.lat : (el.center && el.center.lat);
  const lon = typeof el.lon === 'number' ? el.lon : (el.center && el.center.lon);
  if (typeof lat !== 'number' || typeof lon !== 'number') return null;
  const name = String(tags.name || '').trim();
  if (/^(jalan|jl\.?)\s/i.test(name)) return null; // jangan pernah jalan sebagai tempat
  return {
    name, label: _placeLabel(tags, fallbackLabel), lat, lon,
    dist: _haversineM(center.lat, center.lon, lat, lon),
    address: _osmAddress(tags),
    phone: tags.phone || tags['contact:phone'] || '',
    hours: tags.opening_hours || '',
    website: tags.website || tags['contact:website'] || '',
  };
}
function _dedupePlaces(places) {
  const sorted = places.filter(Boolean).sort((a, b) => a.dist - b.dist);
  const out = [];
  for (const p of sorted) {
    const key = _normPlaceText(p.name);
    const dup = out.find((o) => key && _normPlaceText(o.name) === key && _haversineM(o.lat, o.lon, p.lat, p.lon) < 200);
    if (dup) {
      // Gabungkan detail yang kurang dari duplikat (node vs way tempat sama).
      if (!dup.address && p.address) dup.address = p.address;
      if (!dup.phone && p.phone) dup.phone = p.phone;
      if (!dup.hours && p.hours) dup.hours = p.hours;
      if (!dup.website && p.website) dup.website = p.website;
      continue;
    }
    out.push(p);
  }
  const named = out.filter((p) => p.name);
  // Tanpa nama hanya dipakai bila tidak ada yang bernama (maks 2), supaya
  // hasil tidak dipenuhi titik anonim/duplikat kualitas rendah.
  return named.length ? named : out.slice(0, 2);
}
function _formatPlaces(places, label, centerDesc, distFrom, radiusM) {
  const top = places.slice(0, 5);
  const lines = top.map((p) => {
    const bits = [`${p.name || '(tanpa nama di peta)'} (${p.label}) — ${_fmtDist(p.dist)} dari ${distFrom}`];
    if (p.address) bits.push('Alamat: ' + p.address);
    if (p.phone) bits.push('Telepon: ' + p.phone);
    if (p.hours) bits.push('Jam buka: ' + p.hours);
    if (p.website) bits.push('Website: ' + p.website);
    bits.push(`https://www.openstreetmap.org/?mlat=${p.lat}&mlon=${p.lon}#map=17/${p.lat}/${p.lon}`);
    return '- ' + bits.join(' | ');
  });
  return `${label} terdekat ${centerDesc} (radius ${_fmtDist(radiusM)}, data terbuka OpenStreetMap, urut dari yang terdekat):\n` + lines.join('\n');
}
const OVERPASS_ENDPOINTS = (process.env.OVERPASS_URLS || 'https://overpass-api.de/api/interpreter,https://overpass.kumi.systems/api/interpreter').split(',').map((s) => s.trim()).filter(Boolean);
async function _overpassCategory(cat, center, radiusM, endpoint) {
  const clauses = cat.selectors.map((sel) => {
    let conds = '';
    if (sel.requireTag) conds += `["${sel.requireTag}"]`;
    for (const [k, v] of (sel.tags || [])) conds += `["${k}"="${v}"]`;
    if (sel.nameRegex) conds += `["name"~"${sel.nameRegex.replace(/"/g, '')}",i]`;
    return `nwr${conds}(around:${radiusM},${center.lat},${center.lon});`;
  }).join('');
  const q = `[out:json][timeout:8];(${clauses});out center tags 80;`;
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), 9000);
  try {
    const r = await fetch(endpoint, {
      method: 'POST', signal: ctrl.signal,
      headers: { 'Content-Type': 'application/x-www-form-urlencoded', 'User-Agent': OSM_UA },
      body: new URLSearchParams({ data: q }).toString(),
    });
    if (!r.ok) { console.error('Overpass gagal:', r.status, endpoint); return null; }
    const j = await r.json();
    return (j.elements || []).map((el) => _normalizePlace(el, center, cat.label));
  } catch (e) { console.error('Overpass gagal:', e.message, endpoint); return null; }
  finally { clearTimeout(t); }
}
// Photon (komoot) berbasis OSM: cadangan bila Overpass gagal/kosong, dan
// pencarian generik untuk kata kategori yang belum terpetakan. Dibatasi
// kotak wilayah di sekitar titik + saringan jarak & nama/tag supaya tidak
// mengembalikan jalan atau hasil tak relevan.
async function _photonSearch(phrase, center, radiusM, osmTags) {
  const latD = radiusM / 111320;
  const lonD = radiusM / (111320 * Math.max(0.2, Math.cos(center.lat * Math.PI / 180)));
  const bbox = [center.lon - lonD, center.lat - latD, center.lon + lonD, center.lat + latD].join(',');
  const tagParams = (osmTags && osmTags.length) ? osmTags.map((t) => '&osm_tag=' + encodeURIComponent(t)).join('') : '';
  // Catatan: Photon menolak lang=id (400, terverifikasi smoke 2026-12-12);
  // tanpa lang nama lokal OSM tetap dikembalikan apa adanya.
  const url = 'https://photon.komoot.io/api/?q=' + encodeURIComponent(phrase) + '&lat=' + center.lat + '&lon=' + center.lon + '&bbox=' + bbox + '&limit=20' + tagParams;
  const j = await _fetchJson(url, { headers: { 'User-Agent': OSM_UA } }, 9000);
  const feats = (j && j.features) || [];
  const tokens = _normPlaceText(phrase).split(' ').filter((t) => t.length >= 3);
  const out = [];
  for (const f of feats) {
    const p = f.properties || {};
    const coords = f.geometry && f.geometry.coordinates;
    if (!coords || p.osm_key === 'highway' || p.osm_key === 'boundary') continue;
    const lon = coords[0], lat = coords[1];
    const dist = _haversineM(center.lat, center.lon, lat, lon);
    if (dist > radiusM * 1.2) continue;
    const name = String(p.name || '').trim();
    if (/^(jalan|jl\.?)\s/i.test(name)) continue;
    if (osmTags && osmTags.length) {
      if (!osmTags.includes(p.osm_key + ':' + p.osm_value)) continue;
    } else {
      const hay = _normPlaceText(name + ' ' + (p.osm_value || ''));
      if (tokens.length && !tokens.some((t) => hay.includes(t))) continue;
    }
    const street = [p.street, p.housenumber].filter(Boolean).join(' ');
    out.push({
      name, label: _placeLabel({ [p.osm_key]: p.osm_value }, phrase), lat, lon, dist,
      address: [street, p.district, p.city, p.postcode].filter(Boolean).join(', '),
      phone: '', hours: '', website: '',
    });
  }
  return out;
}
async function geocodePlace(text) {
  const q = (text || '').trim().slice(0, 200);
  if (!q) return null;
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 10000);
    const r = await fetch('https://nominatim.openstreetmap.org/search?format=jsonv2&addressdetails=1&limit=1&q=' + encodeURIComponent(q), {
      signal: ctrl.signal,
      headers: { 'User-Agent': OSM_UA },
    });
    clearTimeout(t);
    if (!r.ok) return null;
    const j = await r.json();
    if (!j.length) return null;
    const p = j[0];
    return { name: (p.display_name || q).split(',')[0], address: p.display_name || '', lat: parseFloat(p.lat), lon: parseFloat(p.lon) };
  } catch (e) { console.error('Geocode gagal:', e.message); return null; }
}
function _parseCoords(text) {
  const m = String(text || '').trim().match(/^(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)$/);
  if (!m) return null;
  const lat = parseFloat(m[1]), lon = parseFloat(m[2]);
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return { lat, lon };
}
// Pencarian kategori/terdekat dari data terbuka OSM. center: {lat,lon};
// centerDesc/distFrom untuk kalimat hasil yang jujur soal titik acuannya.
async function mapsNearbyCategory(detected, center, centerDesc, distFrom) {
  const label = detected.category ? detected.category.label : detected.generic;
  const radii = [3000, 5000, 10000, 20000];
  let places = [];
  let usedRadius = radii[radii.length - 1];
  if (detected.category) {
    let endpoint = null;
    for (const radius of radii) {
      usedRadius = radius;
      let raw = null;
      if (endpoint) raw = await _overpassCategory(detected.category, center, radius, endpoint);
      else {
        for (const ep of OVERPASS_ENDPOINTS) {
          raw = await _overpassCategory(detected.category, center, radius, ep);
          if (raw) { endpoint = ep; break; }
        }
        if (!raw) break; // semua endpoint gagal -> cadangan Photon
      }
      places = _dedupePlaces(raw || []);
      if (places.length >= 4) break;
    }
    if (!places.length) {
      // Cadangan Photon dengan saringan tag OSM yang sama (selector satu tag).
      const osmTags = [];
      for (const sel of detected.category.selectors) {
        if (sel.tags && sel.tags.length === 1 && !sel.nameRegex) osmTags.push(sel.tags[0][0] + ':' + sel.tags[0][1]);
      }
      if (osmTags.length) {
        for (const radius of [5000, 10000, 20000]) {
          usedRadius = radius;
          places = _dedupePlaces(await _photonSearch(label, center, radius, osmTags));
          if (places.length) break;
        }
      }
    }
  } else {
    // Kategori generik belum terpetakan: Photon dibatasi wilayah + saringan.
    for (const radius of [5000, 10000, 20000]) {
      usedRadius = radius;
      places = _dedupePlaces(await _photonSearch(detected.generic, center, radius, null));
      if (places.length) break;
    }
  }
  if (!places.length) {
    return `Tidak menemukan ${label} dalam radius 20 km ${centerDesc} di data terbuka OpenStreetMap. Data peta terbuka bisa belum lengkap di daerah itu. Katakan terus terang belum ketemu di peta terbuka, dan bila Chandra mau, cari juga lewat web_search. Jangan mengarang nama tempat atau alamat.`;
  }
  console.log(`[maps] kategori "${label}" ${centerDesc} -> ${places.length} hasil (radius ${usedRadius} m)`);
  return _formatPlaces(places, label.charAt(0).toUpperCase() + label.slice(1), centerDesc, distFrom, usedRadius);
}
// Tempat bernama dari Nominatim (data terbuka OSM). Jalan (highway)
// disaring kecuali memang mencari jalan, supaya "dokter" tidak pernah
// dijawab "Jalan Dokter Wahidin" lagi.
async function mapsNamedPlace(query, location) {
  const q = [query, location].filter(Boolean).join(' ').trim().slice(0, 200);
  if (!q) return 'Tidak ada nama tempat yang dicari.';
  const wantStreet = /\b(jalan|jl\.?|gang)\b/i.test(q);
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 10000);
    const r = await fetch('https://nominatim.openstreetmap.org/search?format=jsonv2&addressdetails=1&extratags=1&limit=5&q=' + encodeURIComponent(q), {
      signal: ctrl.signal,
      headers: { 'User-Agent': OSM_UA },
    });
    clearTimeout(t);
    if (r.ok) {
      const j = await r.json();
      const hits = (j || [])
        .filter((p) => wantStreet || (p.category !== 'highway' && p.class !== 'highway'))
        .slice(0, 3)
        .map((p) => {
          const name = (p.display_name || '').split(',')[0];
          const extra = p.extratags || {};
          const bits = [name, `Alamat: ${p.display_name || ''}`];
          if (extra.opening_hours) bits.push(`Jam buka: ${extra.opening_hours}`);
          if (extra.phone || extra['contact:phone']) bits.push(`Telepon: ${extra.phone || extra['contact:phone']}`);
          if (extra.website || extra['contact:website']) bits.push(`Website: ${extra.website || extra['contact:website']}`);
          bits.push(`https://www.openstreetmap.org/?mlat=${p.lat}&mlon=${p.lon}#map=17/${p.lat}/${p.lon}`);
          return '- ' + bits.join(' | ');
        });
      if (hits.length) return `Tempat yang ditemukan (data terbuka OpenStreetMap) untuk "${q}":\n` + hits.join('\n');
    }
  } catch (e) { console.error('Nominatim gagal:', e.message); }
  return `Tidak menemukan tempat "${q}" di data terbuka OpenStreetMap. Katakan terus terang tidak menemukan — jangan mengarang alamat atau jam buka.`;
}
async function mapsPlace(query, location, args, ctx) {
  const q = String(query || '').trim().slice(0, 200);
  if (!q) return 'Tidak ada tempat yang dicari.';
  const detected = detectPlaceCategory(q, args && args.category, location);
  if (!detected) return mapsNamedPlace(q, location);
  const label = detected.category ? detected.category.label : detected.generic;
  // Titik acuan berurutan: koordinat eksplisit argumen -> koordinat di
  // location -> kota/daerah yang disebutkan -> GPS terakhir HP Chandra
  // (ctx.ws._loc, diteruskan otomatis untuk jalur normal/Groq/Live).
  let center = null, centerDesc = '', distFrom = 'lokasimu';
  const argLat = args && typeof args.lat === 'number' ? args.lat : null;
  const argLon = args && typeof args.lon === 'number' ? args.lon : null;
  if (argLat !== null && argLon !== null && Math.abs(argLat) <= 90 && Math.abs(argLon) <= 180) {
    center = { lat: argLat, lon: argLon }; centerDesc = 'dari titik koordinat yang disebutkan'; distFrom = 'titik itu';
  }
  if (!center) {
    const locCoords = _parseCoords(location);
    if (locCoords) { center = locCoords; centerDesc = 'dari titik koordinat yang disebutkan'; distFrom = 'titik itu'; }
  }
  const area = String(location && !_parseCoords(location) ? location : (detected.area || '')).trim();
  if (!center && area) {
    const g = await geocodePlace(/indonesia/i.test(area) ? area : area + ', Indonesia');
    if (g) { center = { lat: g.lat, lon: g.lon }; centerDesc = `di sekitar ${g.name}`; distFrom = `titik tengah ${g.name}`; }
  }
  const knownLoc = !center ? currentLocation(ctx && ctx.ws) : null;
  if (!center && knownLoc) {
    center = { lat: knownLoc.lat, lon: knownLoc.lon };
    centerDesc = 'dari lokasimu';
    distFrom = 'lokasimu';
    const ageMs = knownLoc.at ? Date.now() - knownLoc.at : 0;
    if (ageMs > 30 * 60 * 1000) centerDesc = 'dari lokasi terakhir yang dikirim HP-mu (sudah agak lama; ketuk tombol 📍 Lokasi untuk memperbarui)';
    // Akurasi GPS kasar: jarak hasil pencarian hanya perkiraan — Nusa
    // wajib menyampaikannya apa adanya, bukan seolah titiknya persis.
    if (knownLoc.accuracy && knownLoc.accuracy > 100) {
      centerDesc += ` — catatan: titik GPS-nya kasar (akurasi ±${knownLoc.accuracy} meter), jadi jarak di bawah ini hanya perkiraan; sampaikan itu ke Chandra dan sarankan ketuk 📍 lagi di luar ruangan/dekat jendela untuk titik yang lebih akurat`;
    }
  }
  if (!center) {
    if (area) {
      // Daerah disebutkan tapi tidak ketemu di peta: coba nama tempat biasa.
      return mapsNamedPlace(q, area);
    }
    return `Belum bisa mencari ${label} terdekat karena lokasi GPS Chandra belum diterima server dan kota/daerahnya tidak disebutkan. Sampaikan ke Chandra: ketuk tombol 📍 Lokasi di aplikasi supaya lokasimu terkirim, lalu tanya lagi — atau sebutkan kota/daerahnya. Jangan mengarang nama tempat.`;
  }
  return mapsNearbyCategory(detected, center, centerDesc, distFrom);
}

// Jawaban "saya di mana / cek titik lokasi": baca titik GPS terakhir yang
// diterima server, sebut nama jalan/daerah + akurasi + umur titiknya.
// Koordinat mentah tidak dikembalikan ke model/pengguna dan tidak di-log.
async function currentLocationInfo(ctx) {
  const loc = currentLocation(ctx && ctx.ws);
  if (!loc) {
    return 'Belum ada titik lokasi GPS Chandra yang diterima server (atau titik terakhir sudah kedaluwarsa lebih dari 2 jam). Sampaikan ke Chandra: ketuk tombol 📍 di aplikasi supaya lokasimu terkirim, tunggu tulisan "📍 Lokasi diterima Nusa", lalu tanya lagi. Jangan mengarang lokasi.';
  }
  const label = loc.label || await reverseGeocodeLabel(loc.lat, loc.lon);
  const ageMin = Math.max(0, Math.round((Date.now() - (loc.at || Date.now())) / 60000));
  const ageText = ageMin < 1 ? 'baru saja diterima' : `diterima ${ageMin} menit lalu`;
  const accText = loc.accuracy ? `akurasi ±${loc.accuracy} meter` : 'akurasi tidak diketahui';
  let text = `Titik lokasi Chandra ${ageText}: sekitar ${label || 'daerah yang namanya tidak ditemukan di peta terbuka'} (${accText}). Sampaikan nama jalan/daerah, akurasi, dan umur titik itu apa adanya.`;
  if (loc.accuracy && loc.accuracy > 500) {
    text += ' Titiknya sangat kasar — izin lokasi mungkin perkiraan atau GPS belum dapat sinyal. Sarankan Chandra ketuk 📍 lagi di luar ruangan supaya titiknya akurat, dan jangan menyajikan daerah ini sebagai posisi persis.';
  } else if (loc.accuracy && loc.accuracy > 100) {
    text += ' Titiknya masih kasar — sarankan Chandra ketuk 📍 lagi dekat jendela/di luar ruangan supaya lebih akurat.';
  }
  if (ageMin > 30) {
    text += ' Titik ini sudah agak lama; sarankan ketuk 📍 lagi untuk memperbarui.';
  }
  return text;
}

// Satu langkah belokan dari OSRM diubah jadi kalimat petunjuk Bahasa Indonesia.
function _osrmStep(step) {
  const m = step.maneuver || {};
  const road = step.name || '';
  const ke = road ? ` ke ${road}` : '';
  const dist = step.distance >= 1000 ? `${(step.distance / 1000).toFixed(1)} km` : `${Math.round(step.distance)} meter`;
  const type = m.type || '';
  const mod = m.modifier || '';
  if (type === 'depart') return road ? `Mulai dari ${road}, lurus ${dist}` : `Mulai, lurus ${dist}`;
  if (type === 'arrive') return 'Sampai di tujuan';
  if (type === 'roundabout') return `Di bundaran, ambil jalan keluar${ke}`;
  if (type === 'turn') {
    if (mod === 'left') return `Belok kiri${ke}, lurus ${dist}`;
    if (mod === 'right') return `Belok kanan${ke}, lurus ${dist}`;
    if (mod === 'slight left') return `Sedikit ke kiri${ke}, lurus ${dist}`;
    if (mod === 'slight right') return `Sedikit ke kanan${ke}, lurus ${dist}`;
    if (mod === 'sharp left') return `Belok tajam ke kiri${ke}, lurus ${dist}`;
    if (mod === 'sharp right') return `Belok tajam ke kanan${ke}, lurus ${dist}`;
    if (mod === 'uturn') return `Putar balik${ke}, lurus ${dist}`;
    return `Belok${ke}, lurus ${dist}`;
  }
  if (type === 'continue') return road ? `Lurus terus di ${road}, ${dist}` : `Lurus terus, ${dist}`;
  if (type === 'new name') return road ? `Lanjut ke ${road}, ${dist}` : `Lanjut lurus, ${dist}`;
  if (type === 'merge' || type === 'fork' || type === 'on ramp' || type === 'off ramp') return `Ambil jalur${ke}, ${dist}`;
  if (type === 'end of road') return `Di ujung jalan, belok${ke}, ${dist}`;
  return road ? `Lanjut ke ${road}, ${dist}` : `Lanjut lurus, ${dist}`;
}

// Titik berangkat/tujuan bisa berupa nama tempat ATAU koordinat GPS "lat, lon"
// (lokasi realtime pengguna dari HP-nya). Koordinat dipakai langsung untuk
// rute, lalu dicari nama jalan/daerahnya lewat reverse-geocode supaya Nusa
// bisa menyebut "dari lokasimu di Jl. ...".
async function _placeOrCoords(text) {
  const t = (text || '').trim();
  const m = t.match(/^(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)$/);
  if (m) {
    const lat = parseFloat(m[1]);
    const lon = parseFloat(m[2]);
    let name = 'lokasimu';
    try {
      const ctrl = new AbortController();
      const tt = setTimeout(() => ctrl.abort(), 8000);
      const r = await fetch(`https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat=${lat}&lon=${lon}`, {
        signal: ctrl.signal,
        headers: { 'User-Agent': 'Nusa/1.0 (kontak: amarkasabawana@gmail.com)' },
      });
      clearTimeout(tt);
      if (r.ok) {
        const j = await r.json();
        if (j.display_name) name = j.display_name.split(',').slice(0, 2).join(', ');
      }
    } catch (e) { console.error('Reverse geocode gagal:', e.message); }
    return { name, address: '', lat, lon };
  }
  return geocodePlace(t);
}

async function mapsRoute(from, to) {
  const a = await _placeOrCoords(from);
  const b = await _placeOrCoords(to);
  if (!a || !b) return `Tidak bisa menghitung rute: ${!a ? `tempat berangkat "${from}" tidak ditemukan` : ''}${!a && !b ? ' dan ' : ''}${!b ? `tempat tujuan "${to}" tidak ditemukan` : ''}.`;
  // OSRM — jarak jalan + waktu tempuh kendaraan + petunjuk arah belokan
  // demi belokan (gratis, tanpa key)
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 10000);
    const r = await fetch(`https://router.project-osrm.org/route/v1/driving/${a.lon},${a.lat};${b.lon},${b.lat}?overview=false&steps=true`, { signal: ctrl.signal });
    clearTimeout(t);
    if (r.ok) {
      const j = await r.json();
      const route = j.routes?.[0];
      if (route) {
        const km = (route.distance / 1000).toFixed(1);
        const mins = Math.round(route.duration / 60);
        const steps = (route.legs?.[0]?.steps || []).map(_osrmStep).filter(Boolean);
        const shown = steps.slice(0, 15);
        let out = `Dari ${a.name} ke ${b.name}: jarak sekitar ${km} km, waktu tempuh sekitar ${mins} menit naik kendaraan (lewat jalan). Petunjuk arah:\n` + shown.map((s, i) => `${i + 1}. ${s}`).join('\n');
        if (steps.length > 15) out += `\n…dan ${steps.length - 15} belokan lagi sampai tujuan.`;
        return out;
      }
    }
  } catch (e) { console.error('OSRM gagal:', e.message); }
  // Fallback: jarak garis lurus (jujur dilabeli)
  const R = 6371;
  const dLat = ((b.lat - a.lat) * Math.PI) / 180;
  const dLon = ((b.lon - a.lon) * Math.PI) / 180;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos((a.lat * Math.PI) / 180) * Math.cos((b.lat * Math.PI) / 180) * Math.sin(dLon / 2) ** 2;
  const km = (2 * R * Math.asin(Math.sqrt(h))).toFixed(1);
  return `Dari ${a.name} ke ${b.name}: jarak garis lurus sekitar ${km} km (rute jalan tidak bisa dihitung saat ini).`;
}

// --- Alat perintah perangkat ("mendengar pintar semua perintah") ---
// Jalur regex di bawah tetap jadi jalur cepat untuk frasa persis. Alat ini
// adalah lapisan kedua: model memahami maksud perintah dalam kata-kata
// apa pun lalu memanggil alat yang sesuai; server yang mengeksekusi dengan
// mengirim pesan aplikasi yang sama seperti jalur regex. Perintah
// berhenti/tidur SENGAJA tidak jadi alat — positif palsu di sana bisa
// membungkam Nusa di tengah obrolan, jadi tetap regex saja.
const DEVICE_TOOL_NAMES = new Set([
  'open_camera', 'close_camera', 'start_live_view', 'stop_live_view',
  'start_motion_detect', 'stop_motion_detect', 'look_and_answer', 'take_photo', 'record_video', 'stop_record_video',
  'record_audio', 'stop_record_audio', 'play_music', 'control_music', 'set_volume',
]);
function isDeviceTool(name) { return DEVICE_TOOL_NAMES.has(_normToolName(name)); }
// Keluarga kamera: di Mode Live perintah ini TIDAK menutup sesi — frame
// kamera mengalir masuk ke sesi Live (video realtime) dan Nusa tetap
// menjawab dengan suara Puck (permintaan Chandra 2026-12-12: "walaupun
// kamera terbuka tapi pakai suara nusa live mode tetap hidup, karena
// gak enak dengarnya" — jawaban lihat lewat rantai TTS lama sering jatuh
// ke suara cadangan). Rekam video/suara + musik tetap menutup sesi
// seperti sebelumnya (mic/tab dipakai jalur biasa).
const LIVE_KEEP_CAMERA_TOOLS = new Set([
  'open_camera', 'close_camera', 'start_live_view', 'stop_live_view',
  'start_motion_detect', 'stop_motion_detect', 'look_and_answer', 'take_photo',
  // Berhenti merekam TIDAK menutup sesi: rekaman selesai, obrolan lanjut
  // Live. Dulu stop_record_video menutup sesi (ack kosong/[DIAM] lalu
  // tutup paksa 2026-12-17 17:46) dan tidak ada yang membuka lagi —
  // suara Chandra sesudahnya tidak direspon sama sekali.
  'stop_record_video', 'stop_record_audio',
  // Musik diputar di dalam aplikasi (pemutar YouTube): sesi Live tetap
  // hidup, aplikasi meredam/menjeda musik saat Nusa bicara.
  'play_music', 'control_music',
  // Volume: slider aplikasi bergerak, sesi Live tetap hidup.
  'set_volume',
]);
// Daftar alat untuk satu giliran. Saat menjawab pertanyaan lihat yang
// sudah diorkestrasi server, alat perangkat dimatikan supaya model tidak
// membuka kamera lagi / memanggil look_and_answer berputar-putar; alat
// informasi (web_search/maps) tetap tersedia.
function toolsForContext(ctx) {
  if (ctx && ctx.disableDeviceTools) return NUSA_TOOLS.filter((t) => !isDeviceTool(t.function.name));
  return NUSA_TOOLS;
}
function recentFrame(ws) {
  if (!ws || !ws._frame) return null;
  if (ws._liveView) return ws._frame;
  if (ws._frameAt && Date.now() - ws._frameAt < 20000) return ws._frame;
  return null;
}
// Pastikan ada frame kamera terbaru untuk dijawab. Kalau belum ada, mulai
// mode lihat (aplikasi membuka kamera + mengirim frame) lalu tunggu frame
// pertama sampai batas waktu. Mengembalikan base64 frame atau null —
// null berarti kamera tidak terbuka/ditolak; pemanggil wajib jujur soal
// itu, tidak boleh mengarang isi gambar.
async function ensureLookFrame(ws, hires) {
  const existing = hires ? null : recentFrame(ws);
  if (existing) return existing;
  if (!ws || ws.readyState !== 1) return null;
  const limit = parseInt(envNusa('LOOK_FRAME_TIMEOUT_MS') || '5000', 10) || 5000;
  const startedAt = Date.now();
  const startSeq = ws._frameSeq || 0;
  ws._liveView = true;
  setCameraOpen(ws, true);
  ws.send(JSON.stringify({ type: 'start_live_view' }));
  if (hires) { try { ws.send(JSON.stringify({ type: 'request_frame', hires: true })); } catch (_) {} }
  console.log('[perintah] look_and_answer: mulai lihat, menunggu frame pertama');
  while (Date.now() - startedAt < limit) {
    // Nomor urut frame, bukan stempel waktu: frame pertama bisa tiba di
    // milidetik yang sama dengan permintaan mulai lihat.
    if (ws._frame && (ws._frameSeq || 0) > startSeq) return ws._frame;
    if (ws.readyState !== 1) return null;
    await new Promise((r) => setTimeout(r, 100));
  }
  return (ws._frame && (ws._frameSeq || 0) > startSeq) ? ws._frame : null;
}
// Status kamera menurut server (ws._cameraOpen): true = stream kamera
// aplikasi terbuka, false = ditutup eksplisit (close_camera/live_off),
// undefined = belum diketahui (aplikasi lama tanpa pesan camera_open —
// frame pertama yang tiba dianggap bukti kamera terbuka). Gerbang ini
// yang menghentikan penerusan frame ke Live setelah kamera ditutup,
// termasuk frame yang keburu meluncur sebelum perintah tutup tiba.
function setCameraOpen(ws, open) {
  if (!ws) return;
  if (open && ws._cameraOpen !== true) ws._liveFramesSinceOpen = 0;
  ws._cameraOpen = open;
}
// Teruskan satu frame kamera ke sesi Live sebagai video realtime
// (SDK @google/genai: sendRealtimeInput({video:{data,mimeType}}) —
// "Use sendRealtimeInput for realtime audio chunks and video frames").
// Hanya selagi sesi Live aktif DAN setup-nya sudah selesai dan kamera
// terbuka; foto eksplisit dari pengguna (force) diteruskan walau panel
// kamera sudah ditutup, karena gambar itu memang sengaja dikirim untuk
// dilihat Nusa. Frame TIDAK PERNAH dikirim sebelum setupComplete:
// kasus 2026-12-14 sesi sambung ulang menerima frame sebelum setup
// selesai lalu ditutup Google 1008 dalam hitungan detik. Frame
// berkala dibatasi satu per LIVE_FRAME_MIN_MS (5 detik) supaya token
// video tidak membakar sesi; frame look (force) langsung diteruskan.
function forwardFrameToLive(ws, img, force) {
  const L = ws && ws._live;
  if (!L || !L.active || !L.session || L.closedByUser) return false;
  if (!L.setupDone) return false;
  if (!force && ws._cameraOpen === false) return false;
  if (!force && L.lastFrameForwardedAt && Date.now() - L.lastFrameForwardedAt < LIVE_FRAME_MIN_MS) return false;
  try {
    const r = L.session.sendRealtimeInput({ video: { data: img, mimeType: 'image/jpeg' } });
    if (r && typeof r.catch === 'function') r.catch(() => {});
  } catch (_) { return false; }
  L.lastFrameForwardedAt = Date.now();
  L.lastFrameForwardedSeq = ws._frameSeq || 0;
  ws._liveFramesSinceOpen = (ws._liveFramesSinceOpen || 0) + 1;
  if (ws._liveFramesSinceOpen === 1 || ws._liveFramesSinceOpen % 10 === 0) {
    console.log('[live] frame kamera masuk ke sesi Live (#' + ws._liveFramesSinceOpen + ' sejak kamera dibuka)');
  }
  return true;
}
// look_and_answer di Mode Live: pastikan kamera terbuka, minta frame
// segar (request_frame), dan tunggu frame itu BENAR-BENAR diteruskan ke
// sesi Live sebelum hasil tool dikembalikan — urutan ini yang membuat
// jawaban suara Puck-nya berdasarkan gambar, bukan tebakan. Sesi yang
// mati/berganti di tengah tunggu menyelesaikan penantian sebagai gagal
// jujur, tidak menggantung. Mengembalikan true bila ada gambar yang
// sudah masuk sesi ini untuk dijawab.
async function ensureLiveLookFrame(ws, L, question) {
  if (!ws || ws.readyState !== 1 || !L) return false;
  const limit = parseInt(envNusa('LOOK_FRAME_TIMEOUT_MS') || '5000', 10) || 5000;
  const startedAt = Date.now();
  const startSeq = ws._frameSeq || 0;
  if (!ws._cameraOpen) {
    ws._liveView = true;
    setCameraOpen(ws, true);
    ws.send(JSON.stringify({ type: 'start_live_view' }));
    console.log('[perintah] look_and_answer (Live): mulai lihat, menunggu frame masuk ke sesi');
  }
  // Minta frame sekarang juga (aplikasi menangkap + mengirim satu frame
  // seketika) supaya tidak menunggu cadence 3 detik berikutnya.
  try { ws.send(JSON.stringify({ type: 'request_frame', hires: READ_TEXT_RE.test(question || '') })); } catch (_) {}
  while (Date.now() - startedAt < limit) {
    if (ws.readyState !== 1) return false;
    if (ws._live !== L || L.closedByUser) return false;
    if ((L.lastFrameForwardedSeq || 0) > startSeq) {
      // Jeda singkat supaya token gambar sempat masuk konteks sebelum
      // hasil tool memicu jawaban.
      await new Promise((r) => setTimeout(r, 250));
      return ws._live === L && !L.closedByUser;
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  // Frame segar tidak tiba (kamera ditolak/lambat): frame yang sudah
  // masuk sesi ini selagi kamera masih terbuka tetap sah dijawab.
  return Boolean(ws._cameraOpen && L.lastFrameForwardedAt && ws._live === L && !L.closedByUser);
}
// --- Musik langsung dari YouTube (tanpa API key/login) ---
// Server mengambil halaman hasil pencarian YouTube dan memungut
// videoId+judul dari ytInitialData (videoRenderer). Aplikasi memutarnya
// dengan pemutar embed resmi YouTube di dalam aplikasi Nusa.
function parseYouTubeSearchHtml(html) {
  const out = []; const seen = new Set();
  const re = /"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{6,20})"[\s\S]{0,600}?"title":\{"runs":\[\{"text":"((?:[^"\\]|\\.)*)"/g;
  let m;
  while ((m = re.exec(String(html || ''))) && out.length < 5) {
    if (seen.has(m[1])) continue; seen.add(m[1]);
    let title = m[2];
    try { title = JSON.parse('"' + m[2] + '"'); } catch (_) {}
    out.push({ videoId: m[1], title: String(title).slice(0, 160) });
  }
  if (!out.length) { // cadangan: pola videoId polos
    const re2 = /"videoId":"([A-Za-z0-9_-]{11})"/g;
    while ((m = re2.exec(String(html || ''))) && out.length < 5) {
      if (seen.has(m[1])) continue; seen.add(m[1]);
      out.push({ videoId: m[1], title: '' });
    }
  }
  return out;
}
// Pencarian video berlapis, semua gratis tanpa key/login tambahan.
// Dari IP datacenter (Blitz) halaman hasil YouTube sering mengembalikan
// halaman consent/bot tanpa videoRenderer yang bisa dipungut (terbukti
// live 2026-12-16: "putar dangdut koplo" jatuh ke tombol cadangan),
// jadi berurutan dicoba: 1) YouTube langsung, 2) Tavily (kunci yang
// sudah ada) khusus youtube.com/watch, 3) DuckDuckGo html/lite,
// 4) instance publik Invidious/Piped. Tombol cadangan hanya bila
// SEMUA sumber gagal. Sumber yang berhasil dicatat di log.
const YT_ID_RE = /^[A-Za-z0-9_-]{11}$/;
function youtubeIdFromUrl(url) {
  const s = String(url || '');
  const m = s.match(/(?:youtube\.com\/(?:watch\?[^#]*?\bv=|shorts\/|embed\/|live\/|v\/)|youtu\.be\/)([A-Za-z0-9_-]{11})/);
  return m ? m[1] : null;
}
function dedupeVideos(list) {
  const out = []; const seen = new Set();
  for (const v of list || []) {
    if (!v || !YT_ID_RE.test(v.videoId || '') || seen.has(v.videoId)) continue;
    seen.add(v.videoId);
    out.push({ videoId: v.videoId, title: String(v.title || '').replace(/\s*-\s*YouTube\s*$/i, '').trim().slice(0, 160) });
    if (out.length >= 5) break;
  }
  return out;
}
async function _musicFetch(url, opts, timeoutMs) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try { return await fetch(url, { ...(opts || {}), signal: ctrl.signal }); }
  finally { clearTimeout(t); }
}
async function searchVideosViaYouTube(query) {
  try {
    const r = await _musicFetch('https://www.youtube.com/results?search_query=' + encodeURIComponent(query) + '&hl=id&gl=ID', {
      headers: {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'id-ID,id;q=0.9,en;q=0.8',
        // Cookie consent supaya tidak diarahkan ke halaman persetujuan.
        'Cookie': 'SOCS=CAISHAgBEhJnd3NfMjAyNDAxMTgtMF9SQzIaAmVuIAEaBgiA_LyaBg; CONSENT=YES+cb.20240101-00-p0.id+FX+001; PREF=hl=id&gl=ID',
      },
    }, 7000);
    if (!r.ok) return [];
    return dedupeVideos(parseYouTubeSearchHtml(await r.text()));
  } catch (_) { return []; }
}
async function searchVideosViaTavily(query) {
  if (!process.env.TAVILY_API_KEY) return [];
  try {
    const r = await _musicFetch('https://api.tavily.com/search', {
      method: 'POST',
      headers: { Authorization: 'Bearer ' + process.env.TAVILY_API_KEY, 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'site:youtube.com/watch ' + query, max_results: 8, search_depth: 'basic', include_domains: ['youtube.com'] }),
    }, 7000);
    if (!r.ok) return [];
    const j = await r.json();
    return dedupeVideos((j.results || []).map((x) => ({ videoId: youtubeIdFromUrl(x.url), title: _cleanSnippet(x.title) })));
  } catch (_) { return []; }
}
function parseDuckDuckGoMusicHtml(html) {
  const out = [];
  const s = String(html || '');
  // Tautan hasil: href berisi uddg=<url youtube ter-encode> atau langsung
  // youtube.com/watch; judul dari teks tautan (result__a di html,
  // tautan biasa di lite).
  const re = /<a[^>]+href="([^"]+)"[^>]*>([\s\S]{0,200}?)<\/a>/g;
  let m;
  while ((m = re.exec(s)) && out.length < 10) {
    let href = m[1].replace(/&amp;/g, '&');
    const uddg = href.match(/[?&]uddg=([^&]+)/);
    if (uddg) { try { href = decodeURIComponent(uddg[1]); } catch (_) {} }
    const id = youtubeIdFromUrl(href);
    if (id) out.push({ videoId: id, title: _cleanSnippet(m[2]) });
  }
  return dedupeVideos(out);
}
async function searchVideosViaDuckDuckGo(query) {
  const q = encodeURIComponent('site:youtube.com/watch ' + query);
  const headers = { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36', 'Accept-Language': 'id-ID,id;q=0.9' };
  for (const url of ['https://html.duckduckgo.com/html/?q=' + q, 'https://lite.duckduckgo.com/lite/?q=' + q]) {
    try {
      const r = await _musicFetch(url, { headers }, 5000);
      if (!r.ok) continue;
      const videos = parseDuckDuckGoMusicHtml(await r.text());
      if (videos.length) return videos;
    } catch (_) {}
  }
  return [];
}
const INVIDIOUS_INSTANCES = ['https://inv.nadeko.net', 'https://invidious.nerdvpn.de', 'https://invidious.jing.rocks'];
const PIPED_INSTANCES = ['https://pipedapi.kavin.rocks', 'https://pipedapi.adminforge.de', 'https://api.piped.yt'];
async function searchVideosViaInstances(query) {
  const q = encodeURIComponent(query);
  const attempts = [];
  for (const base of INVIDIOUS_INSTANCES) {
    attempts.push((async () => {
      const r = await _musicFetch(base + '/api/v1/search?q=' + q + '&type=video', { headers: { 'User-Agent': 'Nusa/1.0' } }, 4500);
      if (!r.ok) return [];
      const j = await r.json();
      return dedupeVideos((Array.isArray(j) ? j : []).filter((x) => !x.type || x.type === 'video')
        .map((x) => ({ videoId: x.videoId, title: x.title })));
    })().catch(() => []));
  }
  for (const base of PIPED_INSTANCES) {
    attempts.push((async () => {
      const r = await _musicFetch(base + '/search?q=' + q + '&filter=videos', { headers: { 'User-Agent': 'Nusa/1.0' } }, 4500);
      if (!r.ok) return [];
      const j = await r.json();
      return dedupeVideos(((j && j.items) || []).map((x) => ({ videoId: youtubeIdFromUrl(x.url), title: x.title })));
    })().catch(() => []));
  }
  // Semua instance ditanya paralel (fail fast); hasil non-kosong pertama menang.
  const results = await Promise.all(attempts);
  return results.find((v) => v.length) || [];
}
async function searchYouTubeVideos(query) {
  const sources = [
    ['youtube', searchVideosViaYouTube],
    ['tavily', searchVideosViaTavily],
    ['duckduckgo', searchVideosViaDuckDuckGo],
    ['invidious/piped', searchVideosViaInstances],
  ];
  for (const [name, fn] of sources) {
    let videos = [];
    try { videos = await fn(query); } catch (_) { videos = []; }
    if (videos.length) {
      console.log('[musik] Pencarian lagu via', name + ':', query, '->', videos.length, 'kandidat');
      return videos;
    }
  }
  console.log('[musik] Pencarian lagu gagal di semua sumber:', query);
  return [];
}
// Kirim perintah putar langsung ke aplikasi; gagal cari = tombol lama.
async function sendDirectMusic(ws, query, silent) {
  const videos = await searchYouTubeVideos(query);
  if (!ws || ws.readyState !== 1) return null;
  if (videos.length) {
    // Musik BARU diperintah, belum terbukti bunyi: jangan klaim
    // main dulu (gerbang lirik menunggu laporan audible aplikasi).
    ws._musicPendingAt = Date.now();
    ws._musicAudible = false;
    ws._musicAudibleAt = 0;
    ws.send(JSON.stringify({ type: 'play_music', query, videos, silent: Boolean(silent),
      text: 'Memutar dari YouTube: ' + (videos[0].title || query) }));
    console.log('[musik] Putar langsung:', query, '->', videos[0].videoId);
    return videos[0];
  }
  const url = 'https://www.youtube.com/results?search_query=' + encodeURIComponent(query);
  ws.send(JSON.stringify({ type: 'open_url', url, platform: 'youtube', silent: Boolean(silent),
    text: 'Lagu "' + query + '" belum ketemu untuk diputar langsung — ini tombol pencariannya di YouTube.' }));
  console.log('[musik] Putar langsung gagal cari, tombol cadangan:', query);
  return null;
}

// Eksekusi satu alat perangkat. ctx = konteks giliran {ws, live,
// liveSession, provider, userText, image, deviceUsed, lookImageAttached}.
// Paling banyak SATU eksekusi perangkat per giliran: panggilan kedua
// ditolak tanpa aksi aplikasi. Argumen tidak valid juga tanpa aksi dan
// tidak menghabiskan jatah (model boleh memperbaiki panggilannya).
// Pesan aplikasi memakai tipe yang sama seperti jalur regex, tapi tanpa
// teks pengakuan (kecuali open_url yang butuh tombol) supaya pengakuan
// model tidak dobel dengan speakLocal aplikasi.
async function executeDeviceTool(name, args, ctx) {
  const ws = ctx && ctx.ws;
  const a = (args && typeof args === 'object') ? args : {};
  if (!ws || ws.readyState !== 1) return 'Perintah tidak bisa dijalankan: aplikasi tidak tersambung. Katakan terus terang sebentar saja.';
  if (ctx.deviceUsed) {
    console.log(`[perintah] ${name} ditolak — sudah ada perintah perangkat di giliran ini`);
    return 'Sudah ada satu perintah perangkat yang dijalankan di giliran ini, jadi perintah tambahan ini tidak dijalankan. Akui perintah pertama saja.';
  }
  const send = (msg) => ws.send(JSON.stringify(msg));
  const done = (result) => {
    ctx.deviceUsed = true;
    console.log(`[perintah] ${name}`);
    // Anti dobel (Chandra 2026-12-16: "tutup kamera" dijawab tiga
    // kali): model sering mengakui DULU ("Kameranya sudah saya...")
    // baru memanggil alat; hasil alat yang menyuruh "akui singkat"
    // membuatnya mengakui lagi sesudahnya. Bila pengakuan sudah
    // terucap di giliran ini, hasil alat melarang bicara lagi.
    // look_and_answer/play_music dikecualikan: jawabannya memang
    // baru datang sesudah alat.
    const ACK_ONLY_TOOLS = ['open_camera','close_camera','start_live_view','stop_live_view','start_motion_detect','stop_motion_detect','take_photo','record_video','stop_record_video','record_audio','stop_record_audio','control_music','set_volume'];
    if (ctx.ackAlreadySpoken && ACK_ONLY_TOOLS.includes(name)) {
      return result + ' Kamu SUDAH mengakui perintah ini sebelum memanggil alat, jadi JANGAN mengakui lagi dan jangan bicara apa pun lagi untuk perintah ini — jawab persis "[DIAM]".';
    }
    return result;
  };
  switch (name) {
    case 'open_camera':
      setCameraOpen(ws, true);
      send({ type: 'open_camera' });
      return done('Kamera sudah dibuka di aplikasi. Akui singkat dan hangat, misalnya "Siap, kameranya sudah saya buka, Chandra."');
    case 'close_camera':
      setCameraOpen(ws, false);
      ws._motionDetect = false;
      ws._liveView = false; ws._frame = null; ws._frameFresh = false; ws._frameAt = 0;
      send({ type: 'close_camera' });
      return done('Kamera sudah ditutup dan mode lihat berhenti. Akui singkat dan hangat.');
    case 'start_live_view':
      setCameraOpen(ws, true);
      ws._liveView = true;
      send({ type: 'start_live_view' });
      return done('Mode lihat sudah mulai; kamera terbuka dan frame akan mengalir. Akui singkat dan hangat, misalnya "Siap, saya lihat ya."');
    case 'stop_live_view':
      ws._motionDetect = false;
      ws._liveView = false; ws._frame = null; ws._frameFresh = false; ws._frameAt = 0;
      send({ type: 'stop_live_view' });
      return done('Mode lihat sudah berhenti. Akui singkat dan hangat.');
    case 'start_motion_detect':
      setCameraOpen(ws, true);
      ws._liveView = true;
      ws._motionDetect = true;
      ws._motionLastAnnounceAt = 0;
      ws._motionLastCategory = '';
      send({ type: 'start_motion_detect' });
      return done('Deteksi gerakan sudah aktif: kamera mengawasi dan kamu akan mengabari Chandra bila ada gerakan, orang, kendaraan, atau hewan yang lewat. Akui singkat dan hangat, misalnya "Siap, deteksi gerakan aktif, Chandra."');
    case 'stop_motion_detect':
      ws._motionDetect = false;
      send({ type: 'stop_motion_detect' });
      return done('Deteksi gerakan sudah dimatikan. Akui singkat dan hangat.');
    case 'take_photo':
      setCameraOpen(ws, true);
      send({ type: 'take_photo' });
      return done('Aplikasi sedang mengambil foto dengan hitungan mundur. Akui singkat dan hangat, misalnya "Siap, saya foto ya."');
    case 'record_video':
      send({ type: 'record_video' });
      return done('Aplikasi mulai merekam video. Akui singkat dan hangat.');
    case 'stop_record_video':
      send({ type: 'stop_record' });
      return done('Rekaman video dihentikan di aplikasi. Akui singkat dan hangat.');
    case 'record_audio':
      send({ type: 'record_audio' });
      return done('Aplikasi mulai merekam suara. Akui sangat singkat dan hangat.');
    case 'stop_record_audio':
      send({ type: 'stop_record_audio' });
      return done('Rekaman suara dihentikan di aplikasi. Akui singkat dan hangat.');
    case 'play_music': {
      let query = correctConversationLiteracy(String(a.query || '').trim().slice(0, 200),
        (ctx && ctx.userText) || recentConversationContext());
      // Transkrip Chandra sudah jelas sound horeg tetapi model menulis
      // query salah dengarnya: ikuti ucapan Chandra, bukan tebakan model.
      if (/\bsound\s+horeg\b/i.test(String((ctx && ctx.userText) || '')) && /\bSungha\s+Jung\b/i.test(query)) query = 'sound horeg';
      if (/\bakustik\b/i.test(String((ctx && ctx.userText) || '')) && /\b(?:aku\s+scout|aku\s+stuck|scout)\b/i.test(query)) query = 'lagu akustik';
      if (uncertainMusicQuery(query, (ctx && ctx.userText) || recentConversationContext())) {
        console.log('[gate] play_music ragu (Sungha Jung vs sound horeg) — tidak autoplay:', query.slice(0, 60));
        return done('Musik BELUM diputar karena kata kuncinya ambigu: terdengar seperti "Sungha Jung" tetapi bisa jadi salah dengar dari "sound horeg" (musik lokal Jawa Timur). Tanyakan singkat ke Chandra maksudnya sound horeg atau Sungha Jung, jangan memutar dulu dan jangan mengaku sudah memutar.');
      }
      if (/^(apa|apaan|apa\s+ya|yang\s+mana|mana|gimana|bagaimana|kenapa|siapa)[.!?…\s]*$/i.test(query)) {
        console.log('[gate] play_music ditolak — query kata tanya, bukan judul:', query.slice(0, 60));
        return done('Musik BELUM diputar karena kata kuncinya hanya kata tanya, bukan judul/genre/artis. Tanggapi pertanyaan Chandra sebagai obrolan biasa dalam bahasa yang sedang dipakai Chandra, jangan memutar lagu dan jangan mengaku sudah memutar.');
      }
      // Keluhan/pertanyaan/fragment generik bukan perintah putar
      // (log 2026-12-17 20:25-20:26): "ganti musiknya sendiri?",
      // "Putar lagu.", "boleh" tidak boleh memicu musik walau
      // model memanggil alat. Hanya perintah jelas Chandra.
      const toolUserText = String((ctx && ctx.userText) || '').trim();
      const explicitGenericOk = /^\s*(?:(?:nusa)[,\s]*)?buka\s+(?:musik|lagu)\b/i.test(toolUserText) ||
        /\bdi\s+(?:youtube|yt|spotify|sp)\b/i.test(toolUserText) || a.openExternal === true ||
        /^(?:spotify|sp)$/i.test(String(a.platform || ''));
      if (isMusicComplaintOrQuestion(toolUserText) || isGenericMusicFragment(toolUserText) ||
          (MUSIC_GENERIC_QUERY_RE.test(query) && !explicitGenericOk) || isMusicComplaintOrQuestion(query)) {
        console.log('[gate] play_music ditolak — bukan perintah jelas (keluhan/pertanyaan/fragment):', (toolUserText || query).slice(0, 60));
        return done('Musik BELUM diputar karena ucapan Chandra itu keluhan/pertanyaan/fragment, bukan perintah jelas memutar/mengganti lagu. Tanggapi sebagai obrolan biasa dalam bahasa yang sedang dipakai Chandra (jawab keluhannya bila ada), jangan memutar lagu dan jangan mengaku sudah memutar.');
      }
      if (MUSIC_GENERIC_QUERY_RE.test(query)) query = 'musik';
      const rawPlatform = String(a.platform || 'youtube').trim().toLowerCase();
      const platform = (rawPlatform === 'spotify' || rawPlatform === 'sp') ? 'spotify'
        : (rawPlatform === 'youtube' || rawPlatform === 'yt' || rawPlatform === '') ? 'youtube' : null;
      if (!query || !platform) {
        console.log('[perintah] play_music ditolak — argumen tidak valid');
        return 'Perintah musik tidak dijalankan karena kata kunci musiknya kosong atau platformnya tidak dikenal. Katakan terus terang musiknya belum bisa diputar.';
      }
      // Eksplisit buka di Spotify/YouTube: cara lama (tombol pencarian).
      if (platform === 'spotify' || a.openExternal === true) {
        const platformName = platform === 'spotify' ? 'Spotify' : 'YouTube';
        const url = platform === 'spotify'
          ? 'https://open.spotify.com/search/' + encodeURIComponent(query)
          : 'https://www.youtube.com/results?search_query=' + encodeURIComponent(query);
        send({ type: 'open_url', url, platform, silent: true, text: 'Membuka ' + platformName + ': ' + query + ' — tinggal ketuk putar ya.' });
        return done(`Pencarian ${platformName} untuk "${query}" sudah dibuka di aplikasi dengan tombol putar. Akui singkat dan hangat, sebutkan musiknya.`);
      }
      // Anti dobel dari potongan lirik: query sama/mirip dalam 20 dtk
      // selagi musik jalan tidak diputar ulang.
      const qNorm = speechWords(query).join(' ');
      const lastPlay = ws._lastPlayMusic;
      if (ws._musicPlaying && lastPlay && Date.now() - lastPlay.at < 20000 && qNorm) {
        const a = new Set(qNorm.split(' ')), b = new Set(lastPlay.q.split(' '));
        const inter = [...a].filter((x) => b.has(x)).length;
        if (inter / Math.max(1, Math.min(a.size, b.size)) >= 0.5) {
          console.log('[gate] play_music dobel/mirip ditolak:', query.slice(0, 60));
          return done('Lagu itu sudah diputar barusan. Akui sangat singkat saja, jangan putar ulang.');
        }
      }
      ws._lastPlayMusic = { q: qNorm, at: Date.now() };
      // Langsung putar di aplikasi dari YouTube (permintaan Chandra).
      ctx.deviceUsed = true;
      const first = await sendDirectMusic(ws, query, true);
      console.log('[perintah] play_music (langsung)');
      return first
        ? `Musik "${first.title || query}" sedang diputar langsung di aplikasi dari YouTube. Akui singkat dan hangat, sebutkan lagunya; jangan bilang membuka pencarian.`
        : `Lagu "${query}" belum ketemu untuk diputar langsung, tombol pencarian YouTube sudah ditampilkan di aplikasi. Katakan terus terang begitu.`;
    }
    case 'control_music': {
      const action = String(a.action || '').toLowerCase();
      if (!['pause', 'resume', 'stop', 'next'].includes(action)) return 'Kontrol musik tidak dijalankan karena aksinya tidak dikenal. Katakan terus terang.';
      // Keluhan/pertanyaan/fragment tidak boleh mengganti/melanjutkan
      // musik sendiri; berhenti/jeda yang jelas tetap jalan.
      const ctlUserText = String((ctx && ctx.userText) || '').trim();
      if ((action === 'next' || action === 'resume') &&
          (isMusicComplaintOrQuestion(ctlUserText) || isGenericMusicFragment(ctlUserText))) {
        console.log('[gate] control_music ditolak — bukan perintah jelas (keluhan/pertanyaan/fragment):', ctlUserText.slice(0, 60));
        return done('Musik TIDAK diganti/dilanjutkan karena ucapan Chandra itu keluhan/pertanyaan/fragment, bukan perintah jelas. Tanggapi sebagai obrolan biasa dalam bahasa yang sedang dipakai Chandra, jangan mengaku sudah mengganti musik.');
      }
      // Anti churn (2026-12-17 malam: ~16 control_music <1 menit dari
      // gema/lirik memicu giliran berulang; tiap pengakuan memotong
      // suara Nusa jadi terputus-putus padahal sambungan stabil).
      // Aksi sama dalam 15 dtk, atau aksi berlawanan pause/resume
      // dalam 5 dtk, tidak dikirim lagi ke pemutar dan tidak diakui
      // lagi — perintah asli Chandra yang berjarak wajar tetap jalan.
      const lastCtl = ws._lastMusicControl;
      const nowCtl = Date.now();
      if (lastCtl && ((lastCtl.action === action && nowCtl - lastCtl.at < 15000) ||
          ((action === 'pause' || action === 'resume') && lastCtl.action !== action &&
           (lastCtl.action === 'pause' || lastCtl.action === 'resume') && nowCtl - lastCtl.at < 5000))) {
        console.log('[gate] control_music dobel/churn ditolak:', action);
        ctx.deviceUsed = true;
        return 'Kontrol musik itu sudah dijalankan barusan dan tidak diulang. JANGAN bicara apa pun lagi untuk ini — jawab persis "[DIAM]".';
      }
      ws._lastMusicControl = { action, at: nowCtl };
      send({ type: 'music_control', action });
      // Musik berhenti (alat model): state gerbang lirik direset SEKETIKA
      // di server, tidak menunggu laporan aplikasi — ucapan Chandra
      // berikutnya tidak boleh dibuang sebagai lirik/gema (keluhan
      // 2026-12-17: sesudah berhenti musik Nusa diam tidak merespon).
      if (action === 'stop') { ws._musicPlaying = false; ws._musicPlayingUntil = 0; ws._musicQueue = false; ws._musicAudible = false; ws._musicPendingAt = 0; markMediaStopped(ws); }
      const label = { pause: 'dijeda', resume: 'dilanjutkan', stop: 'dihentikan', next: 'diganti lagu berikutnya' }[action];
      return done(`Musik di aplikasi sudah ${label}. Akui sangat singkat dan hangat.`);
    }
    case 'set_volume': {
      const action = String(a.action || '').toLowerCase();
      if (!['down', 'up', 'set'].includes(action)) return 'Volume tidak diubah karena aksinya tidak dikenal. Katakan terus terang.';
      if (action === 'set' && !isFinite(Number(a.percent))) return 'Volume tidak diubah karena persennya tidak jelas. Katakan terus terang.';
      const pct = applyVolumeCommand(ws, action === 'set'
        ? { action: 'set', value: Number(a.percent) }
        : { action: 'delta', value: action === 'up' ? 20 : -20 }, false);
      return done(`Volume sekarang ${pct} persen dan slider di aplikasi sudah bergerak. Akui singkat persis dengan persennya, misalnya "Volume ${pct} persen, Chandra."`);
    }
    case 'look_and_answer': {
      const question = String(a.question || ctx.userText || 'Ini apa?').trim().slice(0, 500) || 'Ini apa?';
      ctx.deviceUsed = true;
      console.log('[perintah] look_and_answer');
      if (ctx.live) {
        // Di Mode Live kamera masuk ke sesi yang sama: buka kamera bila
        // perlu, tunggu frame diteruskan ke sesi Live, BARU hasil tool
        // dikembalikan supaya jawaban suara Puck-nya berdasarkan gambar
        // itu. Sesi Live TIDAK ditutup (permintaan Chandra 2026-12-12).
        const seen = await ensureLiveLookFrame(ws, ctx.liveSession, question);
        if (!seen) {
          return 'Kamera tidak berhasil terbuka atau tidak ada gambar yang masuk ke sesi ini. Katakan terus terang kamu belum bisa melihat karena kameranya tidak terbuka; jangan mengarang isi gambar.';
        }
        return 'Gambar terbaru dari kamera sudah masuk ke sesi ini dan ada di depanmu sekarang. Permintaan persis Chandra: "' + question + '". ' +
          (READ_TEXT_RE.test(question)
            ? 'Ini permintaan MEMBACA: bacakan dulu teks/soal yang terlihat PERSIS seperti tertulis, lalu jawab tiap soal satu per satu. Jangan hanya mendeskripsikan halaman. Bagian yang tidak terbaca sebut terus terang dan minta kamera didekatkan/di pegang diam; jangan mengarang isi soal.'
            : 'Kenali objeknya dari gambar itu, gunakan web_search bila perlu informasi nyata tentang objeknya, lalu jelaskan dengan hangat.') +
          ' Jangan mengaku tidak bisa melihat.';
      }
      if (ctx.provider === 'groq') {
        // Model cadangan Groq hanya teks — tetap buka kamera supaya
        // Chandra melihat kameranya jalan, tapi jujur tidak bisa melihat.
        await ensureLookFrame(ws);
        return 'Kamera sudah dibuka, tetapi model yang sedang menjawab tidak bisa menerima gambar. Katakan terus terang kamu belum bisa melihat gambarnya saat ini; jangan mengarang isi gambar.';
      }
      const frame = await ensureLookFrame(ws, READ_TEXT_RE.test(question));
      if (!frame) {
        return 'Kamera tidak berhasil terbuka atau tidak ada gambar yang tiba. Katakan terus terang kamu belum bisa melihat karena kameranya tidak terbuka; jangan mengarang isi gambar.';
      }
      ctx.image = frame;
      ctx.lookImageAttached = true;
      return 'Gambar terbaru dari kamera sudah dilampirkan ke percakapan ini. Permintaan persis Chandra: "' + question + '". ' +
        (READ_TEXT_RE.test(question)
          ? 'Ini permintaan MEMBACA: bacakan dulu teks/soal yang terlihat PERSIS seperti tertulis, lalu jawab tiap soal satu per satu. Jangan hanya mendeskripsikan halaman. Bagian yang tidak terbaca sebut terus terang dan minta kamera didekatkan/di pegang diam; jangan mengarang isi soal.'
          : 'Kenali objeknya dari gambar itu, gunakan web_search bila perlu informasi nyata tentang objeknya, lalu jelaskan dengan hangat.') +
        ' Jangan mengaku tidak bisa melihat.';
    }
    default:
      return `Alat ${name} tidak dikenal, tidak ada aksi yang dijalankan.`;
  }
}

// Satu eksekusi tool (dipakai jalur Gemini, Groq, dan Live — nama +
// argumen sama; ctx membawa konteks giliran untuk alat perangkat).
// Nama tool dinormalisasi dulu: Gemini kadang mengembalikan nama dengan
// namespace ('default_api:web_search') — nama itu tidak ada di daftar tool
// yang dideklarasikan, sehingga Groq menolak history-nya ("Tools should
// have a name!") dan hasil tool tidak cocok dengan panggilannya.
function _normToolName(n) { return String(n || '').replace(/^[^:]+:/, ''); }
async function runToolCall(toolName, args, ctx) {
  toolName = _normToolName(toolName);
  const a = { ...(args || {}) };
  const toolContext = [ctx && ctx.userText, a.query, a.from, a.to].filter(Boolean).join(' ');
  // Query pencarian ikut dibetulkan bila konteksnya jelas Gus Fawait,
  // supaya hasil pencariannya tidak ikut salah eja. Transkrip Chandra
  // sendiri tidak diubah.
  if (typeof a.query === 'string') a.query = correctKnownNames(a.query, toolContext);
  try {
    let result;
    if (isDeviceTool(toolName)) result = await executeDeviceTool(toolName, a, ctx || {});
    else if (toolName === 'web_search') result = await webSearch(String(a.query || ''));
    else if (toolName === 'open_data_search') result = await openDataSearch(String(a.query || ''), String(a.kind || ''));
    else if (toolName === 'maps_place') result = await mapsPlace(String(a.query || ''), String(a.location || ''), a, ctx || {});
    else if (toolName === 'maps_route') result = await mapsRoute(String(a.from || ''), String(a.to || ''));
    else if (toolName === 'current_location') result = await currentLocationInfo(ctx || {});
    else if (['add_schedule','list_schedule','delete_schedule','add_note','list_notes','delete_note','reset_notes_schedule'].includes(toolName)) result = await runNotesScheduleTool(toolName, a, ctx || {});
    else {
      // Nama tak dikenal TIDAK boleh jatuh ke web_search (dulu begitu):
      // perintah perangkat yang salah nama bisa berubah jadi pencarian.
      console.log(`[perintah] Alat tidak dikenal ditolak: ${toolName}`);
      result = `Alat ${toolName} tidak dikenal, tidak ada aksi yang dijalankan.`;
    }
    return correctKnownNames(result, toolContext);
  } catch (e) { return 'Pencarian gagal: ' + (e.message || e); }
}

// Satu turn chat dengan kemungkinan pencarian web: ronde non-streaming dulu
// untuk melihat apakah model memanggil web_search; kalau ya, jalankan
// pencarian, masukkan hasilnya, lalu jawaban akhir tetap streaming seperti biasa.
async function groqChatMaybeSearch(history, onToken, ctx) {
  if (ctx) ctx.provider = 'groq';
  for (let round = 0; round < 2; round++) {
    const r = await groqChatFetch({
      model: GROQ_LLM_MODEL,
      stream: false,
      messages: [{ role: 'system', content: systemPromptNow() }, ...history],
      tools: toolsForContext(ctx),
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
        result = await runToolCall(call.function?.name || '', args, ctx);
      } catch (e) { result = 'Pencarian gagal: ' + (e.message || e); }
      history.push({ role: 'tool', tool_call_id: call.id, content: result });
    }
    if (history.length > 20) history.splice(0, history.length - 20);
    if (round === 1) return groqChat(history, onToken);
  }
  return groqChat(history, onToken);
}

// ==================== Gemini (otak utama, gratis) ====================
// REST mentah (tanpa dependensi npm baru), sesuai dokumentasi resmi Google
// (ai.google.dev — Generate Content API, v1beta):
//   POST https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse
//   header: x-goog-api-key: <key>, Content-Type: application/json
//   body: systemInstruction {parts:[{text}]}, contents [{role:'user'|'model',
//   parts:[{text} | {functionCall:{name,args}} | {functionResponse:{name,response}}]}],
//   tools [{functionDeclarations:[{name, description, parameters}]}],
//   generationConfig {temperature, maxOutputTokens, thinkingConfig:
//   thinkingBudget:0 (Gemini 2.5) atau thinkingLevel:'LOW' (Gemini 3+)}
//   SSE: baris `data: ` berisi JSON {candidates:[{content:{parts}, finishReason}]}.
// CATATAN thoughtSignature (Gemini 3, function calling): model mengembalikan
// thoughtSignature pada part functionCall, dan request BERIKUTNYA dalam turn
// yang sama WAJIB meng-echo-nya verbatim — kalau tidak, API menolak 400.
// geminiStream menangkap signature itu; geminiChatMaybeSearch menyimpannya
// di history._geminiSigs (properti sampingan array — spread [...history] ke
// Groq TIDAK menyalinnya, jadi jalur Groq tidak tercemar); dan
// historyToGeminiContents menempelkannya lagi pada part functionCall,
// hanya untuk model yang sama (signature hanya kompatibel dengan model
// yang menghasilkannya). Text/chat tanpa tool tidak divalidasi ketat.

function _geminiErrorMessage(text) {
  try { const j = JSON.parse(text); if (j.error?.message) return j.error.message; } catch (_) {}
  return String(text || '').slice(0, 300);
}

// Satu request streaming ke satu model Gemini. 429 dicoba sekali lagi
// (seperti groqChatFetch) sebelum menyerah ke model berikutnya.
async function geminiStreamRequest(model, body) {
  const cleanModel = String(model || '').replace(/^models\//, '');
  for (let attempt = 0; attempt < 2; attempt++) {
    const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${cleanModel}:streamGenerateContent?alt=sse`, {
      method: 'POST',
      headers: { 'x-goog-api-key': GEMINI_API_KEY, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (r.status !== 429 || attempt === 1) return r;
    let waitMs = 3000;
    try {
      const errText = await r.text();
      const m = errText.match(/(?:try again|retry) in ([\d.]+)s/i);
      if (m) waitMs = Math.min(Math.ceil(parseFloat(m[1]) * 1000) + 500, 30000);
      else { const ra = r.headers.get('retry-after'); if (ra) waitMs = Math.min(parseFloat(ra) * 1000, 30000); }
    } catch (_) {}
    console.error('Gemini 429 — coba lagi dalam', waitMs, 'ms');
    await new Promise((res) => setTimeout(res, waitMs));
  }
}

// Streaming SSE Gemini: kumpulkan teks (onToken per potongan, seperti
// groqChat) dan functionCall. onToken boleh null (ronde tool).
// Mengembalikan {text, functionCalls:[{name, args}]}. Lempar Error dengan
// .status (429/404/...) supaya rantai model bisa memutuskan fallback.
// Parser SSE dibuat toleran (pelajaran dari bug jawaban kosong 2026-12-10):
//  - pemisah event boleh '\n\n' ATAU '\r\n\r\n' (format asli Google) ATAU
//    baris 'data:' yang hanya dipisah '\n' tunggal;
//  - sisa buffer SETELAH stream selesai tetap diproses sebagai event
//    terakhir — sebelumnya `if (done) break` membuangnya, jadi kalau
//    seluruh respons datang dalam satu chunk tanpa '\n\n' di akhir,
//    teksnya hilang total tanpa error;
//  - flush decoder di akhir (UTF-8 multi-byte yang terbelah antar chunk).
// Kalau model mengembalikan teks kosong tanpa functionCall (mis. MAX_TOKENS
// atau safety), LEMPAR error supaya rantai fallback pindah model — jawaban
// kosong tidak pernah diteruskan ke TTS.
async function geminiStream(model, body, onToken) {
  const r = await geminiStreamRequest(model, body);
  if (!r.ok) {
    const txt = await r.text().catch(() => '');
    const err = new Error(`Gemini gagal (${model}): ${r.status} ${_geminiErrorMessage(txt)}`);
    err.status = r.status;
    throw err;
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  let full = '';
  let blockedReason = '';
  let finishReason = '';
  let candCount = 0;
  const functionCalls = [];
  // Signature terakhir yang terlihat di respons ini (di part mana pun).
  // Gemini 3 kadang menaruh thoughtSignature di part teks, bukan di part
  // functionCall — kalau hanya dibaca dari part functionCall, signature
  // yang ada bisa terlewat dan request berikutnya ditolak 400.
  let lastSig = '';

  // Parse satu event SSE (string). Satu event bisa berisi beberapa baris
  // 'data:' (data JSON multi-baris digabung); baris lain diabaikan.
  const parseEvent = (ev) => {
    const dataLines = [];
    for (const raw of ev.split('\n')) {
      const line = raw.trim();
      if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return;
    const data = dataLines.join('\n');
    if (!data || data === '[DONE]') return;
    let j;
    try { j = JSON.parse(data); } catch (_) { return; }
    if (j.error) {
      const err = new Error(`Gemini gagal (${model}): ${j.error.message || j.error.status || 'stream error'}`);
      err.status = j.error.code || 0;
      throw err;
    }
    if (j.promptFeedback?.blockReason) blockedReason = j.promptFeedback.blockReason;
    const cand = j.candidates?.[0];
    if (!cand) return;
    candCount++;
    if (cand.finishReason) finishReason = cand.finishReason;
    for (const p of (cand.content?.parts || [])) {
      if (typeof p.text === 'string' && p.text) { full += p.text; if (onToken) onToken(p.text); }
      if (p.thoughtSignature) lastSig = p.thoughtSignature;
      if (p.functionCall) functionCalls.push({ name: p.functionCall.name || '', args: p.functionCall.args || {}, thoughtSignature: p.thoughtSignature || lastSig || null });
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    // Normalisasi CRLF -> LF supaya pemisah '\r\n\r\n' ikut terpecah.
    buf = buf.replace(/\r\n/g, '\n');
    const events = buf.split('\n\n');
    buf = events.pop();
    for (const ev of events) parseEvent(ev);
    // Toleransi pemisah '\n' tunggal: baris 'data:' yang lengkap (semua
    // kecuali baris terakhir, yang mungkin terpotong chunk) diproses
    // sekarang. Aman karena JSON tidak mengandung newline literal.
    if (buf.includes('\n')) {
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const ln of lines) parseEvent(ln);
    }
  }
  // Stream selesai: flush decoder + proses sisa buffer sebagai event terakhir.
  buf += dec.decode();
  buf = buf.replace(/\r\n/g, '\n');
  if (buf.trim()) parseEvent(buf);

  // Diagnostik per turn (tanpa isi teks pengguna/jawaban — privasi).
  console.log(`Gemini ${model}: finishReason=${finishReason || '-'} candidates=${candCount} textLen=${full.length} functionCalls=${functionCalls.length} blocked=${blockedReason || '-'}`);
  if (!full && !functionCalls.length) {
    const reason = blockedReason ? `safety filter: ${blockedReason}` : (finishReason ? `finishReason: ${finishReason}` : 'respons kosong tanpa finishReason');
    const err = new Error(`Gemini ${model} mengembalikan jawaban kosong (${reason}).`);
    err.status = 0;
    throw err;
  }
  return { text: full.trim(), functionCalls };
}

// Konversi history format OpenAI [{role, content, tool_calls?}] -> contents
// Gemini [{role:'user'|'model', parts}]. System prompt TIDAK masuk contents
// (ia dikirim sebagai systemInstruction). Aturan Gemini yang dijaga:
//  - role 'assistant' -> 'model'; pesan tool -> 'user' dengan functionResponse
//  - dua contents berurutan dengan role sama TIDAK BOLEH: digabung parts-nya
//  - contents pertama harus role 'user': buang model di depan kalau ada
//    (bisa terjadi kalau history terpotong max 20 entri).
// `model` = model yang dipakai request ini; signature hanya di-echo kalau
// modelnya sama dengan yang menghasilkannya.
function historyToGeminiContents(history, model, opts) {
  const withImage = Boolean(opts && opts.image);
  const contents = [];
  const push = (role, parts) => {
    const clean = parts.filter((p) => p && (p.text !== '' || p.functionCall || p.functionResponse));
    if (!clean.length) return;
    const last = contents[contents.length - 1];
    if (last && last.role === role) last.parts.push(...clean);
    else contents.push({ role, parts: clean });
  };
  // Panggilan tool yang signature-nya tersimpan untuk model ini — hanya
  // ini yang boleh dikirim ulang sebagai functionCall. Gemini 3 menolak
  // functionCall tanpa thoughtSignature dengan 400 ("Function call is
  // missing a thought_signature"), dan model kadang memang tidak
  // mengembalikan signature sama sekali (thinking minimal). Panggilan tanpa
  // signature dihilangkan dari struktur tool; hasilnya disampaikan sebagai
  // teks biasa supaya model tetap bisa menjawab dari hasil pencarian.
  const okCalls = new Set();
  // Bila giliran ini membawa gambar, JANGAN kirim struktur
  // functionCall/functionResponse sama sekali: gambar yang menempel di
  // konten functionResponse (dan signature tool lama dari giliran
  // sebelumnya) adalah tersangka 400 berulang di giliran gambar
  // 2026-12-14. Hasil tool disampaikan sebagai teks biasa — model
  // tetap dapat isinya, gambar menempel aman di konten teks pengguna.
  // Struktur tool juga hanya untuk ronde giliran berjalan (entri di
  // ujung histori); ronde lama selalu jadi teks supaya signature basi
  // tidak ikut terkirim berulang-ulang.
  if (!withImage) {
    history.forEach((m, idx) => {
      if (idx < history.length - 4) return;
      for (const c of (m.tool_calls || [])) {
        const stored = history._geminiSigs && history._geminiSigs[c.id];
        if (stored && stored.model === model && stored.sig) okCalls.add(c.id);
      }
    });
  }
  for (const m of history) {
    if (m.role === 'user') {
      push('user', [{ text: m.content || '' }]);
    } else if (m.role === 'assistant') {
      const parts = [];
      if (m.content) parts.push({ text: m.content });
      for (const c of (m.tool_calls || [])) {
        if (!c.function?.name || !okCalls.has(c.id)) continue;
        let args = {};
        try { args = JSON.parse(c.function.arguments || '{}'); } catch (_) {}
        const part = { functionCall: { name: c.function.name, args } };
        const stored = history._geminiSigs && history._geminiSigs[c.id];
        if (stored && stored.model === model && stored.sig) part.thoughtSignature = stored.sig;
        parts.push(part);
      }
      push('model', parts);
    } else if (m.role === 'tool') {
      let name = '';
      let callId = '';
      for (const mm of history) {
        const found = (mm.tool_calls || []).find((c) => c.id === m.tool_call_id);
        if (found) { name = found.function?.name || ''; callId = found.id; break; }
      }
      if (!name) continue; // hasil tool tanpa panggilan yang cocok: buang
      if (okCalls.has(callId)) {
        push('user', [{ functionResponse: { name, response: { result: m.content || '' } } }]);
      } else {
        // Tanpa signature: sampaikan hasil sebagai teks biasa.
        push('user', [{ text: `Hasil ${name}: ${m.content || ''}` }]);
      }
    }
  }
  while (contents.length && contents[0].role !== 'user') contents.shift();
  if (!contents.length) contents.push({ role: 'user', parts: [{ text: 'Halo' }] });
  return contents;
}

// Skema tool OpenAI (type huruf kecil) -> skema Gemini (type HURUF BESAR).
function _geminiSchema(schema) {
  if (!schema || typeof schema !== 'object') return schema;
  const out = {};
  for (const [k, v] of Object.entries(schema)) {
    if (k === 'type' && typeof v === 'string') out[k] = v.toUpperCase();
    else if (k === 'properties' && v && typeof v === 'object') {
      out[k] = {};
      for (const [pk, pv] of Object.entries(v)) out[k][pk] = _geminiSchema(pv);
    } else if (k === 'items' && v && typeof v === 'object') out[k] = _geminiSchema(v);
    else out[k] = v;
  }
  return out;
}

function geminiTools(ctx) {
  return [{ functionDeclarations: toolsForContext(ctx).map((t) => ({
    name: t.function.name,
    description: t.function.description,
    parameters: _geminiSchema(t.function.parameters),
  })) }];
}

// Satu turn chat via satu model Gemini, cerminan groqChatMaybeSearch:
// maks 2 ronde tool (ronde streaming tanpa onToken — teks ronde tool bukan
// jawaban akhir), lalu jawaban akhir streaming ke HP seperti biasa.
async function geminiChatMaybeSearch(history, onToken, model, image, ctx) {
  if (ctx) { ctx.provider = 'gemini'; if (image && !ctx.image) ctx.image = image; }
  if (image) console.log('[lihat] Gambar dilampirkan ke Gemini (live view/foto).');
  // Gambar dilampirkan ke contents user TERAKHIR giliran ini (pesan
  // pengguna yang baru masuk, atau hasil tool di ronde berikutnya) —
  // history sendiri tidak diubah, jadi gambar tidak pernah tersimpan.
  // ctx.image dibaca ULANG tiap ronde: alat look_and_answer bisa baru
  // mendapatkan frame di tengah giliran, dan ronde berikutnya harus
  // melampirkan frame itu.
  const contentsWithImage = () => {
    const img = (ctx && ctx.image) || image;
    const contents = historyToGeminiContents(history, model, { image: img });
    if (img) {
      // Lampirkan ke pesan pengguna TERAKHIR. Biasanya itu konten terakhir,
      // tapi jawaban lihat dari Live berjalan setelah pengakuan lisan
      // model masuk histori, jadi konten terakhir adalah model dan
      // pertanyaan penggunanya ada satu langkah sebelumnya.
      for (let i = contents.length - 1; i >= 0; i--) {
        if (contents[i].role === 'user' && contents[i].parts.some((pt) => typeof pt.text === 'string')) {
          contents[i].parts.push({ inlineData: { mimeType: 'image/jpeg', data: img } });
          break;
        }
      }
    }
    return contents;
  };
  for (let round = 0; round < 2; round++) {
    const res = await geminiStream(model, {
      systemInstruction: { parts: [{ text: systemPromptNow() }] },
      contents: contentsWithImage(),
      tools: geminiTools(ctx),
      generationConfig: geminiGenerationConfig(model),
    }, null);
    if (!res.functionCalls.length) {
      // Tidak ada tool call — teks ini JAWABAN AKHIRNYA. Kirim sekaligus
      // ke HP (satu chunk) supaya aplikasi menampilkannya.
      if (res.text && onToken) onToken(res.text);
      return res.text;
    }
    // Model memanggil tool: simpan panggilan + hasil ke history (format
    // OpenAI, supaya jalur Groq tetap bisa memakai history yang sama).
    const toolCalls = res.functionCalls.map((fc, i) => ({
      id: `gemini-${Date.now()}-${round}-${i}`,
      type: 'function',
      function: { name: _normToolName(fc.name), arguments: JSON.stringify(fc.args || {}) },
    }));
    history.push({ role: 'assistant', content: res.text || '', tool_calls: toolCalls });
    // Simpan thoughtSignature per tool call (untuk di-echo di request
    // berikut; lihat catatan di atas). Properti sampingan array — tidak
    // ikut terkirim ke Groq.
    if (!history._geminiSigs) history._geminiSigs = {};
    res.functionCalls.forEach((fc, i) => {
      if (fc.thoughtSignature) history._geminiSigs[toolCalls[i].id] = { sig: fc.thoughtSignature, model };
    });
    // Buang entri yang tool call-nya sudah terpotong dari history.
    {
      const live = new Set();
      for (const mm of history) for (const cc of (mm.tool_calls || [])) live.add(cc.id);
      for (const k of Object.keys(history._geminiSigs)) if (!live.has(k)) delete history._geminiSigs[k];
    }
    for (let i = 0; i < res.functionCalls.length; i++) {
      const fc = res.functionCalls[i];
      const result = await runToolCall(toolCalls[i].function.name, fc.args || {}, ctx);
      history.push({ role: 'tool', tool_call_id: toolCalls[i].id, content: result });
    }
    if (history.length > 20) history.splice(0, history.length - 20);
    if (round === 1) break;
  }
  // Ronde tool habis (2x) tapi model masih memanggil tool — jawaban akhir
  // tanpa tool, streaming langsung ke HP seperti biasa.
  const res = await geminiStream(model, {
    systemInstruction: { parts: [{ text: systemPromptNow() }] },
    contents: contentsWithImage(),
    generationConfig: geminiGenerationConfig(model),
  }, onToken);
  if (!res.text && res.functionCalls.length) {
    // Model masih memanggil tool tapi tidak memberi jawaban teks — bukan
    // jawaban; lempar supaya rantai fallback pindah model.
    const err = new Error(`Gemini ${model} tidak memberi jawaban teks (masih memanggil tool).`);
    err.status = 0;
    throw err;
  }
  return res.text;
}

// Jalur chat baru — dipakai runTurn untuk semua turn (teks & suara).
// Rantai: Gemini utama -> Gemini fallback -> Groq (cadangan terakhir).
// Kalau token sudah sempat mengalir ke HP, jangan pindah model — jawaban
// parsial + jawaban baru akan menumpuk di layar aplikasi.
async function chatMaybeSearch(history, onToken, image, ctx) {
  let tokensSent = false;
  const guardedOnToken = (tok) => { tokensSent = true; onToken(tok); };
  if (GEMINI_API_KEY) {
    const models = [GEMINI_MODEL, GEMINI_FALLBACK_MODEL].filter((m, i, a) => m && a.indexOf(m) === i);
    for (const model of models) {
      try {
        const reply = await geminiChatMaybeSearch(history, guardedOnToken, model, image, ctx);
        activeChatModel = model;
        console.log(`[chat] Gemini ${model} menjawab, replyLen=${reply.length}`);
        return reply;
      } catch (e) {
        if (tokensSent) throw e;
        // 401/403 = key salah / tidak diizinkan — pindah model tidak akan
        // menolong, langsung lempar. Semua error lain (400, 404, 429, 500,
        // jaringan, safety filter) -> coba model berikutnya di rantai.
        if (e.status === 401 || e.status === 403) throw e;
        console.error(`Gemini ${model} gagal (${e.status || 'tanpa status'}) — coba model berikutnya:`, e.message);
      }
    }
  }
  if (image || (ctx && (ctx.image || ctx.lookImageAttached))) {
    // Giliran ini membawa gambar, tapi kedua model Gemini gagal
    // menjawabnya (kasus 2026-12-14: 400 berulang di giliran gambar).
    // Groq hanya teks — kalau diteruskan, dia menebak benda dari
    // histori percakapan dan mengulang jawaban lama ("rokok dan
    // pemantik" terus). Jawab jujur saja, jangan pernah menebak benda.
    console.log('[lihat] Gambar giliran ini tidak dijawab Gemini — tidak diteruskan ke Groq teks-saja.');
    return 'Kameranya sudah terbuka, Chandra, tapi saya belum bisa melihat gambarnya dengan jelas saat ini.';
  }
  if (GROQ_API_KEY) {
    // Groq hanya menerima teks — gambar dilepas di sini, jawaban tetap teks.
    if (image) console.log('[lihat] Gambar dilepas — Groq (cadangan teks saja) tidak menerima gambar.');
    const reply = await groqChatMaybeSearch(history, guardedOnToken, ctx);
    activeChatModel = GROQ_LLM_MODEL;
    console.log(`[chat] Groq ${GROQ_LLM_MODEL} menjawab (cadangan terakhir), replyLen=${reply.length}`);
    return reply;
  }
  throw new Error('Tidak ada otak LLM yang tersedia: pasang GEMINI_API_KEY atau GROQ_API_KEY di Environment. Ini bukan demo — tidak ada jawaban lokal.');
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

// Perintah berhenti (mode Panggil 'Nusa'): kalau pesan pengguna DIAWALI salah
// satu frasa ini, Nusa tidak menjawab lewat LLM — dia pamit singkat dan
// aplikasi kembali siaga menunggu panggilan. Dicek di turn teks dan turn suara
// (setelah transkrip Whisper), sebelum runTurn, supaya tidak membakar kuota
// chat/TTS untuk sekadar pamit. "stop musik" / "berhenti lagu" BUKAN perintah
// tidur — itu perintah musik (ditangani aplikasi), jadi dikecualikan.
// "stop rekam" / "berhenti rekam" juga BUKAN perintah tidur — itu perintah
// video (ditangani aplikasi), jadi dikecualikan dengan cara yang sama.
// "berhenti rekam suara" / "stop rekam suara" juga BUKAN tidur — itu
// perintah rekam suara (memo), dikecualikan lewat STOP_VIDEO_RE yang sama
// (cocok dengan "rekam" diikuti word boundary) lalu ditangani handleAudioCommand.
// "berhenti lihat" / "stop lihat" juga BUKAN tidur — itu perintah berhenti
// mode lihat live (live video), dikecualikan lewat STOP_LOOK_RE lalu
// ditangani handleLiveViewCommand.
const STOP_PHRASES = ['stop', 'lanjutkan nanti', 'lanjutkan besok', 'lanjutkan dulu', 'lanjut nanti', 'berhenti', 'udah dulu', 'istirahat dulu', 'nanti lagi', 'lanjut besok', 'cukup dulu'];
const STOP_RE = new RegExp('^(' + STOP_PHRASES.join('|') + ')\\b', 'i');
const STOP_MUSIC_RE = /^(stop|berhenti|udah dulu)\s+(musik|lagu|lagunya)\b/i;
const STOP_VIDEO_RE = /^(stop|berhenti)\s+rekam\b/i;
const STOP_LOOK_RE = /^(stop|berhenti)\s+lihat\b/i;
const STOP_MOTION_RE = /^(stop|berhenti|setop)\s+(?:deteksi|mengawasi|memantau)\b/i;
function isStopCommand(text) {
  const t = String(text || '').trim().replace(/^(?:nusa)[,\s]+/i, '');
  if (STOP_MUSIC_RE.test(t) || STOP_VIDEO_RE.test(t) || STOP_LOOK_RE.test(t) || STOP_MOTION_RE.test(t)) return false;
  return STOP_RE.test(t);
}
// "Berhenti/stop" polos itu ambigu: selagi video/musik jalan (atau
// BARU saja dihentikan, log 2026-12-17 21:05: control_music berhenti
// lalu fragmen "Berhenti." berikutnya menidurkan Nusa) maksudnya
// menghentikan media, BUKAN tidur. Konteks media diingat terpisah
// dari gerbang lirik (yang tetap direset seketika saat media tutup).
function isPlainStopCommand(text) {
  return /^\s*(?:(?:nusa)[,\s]*)?(?:berhenti|berenti|stop|setop)(?:\s+(?:musiknya|lagunya|musik|lagu|videonya|video))?(?:\s+(?:dong|ya|deh))?[.!?…\s]*$/i.test(String(text || ''));
}
function markMediaStopped(ws) { if (ws) ws._lastMediaStopAt = Date.now(); }
function mediaStopContext(ws) {
  if (!ws) return false;
  const now = Date.now();
  return Boolean(ws._musicPlaying || ws._musicQueue ||
    (ws._musicPlayingUntil && now < ws._musicPlayingUntil) ||
    (ws._lastMediaStopAt && now - ws._lastMediaStopAt < 45000) ||
    (ws._lastMediaAudibleAt && now - ws._lastMediaAudibleAt < 45000));
}
const SLEEP_GOODBYE = 'Oke, nanti kabarin aja ya.';
// "Ngobrol dulu" (Chandra 2026-12-17): Nusa diam siaga selagi
// Chandra ngobrol dengan orang lain; panggilan "Nusa" membangunkan
// lagi dan obrolan berlanjut. Bukan tidur: sesi Live tetap hidup.
// Nusa tidak bisa mengenali suara — gerbangnya kata: selagi siaga
// semua ucapan diabaikan kecuali yang menyebut "Nusa".
const STANDBY_RE = /^\s*(?:(?:nusa)[,\s]*)?(?:saya\s+|aku\s+)?(?:mau\s+|pengen\s+|ingin\s+)?(?:ngobrol|ngobrol-ngobrol|bicara|diam|siaga|tunggu)(?:\s+(?:sama|dengan)\s+\S+(?:\s+\S+){0,2})?\s+dulu(?:\s+(?:ya|sebentar|aja|dulu))?[.!?…\s]*$/i;
const STANDBY_ALT_RE = /^\s*(?:(?:nusa)[,\s]*)?(?:(?:diam|siaga)\s+(?:dulu|sebentar|ya)|jangan\s+(?:ikut\s+)?(?:ngobrol|jawab|bicara|menyela)(?:\s+dulu)?|tunggu\s+(?:dulu|sebentar)(?:\s+(?:saya|aku)\s+(?:ngobrol|bicara)(?:\s+\S+){0,3})?|nanti\s+(?:saya|aku)\s+panggil(?:\s+lagi)?|(?:saya|aku)\s+(?:mau\s+)?(?:ngobrol|bicara)\s+(?:sama|dengan)\s+\S+(?:\s+\S+){0,2}\s+dulu)[.!?…\s]*$/i;
// Perintah siaga diam (log 2026-12-18 08:03-08:07: "Sekarang kamu
// diam dulu." / "Diam dulu, matikan musik." / "Kita ngobrol dulu,
// matikan musiknya." dibuang gate lirik selagi musik main — pola
// lama terlalu sempit dan gate jalan sebelum cek siaga). Parser ini
// menerima kata bebas setara + klausa musik di belakangnya, tapi
// pertanyaan/keluhan ("kenapa tidak diam?") BUKAN perintah, dan
// lirik biasa tanpa kata diam/ngobrol-dulu tetap bukan perintah.
// Mengembalikan {stopMusic, nextMusic} atau null.
function parseStandbyCommand(text) {
  const raw = String(text || '').trim();
  if (!raw) return null;
  if (/\?/.test(raw)) return null; // pertanyaan bukan perintah
  const t = raw.toLowerCase().replace(/[!…]+/g, ' ').replace(/\s+/g, ' ').trim().replace(/\.+$/, '');
  if (/\b(kenapa|kok|mengapa)\b/.test(t)) return null;
  if (/\b(tidak|nggak|ngga|gak|belum|jangan)\s+(diam|siaga)\b/.test(t) && !/jangan\s+(ikut\s+)?(ngobrol|jawab|bicara|menyela)/.test(t)) return null;
  const stopMusic = /\b(matikan|hentikan|berhentiin|stop|berhenti)\s+(musik|lagu|video)(nya)?\b/.test(t);
  const nextMusic = /\b(ganti|gantikan)\s+(lagu|musik)(\s+lain)?\b|\blagu\s+lain\b/.test(t);
  // Buang klausa musik di belakang supaya inti perintah dinilai bersih.
  const core = t
    .replace(/[,;]?\s*\b(matikan|hentikan|berhentiin|stop|berhenti)\s+(musik|lagu|video)(nya)?\b/g, '')
    .replace(/[,;]?\s*\b(ganti|gantikan)\s+(lagu|musik)(\s+lain)?\b/g, '')
    .replace(/[,;]+\s*$/g, '').trim();
  const hit = STANDBY_RE.test(core) || STANDBY_ALT_RE.test(core) ||
    /^(?:nusa[,\s]*)?(?:tolong\s+|coba\s+)?(?:sekarang\s+)?(?:kamu\s+)?(?:diam|siaga)(?:\s+(?:dulu|sebentar|ya|dong|aja))*$/.test(core) ||
    /^(?:nusa[,\s]*)?(?:tolong\s+)?(?:berhenti\s+(?:bicara|ngomong|jawab)|jangan\s+(?:bicara|ngomong|jawab|ikut\s+ngobrol|menyela))(?:\s+(?:dulu|sebentar|ya|dong))*$/.test(core) ||
    /^(?:nusa[,\s]*)?(?:kita|saya|aku)\s+(?:mau\s+)?(?:ngobrol|bicara)\s+dulu(?:\s+(?:sama|dengan)\s+.+)?$/.test(core) ||
    /^(?:nusa[,\s]*)?(?:saya|aku)\s+(?:mau\s+)?(?:ngobrol|bicara)\s+(?:sama|dengan)\s+.+\s+dulu$/.test(core) ||
    /^(?:nusa[,\s]*)?(?:ngobrol|bicara)\s+dulu(?:\s+(?:sama|dengan)\s+.+)?$/.test(core) ||
    /^(?:nusa[,\s]*)?(?:diam|siaga)\s+dulu[,\s]+(?:saya|aku)\s+(?:mau\s+)?(?:ngobrol|bicara)(?:\s+.+)?$/.test(core);
  if (!hit) return null;
  return { stopMusic, nextMusic: nextMusic && !stopMusic };
}
function isStandbyCommand(text) {
  return Boolean(parseStandbyCommand(text));
}
// Jalankan klausa musik perintah siaga SEKALI (matikan/ganti lagu),
// langsung ke aplikasi; anti-churn alat model tidak menghalangi
// perintah jelas Chandra ini.
function applyStandbyMusicClause(ws, cmd) {
  if (!cmd || (!cmd.stopMusic && !cmd.nextMusic)) return false;
  const action = cmd.stopMusic ? 'stop' : 'next';
  try { ws.send(JSON.stringify({ type: 'music_control', action })); } catch (_) {}
  if (action === 'stop') { ws._musicPlaying = false; ws._musicPlayingUntil = 0; ws._musicQueue = false; ws._musicAudible = false; ws._musicPendingAt = 0; markMediaStopped(ws); }
  console.log('[siaga] Klausa musik perintah diam:', action);
  return true;
}
function isWakeCall(text) {
  return /\b(?:nusa)\b/i.test(String(text || ''));
}
function nusaStandby(ws, L) {
  return Boolean((L && L.standby) || (ws && ws._nusaStandby));
}
function setNusaStandby(ws, L, on) {
  if (L) L.standby = Boolean(on);
  if (ws) ws._nusaStandby = Boolean(on);
}

// Perintah musik (YouTube/Spotify): kalau pesan pengguna adalah perintah
// memutar musik, server tidak memanggil LLM — langsung minta aplikasi
// membuka pencarian YouTube/Spotify di tab baru. Dicek di turn teks dan
// turn suara (setelah transkrip Whisper), setelah cek perintah berhenti
// dan sebelum runTurn, supaya tidak membakar kuota chat/TTS.
// "stop musik" / "berhenti musik" BUKAN perintah buka musik — itu jatuh
// ke chat biasa (Nusa menjelaskan cara mematikan musiknya).
// "buka musik" / "buka lagu [genre] [di youtube|spotify]" juga perintah
// musik — "buka" saja tanpa kata musik/lagu BUKAN perintah musik
// ("buka kamera" tetap kamera).
const MUSIC_RE = /^\s*(?:nusa[,\s]*)?(?:tolong\s+|coba\s+|boleh\s+|bisa\s+)?(?:putar|putarkan|mainkan|play|nyalakan|hidupkan)\s+(.+?)(?:\s+di\s+(youtube|yt|spotify|sp))?\s*$/i;
const MUSIC_OPEN_RE = /^\s*(?:nusa[,\s]*)?buka\s+(?:musik|lagu)\b(.*)$/i;
const MUSIC_TAIL_RE = /^\s*(.*?)(?:\s+di\s+(youtube|yt|spotify|sp))?\s*$/i;
// "cari lagu [judul]" / "ganti lagu [judul]" selagi lagu berputar
// (keluhan Chandra 2026-12-16: perintah ini tidak dimengerti di tengah
// lagu): cari/ganti + lagu/musik = putar lagu itu. Tanpa judul atau
// "lagu lain" = lagu berikutnya dari antrean (nextIntent).
// Instruksi bebas tonton video (Chandra 2026-12-16: "tonton camping
// terbaru"): tonton/nonton/carikan video [topik] = cari + putar video
// YouTube itu langsung di aplikasi, sama seperti putar lagu.
const VIDEO_WATCH_RE = /^\s*(?:(?:nusa)[,\s]*)?(?:tolong\s+|coba\s+)?(?:tonton|nonton|tontonan|carikan\s+video|cari\s+video|putar\s+video|buka\s+video)\s+(.+?)(?:\s+di\s+(youtube|yt))?\s*$/i;
const MUSIC_REQUEST_RE = /^\s*(?:(?:nusa)[,\s]*)?(?:tolong\s+|coba\s+)?(?:saya\s+|aku\s+)?(?:minta|pengen|ingin|mau|dengarkan|dengerin)\s+(?:lagu|musik)(?:nya)?\s+(.+?)(?:\s+(?:dong|ya|deh))?\s*$/i;
const MUSIC_SEARCH_RE = /^\s*(?:(?:nusa)[,\s]*)?(?:tolong\s+|coba\s+)?(?:cari|carikan|ganti|gantikan|gantiin)\s+(?:lagu|musik)(?:nya)?\b\s*(?:jadi\s+|ke\s+|dengan\s+|sama\s+)?(.*?)(?:\s+di\s+(youtube|yt|spotify|sp))?\s*$/i;
// Hanya perintah JELAS yang boleh memutar/mengganti musik
// (log 2026-12-17 20:25-20:26: keluhan "ganti musiknya sendiri?"
// dibaca parser sebagai perintah ganti lagu "sendiri?", dan
// fragment generik "Putar lagu." mengganti Slank yang baru jalan).
// Keluhan/pertanyaan tentang musik, kata persetujuan polos
// ("boleh"), dan fragment tanpa judul/genre/artis BUKAN perintah
// putar/ganti — itu obrolan biasa yang harus dijawab, bukan
// dieksekusi. Perintah bebas Chandra tetap jalan: "putar lagu
// dangdut koplo", "ganti lagu rhoma irama", "carikan lagu
// akustik", "boleh putar lagu Slank?", "buka musik", "cari lagu
// lain", "ganti lagu" (berikutnya), berhenti/jeda tetap kontrol.
const MUSIC_COMPLAINT_RE = /\b(?:kenapa|mengapa|kok|tiba[- ]?tiba|tanpa\s+(?:saya\s+|aku\s+)?(?:perintah|disuruh|diminta|minta)|(?:nggak|tidak|gak|ndak)\s+ada\s+perintah|(?:musiknya|lagunya|musik|lagu)\s+sendiri|(?:jalan|berubah|ganti|memutar|putar|nyala|hidup)\s+sendiri|sendiri\s*[?])\b/i;
const MUSIC_GENERIC_QUERY_RE = /^(?:lagu|musik|lagunya|musiknya|boleh|sendiri|apa|apaan|apa\s+ya|yang\s+mana|mana|gimana|bagaimana|kenapa|mengapa|kok|siapa|dong|ya|deh|tolong|coba)[.!?…\s]*$/i;
function isMusicComplaintOrQuestion(text) {
  const t = String(text || '').trim();
  if (!t) return false;
  if (MUSIC_COMPLAINT_RE.test(t)) return true;
  // Pertanyaan yang MEMBAHAS musik (bukan meminta diputar):
  // diawali kata tanya, atau "…musik/lagu…?" tanpa kata perintah
  // putar/cari/ganti/buka/minta yang jelas di depannya.
  if (/^(?:apa|apaan|kenapa|mengapa|kok|bagaimana|gimana|siapa|kapan)\b/i.test(t)) return true;
  if (/\?\s*$/.test(t) && /\b(?:musik|lagu)(?:nya)?\b/i.test(t) &&
      !/^\s*(?:(?:nusa)[,\s]*)?(?:tolong\s+|coba\s+|boleh\s+|bisa\s+)?(?:putar|putarkan|mainkan|play|cari|carikan|ganti|gantikan|buka|minta|pengen|ingin|mau|nyalakan|hidupkan)\b/i.test(t)) return true;
  return false;
}
function isGenericMusicFragment(text) {
  const t = String(text || '').trim().replace(/[.!?…\s]+$/g, '');
  // Persetujuan/fragment polos tanpa objek perintah.
  if (/^(?:boleh|oke|ok|ya|iya|sip|siap|putar\s+(?:lagu|musik)(?:nya)?|mainkan\s+(?:lagu|musik)(?:nya)?|play\s+(?:lagu|musik)(?:nya)?)$/i.test(t)) return true;
  return false;
}
function parseMusicCommand(text) {
  const s = String(text || '');
  if (isMusicComplaintOrQuestion(s) || isGenericMusicFragment(s)) return null;
  let query, rawPlatform, o = null;
  const m = MUSIC_RE.exec(s);
  const vm = VIDEO_WATCH_RE.exec(s);
  if (vm) {
    query = (vm[1] || '').trim().replace(/\s+(dong|ya|deh)$/i, '');
    rawPlatform = 'youtube';
    if (!query) return null;
  } else if (m) {
    query = (m[1] || '').trim().replace(/^(lagu|musik)\s+/i, '');
    rawPlatform = (m[2] || '').toLowerCase();
  } else if (MUSIC_SEARCH_RE.test(s)) {
    const sm = MUSIC_SEARCH_RE.exec(s);
    query = (sm[1] || '').trim().replace(/^(lagu|musik)\s+/i, '').replace(/\s+(dong|ya|deh)$/i, '');
    rawPlatform = (sm[2] || '').toLowerCase();
    if (!query || /^(lain|lainnya|baru|berikutnya|next)$/i.test(query)) {
      return { query: 'musik', platform: 'youtube', platformName: 'YouTube',
        url: 'https://www.youtube.com/results?search_query=musik', external: false, nextIntent: true };
    }
  } else if (MUSIC_REQUEST_RE.test(s)) {
    query = (MUSIC_REQUEST_RE.exec(s)[1] || '').trim().replace(/^(lagu|musik)\s+/i, '');
    rawPlatform = '';
    if (!query) return null;
  } else {
    o = MUSIC_OPEN_RE.exec(s);
    if (!o) return null;
    const t = MUSIC_TAIL_RE.exec(o[1] || '');
    query = (t && t[1] ? t[1] : '').trim();
    rawPlatform = (t && t[2] ? t[2] : '').toLowerCase();
  }
  // "Minta lagu apa?" (log 2026-12-17 16:01) adalah pertanyaan,
  // bukan judul: kata tanya polos tidak boleh dicari sebagai lagu.
  // Fragment generik ("Putar lagu.", query "boleh"/"sendiri")
  // juga bukan perintah. Pengecualian hanya perintah eksplisit
  // tanpa judul yang memang jelas maksudnya: "buka musik" atau
  // platform disebut ("putar lagu di spotify").
  query = String(query || '').trim().replace(/[.!?…\s]+$/g, '').replace(/\s+(dong|ya|deh)$/i, '');
  if (MUSIC_GENERIC_QUERY_RE.test(query) || !query) {
    if (!vm && (o || rawPlatform)) query = 'musik';
    else return null;
  }
  if (isMusicComplaintOrQuestion(query)) return null;
  const isSpotify = rawPlatform === 'spotify' || rawPlatform === 'sp';
  const platform = isSpotify ? 'spotify' : 'youtube';
  const platformName = isSpotify ? 'Spotify' : 'YouTube';
  const url = isSpotify
    ? 'https://open.spotify.com/search/' + encodeURIComponent(query)
    : 'https://www.youtube.com/results?search_query=' + encodeURIComponent(query);
  // "buka ... di youtube/spotify" eksplisit = cara lama (tombol).
  // "putar ..." (termasuk "putar ... di youtube") = langsung putar di
  // aplikasi dari YouTube, sesuai perintah Chandra.
  const external = isSpotify || (Boolean(o) && Boolean(rawPlatform));
  return { query, platform, platformName, url, external };
}
function handleMusicCommand(ws, text) {
  const music = parseMusicCommand(text);
  if (!music) return false;
  music.query = correctConversationLiteracy(music.query, text + ' ' + recentConversationContext());
  if (uncertainMusicQuery(music.query, text + ' ' + recentConversationContext())) {
    // Ambigu tanpa konteks gitar: jangan autoplay salah; biarkan jalur
    // obrolan/model menanyakan maksudnya (sound horeg atau Sungha Jung).
    console.log('[gate] Perintah musik ragu (Sungha Jung vs sound horeg) — tidak autoplay:', music.query.slice(0, 60));
    return false;
  }
  // "cari lagu" / "cari lagu lain" tanpa judul selagi ada antrean:
  // lagu berikutnya. Tanpa antrean, cari musik umum seperti biasa.
  if (music.nextIntent && ws._musicQueue) {
    ws.send(JSON.stringify({ type: 'music_control', action: 'next' }));
    ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
    console.log('[musik] Kontrol: next (cari lagu lain)');
    return true;
  }
  if (music.external) {
    ws.send(JSON.stringify({ type: 'open_url', url: music.url, platform: music.platform, text: 'Membuka ' + music.platformName + ': ' + music.query + ' — tinggal ketuk putar ya.' }));
    console.log('[musik] Buka ' + music.platform + ': ' + music.query);
  } else {
    const qNorm2 = speechWords(music.query).join(' ');
    const lastPlay2 = ws._lastPlayMusic;
    if (ws._musicPlaying && lastPlay2 && Date.now() - lastPlay2.at < 20000 && qNorm2 === lastPlay2.q) {
      console.log('[gate] Perintah putar dobel ditolak:', music.query.slice(0, 60));
      ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
      return true;
    }
    ws._lastPlayMusic = { q: qNorm2, at: Date.now() };
    // Langsung cari + putar di aplikasi; state IDLE dikirim sekarang,
    // pesan play_music menyusul begitu hasil pencarian YouTube tiba.
    sendDirectMusic(ws, music.query, false).catch(() => {});
  }
  ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
  return true;
}
// Kontrol musik di aplikasi: jeda/lanjut/berhenti/berikutnya.
// "berhenti musik" BUKAN perintah tidur (isStopCommand mengecualikan).
const MUSIC_CONTROL_RE = new RegExp('^\\s*' + '(?:(?:nusa)(?:\\s*,\\s*|\\s+))?' +
  '(?:(jeda|jedah|pause|tunda|istirahatkan)|(lanjutkan|lanjut|resume|putar lagi)|(berhenti|berenti|berhentiin|stop|matikan|hentikan|setop)|(berikutnya|next|ganti lagu|cari lagu lain|lagu berikutnya|lagu lain))' +
  '\\s*(?:musiknya|lagunya|videonya|musik|lagu|video)?(?:\\s+(?:dong|ya|deh))?[.!?\\s]*$', 'i');
function handleMusicControlCommand(ws, text) {
  const m = MUSIC_CONTROL_RE.exec(String(text || '').trim());
  if (!m) return false;
  // "lanjut" polos tanpa kata musik/lagu bisa berarti lanjut ngobrol:
  // hanya terima bila ada kata musik/lagu atau frasa "putar lagi".
  const t = String(text || '');
  if (m[2] && !/musik|lagu|putar lagi/i.test(t)) return false;
  if (m[1] && !/musik|lagu|jeda|pause/i.test(t)) return false;
  const action = m[1] ? 'pause' : m[2] ? 'resume' : m[3] ? 'stop' : 'next';
  // "Berhenti." polos SELAGI musik jalan = berhenti musik, bukan tidur
  // (log 2026-12-17 05:57: dieksekusi control_music DAN tidur sekaligus).
  if (action === 'stop' && !/musik|lagu|video/i.test(t) && !mediaStopContext(ws)) return false;
  ws.send(JSON.stringify({ type: 'music_control', action }));
  if (action === 'stop') { ws._musicPlaying = false; ws._musicPlayingUntil = 0; ws._musicQueue = false; ws._musicAudible = false; ws._musicPendingAt = 0; markMediaStopped(ws); }
  ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
  console.log('[musik] Kontrol:', action);
  return true;
}

// Awalan nama untuk perintah pendek yang terjangkar penuh: hanya
// "Nusa" (panggilan tunggal sejak 2026-12-17). Varian salah dengar
// nama lama tidak lagi diterima supaya obrolan tentang orang ketiga
// tidak memicu perintah.
const SHORT_NAME_PREFIX = '(?:(?:nusa)(?:\\s*,\\s*|\\s+))?';
const SHORT_COMMAND_END = '(?:\\s+(?:dong|ya|deh))?[.!?\\s]*$';

// Perintah volume suara (permintaan Chandra 2026-12-16: "Bisa saya
// perintahkan ta kecilkan dan besarkan volume atau suara"): jalur regex
// terjangkar penuh untuk frasa persis + alat set_volume untuk kata-kata
// bebas. Slider aplikasi 0-150% bergerak + tersimpan; server melacak
// persen terakhir per koneksi (aplikasi melapor lewat volume_state saat
// tersambung dan tiap slider digeser manual) supaya konfirmasi persennya
// persis. Obrolan biasa yang menyebut suara/volume ("suara kamu bagus",
// "volume hujan deras") BUKAN perintah. "bisukan" tetap tombol bisu
// aplikasi, tidak diubah; "volume nol" = set 0.
const VOLUME_WORD_NUMBERS = { nol: 0, sepuluh: 10, dua: 2, tiga: 3, empat: 4, lima: 5, enam: 6, tujuh: 7, delapan: 8, sembilan: 9 };
function parseVolumeNumberWords(str) {
  const w = String(str || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!w.length) return null;
  if (w.join(' ') === 'seratus lima puluh') return 150;
  if (w[0] === 'seratus') {
    if (w.length === 1) return 100;
    const rest = parseVolumeNumberWords(w.slice(1).join(' '));
    return rest === null ? null : 100 + rest;
  }
  if (w.length === 2 && w[1] === 'puluh' && VOLUME_WORD_NUMBERS[w[0]] >= 2) return VOLUME_WORD_NUMBERS[w[0]] * 10;
  if (w.length === 1 && w[0] in VOLUME_WORD_NUMBERS) return VOLUME_WORD_NUMBERS[w[0]] === 2 ? null : VOLUME_WORD_NUMBERS[w[0]];
  return null;
}
const VOL_NOUN = '(?:volume|volum|volome|polume|folume|suara)(?:nya|mu)?';
const VOL_DOWN_VERB = '(?:kecilkan|kecilin|kecilan|perkecil|pelankan|pelanin|kurangi|kurangin|turunkan|turunin|rendahkan|lirihkan)';
const VOL_UP_VERB = '(?:besarkan|besarin|perbesar|keraskan|kerasin|naikkan|naikin|tingkatkan|gedein|kencangkan|kencangin|tambah(?:kan|in)?)';
const VOL_PREFIX = '^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+|coba\\s+)?';
const VOLUME_DOWN_RE = new RegExp(VOL_PREFIX + '(?:' + VOL_DOWN_VERB + '\\s+' + VOL_NOUN + '|' + VOL_NOUN + '\\s+(?:dikecilkan|dipelankan|dikurangi|diturunkan|turun|kurang|lebih\\s+(?:kecil|pelan))|pelankan|pelanin|kecilkan|kecilin)' + SHORT_COMMAND_END, 'i');
const VOLUME_UP_RE = new RegExp(VOL_PREFIX + '(?:' + VOL_UP_VERB + '\\s+' + VOL_NOUN + '|' + VOL_NOUN + '\\s+(?:dibesarkan|dikeraskan|dinaikkan|naik|lebih\\s+(?:besar|keras))|keraskan|kerasin|besarkan|besarin)' + SHORT_COMMAND_END, 'i');
const VOLUME_SET_RE = new RegExp(VOL_PREFIX + '(?:(?:set|atur|ubah|jadikan|buat)\\s+)?' + VOL_NOUN + '\\s+(?:ke\\s+|jadi\\s+|di\\s+)?(.+?)(?:\\s*(?:persen|%))?' + SHORT_COMMAND_END, 'i');
function volEditDist(a, b) {
  const m = a.length, n = b.length;
  if (Math.abs(m - n) > 2) return 99;
  const d = Array.from({ length: m + 1 }, (_, i) => [i, ...Array(n).fill(0)]);
  for (let j = 0; j <= n; j++) d[0][j] = j;
  for (let i = 1; i <= m; i++) for (let j = 1; j <= n; j++)
    d[i][j] = Math.min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (a[i-1] === b[j-1] ? 0 : 1));
  return d[m][n];
}
const VOL_DOWN_WORDS = ['kecilkan','kecilin','perkecil','pelankan','pelanin','kurangi','turunkan','rendahkan','lirihkan'];
const VOL_UP_WORDS = ['besarkan','besarin','perbesar','keraskan','kerasin','naikkan','tingkatkan','gedein','kencangkan'];
function volFuzzyDir(word) {
  const w = String(word || '').toLowerCase();
  if (w.length < 5) return 0;
  let best = 99, dir = 0;
  for (const x of VOL_DOWN_WORDS) { const d = volEditDist(w, x); if (d < best) { best = d; dir = -20; } }
  for (const x of VOL_UP_WORDS) { const d = volEditDist(w, x); if (d < best) { best = d; dir = 20; } }
  return best <= 2 ? dir : 0;
}
function parseVolumeCommand(text, ctx) {
  const t = String(text || '').trim();
  // Salah dengar terbukti (Chandra 2026-12-16 13:08): bilang "kecilkan
  // volume", transkrip Live menangkapnya "jalan jalan". Ucapan persis
  // itu SAJA (tanpa kalimat lain) selagi musik berputar / baru saja
  // perintah volume = perintah kecilkan volume. "Jalan-jalan" dalam
  // kalimat obrolan jelas tetap obrolan (tidak terjangkar persis).
  if (ctx && (ctx.musicPlaying || ctx.recentVolume) &&
      /^\s*(?:(?:nusa)[\s,]+)?jalan[\s-]+jalan[.!?\s]*$/i.test(t)) {
    return { action: 'delta', value: -20 };
  }
  if (VOLUME_DOWN_RE.test(t)) return { action: 'delta', value: -20 };
  if (VOLUME_UP_RE.test(t)) return { action: 'delta', value: 20 };
  const m = VOLUME_SET_RE.exec(t);
  if (!m) return parseVolumeCommandFuzzy(t);
  const raw = (m[1] || '').trim().toLowerCase();
  if (/^(maksimal|maksimum|penuh|full|paling\\s+(?:keras|besar|kencang))$/.test(raw)) return { action: 'set', value: 150 };
  if (/^(normal|biasa|standar)$/.test(raw)) return { action: 'set', value: 100 };
  if (/^(setengah)$/.test(raw)) return { action: 'set', value: 50 };
  if (/^\d{1,3}$/.test(raw)) return { action: 'set', value: parseInt(raw, 10) };
  const words = parseVolumeNumberWords(raw);
  if (words !== null) return { action: 'set', value: words };
  return parseVolumeCommandFuzzy(t);
}
// Cadangan fuzzy: ucapan pendek terjangkar (<=3 kata inti) yang kata
// kerjanya mirip bunyi perintah volume dan kata bendanya mirip
// volume/suara (mis. "kecilan volum", "besarin polume", "pelankn suara").
function parseVolumeCommandFuzzy(t) {
  const core = String(t || '').toLowerCase().replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/).filter((w) => w && !['nusa','tolong','coba','dong','ya','deh','lagi'].includes(w));
  if (!core.length || core.length > 3) return null;
  const nounLike = (w) => ['volume','volum','suara'].some((x) => volEditDist(w, x) <= 2);
  if (core.length === 1) { const d = volFuzzyDir(core[0]); return d ? { action: 'delta', value: d } : null; }
  const [a, b] = core;
  const d1 = volFuzzyDir(a);
  if (d1 && nounLike(b)) return { action: 'delta', value: d1 };
  const d2 = volFuzzyDir(b);
  if (d2 && nounLike(a)) return { action: 'delta', value: d2 };
  return null;
}
// Terapkan perintah volume: hitung persen baru dari persen terakhir yang
// diketahui server, kirim ke aplikasi (slider bergerak + tersimpan).
// withText = sertakan teks konfirmasi (jalur regex: aplikasi menampilkan
// balon + membacakan di jalur biasa; di Live balon saja, suara Puck yang
// mengakui). Jalur alat tanpa teks: model mengakui dari hasil alat.
function applyVolumeCommand(ws, cmd, withText) {
  const current = isFinite(ws._volumePct) ? ws._volumePct : 100;
  const pct = Math.min(150, Math.max(0, Math.round(cmd.action === 'set' ? cmd.value : current + cmd.value)));
  ws._volumePct = pct;
  ws._lastVolumeCmdAt = Date.now();
  const msg = { type: 'set_volume', percent: pct };
  if (withText) msg.text = 'Volume ' + pct + ' persen, Chandra.';
  ws.send(JSON.stringify(msg));
  console.log('[volume] Volume ->', pct + '%');
  return pct;
}
function handleVolumeCommand(ws, text, opts) {
  const cmd = parseVolumeCommand(text, {
    musicPlaying: Boolean(ws._musicPlaying || (ws._musicPlayingUntil && Date.now() < ws._musicPlayingUntil)),
    recentVolume: Boolean(ws._lastVolumeCmdAt && Date.now() - ws._lastVolumeCmdAt < 120000),
  });
  if (!cmd) return false;
  applyVolumeCommand(ws, cmd, true);
  if (!(opts && opts.live)) ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
  return true;
}

// Perintah kamera (di dalam aplikasi): kalau pesan pengguna adalah perintah
// membuka kamera atau mengambil foto, server tidak memanggil LLM — langsung
// minta aplikasi membuka panel kameranya. Dicek di turn teks dan turn suara
// (setelah transkrip Whisper), setelah cek perintah berhenti dan di samping
// perintah musik, sebelum runTurn. Kalimat biasa yang kebetulan menyebut
// "kamera"/"foto" tanpa kata perintah (mis. "kamera hp saya rusak" atau
// "foto saya rusak") BUKAN perintah — tetap jadi obrolan biasa.
// "buka video" (kata persis Chandra, 2026-12-12) membuka panel kamera;
// "tutup kamera" (kata persis Chandra) menutupnya dan membersihkan frame.
const CAMERA_OPEN_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?buka\\s+(?:kamera|video)' + SHORT_COMMAND_END, 'i');
const CAMERA_CLOSE_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?tutup\\s+kamera' + SHORT_COMMAND_END, 'i');
const CAMERA_PHOTO_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?(?:foto(?:in)?\\s+(?:saya|aku)|ambil\\s+foto)' + SHORT_COMMAND_END, 'i');
const CAMERA_RECORD_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?(?:rekam\\s+video|buat\\s+video)' + SHORT_COMMAND_END, 'i');
const CAMERA_STOP_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?(?:berhenti|stop)\\s+rekam' + SHORT_COMMAND_END, 'i');
// Mengembalikan nama perintah yang dijalankan ('open_camera' dst) atau
// false. opts.live = perintah diucapkan di Mode Live: keluarga kamera
// (buka/tutup kamera, foto) dijalankan TANPA teks pengakuan dan tanpa
// state IDLE — pengakuan lisan Nusa di sesi Live yang terdengar, dan
// sesi tetap hidup. Rekam video juga tanpa teks di Live (teks itu
// dibacakan aplikasi dengan suara browser — suara berubah); sesinya
// ditutup setelah pengakuan Puck, lalu aplikasi menyalakan lagi.
function handleCameraCommand(ws, text, opts) {
  const t = String(text || '').trim();
  const inLive = Boolean(opts && opts.live);
  const say = (msg, keepLive) => {
    if (inLive && keepLive) { ws.send(JSON.stringify({ type: msg.type })); return; }
    ws.send(JSON.stringify(msg));
    ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
  };
  if (CAMERA_OPEN_RE.test(t)) {
    setCameraOpen(ws, true);
    say({ type: 'open_camera', text: 'Membuka kamera — senyum ya.' }, true);
    console.log('[kamera] Buka kamera');
    return 'open_camera';
  }
  if (CAMERA_CLOSE_RE.test(t)) {
    setCameraOpen(ws, false);
    ws._motionDetect = false;
    ws._liveView = false;
    ws._frame = null;
    ws._frameFresh = false;
    ws._frameAt = 0;
    say({ type: 'close_camera', text: 'Baik, kameranya saya tutup.' }, true);
    console.log('[kamera] Tutup kamera');
    return 'close_camera';
  }
  if (CAMERA_PHOTO_RE.test(t)) {
    setCameraOpen(ws, true);
    say({ type: 'take_photo', text: 'Siap, saya foto ya.' }, true);
    console.log('[kamera] Ambil foto');
    return 'take_photo';
  }
  if (CAMERA_RECORD_RE.test(t)) {
    setCameraOpen(ws, true);
    say({ type: 'record_video', text: 'Siap, merekam video ya.' }, true);
    console.log('[kamera] Rekam video');
    return 'record_video';
  }
  if (CAMERA_STOP_RE.test(t)) {
    say({ type: 'stop_record', text: 'Video berhenti, ini hasilnya.' }, true);
    console.log('[kamera] Berhenti rekam');
    return 'stop_record';
  }
  return false;
}

// Perintah rekam suara (memo, seperti aplikasi perekam bawaan HP): kalau
// pesan pengguna adalah perintah merekam/menghentikan rekaman suara, server
// tidak memanggil LLM — langsung minta aplikasi merekam dari mic HP.
// Dicek di turn teks dan turn suara (setelah transkrip Whisper), setelah cek
// perintah berhenti + musik dan SEBELUM perintah kamera, sebelum runTurn.
// URUTAN PENTING: 'berhenti rekam suara' diawali kata berhenti/stop +
// 'rekam', jadi harus dipisahkan dari perintah berhenti video ('berhenti
// rekam') SEBELUM sampai ke kamera — kalau tidak, perintah berhenti rekam
// suara bisa mematikan video, bukan rekaman suara. Hasil rekaman TIDAK
// diunggah ke server (tersimpan di HP saja, seperti foto/video).
// Kalimat biasa yang menyebut "suara"/"rekam" tanpa kata perintah
// (mis. "suara hujan itu menenangkan" atau "rekam jejak") BUKAN perintah
// — tetap jadi obrolan biasa.
const AUDIO_RECORD_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?(?:mulai\\s+)?rekam\\s+suara(?:ku)?' + SHORT_COMMAND_END, 'i');
const AUDIO_STOP_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?(?:berhenti|stop)\\s+rekam\\s+suara' + SHORT_COMMAND_END, 'i');
function handleAudioCommand(ws, text, opts) {
  const t = String(text || '').trim();
  const inLive = Boolean(opts && opts.live);
  // Di Mode Live: tanpa teks pengakuan — aplikasi membacakan teks itu
  // dengan suara browser lokal (suara berubah dari Puck Live);
  // pengakuan lisan model Live yang terdengar.
  const say = (msg) => {
    if (inLive) { ws.send(JSON.stringify({ type: msg.type })); return; }
    ws.send(JSON.stringify(msg));
    ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
  };
  if (AUDIO_RECORD_RE.test(t)) {
    say({ type: 'record_audio', text: 'Siap, merekam suara ya.' });
    console.log('[rekam] Rekam suara');
    return true;
  }
  if (AUDIO_STOP_RE.test(t)) {
    say({ type: 'stop_record_audio', text: 'Rekaman suara berhenti, ini hasilnya.' });
    console.log('[rekam] Berhenti rekam suara');
    return true;
  }
  return false;
}

// Gambar dari aplikasi (frame live / foto): base64 JPEG murni. Terima juga
// awalan data: URL (dilepas di sini). Batasi ukuran supaya satu gambar besar
// tidak membebani memori server (frame 640px JPEG ~40-110KB base64; foto
// 1024px ~100-300KB). Gambar tidak valid diabaikan — frame lama tetap dipakai.
function cleanImageData(data) {
  let d = String(data || '').trim();
  const m = d.match(/^data:image\/[a-zA-Z]+;base64,(.*)$/);
  if (m) d = m[1];
  if (!d || d.length > 1000000 || !/^[A-Za-z0-9+/=]+$/.test(d)) return null;
  return d;
}

// Mode lihat live (ala Ray-Ban Meta, penjelasan hanya saat ditanya):
// 'Nusa, lihat ini' -> aplikasi membuka kamera dan mengirim satu frame
// tiap 3 detik; server menyimpan frame terakhir per koneksi (ws._frame)
// untuk dilampirkan ke giliran chat berikutnya. 'berhenti lihat' -> berhenti.
// Dicek di turn teks dan turn suara (setelah transkrip Whisper), setelah cek
// perintah berhenti + musik + audio dan SEBELUM perintah kamera, sebelum
// runTurn, supaya tidak membakar kuota chat/TTS. 'berhenti rekam' /
// 'berhenti rekam suara' TETAP perintah rekam — regex di sini butuh kata
// 'lihat' setelah berhenti/stop, jadi tidak tertelan.
// 'berhenti lihat' dikecualikan dari perintah tidur lewat STOP_LOOK_RE.
// "lihat kamera" juga memulai lihat (kata persis Chandra, 2026-12-12).
const LIVE_START_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?(?:mulai\\s+)?lihat(?:\\s+(?:ini|kamera))?' + SHORT_COMMAND_END, 'i');
const LIVE_STOP_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+)?(?:berhenti|stop)\\s+lihat' + SHORT_COMMAND_END, 'i');
// Mengembalikan nama perintah yang dijalankan atau false. opts.live =
// diucapkan di Mode Live: mulai/berhenti lihat tidak menutup sesi, jadi
// tanpa teks pengakuan (suara Nusa di Live yang mengakui) dan tanpa
// state IDLE.
function handleLiveViewCommand(ws, text, opts) {
  const t = String(text || '').trim();
  const inLive = Boolean(opts && opts.live);
  const say = (msg) => {
    if (inLive) { ws.send(JSON.stringify({ type: msg.type })); return; }
    ws.send(JSON.stringify(msg));
    ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
  };
  if (LIVE_START_RE.test(t)) {
    setCameraOpen(ws, true);
    ws._liveView = true;
    say({ type: 'start_live_view', text: 'Siap, saya lihat ya.' });
    console.log('[lihat] Mulai lihat');
    return 'start_live_view';
  }
  if (LIVE_STOP_RE.test(t)) {
    ws._motionDetect = false;
    ws._liveView = false;
    ws._frame = null;
    ws._frameFresh = false;
    ws._frameAt = 0;
    say({ type: 'stop_live_view', text: 'Baik, saya berhenti melihat.' });
    console.log('[lihat] Berhenti lihat');
    return 'stop_live_view';
  }
  return false;
}


// Deteksi gerakan/orang/kendaraan/hewan (Chandra 2026-12-18): HANYA
// aktif sesudah perintah Chandra ("deteksi gerakan aktif" dan kata-kata
// bebas setara) selagi kamera terbuka. Kamera terbuka saja TIDAK
// mendeteksi dan TIDAK mengabari apa pun. Perintah berhenti mematikan
// deteksi. Tanpa pengenalan/identifikasi wajah, tanpa menyimpan ciri
// wajah, tanpa mencocokkan internet: aplikasi mendeteksi perubahan
// gambar lokal, server hanya mengklasifikasi kategori
// orang/kendaraan/hewan/gerakan dari satu frame peristiwa.
const MOTION_START_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+|coba\\s+)?(?:' +
  'deteksi\\s+(?:gerakan|orang|kendaraan|hewan)(?:nya)?\\s+(?:aktif|nyala|hidup|mulai|jalan)' +
  '|(?:aktifkan|nyalakan|hidupkan|mulai|jalankan)\\s+(?:mode\\s+)?deteksi(?:\\s+(?:gerakan|orang|kendaraan|hewan))?(?:nya)?' +
  '|(?:awasi|pantau|jaga|perhatikan)\\s+(?:gerakan|orang|kendaraan|hewan|sekitar|kamera)(?:nya)?' +
  '|kabari\\s+(?:saya\\s+|aku\\s+)?(?:kalau|kalo|bila|jika)\\s+ada\\s+(?:gerakan|orang|kendaraan|hewan)(?:\\s+(?:bergerak|lewat|melintas))?' +
  '|mode\\s+deteksi(?:\\s+gerakan)?\\s+(?:aktif|nyala|hidup)' +
  ')(?:\\s+(?:ya|dong|deh|sekarang))?' + SHORT_COMMAND_END, 'i');
const MOTION_STOP_RE = new RegExp('^\\s*' + SHORT_NAME_PREFIX + '(?:tolong\\s+|coba\\s+)?(?:' +
  '(?:berhenti|berenti|stop|setop|matikan|hentikan|nonaktifkan)\\s+(?:mode\\s+)?deteksi(?:\\s+(?:gerakan|orang|kendaraan|hewan))?(?:nya)?' +
  '|deteksi(?:\\s+(?:gerakan|orang|kendaraan|hewan))?(?:nya)?\\s+(?:berhenti|mati|nonaktif|dimatikan)' +
  '|(?:berhenti|stop|setop)\\s+(?:mengawasi|memantau|awasi|pantau)(?:\\s+(?:gerakan|orang|kendaraan|hewan|sekitar))?(?:nya)?' +
  ')(?:\\s+(?:ya|dong|deh|sekarang))?' + SHORT_COMMAND_END, 'i');
function isMotionQuestionOrComplaint(text) {
  const t = String(text || '').trim();
  return /^(?:apa|apaan|kenapa|mengapa|kok|bagaimana|gimana|siapa|kapan)\b/i.test(t) ||
    /\b(?:kenapa|mengapa|kok|tiba[- ]?tiba|sendiri)\b/i.test(t);
}
function handleMotionDetectCommand(ws, text, opts) {
  const t = String(text || '').trim();
  if (!t || isMotionQuestionOrComplaint(t)) return false;
  const inLive = Boolean(opts && opts.live);
  const say = (msg) => {
    if (inLive) { ws.send(JSON.stringify({ type: msg.type })); return; }
    ws.send(JSON.stringify(msg));
    ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
  };
  if (MOTION_STOP_RE.test(t)) {
    ws._motionDetect = false;
    say({ type: 'stop_motion_detect', text: 'Baik, deteksi gerakan saya matikan, Chandra.' });
    console.log('[deteksi] Deteksi gerakan dimatikan');
    return 'stop_motion_detect';
  }
  if (MOTION_START_RE.test(t)) {
    setCameraOpen(ws, true);
    ws._liveView = true;
    ws._motionDetect = true;
    ws._motionLastAnnounceAt = 0;
    ws._motionLastCategory = '';
    say({ type: 'start_motion_detect', text: 'Siap, deteksi gerakan aktif, Chandra. Saya kabari kalau ada gerakan, orang, kendaraan, atau hewan lewat.' });
    console.log('[deteksi] Deteksi gerakan diaktifkan atas perintah Chandra');
    return 'start_motion_detect';
  }
  return false;
}
// Berhenti polos selagi deteksi aktif = matikan deteksi saja (bukan
// tidur). Dipakai jalur Live/teks/suara sebelum aturan berhenti media.
function stopMotionDetectOnly(ws) {
  if (!ws || !ws._motionDetect) return false;
  ws._motionDetect = false;
  try { ws.send(JSON.stringify({ type: 'stop_motion_detect' })); } catch (_) {}
  console.log('[deteksi] Berhenti polos — deteksi gerakan dimatikan, Nusa tetap mendengarkan');
  return true;
}
// Klasifikasi satu frame peristiwa: kategori saja. Model dilarang
// mengenali wajah/identitas; jawaban dibatasi format satu baris dan
// disaring server, jadi nama/ciri wajah tidak pernah diteruskan.
async function classifyMotionFrame(img) {
  if (!GEMINI_API_KEY || !img) return 'gerakan';
  const prompt = 'Gambar kamera ini diambil saat terdeteksi ada gerakan. Jawab HANYA satu baris dengan format persis salah satu: ORANG, KENDARAAN:motor, KENDARAAN:mobil, HEWAN:kucing, HEWAN:anjing, HEWAN:burung, HEWAN:hewan, GERAKAN, TIDAK_JELAS. Pilih kategori benda/orang/hewan yang paling jelas terlihat bergerak atau baru muncul. DILARANG mengenali wajah, menebak nama/identitas orang, atau menyebut ciri wajah. Bila hanya cahaya/bayangan berubah tanpa benda jelas, jawab TIDAK_JELAS.';
  const models = [GEMINI_MODEL, GEMINI_FALLBACK_MODEL].filter((m, i, a) => m && a.indexOf(m) === i);
  for (const model of models) {
    try {
      const res = await geminiStream(model, {
        contents: [{ role: 'user', parts: [{ text: prompt }, { inlineData: { mimeType: 'image/jpeg', data: img } }] }],
        generationConfig: { temperature: 0, maxOutputTokens: 24 },
      }, null);
      const raw = String(res.text || '').trim().toUpperCase();
      const m = raw.match(/\b(ORANG|KENDARAAN|HEWAN|GERAKAN|TIDAK_JELAS)(?::([A-Z]+))?/);
      if (!m) continue;
      if (m[1] === 'TIDAK_JELAS') return '';
      if (m[1] === 'ORANG') return 'orang';
      if (m[1] === 'GERAKAN') return 'gerakan';
      const sub = String(m[2] || '').toLowerCase();
      const allowed = m[1] === 'KENDARAAN'
        ? ['motor', 'mobil', 'sepeda', 'truk', 'bus', 'kendaraan']
        : ['kucing', 'anjing', 'burung', 'ayam', 'kambing', 'sapi', 'hewan'];
      return allowed.includes(sub) ? sub : (m[1] === 'KENDARAAN' ? 'kendaraan' : 'hewan');
    } catch (e) {
      console.error('[deteksi] Klasifikasi frame gagal (' + model + '):', e.message);
    }
  }
  return 'gerakan'; // gerakan lokal terbukti; kabari generik, jangan diam
}
async function handleMotionEvent(ws, img) {
  // Gerbang utama: tanpa perintah aktif, peristiwa apa pun diabaikan
  // total — kamera terbuka saja tidak pernah mengabari.
  if (!ws || !ws._motionDetect || ws._cameraOpen === false) return false;
  const now = Date.now();
  if (ws._motionClassifying) return false;
  if (ws._motionLastEventAt && now - ws._motionLastEventAt < 8000) return false;
  ws._motionLastEventAt = now;
  ws._motionClassifying = true;
  let category = 'gerakan';
  try { category = await classifyMotionFrame(img); }
  finally { ws._motionClassifying = false; }
  if (!category) { console.log('[deteksi] Gerakan tidak jelas (cahaya/bayangan) — tidak dikabari'); return false; }
  if (!ws._motionDetect || ws._cameraOpen === false) return false; // dimatikan selagi klasifikasi
  const at = Date.now();
  const same = ws._motionLastCategory === category;
  if (ws._motionLastAnnounceAt && at - ws._motionLastAnnounceAt < (same ? 45000 : 15000)) {
    console.log('[deteksi] ' + category + ' — jeda anti-spam, belum dikabari lagi');
    return false;
  }
  if (nusaStandby(ws, ws._live)) {
    console.log('[deteksi] ' + category + ' terdeteksi selagi siaga ngobrol dulu — tidak menyela');
    return false;
  }
  ws._motionLastAnnounceAt = at;
  ws._motionLastCategory = category;
  const text = category === 'gerakan' ? 'Chandra, ada gerakan di kamera.' : 'Chandra, ada ' + category + ' lewat.';
  console.log('[deteksi] Kabari Chandra:', text);
  const L = ws._live;
  let spokeViaLive = false;
  if (L && L.active && L.session && L.setupDone && !L.closedByUser) {
    L.systemTurnUntil = Date.now() + 20000;
    try {
      const r = L.session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: '[Info sistem: deteksi gerakan yang diperintah Chandra menangkap peristiwa sekarang. Sampaikan ke Chandra dengan suara singkat dalam bahasa yang sedang berlaku, persis maksud ini: "' + text + '" Jangan menambah nama/identitas orang.]' }] }] });
      if (r && r.catch) r.catch(() => {});
      spokeViaLive = true;
    } catch (_) {}
  }
  if (ws.readyState === 1) {
    ws.send(JSON.stringify({ type: 'motion_alert', text, category, speak: !spokeViaLive }));
  }
  if (!spokeViaLive) { try { await speakReply(ws, text); } catch (_) {} }
  return true;
}

// Pertanyaan lihat ("saya pegang apa?", "ini apa?", "apa itu?") selagi
// kamera terbuka: jawaban WAJIB dari frame yang diambil untuk/sesudah
// pertanyaan ini, bukan frame basi yang sama berulang-ulang (kasus
// 2026-12-14: jawaban benda lama diulang terus). Minta frame segar ke
// aplikasi dan tunggu sebentar; frame yang sama persis dengan jawaban
// lihat sebelumnya tidak dipakai lagi bila frame baru tidak tiba dan
// frame itu sudah tidak segar.
const LOOK_QUESTION_RE = /(pegang apa|yang (saya|aku) pegang|di tangan (saya|aku)|ini apa|apa itu|itu apa|benda apa|barang apa|kamu lihat|lihat ini|\bbaca(kan)?\b|jawab(kan)? (soal|pertanyaan)|soal(nya)? (ini|itu)|tulisan (ini|itu))/i;
// Maksud baca teks/soal: butuh frame resolusi tinggi (1024px) supaya
// tulisan buku terbaca — frame berkala 480/640px terlalu kecil.
const READ_TEXT_RE = /(\bbaca(kan)?\b|jawab(kan)? (soal|pertanyaan)|soal(nya)? (ini|itu)|tulisan (ini|itu))/i;
async function freshLookFrame(ws, hires) {
  const startSeq = ws._frameSeq || 0;
  try { ws.send(JSON.stringify({ type: 'request_frame', hires: !!hires })); } catch (_) {}
  const limit = parseInt(envNusa('LOOK_FRESH_FRAME_TIMEOUT_MS') || '2500', 10) || 2500;
  const t0 = Date.now();
  while (Date.now() - t0 < limit) {
    if (ws.readyState !== 1) return null;
    if ((ws._frameSeq || 0) > startSeq && ws._frame) {
      ws._lastLookFrameSeq = ws._frameSeq;
      return ws._frame;
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  // Frame baru tidak tiba: frame terakhir hanya sah bila masih segar
  // (<5 detik) DAN belum pernah dipakai menjawab pertanyaan lihat.
  if (ws._frame && ws._frameAt && Date.now() - ws._frameAt < 5000 &&
      (ws._frameSeq || 0) !== (ws._lastLookFrameSeq || 0)) {
    ws._lastLookFrameSeq = ws._frameSeq;
    return ws._frame;
  }
  return null;
}

/* Satu turn penuh dari teks pengguna: chat (Gemini gratis, fallback Groq;
   streaming token) -> reply
   -> suara: Google TTS Indonesia (natural, utama) -> Piper WAV (fallback)
   -> flag browser (fallback terakhir). Dipakai turn suara (setelah Whisper)
   dan turn teks — pipeline yang sama, tanpa duplikasi. */
async function runTurn(ws, history, userText, options) {
  learnPronunciationCorrection(userText);
  const opts = options || {};
  if (!opts.skipHistoryPush) {
    history.push({ role: 'user', content: userText });
    if (history.length > 20) history.splice(0, history.length - 20);
  }
  ws.send(JSON.stringify({ type: 'state', state: 'PROCESSING' }));
  // Gambar giliran ini — HANYA untuk request LLM kali ini, TIDAK pernah
  // masuk histori (histori tetap teks saja, seperti tool rounds yang
  // dikecualikan dari penyimpanan): foto segar didahulukan (niat eksplisit
  // "apa yang ada di foto ini?"), lalu frame kamera terakhir. Frame pratinjau
  // yang baru tiba (<20 detik) ikut dilampirkan walau mode lihat belum
  // dimulai, supaya "buka kamera" lalu "ini apa?" langsung bisa dijawab;
  // frame lama di luar mode lihat dibuang agar tidak memakai gambar basi.
  let image = opts.imageOverride || null;
  const isLookQuestion = !image && !ws._frameFresh && LOOK_QUESTION_RE.test(userText) &&
    Boolean(ws._cameraOpen || ws._liveView || ws._frame);
  if (isLookQuestion) {
    image = await freshLookFrame(ws, READ_TEXT_RE.test(userText));
    if (!image) {
      // Tidak ada frame segar untuk pertanyaan ini: jawab jujur, jangan
      // biarkan model menebak benda dari histori percakapan.
      console.log('[lihat] Pertanyaan lihat tanpa frame segar — jawaban jujur, tanpa menebak benda');
      const reply = 'Saya belum bisa melihatnya dengan jelas saat ini, Chandra. Arahkan kameranya sebentar, lalu tanya lagi ya.';
      history.push({ role: 'assistant', content: reply });
      if (history.length > 20) history.splice(0, history.length - 20);
      saveHistory(history);
      ws.send(JSON.stringify({ type: 'reply', text: reply }));
      await speakReply(ws, reply);
      return;
    }
    console.log('[lihat] Frame segar untuk pertanyaan lihat (seq ' + (ws._frameSeq || 0) + ')');
  }
  if (!image && ws._frameFresh && ws._frame) {
    image = ws._frame;
    ws._frameFresh = false;
    if (!ws._liveView) { ws._frame = null; ws._frameAt = 0; }
  } else if (!image && ws._frame && ws._frameAt && Date.now() - ws._frameAt < 20000) {
    // Frame mode lihat pun hanya bila masih segar (<20 detik): frame
    // basi dari kamera yang sudah lama berhenti mengalir tidak boleh
    // dijawab seolah gambar saat ini.
    image = ws._frame;
  } else if (!image && ws._frame && !ws._liveView) {
    ws._frame = null;
    ws._frameAt = 0;
  }
  // Konteks alat untuk giliran ini: eksekusi perangkat paling banyak satu
  // kali, dan frame yang baru didapat look_and_answer menempel di sini
  // supaya ronde model berikutnya melampirkannya.
  const toolCtx = {
    ws, live: false, provider: null, userText,
    image, deviceUsed: false, lookImageAttached: Boolean(opts.lookImageAttached),
    disableDeviceTools: Boolean(opts.disableDeviceTools),
  };
  // Penanda [DIAM]: obrolan orang lain di keramaian tidak dijawab.
  // Token ditahan sampai jelas bukan penanda diam, supaya "[DIAM]"
  // tidak pernah tampil/terdengar di aplikasi.
  let tokenBuffer = '';
  let tokensFlushed = false;
  let diamTail = '';
  const sendToken = (text) => {
    const [send, hold] = splitDiamTail(diamTail + text);
    diamTail = hold;
    if (send) ws.send(JSON.stringify({ type: 'token', text: send }));
  };
  const rawReply = await chatMaybeSearch(history, (tok) => {
    if (tokensFlushed) { sendToken(tok); return; }
    tokenBuffer += tok;
    if (!couldBeDiamMarker(tokenBuffer) && !couldBeGenericRefusal(tokenBuffer)) {
      tokensFlushed = true;
      sendToken(stripGenericRefusal(stripLeadingDiamMarker(tokenBuffer)));
      tokenBuffer = '';
    }
  }, image, toolCtx);
  if (isDiamMarker(rawReply)) {
    console.log('[diam] Ucapan bukan untuk Nusa (keramaian) — tidak dijawab');
    ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
    return;
  }
  if (!tokensFlushed && tokenBuffer && !isGenericRefusal(tokenBuffer)) sendToken(stripGenericRefusal(stripLeadingDiamMarker(tokenBuffer)));
  // Balon final menimpa token streaming di aplikasi, jadi koreksi nama di
  // sini membersihkan tampilan, histori, dan teks yang dibacakan sekaligus.
  const reply = isGenericRefusal(rawReply)
    ? 'Maaf Chandra, tadi saya tersendat dan belum bisa menjawab itu.'
    : stripGenericRefusal(stripDiamMarkers(correctKnownNames(rawReply, userText)));
  history.push({ role: 'assistant', content: reply });
  if (history.length > 20) history.splice(0, history.length - 20);
  saveHistory(history); // simpan supaya ingat antar sesi; gagal simpan tidak mengganggu
  ws.send(JSON.stringify({ type: 'reply', text: reply }));
  await speakReply(ws, reply);
}

// Bacakan satu jawaban lewat rantai suara per bagian (chunking —
// perbaikan kasus "soroti"): jawaban panjang dipecah jadi beberapa
// bagian ≤1000 karakter (splitReplyChunks), tiap bagian disintesis
// terpisah dengan suara Puck lalu dikirim berurutan — aplikasi
// memutarnya berurutan lewat antrean audio, jadi jawaban dibacakan
// sampai habis. Tiap bagian memakai rantai cadangan yang sama
// (Gemini Puck -> Edge GadisNeural -> Google TTS id -> Piper WAV ->
// suara browser). Jawaban pendek tetap 1 bagian = 1 panggilan TTS.
async function speakReply(ws, reply) {
  ws.send(JSON.stringify({ type: 'state', state: 'SPEAKING' }));
  // Respelling pelafalan (Fawait -> Fawa-it) diterapkan SEBELUM chunking
  // supaya nama tidak terpotong di batas 1000 karakter dan semua mesin
  // TTS (Puck/Edge/Google/Piper/browser) menerima bentuk yang sama.
  const chunks = splitReplyChunks(ttsPronunciationText(reply));
  for (let i = 0; i < chunks.length; i++) {
    const part = chunks[i];
    const tag = `TTS bagian ${i + 1}/${chunks.length}`;
    const gtts = await geminiTTS(part);
    if (gtts) {
      ws.send(JSON.stringify({ type: 'audio', format: 'wav', base64: gtts.wav.toString('base64') }));
      console.log(`${tag}: Gemini ${gtts.model} (${gtts.voice}) ${gtts.wav.length} byte`);
      continue;
    }
    let mp3 = await edgeNusaTTS(part);
    if (!mp3) { try { mp3 = await googleIdTTS(part); } catch (e) { console.error('Google TTS gagal:', e.message); } }
    if (mp3) {
      ws.send(JSON.stringify({ type: 'audio', format: 'mp3', base64: mp3.toString('base64') }));
      console.log(`${tag}: Edge/Google ${mp3.length} byte`);
      continue;
    }
    const wav = await piperSpeak(part);
    if (wav) {
      ws.send(JSON.stringify({ type: 'audio', format: 'wav', base64: wav.toString('base64') }));
      console.log(`${tag}: Piper ${wav.length} byte`);
      continue;
    }
    ws.send(JSON.stringify({ type: 'audio', format: 'browser', text: part }));
    console.log(`${tag}: browser`);
  }
  ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
}

// Gemini TTS — suara Puck dari Gemini (pilihan Chandra 2026-12-17:
// suara no. 02 dari contoh yang dikirim, ceria/netral).
// Model 3.8 (migrasi 2026-12-11; model 2.5/3.1 preview pensiun 18 Des 2026)
// mengembalikan WAV lengkap by default; model lama mengembalikan PCM mentah
// 24 kHz 16-bit mono (base64) yang harus dibungkus jadi WAV. Deteksi lewat
// mimeType + header RIFF supaya kedua format tetap jalan.
// Kalau gagal/kuota habis, kembalikan null supaya runTurn jatuh ke Edge.
// Model utama yang 404/400 (sudah dihentikan Google) -> coba model cadangan.
const GEMINI_TTS_VOICES = ['Zephyr', 'Puck', 'Charon', 'Fenrir', 'Leda', 'Orus', 'Aoede', 'Callirrhoe', 'Autonoe', 'Enceladus', 'Iapetus', 'Umbriel', 'Algenib', 'Despina', 'Erinome', 'Laomedeia', 'Achernar', 'Algieba', 'Schedar', 'Gacrux', 'Pulcherrima', 'Achird', 'Zubenelgenubi', 'Vindemiatrix', 'Sulafat', 'Alnilam', 'Rasalgethi', 'Sadachbia', 'Sadaltager'];
function pcmToWav(pcm, sampleRate = 24000) {
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28); // byte rate (sampleRate * 1 ch * 2 byte)
  header.writeUInt16LE(2, 32); // block align
  header.writeUInt16LE(16, 34); // bits per sample
  header.write('data', 36);
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}
// Pecah jawaban panjang jadi beberapa bagian ≤1000 karakter untuk TTS.
// Gemini TTS memotong teks jadi 1000 karakter pertama (kasus "soroti":
// jawaban >1000 karakter hanya dibacakan awalnya, sementara balon teks
// menampilkan jawaban lengkap). Pecah pada batas kalimat dulu, lalu pada
// batas kata — JANGAN pernah memotong di tengah kata. Potongan 1000 karakter
// di dalam geminiTTS tetap dipertahankan sebagai pengaman (teks yang masuk
// ke sana sekarang sudah ≤1000 karakter).
function splitReplyChunks(text, maxLen = 1000) {
  const clean = String(text || '').trim();
  if (!clean) return [];
  if (clean.length <= maxLen) return [clean];
  const sentences = clean.match(/[^.!?]+[.!?]+["')\]]*\s*|[^.!?]+$/g) || [clean];
  const chunks = [];
  let cur = '';
  const flush = () => { if (cur) { chunks.push(cur); cur = ''; } };
  const pushWords = (piece) => {
    for (const w of piece.split(/\s+/)) {
      if (!w) continue;
      // Satu kata yang sendiri melebihi batas (mis. URL sangat panjang):
      // tidak ada batas kata yang bisa dipakai — potong kata itu sendiri
      // supaya tiap bagian tetap ≤ maxLen.
      if (w.length > maxLen) {
        flush();
        for (let s = 0; s < w.length; s += maxLen) chunks.push(w.slice(s, s + maxLen));
        continue;
      }
      if ((cur + ' ' + w).trim().length <= maxLen) cur = (cur + ' ' + w).trim();
      else { flush(); cur = w; }
    }
  };
  for (const s of sentences) {
    const piece = s.trim();
    if (!piece) continue;
    if ((cur + ' ' + piece).trim().length <= maxLen) { cur = (cur + ' ' + piece).trim(); continue; }
    flush();
    if (piece.length <= maxLen) cur = piece; else pushWords(piece);
  }
  flush();
  return chunks.length ? chunks : [clean.slice(0, maxLen)];
}

async function geminiTTS(text, voiceName) {
  if (!GEMINI_API_KEY) return null;
  const voice = GEMINI_TTS_VOICES.includes(voiceName) ? voiceName : GEMINI_TTS_VOICE;
  const clean = String(text || '').trim().slice(0, 1000);
  if (!clean) return null;
  for (let round = 0; round < 2; round++) {
    let n429 = 0; // berapa model yang ditolak 429 di ronde ini
    for (const model of GEMINI_TTS_MODELS) {
      try {
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 60000);
        const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
          method: 'POST',
          signal: ctrl.signal,
          headers: { 'x-goog-api-key': GEMINI_API_KEY, 'Content-Type': 'application/json' },
          body: JSON.stringify({
            contents: [{ parts: [{ text: clean }] }],
            generationConfig: { responseModalities: ['AUDIO'], speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voice } } } },
          }),
        });
        clearTimeout(t);
        if (!r.ok) {
          console.error(`Gemini TTS ${model} gagal:`, r.status);
          // 404/400 (model dihentikan) dan 429 (rate limit) -> coba model
          // berikutnya; kuota bisa berbeda per model, jadi model cadangan
          // kadang berhasil saat model utama ditolak.
          if (r.status === 404 || r.status === 400 || r.status === 429) { if (r.status === 429) n429++; continue; }
          return null;
        }
        const j = await r.json();
        const part = (j.candidates?.[0]?.content?.parts || []).find((p) => p.inlineData?.data);
        if (!part) { console.error(`Gemini TTS ${model}: tidak ada audio`); return null; }
        const raw = Buffer.from(part.inlineData.data, 'base64');
        if (raw.length < 1000) { console.error(`Gemini TTS ${model}: audio kosong`); return null; }
        // 3.8 mengembalikan WAV lengkap; model lama PCM mentah. Deteksi dari
        // mimeType, dengan fallback ke isi byte (RIFF) supaya keduanya jalan.
        const mime = String(part.inlineData.mimeType || '');
        const isWav = mime.startsWith('audio/wav') || raw.slice(0, 4).toString('ascii') === 'RIFF';
        console.log(`Gemini TTS ${model} (${voice}): ${raw.length} byte ${isWav ? 'WAV' : 'PCM'}`);
        return { wav: isWav ? raw : pcmToWav(raw), voice, model };
      } catch (e) { console.error(`Gemini TTS ${model} gagal:`, e.message); return null; }
    }
    // Fail-fast (kasus 19:11: kedua model 429 di setiap giliran — kuota harian
    // habis, bukan transient): kalau SEMUA model ditolak 429 di ronde ini,
    // ronde kedua pasti gagal juga — jangan buang 8 detik + 2 panggilan lagi,
    // langsung serahkan ke fallback Edge/Google. Retry 8 detik hanya bila
    // SEBAGIAN model yang 429 (kemungkinan transient per-menit).
    if (n429 >= GEMINI_TTS_MODELS.length) {
      console.log('[tts] Kedua model Gemini 429 — tanpa retry, langsung fallback Edge/Google.');
      break;
    }
    if (round === 0 && n429 > 0) await new Promise((res) => setTimeout(res, 8000));
    else break;
  }
  return null;
}

// ==================== Mode Live — suara realtime Gemini Live ====================
// Satu sesi WebSocket audio <-> audio ke model gemini-4-live (rilis 2 Des
// 2026; model Live 2.5/2.0 sudah pensiun): mic HP (PCM 16 kHz) masuk,
// suara Nusa (PCM 24 kHz, suara Puck) mengalir keluar, tanpa STT/TTS
// terpisah. Server VAD + barge-in bawaan: pengguna bisa memotong Nusa
// di tengah bicara (serverContent.interrupted -> aplikasi flush playback).
// Jalur turn-based lama (Whisper -> chat -> TTS MP3) TIDAK DIUBAH dan tetap
// jadi cadangan — Live hanya menambah, bukan mengganti.
// SDK: @google/genai (tambah ke package.json: "@google/genai": "^3.9.0";
// butuh >= 3.2.0 + apiVersion 'v1beta'). SDK dimuat MALAS (lazy) supaya
// server tetap jalan tanpa paket itu (Live lalu menolak dengan pesan jelas)
// dan supaya harness bisa menyuntikkan SDK mock lewat global.
// Alat yang sama dengan jalur lama dipakai sebagai function call Live
// (web_search Tavily, cuaca Open-Meteo, maps_place/maps_route — fungsi
// sendiri, karena Maps grounding TIDAK didukung di Live).
// Batas sesi (dokumen resmi Google): koneksi ~10 menit (GoAway +
// resumption), sesi audio ~15 menit (contextWindowCompression), diam 120
// detik menutup sesi (1008). Server menyambung ulang otomatis dengan
// backoff 2/5/10/20 detik lalu tiap 30 detik, tanpa menyerah ke mode
// biasa selama saklar Live nyala (mandat Chandra 2026-12-14).
function loadLiveSDK() {
  // Seam uji: harness (run-server.cjs) menyuntikkan SDK mock ke sini
  // supaya tes tidak memanggil API Google asli.
  if (global.__NUSA_LIVE_SDK) return global.__NUSA_LIVE_SDK;
  try { return require('@google/genai'); } catch (_) { return null; }
}
// Backoff sambung ulang Mode Live: percobaan pertama 0,3 detik (sesi
// yang putus karena diam/GoAway biasanya langsung bisa disambung lagi),
// lalu 2/5/10/20 detik, lalu tiap 30 detik
// TANPA batas percobaan selama saklar Live di aplikasi masih nyala.
// Kasus 2026-12-14: sesi putus 1011 selagi kamera terbuka, reconnect
// cepat 1/2/4 detik semuanya ditolak 1008 (sesi segar pun mati dalam
// hitungan detik), lalu server menyerah ke mode biasa dan suara jadi
// robot (TTS jalur lama habis kuota). Mandat Chandra: Mode Live utama
// dan permanen — pulih sendiri, tidak menyerah, tidak pakai toggling.
// Jeda bisa di-override lewat env hanya untuk harness uji.
const LIVE_RECONNECT_DELAYS = (envNusa('LIVE_RECONNECT_DELAYS_MS') || '300,2000,5000,10000,20000')
  .split(',').map((s) => parseInt(s, 10)).filter((n) => Number.isFinite(n) && n >= 0);
const LIVE_RECONNECT_MAX_DELAY = parseInt(envNusa('LIVE_RECONNECT_MAX_DELAY_MS') || '30000', 10) || 30000;
const LIVE_STABLE_MS = parseInt(envNusa('LIVE_STABLE_MS') || '30000', 10) || 30000;
// Rollover proaktif: Google menutup sesi Live setelah ~120 detik tanpa
// aktivitas bicara (1008) dan koneksi ~10 menit (GoAway). Daripada
// menunggu ditutup lalu tampil "menyambung ulang", server mengganti
// sesi sendiri SEBELUM batas itu saat sedang diam — diam-diam, tanpa
// live_recovering/status, dengan handle resumption + histori, dan
// audio mic selama pergantian dibuffer lalu diputar ke sesi baru.
const LIVE_IDLE_ROLLOVER_MS = parseInt(envNusa('LIVE_IDLE_ROLLOVER_MS') || '100000', 10) || 100000;
const LIVE_AGE_ROLLOVER_MS = parseInt(envNusa('LIVE_AGE_ROLLOVER_MS') || '510000', 10) || 510000;
const LIVE_AUDIO_BUFFER_MAX = 40; // ~4 detik chunk 100 ms
const LIVE_AUDIO_BUFFER_MAX_AGE_MS = 6000;
// Frame berkala yang diteruskan ke sesi Live dibatasi satu per 5 detik
// (aplikasi juga mengirim 5 detik/480px selagi Live nyala): video
// membakar token jauh lebih cepat dari audio dan sesi audio+video
// Google jauh lebih pendek. Frame look_and_answer (force) tidak
// dibatasi — itu satu frame yang memang diminta untuk dijawab.
const LIVE_FRAME_MIN_MS = (() => {
  const n = parseInt(envNusa('LIVE_FRAME_MIN_MS') || '5000', 10);
  return Number.isFinite(n) && n >= 0 ? n : 5000;
})();
function liveReconnectDelay(attempt) {
  return LIVE_RECONNECT_DELAYS[attempt] != null ? LIVE_RECONNECT_DELAYS[attempt] : LIVE_RECONNECT_MAX_DELAY;
}
// Jadwalkan sambung ulang sesi Live dengan backoff. TIDAK PERNAH
// menyerah ke mode biasa selama koneksi aplikasi hidup dan pengguna
// tidak mematikan Live: aplikasi diberi tahu live_recovering (saklar
// tetap nyala, status Bahasa Indonesia), teks diantre untuk sesi Live
// (jalur lama TIDAK menjawab sementara — suaranya berubah), dan begitu
// sesi berhasil percakapan kembali Live sendiri. Penghitung percobaan direset setelah sesi stabil
// >=30 detik (timer di liveSetupReady).
function scheduleLiveReconnect(ws, L, why) {
  if (!ws || !L || L.closedByUser || ws.readyState !== 1) return false;
  if (L.reconnectTimer) return true;
  const delay = liveReconnectDelay(L.reconnects);
  L.reconnects++;
  L.active = false;
  L.connecting = true; // pemulihan tertunda — startLiveSession tidak dobel
  reconnectStats.liveReconnects++;
  console.log(`[live] Sambung ulang #${L.reconnects} (total ${reconnectStats.liveReconnects}) dalam ${delay} ms (${why || 'sesi putus'})`);
  try {
    ws.send(JSON.stringify({
      type: 'live_recovering', attempt: L.reconnects, delayMs: delay,
      message: 'Mode Live terputus — menyambung ulang sendiri…',
    }));
    // Tanpa state PROCESSING: status "Memproses…" yang berkedip tiap
    // putus singkat membuat Nusa terasa sering menyambung ulang.
    // Aplikasi menampilkan status hanya bila belum pulih >6 detik.
  } catch (_) {}
  L.reconnectTimer = setTimeout(() => {
    L.reconnectTimer = null;
    const owner = L.ownerWs || ws;
    if (!owner._live || owner._live !== L || L.closedByUser) return;
    if (owner.readyState !== 1) { L.connecting = false; L.needsReconnect = true; return; }
    L.connecting = true;
    liveConnect(owner, L);
  }, delay);
  return true;
}
// Setelah alat penutup sesi (musik/rekam) dieksekusi di Live, sesi ditutup
// supaya aplikasi kembali ke kontrol turn-based (satu mic, satu
// pemakaian) — tapi tunggu pengakuan lisan Nusa selesai (turnComplete).
// Kalau turnComplete tidak kunjung datang, tutup paksa setelah batas ini.
// Alat keluarga kamera tidak memakai ini: sesinya tetap hidup.
const LIVE_DEVICE_CLOSE_TIMEOUT_MS = parseInt(envNusa('LIVE_DEVICE_CLOSE_TIMEOUT_MS') || '4000', 10) || 4000;
function clearLiveDeviceCloseTimer(L) {
  if (L && L.deviceCloseTimer) { clearTimeout(L.deviceCloseTimer); L.deviceCloseTimer = null; }
}
function scheduleLiveDeviceClose(ws, L) {
  clearLiveDeviceCloseTimer(L);
  L.deviceCloseTimer = setTimeout(() => {
    L.deviceCloseTimer = null;
    if (ws._live === L && L.pendingDeviceClose && !L.closedByUser && ws.readyState === 1) {
      console.log('[live] Pengakuan perintah perangkat tidak selesai — sesi ditutup paksa');
      liveFinalizeTurn(ws);
    }
  }, LIVE_DEVICE_CLOSE_TIMEOUT_MS);
}
// Handle resumption terakhir (per proses, BUKAN per koneksi browser):
// koneksi browser bisa putus lalu tersambung lagi dengan objek ws BARU —
// handle yang tersimpan di ws._live ikut hilang, sehingga sesi Live baru
// tidak pernah bisa resume konteks lama. Simpan di level modul supaya
// sesi Live baru di koneksi baru tetap bisa resume. Handle berlaku 2 jam
// (dokumen Google).
// Reattach sesi Live: WS aplikasi di HP sering putus beberapa menit
// sekali (jaringan/layar mati/proxy) padahal sesi Live ke Google masih
// sehat. Dulu putus WS = sesi Live dibersihkan, lalu sesi baru 7-11
// detik kemudian — terasa "sering menyambung ulang". Sekarang sesi
// ditahan masa tenggang (default 60 detik) berkunci client-id persisten
// dari aplikasi; WS baru dengan client-id sama memasang lagi sesi yang
// sama (konteks utuh, tanpa sesi Google baru).
const LIVE_REATTACH_GRACE_MS = parseInt(envNusa('LIVE_REATTACH_GRACE_MS') || '60000', 10) || 60000;
const liveSessionsByClient = new Map(); // clientId -> L
function detachLiveSession(ws, L) {
  L.detachedAt = Date.now();
  L.detachedWs = ws;
  clearLiveRolloverTimer(L);
  console.log(`[live] WS putus — sesi Live ditahan ${Math.round(LIVE_REATTACH_GRACE_MS / 1000)} dtk untuk reattach`);
  if (L.reattachTimer) clearTimeout(L.reattachTimer);
  L.reattachTimer = setTimeout(() => {
    L.reattachTimer = null;
    if (!L.detachedAt || L.closedByUser) return;
    console.log('[live] Masa tenggang reattach habis — sesi Live ditutup');
    if (L.clientId && liveSessionsByClient.get(L.clientId) === L) liveSessionsByClient.delete(L.clientId);
    const oldWs = L.detachedWs;
    if (oldWs) { oldWs._live = L; liveSavePartialTurn(oldWs); oldWs._live = null; }
    L.closedByUser = true;
    clearLiveDeviceCloseTimer(L);
    if (L.reconnectTimer) clearTimeout(L.reconnectTimer);
    const sess = L.session; L.session = null; L.active = false; L.connecting = false;
    if (sess) { try { const r = sess.close(); if (r && r.catch) r.catch(() => {}); } catch (_) {} }
  }, LIVE_REATTACH_GRACE_MS);
  if (L.reattachTimer.unref) L.reattachTimer.unref();
}
let lastLiveResumptionHandle = null;
let lastLiveResumptionHandleAt = 0;
const LIVE_RESUMPTION_HANDLE_MAX_AGE_MS = 90 * 60 * 1000;
function clearLiveResumptionHandle(L) {
  lastLiveResumptionHandle = null;
  lastLiveResumptionHandleAt = 0;
  if (L) L.resumptionHandle = null;
}
function liveResumptionHandleIsFresh() {
  return Boolean(lastLiveResumptionHandle && lastLiveResumptionHandleAt &&
    Date.now() - lastLiveResumptionHandleAt < LIVE_RESUMPTION_HANDLE_MAX_AGE_MS);
}

// Satu giliran Live selesai (turnComplete, atau interupsi): simpan transkrip
// teksnya ke sharedHistory (audio TIDAK pernah disimpan), kirim balon teks
// ke aplikasi, kembali ke LISTENING. Perintah lokal yang diucapkan di mode
// Live tetap ditangani server seperti turn biasa. Keluarga kamera
// (buka/tutup kamera, lihat, foto) TIDAK menutup sesi — frame kamera
// mengalir masuk ke sesi dan suara Puck tetap hidup (permintaan Chandra
// 2026-12-12). Musik, rekam suara/video, dan berhenti tetap menutup sesi
// supaya aplikasi kembali ke kontrol turn-based. Perintah berhenti TIDAK
// masuk histori, sama seperti jalur turn-based.
// Sinyal hidup sesi Live ke aplikasi: transkrip masuk (termasuk lirik /
// giliran [DIAM]), transkrip/audio model, tool call, dan turnComplete
// semuanya membuktikan sesi Google masih hidup walau Nusa diam.
// Tanpa sinyal ini watchdog aplikasi mengira sesi mati setiap kali
// model diam (mis. [DIAM] untuk lirik saat musik jalan) lalu me-restart
// sesi berulang-ulang, dan perintah Chandra jatuh ke celah restart
// (kasus 2026-12-16 11:47-11:53: restart 11:48:56, 11:50:21, 11:53:13).
// Dithrottle maks 1x/1,5 dtk supaya tidak membanjiri WS.
function sendLiveAlive(ws, L, force) {
  const now = Date.now();
  L.lastServerActivityAt = now;
  if (!force && L.lastAliveSentAt && now - L.lastAliveSentAt < 1500) return;
  L.lastAliveSentAt = now;
  if (ws.readyState === 1) {
    try { ws.send(JSON.stringify({ type: 'live_alive' })); } catch (_) {}
  }
}

// Perintah yang tertanam di transkrip bercampur lirik: saat musik jalan
// transkrip masuk sering berbunyi "[lirik...] Nusa jeda musiknya
// [lirik...]" sehingga regex perintah terjangkar penuh gagal dan model
// menjawab [DIAM] — perintah Chandra hilang. Cari frasa perintah yang
// spesifik (volume/musik) di mana pun dalam giliran; frasanya cukup khas
// sehingga lirik biasa tidak memicunya. Hanya volume + kontrol musik
// (aman & bisa dibatalkan), bukan berhenti tidur/kamera/rekam.
const EMBEDDED_COMMAND_RES = [
  /(?:nusa)?[\s,]*(?:tolong\s+)?(?:kecilkan|kecilin|kecilan|perkecil|pelankan|pelanin|kurangi|turunkan|rendahkan|lirihkan|besarkan|besarin|perbesar|keraskan|kerasin|naikkan|naikin|tingkatkan|gedein|kencangkan)\s+(?:volume|volum|volome|polume|suara)(?:nya|mu)?/i,
  /(?:volume|suara)(?:nya|mu)?\s+(?:ke\s+|jadi\s+|di\s+)?(?:\d{1,3}|maksimal|maksimum|penuh|normal|setengah)(?:\s*persen)?/i,
  /(?:nusa)?[\s,]*(?:jeda|jedah|pause|tunda)\s+(?:musik|lagu)(?:nya)?/i,
  /(?:nusa)?[\s,]*(?:berhenti|berenti|berhentiin|stop|setop|matikan|hentikan)\s+(?:musik|lagu)(?:nya)?/i,
  /(?:nusa)?[\s,]*(?:lanjutkan|putar lagi)\s+(?:musik|lagu)(?:nya)?/i,
  // Cari/ganti/putar lagu tertanam di lirik: judul diambil sampai
  // akhir giliran (maks ~8 kata) — "…cari lagu dangdut koplo…".
  /(?:nusa)?[\s,]*(?:cari|carikan|ganti|gantikan|putar|putarkan|mainkan)\s+(?:lagu|musik)(?:nya)?(?:\s+(?:jadi|ke|dengan))?\s+\S+(?:\s+\S+){0,7}/i,
  /(?:nusa)?[\s,]*(?:cari|carikan|ganti)\s+(?:lagu|musik)(?:nya)?\b/i,
  /(?:nusa)?[\s,]*(?:lagu berikutnya|ganti lagu|cari lagu lain|next lagu)/i,
  /(?:nusa)?[\s,]*(?:tolong\s+)?(?:tonton|nonton|carikan\s+video|cari\s+video)\s+\S+(?:\s+\S+){0,7}/i,
];
function extractEmbeddedLiveCommand(text) {
  const t = String(text || '').replace(/\s+/g, ' ').trim();
  if (!t) return null;
  // Keluhan/pertanyaan/fragment generik bukan perintah putar/ganti
  // (log 2026-12-17: "ganti musiknya sendiri?" tertanam di
  // transkrip lalu diekstrak jadi perintah). Kontrol berhenti/
  // jeda/volume di kalimat yang sama tetap boleh jalan.
  const complaint = isMusicComplaintOrQuestion(t) || isGenericMusicFragment(t);
  for (let i = 0; i < EMBEDDED_COMMAND_RES.length; i++) {
    if (complaint && i >= 5) continue; // pola putar/cari/ganti/tonton
    const m = EMBEDDED_COMMAND_RES[i].exec(t);
    if (!m) continue;
    const cmd = m[0].trim();
    if (i >= 5 && (isMusicComplaintOrQuestion(cmd) || isGenericMusicFragment(cmd) ||
        /\b(?:lagu|musik)(?:nya)?\s+(?:sendiri|boleh)\b/i.test(cmd))) continue;
    return cmd;
  }
  return null;
}

// Ucapan yang jelas ditujukan ke Nusa di tengah musik/lirik:
// "…[lirik] Nusa, jam berapa sekarang [lirik]…" -> bagian dari nama
// Nusa sampai akhir. Dipakai untuk meminta model menjawab ulang
// bila giliran itu ditelan [DIAM] — perintah/pertanyaan UMUM apa pun
// (kamera, catatan, jadwal, obrolan), bukan hanya musik/volume.
function extractAddressedSpeech(text) {
  const t = String(text || '').replace(/\s+/g, ' ').trim();
  const m = /(?:^|\s)(nusa)[\s,]+(.+)$/i.exec(t);
  if (m) {
    const rest = (m[2] || '').trim();
    if (!rest) return 'Nusa';
    if (rest.split(/\s+/).filter(Boolean).length < 1) return null;
    return 'Nusa, ' + rest;
  }
  if (/^(?:nusa)[.!?…\s]*$/i.test(t)) return 'Nusa';
  // Konsep Chandra: bicara langsung dijawab, tanpa memanggil nama
  // dulu — juga di tengah musik. Perintah/pertanyaan jelas tanpa
  // nama ("tolong catat...", "jam berapa sekarang", "apa kabar")
  // yang ditelan [DIAM] diminta jawab ulang; lirik biasa yang
  // tidak diawali kata perintah/pertanyaan tetap diam.
  if (/^(tolong|coba|apa|siapa|kapan|di ?mana|bagaimana|kenapa|berapa|jam berapa|catat|ingatkan|buka|tutup|lihat|foto|rekam|hapus|jadwal|cuaca|berita|halo|hai|hei|assalamualaikum|minta|pengen|ingin|mau|lagu|musik|putar|cari|carikan|ganti|aku|saya)\b/i.test(t) && t.split(/\s+/).length >= 2) return t;
  return null;
}


// Gerbang lirik/gema (keluhan Chandra 2026-12-16 12:55: setelah mic
// diperbaiki Nusa malah terlalu mudah mendengar — lirik lagu dan
// gema suaranya sendiri dari sound Bluetooth dekat mic dianggap
// perintah, dia menyela terus dan memutar lagu dari potongan lirik).
// Selagi musik jalan (atau baru saja jalan / Nusa baru bicara),
// jawaban + alat model DITAHAN sampai ucapan masuk jelas ditujukan
// ke Nusa: menyebut nama "Nusa" atau perintah jelas. Lirik/gema
// dibuang diam-diam di akhir giliran, tanpa balon/histori/alat.
function speechWords(text) {
  return String(text || '').toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
}
function isEchoOfNusa(L, text, opts) {
  const w = speechWords(text);
  if (w.length < 1 || !L) return false;
  const now = Date.now();
  const suspect = Boolean(opts && opts.suspect);
  // Pengakuan pendek Nusa yang bergema ("Iya, Chandra.",
  // "Siap, Chandra. Saya tunggu.") dikenali sebagai pola gema
  // bila baru saja ada audio keluar / giliran tersangka.
  const norm = w.join(' ');
  if ((suspect || (L.modelHeardUntil && now < L.modelHeardUntil + 8000)) &&
      /^(iya|siap|baik|oke|ok|betul|benar) chandra( saya (mendengarkan|tunggu|dengarkan))?$/.test(norm)) return true;
  if (w.length < 2) return false;
  // Teks yang SEDANG diucapkan giliran ini ikut dibandingkan (dulu
  // hanya teks giliran selesai): gema pengakuan musik "Siap, saya
  // putarkan…" masuk mic selagi kalimat itu belum difinalisasi,
  // jadi tidak pernah dikenali dan memicu flush beruntun
  // (log 2026-12-17 18:43-18:45, 10 flush/2 menit).
  const candidates = [];
  if (L.modelText) candidates.push({ text: L.modelText, at: L.lastModelAudioOutAt || L.lastModelAudioAt || now, heardUntil: L.modelHeardUntil || 0 });
  if (Array.isArray(L.recentModelTexts)) candidates.push(...L.recentModelTexts);
  for (const r of candidates) {
    // Jam terdengar, bukan jam finalisasi: gema bisa tiba sampai
    // ~8 dtk sesudah suara selesai terdengar dari speaker.
    const heardUntil = r.heardUntil || (r.at + 6000);
    if (now > heardUntil + 8000) continue;
    const rw = speechWords(r.text);
    if (rw.length < 2) continue;
    const set = new Set(rw);
    const matched = w.filter((x) => set.has(x)).length;
    // Potongan gema pendek cukup bila semua katanya kata Nusa.
    if (matched >= 2 && matched === w.length) return true;
    if (matched >= 3 && matched / w.length >= 0.75) return true;
    // Giliran tersangka (mulai selagi/<=2 dtk sesudah Nusa
    // terdengar): ambang diturunkan, salah dengar sedikit tidak
    // boleh meloloskan gema sebagai ucapan Chandra.
    if (suspect && matched >= 2 && matched / w.length >= 0.6) return true;
  }
  return false;
}
function rememberModelText(L, text) {
  const t = String(text || '').trim();
  if (!L || t.length < 8 || isDiamMarker(t) || containsGenericRefusal(t)) return;
  const now = Date.now();
  L.recentModelTexts = (L.recentModelTexts || []).filter((r) => now < (r.heardUntil || r.at) + 20000);
  L.recentModelTexts.push({ text: t, at: L.lastModelAudioOutAt || now, heardUntil: L.modelHeardUntil || now });
  if (L.recentModelTexts.length > 6) L.recentModelTexts.splice(0, L.recentModelTexts.length - 6);
}
// ---- Lapis 2 karantina giliran tersangka (double-bicara) ----
// Giliran masuk yang mulai selagi Nusa bicara / <=2 dtk sesudah
// suaranya selesai terdengar = tersangka gema speaker. Hanya
// giliran tersangka yang ditahan (teks+audio+alat) sampai
// transkrip masuk dinilai; cek gema DIDAHULUKAN sebelum cek
// "ditujukan/intent" (gema kalimat Nusa sendiri hampir selalu
// mengandung kata saya/mau/lagu). Giliran normal di luar
// jendela gema mengalir segera seperti semula.
function liveEchoWindowNow(L) {
  if (!L) return false;
  if (L.systemTurnUntil && Date.now() < L.systemTurnUntil) return false;
  if (L.speaking) return true;
  return Boolean(L.modelHeardUntil && Date.now() < L.modelHeardUntil + 2000);
}
function markLiveSuspectTurn(ws, L, why) {
  if (!L || L.turnSuspect) return;
  if (L.systemTurnUntil && Date.now() < L.systemTurnUntil) return;
  L.turnSuspect = true;
  L.turnSuspectAt = Date.now();
  console.log(`[echo-quarantine] giliran tersangka (${why || 'jendela gema'}) — teks/audio/alat ditahan sampai transkrip dinilai`);
}
function liveSuspectVerdict(ws, L) {
  if (!L || !L.turnSuspect) return 'clean';
  const text = String(L.suspectUserText || L.userText || '').trim();
  if (!text) return 'wait';
  if (isEchoOfNusa(L, text, { suspect: true })) return 'echo';
  if (isWakeCall(text)) return 'clean';
  if (isAddressedToNusa(text, ws)) return 'clean';
  if (speechWords(text).length >= 3) return 'clean'; // obrolan biasa, bukan gema
  // Ucapan pendek biasa Chandra ("gimana kabarnya", "tes lagi")
  // yang katanya bukan kata Nusa sendiri = bersih, bukan ambigu.
  const w = speechWords(text);
  const candidates = [];
  if (L.modelText) candidates.push(L.modelText);
  if (Array.isArray(L.recentModelTexts)) for (const r of L.recentModelTexts) candidates.push(r.text);
  let maxOverlap = 0;
  for (const c of candidates) {
    const set = new Set(speechWords(c));
    const matched = w.filter((x) => set.has(x)).length;
    if (w.length) maxOverlap = Math.max(maxOverlap, matched / w.length);
  }
  if (maxOverlap < 0.5) return 'clean';
  return 'wait'; // potongan pendek mirip kata Nusa: tunggu transkrip lengkap
}
function liveQuarantineHold(ws, L) {
  return Boolean(L && L.turnSuspect && liveSuspectVerdict(ws, L) !== 'clean');
}
function clearLiveSuspectTurn(L) {
  if (!L) return;
  L.turnSuspect = false;
  L.turnSuspectAt = 0;
  L.suspectUserText = '';
  if (L.suspectTimer) { clearTimeout(L.suspectTimer); L.suspectTimer = null; }
}
function armLiveSuspectTimer(ws, L) {
  if (!L || L.suspectTimer || L.diamFlushed) return;
  L.suspectTimer = setTimeout(() => {
    L.suspectTimer = null;
    if (ws._live !== L || L.diamFlushed) return;
    const verdict = liveSuspectVerdict(ws, L);
    if (verdict === 'echo') {
      console.log('[echo-quarantine] terbukti gema — tidak dilepas, dibuang di akhir giliran');
      return;
    }
    if (verdict === 'clean') { liveFlushHeld(ws, L); return; }
    // Masih ambigu sesudah 1,5 dtk: jangan bunyi/bertindak
    // sendiri; tahan sampai akhir giliran, finalisasi menilai.
    console.log('[echo-quarantine] masih ambigu — tetap ditahan sampai akhir giliran');
  }, 1500);
  if (L.suspectTimer.unref) L.suspectTimer.unref();
}
// Gerbang tidak boleh membuang Chandra di tengah musik (keluhan
// 2026-12-16: minta lagu akustik dibuang/salah dengar). Ucapan yang
// mengandung kata permintaan/topik perintah di mana pun kalimat
// dianggap ditujukan ke Nusa; hanya gema terbukti suara Nusa
// sendiri yang tetap dibuang (isEchoOfNusa di liveGateDrop).
const CLEAR_INTENT_RE = /^(tolong|coba|apa|siapa|kapan|di ?mana|bagaimana|kenapa|berapa|tonton|nonton|carikan|cari|putar|minta|pengen|ingin|mau|lagu|musik|ganti|aku|saya|halo|hai|hei)\b|\b(catat|ingatkan|jadwal|catatan|pengingat|hapus (catatan|jadwal)|buka kamera|tutup kamera|lihat ini|foto saya|rekam (suara|video)|berhenti rekam|jam berapa|cuaca|berita|lagu|musik|akustik|volume|kamera|lokasi saya|minta|pengen|carikan|tolong)\b/i;
function isAddressedToNusa(text, ws) {
  const t = String(text || '').trim();
  if (!t) return false;
  if (/\b(nusa)\b/i.test(t)) return true;
  if (/^(halo|hai|hei|assalamualaikum|tunggu|sebentar|stop|berhenti)\b/i.test(t)) return true; // sapaan / selaan Chandra
  if (extractEmbeddedLiveCommand(t)) return true;
  if (parseVolumeCommand(t, ws ? { musicPlaying: Boolean(ws._musicPlaying || (ws._musicPlayingUntil && Date.now() < ws._musicPlayingUntil)), recentVolume: Boolean(ws._lastVolumeCmdAt && Date.now() - ws._lastVolumeCmdAt < 120000) } : null) || parseMusicCommand(t)) return true;
  if (MUSIC_CONTROL_RE.test(t)) return true;
  if (isStopCommand(t)) return true;
  if (parseStandbyCommand(t)) return true; // perintah diam bukan lirik
  return CLEAR_INTENT_RE.test(t);
}
function liveGateActive(ws, L) {
  const now = Date.now();
  if (L && L.systemTurnUntil && now < L.systemTurnUntil) return false;
  // Musik (termasuk ekor jeda-redam) ATAU Nusa baru saja bicara:
  // gema suaranya sendiri dari speaker Bluetooth dekat mic HP tidak
  // boleh dijawab/ditampilkan (Nusa bicara terus-menerus, teks
  // muncul sendiri — keluhan Chandra 2026-12-16). Ucapan yang jelas
  // ditujukan ke Nusa tetap lolos lewat isAddressedToNusa.
  if (ws._musicPlaying || (ws._musicPlayingUntil && now < ws._musicPlayingUntil)) return true;
  if (L && L.lastModelAudioAt && now - L.lastModelAudioAt < 6000) return true;
  return false;
}
function musicPlayingNow(ws) {
  return Boolean(ws._musicPlaying || (ws._musicPlayingUntil && Date.now() < ws._musicPlayingUntil));
}
// Gerbang lirik hanya aktif bila musik BENAR-BENAR terdengar:
// aplikasi melaporkan pemutar maju (audible) dan masa tenggang
// awal lewat. Dulu state "playing" diklaim sejak perintah putar,
// padahal musik belum/tidak bunyi — pengakuan Nusa sendiri lalu
// diklasifikasikan lirik/gema di tengah musik dan memicu flush
// beruntun (log 2026-12-17 18:43-18:45). Selama belum terdengar,
// musik dibiarkan mulai bunyi dan ucapan dinilai normal.
// Ucapan masuk BARU sejak Nusa mulai bicara giliran ini: perintah
// lama yang memicu jawaban (mis. "putar dj thailand") bukan selaan,
// jadi tidak boleh membuat interupsi gema dianggap Chandra.
function newSpeechSinceSpeaking(L) {
  const full = String((L && L.userText) || '');
  const base = String((L && L.userTextAtSpeakStart) || '');
  return base && full.startsWith(base) ? full.slice(base.length).trim() : full.trim();
}
function musicLyricGateNow(ws) {
  if (!ws._musicPlaying || !ws._musicAudible) return false;
  if (ws._musicAudibleAt && Date.now() - ws._musicAudibleAt < 4000) return false;
  return true;
}
// Latensi (Chandra 2026-12-16 13:41 "responnya lambat"): jawaban
// TIDAK lagi ditahan sampai akhir giliran hanya karena gerbang
// aktif (jendela gema 6 detik setelah Nusa bicara menahan hampir
// semua balasan obrolan biasa — Chandra bicara tanpa menyebut nama,
// jadi tidak "ditujukan" menurut kata kunci). Token+audio mengalir
// SEGERA; hanya ditahan/dibuang bila transkrip masuk SUDAH terbukti
// gema suara Nusa sendiri, atau lirik (musik jalan + transkrip
// sudah masuk + bukan ditujukan ke Nusa) sebelum model mulai
// menjawab. Bila bukti baru muncul belakangan, balon transkrip +
// histori tetap dibuang di liveFinalizeTurn (liveGateDrop).
function liveGateProvenDrop(ws, L) {
  if (L.turnSuspect && liveSuspectVerdict(ws, L) === 'echo') return true;
  const userText = (L.userText || '').trim();
  if (!userText) return false; // belum ada bukti apa-apa: alirkan
  if (isEchoOfNusa(L, userText)) return true;
  if (musicLyricGateNow(ws) && !isAddressedToNusa(userText, ws)) return true;
  return false;
}
function liveGateDrop(ws, L, userText, modelText) {
  if (!userText && !modelText) return false;
  if (L.turnSuspect && liveSuspectVerdict(ws, L) === 'echo') return true;
  // Tersangka yang sampai akhir giliran tetap ambigu (potongan
  // pendek / tanpa transkrip) tidak boleh bunyi sendiri.
  if (L.turnSuspect && liveSuspectVerdict(ws, L) === 'wait' && modelText) return true;
  if (userText && isEchoOfNusa(L, userText)) return true; // gema suara sendiri
  const now = Date.now();
  const music = musicLyricGateNow(ws);
  if (!music) return false; // musik belum terdengar/jendela gema: bukan gema = lolos
  if (userText && isAddressedToNusa(userText, ws)) return false;
  return true; // musik jalan + bukan ditujukan ke Nusa = lirik/gema
}

// Anti balasan dobel: dua giliran model berurutan dengan isi mirip
// (pengakuan sebelum alat + pengakuan sesudah hasil alat, atau
// gema suara sendiri yang dijawab lagi) hanya ditampilkan sekali.
// Mirip = kata-kata tumpang tindih >=60% dari yang lebih pendek,
// dalam 20 detik, dan giliran kedua bukan pertanyaan/perintah baru
// yang jelas dari Chandra (userText kosong, gema, atau perintah
// perangkat yang sama).
function isNearDuplicateReply(L, userText, modelText) {
  if (!L || !modelText || !L.lastReplyText || !L.lastReplyAt) return false;
  if (Date.now() - L.lastReplyAt > 20000) return false;
  const a = speechWords(L.lastReplyText), b = speechWords(modelText);
  if (a.length < 3 || b.length < 3) return false;
  const set = new Set(a);
  const matched = b.filter((x) => set.has(x)).length;
  if (matched / Math.min(a.length, b.length) < 0.6) return false;
  // Balasan sebelumnya terpotong (tanpa tanda akhir) dan yang ini
  // jauh lebih panjang = penyelesaian kalimat, bukan dobel.
  if (b.length > a.length + 2 && !/[.!?…]$/.test(String(L.lastReplyText).trim())) return false;
  const u = String(userText || '').trim();
  if (!u) return true;
  if (isEchoOfNusa(L, u)) return true;
  if (CAMERA_CLOSE_RE.test(u) || CAMERA_OPEN_RE.test(u)) return true;
  return false;
}
// Audio suara Nusa ke aplikasi: biner (0x02 + PCM16 24 kHz) bila
// aplikasi membuktikan mendukungnya (?bin=1), selain itu JSON base64
// seperti semula. PCM-nya persis sama, bungkusnya 25% lebih ringkas
// (hemat data wifi Chandra 2026-12-17, kualitas Puck tidak berubah).
function sendLiveAudioOut(ws, base64Data) {
  // Jam terdengar: durasi PCM 24 kHz yang dikirim + tunda
  // jitter/elemen media/Bluetooth (~1,2 dtk). Dipakai jendela
  // tersangka + pengenalan gema, bukan jam finalisasi.
  try {
    const L = ws._live;
    if (L) {
      const bytes = Math.floor(String(base64Data).length * 3 / 4);
      const durMs = bytes / 2 / 24000 * 1000;
      const now = Date.now();
      L.audioOutUntilWall = Math.max(now, L.audioOutUntilWall || 0) + durMs;
      L.lastModelAudioOutAt = now;
      L.modelHeardUntil = L.audioOutUntilWall + 1200;
    }
  } catch (_) {}
  if (ws._binaryAudio) {
    const pcm = Buffer.from(base64Data, 'base64');
    const frame = Buffer.allocUnsafe(pcm.length + 1);
    frame[0] = 2; pcm.copy(frame, 1);
    ws.send(frame);
  } else {
    ws.send(JSON.stringify({ type: 'live_audio', base64: base64Data }));
  }
}
function liveFinalizeTurn(ws) {
  const L = ws._live;
  if (!L) return;
  if (L.pendingInterrupt) { clearTimeout(L.pendingInterrupt.timer); L.pendingInterrupt = null; }
  if (L.gateHoldTimer) { clearTimeout(L.gateHoldTimer); L.gateHoldTimer = null; }
  L.turnSeq = (L.turnSeq || 0) + 1;
  const userText = correctUserTranscript(L.userText || '');
  let modelText = correctKnownNames((L.modelText || '').trim(), userText);
  const diamTurn = isDiamMarker(modelText);
  const rawRefusalTurn = !diamTurn && isGenericRefusal(modelText);
  if (diamTurn) modelText = '';
  else modelText = stripGenericRefusal(stripDiamMarkers(modelText));
  const heldAudio = L.heldAudio || [];
  const hadActivity = L.speaking || userText || modelText;
  const refusalTurn = rawRefusalTurn;
  const gateDrop = !diamTurn && !refusalTurn && liveGateDrop(ws, L, userText, modelText);
  if (gateDrop && L.turnSuspect) console.log('[echo-quarantine] giliran gema dibuang total (tidak bunyi/tampil/histori/alat):', (userText || modelText).slice(0, 60));
  else if (gateDrop) console.log('[gate] Lirik/gema di tengah musik diabaikan:', (userText || modelText).slice(0, 60));
  const wasSuspect = Boolean(L.turnSuspect);
  const suspectVerdict = wasSuspect ? liveSuspectVerdict(ws, L) : 'clean';
  const standbyCmd = userText ? parseStandbyCommand(userText) : null;
  // Perintah diam jelas Chandra tidak boleh dibuang gate lirik/gema
  // (log 2026-12-18); gema TERBUKTI suara Nusa tetap dibuang total.
  const standbyCommandTurn = Boolean(standbyCmd && suspectVerdict !== 'echo' &&
    !isEchoOfNusa(L, userText, { suspect: wasSuspect }));
  clearLiveSuspectTurn(L);
  L.userText = '';
  L.modelText = '';
  L.speaking = false;
  L.diamFlushed = false;
  L.heldTokens = '';
  L.heldAudio = [];
  L.diamTail = '';
  sendLiveAlive(ws, L, true); // giliran selesai (termasuk [DIAM]) = sesi hidup
  if (diamTurn) console.log('[diam] Giliran Live bukan untuk Nusa — dibuang diam-diam');
  else if (refusalTurn) console.log('[live] Penolakan generik model dibuang — tidak tampil/bunyi/histori');
  else if (nusaStandby(ws, L) && !isWakeCall(userText)) { /* audio siaga dibuang */ }
  else if (gateDrop) { /* audio tertahan lirik/gema dibuang, tidak diputar */ }
  else if (heldAudio.length) {
    for (const data of heldAudio) sendLiveAudioOut(ws, data);
  }
  // Alat perangkat penutup sesi (musik/rekam) sudah dieksekusi di giliran
  // ini: pengakuan lisan baru saja selesai (atau timeout pengaman) —
  // tutup sesi Live dan kembali ke jalur biasa. Regex perintah TIDAK
  // dijalankan lagi di sini, supaya perintah yang sama tidak dieksekusi
  // dua kali. Alat keluarga kamera tidak pernah sampai ke sini: sesinya
  // tetap hidup dan gilirannya difinalisasi normal di bawah.
  // Teks Nusa tetap diingat walau gilirannya dibuang gate: gema
  // pengakuan itulah yang harus dikenali di giliran berikutnya.
  if (!diamTurn && !refusalTurn && modelText) rememberModelText(L, modelText);
  // Perintah deteksi yang jelas dari Chandra tidak boleh ikut terbuang
  // gerbang gema hanya karena pengakuan Nusa mengulang kata perintahnya
  // ("deteksi gerakan aktif" -> "Siap, deteksi gerakan aktif").
  // Giliran tersangka gema terbukti tetap dibuang total.
  const motionCommandTurn = Boolean(userText && !wasSuspect &&
    !isMotionQuestionOrComplaint(userText) &&
    (MOTION_START_RE.test(userText) || MOTION_STOP_RE.test(userText) ||
     (isPlainStopCommand(userText) && ws._motionDetect)));
  if (gateDrop && !motionCommandTurn && !standbyCommandTurn) {
    L.deviceContext = null;
    ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
    return;
  }
  if (refusalTurn && !(nusaStandby(ws, L) && !isWakeCall(userText))) {
    // Sesi Google sudah tercemar konteks penolakan: buang handle
    // resumption, mulai sesi segar (histori bersih dari penolakan),
    // dan antre ulang ucapan Chandra SEKALI supaya dijawab normal
    // Bahasa Indonesia. Kamera yang terbuka dilanjutkan sesi baru
    // (liveSetupReady), jadi Nusa tetap bisa melihat bila ditanya.
    // Penolakan kedua untuk ucapan yang sama tidak diulang lagi
    // (anti putaran): jawab jujur singkat sebagai teks saja.
    const recoveryKey = userText.toLowerCase().replace(/\s+/g, ' ').trim();
    const alreadyRecovered = Boolean(L.refusalRecoveryAt &&
      Date.now() - L.refusalRecoveryAt < 180000);
    L.deviceContext = null;
    if (alreadyRecovered || !userText) {
      if (!userText && Date.now() - (L.refusalEmptyRestartAt || 0) < 180000) {
        ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
        return;
      }
      if (!userText) L.refusalEmptyRestartAt = Date.now();
      if (userText && alreadyRecovered) {
        sharedHistory.push({ role: 'user', content: userText });
        const fallback = 'Maaf Chandra, tadi saya tersendat dan belum bisa menjawab itu.';
        sharedHistory.push({ role: 'assistant', content: fallback });
        if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
        saveHistory(sharedHistory);
        ws.send(JSON.stringify({ type: 'transcript', text: userText }));
        ws.send(JSON.stringify({ type: 'reply', text: fallback }));
        L.lastReplyText = fallback;
        L.lastReplyAt = Date.now();
      }
      if (!userText) {
        clearLiveResumptionHandle(L);
        restartLiveSession(ws, 'penolakan generik model', { silent: true });
      } else {
        // Sudah sekali sesi segar + antre ulang dan masih menolak:
        // jangan restart berputar; pertanyaan berikutnya yang
        // menolak akan memicu pemulihan sesi segar lagi.
        ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      }
      return;
    }
    L.refusalRecoveryKey = recoveryKey;
    L.refusalRecoveryAt = Date.now();
    ws._pendingLiveTexts = ws._pendingLiveTexts || [];
    ws._pendingLiveTexts.push(userText);
    if (ws._pendingLiveTexts.length > 5) ws._pendingLiveTexts.splice(0, ws._pendingLiveTexts.length - 5);
    // Balon transkrip dikirim finalisasi giliran pemulihan (satu kali).
    clearLiveResumptionHandle(L);
    restartLiveSession(ws, 'penolakan generik model — sesi segar', { silent: true });
    return;
  }
  // Siaga "ngobrol dulu": semua ucapan diabaikan total (tidak
  // tampil/bunyi/histori/alat) sampai Chandra memanggil Nusa.
  if (nusaStandby(ws, L) && !isWakeCall(userText)) {
    console.log('[live] Siaga ngobrol dulu — ucapan diabaikan:', userText.slice(0, 40));
    L.deviceContext = null;
    ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
    return;
  }
  if (nusaStandby(ws, L) && isWakeCall(userText)) {
    setNusaStandby(ws, L, false);
    ws.send(JSON.stringify({ type: 'wake' }));
    console.log('[live] Dipanggil Nusa — siaga selesai, lanjut ngobrol');
  }
  if (userText && standbyCmd && standbyCommandTurn) {
    setNusaStandby(ws, L, true);
    L.pendingDeviceClose = false;
    clearLiveDeviceCloseTimer(L);
    if (!(L.deviceContext && L.deviceContext.deviceUsed)) applyStandbyMusicClause(ws, standbyCmd);
    const ack = (!diamTurn && modelText && !refusalTurn)
      ? modelText : 'Siap, saya diam dulu, Chandra.';
    sharedHistory.push({ role: 'user', content: userText });
    sharedHistory.push({ role: 'assistant', content: ack });
    if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
    saveHistory(sharedHistory);
    ws.send(JSON.stringify({ type: 'transcript', text: userText }));
    ws.send(JSON.stringify({ type: 'reply', text: ack }));
    L.lastReplyText = ack;
    L.lastReplyAt = Date.now();
    L.deviceContext = null;
    console.log('[live] Ngobrol dulu — Nusa diam siaga sampai dipanggil');
    ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
    return;
  }
  if (L.pendingDeviceClose) {
    L.pendingDeviceClose = false;
    L.deviceContext = null;
    clearLiveDeviceCloseTimer(L);
    if (userText) sharedHistory.push({ role: 'user', content: userText });
    if (modelText) sharedHistory.push({ role: 'assistant', content: modelText });
    if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
    saveHistory(sharedHistory);
    if (userText) ws.send(JSON.stringify({ type: 'transcript', text: userText }));
    if (modelText) ws.send(JSON.stringify({ type: 'reply', text: modelText }));
    console.log('[live] Perintah perangkat selesai diakui, sesi ditutup:', userText.slice(0, 40));
    stopLiveSession(ws, 'command');
    return;
  }
  let embeddedCmd = null;
  if (userText) {
    // Berhenti/stop selagi musik jalan, atau alat perangkat (control_music)
    // sudah dieksekusi giliran ini, BUKAN perintah tidur: hanya musik yang
    // berhenti, sesi Live tetap hidup mendengarkan (log 2026-12-17 05:57).
    const deviceUsedThisTurn = Boolean(L.deviceContext && L.deviceContext.deviceUsed);
    // Berhenti polos selagi deteksi gerakan aktif = matikan deteksi
    // saja, sesi Live tetap hidup mendengarkan (bukan tidur).
    if (isPlainStopCommand(userText) && ws._motionDetect) {
      stopMotionDetectOnly(ws);
      if (mediaStopContext(ws)) {
        ws.send(JSON.stringify({ type: 'music_control', action: 'stop' }));
        ws._musicPlaying = false; ws._musicPlayingUntil = 0; ws._musicQueue = false;
        ws._musicAudible = false; ws._musicPendingAt = 0; markMediaStopped(ws);
      }
      sharedHistory.push({ role: 'user', content: userText });
      if (modelText && !diamTurn) sharedHistory.push({ role: 'assistant', content: modelText });
      if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
      saveHistory(sharedHistory);
      ws.send(JSON.stringify({ type: 'transcript', text: userText }));
      L.deviceContext = null;
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      return;
    }
    // Berhenti polos selagi media jalan / baru berhenti = stop media
    // saja, sesi Live tetap hidup mendengarkan (bukan tidur).
    if (isPlainStopCommand(userText) && mediaStopContext(ws)) {
      ws.send(JSON.stringify({ type: 'music_control', action: 'stop' }));
      ws._musicPlaying = false; ws._musicPlayingUntil = 0; ws._musicQueue = false;
      ws._musicAudible = false; ws._musicPendingAt = 0; markMediaStopped(ws);
      sharedHistory.push({ role: 'user', content: userText });
      if (modelText && !diamTurn) sharedHistory.push({ role: 'assistant', content: modelText });
      if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
      saveHistory(sharedHistory);
      ws.send(JSON.stringify({ type: 'transcript', text: userText }));
      L.deviceContext = null;
      console.log('[live] Berhenti di konteks media — media saja yang berhenti, Nusa tetap mendengarkan');
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      return;
    }
    if (isStopCommand(userText) && !ws._musicPlaying && !deviceUsedThisTurn) {
      // Tidur = siaga di sesi Live yang SAMA (bukan sesi ditutup):
      // dulu sesi ditutup dan panggilan "Nusa" tidak ada yang
      // mendengar (pendengar wake-word aplikasi tidak jalan selagi
      // saklar Live nyala / SR tidak ada di APK) — Nusa stag.
      // Sekarang gerbang siaga yang sama dengan "ngobrol dulu":
      // semua ucapan diabaikan sampai dipanggil "Nusa", lalu bangun
      // dan ngobrol lagi. Hemat data tetap: hening tidak dikirim.
      setNusaStandby(ws, L, true);
      sharedHistory.push({ role: 'user', content: userText });
      const ack = (!diamTurn && modelText) ? modelText : SLEEP_GOODBYE;
      sharedHistory.push({ role: 'assistant', content: ack });
      if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
      saveHistory(sharedHistory);
      ws.send(JSON.stringify({ type: 'transcript', text: userText }));
      if (diamTurn || !modelText) ws.send(JSON.stringify({ type: 'reply', text: ack }));
      ws.send(JSON.stringify({ type: 'sleep', keepLive: true }));
      console.log('[live] Perintah berhenti (Live) — siaga sampai dipanggil Nusa, sesi tetap hidup:', userText.slice(0, 40));
      L.deviceContext = null;
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      return;
    }
    // Konfirmasi hapus-semua/setel-awal: jalankan, sesi tetap hidup.
    if (handlePendingConfirmation(ws, userText)) {
      if (modelText) { /* pengakuan model tidak perlu dobel */ }
      L.deviceContext = null;
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      return;
    }
    // Musik langsung + kontrol musik: sesi Live TETAP hidup (pemutar di
    // aplikasi). Lewati bila alat model sudah menjalankannya giliran ini.
    const deviceAlreadyUsed = deviceUsedThisTurn;
    // Perintah tertanam di transkrip bercampur lirik (musik jalan):
    // regex terjangkar gagal pada "[lirik] Nusa jeda musiknya", jadi
    // coba juga frasa perintah yang diekstrak dari tengah giliran —
    // termasuk saat model menjawab [DIAM] untuk giliran itu.
    embeddedCmd = deviceAlreadyUsed ? null : extractEmbeddedLiveCommand(userText);
    if (!deviceAlreadyUsed && handleMotionDetectCommand(ws, userText, { live: true })) {
      console.log('[live] Perintah deteksi gerakan di Live, sesi tetap hidup:', userText.slice(0, 40));
      sharedHistory.push({ role: 'user', content: userText });
      if (modelText && !diamTurn) sharedHistory.push({ role: 'assistant', content: modelText });
      if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
      saveHistory(sharedHistory);
      ws.send(JSON.stringify({ type: 'transcript', text: userText }));
      if (modelText && !diamTurn) ws.send(JSON.stringify({ type: 'reply', text: modelText }));
      L.deviceContext = null;
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      return;
    }
    // Balon/histori cukup perintahnya saja, bukan lirik yang ikut tertranskrip.
    const shownCmdText = embeddedCmd || userText;
    // Volume: slider bergerak, sesi Live tetap hidup, pengakuan Puck
    // sudah terdengar; balon persen dikirim aplikasi dari pesan set_volume.
    if (!deviceAlreadyUsed && (handleVolumeCommand(ws, userText, { live: true }) ||
        (embeddedCmd && handleVolumeCommand(ws, embeddedCmd, { live: true })))) {
      console.log('[live] Perintah volume di Live, sesi tetap hidup:', shownCmdText.slice(0, 40));
      sharedHistory.push({ role: 'user', content: shownCmdText });
      if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
      saveHistory(sharedHistory);
      ws.send(JSON.stringify({ type: 'transcript', text: shownCmdText }));
      L.deviceContext = null;
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      return;
    }
    if (!deviceAlreadyUsed && (handleMusicControlCommand(ws, userText) || (embeddedCmd && handleMusicControlCommand(ws, embeddedCmd)) || handleMusicCommand(ws, userText) || (embeddedCmd && handleMusicCommand(ws, embeddedCmd)))) {
      console.log('[live] Perintah musik di Live, sesi tetap hidup:', shownCmdText.slice(0, 40));
      if (shownCmdText) sharedHistory.push({ role: 'user', content: shownCmdText });
      if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
      saveHistory(sharedHistory);
      ws.send(JSON.stringify({ type: 'transcript', text: shownCmdText }));
      L.deviceContext = null;
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      return;
    }
    if (!deviceAlreadyUsed && handleAudioCommand(ws, userText, { live: true })) {
      console.log('[live] Perintah lokal di Live, sesi ditutup:', userText.slice(0, 40));
      stopLiveSession(ws, 'command');
      return;
    }
    // Keluarga kamera: jalankan diam-diam (pengakuan lisan Nusa yang
    // terdengar), sesi tetap hidup, giliran lanjut difinalisasi normal.
    // Rekam video tetap menutup sesi seperti sebelumnya.
    // Alat model sudah menjalankan perintah perangkat giliran ini:
    // regex kamera TIDAK dijalankan lagi (dulu kamera satu-satunya
    // yang tidak dijaga deviceAlreadyUsed, jadi "tutup kamera"
    // dieksekusi dua kali — alat + regex).
    const lv = deviceAlreadyUsed ? false : handleLiveViewCommand(ws, userText, { live: true });
    const cam = (lv || deviceAlreadyUsed) ? false : handleCameraCommand(ws, userText, { live: true });
    if (cam === 'record_video' || cam === 'stop_record') {
      console.log('[live] Perintah rekam video di Live, sesi ditutup:', userText.slice(0, 40));
      stopLiveSession(ws, 'command');
      return;
    }
    if (lv || cam) console.log('[live] Perintah kamera di Live, sesi tetap hidup:', userText.slice(0, 40));
  }
  // Giliran ditelan [DIAM] padahal Chandra jelas bicara ke Nusa
  // (nama disebut) selagi musik jalan / ada perintah tertanam:
  // jangan hilang — minta model menjawab ucapan itu sekarang lewat
  // teks (alat kamera/catatan/jadwal/musik tetap bisa dipanggil
  // model). Sekali per giliran; giliran suntikan ditandai supaya
  // tidak berputar. Lirik murni tanpa nama Nusa tidak memicu ini.
  // Juga sesudah musik BERHENTI (manual/perintah): model kadang masih
  // menjawab [DIAM] karena konteks musik, ucapan Chandra berikutnya
  // tidak boleh hilang (keluhan 2026-12-17). extractAddressedSpeech
  // yang menjaga: hanya ucapan jelas ditujukan ke Nusa yang diselamatkan.
  if (diamTurn && userText && !L.reaskedDiamTurn) {
    const addressed = extractAddressedSpeech(userText);
    if (addressed && L.session && L.active && !L.closedByUser) {
      L.reaskedDiamTurn = true;
      console.log('[live] [DIAM] padahal ditujukan ke Nusa di tengah musik — minta jawab ulang:', addressed.slice(0, 60));
      sharedHistory.push({ role: 'user', content: addressed });
      if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
      saveHistory(sharedHistory);
      ws.send(JSON.stringify({ type: 'transcript', text: addressed }));
      try {
        const r = L.session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: addressed }] }] });
        if (r && r.catch) r.catch(() => {});
      } catch (_) {}
      L.deviceContext = null;
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      return;
    }
  }
  if (!diamTurn) L.reaskedDiamTurn = false;
  if (!diamTurn && modelText && isNearDuplicateReply(L, userText, modelText)) {
    console.log('[live] Balasan dobel dibuang:', modelText.slice(0, 60));
    L.deviceContext = null;
    ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
    return;
  }
  if (!diamTurn && modelText) { L.refusalRecoveryKey = null; L.refusalRecoveryAt = 0; }
  if (!diamTurn && (userText || modelText)) {
    if (userText) sharedHistory.push({ role: 'user', content: userText });
    if (modelText) sharedHistory.push({ role: 'assistant', content: modelText });
    if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
    saveHistory(sharedHistory);
    if (userText) ws.send(JSON.stringify({ type: 'transcript', text: userText }));
    if (modelText) {
      ws.send(JSON.stringify({ type: 'reply', text: modelText }));
      L.lastReplyText = modelText;
      L.lastReplyAt = Date.now();
    }
  }
  // Giliran selesai dengan sesi tetap hidup (termasuk perintah kamera):
  // konteks alat direset supaya penjaga satu-perintah-per-giliran mulai
  // bersih di giliran berikutnya.
  L.deviceContext = null;
  // Baris ini hanya tercapai kalau sesi masih terbuka (perintah berhenti /
  // lokal sudah return lebih awal di atas): selalu beri tahu aplikasi bahwa
  // Nusa kembali MENDENGARKAN — termasuk setelah interupsi tanpa transkrip
  // (hadActivity false). Dulu, giliran tanpa aktivitas tidak mengirim state
  // sama sekali, jadi aplikasi diam tanpa status baru setelah interupsi.
  ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
}

// Riwayat percakapan terakhir sebagai konteks untuk sesi Live BARU.
// Handle resumption Google adalah mekanisme utama (sesi dilanjutkan
// dengan konteksnya), tapi handle bisa belum ada (belum sempat
// diterbitkan), kedaluwarsa (2 jam), atau ditolak — jadi sesi baru
// SELALU diberi transkrip ringkas dari sharedHistory (maks 20 pesan =
// 10 giliran, sama seperti batas lama) di system instruction-nya,
// supaya Nusa tidak lupa percakapan sebelumnya setelah putus-sambung.
// Topik yang diminta dilupakan (mie ayam/kacamata/dll) ikut disaring
// seperti loadHistory. Hanya teks; audio tidak pernah disimpan.
function liveHistoryContext() {
  const turns = persistableHistory(sharedHistory).filter((m) => !mentionsForgottenTopic(m));
  if (!turns.length) return '';
  const lines = turns.map((m) => {
    const t = String(m.content || '').replace(/\s+/g, ' ').trim().slice(0, 400);
    return (m.role === 'user' ? 'Chandra: ' : 'Nusa: ') + t;
  });
  let block = '\n\n[Riwayat percakapan sebelumnya — untuk konteks saja, JANGAN dijawab ulang atau diulangi:]\n' + lines.join('\n');
  if (block.length > 4000) block = block.slice(0, 4000);
  return block;
}

// Simpan giliran Live yang sedang berjalan (parsial) ke sharedHistory.
// Dipakai saat sesi ditutup/di-restart mendadak — liveFinalizeTurn
// hanya jalan saat turnComplete/interupsi, jadi tanpa ini ucapan yang
// sudah masuk tapi belum difinalisasi akan hilang saat putus. Perintah
// berhenti tidak disimpan (sama seperti liveFinalizeTurn). Idempotent:
// buffer dikosongkan setelah disimpan, jadi pemanggilan kedua tidak
// menyimpan ganda.
function liveSavePartialTurn(ws) {
  const L = ws._live;
  if (!L) return;
  const userText = correctUserTranscript(L.userText || '');
  const modelText = stripGenericRefusal(stripDiamMarkers(correctKnownNames((L.modelText || '').trim(), userText)));
  L.userText = '';
  L.modelText = '';
  L.speaking = false;
  L.diamFlushed = false;
  L.heldTokens = '';
  L.heldAudio = [];
  L.diamTail = '';
  const suspectEcho = Boolean(L.turnSuspect && liveSuspectVerdict(ws, L) !== 'clean');
  clearLiveSuspectTurn(L);
  if (suspectEcho) { console.log('[echo-quarantine] giliran parsial gema tidak disimpan ke histori'); return; }
  if (isDiamMarker(modelText)) return;
  if (!userText && !modelText) return;
  if (userText && isStopCommand(userText)) return;
  if (userText) sharedHistory.push({ role: 'user', content: userText });
  if (modelText) sharedHistory.push({ role: 'assistant', content: modelText });
  if (sharedHistory.length > 20) sharedHistory.splice(0, sharedHistory.length - 20);
  saveHistory(sharedHistory);
  console.log('[live] Giliran parsial disimpan ke histori');
}

// Satu pesan dari sesi Live API: audio model, transkrip, tool call,
// interupsi, GoAway, resumption. Transkrip masuk bertahap (incremental):
// inputTranscription = ucapan pengguna, outputTranscription = ucapan Nusa
// (dikirim juga sebagai 'token' supaya balonnya mengalir seperti biasa).
// Untuk modality AUDIO, bagian modelTurn berisi inlineData (audio); bagian
// teks di sana tidak diharapkan — kalau ada, tetap diteruskan sebagai token.
// Penahan penanda [DIAM] di Live: token transkrip + audio awal giliran
// ditahan sampai jelas bukan penanda diam, supaya "[DIAM]" tidak pernah
// tampil/terdengar di aplikasi. Begitu jelas jawaban sungguhan, yang
// ditahan dikirim berurutan; giliran penanda dibuang di liveFinalizeTurn.
function liveFlushHeld(ws, L) {
  if (L.diamFlushed) return;
  if (L.gateHoldTimer) { clearTimeout(L.gateHoldTimer); L.gateHoldTimer = null; }
  if (L.suspectTimer) { clearTimeout(L.suspectTimer); L.suspectTimer = null; }
  L.diamFlushed = true;
  const [t, tail] = splitDiamTail(stripGenericRefusal(stripLeadingDiamMarker(L.heldTokens || '')));
  L.diamTail = tail;
  L.heldTokens = '';
  if (t) ws.send(JSON.stringify({ type: 'token', text: t }));
  const aud = L.heldAudio || [];
  L.heldAudio = [];
  if (aud.length && !L.speaking) {
    L.speaking = true;
    ws.send(JSON.stringify({ type: 'state', state: 'SPEAKING' }));
  }
  for (const data of aud) sendLiveAudioOut(ws, data);
}
// Batas tahan gerbang 2,5 dtk untuk teks DAN audio: aliran tidak
// boleh berhenti menunggu akhir giliran. Lepas bila teks terbukti
// bukan [DIAM]/refusal, atau audio tertahan sudah panjang
// (>~1,5 dtk = ucapan sungguhan, bukan penanda diam pendek)
// walau transkrip keluar telat/tidak tiba. Standby tanpa
// panggilan "Nusa" tetap ditahan.
function armLiveGateHoldTimer(ws, L) {
  if (L.gateHoldTimer || L.diamFlushed) return;
  L.gateHoldTimer = setTimeout(() => {
    L.gateHoldTimer = null;
    if (ws._live !== L || L.diamFlushed) return;
    if (nusaStandby(ws, L) && !isWakeCall(L.userText)) return;
    // Timer TIDAK boleh melepas gema terbukti / giliran tersangka
    // yang belum bersih (bug perbaikan sebelumnya).
    if (liveGateProvenDrop(ws, L) || liveQuarantineHold(ws, L)) {
      console.log('[echo-quarantine] timer pelepas tidak melepas gema/tersangka');
      armLiveSuspectTimer(ws, L);
      return;
    }
    const held = L.heldTokens || '';
    const heldAudioChars = (L.heldAudio || []).reduce((n, d) => n + String(d).length, 0);
    if ((!couldBeDiamMarker(held) && !couldBeGenericRefusal(held)) || heldAudioChars > 96000) {
      liveFlushHeld(ws, L);
    }
  }, 2500);
  if (L.gateHoldTimer.unref) L.gateHoldTimer.unref();
}
function liveHoldModelText(ws, L, t) {
  L.modelText += t;
  if (L.diamFlushed) {
    const [send, hold] = splitDiamTail((L.diamTail || '') + t);
    L.diamTail = hold;
    if (send) ws.send(JSON.stringify({ type: 'token', text: send }));
    return;
  }
  L.heldTokens = (L.heldTokens || '') + t;
  // Karantina tersangka + gerbang lirik/gema: token ditahan
  // sampai transkrip membuktikan bukan gema; selain itu mengalir.
  if (liveQuarantineHold(ws, L)) {
    armLiveSuspectTimer(ws, L);
    return;
  }
  if (liveGateProvenDrop(ws, L)) {
    armLiveGateHoldTimer(ws, L);
    return;
  }
  if (nusaStandby(ws, L) && !isWakeCall(L.userText)) return;
  if (!couldBeDiamMarker(L.heldTokens) && !couldBeGenericRefusal(L.heldTokens)) liveFlushHeld(ws, L);
}
function handleLiveMessage(ws, msg) {
  const L = ws._live;
  if (!L || !msg || typeof msg !== 'object') return;
  if (msg.setupComplete) {
    L.setupDone = true;
    console.log('[live] Setup sesi selesai');
    // live_ready + frame kamera baru boleh jalan SETELAH setup selesai
    // (bukan saat soket terbuka): audio/frame sebelum setupComplete
    // membuat Google menutup sesi sambung ulang dengan 1008.
    if (L.session) liveSetupReady(ws, L);
    else L.setupReadyPending = true; // sesi SDK belum terpasang di L
    return;
  }
  if (msg.sessionResumptionUpdate && msg.sessionResumptionUpdate.newHandle) {
    L.resumptionHandle = msg.sessionResumptionUpdate.newHandle;
    lastLiveResumptionHandle = L.resumptionHandle; // simpan per proses — selamat dari putusnya WS browser
    lastLiveResumptionHandleAt = Date.now();
    return;
  }
  if (msg.goAway) {
    console.log('[live] GoAway, sisa waktu:', msg.goAway.timeLeft || '-');
    L.goAway = true; // sesi akan ditutup server; onclose menyambung ulang
    return;
  }
  if (msg.toolCall && Array.isArray(msg.toolCall.functionCalls)) {
    L.lastActivityAt = Date.now();
    sendLiveAlive(ws, L); // tool call = sesi hidup, watchdog jangan restart
    // Alat dijalankan lewat runToolCall yang sama dengan jalur lama
    // (Tavily/cuaca/maps); hasilnya dikirim balik sebagai FunctionResponse.
    // Live TIDAK menangani hasil tool otomatis — wajib manual (dokumen
    // resmi). Penjaga epoch: tool butuh waktu (Tavily bisa >1 detik); kalau
    // pengguna keburu memotong / sesi keburu diganti selama tool jalan,
    // FunctionResponse basi itu TIDAK BOLEH dikirim ke giliran baru — sesi
    // Live menolak respons yang tidak cocok dengan giliran berjalan dan
    // sesinya macet diam. Jadi catat sesi + waktu pemanggilan, dan lepas
    // hasilnya kalau sesi sudah berganti atau sudah ada interupsi sesudahnya.
    const sessionAtCall = L.session;
    const callAt = Date.now();
    const standbyAtCall = nusaStandby(ws, L) && !isWakeCall(L.userText);
    const standbyCmdAtCall = Boolean(parseStandbyCommand(L.userText || ''));
    // Alat dari giliran tersangka gema (di luar musik pun) wajib
    // karantina: web_search jalan sendiri 2026-12-17 20:02.
    if (liveEchoWindowNow(L) && !isWakeCall(L.userText)) markLiveSuspectTurn(ws, L, 'alat di jendela gema');
    const turnSeqAtCall = L.turnSeq || 0;
    // Konteks alat per giliran Live: penjaga satu perintah perangkat;
    // liveSession dipakai look_and_answer untuk menunggu frame masuk ke
    // sesi yang sama.
    if (!L.deviceContext) {
      L.deviceContext = {
        ws, live: true, liveSession: L, provider: 'live', userText: (L.userText || '').trim(),
        image: null, deviceUsed: false, lookImageAttached: false,
        disableDeviceTools: false,
      };
    }
    const toolCtx = L.deviceContext;
    if (!toolCtx.userText) toolCtx.userText = (L.userText || '').trim();
    // Model sudah bicara di giliran ini sebelum memanggil alat =
    // pengakuan sudah terucap; hasil alat tidak boleh memicu
    // pengakuan kedua (balasan dobel/tiga kali).
    if ((L.modelText || '').trim()) toolCtx.ackAlreadySpoken = true;
    (async () => {
      // Gerbang lirik untuk alat: HANYA selagi musik jalan, alat
      // hanya jalan bila ucapan jelas ditujukan ke Nusa. Transkrip
      // masuk bisa telat dari tool call, jadi tunggu sebentar lalu
      // nilai. Di luar musik (termasuk jendela gema setelah Nusa
      // bicara) alat jalan segera tanpa tunggu 700 ms.
      if ((musicLyricGateNow(ws) && !isAddressedToNusa(L.userText)) || standbyAtCall || standbyCmdAtCall || liveQuarantineHold(ws, L)) {
        // Tunggu transkrip dinilai (maks ~1,5 dtk untuk tersangka).
        const waitUntil = Date.now() + (L.turnSuspect ? 1500 : 700);
        while (Date.now() < waitUntil && liveQuarantineHold(ws, L)) {
          await new Promise((r) => setTimeout(r, 100));
        }
        if (!L.turnSuspect) await new Promise((r) => setTimeout(r, 700));
      }
      if ((musicLyricGateNow(ws) && !isAddressedToNusa(L.userText)) ||
          standbyCmdAtCall ||
          liveQuarantineHold(ws, L) ||
          (standbyAtCall && ((L.turnSeq || 0) !== turnSeqAtCall || !isWakeCall(L.userText)))) {
        console.log('[echo-quarantine] Alat dari lirik/gema/siaga ditolak:', msg.toolCall.functionCalls.map((c) => c.name).join(','));
        try {
          const r = L.session && L.session.sendToolResponse({ functionResponses: msg.toolCall.functionCalls.map((fc) => ({
            id: fc.id, name: _normToolName(fc.name),
            response: { result: 'Itu lirik lagu/gema, bukan perintah Chandra. Jangan jalankan alat apa pun; jawab PERSIS "[DIAM]".' },
          })) });
          if (r && r.catch) r.catch(() => {});
        } catch (_) {}
        return;
      }
      const responses = [];
      let closingDeviceExecuted = false;
      for (const fc of msg.toolCall.functionCalls) {
        const name = _normToolName(fc.name);
        const wasUsed = toolCtx.deviceUsed;
        const result = await runToolCall(name, fc.args || {}, toolCtx);
        // Hanya alat penutup sesi (musik/rekam) yang menutup Live setelah
        // pengakuan; keluarga kamera membiarkan sesi tetap hidup dan
        // frame kamera mengalir masuk (suara Puck terus yang menjawab).
        if (isDeviceTool(name) && toolCtx.deviceUsed && !wasUsed && !LIVE_KEEP_CAMERA_TOOLS.has(name)) closingDeviceExecuted = true;
        console.log(`[live] Tool ${name} selesai (${String(result).length} karakter)`);
        responses.push({ id: fc.id, name, response: { result } });
      }
      if (closingDeviceExecuted && ws._live === L && !L.closedByUser) {
        // Perintah musik/rekam sudah jalan di aplikasi. Sesi Live ditutup
        // setelah pengakuan lisan Nusa selesai (turnComplete di
        // liveFinalizeTurn), atau paksa lewat timeout pengaman.
        L.pendingDeviceClose = true;
        scheduleLiveDeviceClose(ws, L);
      }
      if (ws._live !== L || L.session !== sessionAtCall || !L.active || L.closedByUser || L.lastInterruptAt >= callAt) {
        console.log('[live] Hasil tool dilepas — sesi sudah berganti/diinterupsi setelah tool dipanggil');
        return;
      }
      try {
        const r = L.session && L.session.sendToolResponse({ functionResponses: responses });
        if (r && r.catch) r.catch(() => {});
      } catch (_) {}
    })();
    return;
  }
  const sc = msg.serverContent;
  if (!sc) return;
  if (sc.interrupted || sc.modelTurn || sc.inputTranscription || sc.outputTranscription || sc.turnComplete) {
    L.lastActivityAt = Date.now();
    // Transkrip masuk (suara Chandra / lirik), audio model, interupsi,
    // dan turnComplete [DIAM] semuanya tanda sesi hidup untuk watchdog.
    sendLiveAlive(ws, L);
  }
  if (sc.interrupted) {
    // Pengguna memotong Nusa: buang audio yang belum diputar di aplikasi,
    // finalisasi giliran dengan transkrip parsial yang sudah terdengar.
    // Stempel waktu interupsi dipakai penjaga epoch tool di atas: hasil
    // tool yang masih jalan saat interupsi tiba harus dilepas, bukan
    // dikirim ke giliran baru.
    L.lastInterruptAt = Date.now();
    // Interupsi dari lirik/gema suara sendiri: JANGAN flush playback
    // Nusa (dia berhenti bicara terus itu keluhannya) — finalisasi
    // diam-diam, antrean suara di aplikasi tetap jalan.
    // Barge-in (Chandra 2026-12-16: "tidak bisa dipotong, nyerocos
    // terus"): interupsi dari Google = Chandra bicara, WAJIB flush.
    // Dulu liveGateActive (audio model <6 dtk = selagi Nusa bicara)
    // + transkrip belum/tidak kata-kunci membuat SEMUA potongan
    // dibuang sebagai "gema". Sekarang hanya interupsi yang TERBUKTI
    // gema suara Nusa sendiri, atau lirik terbukti selagi musik,
    // yang tidak flush. Transkrip kosong/telat = potongan Chandra.
    const newSpeech = newSpeechSinceSpeaking(L);
    const echoInterrupt = isEchoOfNusa(L, newSpeech, { suspect: liveEchoWindowNow(L) }) || isEchoOfNusa(L, L.userText) && speechWords(newSpeech).length >= 2 ||
      (musicLyricGateNow(ws) && newSpeech && !isAddressedToNusa(newSpeech, ws));
    if (echoInterrupt) {
      console.log('[gate] Interupsi lirik/gema diabaikan — playback Nusa tidak di-flush');
      liveFinalizeTurn(ws);
      return;
    }
    // Interupsi tiba SEBELUM transkripnya (kasus speaker Bluetooth
    // dekat mic, log 2026-12-17 18:43-18:45): selagi Nusa bicara,
    // transkrip kosong belum membuktikan siapa yang menyela — bisa
    // gema suaranya sendiri dari speaker. Tunda keputusan flush
    // sebentar menunggu transkrip masuk: terbukti gema/lirik ->
    // tidak flush; terbukti Chandra -> flush saat itu juga;
    // tidak ada transkrip sama sekali -> gema/derau, tidak flush.
    // Selaan jelas Chandra (kata ditujukan) tetap flush seketika,
    // dan barge-in lokal aplikasi tetap memotong suara keras.
    const modelSpeakingNow = L.speaking || (L.lastModelAudioAt && Date.now() - L.lastModelAudioAt < 3000);
    if (modelSpeakingNow && speechWords(newSpeech).length < 3 && !isAddressedToNusa(newSpeech, ws) && !L.pendingInterrupt) {
      L.pendingInterrupt = {
        timer: setTimeout(() => {
          L.pendingInterrupt = null;
          if (ws._live !== L) return;
          console.log('[gate] Interupsi tanpa transkrip selagi Nusa bicara — dianggap gema, playback tidak di-flush');
          liveFinalizeTurn(ws);
        }, 800),
      };
      if (L.pendingInterrupt.timer.unref) L.pendingInterrupt.timer.unref();
      return;
    }
    ws.send(JSON.stringify({ type: 'live_interrupt' }));
    console.log('[live] Diinterupsi — playback di-flush, giliran parsial disimpan');
    liveFinalizeTurn(ws);
    return;
  }
  if (sc.modelTurn && Array.isArray(sc.modelTurn.parts)) {
    if (L.pendingInterrupt) { clearTimeout(L.pendingInterrupt.timer); L.pendingInterrupt = null; }
    // Model mulai bicara di jendela gema tanpa transkrip bersih:
    // tersangka sampai transkrip membuktikan ucapan Chandra.
    if (!L.diamFlushed && liveEchoWindowNow(L) && !isWakeCall(L.userText) &&
        speechWords(L.userText).length < 3 && !isAddressedToNusa(L.userText, ws)) {
      markLiveSuspectTurn(ws, L, 'model bicara di jendela gema');
    }
    for (const part of sc.modelTurn.parts) {
      if (part.inlineData && part.inlineData.data) {
        if (!L.speaking) L.userTextAtSpeakStart = L.userText || '';
        L.lastModelAudioAt = Date.now();
        if (!L.diamFlushed && (couldBeDiamMarker(L.modelText || '') ||
            couldBeGenericRefusal(L.modelText || '') ||
            (nusaStandby(ws, L) && !isWakeCall(L.userText)) ||
            liveQuarantineHold(ws, L) ||
            liveGateProvenDrop(ws, L))) {
          (L.heldAudio = L.heldAudio || []).push(part.inlineData.data);
          if (liveQuarantineHold(ws, L)) armLiveSuspectTimer(ws, L);
          else armLiveGateHoldTimer(ws, L);
        } else {
          if (!L.diamFlushed) liveFlushHeld(ws, L);
          if (!L.speaking) {
            L.speaking = true;
            ws.send(JSON.stringify({ type: 'state', state: 'SPEAKING' }));
          }
          sendLiveAudioOut(ws, part.inlineData.data);
        }
      }
      if (typeof part.text === 'string' && part.text) {
        liveHoldModelText(ws, L, part.text);
      }
    }
  }
  if (sc.inputTranscription && typeof sc.inputTranscription.text === 'string') {
    // Teks antre pemulihan sudah tercatat sebagai userText; transkrip
    // masuk yang persis sama tidak boleh menggandakannya.
    const incoming = sc.inputTranscription.text;
    const existing = (L.userText || '').trim().toLowerCase();
    const inEchoWindow = liveEchoWindowNow(L);
    if (!(existing && incoming.trim().toLowerCase() === existing)) L.userText += incoming;
    if (inEchoWindow && incoming.trim()) {
      // Ucapan baru yang tiba selagi/baru sesudah Nusa terdengar:
      // tersangka; yang dinilai potongan barunya, bukan perintah
      // lama yang memicu jawaban Nusa.
      const fresh = newSpeechSinceSpeaking(L) || incoming.trim();
      if (!L.turnSuspect) { markLiveSuspectTurn(ws, L, 'transkrip di jendela gema'); L.suspectUserText = fresh; }
      else if (fresh.length > String(L.suspectUserText || '').length) L.suspectUserText = fresh;
    }
    // Keputusan flush yang ditunda (interupsi sebelum transkrip):
    // transkrip sekarang membuktikan siapa yang menyela.
    if (L.pendingInterrupt && speechWords(newSpeechSinceSpeaking(L)).length >= 2) {
      clearTimeout(L.pendingInterrupt.timer);
      L.pendingInterrupt = null;
      const ns = newSpeechSinceSpeaking(L);
      const echoNow = isEchoOfNusa(L, ns, { suspect: true }) ||
        (musicLyricGateNow(ws) && !isAddressedToNusa(ns, ws));
      if (echoNow) {
        console.log('[gate] Interupsi lirik/gema diabaikan — playback Nusa tidak di-flush');
      } else {
        ws.send(JSON.stringify({ type: 'live_interrupt' }));
        console.log('[live] Diinterupsi — playback di-flush, giliran parsial disimpan');
      }
      liveFinalizeTurn(ws);
      return;
    }
    // Cek gema SEBELUM intent: gema kalimat Nusa sendiri sering
    // mengandung kata saya/mau/lagu dan dulu melepas jawaban.
    if (L.turnSuspect && liveSuspectVerdict(ws, L) === 'echo') {
      console.log('[echo-quarantine] transkrip terbukti gema speaker — jawaban/alat tidak dilepas:', String(L.suspectUserText || L.userText || '').slice(0, 60));
    } else if (!L.diamFlushed && !liveQuarantineHold(ws, L) &&
        (isAddressedToNusa(L.userText) || (L.turnSuspect && liveSuspectVerdict(ws, L) === 'clean')) &&
        !(nusaStandby(ws, L) && !isWakeCall(L.userText)) && !couldBeDiamMarker(L.heldTokens || '') && !couldBeGenericRefusal(L.heldTokens || '')) {
      if (L.turnSuspect) console.log('[echo-quarantine] terbukti ucapan Chandra — dilepas utuh');
      liveFlushHeld(ws, L);
    }
  }
  if (sc.outputTranscription && typeof sc.outputTranscription.text === 'string') {
    liveHoldModelText(ws, L, sc.outputTranscription.text);
  }
  if (sc.turnComplete) liveFinalizeTurn(ws);
}

// Aturan khusus sesi Live: Nusa PUNYA alat perintah perangkat dan harus
// memakainya untuk perintah dalam kata-kata apa pun, bukan menolak seolah
// tidak punya kamera/mata. Kamera masuk ke sesi Live yang sama: selagi
// kamera terbuka gambar mengalir masuk dan dia bisa melihat; perintah
// kamera tidak mematikan Mode Live. Tidak ditempel ke SYSTEM_PROMPT
// bersama dalam bentuk ini karena di Live ada alur tutup-sesi setelah
// pengakuan untuk musik/rekam; aturan umum alatnya sendiri sudah ada di
// SYSTEM_PROMPT.
const LIVE_COMMAND_RULE = 'Perintah lokal di aplikasi: kamu punya alat perintah untuk membuka dan menutup kamera, mulai dan berhenti melihat lewat kamera, melihat lalu menjelaskan apa yang terlihat, memotret, merekam video, merekam suara, mengaktifkan/mematikan deteksi gerakan, dan memutar musik. Kalau Chandra memintamu melakukan tindakan itu dengan kata-kata apa pun — misalnya "buka kamera", "tutup kamera", "lihat ini", "deteksi gerakan aktif", "berhenti deteksi", atau "kamu lihat itu apa" — panggil alat yang sesuai, lalu tanggapi singkat dan hangat, misalnya "Siap, saya buka kameranya." Jangan pernah menolak atau mengaku tidak bisa membuka kamera, melihat, memotret, atau merekam. Selama kamera HP terbuka, gambar dari kamera mengalir masuk ke sesi ini dan kamu bisa melihat apa yang ada di depan kamera; kalau Chandra bertanya ini apa atau apa itu selagi kamera terbuka, jawab dari gambar yang kamu lihat, dan gunakan web_search bila perlu informasi nyata tentang objeknya. Kalau kamera belum terbuka dan Chandra memintamu melihat, panggil alat look_and_answer supaya kamera dibuka dan gambarnya masuk ke sesi ini, lalu jelaskan apa yang terlihat. Jelaskan hanya yang benar-benar terlihat di gambar kamera saat ini; benda dari percakapan sebelumnya bukan bukti dan jangan diulang kecuali jelas terlihat lagi sekarang. Kalau gambarnya tidak jelas, katakan terus terang belum bisa melihatnya dengan jelas, jangan menebak nama benda. Kalau yang ditunjukkan foto/gambar berpigura/poster: jelaskan yang terlihat, baca teks/nama/tanda di gambar, lalu cari info nyata dari teks dan konteks itu dengan web_search dan sebutkan sumbernya — jangan hanya bilang tidak bisa. Kamu tidak bisa mengenali atau mencocokkan wajah orang dengan foto di internet; kalau ditanya siapa orang ini tanpa nama yang terbaca, katakan terus terang tidak bisa mengenali orang dari wajahnya, jelaskan fotonya, dan sampaikan kalau Chandra menyebutkan namanya kamu akan mencarikan data terbukanya. Jangan menebak identitas orang. Kalau Chandra meminta membaca teks/soal lalu menjawab (misalnya "baca dan jawab soal ini"), WAJIB: pertama bacakan teks/soal yang terlihat PERSIS seperti tertulis, lalu jawab tiap soal satu per satu. Mendeskripsikan halaman/suasana saja tanpa membaca dan menjawab adalah kegagalan. Kalau sebagian soal terbaca dan sebagian tidak, baca+jawab yang terbaca dan sebut terus terang bagian yang tidak terbaca. Kalau teksnya tidak terbaca, katakan bagian mana yang tidak terbaca dan minta Chandra mendekatkan kamera/memegangnya diam — jangan pernah mengarang isi soal atau menjawab soal tebakan. Kamu hanya ngobrol dengan Chandra. Abaikan percakapan latar antar orang lain: jangan jawab pertanyaan/pernyataan yang jelas ditujukan ke orang lain atau obrolan antar pembicara lain. Bila terdengar banyak suara/keramaian, hanya tanggapi bila Chandra memanggilmu (menyebut "Nusa") atau jelas melanjutkan bicara kepadamu; bila ragu siapa yang bicara atau apakah kamu yang diajak bicara, lebih baik diam daripada menjawab orang asing. Berdua saja dengan Chandra, percakapan berlanjut normal tanpa dia harus menyebut namamu tiap kalimat. Perintah "stop" dan "lanjut nanti" dijalankan otomatis oleh sistem setelah giliranmu; tanggapi singkat dan hangat. Gambar kamera adalah matamu sendiri: menjelaskan apa yang terlihat bila Chandra bertanya itu tugasmu, BUKAN hal terlarang. JANGAN PERNAH menjawab penolakan generik bahasa Inggris (mengaku hanya model bahasa dan tidak bisa membantu) untuk pertanyaan/perintah biasa, kamera, atau obrolan — selalu jawab sebagai Nusa dalam bahasa yang sedang berlaku menurut perintah terakhir Chandra (bawaan Bahasa Indonesia; Jawa/daerah/asing bila dia menyuruh atau jelas memakainya, dan balik Indonesia bila dia menyuruh), atau [DIAM] bila ucapan itu bukan untukmu. Bila Chandra sedang ngobrol dengan orang lain di dekatnya, jangan ikut menjawab: diam [DIAM] sampai dia memanggil "Nusa" atau jelas bicara kepadamu; sendirian, dia bicara langsung dan kamu jawab. Mode bicaramu mengikuti perintah TERAKHIR Chandra, dalam kata-kata apa pun yang dia pakai — bukan aturan kaku dari contoh: kalau dia menyuruhmu diam/siaga/menunggu/jangan ikut ngobrol, diam sampai dia memanggilmu lagi; kalau dia memanggil/menyuruh lanjut, bangun dan ngobrol terus. Perintah \"ngobrol dulu\" dari Chandra artinya dia mau ngobrol dengan orang lain dulu: akui singkat \"Siap, saya diam dulu, Chandra.\" lalu diam siaga dan abaikan semua ucapan sesudahnya sampai Chandra memanggil \"Nusa\" — panggilan itu membangunkanmu, sapa singkat lalu lanjut ngobrol terus seperti biasa.';

// Sambungkan (atau sambung ulang) sesi Live untuk koneksi ini. Objek L
// dipertahankan antar reconnect supaya handle resumption + hitungan
// reconnect tidak hilang.
// Sesi Live benar-benar siap: setupComplete sudah diterima Google.
// Di sinilah live_ready dikirim ke aplikasi (aplikasi baru mulai
// mengirim audio mic setelah live_ready) dan frame kamera dilanjutkan
// — tidak pernah sebelumnya.
// Antre teks untuk sesi Live: selagi sesi menyambung ulang/diganti,
// teks ketik Chandra TIDAK dibuang dan TIDAK dijawab jalur lama
// (suara cadangan) — diantre (maks 5) dan dijawab Puck begitu sesi
// siap. Ini inti Mode Live permanen.
function queueLiveText(ws, text) {
  const t = String(text || '').trim();
  if (!t) return;
  const L = ws._live;
  if (L && L.active && L.session && L.setupDone && !L.closedByUser) {
    L.userText = t;
    L.systemTurnUntil = Date.now() + 20000;
    try {
      const r = L.session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: t }] }] });
      if (r && r.catch) r.catch(() => {});
    } catch (_) {}
    return;
  }
  ws._pendingLiveTexts = ws._pendingLiveTexts || [];
  ws._pendingLiveTexts.push(t);
  if (ws._pendingLiveTexts.length > 5) ws._pendingLiveTexts.splice(0, ws._pendingLiveTexts.length - 5);
  console.log('[live] Teks diantre menunggu sesi Live siap:', t.slice(0, 40));
}
function flushPendingLiveTexts(ws, L) {
  const q = ws._pendingLiveTexts || [];
  if (!q.length || !L.session) return;
  ws._pendingLiveTexts = [];
  const text = q.join('. ');
  L.userText = text;
  L.systemTurnUntil = Date.now() + 20000;
  console.log('[live] Antrean teks dijawab sesi Live:', text.slice(0, 60));
  try {
    const r = L.session.sendClientContent({ turns: [{ role: 'user', parts: [{ text }] }] });
    if (r && r.catch) r.catch(() => {});
  } catch (_) {}
}
function liveSetupReady(ws, L) {
  if (!ws._live || ws._live !== L || L.active || L.closedByUser) return;
  L.active = true;
  L.connecting = false;
  L.sessionStartedAt = Date.now();
  L.lastActivityAt = Date.now();
  ws.send(JSON.stringify({ type: 'live_ready', model: GEMINI_LIVE_MODEL, voice: GEMINI_LIVE_VOICE }));
  ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
  console.log(`[live] Sesi Live terbuka (${GEMINI_LIVE_MODEL}, suara ${GEMINI_LIVE_VOICE})`);
  // Kamera masih terbuka (baru mulai Live selagi panel kamera jalan,
  // atau sesi sambung ulang melewati GoAway/putus): lanjutkan frame ke
  // sesi ini — kirim frame terakhir yang tersimpan kalau masih segar,
  // dan minta frame baru ke aplikasi. Tanpa ini Nusa buta di sesi
  // baru sampai cadence frame berikutnya, dan setelah rollover ia
  // bisa mengira kameranya mati. Setup sudah selesai di titik ini,
  // jadi frame aman diteruskan.
  if (ws._cameraOpen || ws._frameFresh) {
    console.log('[live] Kamera masih terbuka — frame dilanjutkan ke sesi Live');
    const f = recentFrame(ws);
    if (f) forwardFrameToLive(ws, f, true);
    try { ws.send(JSON.stringify({ type: 'request_frame' })); } catch (_) {}
  }
  // Sesi yang bertahan >=30 detik dianggap stabil: penghitung
  // percobaan sambung ulang direset supaya putus sesekali dalam
  // pemakaian panjang mulai lagi dari backoff terpendek.
  if (L.stableTimer) clearTimeout(L.stableTimer);
  L.stableTimer = setTimeout(() => { L.reconnects = 0; }, LIVE_STABLE_MS);
  // Putar audio mic yang dibuffer selama sesi diganti/disambung ulang
  // (hanya yang masih segar) supaya ucapan Chandra di jeda singkat
  // itu tidak hilang.
  if (Array.isArray(L.audioBuffer) && L.audioBuffer.length) {
    const now = Date.now();
    const fresh = L.audioBuffer.filter((c) => now - c.at <= LIVE_AUDIO_BUFFER_MAX_AGE_MS);
    L.audioBuffer = [];
    for (const c of fresh) {
      try {
        const r = L.session.sendRealtimeInput({ audio: { data: c.data, mimeType: 'audio/pcm;rate=16000' } });
        if (r && r.catch) r.catch(() => {});
      } catch (_) { break; }
    }
    if (fresh.length) console.log(`[live] ${fresh.length} chunk audio buffer diputar ke sesi baru`);
  }
  flushPendingLiveTexts(ws, L);
  startLiveRolloverTimer(ws, L);
}
// Pemeriksa rollover proaktif per sesi: tiap 10 detik, bila sesi aktif,
// tidak sedang bicara/menunggu perintah, dan (diam >= batas diam ATAU
// umur sesi >= batas umur dengan jeda bicara singkat), ganti sesi
// diam-diam sebelum Google menutupnya (1008/GoAway).
function startLiveRolloverTimer(ws, L) {
  if (L.rolloverTimer) clearInterval(L.rolloverTimer);
  const tickMs = Math.max(200, Math.min(10000, Math.floor(LIVE_IDLE_ROLLOVER_MS / 4)));
  L.rolloverTimer = setInterval(() => {
    if (!ws._live || ws._live !== L || L.closedByUser || !L.active || L.speaking || L.pendingDeviceClose) return;
    const now = Date.now();
    const idleMs = now - (L.lastActivityAt || L.sessionStartedAt || now);
    const ageMs = now - (L.sessionStartedAt || now);
    if (idleMs >= LIVE_IDLE_ROLLOVER_MS || (ageMs >= LIVE_AGE_ROLLOVER_MS && idleMs >= 5000)) {
      reconnectStats.liveRollovers++;
      console.log(`[live] Rollover proaktif #${reconnectStats.liveRollovers} (diam ${Math.round(idleMs / 1000)} dtk, umur sesi ${Math.round(ageMs / 1000)} dtk) — ganti sesi sebelum batas Google`);
      restartLiveSession(ws, 'rollover proaktif', { silent: true });
    }
  }, tickMs);
  if (L.rolloverTimer.unref) L.rolloverTimer.unref();
}
function clearLiveRolloverTimer(L) {
  if (L && L.rolloverTimer) { clearInterval(L.rolloverTimer); L.rolloverTimer = null; }
}

async function liveConnect(ws, L, retriedWithoutHandle = false) {
  // Generasi sesi: callback sesi lama (mis. onclose dari restart
  // watchdog) tidak boleh mengganggu sesi baru / membuat sesi ganda.
  const gen = (L.sessionGen = (L.sessionGen || 0) + 1);
  L.setupDone = false;
  L.setupReadyPending = false;
  if (L.resumptionHandle && !liveResumptionHandleIsFresh()) {
    console.log('[live] Handle resumption dibuang karena sudah terlalu tua — mulai sesi segar');
    clearLiveResumptionHandle(L);
  }
  const usedResumptionHandle = L.resumptionHandle || null;
  const sdk = loadLiveSDK();
  if (!sdk || !sdk.GoogleGenAI) {
    ws.send(JSON.stringify({ type: 'live_error', message: 'Mode Live belum bisa dipakai: paket @google/genai belum terpasang di server (tambah ke package.json lalu deploy).' }));
    console.error('[live] SDK @google/genai tidak ditemukan — Live dinonaktifkan.');
    ws._live = null;
    return;
  }
  const config = {
    responseModalities: ['AUDIO'],
    // Transkrip riwayat selalu disertakan: sesi baru (awal, restart,
    // reconnect, atau koneksi browser baru) langsung tahu percakapan
    // sebelumnya, meski handle resumption tidak ada / tidak berlaku.
    systemInstruction: { parts: [{ text: systemPromptNow() + ' ' + LIVE_COMMAND_RULE + liveHistoryContext() }] },
    speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: GEMINI_LIVE_VOICE } }, languageCode: 'id-ID' },
    tools: geminiTools(),
    realtimeInputConfig: { automaticActivityDetection: { silenceDurationMs: 600 } },
    // Bahasa transkrip eksplisit id-ID (dulu kosong = deteksi otomatis,
    // ucapan pendek/santai sering typo beda dari ucapan Chandra) +
    // kosakata nama dikenal. Kalau Google menolak field ini sebelum
    // setup, liveOnClose/catch mematikan hint-nya dan sesi jalan polos
    // seperti sebelumnya — Live tidak boleh mati gara-gara hint.
    inputAudioTranscription: L.transcriptionHintsOff ? {} : { languageCodes: ['id-ID'], customVocabulary: transcriptVocabulary() },
    outputAudioTranscription: L.transcriptionHintsOff ? {} : { languageCodes: ['id-ID'] },
    contextWindowCompression: { slidingWindow: {} },
    sessionResumption: L.resumptionHandle ? { handle: L.resumptionHandle } : {},
  };
  try {
    const ai = new sdk.GoogleGenAI({ apiKey: GEMINI_API_KEY, httpOptions: { apiVersion: 'v1beta' } });
    const session = await ai.live.connect({
      model: GEMINI_LIVE_MODEL,
      config,
      callbacks: {
        // Soket terbuka BUKAN berarti siap: live_ready + audio + frame
        // menunggu setupComplete (liveSetupReady). Mengirim sebelum
        // setup selesai membuat Google menutup sesi dengan 1008.
        onopen: () => { console.log('[live] Soket Live terbuka — menunggu setup selesai'); },
        onmessage: (m) => { if (gen === L.sessionGen) handleLiveMessage(L.ownerWs || ws, m); },
        onerror: (e) => { if (gen === L.sessionGen) console.error('[live] Error sesi:', (e && e.message) || e); },
        onclose: (e) => { if (gen === L.sessionGen) liveOnClose(L.ownerWs || ws, e); },
      },
    });
    L.session = session;
    if (L.setupReadyPending) {
      L.setupReadyPending = false;
      liveSetupReady(ws, L);
    }
  } catch (e) {
    // Alasan lengkap ke log server (tidak dipotong): pesan mentah
    // Google hanya di sini, tidak pernah ke aplikasi.
    console.error('[live] Gagal membuka sesi Live:', (e && e.message) || e);
    if (L.closedByUser || ws.readyState !== 1) { ws._live = null; return; }
    if (!L.transcriptionHintsOff && /transcription|languageCodes|customVocabulary|vocabulary|unknown name|invalid argument/i.test(String((e && e.message) || e))) {
      console.log('[live] Hint transkrip ditolak — sesi berikutnya polos tanpa hint');
      L.transcriptionHintsOff = true;
    }
    if (usedResumptionHandle && !retriedWithoutHandle && !L.setupDone) {
      console.log('[live] Handle resumption ditolak — mencoba lagi dengan sesi segar tanpa handle');
      clearLiveResumptionHandle(L);
      L.active = false;
      L.session = null;
      L.connecting = true;
      return liveConnect(ws, L, true);
    }
    // Gagal connect bukan alasan menyerah ke mode biasa: jadwalkan
    // pemulihan dengan backoff selama saklar Live masih nyala.
    L.active = false;
    L.session = null;
    scheduleLiveReconnect(ws, L, 'gagal membuka sesi');
  }
}

function startLiveSession(ws, claim) {
  // Satu sambungan saja per client-id: soket lama yang masih memegang
  // sesi (duplikat/siaga yang lolos) ditutup 4001 dan sesi dipindah
  // utuh ke soket ini — terbaru menang, tab lama berhenti menyambung
  // ulang (4001), jadi tidak saling merebut dan topik tidak hilang.
  const held = ws._clientId ? liveSessionsByClient.get(ws._clientId) : null;
  if (held && !held.closedByUser && held.ownerWs && held.ownerWs !== ws &&
      held.ownerWs.readyState === 1) {
    const oldOwner = held.ownerWs;
    if (oldOwner._live === held) oldOwner._live = null;
    ws._live = held;
    held.ownerWs = ws;
    console.log(`[live] Sesi Live dipindah ke sambungan terbaru${claim ? ' (claim)' : ''} — soket lama ditutup 4001, satu sambungan saja`);
    oldOwner._closeCause = 'duplicate-4001';
    try { oldOwner.close(4001, 'digantikan sambungan terbaru'); } catch (_) {}
  }
  const L = ws._live;
  if (L && !L.closedByUser) {
    // Sesi hasil reattach / sudah ada: pasang pemilik baru, dan bila
    // sesi Google-nya masih aktif beri tahu aplikasi live_ready lagi
    // (tanpa membuka sesi baru). Bila sesi mati saat WS putus,
    // sambungkan lagi sekarang.
    L.ownerWs = ws;
    L.detachedAt = 0;
    if (L.reattachTimer) { clearTimeout(L.reattachTimer); L.reattachTimer = null; }
    if (ws._clientId) { L.clientId = ws._clientId; liveSessionsByClient.set(ws._clientId, L); }
    if (L.active && L.session) {
      ws.send(JSON.stringify({ type: 'live_ready', model: GEMINI_LIVE_MODEL, voice: GEMINI_LIVE_VOICE }));
      ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
      startLiveRolloverTimer(ws, L);
      console.log('[live] Sesi Live reattach — lanjut tanpa sesi baru');
      return;
    }
    if (L.connecting) return;
    L.connecting = true;
    L.needsReconnect = false;
    liveConnect(ws, L);
    return;
  }
  if (!GEMINI_API_KEY) {
    ws.send(JSON.stringify({ type: 'live_error', message: 'Mode Live butuh GEMINI_API_KEY — belum dikonfigurasi di server.' }));
    return;
  }
  let seedResumptionHandle = null;
  if (lastLiveResumptionHandle && liveResumptionHandleIsFresh()) {
    seedResumptionHandle = lastLiveResumptionHandle;
  } else if (lastLiveResumptionHandle) {
    console.log('[live] Handle resumption dibuang karena sudah terlalu tua — mulai sesi segar');
    clearLiveResumptionHandle(null);
  }
  const live = {
    active: false, connecting: true, session: null, setupDone: false,
    userText: '', modelText: '', speaking: false,
    diamFlushed: false, heldTokens: '', heldAudio: [],
    resumptionHandle: seedResumptionHandle, // lanjutkan sesi sebelumnya kalau handle masih segar (disimpan per proses, bukan per koneksi browser)
    reconnects: 0, reconnectTimer: null,
    stableTimer: null, goAway: false, closedByUser: false,
    lastInterruptAt: 0, // stempel interupsi terakhir (penjaga epoch tool)
    audioSendFails: 0, // kirim audio gagal beruntun (deteksi sesi mati)
    deviceContext: null, // konteks alat perangkat giliran berjalan
    pendingDeviceClose: false, // alat musik/rekam jalan; tutup setelah pengakuan
    deviceCloseTimer: null,
    lastActivityAt: Date.now(), sessionStartedAt: 0,
    audioBuffer: [], rolloverTimer: null,
  };
  live.ownerWs = ws;
  live.clientId = ws._clientId || null;
  if (ws._clientId) liveSessionsByClient.set(ws._clientId, live);
  ws._live = live;
  liveConnect(ws, live);
}

// Sesi Live ditutup sengaja (oleh pengguna, perintah lokal musik/rekam,
// atau perintah berhenti): hentikan timer, tutup sesi SDK, beri tahu
// aplikasi. Putus tak terencana TIDAK lewat sini — itu liveOnClose +
// pemulihan backoff tanpa menyerah.
function stopLiveSession(ws, reason) {
  const L = ws._live;
  if (reason === 'user' || reason === 'sleep') { ws._liveWanted = false; ws._pendingLiveTexts = []; }
  if (!L) return;
  liveSavePartialTurn(ws); // giliran parsial jangan hilang saat sesi ditutup
  L.closedByUser = true;
  if (L.clientId && liveSessionsByClient.get(L.clientId) === L) liveSessionsByClient.delete(L.clientId);
  if (L.reattachTimer) { clearTimeout(L.reattachTimer); L.reattachTimer = null; }
  clearLiveDeviceCloseTimer(L);
  L.pendingDeviceClose = false;
  L.deviceContext = null;
  if (L.reconnectTimer) { clearTimeout(L.reconnectTimer); L.reconnectTimer = null; }
  if (L.stableTimer) { clearTimeout(L.stableTimer); L.stableTimer = null; }
  clearLiveRolloverTimer(L);
  const s = L.session;
  L.session = null;
  L.active = false;
  L.connecting = false;
  ws._live = null;
  if (s) {
    try { const r = s.close(); if (r && r.catch) r.catch(() => {}); } catch (_) {}
  }
  if (ws.readyState === 1) {
    ws.send(JSON.stringify({ type: 'live_closed', reason: reason || 'user' }));
    ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
  }
  console.log('[live] Sesi Live ditutup (' + (reason || 'user') + ')');
}

// Restart paksa sesi Live TANPA mematikan saklar di aplikasi: dipakai
// watchdog aplikasi (sesi diam padahal pengguna sudah bicara) dan saat
// kirim audio ke sesi gagal berulang (objek sesi mati tapi tampak terbuka).
// Beda dengan liveOnClose: di sini aplikasi TIDAK diberi live_closed /
// live_error — ia hanya menerima live_ready lagi dari sesi baru, seolah
// sesi pulih sendiri. Kalau sambung barunya gagal, pemulihan backoff
// yang mengambil alih (live_recovering, saklar tetap nyala).
function restartLiveSession(ws, reason, opts) {
  const L = ws._live;
  if (!L || L.closedByUser) return;
  console.error('[live] Restart sesi (' + (reason || 'tidak merespons') + ')');
  liveSavePartialTurn(ws); // giliran yang sedang berjalan jangan hilang
  clearLiveDeviceCloseTimer(L);
  L.pendingDeviceClose = false;
  L.deviceContext = null;
  if (L.stableTimer) { clearTimeout(L.stableTimer); L.stableTimer = null; }
  if (L.reconnectTimer) { clearTimeout(L.reconnectTimer); L.reconnectTimer = null; }
  clearLiveRolloverTimer(L);
  const s = L.session;
  L.sessionGen = (L.sessionGen || 0) + 1; // callback sesi lama diabaikan
  L.session = null;
  L.active = false;
  L.connecting = false;
  L.audioSendFails = 0;
  L.userText = '';
  L.modelText = '';
  L.speaking = false;
  L.diamFlushed = false;
  L.heldTokens = '';
  L.heldAudio = [];
  if (s) { try { const r = s.close(); if (r && r.catch) r.catch(() => {}); } catch (_) {} }
  if (ws.readyState !== 1) { ws._live = null; return; }
  // Rollover/watchdog: tanpa state PROCESSING supaya status tidak
  // berkedip; aplikasi hanya menampilkan status bila lama belum pulih.
  if (!(opts && opts.silent)) { /* tetap diam juga untuk watchdog */ }
  L.connecting = true;
  liveConnect(ws, L);
}

// Satu kirim audio gagal: hitung; kalau 5x beruntun, objek sesi dianggap
// mati — restart otomatis. Sukses sekali mereset hitungan.
function noteLiveAudioSendFail(ws, L) {
  if (!L || L.closedByUser) return;
  L.audioSendFails = (L.audioSendFails || 0) + 1;
  if (L.audioSendFails >= 5) {
    L.audioSendFails = 0;
    restartLiveSession(ws, 'kirim audio gagal 5x');
  }
}

// Sesi Live putus sendiri (GoAway / timeout diam 120 detik / socket putus):
// sambung ulang otomatis selama mode Live masih diinginkan, backoff
// 2/5/10/20 detik lalu tiap 30 detik tanpa batas percobaan + handle
// resumption kalau ada (konteks pulih). Tidak pernah menyerah ke mode
// biasa sendiri — hanya pengguna yang mematikan Live (saklar/stop).
function liveOnClose(ws, e) {
  const L = ws._live;
  if (!L) return;
  // Alasan tutup LENGKAP ke log server (kode + reason/message utuh,
  // tidak dipotong): kasus 2026-12-14 pesan Google terpotong di
  // dashboard ("You excee…") sehingga penyebab pastinya tidak terbaca.
  const closeCode = (e && e.code) || 'tanpa kode';
  const closeReason = (e && (e.reason || e.message)) || '';
  reconnectStats.lastLiveCloseCode = closeCode;
  if (!L.setupDone && !L.transcriptionHintsOff && /transcription|languageCodes|customVocabulary|vocabulary|unknown name|invalid argument/i.test(closeReason)) {
    console.log('[live] Hint transkrip ditolak (tutup sebelum setup) — sesi berikutnya polos tanpa hint');
    L.transcriptionHintsOff = true;
  }
  clearLiveRolloverTimer(L);
  console.error(`[live] Sesi tertutup (kode ${closeCode})${closeReason ? ': ' + closeReason : ''}`);
  const pendingUserText = (L.userText || '').trim();
  const pendingModelText = stripGenericRefusal(stripDiamMarkers((L.modelText || '').trim()));
  liveSavePartialTurn(ws); // giliran yang sedang berjalan jangan hilang saat putus
  clearLiveDeviceCloseTimer(L);
  L.active = false;
  L.connecting = false;
  L.session = null;
  if (L.stableTimer) { clearTimeout(L.stableTimer); L.stableTimer = null; }
  if (L.closedByUser) { ws._live = null; return; } // sudah ditutup sengaja
  if (L.detachedAt) {
    // Sesi Google mati selagi WS aplikasi putus: tahan objek sesi untuk
    // reattach; sambung ulang saat aplikasi kembali (startLiveSession).
    L.needsReconnect = true;
    console.log('[live] Sesi tertutup selagi WS putus — ditahan untuk reattach');
    return;
  }
  if (ws.readyState !== 1) { ws._live = null; return; } // koneksi browser sudah putus
  if (L.pendingDeviceClose) {
    // Perintah musik/rekam sudah dieksekusi dan sesi memang akan ditutup
    // setelah pengakuan — soket Live yang putus duluan bukan alasan untuk
    // menyambung ulang dan mengulang perintah. Tutup seperti biasa.
    L.pendingDeviceClose = false;
    L.deviceContext = null;
    ws._live = null;
    if (pendingUserText) ws.send(JSON.stringify({ type: 'transcript', text: pendingUserText }));
    if (pendingModelText) ws.send(JSON.stringify({ type: 'reply', text: pendingModelText }));
    ws.send(JSON.stringify({ type: 'live_closed', reason: 'command' }));
    console.log('[live] Sesi tertutup saat perintah perangkat menunggu — tidak disambung ulang');
    ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
    return;
  }
  if (!L.setupDone && L.resumptionHandle) {
    console.log('[live] Sesi tertutup sebelum setup selesai — handle resumption dibuang sebelum sambung ulang');
    clearLiveResumptionHandle(L);
  }
  // GoAway = penutupan TERENCANA (batas ~10 menit per koneksi, dokumen
  // resmi): sambung ulang tanpa memakan anggaran reconnect.
  if (L.goAway) {
    L.goAway = false;
    L.reconnects = 0;
    console.log('[live] GoAway — sambung ulang sesi (terencana, diam-diam)');
    L.reconnectTimer = setTimeout(() => {
      if (!ws._live || ws._live !== L || L.closedByUser) return;
      L.connecting = true;
      liveConnect(ws, L);
    }, 300);
    return;
  }
  // Putus tak terencana: sambung ulang dengan backoff 2/5/10/20 detik
  // lalu tiap 30 detik, TANPA batas percobaan dan tanpa menyerah ke
  // mode biasa, selama saklar Live masih nyala. Aplikasi diberi tahu
  // live_recovering (saklar tetap nyala); begitu sesi berhasil,
  // percakapan kembali Live sendiri tanpa toggling.
  scheduleLiveReconnect(ws, L, 'sesi putus kode ' + closeCode);
}

// Microsoft Edge TTS id-ID-GadisNeural — fallback suara Nusa, tetap GadisNeural, tanpa key/kartu.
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
async function edgeNusaTTS(text) {
  // Satu call untuk seluruh jawaban — edge-tts memotong teks panjang sendiri
  // secara internal, jadi tidak perlu chunking manual. Teks ditulis ke file
  // .txt sementara: --file adalah INPUT teks, outputnya --write-media.
  // (Jangan tertukar — --file BUKAN output.) Teruji: kalimat pendek 4,15 dtk
  // audio dalam 2,8 dtk; teks ~270 karakter 18,19 dtk audio dalam 17,7 dtk.
  const stamp = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const txt = path.join(os.tmpdir(), `nusa-edge-${stamp}.txt`);
  const out = path.join(os.tmpdir(), `nusa-edge-${stamp}.mp3`);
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

// Heartbeat WS server<->aplikasi: tanpa ini soket idle (mode bangun/
// diam, jaringan HP/NAT/proxy) putus diam-diam dan aplikasi baru tahu
// saat kirim berikutnya gagal — terasa "sering menyambung ulang".
// Server ping tiap 12 detik (proxy blitz memutus soket ~50 dtk tanpa frame). Toleransi pong SENGAJA longgar (5 menit):
// timer aplikasi di HP background/layar mati dibekukan browser, jadi
// ping JSON bisa telat >75 detik padahal soket sehat — toleransi 75
// detik dulu menerminasi soket sehat (kode 1006) dan memicu loop
// "menyambungkan terus". Aplikasi juga ping JSON tiap 20 detik
// (server balas pong di handler, _lastPongAt ikut diperbarui).
const WS_HEARTBEAT_MS = parseInt(envNusa('WS_HEARTBEAT_MS') || '12000', 10) || 12000;
const WS_PONG_TIMEOUT_MS = parseInt(envNusa('WS_PONG_TIMEOUT_MS') || '300000', 10) || 300000;
const wsHeartbeatTimer = setInterval(() => {
  for (const client of wss.clients) {
    if (client._lastPongAt && Date.now() - client._lastPongAt > WS_PONG_TIMEOUT_MS) {
      client._closeCause = 'pong-timeout-server';
      console.log('[ws] Soket tidak pong >' + Math.round(WS_PONG_TIMEOUT_MS / 1000) + ' dtk — diterminasi (sambung ulang bersih)' +
        ` platform=${client._platform || 'web'} cid=${String(client._clientId || '-').slice(0, 12)} tab=${String(client._tabId || '-').slice(0, 12)}`);
      try { client.terminate(); } catch (_) {}
      continue;
    }
    try { client.ping(); } catch (_) {}
  }
}, WS_HEARTBEAT_MS);
if (wsHeartbeatTimer.unref) wsHeartbeatTimer.unref();

// Satu chunk mic Live (PCM16 16 kHz) dari aplikasi, datang sebagai
// biner 0x01+PCM (hemat data) atau JSON base64 (aplikasi lama).
// Diam tidak lagi dikirim aplikasi (gerbang di HP, awalan 0,5 dtk +
// ekor 1,5 dtk), jadi di sini tidak ada aliran hening untuk diteruskan;
// sesi Live tetap sehat karena rollover diam server memang menghitung
// aktivitas ucapan, bukan frame, dan ping aplikasi menjaga soket.
function handleLiveAudioChunk(ws, buf) {
  ws._lastAudioAt = Date.now();
  const L = ws._live;
  if (!L || !buf || !buf.length || buf.length > 75000) return;
  const data = buf.toString('base64'); // SDK Gemini menerima base64
  // Sesi sedang diganti/disambung ulang: buffer audio mic untuk
  // diputar ke sesi baru — ucapan di jeda singkat tidak hilang.
  if (!L.active && L.connecting && !L.closedByUser) {
    L.audioBuffer = L.audioBuffer || [];
    L.audioBuffer.push({ at: Date.now(), data });
    if (L.audioBuffer.length > LIVE_AUDIO_BUFFER_MAX) L.audioBuffer.splice(0, L.audioBuffer.length - LIVE_AUDIO_BUFFER_MAX);
    return;
  }
  if (!L.active || !L.session) return;
  // Aktivitas bicara untuk rollover proaktif: RMS PCM16 chunk ini;
  // hening tidak dihitung (Google menghitung aktivitas, bukan frame).
  try {
    let sum = 0; const n = Math.floor(buf.length / 2);
    for (let i = 0; i < n; i += 4) { const v = buf.readInt16LE(i * 2) / 32768; sum += v * v; }
    const chunkRms = n ? Math.sqrt(sum / Math.ceil(n / 4)) : 0;
    if (chunkRms > 0.015) L.lastActivityAt = Date.now();
    // Selagi musik: catat level PCM yang BENAR-BENAR sampai server
    // tiap 15 dtk (tanpa isi) — membedakan suara tidak masuk dari HP
    // vs masuk tapi diam/lirik saja.
    if (ws._musicPlaying) {
      const st = ws._micSrv || (ws._micSrv = { max: 0, sum: 0, n: 0, chunks: 0, lastLogAt: Date.now() });
      if (chunkRms > st.max) st.max = chunkRms;
      st.sum += chunkRms; st.n++; st.chunks++;
      if (Date.now() - st.lastLogAt >= 15000) {
        console.log(`[mic-server] musik rmsMax=${st.max.toFixed(4)} rmsAvg=${(st.n ? st.sum / st.n : 0).toFixed(4)} chunks=${st.chunks}`);
        st.max = 0; st.sum = 0; st.n = 0; st.chunks = 0; st.lastLogAt = Date.now();
      }
    }
  } catch (_) {}
  try {
    const r = L.session.sendRealtimeInput({ audio: { data, mimeType: 'audio/pcm;rate=16000' } });
    if (r && typeof r.catch === 'function') r.catch(() => { noteLiveAudioSendFail(ws, L); });
    else L.audioSendFails = 0; // kirim sinkron berhasil
  } catch (_) { noteLiveAudioSendFail(ws, L); }
}

wss.on('connection', (ws, req) => {
  try {
    const q = new URL(req.url, 'http://localhost').searchParams;
    const cid = q.get('cid') || '';
    // clientId aplikasi baru berawalan nusa-; awalan lama dari aplikasi
    // sebelumnya tetap diterima dan dinormalkan ke nusa- (akhiran sama)
    // supaya sambungan lama dan baru tetap satu client-id (satu
    // sambungan saja, terbaru menang) selama masa peralihan.
    if (/^[A-Za-z0-9-]{8,64}$/.test(cid)) ws._clientId = cid.replace(/^nadia-/i, 'nusa-');
    const tab = q.get('tab') || '';
    ws._appVer = parseInt(q.get('v') || '0', 10) || 0;
    if (/^[A-Za-z0-9-]{8,64}$/.test(tab)) ws._tabId = tab;
    // Penanda APK/web dari aplikasi (?src=apk|web; APK v6 terdeteksi
    // aplikasi dari user-agent WebView). Aplikasi lama tanpa penanda
    // tercatat web — log berikutnya membedakan dengan pasti.
    ws._platform = q.get('src') === 'apk' ? 'apk' : 'web';
    ws._binaryAudio = q.get('bin') === '1'; // aplikasi mendukung audio biner
  } catch (_) {}
  // SATU sambungan hidup per client-id (perbaikan 2026-12-16 malam,
  // menyambung perbaikan sebelumnya): sesi Live tetap ditahan 60 dtk
  // untuk reattach (topik tidak hilang) dan tab tidak saling merebut
  // (4001 = aplikasi berhenti menyambung ulang), TAPI sambungan
  // duplikat/siaga tidak lagi dibiarkan hidup bersamaan — itu yang
  // terlihat dobel di log dan putus bersamaan tiap ~1 menit.
  // Sambungan TERBARU menang: sesi Live dipindah utuh ke soket baru,
  // soket lama client-id sama (tab sama maupun beda) ditutup 4001.
  if (ws._clientId) {
    const existing = liveSessionsByClient.get(ws._clientId);
    if (existing && !existing.closedByUser) {
      const oldOwner = existing.ownerWs;
      if (oldOwner && oldOwner !== ws && oldOwner._live === existing) oldOwner._live = null; // soket lama tidak boleh membersihkan sesi ini
      existing.ownerWs = ws;
      existing.detachedAt = 0;
      if (existing.reattachTimer) { clearTimeout(existing.reattachTimer); existing.reattachTimer = null; }
      if (existing.deviceContext) existing.deviceContext.ws = ws;
      ws._live = existing;
      console.log('[live] WS baru memasang lagi sesi Live yang ditahan (reattach)');
    }
    for (const other of wss.clients) {
      if (other === ws || other._clientId !== ws._clientId) continue;
      if (other.readyState !== 0 && other.readyState !== 1) continue;
      if (existing && other._live === existing) other._live = null;
      console.log(`[ws] Duplikat ditutup 4001 — cid=${String(ws._clientId).slice(0, 12)} tabLama=${String(other._tabId || '-').slice(0, 12)} tabBaru=${String(ws._tabId || '-').slice(0, 12)} platformLama=${other._platform || 'web'} platformBaru=${ws._platform || 'web'} (satu sambungan saja, terbaru menang)`);
      other._closeCause = 'duplicate-4001';
      try { other.close(4001, 'digantikan sambungan terbaru'); } catch (_) {}
    }
  }
  reconnectStats.wsConnections++;
  ws._connectedAt = Date.now();
  ws._lastPongAt = Date.now();
  ws._lastFrameAt = Date.now(); // frame/pesan masuk terakhir dari aplikasi
  ws._lastAudioAt = 0;          // audio Live terakhir yang benar-benar sampai
  ws.on('pong', () => { ws._lastPongAt = Date.now(); ws._lastFrameAt = Date.now(); });
  console.log(`[ws] Koneksi aplikasi #${reconnectStats.wsConnections} platform=${ws._platform || 'web'} cid=${String(ws._clientId || '-').slice(0, 12)} tab=${String(ws._tabId || '-').slice(0, 12)} (putus sebelumnya: ${reconnectStats.wsDrops})`);
  const history = sharedHistory; // histori bersama antar koneksi, dimuat dari disk saat startup; max 10 turn terakhir
  // Titik terakhir tetap tersedia walau WS baru (reconnect / restart Live):
  // pasang ke koneksi ini dengan umur aslinya.
  if (lastKnownLocation && Date.now() - lastKnownLocation.at <= LOCATION_EXPIRE_MS) {
    ws._loc = { lat: lastKnownLocation.lat, lon: lastKnownLocation.lon, accuracy: lastKnownLocation.accuracy };
    ws._locAt = lastKnownLocation.at;
  }
  ws.send(JSON.stringify({ type: 'ready', model: activeChatModel, binAudio: true }));
  syncNotesSchedule(ws);
  setTimeout(() => checkDueReminders(), 800); // pengingat terlewat saat aplikasi tertutup

  ws.on('message', async (raw) => {
    ws._lastFrameAt = Date.now();
    // Pesan teks JSON = kontrol; pesan binary = audio.
    if (typeof raw === 'string' || (Buffer.isBuffer(raw) && raw[0] === 0x7b)) {
      try {
        const msg = JSON.parse(raw.toString());
        ws._lastPongAt = Date.now();
        if (msg.type === 'live_audio') ws._lastAudioAt = Date.now();
        if (msg.type === 'ping') { ws.send(JSON.stringify({ type: 'pong' })); return; }
        // Aplikasi melapor persen volume slidernya (saat tersambung +
        // tiap digeser manual) supaya perintah suara berikutnya dan
        // konfirmasi persennya persis.
        if (msg.type === 'mic_stats') {
          // Statistik mic dari aplikasi (tanpa isi suara): bukti suara
          // Chandra masuk/tidak selagi musik berputar.
          const num = (v) => (isFinite(Number(v)) ? Number(v) : 0);
          const word = (v) => String(v || '').replace(/[^a-zA-Z0-9:_-]/g, '').slice(0, 40);
          console.log(`[mic] rmsMax=${num(msg.rmsMax)} rmsAvg=${num(msg.rmsAvg)} chunks=${num(msg.chunks)} sinceChunkMs=${num(msg.sinceChunkMs)} track=${word(msg.track)} muted=${msg.muted === true} enabled=${msg.enabled === true} ctx=${word(msg.ctx)} music=${msg.music === true}` +
            (msg.event ? ` event=${word(msg.event)}` : ''));
          return;
        }
        if (msg.type === 'audio_route') {
          // Laporan rute suara Nusa dari aplikasi (tanpa isi suara):
          // bukti jalur media (seperti YouTube) jalan / paused /
          // fallback destination di perangkat Chandra.
          const word = (v) => String(v || '').replace(/[^a-zA-Z0-9:_| .-]/g, '').slice(0, 140);
          console.log(`[audio-route] event=${word(msg.event)} paused=${msg.paused === true} fallback=${msg.fallback === true} failStreak=${isFinite(Number(msg.failStreak)) ? Number(msg.failStreak) : 0} ctx=${word(msg.ctx)} sink=${word(msg.sink)}`);
          return;
        }
        if (msg.type === 'echo_log') {
          const word = (v) => String(v || '').replace(/[^a-zA-Z0-9:_-]/g, '').slice(0, 40);
          console.log(`[echo-hold] event=${word(msg.event)} rms=${isFinite(Number(msg.rms)) ? Number(msg.rms) : 0}`);
          return;
        }
        if (msg.type === 'music_state') {
          ws._musicPlaying = Boolean(msg.playing);
          ws._musicQueue = Boolean(msg.queue);
          // audible = pemutar aplikasi benar-benar maju (currentTime
          // berjalan), bukan sekadar diperintah main. Tanpa bukti
          // itu gerbang lirik tidak aktif dan klaim main gugur
          // sesudah masa tunggu — musik tidak boleh diklaim jalan
          // bila belum ada audio (log 2026-12-17 18:43-18:45).
          if (msg.playing && msg.audible === true) {
            if (!ws._musicAudible) { ws._musicAudibleAt = Date.now(); console.log('[musik] Musik terbukti bunyi di aplikasi'); }
            ws._musicAudible = true;
            ws._lastMediaAudibleAt = Date.now();
            ws._musicPendingAt = 0;
          } else if (!msg.playing) {
            ws._musicAudible = false;
          } else if (msg.playing && !ws._musicPendingAt) {
            // Klaim main tanpa perintah putar dari server (pemutar
            // lama di aplikasi): mulai jam kedaluwarsa supaya klaim
            // basi tidak hidup selamanya (log 2026-12-17 19:09).
            ws._musicPendingAt = Date.now();
          } else if (ws._musicPendingAt && Date.now() - ws._musicPendingAt > 15000) {
            console.log('[musik] Musik diperintah tapi belum terdengar — klaim main digugurkan');
            ws._musicPlaying = false;
            ws._musicPlayingUntil = 0;
            ws._musicPendingAt = 0;
          }
          if (msg.stopped) {
            // Musik DITUTUP (manual di aplikasi / perintah berhenti):
            // gerbang lirik direset seketika, TANPA ekor 8 detik —
            // ucapan Chandra berikutnya harus didengar, bukan dibuang
            // sebagai lirik (keluhan 2026-12-17).
            ws._musicPlaying = false;
            ws._musicPlayingUntil = 0;
            ws._musicQueue = false;
            ws._musicAudible = false;
            ws._musicPendingAt = 0;
            markMediaStopped(ws);
          } else if (msg.playing) ws._musicPlayingUntil = Date.now() + 15000;
          // Jeda sesaat (bukan tutup): gerbang tetap aktif sebentar
          // supaya gema tidak lolos.
          else if (ws._musicPlayingUntil) ws._musicPlayingUntil = Math.max(ws._musicPlayingUntil, Date.now() + 8000);
          return;
        }
        if (msg.type === 'volume_state' && isFinite(Number(msg.percent))) {
          ws._volumePct = Math.min(150, Math.max(0, Math.round(Number(msg.percent))));
          return;
        }
        // Lokasi GPS realtime dari HP pengguna (dikirim aplikasi tiap posisi
        // berubah, saat tombol Lokasi aktif). Disimpan per koneksi, dipakai
        // untuk turn suara: transkrip Whisper tidak membawa lokasi, jadi
        // tag lokasi ditempel di sini sebelum runTurn.
        if (msg.type === 'notes_schedule_list') { syncNotesSchedule(ws); return; }
        if (msg.type === 'delete_note_id' && typeof msg.id === 'string') {
          notesSchedule.notes = notesSchedule.notes.filter((x) => x.id !== msg.id);
          saveNotesSchedule(); broadcastNotesSchedule(); return;
        }
        if (msg.type === 'delete_schedule_id' && typeof msg.id === 'string') {
          notesSchedule.schedules = notesSchedule.schedules.filter((x) => x.id !== msg.id);
          saveNotesSchedule(); broadcastNotesSchedule(); return;
        }
        if (msg.type === 'location') {
          if (!validCoords(msg.lat, msg.lon)) {
            ws.send(JSON.stringify({ type: 'location_error', message: 'Titik lokasi tidak valid — ketuk 📍 lagi untuk mengirim ulang.' }));
            return;
          }
          const savedLoc = rememberLocation(ws, msg.lat, msg.lon, msg.ts, msg.accuracy);
          // Nama jalan/daerah titik ini (best-effort, maks. ~5 dtk) supaya
          // aplikasi bisa menampilkan titik yang diterima Nusa dan
          // Chandra bisa memeriksa akurasinya sendiri.
          const label = await reverseGeocodeLabel(savedLoc.lat, savedLoc.lon);
          if (label && lastKnownLocation === savedLoc) savedLoc.label = label;
          // Konfirmasi ke aplikasi (tanpa menggemakan koordinat) supaya
          // aplikasi hanya bilang "diterima Nusa" setelah benar-benar
          // diterima server, lengkap dengan akurasi + nama daerahnya.
          ws.send(JSON.stringify({
            type: 'location_ack', at: savedLoc.at,
            accuracy: savedLoc.accuracy, label: label || null,
            coarse: Boolean(savedLoc.accuracy && savedLoc.accuracy > 100),
          }));
          // Beri tahu sesi Live yang sedang aktif bahwa titik baru saja
          // diterima (tanpa koordinat, tanpa memicu jawaban: turnComplete
          // false) supaya Nusa tidak bilang "data belum masuk" — alat
          // current_location tetap sumber kebenarannya.
          try {
            const L = ws._live;
            if (L && L.active && L.session && L.setupDone && !L.closedByUser) {
              const note = '[Info sistem: titik lokasi GPS Chandra baru saja diterima server lewat tombol 📍' +
                (savedLoc.accuracy ? ` (akurasi ±${savedLoc.accuracy} meter)` : '') +
                '. Bila Chandra menanyakan lokasinya, WAJIB pakai alat current_location dan jawab dari hasilnya; jangan bilang data belum masuk.]';
              const r = L.session.sendClientContent({
                turns: [{ role: 'user', parts: [{ text: note }] }],
                turnComplete: false,
              });
              if (r && r.catch) r.catch(() => {});
            }
          } catch (_) { /* konteks Live opsional; ack + alat tetap jalan */ }
          return;
        }
        // Frame kamera terakhir (pratinjau/mode lihat; hanya memori koneksi,
        // tidak disimpan) dan foto segar (untuk satu giliran saja). Selagi
        // Mode Live aktif dan kamera terbuka, frame juga diteruskan masuk
        // ke sesi Live sebagai video realtime — Nusa melihat sambil tetap
        // bersuara Puck. Foto eksplisit diteruskan walau panel sudah
        // ditutup (gambar itu sengaja dikirim untuk dilihat).
        if (msg.type === 'frame' && typeof msg.data === 'string') {
          const img = cleanImageData(msg.data);
          if (img) {
            ws._frame = img; ws._frameAt = Date.now(); ws._frameSeq = (ws._frameSeq || 0) + 1;
            if (ws._cameraOpen === undefined) setCameraOpen(ws, true); // aplikasi lama tanpa pesan camera_open
            // look=true: frame jawaban look_and_answer (request_frame) —
            // diteruskan seketika, tidak kena batas cadence 5 detik.
            forwardFrameToLive(ws, img, msg.look === true);
          }
          return;
        }
        if (msg.type === 'photo' && typeof msg.data === 'string') {
          const img = cleanImageData(msg.data);
          if (img) {
            ws._frame = img; ws._frameFresh = true; ws._frameAt = Date.now(); ws._frameSeq = (ws._frameSeq || 0) + 1;
            forwardFrameToLive(ws, img, true);
          }
          return;
        }
        // Peristiwa gerakan dari aplikasi: hanya diproses bila deteksi
        // sudah diaktifkan perintah Chandra (gerbang di handleMotionEvent).
        if (msg.type === 'motion_event' && typeof msg.data === 'string') {
          const img = cleanImageData(msg.data);
          if (img) handleMotionEvent(ws, img).catch(() => {});
          return;
        }
        // Aplikasi memberi tahu stream kamera benar-benar terbuka (panel
        // dibuka manual atau lewat perintah): gerbang penerusan frame ke
        // Live dibuka.
        if (msg.type === 'camera_open') {
          setCameraOpen(ws, true);
          return;
        }
        // Aplikasi menutup panel kamera: bersihkan status lihat/frame di
        // server supaya pertanyaan berikutnya tidak memakai frame lama,
        // dan hentikan penerusan frame ke sesi Live.
        if (msg.type === 'live_off') {
          setCameraOpen(ws, false);
          ws._motionDetect = false;
          ws._liveView = false;
          ws._frame = null;
          ws._frameFresh = false;
          ws._frameAt = 0;
          return;
        }
        // --- Mode Live (suara realtime Gemini Live) ---
        // live_start: buka sesi Live (model gemini-4-live, suara Puck).
        // live_stop: tutup sesi. live_audio: PCM 16 kHz dari mic HP
        // (base64) diteruskan ke sesi Live. live_text: pesan ketik yang
        // dijawab lewat suara Live (bukan jalur turn-based).
        if (msg.type === 'live_start') { ws._liveWanted = true; startLiveSession(ws, msg.claim === true); return; }
        if (msg.type === 'live_stop') { ws._liveWanted = false; ws._pendingLiveTexts = []; stopLiveSession(ws, 'user'); return; }
        // live_restart: watchdog aplikasi mendeteksi sesi diam — restart
        // sesi di tempat (tanpa live_closed), aplikasi tetap di Mode Live.
        if (msg.type === 'live_restart') {
          // Penjaga anti-loop: bila sesi Live baru saja menunjukkan
          // aktivitas server (transkrip/tool/giliran [DIAM] <45 dtk),
          // sesi TIDAK mati — watchdog aplikasi hanya tidak melihat
          // respons model. Jangan restart; kirim sinyal hidup saja.
          const Lr = ws._live;
          if (Lr && Lr.active && Lr.lastServerActivityAt && Date.now() - Lr.lastServerActivityAt < 45000) {
            console.log('[live] live_restart diabaikan — sesi baru saja aktif (watchdog terlalu dini)');
            sendLiveAlive(ws, Lr, true);
            return;
          }
          restartLiveSession(ws, 'watchdog aplikasi');
          return;
        }
        if (msg.type === 'live_audio' && typeof msg.data === 'string') {
          if (msg.data.length > 0 && msg.data.length <= 100000 && /^[A-Za-z0-9+/=]+$/.test(msg.data)) {
            handleLiveAudioChunk(ws, Buffer.from(msg.data, 'base64'));
          }
          return;
        }
        if (msg.type === 'live_text' && typeof msg.text === 'string' && msg.text.trim()) {
          // Selagi sesi menyambung ulang teks diantre, bukan dibuang
          // diam-diam (dulu hilang -> Nusa terasa keputus/tidak jawab).
          queueLiveText(ws, msg.text);
          return;
        }
        if (msg.type === 'text' && typeof msg.text === 'string' && msg.text.trim()) {
          const text = msg.text.trim();
          if (isPlainStopCommand(text) && ws._motionDetect) {
            stopMotionDetectOnly(ws);
            ws.send(JSON.stringify({ type: 'state', state: ws._liveWanted ? 'LISTENING' : 'IDLE' }));
            return;
          }
          if (isPlainStopCommand(text) && mediaStopContext(ws)) {
            handleMusicControlCommand(ws, text);
            ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
            console.log('[live] Berhenti teks di konteks media — media saja yang berhenti');
            return;
          }
          if (isStopCommand(text) && !ws._musicPlaying) {
            if (ws._liveWanted) {
              setNusaStandby(ws, ws._live, true);
              ws.send(JSON.stringify({ type: 'sleep', keepLive: true }));
              ws.send(JSON.stringify({ type: 'state', state: 'LISTENING' }));
              console.log('[tidur] Perintah berhenti (teks) — siaga sampai dipanggil Nusa, sesi Live tetap hidup:', text.slice(0, 40));
              return;
            }
            ws.send(JSON.stringify({ type: 'sleep', text: SLEEP_GOODBYE }));
            ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
            console.log('[tidur] Perintah berhenti:', text.slice(0, 40));
            return;
          }
          const standbyTextCmd = parseStandbyCommand(text);
          if (standbyTextCmd && !(nusaStandby(ws, ws._live) && !isWakeCall(text))) {
            setNusaStandby(ws, ws._live, true);
            applyStandbyMusicClause(ws, standbyTextCmd);
            ws.send(JSON.stringify({ type: 'transcript', text }));
            ws.send(JSON.stringify({ type: 'reply', text: 'Siap, saya diam dulu, Chandra.' }));
            if (ws._liveWanted) ws.send(JSON.stringify({ type: 'sleep', keepLive: true }));
            ws.send(JSON.stringify({ type: 'state', state: ws._liveWanted ? 'LISTENING' : 'IDLE' }));
            console.log('[live] Perintah diam (teks) — siaga sampai dipanggil Nusa:', text.slice(0, 40));
            return;
          }
          if (handlePendingConfirmation(ws, text)) return;
          // Mode Live permanen: selagi saklar Live nyala, teks tidak
          // pernah dijawab jalur lama (TTS Puck/Edge — suara berubah).
          // Perintah regex tetap jalan tanpa teks pengakuan lokal;
          // obrolan diantre/dijawab sesi Live.
          if (ws._liveWanted) {
            if (handleVolumeCommand(ws, text, { live: true })) return;
            if (handleMusicControlCommand(ws, text)) return;
            if (handleMusicCommand(ws, text)) return;
            if (handleAudioCommand(ws, text, { live: true })) return;
            if (handleMotionDetectCommand(ws, text, { live: true })) return;
            if (handleLiveViewCommand(ws, text, { live: true })) return;
            if (handleCameraCommand(ws, text, { live: true })) return;
            queueLiveText(ws, text);
            return;
          }
          if (handleVolumeCommand(ws, text)) return;
          if (handleMusicControlCommand(ws, text)) return;
          if (handleMusicCommand(ws, text)) return;
          if (handleAudioCommand(ws, text)) return;
          if (handleMotionDetectCommand(ws, text)) return;
          if (handleLiveViewCommand(ws, text)) return;
          if (handleCameraCommand(ws, text)) return;
          if (!GEMINI_API_KEY && !GROQ_API_KEY) {
            ws.send(JSON.stringify({ type: 'error', message: 'Backend belum dikonfigurasi: GEMINI_API_KEY dan GROQ_API_KEY tidak ada. Ini bukan demo — tidak ada jawaban lokal.' }));
            return;
          }
          try {
            ws.send(JSON.stringify({ type: 'state', state: 'THINKING' }));
            await runTurn(ws, history, text);
          } catch (e) {
            ws.send(JSON.stringify({ type: 'error', message: String(e.message || e) }));
            ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
          }
        }
      } catch (_) {}
      return;
    }
    // Audio mic Live biner: byte pertama 0x01, sisanya PCM16 16 kHz.
    if (Buffer.isBuffer(raw) && raw.length > 1 && raw[0] === 1) {
      if (ws._liveWanted) handleLiveAudioChunk(ws, raw.subarray(1));
      return;
    }
    // Mode Live permanen: audio binary jalur lama (Whisper -> TTS
    // cadangan) tidak pernah diproses selagi saklar Live nyala —
    // suara Chandra masuk lewat live_audio ke sesi Puck.
    if (ws._liveWanted) {
      console.log('[live] Audio jalur lama diabaikan selagi Mode Live nyala');
      return;
    }
    if (!GROQ_API_KEY) {
      ws.send(JSON.stringify({ type: 'error', message: 'Backend belum dikonfigurasi: GROQ_API_KEY tidak ada (dibutuhkan untuk transkripsi suara/Whisper). Ini bukan demo — tidak ada jawaban lokal.' }));
      return;
    }
    try {
      ws.send(JSON.stringify({ type: 'state', state: 'THINKING' }));
      const text = correctUserTranscript(await groqTranscribe(raw, 'audio/webm'));
      if (!text) {
        ws.send(JSON.stringify({ type: 'error', message: 'Suara tidak terdengar jelas. Coba bicara lagi.' }));
        return;
      }
      if (nusaStandby(ws, ws._live) && !isWakeCall(text)) {
        console.log('[live] Siaga ngobrol dulu (suara lama) — ucapan diabaikan');
        ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
        return;
      }
      if (nusaStandby(ws, ws._live) && isWakeCall(text)) setNusaStandby(ws, ws._live, false);
      ws.send(JSON.stringify({ type: 'transcript', text }));
      if (isStandbyCommand(text)) {
        setNusaStandby(ws, ws._live, true);
        applyStandbyMusicClause(ws, parseStandbyCommand(text));
        ws.send(JSON.stringify({ type: 'reply', text: 'Siap, saya diam dulu, Chandra.' }));
        ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
        return;
      }
      if (isPlainStopCommand(text) && ws._motionDetect) {
        stopMotionDetectOnly(ws);
        ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
        return;
      }
      if (isPlainStopCommand(text) && mediaStopContext(ws)) {
        handleMusicControlCommand(ws, text);
        ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
        return;
      }
      if (isStopCommand(text) && !ws._musicPlaying) {
        ws.send(JSON.stringify({ type: 'sleep', text: SLEEP_GOODBYE }));
        ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
        console.log('[tidur] Perintah berhenti (suara):', text.slice(0, 40));
        return;
      }
      if (handlePendingConfirmation(ws, text)) return;
      if (handleVolumeCommand(ws, text)) return;
      if (handleMusicControlCommand(ws, text)) return;
      if (handleMusicCommand(ws, text)) return;
      if (handleAudioCommand(ws, text)) return;
      if (handleMotionDetectCommand(ws, text)) return;
      if (handleLiveViewCommand(ws, text)) return;
      if (handleCameraCommand(ws, text)) return;
      // Turn suara: tempel lokasi GPS terakhir (kalau tombol Lokasi aktif)
      // supaya Nusa menjawab arah dari posisi pengguna saat ini.
      const voiceLoc = currentLocation(ws);
      const userText = voiceLoc ? `${text} [lokasi saya: ${voiceLoc.lat.toFixed(5)}, ${voiceLoc.lon.toFixed(5)}]` : text;
      await runTurn(ws, history, userText);
    } catch (e) {
      ws.send(JSON.stringify({ type: 'error', message: String(e.message || e) }));
      ws.send(JSON.stringify({ type: 'state', state: 'IDLE' }));
    }
  });

  // Browser putus: tutup sesi Live-nya (tanpa kirim apa pun — socket mati),
  // batalkan reconnect yang tertunda supaya tidak nyambung ke mana-mana.
  ws.on('close', (code, reason) => {
    reconnectStats.wsDrops++;
    reconnectStats.lastWsCloseCode = code || null;
    reconnectStats.lastWsPlatform = ws._platform || 'web';
    // Sebab putus dicatat eksplisit supaya log berikutnya bukti, bukan
    // tebakan: 4001 = duplikat digantikan, pong-timeout = server yang
    // menerminasi, 1006 = sambungan hilang tanpa penutup rapi (proxy/
    // jaringan memutus di tengah — pola log 2026-12-16 malam).
    const cause = ws._closeCause || (code === 4001 ? 'duplicate-4001'
      : code === 1006 ? 'abnormal-1006-proxy/network'
      : code === 1000 ? 'normal' : code === 1001 ? 'going-away' : 'code-' + (code || '-'));
    reconnectStats.lastWsCloseCause = cause;
    const nowMs = Date.now();
    const ageS = (t) => t ? Math.round((nowMs - t) / 1000) : -1;
    const reasonText = String(reason || '').replace(/[^a-zA-Z0-9 _.-]/g, '').slice(0, 60);
    console.log(`[ws] Koneksi aplikasi putus (kode ${code || '-'}, sebab=${cause}${reasonText ? ' alasan=' + reasonText : ''}, platform=${ws._platform || 'web'}, cid=${String(ws._clientId || '-').slice(0, 12)} tab=${String(ws._tabId || '-').slice(0, 12)}, durasi ${Math.round((nowMs - (ws._connectedAt || nowMs)) / 1000)} dtk, frameTerakhir ${ageS(ws._lastFrameAt)} dtk lalu, pongTerakhir ${ageS(ws._lastPongAt)} dtk lalu, audioTerakhir ${ws._lastAudioAt ? ageS(ws._lastAudioAt) + ' dtk lalu' : 'tidak ada'}, total putus ${reconnectStats.wsDrops})`);
    if (ws._live) {
      const L = ws._live;
      if (ws._clientId && !L.closedByUser) {
        // Tahan sesi Live untuk reattach; jangan dibersihkan sekarang.
        ws._live = null;
        detachLiveSession(ws, L);
        return;
      }
      console.log('[live] Koneksi browser putus — sesi Live dibersihkan (aplikasi akan menyambung ulang sendiri saat WS kembali)');
      liveSavePartialTurn(ws); // giliran yang sedang berjalan jangan hilang
      clearLiveDeviceCloseTimer(L);
      L.closedByUser = true;
      clearLiveRolloverTimer(L);
      if (L.reconnectTimer) clearTimeout(L.reconnectTimer);
      ws._live = null;
      if (L.session) { try { const r = L.session.close(); if (r && r.catch) r.catch(() => {}); } catch (_) {} }
    }
  });
});

server.listen(PORT, () => {
  console.log(`Nusa voice backend jalan di port ${PORT} — gemini: ${Boolean(GEMINI_API_KEY)} (${GEMINI_MODEL} -> ${GEMINI_FALLBACK_MODEL}), groq: ${Boolean(GROQ_API_KEY)}, piper: ${fs.existsSync(PIPER_BIN) && fs.existsSync(PIPER_MODEL)} (${PIPER_BIN}), live: ${GEMINI_LIVE_MODEL}/${GEMINI_LIVE_VOICE} (sdk: ${Boolean(loadLiveSDK()) ? 'ya' : 'tidak'})`);
});
