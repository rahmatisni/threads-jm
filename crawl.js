#!/usr/bin/env node
/*
 * Crawling Threads dengan Playwright (langkah 1 alur penelitian, CRISP-DM fase 2).
 *
 * Pemakaian:
 *   node crawl.js --login              buka Google Chrome untuk login ke Threads (sekali; sesi disimpan)
 *   node crawl.js                      crawling semua kata kunci di config.json
 *   node crawl.js --dari 01-01-2026 --sampai 30-11-2026 --limit 300
 *   node crawl.js --tab TOP            tab "Teratas" (bawaan dari config.json: RECENT = "Terbaru")
 *   node crawl.js --balasan            ambil balasan dari percakapan yang paling ramai
 *   node crawl.js --headless           jalankan browser tanpa jendela
 *   node crawl.js --verbose            tampilkan detail per guliran
 *
 * Login, pilih salah satu:
 *   a) node crawl.js --login  -> login di jendela Chrome yang terbuka; sesi disimpan di .threads-profile/
 *   b) login ke threads.com di browser biasa, lalu salin cookie `sessionid` ke berkas .env:
 *        THREADS_SESSIONID=...
 *      Cara ini dipakai jika captcha di jendela --login sulit diakses.
 * Folder .threads-profile/ dan berkas .env berisi sesi akun: jangan dibagikan.
 * Hasil: data/raw/<kata_kunci>.csv, data/raw/thread_<id>.csv, dan data/raw/log_crawling.csv
 *
 * Cara kerja: halaman pencarian Threads dibuka di Chrome (atau Chromium Playwright), lalu digulir. Data unggahan diambil dari JSON yang
 * dikirim server ke halaman (bukan dari tampilan), jadi teks, waktu, dan jumlah interaksi tetap utuh.
 * Pencarian Threads tidak punya filter tanggal: rentang tanggal disaring setelah data diambil.
 */
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = __dirname;
const RAW = path.join(ROOT, 'data', 'raw');
const PROFIL = path.join(ROOT, '.threads-profile');
const BASE = 'https://www.threads.com';
const KOLOM = ['post_id', 'conversation_id', 'created_at', 'username', 'post_url', 'text', 'topic_tag',
               'reply_to_username', 'reply_to_post_id', 'reply_count', 'repost_count', 'quote_count', 'like_count', 'media_type', 'kata_kunci'];

// ------------------------------------------------------------------ argumen
function bacaArgumen(argv) {
  const opsi = { verbose: false, balasan: false, login: false, headless: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const nilai = () => {
      if (i + 1 >= argv.length) throw new Error(`Argumen ${a} butuh nilai`);
      return argv[++i];
    };
    if (a === '--dari') opsi.dari = nilai();
    else if (a === '--sampai') opsi.sampai = nilai();
    else if (a === '--limit') opsi.limit = parseInt(nilai(), 10);
    else if (a === '--tab') opsi.tab = nilai().toUpperCase();
    else if (a === '--maks-thread') opsi.maksThread = parseInt(nilai(), 10);
    else if (a === '--balasan') opsi.balasan = true;
    else if (a === '--login') opsi.login = true;
    else if (a === '--headless') opsi.headless = true;
    else if (a === '--verbose') opsi.verbose = true;
    else if (a === '-h' || a === '--help') {
      console.log(fs.readFileSync(__filename, 'utf8').split('*/')[0]);
      process.exit(0);
    } else throw new Error(`Argumen tidak dikenal: ${a}`);
  }
  if (opsi.tab && !['RECENT', 'TOP'].includes(opsi.tab)) throw new Error('--tab harus RECENT atau TOP');
  return opsi;
}

// DD-MM-YYYY -> Date (awal hari, waktu lokal)
function bacaTanggal(s) {
  const m = /^(\d{2})-(\d{2})-(\d{4})$/.exec(s || '');
  if (!m) throw new Error(`Format tanggal harus DD-MM-YYYY: ${s}`);
  return new Date(Number(m[3]), Number(m[2]) - 1, Number(m[1]));
}

// ------------------------------------------------------------------ CSV (RFC 4180)
function parseCsv(teks) {
  const baris = [];
  let kolom = [], sel = '', kutip = false;
  for (let i = 0; i < teks.length; i++) {
    const c = teks[i];
    if (kutip) {
      if (c === '"') {
        if (teks[i + 1] === '"') { sel += '"'; i++; } else kutip = false;
      } else sel += c;
    } else if (c === '"') kutip = true;
    else if (c === ',') { kolom.push(sel); sel = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && teks[i + 1] === '\n') i++;
      kolom.push(sel); baris.push(kolom); kolom = []; sel = '';
    } else sel += c;
  }
  if (sel !== '' || kolom.length) { kolom.push(sel); baris.push(kolom); }
  const kepala = baris.shift() || [];
  return baris.filter(b => b.length > 1 || b[0] !== '').map(b => Object.fromEntries(kepala.map((k, j) => [k, b[j]])));
}

const csvSel = v => {
  const s = v === undefined || v === null ? '' : String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

function tulisCsv(file, rows) {
  const isi = [KOLOM.join(','), ...rows.map(r => KOLOM.map(k => csvSel(r[k])).join(','))].join('\n') + '\n';
  fs.writeFileSync(file, isi);
}

function tambahLog(baris) {
  const file = path.join(RAW, 'log_crawling.csv');
  const kolom = ['kata_kunci', 'kelompok', 'berkas', 'jumlah', 'terkumpul', 'detik', 'waktu', 'catatan'];
  if (!fs.existsSync(file)) fs.writeFileSync(file, kolom.join(',') + '\n');
  fs.appendFileSync(file, kolom.map(k => csvSel(baris[k])).join(',') + '\n');
}

const namaBerkas = kk => kk.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
const normal = t => String(t || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();

// ------------------------------------------------------------------ JSON Threads -> baris
// Satu objek "post" Threads punya pk, code, taken_at, user.username, caption.text, text_post_app_info.
function jadiUnggahan(p) {
  if (!p || typeof p !== 'object' || Array.isArray(p)) return null;
  const pk = p.pk != null ? String(p.pk) : (typeof p.id === 'string' ? p.id.split('_')[0] : null);
  const username = p.user && p.user.username;
  if (!pk || !p.code || !p.taken_at || !username) return null;
  const info = p.text_post_app_info || {};
  let teks = (p.caption && p.caption.text) || '';
  const frag = info.text_fragments && info.text_fragments.fragments;
  if (!teks && Array.isArray(frag)) teks = frag.map(f => (f && f.plaintext) || '').join('');
  const jenis = { 1: 'gambar', 2: 'video', 8: 'carousel', 19: 'teks' };
  return {
    post_id: pk,
    conversation_id: pk,
    created_at: new Date(Number(p.taken_at) * 1000).toISOString(),
    username,
    post_url: `${BASE}/@${username}/post/${p.code}`,
    text: teks,
    topic_tag: (info.tag_header && (info.tag_header.display_name || info.tag_header.name)) || '',
    reply_to_username: (info.reply_to_author && info.reply_to_author.username) || '',
    reply_to_post_id: info.reply_to_post_id ? String(info.reply_to_post_id) : '',
    reply_count: info.direct_reply_count ?? '',
    repost_count: info.repost_count ?? info.reshare_count ?? '',
    quote_count: info.quote_count ?? '',
    like_count: p.like_count ?? '',
    media_type: jenis[p.media_type] || (p.media_type ?? ''),
  };
}

// Telusuri JSON apa pun dan kumpulkan unggahan. Dalam satu "thread_items", unggahan pertama dianggap akar
// percakapan; jika unggahan itu sendiri balasan, induknya (reply_to_post_id) dipakai sebagai id percakapan.
// Unggahan yang dikutip (quote) di dalam unggahan lain tidak ikut diambil.
function kumpulkan(node, hasil, akar = null) {
  if (Array.isArray(node)) { for (const x of node) kumpulkan(x, hasil, akar); return; }
  if (!node || typeof node !== 'object') return;
  if (Array.isArray(node.thread_items)) {
    const pertama = node.thread_items.map(it => it && it.post).filter(Boolean).map(jadiUnggahan).find(Boolean);
    const idAkar = pertama ? pertama.post_id : akar;
    for (const it of node.thread_items) kumpulkan(it, hasil, idAkar);
    for (const [k, v] of Object.entries(node)) if (k !== 'thread_items') kumpulkan(v, hasil, akar);
    return;
  }
  const u = jadiUnggahan(node);
  if (u) {
    u.conversation_id = akar && akar !== u.post_id ? akar : (u.reply_to_post_id || u.post_id);
    if (!hasil.has(u.post_id)) hasil.set(u.post_id, u);
    return;
  }
  for (const v of Object.values(node)) kumpulkan(v, hasil, akar);
}

function parseJsonLonggar(teks) {
  const t = String(teks || '').replace(/^for \(;;\);/, '').trim();
  if (!t || (t[0] !== '{' && t[0] !== '[')) return [];
  try { return [JSON.parse(t)]; } catch (_) { /* bisa berupa beberapa JSON per baris */ }
  const out = [];
  for (const b of t.split('\n')) { try { out.push(JSON.parse(b)); } catch (_) { /* lewati */ } }
  return out;
}

// ------------------------------------------------------------------ browser
function muatPlaywright() {
  try {
    return require('playwright');
  } catch (_) {
    console.error('Playwright belum terpasang. Jalankan `npm install` lalu `npx playwright install chromium`.');
    process.exit(1);
  }
}

function bacaEnv(file) {
  const hasil = {};
  if (!fs.existsSync(file)) return hasil;
  for (const baris of fs.readFileSync(file, 'utf8').split(/\r?\n/)) {
    const b = baris.trim();
    if (!b || b.startsWith('#') || !b.includes('=')) continue;
    const i = b.indexOf('=');
    hasil[b.slice(0, i).trim()] = b.slice(i + 1).trim().replace(/^["']|["']$/g, '');
  }
  return hasil;
}

// Google Chrome asli dipakai jika terpasang: halaman login dan captcha tampil seperti di browser biasa.
// THREADS_BROWSER=chromium memaksa Chromium bawaan Playwright.
async function bukaBrowser(headless) {
  const { chromium } = muatPlaywright();
  fs.mkdirSync(PROFIL, { recursive: true });
  const pilihan = (process.env.THREADS_BROWSER || 'chrome').toLowerCase();
  const opsi = { headless, locale: 'id-ID', viewport: { width: 1280, height: 900 } };
  try {
    if (pilihan === 'chrome') {
      try {
        return await chromium.launchPersistentContext(PROFIL, { ...opsi, channel: 'chrome' });
      } catch (e) {
        if (!/Chromium distribution 'chrome' is not found|Executable doesn't exist/i.test(e.message)) throw e;
        console.log('Google Chrome tidak ditemukan; memakai Chromium bawaan Playwright.');
      }
    }
    return await chromium.launchPersistentContext(PROFIL, opsi);
  } catch (e) {
    if (/Executable doesn't exist|ProcessSingleton|SingletonLock/i.test(e.message)) {
      console.error(/Executable/.test(e.message)
        ? 'Chromium belum terpasang. Jalankan `npx playwright install chromium`.'
        : 'Profil browser sedang dipakai jendela lain. Tutup jendela browser crawl.js yang masih terbuka.');
      process.exit(1);
    }
    throw e;
  }
}

// Cookie dari .env (THREADS_SESSIONID, opsional THREADS_CSRFTOKEN dan THREADS_DS_USER_ID) dimasukkan ke browser.
async function pasangCookieEnv(ctx) {
  const env = { ...bacaEnv(path.join(ROOT, '.env')), ...process.env };
  const peta = { sessionid: env.THREADS_SESSIONID, csrftoken: env.THREADS_CSRFTOKEN, ds_user_id: env.THREADS_DS_USER_ID };
  const cookies = Object.entries(peta).filter(([, v]) => v && v.trim()).map(([name, value]) => ({
    name, value: decodeURIComponent(value.trim()), domain: '.threads.com', path: '/', secure: true,
    httpOnly: name !== 'csrftoken', sameSite: 'Lax',
  }));
  if (!cookies.length) return false;
  if (!peta.sessionid) {
    console.error('THREADS_SESSIONID di .env kosong; cookie lain tidak cukup untuk login.');
    return false;
  }
  await ctx.addCookies(cookies);
  return true;
}

async function sudahLogin(ctx) {
  const cookies = await ctx.cookies(BASE);
  return cookies.some(c => c.name === 'sessionid' && c.value);
}

async function login() {
  const ctx = await bukaBrowser(false);
  const page = ctx.pages()[0] || await ctx.newPage();
  await page.goto(`${BASE}/login`);
  console.log('Login ke Threads di jendela browser yang terbuka (bisa lewat akun Instagram).');
  console.log('Sebaiknya pakai akun sekunder. Menunggu login selesai (maks. 10 menit)...');
  const batas = Date.now() + 10 * 60 * 1000;
  while (Date.now() < batas) {
    if (await sudahLogin(ctx)) {
      await page.waitForTimeout(3000);
      console.log('Login berhasil; sesi disimpan di .threads-profile/. Sekarang jalankan: node crawl.js');
      await ctx.close();
      return;
    }
    await page.waitForTimeout(2000);
  }
  await ctx.close();
  console.error('Login tidak terdeteksi dalam 10 menit. Jalankan `node crawl.js --login` lagi.');
  process.exit(1);
}

// Buka URL, gulir, dan kumpulkan unggahan dari JSON halaman awal dan dari respons jaringan.
// berhenti(baruRonde, semua) dipanggil tiap ronde; kembalikan true untuk berhenti.
async function gulirDanKumpulkan(page, url, { jeda, maksDiam, verbose, berhenti, akar }) {
  const hasil = new Map();
  const status = { rateLimit: false, login: false };
  const tangkap = async resp => {
    const u = resp.url();
    if (!/threads\.(com|net)\/(api|graphql)/.test(u)) return;
    if (resp.status() === 429) { status.rateLimit = true; return; }
    try {
      for (const j of parseJsonLonggar(await resp.text())) kumpulkan(j, hasil, akar);
    } catch (_) { /* respons tanpa isi */ }
  };
  page.on('response', tangkap);
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.waitForTimeout(4000);
    // Pengunjung yang belum login (atau cookie-nya tidak berlaku) melihat tautan/tombol Login di halaman.
    if (/\/login/.test(page.url()) || await page.$('a[href^="/login"]')) {
      status.login = true;
      return { hasil, status };
    }
    const skrip = await page.$$eval('script[type="application/json"]', els => els.map(e => e.textContent));
    for (const s of skrip) for (const j of parseJsonLonggar(s)) kumpulkan(j, hasil, akar);

    let diam = 0;
    for (let ronde = 1; ronde <= 400; ronde++) {
      const sebelum = new Set(hasil.keys());
      await page.mouse.wheel(0, 6000);
      await page.waitForTimeout(jeda * 1000);
      const baru = [...hasil.values()].filter(r => !sebelum.has(r.post_id));
      if (verbose) console.log(`    ronde ${ronde}: +${baru.length} (total ${hasil.size})`);
      if (status.rateLimit) break;
      if (berhenti(baru, hasil)) break;
      diam = baru.length ? 0 : diam + 1;
      if (diam >= maksDiam) break;
    }
  } finally {
    page.off('response', tangkap);
  }
  return { hasil, status };
}

// ------------------------------------------------------------------ utama
async function main() {
  const [mayor] = process.versions.node.split('.').map(Number);
  if (mayor < 20) {
    console.error(`Node ${process.version} terlalu lama untuk Playwright. Pakai Node 22: jalankan \`nvm use\` di folder ini.`);
    process.exit(1);
  }
  const opsi = bacaArgumen(process.argv.slice(2));
  if (opsi.login) return login();

  const cfg = JSON.parse(fs.readFileSync(path.join(ROOT, 'config.json'), 'utf8'));
  const c = cfg.crawling;
  fs.mkdirSync(RAW, { recursive: true });

  const ctx = await bukaBrowser(opsi.headless);
  try {
    if (await pasangCookieEnv(ctx)) console.log('Memakai cookie sessionid dari .env');
    if (!(await sudahLogin(ctx))) {
      console.error('Belum login ke Threads. Jalankan `node crawl.js --login`, atau isi THREADS_SESSIONID di .env ' +
                    '(lihat README).');
      process.exitCode = 1;
      return;
    }
    const page = ctx.pages()[0] || await ctx.newPage();
    if (opsi.balasan) await ambilBalasan(page, opsi, c);
    else await crawlKataKunci(page, opsi, c, cfg.kata_kunci);
  } finally {
    await ctx.close();
  }
  ringkasan();
}

async function crawlKataKunci(page, opsi, c, daftar) {
  const dari = bacaTanggal(opsi.dari || c.tanggal_mulai);
  const sampaiAwal = bacaTanggal(opsi.sampai || c.tanggal_selesai);
  const sampai = new Date(sampaiAwal.getTime() + 24 * 3600 * 1000); // inklusif sampai akhir hari
  const limit = opsi.limit || c.limit_per_kata_kunci;
  const tab = opsi.tab || c.tab || 'RECENT';
  const wajibKata = c.wajib_memuat_kata_kunci !== false;
  if (dari < new Date(2023, 6, 5)) {
    console.log('Catatan: Threads baru diluncurkan 5 Juli 2023; tidak ada unggahan sebelum tanggal itu.');
  }

  console.log(`Crawling ${daftar.length} kata kunci | ${opsi.dari || c.tanggal_mulai} s.d. ` +
              `${opsi.sampai || c.tanggal_selesai} | limit ${limit} | tab ${tab}`);
  for (const { kata_kunci: kk, kelompok } of daftar) {
    const nama = namaBerkas(kk);
    const tujuan = path.join(RAW, `${nama}.csv`);
    if (fs.existsSync(tujuan)) { console.log(`[lewati] ${kk} (sudah ada)`); continue; }
    console.log(`[crawl] ${kk}`);
    const kata = normal(kk).split(' ');
    const cocok = r => {
      const t = new Date(r.created_at);
      if (t < dari || t >= sampai) return false;
      if (!wajibKata) return true;
      const isi = ` ${normal(r.text)} ${normal(r.topic_tag)} `;
      return kata.every(w => isi.includes(` ${w} `)) || isi.includes(` ${kata.join('')} `);
    };
    const url = `${BASE}/search?q=${encodeURIComponent(kk)}&serp_type=default` + (tab === 'RECENT' ? '&filter=recent' : '');
    const t0 = Date.now();
    let tuaBeruntun = 0;
    const { hasil, status } = await gulirDanKumpulkan(page, url, {
      jeda: c.jeda_detik, maksDiam: c.maks_gulir_tanpa_data_baru || 5, verbose: opsi.verbose,
      berhenti: (baru, semua) => {
        if ([...semua.values()].filter(cocok).length >= limit) return true;
        // Tab Terbaru urut dari yang paling baru: berhenti jika dua ronde berturut-turut hanya berisi data lama.
        if (tab === 'RECENT' && baru.length) {
          tuaBeruntun = baru.every(r => new Date(r.created_at) < dari) ? tuaBeruntun + 1 : 0;
          if (tuaBeruntun >= 2) return true;
        }
        return false;
      },
    });
    if (status.login) {
      console.error('Sesi login Threads habis atau cookie tidak berlaku. Jalankan `node crawl.js --login`, ' +
                    'atau salin ulang cookie sessionid ke .env, lalu ulangi.');
      process.exitCode = 1;
      return;
    }
    const rows = [...hasil.values()].filter(cocok).slice(0, limit).map(r => ({ ...r, kata_kunci: kk }));
    if (rows.length) tulisCsv(tujuan, rows);
    tambahLog({ kata_kunci: kk, kelompok, berkas: rows.length ? `${nama}.csv` : '', jumlah: rows.length,
                terkumpul: hasil.size, detik: Math.round((Date.now() - t0) / 1000), waktu: new Date().toISOString(),
                catatan: status.rateLimit ? 'rate limit' : '' });
    console.log(`    -> ${rows.length} unggahan sesuai (dari ${hasil.size} yang termuat)`);
    if (status.rateLimit) {
      console.log('\nThreads membatasi permintaan (rate limit). Tunggu sekitar 15–30 menit lalu jalankan ulang; ' +
                  'kata kunci yang sudah selesai akan dilewati.');
      return;
    }
  }
}

async function ambilBalasan(page, opsi, c) {
  const maks = opsi.maksThread || c.maks_thread_balasan;
  const semua = new Map();
  for (const f of fs.readdirSync(RAW).filter(f => f.endsWith('.csv') && !f.startsWith('log_') && !f.startsWith('thread_'))) {
    for (const r of parseCsv(fs.readFileSync(path.join(RAW, f), 'utf8'))) {
      if (r.post_id && !r.reply_to_post_id) semua.set(r.post_id, r);
    }
  }
  const induk = [...semua.values()]
    .filter(r => Number(r.reply_count) > 0)
    .sort((a, b) => Number(b.reply_count) - Number(a.reply_count))
    .slice(0, maks);
  console.log(`Mengambil balasan dari ${induk.length} percakapan teratas`);
  for (const r of induk) {
    const nama = `thread_${r.post_id}`;
    const tujuan = path.join(RAW, `${nama}.csv`);
    if (fs.existsSync(tujuan)) continue;
    console.log(`[thread] ${r.post_url} (${r.reply_count} balasan)`);
    const { hasil, status } = await gulirDanKumpulkan(page, r.post_url, {
      jeda: c.jeda_detik, maksDiam: 3, verbose: opsi.verbose, akar: r.post_id,
      berhenti: (_, s) => s.size >= c.limit_per_thread,
    });
    if (status.login) { console.error('Sesi login Threads habis. Jalankan `node crawl.js --login`.'); return; }
    const rows = [...hasil.values()].slice(0, c.limit_per_thread)
      .map(x => ({ ...x, conversation_id: r.post_id, kata_kunci: `balasan:${r.kata_kunci}` }));
    if (rows.length) tulisCsv(tujuan, rows);
    console.log(`    -> ${rows.length} unggahan`);
    if (status.rateLimit) { console.log('Rate limit Threads. Tunggu sekitar 15–30 menit lalu jalankan ulang.'); return; }
  }
}

function ringkasan() {
  if (!fs.existsSync(RAW)) return;
  let total = 0;
  const ids = new Set();
  for (const f of fs.readdirSync(RAW).filter(f => f.endsWith('.csv') && !f.startsWith('log_'))) {
    const rows = parseCsv(fs.readFileSync(path.join(RAW, f), 'utf8'));
    total += rows.length;
    rows.forEach(r => ids.add(r.post_id));
  }
  console.log(`\nData mentah: ${total} baris, ${ids.size} ID unik di data/raw/`);
  console.log('Langkah berikutnya: python3 analisis.py semua');
}

if (require.main === module) {
  main().catch(e => { console.error(e.message || e); process.exit(1); });
}
module.exports = { jadiUnggahan, kumpulkan, parseJsonLonggar, gulirDanKumpulkan, tulisCsv, parseCsv };
