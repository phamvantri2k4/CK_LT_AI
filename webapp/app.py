import os
import json
import base64
import io
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from PIL import Image

app = Flask(__name__)

# ── Cấu hình đường dẫn model ─────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "mobilenetv2_garbage_best.keras")
LABEL_PATH = os.path.join(BASE_DIR, "..", "models", "label_mapping.json")

# ── Lazy-load model (tránh import TF khi không cần) ──────────────────────────
_model  = None
_labels = None

def get_model():
    global _model, _labels
    if _model is None:
        import tensorflow as tf
        _model  = tf.keras.models.load_model(MODEL_PATH)
        with open(LABEL_PATH, "r", encoding="utf-8") as f:
            _labels = json.load(f)
    return _model, _labels

# ── Mapping nhãn ─────────────────────────────────────────────────────────────
VI_LABEL = {
    "battery":     {"vi": "Pin / Rác nguy hại",          "icon": "⚡", "color": "#ff4444", "cat": "NGUY HẠI"},
    "biological":  {"vi": "Rác hữu cơ",                  "icon": "🌱", "color": "#66bb6a", "cat": "HỮU CƠ"},
    "brown-glass": {"vi": "Thủy tinh màu nâu",           "icon": "🍶", "color": "#a0784a", "cat": "TÁI CHẾ"},
    "cardboard":   {"vi": "Bìa carton",                   "icon": "📦", "color": "#ffb74d", "cat": "TÁI CHẾ"},
    "clothes":     {"vi": "Quần áo cũ",                   "icon": "👕", "color": "#ab47bc", "cat": "TÁI SỬ DỤNG"},
    "green-glass": {"vi": "Thủy tinh màu xanh",          "icon": "🍵", "color": "#26a69a", "cat": "TÁI CHẾ"},
    "metal":       {"vi": "Kim loại",                     "icon": "🔩", "color": "#78909c", "cat": "TÁI CHẾ"},
    "paper":       {"vi": "Giấy",                         "icon": "📄", "color": "#fff176", "cat": "TÁI CHẾ"},
    "plastic":     {"vi": "Nhựa",                         "icon": "🧴", "color": "#42a5f5", "cat": "TÁI CHẾ"},
    "shoes":       {"vi": "Giày dép",                     "icon": "👟", "color": "#ec407a", "cat": "TÁI SỬ DỤNG"},
    "trash":       {"vi": "Rác thải chung",               "icon": "🗑️", "color": "#bdbdbd", "cat": "RÁC THƯỜNG"},
    "white-glass": {"vi": "Thủy tinh trong suốt",        "icon": "🥃", "color": "#e0f7fa", "cat": "TÁI CHẾ"},
}

# ═══════════════════════════════════════════════════════════════════════════════
#  HTML / CSS / JS  ─  toàn bộ frontend nằm ở đây
# ═══════════════════════════════════════════════════════════════════════════════
HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>EcoScan AI · Phân Loại Rác Thải</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap"/>
<style>
/* ── Reset & Vars ─────────────────────────────────────────────── */
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:       #080f0a;
  --surface:  #0d1a10;
  --glass:    rgba(22,46,26,.65);
  --border:   rgba(74,190,80,.18);
  --accent:   #4abe50;
  --accent2:  #a8ff78;
  --text:     #d6f0d8;
  --muted:    #5a7a5c;
  --danger:   #ff5555;
  --warn:     #ffbb33;
  --r:        14px;
}

/* ── Body & Canvas ────────────────────────────────────────────── */
html,body{height:100%;overflow-x:hidden}
body{
  background:var(--bg);
  color:var(--text);
  font-family:'Syne',sans-serif;
  min-height:100vh;
  position:relative;
}

/* animated grid background */
body::before{
  content:'';
  position:fixed;inset:0;
  background-image:
    linear-gradient(rgba(74,190,80,.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(74,190,80,.04) 1px, transparent 1px);
  background-size:40px 40px;
  pointer-events:none;
  z-index:0;
}
/* ambient glow blobs */
body::after{
  content:'';
  position:fixed;
  top:-20%;left:50%;
  transform:translateX(-50%);
  width:70vw;height:70vw;
  background:radial-gradient(ellipse, rgba(74,190,80,.07) 0%, transparent 70%);
  pointer-events:none;z-index:0;
  animation:breathe 8s ease-in-out infinite;
}
@keyframes breathe{0%,100%{opacity:.6;transform:translateX(-50%) scale(1)}50%{opacity:1;transform:translateX(-50%) scale(1.1)}}

/* ── Layout ───────────────────────────────────────────────────── */
.wrap{
  position:relative;z-index:1;
  max-width:900px;margin:0 auto;
  padding:48px 24px 80px;
}

/* ── Header ───────────────────────────────────────────────────── */
header{text-align:center;margin-bottom:52px;animation:fadeDown .8s ease both}
.logo{
  display:inline-flex;align-items:center;gap:10px;
  font-family:'Space Mono',monospace;font-size:.75rem;
  color:var(--accent);letter-spacing:.18em;text-transform:uppercase;
  margin-bottom:18px;
}
.logo-dot{
  width:8px;height:8px;border-radius:50%;background:var(--accent);
  animation:pulse 2s ease-in-out infinite;
}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(74,190,80,.7)}50%{box-shadow:0 0 0 8px rgba(74,190,80,0)}}
h1{
  font-family:'Syne',sans-serif;
  font-size:clamp(2rem,6vw,3.6rem);
  font-weight:800;
  line-height:1.05;
  letter-spacing:-.02em;
  background:linear-gradient(135deg,#a8ff78,#4abe50 40%,#1de9b6);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;
}
.sub{
  margin-top:14px;font-size:1rem;color:var(--muted);
  font-family:'Space Mono',monospace;letter-spacing:.04em;
}

/* ── Upload Zone ─────────────────────────────────────────────── */
.upload-card{
  background:var(--glass);
  border:1.5px dashed var(--border);
  border-radius:var(--r);
  backdrop-filter:blur(18px);
  -webkit-backdrop-filter:blur(18px);
  padding:52px 32px;
  text-align:center;
  cursor:pointer;
  transition:border-color .3s,background .3s,transform .2s;
  animation:fadeUp .8s .15s ease both;
  position:relative;overflow:hidden;
}
.upload-card:hover,.upload-card.dragover{
  border-color:var(--accent);
  background:rgba(74,190,80,.08);
  transform:translateY(-3px);
}
.upload-card::before{
  content:'';position:absolute;inset:0;
  background:radial-gradient(ellipse at 50% 0%, rgba(74,190,80,.06) 0%, transparent 70%);
  opacity:0;transition:opacity .4s;
}
.upload-card:hover::before,.upload-card.dragover::before{opacity:1}

.upload-icon{
  font-size:3.2rem;margin-bottom:16px;
  display:block;animation:float 3s ease-in-out infinite;
}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
.upload-title{font-size:1.15rem;font-weight:600;margin-bottom:8px;color:var(--text)}
.upload-hint{font-size:.82rem;color:var(--muted);font-family:'Space Mono',monospace}
.upload-hint span{color:var(--accent)}
input[type=file]{display:none}

/* ── Preview & Controls ──────────────────────────────────────── */
.preview-wrap{
  display:none;
  gap:24px;
  margin-top:24px;
  animation:fadeUp .5s ease both;
}
.preview-wrap.visible{display:grid;grid-template-columns:1fr 1fr}
@media(max-width:580px){.preview-wrap.visible{grid-template-columns:1fr}}

.preview-card{
  background:var(--glass);
  border:1px solid var(--border);
  border-radius:var(--r);
  backdrop-filter:blur(18px);
  overflow:hidden;
}
.preview-card img{
  width:100%;height:220px;object-fit:cover;display:block;
}
.preview-label{
  padding:10px 14px;
  font-size:.72rem;color:var(--muted);
  font-family:'Space Mono',monospace;letter-spacing:.06em;
}

/* analyse button */
.btn-analyse{
  width:100%;margin-top:0;
  padding:16px;
  background:linear-gradient(135deg,#4abe50,#1de9b6);
  color:#000;
  font-family:'Syne',sans-serif;font-weight:700;font-size:1rem;
  letter-spacing:.04em;
  border:none;border-radius:var(--r);cursor:pointer;
  transition:opacity .25s,transform .2s,box-shadow .25s;
  box-shadow:0 0 0 rgba(74,190,80,0);
  display:flex;align-items:center;justify-content:center;gap:8px;
}
.btn-analyse:hover:not(:disabled){
  opacity:.9;transform:translateY(-2px);
  box-shadow:0 8px 32px rgba(74,190,80,.35);
}
.btn-analyse:disabled{opacity:.45;cursor:not-allowed;transform:none}
.btn-analyse .btn-icon{font-size:1.1rem;transition:transform .4s}
.btn-analyse:hover .btn-icon{transform:rotate(20deg)}

.ctrl-panel{
  background:var(--glass);
  border:1px solid var(--border);
  border-radius:var(--r);
  backdrop-filter:blur(18px);
  padding:22px;
  display:flex;flex-direction:column;gap:16px;justify-content:center;
}
.ctrl-info{
  font-size:.75rem;color:var(--muted);font-family:'Space Mono',monospace;
  line-height:1.7;
}
.ctrl-info b{color:var(--accent)}

/* ── Scan Overlay ────────────────────────────────────────────── */
.scan-wrap{display:none;position:relative;border-radius:var(--r);overflow:hidden}
.scan-wrap.active{display:block}
.scan-line{
  position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,transparent,var(--accent),transparent);
  box-shadow:0 0 12px var(--accent);
  animation:scan 1.6s linear infinite;
  z-index:5;
}
@keyframes scan{0%{top:0}100%{top:100%}}
.scan-corners::before,.scan-corners::after,
.scan-corners>span::before,.scan-corners>span::after{
  content:'';position:absolute;width:18px;height:18px;
  border-color:var(--accent);border-style:solid;
}
.scan-corners::before{top:8px;left:8px;border-width:2px 0 0 2px}
.scan-corners::after{top:8px;right:8px;border-width:2px 2px 0 0}
.scan-corners>span::before{bottom:8px;left:8px;border-width:0 0 2px 2px}
.scan-corners>span::after{bottom:8px;right:8px;border-width:0 2px 2px 0}

/* ── Result Card ─────────────────────────────────────────────── */
.result-wrap{
  margin-top:28px;
  display:none;
  animation:fadeUp .5s ease both;
}
.result-wrap.visible{display:block}

.result-card{
  background:var(--glass);
  border:1px solid var(--border);
  border-radius:var(--r);
  backdrop-filter:blur(18px);
  overflow:hidden;
  position:relative;
}
.result-card::before{
  content:'';position:absolute;top:0;left:0;right:0;height:3px;
  background:linear-gradient(90deg,var(--accent),var(--accent2),#1de9b6);
}

.result-header{
  padding:24px 28px 0;
  display:flex;align-items:center;gap:16px;
}
.result-icon{
  font-size:2.6rem;
  animation:popIn .4s cubic-bezier(.34,1.56,.64,1) both;
}
@keyframes popIn{from{transform:scale(.3);opacity:0}to{transform:scale(1);opacity:1}}
.result-meta{}
.result-cat{
  font-size:.65rem;font-family:'Space Mono',monospace;
  letter-spacing:.14em;font-weight:700;
  padding:3px 8px;border-radius:4px;
  background:rgba(74,190,80,.15);color:var(--accent);
  display:inline-block;margin-bottom:6px;
}
.result-name{
  font-size:1.7rem;font-weight:800;letter-spacing:-.01em;
  line-height:1.1;
}

/* progress bar */
.conf-wrap{padding:20px 28px 24px}
.conf-label{
  display:flex;justify-content:space-between;
  font-size:.72rem;font-family:'Space Mono',monospace;
  color:var(--muted);margin-bottom:8px;
}
.conf-label span:last-child{color:var(--text);font-weight:700}
.conf-bar-bg{
  height:6px;border-radius:3px;
  background:rgba(74,190,80,.1);
  overflow:hidden;
}
.conf-bar{
  height:100%;border-radius:3px;
  background:linear-gradient(90deg,var(--accent),var(--accent2));
  width:0;transition:width 1.2s cubic-bezier(.22,1,.36,1);
  box-shadow:0 0 8px rgba(168,255,120,.4);
}

/* tip */
.result-tip{
  margin:0 28px 24px;
  padding:12px 16px;border-radius:8px;
  font-size:.82rem;color:var(--text);line-height:1.6;
  font-family:'Space Mono',monospace;
}
.result-tip.ok{background:rgba(74,190,80,.08);border-left:3px solid var(--accent)}
.result-tip.warn{background:rgba(255,187,51,.08);border-left:3px solid var(--warn);color:var(--warn)}
.result-tip.err{background:rgba(255,85,85,.08);border-left:3px solid var(--danger);color:var(--danger)}

/* top-k table */
.topk{padding:0 28px 28px}
.topk-title{font-size:.65rem;letter-spacing:.12em;color:var(--muted);margin-bottom:10px;font-family:'Space Mono',monospace}
.topk-row{
  display:flex;align-items:center;gap:10px;
  padding:6px 0;border-bottom:1px solid rgba(74,190,80,.06);
  font-size:.78rem;
}
.topk-row:last-child{border:none}
.topk-icon{width:22px;text-align:center}
.topk-name{flex:1;color:var(--text)}
.topk-pct{font-family:'Space Mono',monospace;color:var(--muted);min-width:50px;text-align:right}
.topk-mini{flex:1;height:3px;border-radius:2px;background:rgba(74,190,80,.08)}
.topk-mini-fill{height:100%;border-radius:2px;background:var(--accent);opacity:.5;transition:width .8s ease}

/* ── Reset button ────────────────────────────────────────────── */
.btn-reset{
  display:block;width:fit-content;
  margin:18px auto 0;
  padding:9px 22px;
  background:transparent;
  color:var(--muted);
  font-family:'Space Mono',monospace;font-size:.72rem;
  border:1px solid var(--border);border-radius:50px;cursor:pointer;
  transition:color .2s,border-color .2s;
}
.btn-reset:hover{color:var(--accent);border-color:var(--accent)}

/* ── Footer ───────────────────────────────────────────────────── */
footer{
  text-align:center;
  margin-top:60px;
  font-family:'Space Mono',monospace;
  font-size:.65rem;color:var(--muted);
  letter-spacing:.1em;
  animation:fadeUp .8s .4s ease both;
}
footer a{color:var(--accent);text-decoration:none}

/* ── Animations ──────────────────────────────────────────────── */
@keyframes fadeDown{from{opacity:0;transform:translateY(-24px)}to{opacity:1;transform:none}}
@keyframes fadeUp{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:none}}

/* ── Spinner ─────────────────────────────────────────────────── */
.spinner{
  width:20px;height:20px;
  border:2px solid rgba(0,0,0,.2);
  border-top-color:#000;
  border-radius:50%;
  animation:spin .7s linear infinite;
  display:none;
}
@keyframes spin{to{transform:rotate(360deg)}}

/* ── Toast ───────────────────────────────────────────────────── */
.toast{
  position:fixed;bottom:28px;left:50%;transform:translateX(-50%) translateY(100px);
  background:rgba(30,50,32,.95);border:1px solid var(--border);
  backdrop-filter:blur(16px);
  border-radius:50px;padding:10px 22px;
  font-size:.8rem;font-family:'Space Mono',monospace;color:var(--text);
  transition:transform .4s cubic-bezier(.34,1.56,.64,1);
  z-index:100;white-space:nowrap;
}
.toast.show{transform:translateX(-50%) translateY(0)}
</style>
</head>
<body>

<div class="wrap">

  <!-- ── Header ─────────────────────────────────────────────── -->
  <header>
    <div class="logo"><div class="logo-dot"></div>EcoScan · AI v1.0</div>
    <h1>Phân Loại<br/>Rác Thải AI</h1>
    <p class="sub">// Deep Learning · MobileNetV2 · 12 loại rác</p>
  </header>

  <!-- ── Upload Zone ───────────────────────────────────────── -->
  <div class="upload-card" id="dropZone">
    <label for="fileInput" style="cursor:pointer;display:block">
      <span class="upload-icon">📸</span>
      <div class="upload-title">Kéo thả ảnh vào đây</div>
      <div class="upload-hint">hoặc <span>nhấn để chọn file</span> · JPG, PNG, WEBP</div>
    </label>
    <input type="file" id="fileInput" accept="image/jpeg,image/png,image/webp"/>
  </div>

  <!-- ── Preview + Controls ────────────────────────────────── -->
  <div class="preview-wrap" id="previewWrap">

    <!-- image preview with scan overlay -->
    <div style="position:relative;">
      <div class="preview-card" id="previewCard">
        <img id="previewImg" src="" alt="preview"/>
        <div class="preview-label">▸ ẢNH ĐẦU VÀO</div>
      </div>
      <!-- scan animation shown while processing -->
      <div class="scan-wrap" id="scanOverlay" style="position:absolute;inset:0;border-radius:var(--r)">
        <div class="scan-line"></div>
        <div class="scan-corners"><span></span></div>
      </div>
    </div>

    <!-- control panel -->
    <div class="ctrl-panel">
      <div class="ctrl-info">
        <b>ĐỘ PHÂN GIẢI XỬ LÝ</b><br/>224 × 224 px<br/><br/>
        <b>MÔ HÌNH</b><br/>MobileNetV2 Fine-tuned<br/><br/>
        <b>SỐ NHÃN</b><br/>12 loại rác thải
      </div>
      <button class="btn-analyse" id="btnAnalyse" disabled>
        <span class="upload-icon" style="font-size:1rem;animation:none;margin:0">🔍</span>
        <span id="btnText">Chờ ảnh...</span>
        <div class="spinner" id="spinner"></div>
      </button>
      <button class="btn-reset" id="btnReset" style="display:none">↺ Phân loại ảnh khác</button>
    </div>

  </div>

  <!-- ── Result ─────────────────────────────────────────────── -->
  <div class="result-wrap" id="resultWrap">
    <div class="result-card">
      <div class="result-header">
        <div class="result-icon" id="resIcon">🗑️</div>
        <div class="result-meta">
          <div class="result-cat" id="resCat">PHÂN TÍCH</div>
          <div class="result-name" id="resName">—</div>
        </div>
      </div>

      <div class="conf-wrap">
        <div class="conf-label">
          <span>ĐỘ TIN CẬY</span>
          <span id="confPct">0%</span>
        </div>
        <div class="conf-bar-bg">
          <div class="conf-bar" id="confBar"></div>
        </div>
      </div>

      <div class="result-tip" id="resTip"></div>

      <div class="topk" id="topkWrap">
        <div class="topk-title">▸ TOP 3 KẾT QUẢ</div>
        <div id="topkRows"></div>
      </div>
    </div>
  </div>

</div><!-- /wrap -->

<footer>
  EcoScan AI · MobileNetV2 · Góp phần bảo vệ môi trường 🌍
</footer>

<div class="toast" id="toast"></div>

<!-- ── Scripts ───────────────────────────────────────────────── -->
<script>
const dropZone   = document.getElementById('dropZone');
const fileInput  = document.getElementById('fileInput');
const previewWrap= document.getElementById('previewWrap');
const previewImg = document.getElementById('previewImg');
const btnAnalyse = document.getElementById('btnAnalyse');
const btnText    = document.getElementById('btnText');
const spinner    = document.getElementById('spinner');
const btnReset   = document.getElementById('btnReset');
const resultWrap = document.getElementById('resultWrap');
const scanOverlay= document.getElementById('scanOverlay');
const toast      = document.getElementById('toast');

let currentFile = null;

// ── Toast ───────────────────────────────────────────────────────
function showToast(msg, dur=2800){
  toast.textContent = msg;
  toast.classList.add('show');
  setTimeout(()=>toast.classList.remove('show'), dur);
}

// ── Drag & Drop ─────────────────────────────────────────────────
dropZone.addEventListener('dragover',e=>{e.preventDefault();dropZone.classList.add('dragover')});
dropZone.addEventListener('dragleave',()=>dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop',e=>{
  e.preventDefault();dropZone.classList.remove('dragover');
  const f = e.dataTransfer.files[0];
  if(f) loadFile(f);
});
fileInput.addEventListener('change',e=>{ if(e.target.files[0]) loadFile(e.target.files[0]); });

// ── Paste ────────────────────────────────────────────────────────
document.addEventListener('paste',e=>{
  const items = e.clipboardData?.items;
  if(!items) return;
  for(const item of items){
    if(item.type.startsWith('image/')){
      loadFile(item.getAsFile());
      break;
    }
  }
});

// ── Load file ────────────────────────────────────────────────────
function loadFile(file){
  if(!file.type.match(/^image\//)){showToast('⚠ Chỉ hỗ trợ ảnh JPG/PNG/WEBP');return}
  currentFile = file;
  const reader = new FileReader();
  reader.onload = ev => {
    previewImg.src = ev.target.result;
    previewWrap.classList.add('visible');
    dropZone.style.display='none';
    resultWrap.classList.remove('visible');
    btnAnalyse.disabled = false;
    btnText.textContent  = 'Bắt đầu phân loại';
    btnReset.style.display='block';
    showToast('✓ Ảnh đã sẵn sàng');
  };
  reader.readAsDataURL(file);
}

// ── Analyse ──────────────────────────────────────────────────────
btnAnalyse.addEventListener('click', async ()=>{
  if(!currentFile) return;

  // UI loading
  btnAnalyse.disabled = true;
  btnText.style.display='none';
  spinner.style.display='block';
  scanOverlay.classList.add('active');
  resultWrap.classList.remove('visible');

  const formData = new FormData();
  formData.append('image', currentFile);

  try{
    const res  = await fetch('/predict', {method:'POST', body:formData});
    let data = {};
    try {
      data = await res.json();
    } catch (_) {
      throw new Error(`May chu tra ve HTTP ${res.status} nhung khong phai JSON`);
    }

    if(!res.ok || data.error){
      showToast('❌ '+(data.error || `Lỗi máy chủ HTTP ${res.status}`));
      return;
    }

    // render result
    renderResult(data);
    resultWrap.classList.add('visible');
    resultWrap.scrollIntoView({behavior:'smooth',block:'nearest'});
  } catch(err){
    showToast('❌ '+(err.message || 'Không thể kết nối máy chủ'));
    console.error(err);
  } finally{
    btnAnalyse.disabled = false;
    btnText.style.display='';
    spinner.style.display='none';
    scanOverlay.classList.remove('active');
  }
});

// ── Render result ────────────────────────────────────────────────
function renderResult(data){
  const {label_en, label_vi, icon, cat, color, confidence, top3} = data;

  document.getElementById('resIcon').textContent = icon;
  document.getElementById('resCat').textContent  = cat;
  document.getElementById('resCat').style.color  = color;
  document.getElementById('resCat').style.background = color+'22';
  document.getElementById('resName').textContent = label_vi;
  document.getElementById('resName').style.color = color;

  const pct = Math.round(confidence);
  document.getElementById('confPct').textContent = pct + '%';

  // animate bar after short delay
  requestAnimationFrame(()=>{
    requestAnimationFrame(()=>{
      document.getElementById('confBar').style.width = pct+'%';
      document.getElementById('confBar').style.background =
        pct>=70 ? 'linear-gradient(90deg,#4abe50,#a8ff78)'
        : pct>=45 ? 'linear-gradient(90deg,#ffbb33,#ffe082)'
        : 'linear-gradient(90deg,#ff5555,#ff8a80)';
    });
  });

  // tip
  const tip = document.getElementById('resTip');
  if(pct >= 70){
    tip.className='result-tip ok';
    tip.textContent='✓ Nhận diện thành công với độ chính xác cao.';
  } else if(pct >= 45){
    tip.className='result-tip warn';
    tip.textContent='⚠ Độ tin cậy trung bình. Nên chụp ảnh rõ hơn để kết quả tốt hơn.';
  } else {
    tip.className='result-tip err';
    tip.textContent='✗ Độ tin cậy thấp. Ảnh mờ hoặc vật thể chưa được nhận diện rõ.';
  }

  // top-3
  const rows = document.getElementById('topkRows');
  rows.innerHTML = '';
  const maxConf = top3[0].conf;
  top3.forEach((item,i)=>{
    const row = document.createElement('div');
    row.className='topk-row';
    row.style.opacity='0';
    row.style.transform='translateX(-10px)';
    row.style.transition=`opacity .35s ${i*.1}s ease, transform .35s ${i*.1}s ease`;
    row.innerHTML=`
      <div class="topk-icon">${item.icon}</div>
      <div class="topk-name">${item.label_vi}</div>
      <div class="topk-mini"><div class="topk-mini-fill" style="width:0%" data-w="${(item.conf/maxConf*100).toFixed(1)}"></div></div>
      <div class="topk-pct">${item.conf.toFixed(1)}%</div>`;
    rows.appendChild(row);
    requestAnimationFrame(()=>requestAnimationFrame(()=>{
      row.style.opacity='1'; row.style.transform='none';
      row.querySelector('.topk-mini-fill').style.width = (item.conf/maxConf*100).toFixed(1)+'%';
    }));
  });
}

// ── Reset ────────────────────────────────────────────────────────
btnReset.addEventListener('click',()=>{
  currentFile=null;
  fileInput.value='';
  previewImg.src='';
  previewWrap.classList.remove('visible');
  resultWrap.classList.remove('visible');
  dropZone.style.display='';
  btnAnalyse.disabled=true;
  btnText.textContent='Chờ ảnh...';
  btnReset.style.display='none';
  document.getElementById('confBar').style.width='0';
});
</script>

</body>
</html>"""


# ═══════════════════════════════════════════════════════════════════════════════
#  Routes
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Không tìm thấy file ảnh trong request."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Chưa chọn file."}), 400

    try:
        import tensorflow as tf
        model, labels_dict = get_model()

        # Đọc & tiền xử lý ảnh
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        img_resized = image.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

        # Dự đoán
        preds = model.predict(img_array)[0]  # shape (num_classes,)
        top_indices = np.argsort(preds)[::-1][:3]

        pred_idx   = int(top_indices[0])
        confidence = float(preds[pred_idx]) * 100
        label_en   = labels_dict.get(str(pred_idx), "trash")

        meta = VI_LABEL.get(label_en, {"vi": label_en, "icon": "❓", "color": "#aaa", "cat": "KHÔNG RÕ"})

        # Top-3
        top3 = []
        for idx in top_indices:
            en  = labels_dict.get(str(int(idx)), "trash")
            m   = VI_LABEL.get(en, {"vi": en, "icon": "❓", "color": "#aaa", "cat": ""})
            top3.append({
                "label_en": en,
                "label_vi": m["vi"],
                "icon":     m["icon"],
                "color":    m["color"],
                "conf":     float(preds[int(idx)]) * 100,
            })

        return jsonify({
            "label_en":  label_en,
            "label_vi":  meta["vi"],
            "icon":      meta["icon"],
            "color":     meta["color"],
            "cat":       meta["cat"],
            "confidence": confidence,
            "top3":      top3,
        })

    except FileNotFoundError:
        return jsonify({"error": "Không tìm thấy file model. Kiểm tra lại đường dẫn."}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=5000)
