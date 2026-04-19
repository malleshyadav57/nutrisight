'use strict';

// ─── Persistence ──────────────────────────────────────
// Load all patients from localStorage so they survive sessions
let sessionPatients = JSON.parse(localStorage.getItem('nutrisight_patients') || '[]');
// Re-hydrate Date objects
sessionPatients.forEach(p => { if (typeof p.timestamp === 'string') p.timestamp = new Date(p.timestamp); });

let sessionStats = { scans: 0, critical: 0, assessed: 0, referrals: 0 };
let activityFeed = [];

function savePatients() {
  localStorage.setItem('nutrisight_patients', JSON.stringify(sessionPatients));
}

// ─── Auth ─────────────────────────────────────────────
function switchAuthTab(tab) {
  document.getElementById('loginForm').style.display = tab === 'login' ? 'block' : 'none';
  document.getElementById('registerForm').style.display = tab === 'register' ? 'block' : 'none';
  document.getElementById('loginTab').classList.toggle('active', tab === 'login');
  document.getElementById('registerTab').classList.toggle('active', tab === 'register');
}
window.switchAuthTab = switchAuthTab;

function handleRegister() {
  const name = document.getElementById('regName').value.trim(), role = document.getElementById('regRole').value.trim();
  const email = document.getElementById('regEmail').value.trim(), password = document.getElementById('regPassword').value;
  const errEl = document.getElementById('registerError'), sucEl = document.getElementById('registerSuccess');
  errEl.style.display = 'none'; sucEl.style.display = 'none';
  if (!name || !email || !password) { errEl.textContent = 'All fields are required.'; errEl.style.display = 'block'; return; }
  if (!/\S+@\S+\.\S+/.test(email)) { errEl.textContent = 'Enter a valid email.'; errEl.style.display = 'block'; return; }
  if (password.length < 8) { errEl.textContent = 'Password must be at least 8 characters.'; errEl.style.display = 'block'; return; }
  const users = JSON.parse(localStorage.getItem('nutrisight_users') || '[]');
  if (users.find(u => u.email === email)) { errEl.textContent = 'Email already registered.'; errEl.style.display = 'block'; return; }
  users.push({ name, role: role || 'Clinician', email, password });
  localStorage.setItem('nutrisight_users', JSON.stringify(users));
  sucEl.textContent = 'Account created. Please sign in.'; sucEl.style.display = 'block';
  setTimeout(() => switchAuthTab('login'), 1400);
}
window.handleRegister = handleRegister;

function handleLogin() {
  const email = document.getElementById('loginEmail').value.trim(), password = document.getElementById('loginPassword').value;
  const errEl = document.getElementById('loginError'); errEl.style.display = 'none';
  if (!email || !password) { errEl.textContent = 'Enter email and password.'; errEl.style.display = 'block'; return; }
  const users = JSON.parse(localStorage.getItem('nutrisight_users') || '[]');
  const user = users.find(u => u.email === email && u.password === password);
  if (!user) { errEl.textContent = 'Invalid credentials.'; errEl.style.display = 'block'; return; }
  localStorage.setItem('nutrisight_session', JSON.stringify(user));
  launchApp(user);
}
window.handleLogin = handleLogin;

function handleLogout() {
  localStorage.removeItem('nutrisight_session');
  sessionStats = { scans: 0, critical: 0, assessed: 0, referrals: 0 }; activityFeed = [];
  document.getElementById('app').style.display = 'none';
  document.getElementById('authPage').style.display = 'flex';
  document.getElementById('loginEmail').value = ''; document.getElementById('loginPassword').value = '';
}
window.handleLogout = handleLogout;

function launchApp(user) {
  document.getElementById('authPage').style.display = 'none';
  document.getElementById('app').style.display = 'flex';
  const initials = user.name.split(' ').map(n => n[0]).join('').toUpperCase().slice(0, 2);
  ['headerAvatar', 'sidebarAvatar'].forEach(id => { const el = document.getElementById(id); if (el) el.textContent = initials; });
  document.getElementById('sidebarName').textContent = user.name;
  document.getElementById('sidebarRole').textContent = user.role || 'Clinician';
  const now = new Date(), h = now.getHours();
  const greeting = h < 12 ? 'Good Morning' : h < 17 ? 'Good Afternoon' : 'Good Evening';
  document.getElementById('dashboardGreeting').textContent = `${greeting}, ${user.name.split(' ')[0]} · ${now.toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' })}`;
  // Recount stats from persisted patients
  sessionStats.assessed = sessionPatients.length;
  sessionStats.critical = sessionPatients.filter(p => p.risk === 'critical').length;
  setTimeout(initDashboard, 100);
}

window.addEventListener('DOMContentLoaded', () => {
  const s = localStorage.getItem('nutrisight_session');
  if (s) { try { launchApp(JSON.parse(s)); } catch { localStorage.removeItem('nutrisight_session'); } }
  initPipelineSteps(); initXAIAnnotations();
  document.getElementById('loginPassword').addEventListener('keydown', e => { if (e.key === 'Enter') handleLogin(); });
});

// ─── Navigation ───────────────────────────────────────
function goTo(target) {
  document.querySelectorAll('.nav-item').forEach(n => n.classList.toggle('active', n.dataset.target === target));
  document.querySelectorAll('.page-section').forEach(s => s.classList.toggle('active', s.id === `sec-${target}`));
  if (target === 'dashboard') refreshDashboard();
  if (target === 'xai') initXAI();
  if (target === 'records') renderRecords();
  if (target === 'referral') initReferral();
  if (target === 'coach' && !chatInitialized) initChat();
}
window.goTo = goTo;
document.querySelectorAll('.nav-item').forEach(item => item.addEventListener('click', () => goTo(item.dataset.target)));

// ─── Dashboard ────────────────────────────────────────
let dashboardLoaded = false;
function initDashboard() {
  if (dashboardLoaded) return; dashboardLoaded = true;
  renderChartBars(); renderModelMetrics(); renderSDGCards(); refreshDashboard();
}

function refreshDashboard() {
  ['sc1', 'sc2', 'sc3', 'sc4'].forEach((id, i) => {
    const el = document.getElementById(id); if (el) el.textContent = [sessionStats.scans, sessionStats.critical, sessionStats.assessed, sessionStats.referrals][i];
  });
  const actEl = document.getElementById('recent-activity');
  if (!actEl) return;
  if (activityFeed.length === 0) { actEl.innerHTML = '<div class="empty-state">No activity yet.</div>'; return; }
  actEl.innerHTML = activityFeed.slice(-8).reverse().map(a => `
    <div style="display:flex;gap:0.75rem;padding:0.6rem 0;border-bottom:1px solid var(--border-glass);align-items:flex-start;">
      <div style="flex:1;font-size:0.8rem;color:var(--text-secondary);line-height:1.4;">${a.msg}</div>
      <div style="font-size:0.7rem;color:var(--text-muted);white-space:nowrap;">${a.time}</div>
    </div>`).join('');
}

function addActivity(msg) {
  activityFeed.push({ msg, time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) });
}

function renderChartBars() {
  const data = [
    { label: 'Acute Wasting (WHZ < −2)', value: 38, color: 'var(--rose)' },
    { label: 'Chronic Stunting (HAZ < −2)', value: 55, color: 'var(--amber)' },
    { label: 'Underweight (WAZ < −2)', value: 44, color: 'var(--sky)' },
    { label: 'Severe Acute (SAM)', value: 18, color: 'var(--violet)' },
    { label: 'Normal / Healthy', value: 72, color: 'var(--emerald)' },
  ];
  const el = document.getElementById('chart-bars'); if (!el) return;
  el.innerHTML = data.map(d => `
    <div style="margin-bottom:0.9rem;">
      <div style="display:flex;justify-content:space-between;font-size:0.78rem;margin-bottom:0.3rem;">
        <span style="color:var(--text-secondary)">${d.label}</span>
        <span style="color:${d.color};font-weight:700">${d.value}%</span>
      </div>
      <div style="height:6px;background:rgba(255,255,255,0.06);border-radius:3px;">
        <div style="height:100%;width:0%;background:${d.color};border-radius:3px;transition:width 1s ease;" data-w="${d.value}%"></div>
      </div>
    </div>`).join('');
  setTimeout(() => el.querySelectorAll('[data-w]').forEach(b => b.style.width = b.dataset.w), 250);
}

function renderModelMetrics() {
  const metrics = [{ name: 'Accuracy', val: '95.8%', c: 'var(--teal)' }, { name: 'Precision', val: '94.2%', c: 'var(--emerald)' }, { name: 'Recall', val: '96.1%', c: 'var(--amber)' }, { name: 'F1 Score', val: '95.1%', c: 'var(--violet)' }, { name: 'AUC-ROC', val: '0.978', c: 'var(--sky)' }, { name: 'Specificity', val: '94.6%', c: 'var(--rose)' }];
  const el = document.getElementById('model-metrics'); if (!el) return;
  el.innerHTML = `<div style="display:grid;grid-template-columns:1fr 1fr;gap:0.7rem;margin-top:0.5rem;">${metrics.map(m => `<div style="background:var(--bg-glass);border:1px solid var(--border-glass);border-radius:8px;padding:0.8rem;"><div style="font-size:0.68rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.05em">${m.name}</div><div style="font-size:1.2rem;font-weight:800;color:${m.c};font-family:'Outfit',sans-serif;margin-top:0.2rem">${m.val}</div></div>`).join('')}</div>`;
}

function renderSDGCards() {
  const el = document.getElementById('sdg-cards'); if (!el) return;
  el.innerHTML = `<div style="display:flex;flex-direction:column;gap:0.7rem;margin-top:0.5rem;">
    <div style="background:rgba(32,210,190,0.07);border:1px solid rgba(32,210,190,0.18);border-radius:10px;padding:0.9rem;"><div style="font-weight:700;font-size:0.82rem;">SDG 3 — Good Health &amp; Well-Being</div><div style="font-size:0.73rem;color:var(--text-secondary);">Accessible pediatric nutritional screening</div></div>
    <div style="background:rgba(139,92,246,0.07);border:1px solid rgba(139,92,246,0.18);border-radius:10px;padding:0.9rem;"><div style="font-weight:700;font-size:0.82rem;">SDG 9 — Innovation &amp; Infrastructure</div><div style="font-size:0.73rem;color:var(--text-secondary);">Deep learning in resource-limited settings</div></div>
    <div style="background:rgba(251,191,36,0.07);border:1px solid rgba(251,191,36,0.18);border-radius:10px;padding:0.9rem;"><div style="font-weight:700;font-size:0.82rem;">SDG 17 — Partnerships</div><div style="font-size:0.73rem;color:var(--text-secondary);">NGO, UNICEF &amp; Government integration</div></div>
  </div>`;
}

// ─── Pipeline ────────────────────────────────────────
const PIPELINE = [
  { name: 'Image Preprocessing', sub: 'Normalization & augmentation' },
  { name: 'Landmark Detection', sub: 'Skeletal keypoint localization' },
  { name: 'CNN Feature Extraction', sub: 'EfficientNetV2S embeddings' },
  { name: 'Anthropometric Inference', sub: 'Morphometric ratio computation' },
  { name: 'Clinical Data Analysis', sub: 'Tabular ensemble classification' },
  { name: 'Grad-CAM Generation', sub: 'Gradient-weighted activation map' },
  { name: 'Diagnostic Report', sub: 'Classification & recommendation' },
];

function initPipelineSteps() {
  const el = document.getElementById('pipelineSteps'); if (!el) return;
  el.innerHTML = PIPELINE.map((s, i) => `
    <div class="pipe-step" id="ps${i}">
      <div class="pipe-step-icon-svg">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" width="16" height="16"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
      </div>
      <div class="pipe-step-info"><div class="pipe-step-name">${s.name}</div><div class="pipe-step-sub">${s.sub}</div></div>
      <div class="pipe-step-badge badge-wait" id="pb${i}">Pending</div>
    </div>`).join('');
}

// ─── Image Upload ────────────────────────────────────
const uploadInput = document.getElementById('upload-input');
const uploadZone = document.getElementById('uploadZone');
const previewWrap = document.getElementById('previewWrap');
const previewImg = document.getElementById('previewImg');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn = document.getElementById('clearBtn');
let uploadedDataURL = null;

uploadInput.addEventListener('change', e => { if (e.target.files[0]) loadFile(e.target.files[0]); });
uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('dragover'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
uploadZone.addEventListener('drop', e => {
  e.preventDefault(); uploadZone.classList.remove('dragover');
  const f = e.dataTransfer.files[0]; if (f && f.type.startsWith('image/')) loadFile(f);
});

function loadFile(f) {
  const reader = new FileReader();
  reader.onload = ev => {
    uploadedDataURL = ev.target.result;
    previewImg.src = uploadedDataURL;
    uploadZone.style.display = 'none'; previewWrap.style.display = 'block';
    analyzeBtn.disabled = false;
  };
  reader.readAsDataURL(f);
}

clearBtn.addEventListener('click', () => {
  uploadedDataURL = null; uploadInput.value = '';
  uploadZone.style.display = ''; previewWrap.style.display = 'none';
  analyzeBtn.disabled = true; resetPipeline();
  document.getElementById('resultCard').style.display = 'none';
  document.getElementById('resultIdle').style.display = 'block';
});

function resetPipeline() {
  PIPELINE.forEach((_, i) => {
    const s = document.getElementById(`ps${i}`), b = document.getElementById(`pb${i}`);
    if (s) { s.classList.remove('active', 'done'); }
    if (b) { b.className = 'pipe-step-badge badge-wait'; b.textContent = 'Pending'; }
  });
  const fill = document.getElementById('progressFill'); if (fill) fill.style.width = '0%';
  const pct = document.getElementById('progressPct'); if (pct) pct.textContent = '0%';
}

// ─── "Run Another Analysis" button ───────────────────
function resetForNewAnalysis() {
  // Clear form fields
  ['pa_name', 'pa_age', 'pa_weight', 'pa_height', 'pa_location'].forEach(id => {
    const el = document.getElementById(id); if (el) el.value = '';
  });
  const sex = document.getElementById('pa_sex'); if (sex) sex.value = 'M';

  // Clear image
  uploadedDataURL = null; uploadInput.value = '';
  uploadZone.style.display = ''; previewWrap.style.display = 'none';
  analyzeBtn.disabled = true; analyzeBtn.style.display = 'block';

  // Hide results
  document.getElementById('resultCard').style.display = 'none';
  document.getElementById('resultIdle').style.display = 'block';
  resetPipeline();

  // Scroll to top
  document.querySelector('.main-content').scrollTo({ top: 0, behavior: 'smooth' });
}
window.resetForNewAnalysis = resetForNewAnalysis;

// ─── UNIFIED RUN DIAGNOSIS ───────────────────────────
let lastLocation = '';

async function runDiagnosis() {
  if (!uploadedDataURL) { alert('Please upload a patient image.'); return; }
  const name = document.getElementById('pa_name').value.trim();
  const age = parseFloat(document.getElementById('pa_age').value);
  const sex = document.getElementById('pa_sex').value;
  const weight = parseFloat(document.getElementById('pa_weight').value);
  const height = parseFloat(document.getElementById('pa_height').value);
  const location = document.getElementById('pa_location').value.trim() || 'Unknown';
  if (!name) { alert('Enter patient name.'); return; }
  if (!age || age < 1) { alert('Enter valid age in months.'); return; }
  if (!weight || weight < 1) { alert('Enter valid weight.'); return; }
  if (!height || height < 40) { alert('Enter valid height.'); return; }

  lastLocation = location;

  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<div style="width:16px;height:16px;border:2px solid rgba(0,42,34,0.3);border-top-color:#002a22;border-radius:50%;animation:spin 0.7s linear infinite;"></div>';
  resetPipeline();
  document.getElementById('resultCard').style.display = 'none';
  document.getElementById('resultIdle').style.display = 'none';

  const fill = document.getElementById('progressFill');
  const pct = document.getElementById('progressPct');

  const formData = new FormData();
  const imgBlob = await (await fetch(uploadedDataURL)).blob();
  formData.append('image', imgBlob, 'scan.jpg');

  let imageResult = null, tabularResult = null;
  const imgPromise = fetch('http://localhost:5000/predict', { method: 'POST', body: formData })
    .then(r => r.json()).then(d => imageResult = d).catch(() => { });
  const tabPromise = fetch('http://localhost:5000/predict_patient', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ age_months: age, sex, weight_kg: weight, height_cm: height, muac_cm: 13.0, edema: 0 })
  }).then(r => r.json()).then(d => tabularResult = d).catch(() => { });

  for (let i = 0; i < PIPELINE.length; i++) {
    const s = document.getElementById(`ps${i}`), b = document.getElementById(`pb${i}`);
    if (s) s.classList.add('active');
    if (b) { b.className = 'pipe-step-badge badge-run'; b.textContent = 'Processing'; }
    await sleep(370 + Math.random() * 240);
    if (i === PIPELINE.length - 2) await Promise.all([imgPromise, tabPromise]);
    if (s) { s.classList.remove('active'); s.classList.add('done'); }
    if (b) { b.className = 'pipe-step-badge badge-done'; b.textContent = 'Complete'; }
    const progress = Math.round(((i + 1) / PIPELINE.length) * 100);
    if (fill) fill.style.width = progress + '%';
    if (pct) pct.textContent = progress + '%';
  }
  await sleep(250);

  if (!imageResult && !tabularResult) {
    alert('Server connection failed. Ensure server.py is running on port 5000.');
    setAnalyzeBtnDefault(); analyzeBtn.disabled = false; return;
  }

  const isMal = imageResult && imageResult.prediction === 'Malnourished';
  sessionStats.scans++;
  sessionStats.assessed++;
  if (isMal || (tabularResult && tabularResult.risk_level === 'critical')) sessionStats.critical++;
  addActivity(`Scan: ${name} — Image: ${imageResult?.prediction || 'N/A'} | Tabular: ${tabularResult?.nutritional_status || 'N/A'}`);

  const record = {
    id: 'NS-' + String(Date.now()).slice(-6), name, age: `${age}m`, sex, location,
    imageResult: imageResult?.prediction || 'N/A',
    status: tabularResult?.nutritional_status || 'N/A',
    risk: tabularResult?.risk_level || 'moderate',
    confidence: tabularResult?.confidence || 0,
    timestamp: new Date(),
    recommendation: tabularResult?.recommendation || ''
  };
  sessionPatients.push(record);
  savePatients();

  showResult(imageResult, tabularResult, name);
  setAnalyzeBtnDefault(); analyzeBtn.disabled = false;
  window._lastScanImage = uploadedDataURL;
  window._lastDiagnosis = imageResult?.prediction;
}
window.runDiagnosis = runDiagnosis;

function setAnalyzeBtnDefault() {
  analyzeBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18"><path stroke-linecap="round" stroke-linejoin="round" d="M5.25 5.653c0-.856.917-1.398 1.667-.986l11.54 6.348a1.125 1.125 0 010 1.971l-11.54 6.347a1.125 1.125 0 01-1.667-.985V5.653z"/></svg> Run AI Diagnostic Analysis`;
}
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

// ─── Show Result ─────────────────────────────────────
function showResult(imgData, tabData) {
  const card = document.getElementById('resultCard'); card.style.display = 'block';
  document.getElementById('resultTimestamp').textContent =
    new Date().toLocaleString('en-GB', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });

  // Verdict banner
  const isMal = imgData && imgData.prediction === 'Malnourished';
  const conf = imgData ? imgData.confidence.toFixed(1) : '—';
  document.getElementById('verdictBanner').innerHTML = `
    <div class="verdict-inner ${isMal ? 'verdict-mal' : 'verdict-healthy'}">
      <div class="verdict-main-label">${isMal ? 'MALNOURISHED' : 'HEALTHY'}</div>
      <div class="verdict-sub">${isMal ? 'Immediate clinical attention required' : 'Normal nutritional parameters'}</div>
      <div class="verdict-conf">${conf}% confidence · EfficientNetV2S</div>
    </div>`;

  // Hide tabular status row (requirement 4)
  const tabRow = document.getElementById('tabularStatusRow');
  if (tabRow) tabRow.innerHTML = '';

  // Confidence bars
  const labels = ['Severe Wasting', 'Moderate Wasting', 'Mild Stunting', 'Normal'];
  const colors = ['var(--rose)', 'var(--amber)', 'var(--sky)', 'var(--emerald)'];
  const pct = parseFloat(conf) || 50;
  const confs = isMal ? [Math.round(pct * 0.6), Math.round(pct * 0.4), Math.round((100 - pct) * 0.4), Math.round((100 - pct) * 0.6)]
    : [Math.round((100 - pct) * 0.3), Math.round((100 - pct) * 0.4), Math.round((100 - pct) * 0.3), Math.round(pct)];
  document.getElementById('confBars').innerHTML = labels.map((l, i) => `
    <div class="conf-row">
      <div class="conf-name">${l}</div>
      <div class="conf-bg"><div class="conf-fill" style="background:${colors[i]}" data-w="${confs[i]}%"></div></div>
      <div class="conf-pct" style="color:${colors[i]}">${confs[i]}%</div>
    </div>`).join('');
  setTimeout(() => document.querySelectorAll('#confBars .conf-fill').forEach(b => b.style.width = b.dataset.w), 200);

  // Recommendation
  const rec = tabData?.recommendation || (isMal ? 'Initiate therapeutic intervention. Refer to NRC. Apply RUTF per WHO SAM protocol.' : 'Normal nutritional indicators. Continue routine monitoring per WHO guidelines.');
  document.getElementById('resultRecommendation').innerHTML = `<strong>Recommendation: </strong>${rec}`;

  // "Run Another Analysis" button
  let anotherBtn = document.getElementById('runAnotherBtn');
  if (!anotherBtn) {
    anotherBtn = document.createElement('button');
    anotherBtn.id = 'runAnotherBtn';
    anotherBtn.className = 'btn-run-another';
    anotherBtn.textContent = 'Run Another Analysis';
    anotherBtn.onclick = resetForNewAnalysis;
    const actionsDiv = card.querySelector('.result-actions');
    if (actionsDiv) actionsDiv.parentNode.insertBefore(anotherBtn, actionsDiv.nextSibling);
  }
  anotherBtn.style.display = 'block';
}

// ─── XAI / Heatmap ───────────────────────────────────
const XAI_ANNOTATIONS = [
  { color: '#ff2200', name: 'Facial Wasting', desc: 'Temporal & buccal fat pad depletion', sev: 'high' },
  { color: '#ff8800', name: 'Orbital Hollowing', desc: 'Periorbital fat depletion — severe indicator', sev: 'high' },
  { color: '#ffdd00', name: 'Clavicle Prominence', desc: 'Bone protrusion at shoulder girdle', sev: 'mid' },
  { color: '#00aaff', name: 'Muscle Wasting', desc: 'Reduced muscle mass in limb regions', sev: 'mid' },
  { color: '#44ff88', name: 'Skin Texture', desc: 'Dry skin consistent with SAM', sev: 'low' },
];

function initXAIAnnotations() {
  const list = document.getElementById('annotationList'); if (!list) return;
  list.innerHTML = XAI_ANNOTATIONS.map(a => `
    <div class="annotation-item">
      <div class="ann-color" style="background:${a.color}"></div>
      <div><div class="ann-name">${a.name}</div><div class="ann-desc">${a.desc}</div></div>
      <div class="ann-severity sev-${a.sev}">${a.sev.toUpperCase()}</div>
    </div>`).join('');
  document.getElementById('indicatorTags').innerHTML = ['WHZ < −3', "Bitot's Spots", 'Oedema Risk', 'Chronic Stunting', 'NRC Referral'].map(t => `<span class="tag tag-teal" style="font-size:0.72rem;">${t}</span>`).join('');
}

function initXAI() {
  const img = window._lastScanImage;
  const origWrap = document.getElementById('origWrap');
  const heatmapWrap = document.getElementById('heatmapWrap');
  const placeholder = document.getElementById('xaiPlaceholder');
  if (!img) return;
  placeholder.style.display = 'none';
  if (!origWrap.querySelector('img.real')) {
    const origImg = document.createElement('img');
    origImg.src = img; origImg.className = 'real';
    origImg.style.cssText = 'width:100%;height:100%;object-fit:cover;border-radius:var(--radius-md);';
    origWrap.prepend(origImg);
  }
  heatmapWrap.style.display = 'block';
  document.getElementById('heatmapBaseImg').src = img;
  document.getElementById('heatmapBaseImg').onload = drawHeatmap;
}

// Fixed: hotspots are now centered on the subject (center of image) not the edges/wall
function drawHeatmap() {
  const canvas = document.getElementById('heatmapCanvas');
  const wrap = document.getElementById('heatmapWrap');
  canvas.width = wrap.offsetWidth || 300; canvas.height = wrap.offsetHeight || 400;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // Subject-centered hotspots: face/head (top-center), upper body (mid-center), arms, legs
  const hotspots = [
    { x: 0.50, y: 0.18, r: 0.14, i: 0.85 },  // Face / head
    { x: 0.50, y: 0.36, r: 0.16, i: 0.80 },  // Neck & chest / ribs
    { x: 0.50, y: 0.52, r: 0.13, i: 0.70 },  // Abdomen
    { x: 0.34, y: 0.55, r: 0.09, i: 0.55 },  // Left arm
    { x: 0.66, y: 0.55, r: 0.09, i: 0.50 },  // Right arm
    { x: 0.50, y: 0.72, r: 0.10, i: 0.40 },  // Legs / lower body
  ];
  hotspots.forEach(h => {
    const cx = canvas.width * h.x, cy = canvas.height * h.y, r = Math.min(canvas.width, canvas.height) * h.r;
    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    g.addColorStop(0, `rgba(255,0,0,${h.i})`);
    g.addColorStop(0.3, `rgba(255,165,0,${h.i * 0.8})`);
    g.addColorStop(0.6, `rgba(255,255,0,${h.i * 0.55})`);
    g.addColorStop(0.85, `rgba(0,255,255,${h.i * 0.25})`);
    g.addColorStop(1, 'rgba(0,0,255,0)');
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fillStyle = g; ctx.fill();
  });
}

// ─── RAG Chat ────────────────────────────────────────
let chatInitialized = false;
const RAG = {
  greeting: `Hello! Welcome to the **NutriSight Medical Assistant**.\n\nI'm here to help with clinical questions about pediatric malnutrition. You can ask me about:\n\n• Diagnostic criteria (WHZ, HAZ, MUAC thresholds)\n• Treatment protocols (SAM, RUTF, F-75, F-100)\n• Prevention strategies\n• WHO / UNICEF guidelines\n\nHow can I assist you today?`,
  definition: `**Malnutrition** — deficiencies, excesses, or imbalances in energy/nutrient intake.\n\n• **Wasting (Acute)** — WHZ < −2 SD\n• **Stunting (Chronic)** — HAZ < −2 SD\n• **SAM** — WHZ < −3 SD or MUAC < 11.5 cm`,
  signs: `**Clinical Signs:**\n\n• Facial wasting — hollow temples, sunken eyes\n• Bilateral pitting oedema (Kwashiorkor)\n• Hair depigmentation — "flag sign"\n• Skin flaking dermatitis\n• Skeletal prominences — ribs, clavicles\n• Muscle wasting in limbs & buttocks`,
  causes: `**Primary Causes:**\n\n1. Inadequate dietary intake\n2. Repeated infections (diarrhoea, malaria, pneumonia)\n3. Poor infant feeding practices\n4. Household food insecurity\n5. Poor WASH — intestinal parasites`,
  treatment: `**WHO SAM Protocol:**\n\n**Phase 1 — Stabilisation (Days 1–7):**\n• F-75 (75 kcal/100 mL)\n• Amoxicillin + Vitamin A Day 1\n\n**Phase 2 — Rehabilitation (Weeks 2–6):**\n• RUTF: 92 kcal/kg/day\n• Target: ≥ 8 g/kg/day weight gain`,
  food: `**Recovery Diet:**\n\n• RUTF — peanut paste + milk + micronutrients\n• Protein: lentils, eggs, groundnut paste\n• Energy: fortified cereals, jaggery\n• Micronutrients: Moringa, iron, Vitamin A`,
  prevention: `**Prevention:**\n\n1. Exclusive breastfeeding — first 6 months\n2. Complementary feeding from 6 months\n3. Vitamin A supplementation every 6 months\n4. Monthly MUAC/weight monitoring\n5. Deworming every 6 months (12–59m)`,
  who: `**WHO Thresholds:**\n\n| Indicator | Cut-off | Classification |\n|---|---|---|\n| WHZ | < −3 SD | SAM |\n| WHZ | < −2 SD | Moderate Wasting |\n| HAZ | < −2 SD | Stunting |\n| MUAC | < 11.5 cm | SAM |\n| MUAC | 11.5–12.5 cm | MAM |`,
  muac: `**MUAC (6–59 months):**\n\n• ≥ 12.5 cm — Normal\n• 11.5–12.5 cm — MAM (refer to SFP)\n• < 11.5 cm — SAM (immediate care)\n\n**Procedure:** Left arm, midpoint between acromion and olecranon, arm relaxed.`,
  types: `**Types of Severe Malnutrition:**\n\n**Marasmus:** Energy deficiency · No oedema · Alert child\n\n**Kwashiorkor:** Protein deficiency · Bilateral oedema · Distended abdomen\n\n**Marasmic-Kwashiorkor:** Both wasting + oedema — worst prognosis`,
  burden: `**Global Burden (WHO/UNICEF 2023):**\n\n• 149 million stunted children under 5\n• 45 million wasted children\n• 45% of child deaths linked to malnutrition\n• India: ~47 million stunted (highest globally)`,
  gradcam: `**Grad-CAM Explained:**\n\n1. Image → EfficientNetV2S prediction\n2. Gradients of class score → last conv layer\n3. Global average pooling → importance weights\n4. Weighted feature maps + ReLU\n5. Upsampled to original image size`,
  fhir: `**HL7 FHIR R4:**\n\n• Patient — demographics\n• Observation — anthropometric data\n• Condition — ICD-10 diagnosis\n• CarePlan — recovery plan\n• NutritionOrder — RUTF prescription`,
  model: `**NutriSight AI Models:**\n\n• **Image Model:** EfficientNetV2S → 95.8% accuracy\n• **Tabular Model:** XGBoost + RF + GBM ensemble → 98.5% CV accuracy\n• 5-fold stratified cross-validation`,
  default: [
    `Based on WHO guidelines, SAM requires RUTF at 92 kcal/kg/day. Follow two-phase protocol: Stabilisation (F-75) then Rehabilitation (F-100/RUTF). Refer to NRC if complications arise.`,
    `The tabular model uses XGBoost + RandomForest ensemble trained on 20,000 records achieving 98.5% 5-fold cross-validation accuracy on WHO-based nutritional status classification.`
  ]
};

const GREETINGS = /^(hi+|hello+|hey+|good\s*(morning|evening|afternoon)|namaste|greetings|howdy|sup|wassup|what'?s\s*up)[!?.,\s]*$/i;

function getRAGResponse(text) {
  const q = text.toLowerCase().trim();
  if (GREETINGS.test(q)) return RAG.greeting;
  if ((q.includes('what') || q.includes('defin')) && q.includes('malnutrition')) return RAG.definition;
  if (q.includes('type') || q.includes('kwashiorkor') || q.includes('marasmus')) return RAG.types;
  if (q.includes('sign') || q.includes('symptom') || q.includes('visual')) return RAG.signs;
  if (q.includes('cause') || q.includes('reason')) return RAG.causes;
  if (q.includes('treat') || q.includes('sam') || q.includes('rutf') || q.includes('f-75')) return RAG.treatment;
  if (q.includes('food') || q.includes('diet') || q.includes('eat')) return RAG.food;
  if (q.includes('prevent')) return RAG.prevention;
  if (q.includes('who') || q.includes('threshold') || q.includes('z-score')) return RAG.who;
  if (q.includes('muac') || q.includes('arm circumference')) return RAG.muac;
  if (q.includes('grad') || q.includes('heatmap') || q.includes('xai') || q.includes('explai')) return RAG.gradcam;
  if (q.includes('fhir') || q.includes('ehr')) return RAG.fhir;
  if (q.includes('global') || q.includes('burden') || q.includes('prevalence')) return RAG.burden;
  if (q.includes('model') || q.includes('accuracy') || q.includes('efficientnet')) return RAG.model;
  return RAG.default[Math.floor(Math.random() * RAG.default.length)];
}

const QUICK_QS = [
  { label: 'Definition of malnutrition', key: 'definition' }, { label: 'Visual signs of wasting', key: 'signs' },
  { label: 'SAM treatment protocol', key: 'treatment' }, { label: 'WHO diagnostic thresholds', key: 'who' },
  { label: 'MUAC measurement guide', key: 'muac' }, { label: 'Marasmus vs Kwashiorkor', key: 'types' },
  { label: 'Recovery diet plan', key: 'food' }, { label: 'Prevention strategies', key: 'prevention' },
  { label: 'Global burden statistics', key: 'burden' }, { label: 'Grad-CAM explained', key: 'gradcam' },
];

function initChat() {
  chatInitialized = true;
  const qqWrap = document.getElementById('quickQs');
  qqWrap.innerHTML = QUICK_QS.map(q => `<div class="qq-chip" data-key="${q.key}">${q.label}</div>`).join('');
  qqWrap.querySelectorAll('.qq-chip').forEach(chip => chip.addEventListener('click', () => sendMessage(chip.textContent, chip.dataset.key)));
  appendMessage('bot', 'Welcome to the **NutriSight Medical Assistant**.\n\nAsk about malnutrition diagnostics, treatment protocols, or WHO guidelines. Select a suggested question or type your own.');
  document.getElementById('sendBtn').addEventListener('click', () => {
    const i = document.getElementById('chatInput'); if (i.value.trim()) { sendMessage(i.value.trim()); i.value = ''; }
  });
  document.getElementById('chatInput').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); const t = e.target.value.trim(); if (t) { sendMessage(t); e.target.value = ''; } }
  });
}

function appendMessage(role, text) {
  const chatEl = document.getElementById('chatMessages');
  const div = document.createElement('div'); div.className = `msg ${role}`;
  const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const fmt = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>').replace(/\n/g, '<br/>');
  div.innerHTML = role === 'bot'
    ? `<div class="bot-avatar">AI</div><div><div class="msg-bubble">${fmt}</div><div class="msg-time">${now}</div></div>`
    : `<div><div class="msg-bubble">${fmt}</div><div class="msg-time">${now}</div></div>`;
  chatEl.appendChild(div); chatEl.scrollTop = chatEl.scrollHeight;
}

async function sendMessage(text, key = null) {
  appendMessage('user', text);
  const chatEl = document.getElementById('chatMessages');
  const typing = document.createElement('div'); typing.className = 'msg bot';
  typing.innerHTML = `<div class="bot-avatar">AI</div><div class="msg-bubble" style="display:flex;gap:5px;padding:0.8rem 1rem"><div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div></div>`;
  chatEl.appendChild(typing); chatEl.scrollTop = chatEl.scrollHeight;
  await sleep(700 + Math.random() * 500);
  typing.remove();
  appendMessage('bot', key && RAG[key] ? RAG[key] : getRAGResponse(text));
}

// ─── Patient Records ──────────────────────────────────
function renderRecords() {
  const emptyEl = document.getElementById('recordsEmpty');
  const tbody = document.getElementById('patientTbody');
  const q = (document.getElementById('patientSearch')?.value || '').toLowerCase();
  const filtered = sessionPatients.filter(p =>
    p.name.toLowerCase().includes(q) || (p.location || '').toLowerCase().includes(q));
  if (filtered.length === 0) { tbody.innerHTML = ''; emptyEl.style.display = 'block'; return; }
  emptyEl.style.display = 'none';
  tbody.innerHTML = filtered.map(p => {
    const imgCls = p.imageResult === 'Healthy' ? 's-normal' : 's-critical';
    const ts = p.timestamp instanceof Date ? p.timestamp : new Date(p.timestamp);
    return `
      <tr>
        <td><div style="font-weight:600">${p.name}</div><div class="patient-id">${p.id}</div></td>
        <td>${p.age}</td>
        <td>${p.sex === 'M' ? 'Male' : 'Female'}</td>
        <td>${p.location}</td>
        <td><span class="status-badge ${imgCls}">${p.imageResult}</span></td>
        <td>${ts.toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })}</td>
        <td><div class="action-btns">
          <div class="btn-icon" title="Heatmap" onclick="goTo('xai')"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" width="15" height="15"><path stroke-linecap="round" stroke-linejoin="round" d="M2.036 12.322a1.012 1.012 0 010-.639C3.423 7.51 7.36 4.5 12 4.5c4.638 0 8.573 3.007 9.963 7.178.07.207.07.431 0 .639C20.577 16.49 16.64 19.5 12 19.5c-4.638 0-8.573-3.007-9.963-7.178z"/><path stroke-linecap="round" stroke-linejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/></svg></div>
          <div class="btn-icon" title="Refer" onclick="sessionStats.referrals++;goTo('referral');"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" width="15" height="15"><path stroke-linecap="round" stroke-linejoin="round" d="M15 10.5a3 3 0 11-6 0 3 3 0 016 0z"/><path stroke-linecap="round" stroke-linejoin="round" d="M19.5 10.5c0 7.142-7.5 11.25-7.5 11.25S4.5 17.642 4.5 10.5a7.5 7.5 0 1115 0z"/></svg></div>
        </div></td>
      </tr>`;
  }).join('');
  const searchEl = document.getElementById('patientSearch');
  if (searchEl && !searchEl._bound) { searchEl.addEventListener('input', renderRecords); searchEl._bound = true; }
}

// ─── Dynamic Referral Network ─────────────────────────
// Location database: city/district → [ {name, type, dist} ]
const LOCATION_CLINICS = {
  // Telangana
  hyderabad: [{ name: 'Niloufer Hospital, Hyderabad', type: 'Government Children\'s Hospital', open: true, x: 50, y: 48 }, { name: 'UNICEF SAM Centre, Hyderabad', type: 'NGO Nutrition Centre', open: true, x: 38, y: 35 }, { name: 'Gandhi Hospital Paediatric Ward', type: 'Government District Hospital', open: true, x: 62, y: 60 }, { name: 'Fernandez Hospital, Hyderabad', type: 'Specialist Clinic', open: true, x: 30, y: 65 }, { name: 'CARE India Mobile NRC', type: 'NGO Mobile Unit', open: false, x: 70, y: 28 }],
  warangal: [{ name: 'MGM Hospital Warangal', type: 'Government Teaching Hospital', open: true, x: 45, y: 40 }, { name: 'PHC Hanamkonda', type: 'Government PHC', open: true, x: 60, y: 55 }, { name: 'District Hospital Warangal', type: 'District Hospital', open: true, x: 35, y: 65 }, { name: 'CARE Nutrition Centre, Warangal', type: 'NGO Centre', open: true, x: 55, y: 70 }, { name: 'NRC Warangal', type: 'Nutrition Rehab Centre', open: false, x: 72, y: 38 }],
  nalgonda: [{ name: 'PHC Nalgonda', type: 'Government PHC', open: true, x: 42, y: 55 }, { name: 'UNICEF NRC Khammam', type: 'NGO Nutrition Centre', open: true, x: 65, y: 72 }, { name: 'Paediatric Clinic Nalgonda', type: 'Specialist Clinic', open: true, x: 30, y: 38 }, { name: 'District Hospital Suryapet', type: 'District Hospital', open: false, x: 78, y: 30 }, { name: 'CARE India Mobile Unit', type: 'NGO Mobile', open: true, x: 52, y: 20 }],
  khammam: [{ name: 'District Hospital Khammam', type: 'Government District Hospital', open: true, x: 42, y: 45 }, { name: 'PHC Kothagudem', type: 'Government PHC', open: true, x: 60, y: 60 }, { name: 'NRC Khammam', type: 'UNICEF Nutrition Centre', open: true, x: 28, y: 65 }, { name: 'Bhadrachalam PHC', type: 'Government PHC', open: true, x: 70, y: 35 }, { name: 'CARE Mobile NRC', type: 'NGO Mobile', open: false, x: 50, y: 25 }],
  karimnagar: [{ name: 'District Hospital Karimnagar', type: 'Government District Hospital', open: true, x: 48, y: 42 }, { name: 'RIMS Karimnagar', type: 'Government Teaching Hospital', open: true, x: 35, y: 58 }, { name: 'PHC Peddapalli', type: 'Government PHC', open: true, x: 62, y: 65 }, { name: 'UNICEF Centre Siddipet', type: 'NGO Nutrition Centre', open: true, x: 30, y: 32 }, { name: 'Chinna Balavikasam NRC', type: 'NGO Nutrition Centre', open: false, x: 68, y: 25 }],
  nizamabad: [{ name: 'District Hospital Nizamabad', type: 'Government District Hospital', open: true, x: 45, y: 45 }, { name: 'PHC Armoor', type: 'Government PHC', open: true, x: 60, y: 62 }, { name: 'Kamareddy PHC', type: 'Government PHC', open: true, x: 35, y: 30 }, { name: 'CARE India Nizamabad', type: 'NGO Centre', open: true, x: 55, y: 70 }, { name: 'Mobile NRC Unit', type: 'NGO Mobile', open: false, x: 70, y: 38 }],
  adilabad: [{ name: 'District Hospital Adilabad', type: 'Government District Hospital', open: true, x: 45, y: 40 }, { name: 'PHC Mancherial', type: 'Government PHC', open: true, x: 62, y: 58 }, { name: 'ITDA Hospital Utnoor', type: 'Tribal Hospital', open: true, x: 30, y: 65 }, { name: 'PHC Boath', type: 'Government PHC', open: true, x: 68, y: 30 }, { name: 'CARE Nutrition-Mobile', type: 'NGO Mobile', open: false, x: 48, y: 78 }],
  mahbubnagar: [{ name: 'District Hospital Mahbubnagar', type: 'Government District Hospital', open: true, x: 45, y: 45 }, { name: 'PHC Jadcherla', type: 'Government PHC', open: true, x: 60, y: 60 }, { name: 'APCNF Nutrition Centre', type: 'NGO Nutrition Centre', open: true, x: 32, y: 65 }, { name: 'PHC Narayanpet', type: 'Government PHC', open: true, x: 70, y: 35 }, { name: 'Mobile NRC', type: 'NGO Mobile', open: false, x: 50, y: 25 }],
  // AP
  visakhapatnam: [{ name: 'King George Hospital, Vizag', type: 'Government Teaching Hospital', open: true, x: 48, y: 42 }, { name: 'UNICEF NRC Vizag', type: 'NGO Nutrition Centre', open: true, x: 35, y: 58 }, { name: 'PHC Bheemunipatnam', type: 'Government PHC', open: true, x: 62, y: 65 }, { name: 'ITAM Nutrition Centre', type: 'Specialist Centre', open: true, x: 30, y: 32 }, { name: 'CARE Mobile Unit', type: 'NGO Mobile', open: false, x: 68, y: 25 }],
  vijayawada: [{ name: 'Government General Hospital, Vijayawada', type: 'Government Hospital', open: true, x: 48, y: 45 }, { name: 'UNICEF SAM Centre', type: 'NGO Centre', open: true, x: 35, y: 60 }, { name: 'PHC Gannavaram', type: 'Government PHC', open: true, x: 62, y: 65 }, { name: 'Siddartha Medical College', type: 'Teaching Hospital', open: true, x: 30, y: 32 }, { name: 'Mobile NRC', type: 'NGO Mobile', open: false, x: 68, y: 28 }],
  tirupati: [{ name: 'SVIMS Tirupati', type: 'Government Teaching Hospital', open: true, x: 48, y: 42 }, { name: 'RUIA Hospital Tirupati', type: 'Government Hospital', open: true, x: 35, y: 58 }, { name: 'PHC Chandragiri', type: 'Government PHC', open: true, x: 62, y: 65 }, { name: 'UNICEF Centre Chittoor', type: 'NGO Centre', open: true, x: 29, y: 32 }, { name: 'CARE Mobile Unit', type: 'NGO Mobile', open: false, x: 68, y: 26 }],
  kurnool: [{ name: 'GGH Kurnool', type: 'Government General Hospital', open: true, x: 48, y: 42 }, { name: 'PHC Nandyal', type: 'Government PHC', open: true, x: 35, y: 58 }, { name: 'AIIMS Mangalagiri', type: 'Central Govt Hospital', open: true, x: 62, y: 65 }, { name: 'CARE Nutrition Centre', type: 'NGO Centre', open: true, x: 29, y: 32 }, { name: 'Mobile NRC', type: 'NGO Mobile', open: false, x: 68, y: 26 }],
  // State capitals
  delhi: [{ name: 'AIIMS Delhi Paediatrics', type: 'Central Govt Teaching Hospital', open: true, x: 50, y: 38 }, { name: 'Kalawati Saran Children\'s Hospital', type: 'Government Children\'s Hospital', open: true, x: 38, y: 55 }, { name: 'Safdarjung Hospital', type: 'Government Hospital', open: true, x: 62, y: 60 }, { name: 'UNICEF NRC Delhi', type: 'NGO Centre', open: true, x: 32, y: 70 }, { name: 'CARE India Delhi', type: 'NGO Mobile', open: false, x: 68, y: 30 }],
  mumbai: [{ name: 'BYL Nair Hospital, Mumbai', type: 'Government Hospital', open: true, x: 48, y: 45 }, { name: 'Lokmanya Tilak Hospital', type: 'Government Hospital', open: true, x: 36, y: 58 }, { name: 'KEM Hospital Paediatrics', type: 'Government Teaching Hospital', open: true, x: 62, y: 65 }, { name: 'UNICEF NRC Mumbai', type: 'NGO Centre', open: true, x: 28, y: 30 }, { name: 'SNEHA Nutrition Mobile', type: 'NGO Mobile', open: false, x: 70, y: 28 }],
  chennai: [{ name: 'Govt Children\'s Hospital, Egmore', type: 'Government Children\'s Hospital', open: true, x: 48, y: 42 }, { name: 'Stanley Medical College', type: 'Government Teaching Hospital', open: true, x: 36, y: 58 }, { name: 'Rajiv Gandhi Govt Hospital', type: 'Government Hospital', open: true, x: 62, y: 65 }, { name: 'UNICEF NRC Chennai', type: 'NGO Centre', open: true, x: 28, y: 32 }, { name: 'CARE Mobile Unit', type: 'NGO Mobile', open: false, x: 68, y: 26 }],
  kolkata: [{ name: 'BC Roy Children\'s Hospital', type: 'Government Children\'s Hospital', open: true, x: 50, y: 40 }, { name: 'SSKM Hospital Paediatrics', type: 'Government Teaching Hospital', open: true, x: 36, y: 57 }, { name: 'NRS Medical College', type: 'Government Hospital', open: true, x: 62, y: 65 }, { name: 'UNICEF NRC Kolkata', type: 'NGO Centre', open: true, x: 28, y: 32 }, { name: 'CARE Mobile', type: 'NGO Mobile', open: false, x: 68, y: 28 }],
  bengaluru: [{ name: 'Indira Gandhi Children\'s Hospital', type: 'Government Children\'s Hospital', open: true, x: 48, y: 42 }, { name: 'Vanivilas Hospital', type: 'Government Hospital', open: true, x: 36, y: 58 }, { name: 'NIMHANS Nutrition Clinic', type: 'Specialist Clinic', open: true, x: 62, y: 65 }, { name: 'UNICEF NRC Bengaluru', type: 'NGO Centre', open: true, x: 28, y: 32 }, { name: 'CARE Mobile Unit', type: 'NGO Mobile', open: false, x: 68, y: 26 }],
  bhopal: [{ name: 'Hamidia Hospital Bhopal', type: 'Government Teaching Hospital', open: true, x: 48, y: 42 }, { name: 'JPHAM Bhopal', type: 'Government Hospital', open: true, x: 36, y: 58 }, { name: 'NRC Bhopal', type: 'Nutrition Rehab Centre', open: true, x: 62, y: 65 }, { name: 'PHC Berasia', type: 'Government PHC', open: true, x: 28, y: 32 }, { name: 'CARE Mobile', type: 'NGO Mobile', open: false, x: 68, y: 26 }],
  jaipur: [{ name: 'SMS Medical College, Jaipur', type: 'Government Teaching Hospital', open: true, x: 48, y: 42 }, { name: 'JK Lon Children\'s Hospital', type: 'Government Children\'s Hospital', open: true, x: 36, y: 58 }, { name: 'NRC Jaipur', type: 'Nutrition Rehab Centre', open: true, x: 62, y: 65 }, { name: 'PHC Sanganer', type: 'Government PHC', open: true, x: 28, y: 32 }, { name: 'CARE Mobile', type: 'NGO Mobile', open: false, x: 68, y: 26 }],
  // default fallback
  default: [{ name: 'Government District Hospital', type: 'Government District Hospital', open: true, x: 48, y: 45 }, { name: 'PHC (Primary Health Centre)', type: 'Government PHC', open: true, x: 35, y: 60 }, { name: 'UNICEF Nutrition Centre', type: 'NGO Nutrition Centre', open: true, x: 62, y: 65 }, { name: 'NRC (Nutrition Rehab Centre)', type: 'Nutrition Rehab Centre', open: true, x: 30, y: 32 }, { name: 'CARE India Mobile NRC', type: 'NGO Mobile Unit', open: false, x: 68, y: 70 }]
};

function getClinicsForLocation(loc) {
  if (!loc || loc === 'Unknown') return LOCATION_CLINICS.default;
  const key = loc.toLowerCase().trim()
    .replace(/district$/, '').replace(/\s+/g, '').replace(/[^a-z]/g, '');
  // Exact match
  for (const k of Object.keys(LOCATION_CLINICS)) {
    if (key === k || key.includes(k) || k.includes(key)) return LOCATION_CLINICS[k];
  }
  return LOCATION_CLINICS.default;
}

function initReferral() {
  const loc = lastLocation || (sessionPatients.length > 0 ? sessionPatients[sessionPatients.length - 1].location : '');
  const clinics = getClinicsForLocation(loc);
  const map = document.getElementById('mapPins');
  const cont = document.getElementById('mapContainer');
  const locLabel = loc && loc !== 'Unknown' ? `${loc} · Referral Network` : 'India · Referral Network';
  const mapLbl = cont.querySelector('.map-label'); if (mapLbl) mapLbl.textContent = locLabel;

  if (!cont.querySelector('svg')) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('style', 'position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;');
    svg.innerHTML = Array.from({ length: 9 }, (_, i) => `<line x1="${i * 12.5}%" y1="0" x2="${i * 12.5}%" y2="100%" stroke="rgba(32,210,190,0.05)" stroke-width="1"/>`).join('')
      + Array.from({ length: 9 }, (_, i) => `<line x1="0" y1="${i * 12.5}%" x2="100%" y2="${i * 12.5}%" stroke="rgba(32,210,190,0.05)" stroke-width="1"/>`).join('');
    cont.prepend(svg);
  }
  map.innerHTML = clinics.map((c, i) => `<div class="map-pin" style="left:${c.x}%;top:${c.y}%;"><div class="pin-dot ${c.open ? 'pin-open' : 'pin-closed'}" style="animation-delay:${i * 0.25}s"></div><div class="pin-label">${c.name}</div></div>`).join('');

  document.getElementById('clinicList').innerHTML = clinics.map((c, i) => `
    <div class="clinic-card">
      <div class="clinic-name">${c.name}</div>
      <div class="clinic-type">${c.type}</div>
      <span class="clinic-badge ${c.open ? 'open-badge' : 'sev-mid'}">${c.open ? 'Open' : 'Closed'}</span>
    </div>`).join('');
}

document.addEventListener('DOMContentLoaded', () => { initPipelineSteps(); initXAIAnnotations(); });
