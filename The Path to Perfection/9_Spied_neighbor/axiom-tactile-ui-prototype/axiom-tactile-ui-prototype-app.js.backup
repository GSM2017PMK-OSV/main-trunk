// AXIOM — Tactile Hardware UI + Local Procedural Web Audio Engine

const AudioCtx = window.AudioContext || window.webkitAudioContext;
let audioCtx = null;

function ensureAudio() {
  if (!audioCtx) audioCtx = new AudioCtx();
  if (audioCtx.state === 'suspended') audioCtx.resume();
  return audioCtx;
}

// Micro-tactile mechanical switch click via Web Audio API
function playMechanicalClick(pitch = 1600, gainAmt = 0.04) {
  const ctx = ensureAudio();
  const now = ctx.currentTime;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = 'triangle';
  osc.frequency.setValueAtTime(pitch, now);
  osc.frequency.exponentialRampToValueAtTime(pitch * 0.22, now + 0.018);

  gain.gain.setValueAtTime(gainAmt, now);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.02);

  osc.connect(gain).connect(ctx.destination);
  osc.start(now);
  osc.stop(now + 0.022);
}

// Realistic muted, damped rotary encoder detent tick (identical on every step)
function playDetentTick() {
  const ctx = ensureAudio();
  const now = ctx.currentTime;

  const osc = ctx.createOscillator();
  const filter = ctx.createBiquadFilter();
  const oscGain = ctx.createGain();

  osc.type = 'sine';
  osc.frequency.setValueAtTime(520, now);
  osc.frequency.exponentialRampToValueAtTime(135, now + 0.012);

  filter.type = 'lowpass';
  filter.frequency.setValueAtTime(620, now);
  filter.Q.setValueAtTime(0.7, now);

  oscGain.gain.setValueAtTime(0.022, now);
  oscGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.014);

  osc.connect(filter).connect(oscGain).connect(ctx.destination);
  osc.start(now);
  osc.stop(now + 0.016);
}

// Deterministic hash from prompt text so each prompt feels distinct
function hashPrompt(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

// Procedural Acoustic Sound Synthesizer responding to prompt + Length/Gain/Space
function synthesizeBuffer(prompt, { length, gain, space }, seedOffset = 0) {
  const ctx = ensureAudio();
  const sampleRate = ctx.sampleRate;
  const duration = Math.max(0.2, Math.min(3.0, length));
  const numSamples = Math.floor(sampleRate * duration);
  const buffer = ctx.createBuffer(1, numSamples, sampleRate);
  const data = buffer.getChannelData(0);

  const lower = prompt.toLowerCase();
  const seed = hashPrompt(prompt + ':' + seedOffset);
  const isMetal = /metal|bell|clang|ring|steel|iron/.test(lower);
  const isClick = /click|tick|digital|glitch|snap/.test(lower);
  const isHeavy = /heavy|thud|sub|bass|hydraulic|boom|kick/.test(lower);
  const isTexture = /texture|machine|tape|dust|grain|noise|granular/.test(lower);

  // Harmonic ratios for metallic vs woody/heavy bodies
  const baseFreq = isHeavy ? 68 + seed * 35 : isClick ? 520 + seed * 400 : 210 + seed * 160;
  const partials = isMetal
    ? [1, 2.756, 5.404, 8.933, 13.34]
    : isHeavy
      ? [1, 1.48, 2.02, 2.95]
      : [1, 2.01, 3.12, 4.78];

  const linGain = Math.pow(10, gain / 20);
  let lp = 0;
  let peak = 0.0001;

  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    const normT = t / duration;

    // Transient body
    let body = 0;
    const bodyDecay = isClick ? 28 : isHeavy ? 6.5 : 4.2 / Math.max(0.35, duration * 0.6);
    for (let p = 0; p < partials.length; p++) {
      const f = baseFreq * partials[p] * (isHeavy ? Math.exp(-t * 4.5) * 0.65 + 0.35 : 1);
      const pDecay = Math.exp(-t * bodyDecay * (1 + p * 0.55));
      body += Math.sin(2 * Math.PI * f * t + p * seed * 6) * pDecay * (1 / (p + 1));
    }

    // Dusty / granular noise tail
    const white = Math.random() * 2 - 1;
    const cutoff = isTexture ? 0.14 : isMetal ? 0.22 : 0.08;
    lp += cutoff * (white - lp);
    const tailEnv = Math.exp(-t * (isTexture ? 1.8 : 4.8 - space * 2.8)) * (0.25 + space * 0.65);
    const clickBurst = Math.exp(-t * 140) * (isClick ? 1.2 : 0.45) * white;

    // Early room reflection comb simulation controlled by Space
    let sample = (body * 0.72 + lp * tailEnv + clickBurst) * (1 - Math.pow(normT, 6));
    if (space > 0.02) {
      const tap1 = Math.floor(sampleRate * (0.019 + space * 0.025));
      const tap2 = Math.floor(sampleRate * (0.043 + space * 0.055));
      if (i > tap1) sample += data[i - tap1] * (0.28 * space);
      if (i > tap2) sample += data[i - tap2] * (0.22 * space);
    }

    // Soft saturation
    sample = Math.tanh(sample * 1.15 * linGain);
    data[i] = sample;
    const abs = Math.abs(sample);
    if (abs > peak) peak = abs;
  }

  // Compute spectral-like envelope curve (96 points) for the Swiss laboratory display
  const curve = [];
  const points = 96;
  const blockSize = Math.max(1, Math.floor(numSamples / points));
  for (let b = 0; b < points; b++) {
    let sumSq = 0;
    const start = b * blockSize;
    for (let j = 0; j < blockSize && start + j < numSamples; j++) {
      const v = data[start + j];
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / blockSize);
    curve.push(Math.min(1, rms * 2.1));
  }

  const peakDb = 20 * Math.log10(Math.max(0.0001, peak));
  return { buffer, curve, peakDb, duration };
}

// Encode AudioBuffer to 16-bit PCM WAV Blob
function audioBufferToWav(buffer) {
  const numOfChan = buffer.numberOfChannels;
  const length = buffer.length * numOfChan * 2 + 44;
  const out = new ArrayBuffer(length);
  const view = new DataView(out);
  const channels = [];
  let offset = 0;
  let pos = 0;

  const setUint16 = (d) => { view.setUint16(pos, d, true); pos += 2; };
  const setUint32 = (d) => { view.setUint32(pos, d, true); pos += 4; };

  setUint32(0x46464952); // "RIFF"
  setUint32(length - 8);
  setUint32(0x45564157); // "WAVE"
  setUint32(0x20746d66); // "fmt "
  setUint32(16);
  setUint16(1); // PCM
  setUint16(numOfChan);
  setUint32(buffer.sampleRate);
  setUint32(buffer.sampleRate * 2 * numOfChan);
  setUint16(numOfChan * 2);
  setUint16(16);
  setUint32(0x61746164); // "data"
  setUint32(length - pos - 4);

  for (let i = 0; i < numOfChan; i++) channels.push(buffer.getChannelData(i));
  while (pos < length) {
    for (let i = 0; i < numOfChan; i++) {
      const s = Math.max(-1, Math.min(1, channels[i][offset]));
      view.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      pos += 2;
    }
    offset++;
  }
  return new Blob([out], { type: 'audio/wav' });
}

// --- Application State (Bank A & Bank B) ---
const state = {
  activeBank: 'A',
  isPlaying: false,
  playStartTime: 0,
  activeSource: null,
  dialAngle: 0,
  banks: {
    A: {
      prompt: 'Dry metal impact with a short dusty tail',
      length: 1.1,
      gain: 0.0,
      space: 0.28,
      seed: 1,
      rendered: null
    },
    B: {
      prompt: 'Crisp digital click with tight sub transient',
      length: 0.65,
      gain: -1.5,
      space: 0.14,
      seed: 2,
      rendered: null
    }
  }
};

const PARAM_SPEC = {
  length: { min: 0.2, max: 3.0, def: 1.1, format: (v) => `${v.toFixed(2)} s` },
  gain:   { min: -24, max: 6.0, def: 0.0, format: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} dB` },
  space:  { min: 0.0, max: 1.0, def: 0.28, format: (v) => `${Math.round(v * 100)}%` }
};

// --- DOM Elements ---
const promptInput = document.getElementById('promptInput');
const btnGenerate = document.getElementById('btnGenerate');
const btnPlay = document.getElementById('btnPlay');
const btnAB = document.getElementById('btnAB');
const btnExport = document.getElementById('btnExport');
const localLed = document.getElementById('localLed');
const readoutDuration = document.getElementById('readoutDuration');
const readoutSlot = document.getElementById('readoutSlot');
const readoutPeak = document.getElementById('readoutPeak');
const readoutStatus = document.getElementById('readoutStatus');
const scopeCanvas = document.getElementById('scopeCanvas');
const scopeCtx = scopeCanvas.getContext('2d');
const oledScreen = document.getElementById('oledScreen');
const inspectorOverlay = document.getElementById('inspectorOverlay');
const btnInspector = document.getElementById('btnInspector');

function currentBank() {
  return state.banks[state.activeBank];
}

// --- Swiss Laboratory Scope Renderer ---
function resizeCanvas() {
  const rect = scopeCanvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  scopeCanvas.width = Math.max(1, Math.round(rect.width * dpr));
  scopeCanvas.height = Math.max(1, Math.round(rect.height * dpr));
  drawScope();
}

function drawScope(playheadNorm = -1) {
  const w = scopeCanvas.width;
  const h = scopeCanvas.height;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  scopeCtx.clearRect(0, 0, w, h);

  // Subtle logarithmic-style vertical gridlines (matching the hardware render)
  scopeCtx.strokeStyle = 'rgba(255, 255, 255, 0.055)';
  scopeCtx.lineWidth = 1;
  const padX = w * 0.04;
  const padY = h * 0.14;
  const innerW = w - padX * 2;
  const innerH = h - padY * 2;

  for (let i = 0; i <= 4; i++) {
    const y = Math.round(padY + (innerH * i) / 4) + 0.5;
    scopeCtx.beginPath();
    scopeCtx.moveTo(padX, y);
    scopeCtx.lineTo(w - padX, y);
    scopeCtx.stroke();
  }

  for (let oct = 0; oct < 4; oct++) {
    for (let sub = 1; sub <= 9; sub++) {
      const norm = (oct + Math.log10(sub)) / 4;
      const x = Math.round(padX + norm * innerW) + 0.5;
      scopeCtx.strokeStyle = sub === 1 ? 'rgba(255,255,255,0.08)' : 'rgba(255,255,255,0.032)';
      scopeCtx.beginPath();
      scopeCtx.moveTo(x, padY);
      scopeCtx.lineTo(x, h - padY);
      scopeCtx.stroke();
    }
  }

  // Draw spectral curve + subtle warm amber fill
  const bank = currentBank();
  const curve = bank.rendered ? bank.rendered.curve : Array.from({ length: 96 }, (_, i) => {
    const t = i / 95;
    return Math.exp(-t * 2.1) * (0.55 + 0.18 * Math.sin(i * 0.45) + 0.08 * Math.cos(i * 1.1));
  });

  // Subtle vertical energy bars underneath (restrained spectrogram texture)
  for (let i = 0; i < curve.length; i++) {
    const x = padX + (i / (curve.length - 1)) * innerW;
    const v = curve[i];
    const barH = v * innerH * 0.72;
    const yTop = h - padY - barH;
    const grad = scopeCtx.createLinearGradient(0, yTop, 0, h - padY);
    grad.addColorStop(0, 'rgba(226, 135, 67, 0.22)');
    grad.addColorStop(1, 'rgba(226, 135, 67, 0.01)');
    scopeCtx.fillStyle = grad;
    scopeCtx.fillRect(x, yTop, Math.max(1.5, innerW / curve.length - 1), barH);
  }

  // Razor-sharp 1.5px warm amber laboratory curve
  scopeCtx.beginPath();
  for (let i = 0; i < curve.length; i++) {
    const x = padX + (i / (curve.length - 1)) * innerW;
    const y = h - padY - curve[i] * innerH * 0.78 - innerH * 0.06;
    if (i === 0) scopeCtx.moveTo(x, y);
    else scopeCtx.lineTo(x, y);
  }
  scopeCtx.strokeStyle = '#d89b62';
  scopeCtx.lineWidth = 1.35 * dpr;
  scopeCtx.lineJoin = 'round';
  scopeCtx.stroke();

  // Playhead sweep
  if (playheadNorm >= 0 && playheadNorm <= 1) {
    const px = padX + playheadNorm * innerW;
    scopeCtx.strokeStyle = 'rgba(255, 224, 185, 0.85)';
    scopeCtx.lineWidth = 1.2 * dpr;
    scopeCtx.beginPath();
    scopeCtx.moveTo(px, padY);
    scopeCtx.lineTo(px, h - padY);
    scopeCtx.stroke();
  }
}

// --- Knob Physics ---
function updateKnobVisual(el, param, value) {
  const spec = PARAM_SPEC[param];
  const norm = (value - spec.min) / (spec.max - spec.min);
  const angle = -135 + norm * 270;
  el.querySelector('.knob-rotor').style.transform = `rotate(${angle.toFixed(1)}deg)`;
  el.querySelector('.knob-tooltip').textContent = spec.format(value);
  el.setAttribute('aria-valuenow', value.toFixed(2));
}

function syncAllUI() {
  const bank = currentBank();
  promptInput.value = bank.prompt;
  readoutDuration.textContent = `${bank.length.toFixed(2)} s`;
  readoutSlot.textContent = `Bank ${state.activeBank}`;
  readoutPeak.textContent = bank.rendered ? `${bank.rendered.peakDb.toFixed(1)} dBFS` : '-0.8 dBFS';
  btnAB.classList.toggle('is-active', state.activeBank === 'B');

  document.querySelectorAll('.ctrl-knob').forEach((el) => {
    const p = el.dataset.param;
    updateKnobVisual(el, p, bank[p]);
  });

  drawScope();
}

function setupKnobs() {
  document.querySelectorAll('.ctrl-knob').forEach((el) => {
    const param = el.dataset.param;
    const spec = PARAM_SPEC[param];
    let dragging = false;
    let startY = 0;
    let startVal = 0;
    let lastTickStep = -1;

    const applyValue = (nextVal, withTick = false) => {
      const clamped = Math.max(spec.min, Math.min(spec.max, nextVal));
      const bank = currentBank();
      bank[param] = clamped;
      updateKnobVisual(el, param, clamped);
      if (param === 'length') readoutDuration.textContent = `${clamped.toFixed(2)} s`;

      const step = Math.round(((clamped - spec.min) / (spec.max - spec.min)) * 14);
      if (withTick && step !== lastTickStep) {
        lastTickStep = step;
        playDetentTick();
      }

      if (bank.rendered) {
        bank.rendered = synthesizeBuffer(bank.prompt, bank, bank.seed);
        readoutPeak.textContent = `${bank.rendered.peakDb.toFixed(1)} dBFS`;
        drawScope();
      }
    };

    el.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      dragging = true;
      startY = e.clientY;
      startVal = currentBank()[param];
      el.classList.add('is-dragging');
      el.setPointerCapture(e.pointerId);
    });

    el.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const dy = startY - e.clientY;
      const sensitivity = e.shiftKey ? 450 : 160;
      const delta = (dy / sensitivity) * (spec.max - spec.min);
      applyValue(startVal + delta, true);
    });

    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      el.classList.remove('is-dragging');
    };

    el.addEventListener('pointerup', endDrag);
    el.addEventListener('pointercancel', endDrag);

    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      const step = (spec.max - spec.min) * (e.shiftKey ? 0.01 : 0.04);
      applyValue(currentBank()[param] + (e.deltaY < 0 ? step : -step), true);
    }, { passive: false });

    el.addEventListener('dblclick', () => {
      playMechanicalClick(1400, 0.035);
      applyValue(spec.def, false);
    });
  });
}

// --- Playback & Generation ---
function stopPlayback() {
  if (state.activeSource) {
    try { state.activeSource.stop(); } catch {}
    state.activeSource = null;
  }
  state.isPlaying = false;
  btnPlay.classList.remove('is-active');
  readoutStatus.textContent = 'Ready';
  readoutStatus.classList.remove('active');
  drawScope(-1);
}

function playCurrentSound() {
  const ctx = ensureAudio();
  const bank = currentBank();
  if (!bank.rendered) {
    bank.rendered = synthesizeBuffer(bank.prompt, bank, bank.seed);
  }
  stopPlayback();

  const src = ctx.createBufferSource();
  src.buffer = bank.rendered.buffer;
  src.connect(ctx.destination);
  state.activeSource = src;
  state.isPlaying = true;
  state.playStartTime = ctx.currentTime;

  btnPlay.classList.add('is-active');
  readoutStatus.textContent = 'Playing';
  readoutStatus.classList.add('active');

  const dur = bank.rendered.duration;
  const tick = () => {
    if (!state.isPlaying) return;
    const elapsed = ctx.currentTime - state.playStartTime;
    if (elapsed >= dur) {
      stopPlayback();
      return;
    }
    drawScope(elapsed / dur);
    requestAnimationFrame(tick);
  };
  src.start();
  requestAnimationFrame(tick);
}

function triggerGenerate() {
  playMechanicalClick(980, 0.055);
  state.dialAngle += 24;
  document.getElementById('generateKnurl').style.transform = `rotate(${state.dialAngle}deg)`;
  btnGenerate.classList.add('is-generating');
  localLed.classList.add('busy');
  readoutStatus.textContent = 'Synthesizing...';
  readoutStatus.classList.add('active');

  const bank = currentBank();
  bank.prompt = promptInput.value.trim() || 'Dry metal impact';
  bank.seed += 1;

  setTimeout(() => {
    bank.rendered = synthesizeBuffer(bank.prompt, bank, bank.seed);
    btnGenerate.classList.remove('is-generating');
    localLed.classList.remove('busy');
    readoutPeak.textContent = `${bank.rendered.peakDb.toFixed(1)} dBFS`;
    drawScope();
    playCurrentSound();
  }, 190);
}

// --- Event Wiring ---
btnGenerate.addEventListener('click', triggerGenerate);

btnPlay.addEventListener('click', () => {
  playMechanicalClick(1300, 0.04);
  if (state.isPlaying) stopPlayback();
  else playCurrentSound();
});

oledScreen.addEventListener('click', () => {
  if (state.isPlaying) stopPlayback();
  else playCurrentSound();
});

btnAB.addEventListener('click', () => {
  playMechanicalClick(1550, 0.04);
  stopPlayback();
  state.activeBank = state.activeBank === 'A' ? 'B' : 'A';
  syncAllUI();
});

btnExport.addEventListener('click', () => {
  playMechanicalClick(1200, 0.045);
  const bank = currentBank();
  if (!bank.rendered) bank.rendered = synthesizeBuffer(bank.prompt, bank, bank.seed);
  const blob = audioBufferToWav(bank.rendered.buffer);
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `axiom-${state.activeBank.toLowerCase()}.wav`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  readoutStatus.textContent = 'Exported WAV';
  setTimeout(() => {
    if (!state.isPlaying) readoutStatus.textContent = 'Ready';
  }, 1400);
});

promptInput.addEventListener('input', () => {
  currentBank().prompt = promptInput.value;
});

promptInput.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    triggerGenerate();
  }
});

window.addEventListener('keydown', (e) => {
  if (document.activeElement === promptInput) return;
  if (e.code === 'Space') {
    e.preventDefault();
    if (state.isPlaying) stopPlayback();
    else playCurrentSound();
  }
});

document.querySelectorAll('.bar-pill[data-prompt]').forEach((btn) => {
  btn.addEventListener('click', () => {
    currentBank().prompt = btn.dataset.prompt;
    promptInput.value = btn.dataset.prompt;
    triggerGenerate();
  });
});

// Layout.json Inspector Overlay (works on both http:// and file://)
const FALLBACK_LAYOUT = {
  screens: {
    prompt: { x: 53.9, y: 24.4, w: 12.3, h: 9.4 },
    spectrogram: { x: 20.9, y: 45.2, w: 58.1, h: 18.1 }
  },
  controls: {
    generate: { cx: 74.2, cy: 29.0, wPct: 8.0, hPct: 10.67 },
    play: { cx: 25.4, cy: 72.0, wPct: 5.08, hPct: 6.77 },
    ab: { cx: 32.2, cy: 72.0, wPct: 5.08, hPct: 6.77 },
    length: { cx: 41.2, cy: 72.0, wPct: 5.27, hPct: 7.03 },
    gain: { cx: 50.0, cy: 72.0, wPct: 5.27, hPct: 7.03 },
    space: { cx: 58.8, cy: 72.0, wPct: 5.27, hPct: 7.03 },
    export: { x: 65.2, y: 70.0, w: 5.1, h: 4.2 }
  }
};

async function buildInspector() {
  let layout = FALLBACK_LAYOUT;
  try {
    const res = await fetch('layout.json');
    if (res.ok) layout = await res.json();
  } catch {}
  inspectorOverlay.innerHTML = '';

  const addBox = (label, left, top, width, height) => {
    const div = document.createElement('div');
    div.className = 'inspector-box';
    div.style.left = `${left}%`;
    div.style.top = `${top}%`;
    div.style.width = `${width}%`;
    div.style.height = `${height}%`;
    div.textContent = label;
    inspectorOverlay.appendChild(div);
  };

  Object.entries(layout.screens).forEach(([k, s]) => addBox(`screen.${k}`, s.x, s.y, s.w, s.h));
  Object.entries(layout.controls).forEach(([k, c]) => {
    if (c.cx !== undefined) {
      addBox(k, c.cx - c.wPct / 2, c.cy - c.hPct / 2, c.wPct, c.hPct);
    } else {
      addBox(k, c.x, c.y, c.w, c.h);
    }
  });
}

btnInspector.addEventListener('click', () => {
  const vis = inspectorOverlay.classList.toggle('visible');
  btnInspector.classList.toggle('active', vis);
});

window.addEventListener('resize', resizeCanvas);

// Init
setupKnobs();
syncAllUI();
resizeCanvas();
buildInspector().catch(() => {});
