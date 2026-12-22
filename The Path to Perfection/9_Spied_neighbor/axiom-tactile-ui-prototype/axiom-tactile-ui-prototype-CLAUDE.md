# CLAUDE.md — AXIOM Tactile Hardware UI Integration Guide

This repository contains the complete **asset-driven hardware UI** for **AXIOM — Acoustic Instrument...

## 1. Architectrue Overview (4-Layer Sandwich)

All interactive elements sit inside `.hardware-frame` (`aspect-ratio: 4 / 3; container-type: inline-...

- **Layer 0 — Studio Chassis (`assets/chassis_master.jpg`):** Full-bleed orthographic hardware shell...
- **Layer 1 — Live Recessed Screens & Static Metal Caps:**
  - `.screen-eink` (`53.9%, 24.4%, 12.3% x 9.4%`): Live editable `<textarea>` styled as matte recessed e-ink.
  - `.screen-oled` (`20.9%, 45.2%, 58.1% x 18.1%`): Live high-DPI `<canvas>` spectrogram / spectral ...
  - `.knob-static-metal` (`assets/knob_cap_static.png`) and `.generate-static-metal` (`assets/genera...
- **Layer 2 — Interactive Rotors & Physical Switches:**
  - `.knob-rotor`: Rotates `-135deg` to `+135deg`. Contains ONLY the recessed burnt-orange enamel in...
  - `.ctrl-play`, `.ctrl-ab`, `.ctrl-export`, `.ctrl-generate`: Sliced hardware buttons (`assets/btn...
- **Layer 3 — Fixed Optical Overlays (`pointer-events: none`):**
  - `.knob-lighting-fixed` / `.lighting-cap`: Non-rotating top-left studio softbox lighting wash (`m...
  - `.glass-glare`: Diagonal anti-reflective sapphire glass specular sheen over the live OLED canvas.

---

## 2. Non-Negotiable Visual & Tactile Rules

When porting this into React, Electron, Tauri, JUCE WebView, or an existing web app, **preserve these rules**:

1. **NEVER rotate the studio-lit metal cap PNG.**
   Real lathe-turned aluminum has an anisotropic specular reflection locked to the studio light sour...
2. **Keep rotary detent audio muted, fixed-pitch, and spaced out.**
   In `app.js`, `playDetentTick()` uses a low-passed (`620 Hz`) sine impulse (`520 -> 135 Hz`) trigg...
3. **Use `cqw` units for all typography inside `.hardware-frame`.**
   Because `.hardware-frame` declares `container-type: inline-size`, all text inside the e-ink displ...
4. **Typography style:** Sentence case only (no `ALL CAPS`), crisp Swiss sans-serif (`Inter` / `Neue...

---

## 3. Wiring to the Real AXIOM Engine

In `app.js`, the mock synthesis engine is cleanly isolated so you can swap in the real local/cloud AXIOM backend:

- **Replace `synthesizeBuffer(prompt, params, seed)`** with your real AXIOM audio generation call (l...
- **Control bindings:**
  - Prompt text: `#promptInput` (`Ctrl/Cmd + Enter` triggers `triggerGenerate()`).
  - Trigger: `#btnGenerate` → calls generation and pulses `#localLed` + `.generate-ring`.
  - Parameters: `#knobLength` (`0.2–3.0 s`), `#knobGain` (`-24 to +6 dB`), `#knobSpace` (`0–1`). Sup...
  - Transport & Compare: `#btnPlay` (and `Space` key or clicking `#oledScreen`), `#btnAB` (switches ...
  - Export: `#btnExport` encodes the active `AudioBuffer` to 16-bit PCM `.wav` via `audioBufferToWav()`.

---

## 4. Swapping in New Nano Banana Renders (Repeatable Pipeline)

To reskin or iterate on the hardware chassis without rewriting UI logic:

1. Generate a **strictly 90° orthographic top-down studio product photograph** (avoid words like "UI...
2. *(Optional)* Run a Nano Banana **Deconstruction Pass** to remove baked-in labels and blank out th...
3. Replace `assets/chassis_master.jpg`, update coordinates in `layout.json` and `scripts/extract_assets.ps1`, and re-run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/extract_assets.ps1
   ```
4. For rotary knobs, always composite a **notch-free static cap** (`knob_cap_static.png`) from clean...
