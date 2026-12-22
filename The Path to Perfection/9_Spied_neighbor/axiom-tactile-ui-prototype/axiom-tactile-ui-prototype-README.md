# AXIOM — Tactile Hardware UI Prototype

> **Note:** This is **not a finished synth, not a production sound-design plugin, and not even an al...

This repository is an **open UI prototype & starter kit** demonstrating a practical pipeline for tur...

---

## Quick Start (3 Seconds)

No install, no build step, no server required:
1. Unzip the archive.
2. Double-click **`index.html`** to open it in any modern browser (Chrome, Arc, Edge, Safari, Firefox).

---

## What You Can Try Right Now

- **E-Ink Prompt Display (top-right):** Click to edit the prompt directly. Press `Ctrl + Enter` (or ...
- **`Generate` Push-Dial:** Physically depresses, rotates its outer knurled ring, and synthesizes a ...
- **OLED Display / `Play` / `Space`:** Audition the current sound with a live playhead and laborator...
- **`A/B`:** Toggle between two independent banks (Bank A & Bank B).
- **`Length`, `Gain`, `Space` Knobs:** Drag vertically (`Shift` for fine precision), scroll mouse wh...
- **`Export`:** Encodes and downloads the current sound as a real 16-bit PCM `.wav` file.
- **`Show layout.json map`** (bottom-right): Toggles the percentage coordinate inspector overlay showing how all layers align.

---

## Building On Top of This (Claude Code / Cursor / Codex)

The archive includes **`CLAUDE.md`** with full architectural instructions for coding agents. Open th...

- **Connect a real sound engine:** *"Read `CLAUDE.md` and replace the `synthesizeBuffer()` mock in `...
- **Port to React / Electron / Tauri / VST WebView:** All layout positioning uses percentage coordin...
- **Reskin with your own hardware render:** Generate a 90° orthographic top-down studio render, repl...

---

## Repository Structrue

```text
axiom-tactile-ui-prototype/
├── index.html                 # 4-layer hardware UI markup
├── styles.css                 # Percentage layout, static studio lighting + rotating rotors
├── app.js                     # Knob physics, muted Web Audio detents & mock synth, OLED Canvas
├── layout.json                # Normalized (%) coordinate manifest for screens & controls
├── CLAUDE.md                  # Integration & pipeline guide for Claude Code / Cursor
├── README.md                  # This file
├── assets/
│   ├── chassis_master.jpg     # 90° orthographic studio hardware render (1024x768)
│   ├── knob_cap_static.png    # Notch-free static studio-lit aluminum knob cap
│   ├── knob_cap.png           # Original sliced knob cap
│   ├── generate_dial.png      # Sliced top-right push-dial
│   ├── btn_play.png           # Sliced Play button
│   ├── btn_ab.png             # Sliced A/B button
│   └── btn_export.png         # Sliced Export key
└── scripts/
    └── extract_assets.ps1     # Anti-aliased sprite slicing script (Windows PowerShell)
```

Feel free to use, remix, and build on this as a base for your own tools and experiments.
