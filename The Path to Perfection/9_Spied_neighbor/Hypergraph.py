"""
cymAGIc Resonance Finder + Cymatic Hypergraph
=============================================
Drives a speaker at a fixed frequency, watches live topology from the dish
via camera + GUDHI, and tunes amplitude to find the resonant standing wave.

This build adds the Cymatic Hypergraph layer from the browser detector on top
of the working YESS finder: the Delaunay triangulation already computed for
the regularity score is rendered live (vertices = H0 peaks, hyperedges =
triangles, holes = H1), and a per-frequency memory accumulates observations
and resonance locks into a ranked freq -> best-amp map across the session.

How it works
------------
  1. Outputs a sine wave at your chosen frequency through system audio
  2. Starts at low amplitude, ramps up in small steps
  3. At each amplitude level, waits for the dish to settle
  4. Measures topology stability:
       - low bottleneck distance  = pattern isn't changing  (stable)
       - high total persistence   = strong defined featrues (resonant)
       - consistent Betti numbers = same # of peaks/rings   (standing wave)
  5. Tracks persistent featrue strength; the learner judges motion separately
  6. When score peaks and begins to drop, backs off to the optimum
  7. Reports the resonant amplitude

Usage
-----
  python cymatic_resonance_finder.py --freq 120
  python cymatic_resonance_finder.py --freq 80 --amp-min 0.02 --amp-max 0.9
  python cymatic_resonance_finder.py --help

Dependencies
------------
  pip install gudhi opencv-python numpy scikit-image Pillow sounddevice
"""

import argparse
import os
import json
import collections
import textwrap
import itertools
import math
import queue
import sys
import threading
import time
import tkinter as tk

try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
except ImportError:
    printtttt("ERROR: Pillow not found.  pip install Pillow"); sys.exit(1)

import cv2
import numpy as np
from skimage.filters import gaussian

# --- GUDHI ---
try:
    from gudhi import CubicalComplex
    HAVE_CUBICAL = True
except ImportError:
    HAVE_CUBICAL = False
    printtttt("[!] gudhi.CubicalComplex not available")

try:
    from gudhi.bottleneck import bottleneck_distance
    HAVE_BOTTLENECK = True
except ImportError:
    HAVE_BOTTLENECK = False

try:
    from gudhi import DelaunayComplex
    HAVE_DELAUNAY = True
except ImportError:
    HAVE_DELAUNAY = False
    printtttt("[!] gudhi.DelaunayComplex not available")

# --- Audio ---
try:
    import sounddevice as sd
    HAVE_AUDIO = True
except ImportError:
    HAVE_AUDIO = False
    printtttt("[!] sounddevice not found -- audio disabled.  pip install sounddevice")

# --- MIDI ---
try:
    import mido
    # Force the rtmidi backend: it's the one that can create the macOS/Linux
    # virtual port synths subscribe to. Without this, mido may pick a backend
    # that can't, and MIDI silently does nothing.
    try:
        mido.set_backend("mido.backends.rtmidi")
    except Exception as _e:
        printtttt(f"[!] mido rtmidi backend unavailable ({_e}); using default.")
    HAVE_MIDI = True
except ImportError:
    HAVE_MIDI = False
    printtttt("[!] mido not found -- MIDI disabled.  pip install mido python-rtmidi")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- Bit tuner: the A/B measurement that decides which two frequencies can
# hold a 1 and a 0. Kept in its own module because it is pure numpy and must
# stay testable without a camera or a dish. ---
try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import bit_tuner
    import dish_word
    import dish_time
    HAVE_BIT_TUNER = True
except ImportError:
    HAVE_BIT_TUNER = False
    printtttt("[!] bit_tuner.py / dish_word.py / dish_time.py not found -- "
          "--bit-tune, --hello, --pulse disabled")

from organisation import OrganisationObserver
from threshold_sweep import ThresholdSweep
from faraday import FaradayReader
from modes import ModeAnalyzer
import synthesis
import live_fit
import rig_control
# Parts that can be changed while the finder runs (live.py): saving modes.py
# or kinds.py loads the new version into the running finder within a second,
# keeping what it had learned; a version that fails is put back or stopped,
# never the finder.
import modes
import kinds
import live

# --- Nudge controller: the finder that never stops finding. Same tick()
# interface as AmplitudeController; selected with --nudge. Pure numpy, tested
# offline against a synthetic dish in nudge_harness.py. ---
try:
    from nudge_controller import NudgeController, NeuralNudger, ResonanceMap, Codex
    from second_tone import SecondTone
    HAVE_NUDGE = True
except ImportError:
    HAVE_NUDGE = False
    printtttt("[!] nudge_controller.py not found -- --nudge disabled")
# --- Standing tone: a whole sound file averaged into its one strongest
# frequency, so a bark or a word gets a pattern the dish can hold. ---
try:
    import standing_tone
    HAVE_STANDING_TONE = True
except ImportError:
    HAVE_STANDING_TONE = False
try:
    from slime_mold import SlimeMoldNudger
    HAVE_SLIME = True
except ImportError:
    HAVE_SLIME = False
# --- The Masked panel's Flow view: flow_view.py's own flow reader, so the
# pictrue here is the one the viewer shows. ---
try:
    from flow_view import FlowReader
    HAVE_FLOW_VIEW = True
except ImportError:
    HAVE_FLOW_VIEW = False
    printtttt("[!] flow_view.py not found -- the Masked panel's Flow view disabled")

# ──────────────────────────────────────────────────────────────────────────────
#  Audio driver -- continuous sine wave with adjustable amplitude
# ──────────────────────────────────────────────────────────────────────────────

class SineDriver:
    """Outputs a continuous tone. Amplitude can be changed at any time.

    Normally one sine — the resonance finder's single carrier. It can also hold
    SEVERAL partials at once (`set_partials`), which is how a chord is played
    into the water: two resonant modes a 3:2 apart are a physical fifth, and
    their Chladni patterns superpose in the dish rather than in a mixer.
    """

    # Hard ceiling on the summed output. This drives a real amplifier and
    # transducer, so partials are scaled DOWN to fit rather than allowed to add
    # up: two carriers at their individually calibrated amplitudes would sum
    # past unity, clip, and put a square wave into the coil.
    MAX_SUM = 0.85

    # Fastest the output may CHANGE, in amplitude units per second. A change
    # used to be glided across exactly one block, however big it was: the
    # 120Hz->60Hz retune dropped the drive 0.99 -> 0.26 in 93 ms, about five
    # cycles at 60 Hz, and that is the thump through the coil. The water
    # settles over seconds, so spreading the same move over ~0.4 s is
    # physically identical and inaudible. Small moves (the learner's ±0.004
    # tastes) still land inside one block and are unaffected.
    MAX_SLEW = 2.0
    # A new carrier SHAPE (set_wave) is crossfaded in over this long: one
    # waveform swapped for another mid-cycle is a step, and a step is a click.
    WAVE_FADE = 0.25

    def __init__(self, freq=120.0, amp=0.0, samplerate=None,
                 device=None, blocksize=1024):
        self.freq = freq
        self.amp = amp
        # Follow the DEVICE's native rate rather than assuming 44100. A rate
        # mismatch makes CoreAudio resample, and a resampler in the drive path
        # is both a latency source and a place for artefacts to appear.
        self.device = device
        self.blocksize = int(blocksize)
        self.samplerate = int(samplerate) if samplerate else self._device_rate()
        # Phase in RADIANS, accumulated per sample — not a sample counter.
        # The old form computed sin(2*pi*f*t) from absolute time t, so changing
        # f moved the whole argument at once: at t=60s a 2 Hz change jumps the
        # phase by 2*pi*2*60 ≈ 754 radians. That discontinuity is a click, and
        # through an amp into a transducer it is a thud that disturbs the very
        # standing wave the new frequency is trying to form. Accumulating phase
        # makes a retune inaudible and leaves the pattern intact.
        self._phase = 0.0
        # Extra partials beyond the main carrier: freq -> [target, phase, cur].
        # Phase is kept PER FREQUENCY and carried across changes, so a partial
        # that stays in the chord is never restarted. Amplitude is kept as a
        # target the output GLIDES toward: switching a partial off instantly
        # cuts it mid-cycle, which is a step of up to its full amplitude and
        # clicks exactly as loudly as a phase jump would. A mode that leaves the
        # chord fades over a block and is dropped once it is actually silent.
        self._partials = {}
        # Music played into the water: an EarSynth mixed in THIS callback, so
        # the carrier and the music share one limiter and one report. `music_on`
        # gates it (it fades over a block). With the carrier at zero it is off
        # too, so Stop and the silent-dish baseline really are silent. It only
        # ever gets what the carrier and partials leave free under MAX_SUM.
        # The amplitudes themselves are per note and live on the synth.
        # `music_peak` and
        # `out_peak` are what was really rendered in the last block.
        self.music = None
        self.music_on = False
        self._music_lim = 0.0
        self.music_peak = 0.0
        self.out_peak = 0.0
        # The carrier's shape: None = a sine; else (table, slope) -- one cycle
        # of waveform, peak 1, and its steepest slope per radian (a sine's is
        # 1) so the click self-check knows how fast this shape can move.
        # `_wave_want` is what was asked for, `_wave_on` what is sounding,
        # `_wave_m` how much of it: the callback fades the old shape out to
        # the sine, swaps, and fades the new one in.
        self._wave_want = self._wave_on = None
        self._wave_m = 0.0
        self._amp_cur = float(amp)
        self._slew = self.MAX_SLEW      # per-move; the pulse probe lifts it
        self.glitches = 0            # audio underruns reported by the device
        # Self-check, so "is the pop in our signal?" has an answer. A sample
        # that steps further than any sum of these sines can move in one
        # sample is a discontinuity (a click we made); a sample past +-1 is
        # clipped; the deadline margin is how early each block was ready
        # before the device played it (it shrinking over a long run is the
        # program starving the audio thread, before any underrun shows).
        self.jumps = 0
        self.clips = 0
        self._jump_worst = 0.0
        self._margin_min = None
        self._last_out = 0.0
        self._last_glitch_msg = 0.0
        self._lock = threading.Lock()
        self._stream = None

    @staticmethod
    def list_devices():
        """Every output device, so the drive can be pointed at the interface
        directly instead of whatever happens to be the system default."""
        if not HAVE_AUDIO:
            return []
        try:
            return [(i, d["name"], int(d["default_samplerate"]))
                    for i, d in enumerate(sd.query_devices())
                    if d["max_output_channels"] > 0]
        except Exception:
            return []

    def _resolve_device(self):
        """Accept an index or a name fragment; None = system default."""
        if self.device is None or not HAVE_AUDIO:
            return None
        try:
            return int(self.device)
        except (TypeError, ValueError):
            pass
        want = str(self.device).lower()
        for i, name, _sr in self.list_devices():
            if want in name.lower():
                return i
        printtttt(f"[SineDriver] no output device matching {self.device!r}; "
              f"using the system default")
        return None

    def output_index(self):
        """The device this tone really goes to, the system default resolved.
        None if that cannot be told."""
        if not HAVE_AUDIO:
            return None
        idx = self._resolve_device()
        if idx is not None:
            return idx
        try:
            return int(sd.query_devices(kind="output")["index"])
        except Exception:
            return None

    def _device_rate(self, default=44100):
        if not HAVE_AUDIO:
            return default
        try:
            idx = self._resolve_device()
            info = sd.query_devices(idx if idx is not None
                                    else sd.default.device[1])
            return int(info["default_samplerate"])
        except Exception:
            return default

    # The tone plays from its OWN process (audio_pump.py), fed this far ahead.
    # Made in here, a callback that waited on Python's lock while the finder
    # ran topology, OpenCV or the vision missed its deadline: CoreAudio logged
    # "Audio IO Overload ... client timeout", heard as a pop every ~10-60 s,
    # growing with the run (2026-12-07: 255 in an hour), and the underrun
    # counter here never saw one. Now the same callback runs on a feeder
    # thread, LEAD_S ahead, and a hold-up shorter than that cannot reach the
    # speaker. Every move lands LEAD_S later, which the water, settling over
    # seconds, does not notice.
    LEAD_S = 0.5
    PUMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audio_pump.py")

    def start(self):
        if not HAVE_AUDIO:
            printtttt("[SineDriver] No audio -- running in silent mode")
            return
        idx = self._resolve_device()
        try:
            name = (sd.query_devices(idx if idx is not None
                                     else sd.default.device[1])["name"])
        except Exception:
            name = "default"
        err = self._start_pump(None if idx is None else name)
        if err is None:
            printtttt(f"[SineDriver] Started: {self.freq:.1f} Hz -> '{name}' "
                  f"@ {self.samplerate} Hz, block {self.blocksize} "
                  f"({self.blocksize / self.samplerate * 1000:.0f} ms), in its own process "
                  f"{self.LEAD_S:g} s ahead, so the finder's work cannot make it pop")
            return
        printtttt(f"[SineDriver] own audio process unavailable ({err}); playing from this process")
        self._stream = sd.OutputStream(
            samplerate=self.samplerate, channels=1, dtype="float32",
            callback=self._callback, blocksize=self.blocksize, device=idx)
        self._stream.start()
        printtttt(f"[SineDriver] Started: {self.freq:.1f} Hz -> '{name}' "
              f"@ {self.samplerate} Hz, block {self.blocksize} "
              f"({self.blocksize / self.samplerate * 1000:.0f} ms)")

    def _start_pump(self, name):
        """Start audio_pump.py on `name` (None = system default) and the
        feeder that keeps it LEAD_S ahead. Returns None, or why not."""
        import subprocess
        if not os.path.exists(self.PUMP):
            return f"{self.PUMP} missing"
        cmd = [sys.executable, self.PUMP, "--rate", str(self.samplerate), "--block", str(self.blocksize)]
        if name:
            cmd += ["--device", name]
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        except Exception as e:
            return str(e)
        line = b""
        t_end = time.time() + 15.0
        while time.time() < t_end:            # it imports numpy + sounddevice first
            line = p.stdout.readline()
            if line.strip() == b"ready" or not line:
                break
        if line.strip() != b"ready":
            try:
                p.kill()
            except Exception:
                pass
            return "it did not start"
        self._pump, self._pump_played, self._pump_sent = p, 0, 0
        self._pump_starved = self._pump_status = 0
        self._pump_on = True

        def listen():
            for raw in p.stdout:
                parts = raw.split()
                if len(parts) == 3:
                    try:
                        self._pump_played, starved, status = (int(x) for x in parts)
                    except ValueError:
                        continue
                    if starved > self._pump_starved:
                        self.glitches += starved - self._pump_starved
                        now = time.time()
                        if now - self._last_glitch_msg > 5.0:
                            self._last_glitch_msg = now
                            printtttt(f"[SineDriver] the audio process ran dry ({self.glitches} total): "
                                  f"the finder fell more than {self.LEAD_S:g} s behind")
                    self._pump_starved, self._pump_status = starved, status

        def feed():
            buf = np.zeros((self.blocksize, 1), dtype=np.float32)
            ahead = int(self.LEAD_S * self.samplerate)
            primed = False
            while self._pump_on:
                lead = self._pump_sent - self._pump_played
                if primed:                      # how close the finder came to starving it
                    m = lead / self.samplerate
                    if self._margin_min is None or m < self._margin_min:
                        self._margin_min = m
                if lead >= ahead:
                    primed = True
                    time.sleep(0.01)
                    continue
                self._callback(buf, self.blocksize, None, None)
                data = memoryview(buf[:, 0].tobytes())
                try:
                    while data:                 # a pipe may take part of it
                        n = p.stdin.write(data)
                        data = data[n or 0:]
                except Exception:
                    break
                self._pump_sent += self.blocksize

        threading.Thread(target=listen, name="audio-pump-listen", daemon=True).start()
        threading.Thread(target=feed, name="audio-pump-feed", daemon=True).start()
        return None

    def stop(self):
        p = getattr(self, "_pump", None)
        if p is not None:
            self._pump_on = False
            try:
                p.stdin.close()
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
            self._pump = None
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def set_amp(self, amp, slew=None):
        """Aim the carrier at `amp`. The output walks there at `slew`
        amplitude units per second (default `MAX_SLEW`) rather than
        jumping; pass `float("inf")` when the STEP ITSELF is the point,
        as the pulse probe's transient is."""
        with self._lock:
            self.amp = float(np.clip(amp, 0.0, 1.0))
            self._slew = self.MAX_SLEW if slew is None else float(slew)

    def set_freq(self, freq):
        with self._lock:
            self.freq = float(freq)

    def set_partials(self, partials):
        """Hold a chord in the water. `partials` is [(freq, amp), ...]; the
        first is the main carrier (so the finder's own view of `freq`/`amp`
        stays meaningful), the rest sound alongside it.

        Amplitudes are the ones the finder calibrated for each mode. The
        CARRIER keeps its amplitude (the learner put it at the knee of its
        pattern, and a note added on top must not push it off); the rest
        are scaled together into whatever headroom is left under MAX_SUM
        — proportionally, so the balance between them is preserved."""
        items = [(float(f), max(0.0, float(a))) for f, a in partials
                 if f and f > 0]
        with self._lock:
            if not items:
                for st in self._partials.values():
                    st[0] = 0.0            # fade out, do not cut
                self.amp = 0.0
                return
            self.freq, self.amp = items[0][0], min(self.MAX_SUM, items[0][1])
            rest = sum(a for _, a in items[1:])
            room = max(0.0, self.MAX_SUM - self.amp)
            scale = min(1.0, room / rest) if rest > 0 else 0.0
            wanted = {f: a * scale for f, a in items[1:]}
            for f, st in self._partials.items():
                st[0] = wanted.pop(f, 0.0)   # departing modes fade to zero
            for f, a in wanted.items():
                self._partials[f] = [a, 0.0, 0.0]   # new ones fade in from zero
            # Reclaim anything already silent. The callback does this too, but
            # it is the only thing that does — and with no audio device there IS
            # no callback, so without this the dict grows without bound every
            # time the chord changes.
            for f in [f for f, st in self._partials.items()
                      if st[0] <= 1e-6 and st[2] <= 1e-6]:
                self._partials.pop(f, None)

    def set_wave(self, table):
        """Give the CARRIER a shape: `table` is one cycle (peak 1, no DC),
        looped at the carrier's frequency in place of the sine; None goes
        back to the sine. Amplitude and frequency stay the learner's -- only
        the shape of each cycle changes, crossfaded over WAVE_FADE. Calling
        it again with the same array is free, so it can be held per frame."""
        with self._lock:
            cur = self._wave_want[0] if self._wave_want else None
            if table is cur:
                return
            if table is None:
                self._wave_want = None
                return
            t = np.asarray(table, dtype=np.float64)
            slope = float(np.abs(np.diff(np.append(t, t[0]))).max()
                          * len(t) / (2 * np.pi))
            self._wave_want = (t, max(1.0, slope))

    def set_note(self, freq, amp):
        """One extra tone beside the carrier, for the dial: `freq` at `amp`
        (already inside the headroom -- the dial computes that from
        MAX_SUM), replacing any other extra tone; `freq` None removes it.
        The carrier's own frequency and amplitude are not touched, which
        is the whole point: the standing wave stays where the learner put
        it and the note is the only thing that changes."""
        with self._lock:
            if freq is None or freq <= 0 or amp <= 1e-6:
                for st in self._partials.values():
                    st[0] = 0.0            # fade out, do not cut
                return
            f = float(freq)
            a = max(0.0, min(float(amp), max(0.0, self.MAX_SUM - self.amp)))
            for g, st in self._partials.items():
                if abs(g - f) > 1e-6:
                    st[0] = 0.0
            if f in self._partials:
                self._partials[f][0] = a
            else:
                self._partials[f] = [a, 0.0, 0.0]
            for g in [g for g, st in self._partials.items()
                      if st[0] <= 1e-6 and st[2] <= 1e-6]:
                self._partials.pop(g, None)

    @property
    def partial_freqs(self):
        """What is actually being driven — a partial on its way out is still in
        the dict for a few milliseconds, but it is not part of the chord."""
        with self._lock:
            return [self.freq] + sorted(f for f, st in self._partials.items()
                                        if st[0] > 1e-6)

    def _callback(self, outdata, frames, time_info, status):
        # ── Realtime callback discipline ──
        # Take the lock EXACTLY TWICE: once to snapshot, once to write back.
        # It used to be taken once per partial inside the mixing loop, which is
        # an audio-thread antipattern: the main thread holds this same lock and
        # is busy with persistent homology, OpenCV and Tk, so every extra
        # acquisition is another chance for the audio thread to block past its
        # deadline. A missed deadline is an underrun, and an underrun is a POP.
        if status:
            # sounddevice reports underflow here and we used to throw it away,
            # which made "why is it popping?" unanswerable. Count it, and say so
            # occasionally rather than on every block.
            self.glitches += 1
            now = time.time()
            if now - self._last_glitch_msg > 5.0:
                self._last_glitch_msg = now
                printtttt(f"[SineDriver] audio underrun ({self.glitches} total) — "
                      f"{status}. That is the popping: the callback missed its "
                      f"deadline. Try a larger --audio-block, or send straight "
                      f"to the interface with --audio-device.")
        with self._lock:
            freq, amp_t = self.freq, self.amp
            # How far the output may move THIS block. Anything closer than
            # that lands now; anything further walks, block after block,
            # until it arrives.
            step = self._slew * frames / self.samplerate
            amp_c = self._amp_cur
            amp_n = amp_c + float(np.clip(amp_t - amp_c, -step, step))
            self._amp_cur = amp_n
            extra = [(f, v[0], v[1], v[2]) for f, v in self._partials.items()]
            phase0 = self._phase
            wave_on, wave_want, wm_c = self._wave_on, self._wave_want, self._wave_m
            music, music_on, lim_c = self.music, self.music_on, self._music_lim

        n = np.arange(1, frames + 1)
        # Amplitude glides linearly across the block, which keeps the
        # per-sample step far below the waveform's own slope.
        ramp = np.linspace(0.0, 1.0, frames, endpoint=True)
        ph = phase0 + (2.0 * np.pi * freq / self.samplerate) * n
        car = np.sin(ph)
        # Carrier shape: fade toward the wanted table; a different table is
        # reached through the sine (out, swap, in), never by a jump.
        wf = frames / (self.WAVE_FADE * self.samplerate)
        swap = wave_want is not wave_on
        wm_n = max(0.0, wm_c - wf) if swap else \
            min(1.0, wm_c + wf) if wave_on is not None else max(0.0, wm_c - wf)
        if wave_on is not None and max(wm_c, wm_n) > 0.0:
            tab = wave_on[0]
            x = (ph % (2.0 * np.pi)) * (len(tab) / (2.0 * np.pi))
            i0 = x.astype(np.int64) % len(tab)
            shaped = tab[i0] + (x - np.floor(x)) * (tab[(i0 + 1) % len(tab)] - tab[i0])
            mix = wm_c + (wm_n - wm_c) * ramp
            car = car + mix * (shaped - car)
        env = amp_c + (amp_n - amp_c) * ramp      # what is committed, sample by sample
        sig = env * car
        car_slope = wave_on[1] if wave_on is not None and max(wm_c, wm_n) > 0 else 1.0
        new_phase = float(ph[-1] % (2.0 * np.pi))     # float64 keeps precision
        updates, done = [], []
        for f, a_t, p0, a_c in extra:
            a_n = a_c + float(np.clip(a_t - a_c, -step, step))
            pph = p0 + (2.0 * np.pi * f / self.samplerate) * n
            p_env = a_c + (a_n - a_c) * ramp
            sig = sig + p_env * np.sin(pph)
            env = env + p_env
            if a_t <= 1e-6 and a_n <= 1e-6:
                done.append(f)               # faded out; safe to forget
            else:
                updates.append((f, float(pph[-1] % (2.0 * np.pi)), a_n))
        lim_n, music_peak = 0.0, 0.0
        if music is not None:
            # Fades with the carrier, and cannot push the sum past MAX_SUM on any
            # sample: the room is worked out from the same envelope being played.
            lim_n = 1.0 if music_on and amp_t > 1e-6 else 0.0
            room = np.maximum(self.MAX_SUM - env, 0.0)
            tone, bound = music.render_water(frames)
            limit = np.minimum(room, music.water_limit)
            added = tone * (lim_c + (lim_n - lim_c) * ramp) \
                * np.minimum(1.0, limit / np.maximum(bound, 1e-9))
            sig = sig + added
            music_peak = float(np.abs(added).max())

        with self._lock:
            self._phase = new_phase
            self._music_lim = lim_n
            self._wave_m = wm_n
            if swap and wm_n <= 0.0:
                self._wave_on = self._wave_want
            for f, pend, a_t in updates:
                st = self._partials.get(f)
                if st is not None:
                    st[1], st[2] = pend, a_t
            for f in done:
                self._partials.pop(f, None)
        out = np.clip(sig, -1.0, 1.0)
        # ── self-check (a few vector ops per block) ──
        if np.abs(sig).max() > 1.0:
            self.clips += 1
        step_max = (2.0 * np.pi / self.samplerate) * (
            max(amp_c, amp_n) * freq * car_slope + sum(max(a_c, a_t) * f for f, a_t, _p, a_c in extra)) \
            + abs(amp_n - amp_c) / frames + 1e-4
        worst = max(abs(float(out[0]) - self._last_out), float(np.abs(np.diff(out)).max()))
        self.music_peak = music_peak
        self.out_peak = float(np.abs(out).max())
        # The limit above is the sines' own; music can legally step faster.
        if worst > 1.05 * step_max and lim_c <= 0.0 and lim_n <= 0.0:
            self.jumps += 1
            self._jump_worst = max(self._jump_worst, worst / step_max)
        self._last_out = float(out[-1])
        try:
            m = float(time_info.outputBufferDacTime - time_info.currentTime)
            if m > 0 and (self._margin_min is None or m < self._margin_min):
                self._margin_min = m
        except Exception:
            pass
        outdata[:, 0] = out.astype(np.float32)

    def health(self):
        """The self-check since the last call: underruns, discontinuities
        (and how far past the possible the worst one was), clipped blocks,
        and the tightest deadline margin in ms. Resets the margin."""
        m, self._margin_min = self._margin_min, None
        return {"underruns": self.glitches, "jumps": self.jumps, "jump_worst": self._jump_worst,
                "clips": self.clips, "margin_ms": None if m is None else m * 1000.0,
                "block_ms": self.blocksize / self.samplerate * 1000.0}

# ──────────────────────────────────────────────────────────────────────────────
#  Topology helpers (reused from cymatic_gudhi_camera.py)
# ──────────────────────────────────────────────────────────────────────────────

def make_mask(H, W, cx, cy, radius):
    ys, xs = np.ogrid[:H, :W]
    return (xs - cx) ** 2 + (ys - cy) ** 2 <= radius ** 2

def apply_mask(gray_u8, mask):
    img = gray_u8.astype(np.float64) / 255.0
    fill = float(img[mask].mean()) if mask.any() else 0.5
    out = np.full_like(img, fill)
    out[mask] = img[mask]
    return out

def compute_cubical_ph(masked_f64, sigma=4.0, min_persist=0.001):
    """Returns (pers_array_7col, smooth_image).
    Each row: [dim, birth, death, birth_row, birth_col, death_row, death_col].
    Death location is needed for the geoCanvas H1 loop ellipses."""
    img = np.clip(gaussian(masked_f64, sigma=sigma), 0.0, 1.0)
    if not HAVE_CUBICAL:
        return np.empty((0, 7)), img
    cc = CubicalComplex(top_dimensional_cells=img.astype(np.float64))
    pers = cc.persistence()
    h, w = img.shape
    used = np.zeros((h, w), dtype=bool)
    used_d = np.zeros((h, w), dtype=bool)
    rows = []
    for dim, (b, d) in pers:
        if d == float("inf"):
            continue
        lt = d - b
        if lt < min_persist or lt > 0.99:
            continue
        diff = np.abs(img - b)
        diff[used] = 999.0
        flat_idx = int(np.argmin(diff))
        br = flat_idx // w
        bc = flat_idx % w
        used[br, bc] = True
        # Destroyer location: nearest pixel to the death value
        diff_d = np.abs(img - d)
        diff_d[used_d] = 999.0
        flat_d = int(np.argmin(diff_d))
        dr = flat_d // w
        dc = flat_d % w
        used_d[dr, dc] = True
        rows.append([dim, b, d, br, bc, dr, dc])
    if rows:
        return np.array(rows), img
    return np.empty((0, 7)), img

def pers_stats(pers_arr):
    """Compute H0/H1 counts and total persistence from 5-col numpy array."""
    if len(pers_arr) == 0:
        return {"n0": 0, "n1": 0, "h0": np.empty((0, 5)), "h1": np.empty((0, 5)),
                "sum0": 0.0, "sum1": 0.0, "total_persistence": 0.0}
    h0 = pers_arr[pers_arr[:, 0] == 0]
    h1 = pers_arr[pers_arr[:, 0] == 1]
    sum0 = float((h0[:, 2] - h0[:, 1]).sum()) if len(h0) else 0.0
    sum1 = float((h1[:, 2] - h1[:, 1]).sum()) if len(h1) else 0.0
    return {
        "n0": len(h0), "n1": len(h1),
        "h0": h0, "h1": h1,
        "sum0": sum0, "sum1": sum1,
        "total_persistence": sum0 + sum1,
    }

def compute_bottleneck_dist(pers_a, pers_b):
    """Bottleneck distance between two 5-col persistence arrays."""
    if not HAVE_BOTTLENECK or len(pers_a) == 0 or len(pers_b) == 0:
        return 0.0
    try:
        dgm_a = pers_a[:, 1:3] if isinstance(pers_a, np.ndarray) else np.array([[b, d] for _, b, d, *_ in pers_a])
        dgm_b = pers_b[:, 1:3] if isinstance(pers_b, np.ndarray) else np.array([[b, d] for _, b, d, *_ in pers_b])
        return float(bottleneck_distance(dgm_a, dgm_b))
    except Exception:
        return 0.0

# ──────────────────────────────────────────────────────────────────────────────
#  Delaunay regularity — measures how close H0 peaks form a crystal lattice
# ──────────────────────────────────────────────────────────────────────────────

def compute_delaunay_regularity(h0, img_shape):
    """Compute Delaunay triangulation regularity from H0 peak locations.

    Returns dict with:
      regularity:    0→1  (1 = perfect hexagonal lattice)
      n_triangles:   number of Delaunay triangles
      mean_area:     mean triangle area
      area_cv:       coefficient of variation of triangle areas
      edge_cv:       coefficient of variation of edge lengths
      mean_degree:   mean vertex degree (6 = perfect hex)
    """
    empty = {"regularity": 0.0, "n_triangles": 0, "mean_area": 0.0,
             "area_cv": 999.0, "edge_cv": 999.0, "mean_degree": 0.0,
             "points": np.empty((0, 2)), "triangles": []}

    if not HAVE_DELAUNAY or len(h0) < 4:
        return empty

    try:
        # H0 cols: [dim, birth, death, row, col] — use (col, row) as 2D coords
        # Normalize to [0, 1] so regularity is scale-independent
        h_img, w_img = img_shape
        pts = np.column_stack([
            h0[:, 4] / max(w_img, 1),   # x = col normalized
            h0[:, 3] / max(h_img, 1),   # y = row normalized
        ])

        dc = DelaunayComplex(points=pts.tolist(), precision="fast")
        st = dc.create_simplex_tree()

        # Extract triangles (2-simplices)
        triangles = [s for s, _ in st.get_simplices() if len(s) == 3]
        if len(triangles) < 2:
            return empty

        # Compute triangle areas and edge lengths
        areas = []
        all_edges = []
        degree = {}
        for tri in triangles:
            p0, p1, p2 = pts[tri[0]], pts[tri[1]], pts[tri[2]]
            # Area via cross product
            area = 0.5 * abs((p1[0]-p0[0])*(p2[1]-p0[1]) -
                             (p2[0]-p0[0])*(p1[1]-p0[1]))
            areas.append(area)
            # Edge lengths
            for a, b in [(p0,p1), (p1,p2), (p0,p2)]:
                all_edges.append(np.hypot(a[0]-b[0], a[1]-b[1]))
            # Vertex degrees
            for v in tri:
                degree[v] = degree.get(v, 0) + 1

        areas = np.array(areas)
        edges = np.array(all_edges)

        mean_area = float(areas.mean())
        area_cv = float(areas.std() / max(mean_area, 1e-9))
        edge_cv = float(edges.std() / max(edges.mean(), 1e-9))
        mean_deg = float(np.mean(list(degree.values())))

        # Raw regularity: low area_cv + low edge_cv = regular lattice
        raw_reg = 1.0 / (1.0 + area_cv + edge_cv)
        # Scale by mesh density — few triangles = trivially regular = meaningless
        # Need ~10+ triangles for a meaningful regularity assessment
        density = min(1.0, len(triangles) / 10.0)
        regularity = raw_reg * density

        return {
            "regularity": regularity,
            "n_triangles": len(triangles),
            "mean_area": mean_area,
            "area_cv": area_cv,
            "edge_cv": edge_cv,
            "mean_degree": mean_deg,
            "points": pts,          # (N,2) normalized [x,y] — hypergraph vertices
            "triangles": triangles, # index triples — hyperedges
        }

    except Exception as e:
        return empty

# ──────────────────────────────────────────────────────────────────────────────
#  Inferno LUT
# ──────────────────────────────────────────────────────────────────────────────

_INFERNO_LUT = (
    plt.get_cmap("inferno")(np.linspace(0, 1, 256))[:, :3] * 255
).astype(np.uint8)

# ──────────────────────────────────────────────────────────────────────────────
#  TDA Worker (background thread)
# ──────────────────────────────────────────────────────────────────────────────

class BarcodeHistory:
    """Append the actual filtered GUDHI bars, never a synthesized pattern.

    Pixel locations are the finder's intensity-matched estimates (not exact
    persistence-pair cells). Birth/death are luminance filtration values,
    not physical depths. Each row is self-describing for later replay.
    """
    def __init__(self, path):
        self.path = os.path.expanduser(path)
        self.session = f"{time.time_ns()}-{os.getpid()}"
        self.failed = False

    def append(self, pers, captrue, shape, sigma, min_persist):
        if self.failed or captrue is None:
            return
        row = {
            "schema": "cymagic.barcodes.v1", "session": self.session,
            "captrue": captrue, "processed_time": time.time(),
            "image_shape": list(shape), "sigma": sigma,
            "min_persistence": min_persist,
            "filtration": "sublevel_luminance_0_1",
            "position_method": "nearest_unused_intensity_match",
            "columns": ["dimension", "birth", "death", "birth_row", "birth_col",
                        "death_row", "death_col"],
            # Filtration values to 5 decimals (a camera grey step is 0.004)
            # and pixels as integers: full-precision floats doubled the row,
            # ~2 GB an hour at the rig's ~400 H1 bars and ~12 updates/s.
            "bars": [[int(b[0]), round(float(b[1]), 5), round(float(b[2]), 5),
                      int(b[3]), int(b[4]), int(b[5]), int(b[6])]
                     for b in np.asarray(pers)],
        }
        try:
            line = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
            # Close on each processed observation, so Stop/crash loses no
            # Python-buffered history. No files are opened on the audio thread.
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
        except (OSError, ValueError, TypeError) as e:
            self.failed = True
            printtttt(f"  [BARCODES] saving disabled: {e}")

def _strong_featrues(pers, floor=0.02):
    """How many topological featrues stand clear of the noise: on the rig, about
    15 on the silent dish and 38-70 driven. Unlike the score, it does not need the
    water to fluctuate."""
    if pers is None or len(pers) == 0 or pers.shape[1] < 3:
        return 0
    return int(((pers[:, 2] - pers[:, 1]) > floor).sum())

class RateMeter:
    """How often something really happened, over the last couple of seconds."""

    def __init__(self, span=2.0):
        self.span = float(span)
        self._times = collections.deque()

    def mark(self, now):
        self._times.append(now)

    def rate(self, now):
        t = self._times
        while t and now - t[0] > self.span:
            t.popleft()
        return (len(t) - 1) / max(now - t[0], 1e-6) if len(t) >= 2 else 0.0

class TDAWorker(threading.Thread):
    def __init__(self, sigma=4.0, min_persist=0.001, barcode_path=None):
        super().__init__(daemon=True, name="tda")
        self.sigma = sigma
        self.min_persist = min_persist
        self.history = BarcodeHistory(barcode_path) if barcode_path else None
        self._in = queue.Queue(maxsize=1)
        self._out = queue.Queue(maxsize=1)
        self._run = threading.Event(); self._run.set()
        _empty5 = np.empty((0, 5))
        _empty_del = {"regularity": 0.0, "n_triangles": 0, "mean_area": 0.0,
                      "area_cv": 999.0, "edge_cv": 999.0, "mean_degree": 0.0,
                      "points": np.empty((0, 2)), "triangles": []}
        self._last = (_empty5,
                      {"n0": 0, "n1": 0, "h0": _empty5, "h1": _empty5,
                       "sum0": 0.0, "sum1": 0.0, "total_persistence": 0.0,
                       "delaunay": _empty_del},
                      np.zeros((32, 32)))

    def put(self, arr, captrue=None):
        # Carry settings with the input: a background answer can arrive after
        # a retune, when the main loop's current settings describe another frame.
        item = (arr, dict(captrue) if captrue is not None else None)
        try: self._in.put_nowait(item)
        except queue.Full:
            try: self._in.get_nowait()
            except queue.Empty: pass
            try: self._in.put_nowait(item)
            except queue.Full: pass

    def get(self):
        try: self._last = self._out.get_nowait()
        except queue.Empty: pass
        return self._last

    def stop(self): self._run.clear()

    def run(self):
        while self._run.is_set():
            try: arr, captrue = self._in.get(timeout=0.05)
            except queue.Empty: continue
            try:
                pers, smooth = compute_cubical_ph(arr, self.sigma, self.min_persist)
                stats = pers_stats(pers)
                # When the frame was taken, so the result's age can be shown.
                stats["captrued_t"] = captrue.get("time") if captrue else None
                # Delaunay regularity from H0 peak locations
                stats["delaunay"] = compute_delaunay_regularity(
                    stats["h0"], arr.shape)
                if self.history is not None:
                    self.history.append(pers, captrue, arr.shape,
                                        self.sigma, self.min_persist)
                res = (pers, stats, smooth)
            except Exception as e:
                printtttt(f"  [TDA] {e}"); continue
            try: self._out.put_nowait(res)
            except queue.Full:
                try: self._out.get_nowait()
                except queue.Empty: pass
                try: self._out.put_nowait(res)
                except queue.Full: pass

# ──────────────────────────────────────────────────────────────────────────────
#  Stability Scorer
# ──────────────────────────────────────────────────────────────────────────────

class StabilityScorer:
    """
    Tracks featrue strength and topology stability over a sliding window.

    Geometry score = mean persistence * richness / (1 + Betti-count CV).
    It accepts static and irregular patterns. Image motion / flow are judged
    separately by the learner; this score alone does not establish resonance.
    Legacy is the default; geometry is opt-in (see geometry_score).
    """

    def __init__(self, window=30, score_mode="legacy"):
        if score_mode not in ("geometry", "legacy"):
            raise ValueError(f"Unknown score mode: {score_mode}")
        self.score_mode = score_mode
        self.window = window
        self.bottleneck_history = collections.deque(maxlen=window)
        self.persistence_history = collections.deque(maxlen=window)
        self.betti0_history = collections.deque(maxlen=window)
        self.betti1_history = collections.deque(maxlen=window)
        self.regularity_history = collections.deque(maxlen=window)
        self.jitter_history = collections.deque(maxlen=window)
        self.lifespan_history = collections.deque(maxlen=window)
        self._prev_pers = np.empty((0, 5))
        self._prev_h0_positions = None  # (N, 2) array of [row, col]
        # Slow drift of the peaks: where the H0 nodes are now versus where
        # they were DRIFT_SECS ago, in units of the spacing between nodes.
        # Frame-to-frame jitter is churn and a good Faraday pattern churns;
        # what the eye calls "the shape starts moving" is the cells
        # travelling over a second or two. A standing wave's peaks stay put
        # (drift ~0); an overdriven one's wander (drift -> 1 = a full cell).
        self._h0_trail = collections.deque()   # (t, positions)
        self.drift_history = collections.deque(maxlen=window)
        # Travel: how much MORE the peaks have moved over a long lag than
        # over a short one. Detection jitter around fixed positions does not
        # grow with lag; cells that are actually travelling do. The
        # difference is motion the eye sees, and it needs no threshold
        # calibrated to this rig.
        self.travel_history = collections.deque(maxlen=window)

    DRIFT_SECS = 1.5
    TRAVEL_SHORT = 1.0
    TRAVEL_LONG = 4.0

    def _compute_node_drift(self, h0):
        """NaN when there is nothing to track: fewer than three peaks is not
        a still pattern, it is no pattern, and reading it as drift 0 made
        rings look perfectly still next to a real standing wave."""
        now = time.time()
        if len(h0) < 3:
            self._h0_trail.clear()
            return float("nan")
        pos = np.column_stack([h0[:, 3], h0[:, 4]])
        self._h0_trail.append((now, pos))
        while len(self._h0_trail) > 1 and now - self._h0_trail[0][0] > self.TRAVEL_LONG * 1.25:
            self._h0_trail.popleft()

        def _at_lag(lag):
            # the youngest frame at least `lag` old
            best = None
            for t, p in self._h0_trail:
                if now - t >= lag:
                    best = p
            return best if best is not None and len(best) >= 3 else None

        from scipy.spatial import cKDTree
        # spacing: median nearest-neighbour distance among the current nodes
        dd, _ = cKDTree(pos).query(pos, k=2)
        spacing = float(np.median(dd[:, 1])) if dd.shape[1] > 1 else 0.0
        if spacing <= 1e-6:
            self._last_travel = float("nan")
            return float("nan")

        def _disp(old):
            moved, _ = cKDTree(old).query(pos, k=1)
            return float(np.median(moved) / spacing)

        old_s = _at_lag(self.TRAVEL_SHORT); old_l = _at_lag(self.TRAVEL_LONG)
        if old_s is not None and old_l is not None:
            self._last_travel = max(0.0, _disp(old_l) - _disp(old_s))
        else:
            self._last_travel = float("nan")

        old = _at_lag(self.DRIFT_SECS)
        if old is None:
            return float("nan")
        return float(np.clip(_disp(old), 0.0, 1.0))

    def reset(self):
        self.bottleneck_history.clear()
        self.persistence_history.clear()
        self.betti0_history.clear()
        self.betti1_history.clear()
        self.regularity_history.clear()
        self.jitter_history.clear()
        self.lifespan_history.clear()
        self.drift_history.clear()
        self.travel_history.clear()
        self._h0_trail.clear()
        self._prev_pers = np.empty((0, 5))
        self._prev_h0_positions = None

    def _compute_node_jitter(self, h0):
        """Mean nearest-neighbor displacement of H0 nodes vs previous frame."""
        if len(h0) < 2:
            self._prev_h0_positions = None
            return 0.0

        positions = np.column_stack([h0[:, 3], h0[:, 4]])  # [row, col]

        if self._prev_h0_positions is None or len(self._prev_h0_positions) < 2:
            self._prev_h0_positions = positions
            return 0.0

        # For each current node, find nearest previous node
        from scipy.spatial import cKDTree
        tree = cKDTree(self._prev_h0_positions)
        dists, _ = tree.query(positions, k=1)
        jitter = float(np.mean(dists))

        self._prev_h0_positions = positions
        return jitter

    def update(self, pers_list, stats):
        bn = compute_bottleneck_dist(self._prev_pers, pers_list)
        self._prev_pers = pers_list

        self.bottleneck_history.append(bn)
        self.persistence_history.append(stats["total_persistence"])
        self.betti0_history.append(stats["n0"])
        self.betti1_history.append(stats["n1"])
        del_stats = stats.get("delaunay", {})
        self.regularity_history.append(del_stats.get("regularity", 0.0))

        # Node jitter: how much H0 peaks move between frames
        h0 = stats.get("h0", np.empty((0, 5)))
        jitter = self._compute_node_jitter(h0)
        self.jitter_history.append(jitter)
        self._last_travel = float("nan")
        self.drift_history.append(self._compute_node_drift(h0))
        self.travel_history.append(self._last_travel)

        # Mean lifespan per featrue (not total persistence)
        n_featrues = stats["n0"] + stats["n1"]
        if n_featrues > 0:
            self.lifespan_history.append(stats["total_persistence"] / n_featrues)
        else:
            self.lifespan_history.append(0.0)

    @property
    def mean_bottleneck(self):
        if not self.bottleneck_history:
            return 0.0
        return float(np.mean(self.bottleneck_history))

    @property
    def mean_persistence(self):
        if not self.persistence_history:
            return 0.0
        return float(np.mean(self.persistence_history))

    @property
    def mean_h0(self):
        if not self.betti0_history:
            return 0.0
        return float(np.mean(self.betti0_history))

    @property
    def mean_h1(self):
        if not self.betti1_history:
            return 0.0
        return float(np.mean(self.betti1_history))

    @property
    def betti_cv(self):
        """Coefficient of variation of Betti counts — relative stability."""
        if len(self.betti0_history) < 3:
            return 999.0
        std_sum = (float(np.std(list(self.betti0_history))) +
                   float(np.std(list(self.betti1_history))))
        mean_sum = self.mean_h0 + self.mean_h1
        return std_sum / max(mean_sum, 1e-6)

    @property
    def persistence_std(self):
        if len(self.persistence_history) < 3:
            return 0.0
        return float(np.std(list(self.persistence_history)))

    @property
    def persistence_cv(self):
        """Coefficient of variation of persistence — relative oscillation."""
        mp = self.mean_persistence
        if mp < 1e-9:
            return 0.0
        return self.persistence_std / mp

    @property
    def mean_jitter(self):
        """Mean node position displacement between frames."""
        if not self.jitter_history:
            return 0.0
        return float(np.mean(self.jitter_history))

    @property
    def mean_travel(self):
        """How much further the peaks have moved over TRAVEL_LONG than over
        TRAVEL_SHORT, in cell spacings: ~0 for a standing pattern however
        much the detector jitters, growing when the cells travel. NaN when
        there has been no pattern to track."""
        v = [d for d in self.travel_history if d == d]
        if not v:
            return float("nan")
        return float(np.mean(v))

    @property
    def mean_drift(self):
        """How far the peaks have wandered over the last DRIFT_SECS, in cell
        spacings (~0.4 for a standing wave on this rig, ~1 = the shape is
        moving). NaN when there has been no pattern to track."""
        v = [d for d in self.drift_history if d == d]
        if not v:
            return float("nan")
        return float(np.mean(v))

    @property
    def mean_lifespan(self):
        """Mean persistence lifespan per featrue (bar length)."""
        if not self.lifespan_history:
            return 0.0
        return float(np.mean(self.lifespan_history))

    @property
    def total_featrues(self):
        return self.mean_h0 + self.mean_h1

    @property
    def mean_regularity(self):
        if not self.regularity_history:
            return 0.0
        return float(np.mean(self.regularity_history))

    @property
    def geometry_score(self):
        """Persistent image structrue without requiring breathing or a lattice.

        Persistence measures intensity contrast, not physical wave height or
        fractal dimension. Unwanted motion is penalized by Learn's separate
        stillness measurement. Silent structrue is NOT removed by Learn's
        baseline: on the real dish (10-23) the lamp textrue made silent water
        outscore formed patterns at 93 and 120 Hz, and the score fell as the
        drive rose. Not the default until it is measured against the silent
        dish.
        """
        richness = min(1.0, self.total_featrues / 12.0)
        return self.mean_persistence * richness / (1.0 + self.betti_cv)

    @property
    def legacy_score(self):
        """Previous objective, retained to compare both on the same frames."""
        oscillation = min(1.0, self.persistence_cv / 0.15)
        return self.geometry_score * oscillation * self.mean_regularity

    @property
    def score(self):
        return self.legacy_score if self.score_mode == "legacy" else self.geometry_score

    @property
    def is_settled(self):
        """True if we have enough samples and topology is consistent."""
        if len(self.bottleneck_history) < self.window // 2:
            return False
        return self.mean_bottleneck < 0.02 and self.betti_cv < 0.3

# ──────────────────────────────────────────────────────────────────────────────
#  Rig profile — the learned physics of the dish
# ──────────────────────────────────────────────────────────────────────────────
#
# The "analog neural cymatic computer": the dish is a physical oracle, the finder
# measures it, and this learns its transfer function — frequency → resonant
# amplitude and the achievable standing-wave score. The model is a radial-basis
# network (a Gaussian bump on every measured frequency); reading it out gives
# both a prediction AND an uncertainty (low where samples are sparse), which is
# exactly what tells the explorer where to sample next. Persisted per rig as
# JSON, so the understanding sharpens across sessions instead of restarting cold.

class RigProfile:
    def __init__(self, path, band=(28.0, 120.0), bandwidth=4.0):
        self.path = path
        self.band = band
        self.bw = float(bandwidth)              # RBF width in Hz
        self.samples = {}                       # freq_bin(int) -> (freq, amp, score)
        # Optional MusicalGrid. When set, the explorer only ever proposes
        # frequencies that would be musically usable; when None it sweeps the
        # band evenly, as it always did.
        self.grid = None
        self.load()

    # ── measurement ──
    def add(self, freq, amp, score):
        b = int(round(freq))
        prev = self.samples.get(b)
        # Keep the best standing wave seen at each frequency.
        if prev is None or score >= prev[2]:
            self.samples[b] = (float(freq), float(amp), float(score))
            self.save()

    def _pts(self):
        return list(self.samples.values())

    # ── RBF read-out: weighted by a Gaussian on distance in Hz ──
    def _weights(self, freq):
        pts = self._pts()
        if not pts:
            return [], 0.0
        w = [np.exp(-((freq - f) / self.bw) ** 2) for (f, _a, _s) in pts]
        return w, float(sum(w))

    def predict_amp(self, freq, default=0.25):
        pts = self._pts()
        w, sw = self._weights(freq)
        if sw < 1e-6:
            return default
        return float(sum(wi * a for wi, (_f, a, _s) in zip(w, pts)) / sw)

    def predict_score(self, freq):
        pts = self._pts()
        w, sw = self._weights(freq)
        if sw < 1e-6:
            return 0.0
        return float(sum(wi * s for wi, (_f, _a, s) in zip(w, pts)) / sw)

    def confidence(self, freq):
        """0…1 — how well-sampled this frequency is (nearest-bump strength)."""
        pts = self._pts()
        if not pts:
            return 0.0
        return float(max(np.exp(-((freq - f) / self.bw) ** 2) for (f, _a, _s) in pts))

    def suggest_next(self, avoid=None, explore=0.6, known_conf=0.8):
        """Acquisition: pick the frequency maximising predicted score plus an
        exploration bonus where the model is unsure. Frequencies already well
        measured (confidence ≥ known_conf) are skipped — re-testing a known point
        wastes a measurement — which forces the loop to cover the whole band and
        find every resonance, not camp on the first. Empty model → sweep."""
        lo, hi = self.band
        # With a musical grid attached, the acquisition function chooses among
        # the frequencies that would be USEFUL to have measured, rather than
        # among 96 evenly spaced ones most of which could never be played.
        cands = (np.asarray(self.grid.targets(lo, hi), dtype=float)
                 if getattr(self, "grid", None) else np.linspace(lo, hi, 96))
        if cands.size == 0:
            cands = np.linspace(lo, hi, 96)
        if not self.samples:
            return float(cands[len(cands) // 3])
        best_f, best_a = None, -1e9
        for f in cands:
            if avoid is not None and abs(f - avoid) < self.bw * 0.5:
                continue
            conf = self.confidence(f)
            if conf >= known_conf:
                continue
            acq = self.predict_score(f) + explore * (1.0 - conf)
            if acq > best_a:
                best_a, best_f = acq, float(f)
        if best_f is None:               # whole band learned → probe the weakest spot
            best_f = float(min(cands, key=lambda f: self.confidence(f)))
        return best_f

    def ranking(self, n=8):
        return sorted(self._pts(), key=lambda p: -p[2])[:n]

    # ── persistence ──
    def load(self):
        try:
            import json
            with open(self.path) as fh:
                d = json.load(fh)
            self.samples = {int(k): tuple(v) for k, v in d.get("samples", {}).items()}
            self.band = tuple(d.get("band", self.band))
            self.bw = d.get("bandwidth", self.bw)
            printtttt(f"[RigProfile] loaded {len(self.samples)} measured "
                  f"frequencies from {self.path}")
        except FileNotFoundError:
            pass
        except Exception as e:
            printtttt(f"[RigProfile] load failed ({e})")

    def save(self):
        try:
            import json
            with open(self.path, "w") as fh:
                json.dump({"band": list(self.band), "bandwidth": self.bw,
                           "samples": {str(k): list(v)
                                       for k, v in self.samples.items()}}, fh)
        except Exception as e:
            printtttt(f"[RigProfile] save failed ({e})")

# ──────────────────────────────────────────────────────────────────────────────
#  Resonance explorer — the active-learning loop over the dish
# ──────────────────────────────────────────────────────────────────────────────
#
# Predict, test, refine. Picks a frequency (exploit high score / explore the
# unknown), seeds the amplitude finder near the model's predicted resonant amp so
# it locks fast, lets the finder measure the real standing wave, records it into
# the RigProfile (sharpening the model), holds it a moment so the music plays,
# then moves on. Over time it maps the dish's whole resonance manifold.

class ResonanceExplorer:
    def __init__(self, profile: RigProfile, dwell_secs=6.0, explore=0.6):
        self.profile = profile
        self.dwell_secs = float(dwell_secs)
        self.explore = float(explore)
        self.phase = "SEARCH"           # SEARCH → DWELL → (next) SEARCH
        self.target_freq = None
        self._dwell_start = 0.0
        self.last_result = None         # (freq, amp, score, predicted_amp)

    def seed_freq(self, current_freq):
        """First frequency to test — reuse where we are if unmeasured, else the
        acquisition pick."""
        self.target_freq = current_freq
        return current_freq

    def amp_bracket(self, freq, controller):
        """Seed the amplitude search near the predicted resonant amp so a known
        frequency locks quickly; widen where the model is unsure."""
        conf = self.profile.confidence(freq)
        pred = self.profile.predict_amp(freq)
        if conf > 0.5:
            lo = max(0.0, pred * 0.6)
            hi = min(controller.amp_max, max(pred * 1.5, lo + 0.05))
        else:
            lo, hi = 0.0, controller.amp_max
        return lo, hi, pred, conf

    def on_locked(self, freq, amp, score):
        """Finder settled — record the measurement and enter the musical dwell."""
        self.profile.add(freq, amp, score)
        self.last_result = (freq, amp, score, self.profile.predict_amp(freq))
        self.phase = "DWELL"
        self._dwell_start = time.time()

    def dwell_done(self):
        return self.phase == "DWELL" and \
            (time.time() - self._dwell_start) >= self.dwell_secs

    def next_target(self):
        avoid = self.target_freq
        self.target_freq = self.profile.suggest_next(avoid=avoid,
                                                     explore=self.explore)
        self.phase = "SEARCH"
        return self.target_freq

# ──────────────────────────────────────────────────────────────────────────────
#  Amplitude Search Controller
# ──────────────────────────────────────────────────────────────────────────────

class AmplitudeController:
    """
    Continuous real-time resonance finder.

    Detects the Faraday instability as a phase transition by watching
    the topology derivative. Ramps amplitude smoothly from zero.

    Phases:
      BASELINE  — sit at zero volume, measure resting topology
      RAMP      — smooth increase, watch dH0/dt for phase transition
      TRANSIT   — topology changing fast (transition in progress)
      SETTLING  — topology stabilizing at new level (lock in when stable)
    """

    BASELINE_SECS = 3.0     # seconds at zero volume
    DERIV_WINDOW = 5.0      # seconds over which to compute derivative
    SETTLE_SECS = 3.0       # seconds of stable topology = locked in
    # A substantial pattern must persist this long to lock. 2 s was too short:
    # sloshing sustains that easily, and a mode that builds slowly had not
    # finished forming, so the finder locked and backed off part-way up.
    PATTERN_HOLD_SECS = 4.0
    ONSET_MEDIAN_SECS = 0.4 # debounce window for spotting where it first formed

    def __init__(self, amp_min=0.0, amp_max=0.85, amp_rate=0.015,
                 amp_lock_min=0.06, peak_seek=False, h1_rise=42.0,
                 score_rise=3.0, score_floor=0.45,   # keep in step with --score-floor
                 life_rise=0.0, jit_max_mult=float('inf'), hold_secs=None,
                 **_kwargs):
        # How many times its resting value the stability score must reach to
        # count as "the pattern formed". The score separates rest from
        # resonance far more cleanly than the H1 count on a textrued dish.
        self.score_rise = float(score_rise)
        # How much longer featrues must survive, and how much more they may
        # move, than they did on the silent dish. Both are RELATIVE to the
        # measured baseline rather than absolute, because "holding still" means
        # something different on foamy water than on clean water.
        self.life_rise = float(life_rise)
        self.jit_max_mult = float(jit_max_mult)
        if hold_secs is not None:
            self.PATTERN_HOLD_SECS = float(hold_secs)
        # ...and the absolute value it must reach. Guards against the resting
        # score being so near zero that any multiple of it is still noise.
        self.score_floor = float(score_floor)
        self.h1_rise_override = h1_rise  # fixed H1-rise threshold, or None=auto
        self.amp_min = amp_min
        self.amp_max = amp_max
        self.amp_rate = amp_rate
        # Never lock below this amplitude. At some frequencies (e.g. 42Hz) a
        # faint ring pattern appears at near-zero volume, but that onset edge
        # is NOT the resonant standing wave — the developed pattern needs real
        # amplitude. Without this gate the finder locks at ~0.02 every time.
        self.amp_lock_min = amp_lock_min
        # Peak-seek: instead of locking the FIRST stable pattern, sweep the
        # whole amplitude range, track the amplitude where the stability score
        # peaked, then jump back and lock there. This is what finds the BEST
        # pattern rather than riding past it to a lesser one.
        self.peak_seek = peak_seek

        self._init_state()

    def _init_state(self):
        self.current_amp = self.amp_min
        self.best_amp = self.amp_min
        self.best_score = 0.0
        self.found = False
        self.not_found = False
        self.aborted = False

        self._phase = "BASELINE"
        self._last_tick = time.time()
        self._last_printtttt = 0.0
        self.results: list[tuple[float, float]] = []
        self._last_log = 0.0

        # Baseline
        self._baseline_start = time.time()
        self._baseline_h0 = None
        self._baseline_h1 = None
        self._baseline_life = 1e-4
        self._baseline_jit = 1e-4
        self._stable_since = None
        # H1 thresholds are calibrated from measured noise during BASELINE
        self._baseline_score = 1e-4
        self._h1_noise = 3.0
        self._h1_min_rise = 10.0
        self._h1_onset = 2.0

        # Rolling topology buffer: (timestamp, h0, h1)
        # H1 matters as much as H0 on this rig: at some frequencies the
        # transition merges peaks into rings — H0 barely moves while H1 jumps.
        self._h0_buf: list[tuple[float, float, float]] = []

        # TRANSIT/SETTLING state
        self._transit_start = None     # when transition was first detected
        self._transit_amp = None       # amp at transition start
        self._detect_amp = None        # amp when the trigger fired (pre-snapback)
        self._settle_start = None      # when topology started settling
        self._peak_deriv = 0.0         # highest dH0/dt seen during transit

        # Peak-seek state: best score seen while a pattern was present, and
        # whether we've entered the amplitude window where a pattern exists.
        self._seek_best_score = 0.0
        self._seek_best_amp = self.amp_lock_min
        self._seek_peak_time = time.time()  # when the current peak was set
        self._pattern_seen = False     # has a real pattern appeared yet?
        self._verify_start = None      # confirm the returned-to peak is stable
        self._pattern_hold_start = None  # when the current sustained pattern began
        self._onset_amp = None           # amp where the pattern FIRST appeared

    def reset(self, amp_min=None, amp_max=None, amp_rate=None):
        if amp_min is not None: self.amp_min = amp_min
        if amp_max is not None: self.amp_max = amp_max
        if amp_rate is not None: self.amp_rate = amp_rate
        self._init_state()

    def abort(self, silence=True):
        """Stop immediately. By default this also SILENCES the tone (amp 0) —
        pressing Stop should actually stop the sound, not just freeze the ramp.
        Marks the search finished (but not a real lock)."""
        was_at = self.current_amp
        self.found = True
        self.aborted = True
        if silence:
            self.current_amp = 0.0
            self.best_amp = 0.0
        else:
            self.best_amp = was_at
        printtttt(f"\n  === SEARCH STOPPED at amp={was_at:.4f}"
              f"{' — tone off' if silence else ''} ===\n")

    @property
    def searching(self):
        """True while a search is actively running."""
        return not self.found

    def _chan_deriv(self, now, idx):
        """d/dt of buffer channel idx (1=H0, 2=H1) in featrues/second."""
        t_start = now - self.DERIV_WINDOW
        old_vals = [s[idx] for s in self._h0_buf if t_start <= s[0] <= t_start + 1.0]
        new_vals = [s[idx] for s in self._h0_buf if s[0] >= now - 1.0]
        if not old_vals or not new_vals:
            return 0.0
        old_mean = sum(old_vals) / len(old_vals)
        new_mean = sum(new_vals) / len(new_vals)
        return (new_mean - old_mean) / self.DERIV_WINDOW

    def _chan_std(self, secs, idx):
        now = time.time()
        vals = [s[idx] for s in self._h0_buf if s[0] >= now - secs]
        if len(vals) < 3:
            return 999.0
        mean = sum(vals) / len(vals)
        return (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5

    def _chan_median(self, secs, idx):
        now = time.time()
        vals = sorted(s[idx] for s in self._h0_buf if s[0] >= now - secs)
        if not vals:
            return None
        return vals[len(vals) // 2]

    def _h0_deriv(self, now):
        return self._chan_deriv(now, 1)

    def _h1_deriv(self, now):
        return self._chan_deriv(now, 2)

    def _h0_std(self, secs=3.0):
        return self._chan_std(secs, 1)

    def tick(self, scorer: StabilityScorer, raw_n1=None) -> float:
        """Called each frame. Returns the amplitude to use.

        raw_n1: the per-frame CubicalRipser H1 count from the visual pass —
        the rig-proven detection signal (n1 growth above the rings baseline).
        Unlike scorer.mean_h1 (GUDHI, 30-frame window at ~5fps = seconds of
        lag), it responds within a frame. Falls back to scorer.mean_h1."""
        now = time.time()
        dt = now - self._last_tick
        self._last_tick = now

        if self.found:
            return self.best_amp

        score = scorer.score
        h0 = scorer.mean_h0
        h1 = float(raw_n1) if raw_n1 is not None else scorer.mean_h1

        # Always log H0+H1 to rolling buffer (keep last 30s)
        self._h0_buf.append((now, h0, h1))
        cutoff = now - 30.0
        while self._h0_buf and self._h0_buf[0][0] < cutoff:
            self._h0_buf.pop(0)

        # ── BASELINE: sit at zero, measure resting topology ──
        if self._phase == "BASELINE":
            elapsed = now - self._baseline_start
            if now - self._last_printtttt >= 1.0:
                printtttt(f"  [BASELINE] {elapsed:.1f}/"
                      f"{self.BASELINE_SECS:.0f}s  "
                      f"H0={h0:.0f}  H1={h1:.0f}  score={score:.4f}")
                self._last_printtttt = now
            if elapsed >= self.BASELINE_SECS:
                self._baseline_h0 = h0
                # Robust H1 baseline + noise from the quiet window; the raw
                # cripser count spikes on glitch frames, so median/std-capped
                med = self._chan_median(2.5, 2)
                self._baseline_h1 = med if med is not None else h1
                # Resting stability score. On a dish with textrued/foamy water
                # the resting H1 count is nearly as high as the resonant one
                # (measured ~29 vs 30, a 1.03x margin), so H1 alone is a poor
                # discriminator. The score separates the same states by ~18x,
                # which makes it the far better onset signal.
                self._baseline_score = max(score, 1e-4)
                # Resting STABILITY, not just resting magnitude. Both existing
                # tests ask "is there a lot of structrue?" — neither asks "is it
                # holding still?", which is the entire difference between a
                # standing wave and the surface sloshing. Below the dish's first
                # mode (roughly 20-30 Hz here) the whole surface heaves: big
                # long-persistence blobs that score well and are not a pattern.
                self._baseline_life = max(scorer.mean_lifespan, 1e-4)
                self._baseline_jit = max(scorer.mean_jitter, 1e-4)
                noise = self._chan_std(2.5, 2)
                self._h1_noise = max(3.0, min(noise if noise < 999 else 3.0, 8.0))
                # Rise threshold: if the user pinned one with --h1-rise use it
                # verbatim; otherwise derive from noise (capped so a real
                # pattern always clears it).
                if self.h1_rise_override is not None:
                    self._h1_min_rise = self.h1_rise_override
                else:
                    self._h1_min_rise = min(15.0, max(8.0, 2.5 * self._h1_noise))
                self._h1_onset = max(2.0, self._h1_min_rise / self.DERIV_WINDOW)
                self._phase = "RAMP"
                printtttt(f"  === BASELINE: H0={h0:.0f} H1={self._baseline_h1:.0f} "
                      f"(noise ±{self._h1_noise:.1f}, need dH1>"
                      f"{self._h1_onset:.1f}/s rise>{self._h1_min_rise:.0f}) "
                      f"— starting ramp ===")
            return 0.0

        if score > self.best_score:
            self.best_score = score
            self.best_amp = self.current_amp

        # Log data for chart every ~1s
        if now - self._last_log >= 1.0:
            self.results.append((self.current_amp, score))
            self._last_log = now

        # Compute topology derivatives — both channels
        dh0 = self._chan_deriv(now, 1)
        dh1 = self._chan_deriv(now, 2)
        h0_std = self._chan_std(3.0, 1)
        h1_std = self._chan_std(3.0, 2)

        # ── RAMP: smooth increase ──
        if self._phase == "RAMP":
            # Keep amplitude STILL while confirming a held pattern (first-stable
            # mode) so the lock amplitude is where the pattern appeared, not
            # ~0.03 higher after the 2s hold. Peak-seek always keeps ramping.
            holding = (not self.peak_seek and self._pattern_hold_start is not None)
            if not holding:
                self.current_amp += self.amp_rate * dt
            pattern_present = h1 > (self._baseline_h1 or 0) + self._h1_min_rise

            # ═══ PEAK-SEEK: sweep the whole range, remember the BEST pattern ═══
            # This is what stops the finder riding past the good resonance —
            # it doesn't lock the first stable one, it finds the highest-scoring
            # amplitude across the sweep, then returns to it.
            if self.peak_seek:
                # Track the best score, but only where a real pattern exists
                # above the lock floor (ignoreeeee faint low-amp onsets).
                if pattern_present and self.current_amp >= self.amp_lock_min:
                    self._pattern_seen = True
                    if score > self._seek_best_score:
                        self._seek_best_score = score
                        self._seek_best_amp = self.current_amp
                        self._seek_peak_time = now

                if now - self._last_printtttt >= 2.0:
                    star = " *BEST*" if (pattern_present and score >= self._seek_best_score
                                         and self.current_amp >= self.amp_lock_min) else ""
                    printtttt(f"  [SWEEP] amp={self.current_amp:.4f}  "
                          f"H1={h1:.0f} score={score:.4f}  "
                          f"peak={self._seek_best_score:.4f}@{self._seek_best_amp:.3f}{star}")
                    self._last_printtttt = now

                # ── Stop the sweep EARLY once we're clearly past the peak ──
                # Don't blast the dish up to amp_max: once we've seen a real
                # peak and the score has fallen well below it for a sustained
                # stretch (chaos onset), the best is behind us — return now.
                past_peak = (self._pattern_seen and self._seek_best_score > 0
                             and score < 0.6 * self._seek_best_score
                             and (now - self._seek_peak_time) > 2.0
                             and self.current_amp > self._seek_best_amp + 0.05)
                reached_top = self.current_amp >= self.amp_max

                if past_peak or reached_top:
                    if self._pattern_seen and self._seek_best_score > 0:
                        self._phase = "RETURN"
                        reason = "past peak (chaos onset)" if past_peak else "reached amp_max"
                        printtttt(f"\n  >>> SWEEP DONE ({reason}) — best pattern at "
                              f"amp={self._seek_best_amp:.4f} "
                              f"(score={self._seek_best_score:.4f}). "
                              f"Returning to it. <<<\n")
                    else:
                        self.found = True
                        self.not_found = True
                        printtttt(f"\n  === RESONANCE NOT FOUND (no pattern in "
                              f"amp range) ===\n")
                        return self.best_amp
                return self.current_amp

            # ═══ First-stable-pattern mode (default) ═══
            # LOCK when a substantial pattern has been SUSTAINED above baseline
            # for a short window, above the amplitude floor. The pattern does
            # NOT need to be static — a cymatic standing wave churns frame to
            # frame; requiring stillness (small dH1) meant 42Hz never locked.
            if now - self._last_printtttt >= 1.5:
                held = (now - self._pattern_hold_start) if self._pattern_hold_start else 0
                printtttt(f"  [RAMP] amp={self.current_amp:.4f}  "
                      f"H1={h1:.0f} (base {self._baseline_h1:.0f}+{self._h1_min_rise:.0f}) "
                      f"score={score:.4f}  held={held:.1f}s")
                self._last_printtttt = now

            # Use the MEDIAN H1 over the last ~2s, not the instantaneous value.
            # A churning cymatic pattern dips below threshold on individual
            # frames; the median rides through the churn so the hold timer
            # doesn't reset every time a single frame drops.
            # ── ONSET: the amplitude where the pattern FIRST appeared ──
            # Confirmation is deliberately slow (a 2s median must cross, then a
            # 2s hold), but the amp keeps ramping while the median catches up —
            # so locking at confirmation time lands well above where the pattern
            # actually formed. Remember the onset from the INSTANTANEOUS H1 and
            # lock back to it.
            # A SHORT median (not the instantaneous value) — noise flickers the
            # raw count either side of the threshold every few frames, which
            # would otherwise keep re-arming the onset. Still ~5x faster to
            # respond than the 2s confirmation median.
            h1_fast = self._chan_median(self.ONSET_MEDIAN_SECS, 2) or h1
            # EITHER signal can call it: the H1 count rising above the quiet
            # baseline, OR the stability score lifting off its resting value.
            # The score is usually the one that fires — it separates rest from
            # resonance by a far wider margin than the raw loop count.
            h1_hit = h1_fast > (self._baseline_h1 or 0) + self._h1_min_rise
            # A RELATIVE rise alone is not evidence: the resting score is near
            # zero, so 3x it is still near zero and ordinary noise clears it
            # (observed locking at score 0.059 on a visibly still dish, where
            # real patterns score 0.65-2.0). The score must ALSO reach a
            # substantial absolute value.
            score_hit = (score > self._baseline_score * self.score_rise
                         and score > self.score_floor)
            # ── Optional stillness gate — NEUTRAL BY DEFAULT, and here is why ──
            # It is tempting to require that a "standing" wave hold still:
            # long-lived featrues, little frame-to-frame movement. That is true
            # of sand on a Chladni plate. It is NOT true of Faraday waves in
            # water, which are visually structrued and topologically churning at
            # the same time — measured on this rig, a textbook pattern scoring
            # 1.26 had lifespan 0.053 and jitter 11.1: SHORTER-lived and far MORE
            # mobile than the silent dish. Requiring stillness rejected every
            # real resonance. The score is the discriminator; this is kept for a
            # rig where stillness does mean something, and off otherwise.
            # Disabled means DISABLED. life_rise=1.0 still demanded "at least
            # as long-lived as the silent dish", which a water pattern fails by
            # a hair (0.053 vs 0.055) — so the gate kept rejecting real
            # resonances even at what looked like a neutral setting.
            life_ok = (self.life_rise <= 0.0
                       or scorer.mean_lifespan
                       >= self._baseline_life * self.life_rise)
            jit_ok = (not np.isfinite(self.jit_max_mult)
                      or scorer.mean_jitter
                      <= self._baseline_jit * self.jit_max_mult)
            standing = life_ok and jit_ok

            # The onset is the amplitude the finder BACKS OFF TO, so it must
            # also be a standing one — recording it on the first flicker is
            # precisely how it ended up parked below where the pattern forms.
            onset_now = ((h1_hit or score_hit) and standing
                         and self.current_amp >= self.amp_lock_min)
            if onset_now and self._onset_amp is None:
                self._onset_amp = self.current_amp
                printtttt(f"  >>> Pattern onset at amp={self.current_amp:.4f} "
                      f"(H1={h1_fast:.0f} life={scorer.mean_lifespan:.3f} "
                      f"jit={scorer.mean_jitter:.1f}) — confirming <<<")
            elif not onset_now and self._pattern_hold_start is None:
                self._onset_amp = None      # false start, forget it

            h1_med = self._chan_median(self.PATTERN_HOLD_SECS, 2) or h1
            substantial = ((h1_med > (self._baseline_h1 or 0) + self._h1_min_rise
                            or score_hit)
                           and standing
                           and self.current_amp >= self.amp_lock_min)
            if substantial and self._stable_since is None:
                self._stable_since = now
                printtttt(f"  >>> Pattern STANDING at amp={self.current_amp:.4f} "
                      f"(life {scorer.mean_lifespan:.3f} vs base "
                      f"{self._baseline_life:.3f}, jit {scorer.mean_jitter:.1f} "
                      f"vs base {self._baseline_jit:.1f}) <<<")
            elif not substantial:
                self._stable_since = None
            if substantial:
                if self._pattern_hold_start is None:
                    self._pattern_hold_start = now
                    printtttt(f"  >>> Pattern present at amp={self.current_amp:.4f} "
                          f"(H1 median={h1_med:.0f}) — holding {self.PATTERN_HOLD_SECS:.0f}s "
                          f"to confirm <<<")
                # Sustained (by median) for the hold window -> lock at ONSET
                elif now - self._pattern_hold_start >= self.PATTERN_HOLD_SECS:
                    self.found = True
                    lock_at = self._onset_amp if self._onset_amp is not None \
                        else self.current_amp
                    over = self.current_amp - lock_at
                    self.best_amp = lock_at
                    self.current_amp = lock_at      # drive returns there
                    self.best_score = score
                    printtttt(f"\n  === RESONANCE FOUND: {self.best_amp:.4f} "
                          f"(H1 median={h1_med:.0f} score={score:.4f}"
                          f"{f'; backed off {over:.4f} to the onset' if over > 1e-4 else ''}) ===\n")
                    return self.best_amp
            else:
                # Median dropped below threshold — pattern genuinely gone
                if self._pattern_hold_start is not None:
                    printtttt(f"  >>> Pattern faded at amp={self.current_amp:.4f} "
                          f"(H1 median={h1_med:.0f}) — resetting hold <<<")
                self._pattern_hold_start = None
                self._onset_amp = None

            if self.current_amp >= self.amp_max:
                self.found = True
                self.not_found = True
                printtttt(f"\n  === RESONANCE NOT FOUND ===\n")
                return self.best_amp

        # ── RETURN: drive back to the best amplitude found during the sweep,
        # verify the pattern re-forms there, then lock ──
        elif self._phase == "RETURN":
            target = self._seek_best_amp
            # Ease toward the target (fast but not instant — lets the dish
            # respond so we can verify the pattern actually re-forms)
            step = self.amp_rate * 4 * dt
            if self.current_amp > target + step:
                self.current_amp -= step
            elif self.current_amp < target - step:
                self.current_amp += step
            else:
                self.current_amp = target

            at_target = abs(self.current_amp - target) < 1e-3
            pattern_here = h1 > (self._baseline_h1 or 0) + self._h1_min_rise * 0.6

            if now - self._last_printtttt >= 1.0:
                printtttt(f"  [RETURN] amp={self.current_amp:.4f}->{target:.4f}  "
                      f"H1={h1:.0f}  pattern={'yes' if pattern_here else 'no'}")
                self._last_printtttt = now

            if at_target:
                if self._verify_start is None:
                    self._verify_start = now
                # Hold at the target for a short verify window, then lock —
                # regardless of whether the pattern looks identical (the score
                # we measured on the way up was real; hysteresis may make the
                # return look slightly different, but this IS the best amp).
                if now - self._verify_start >= min(self.SETTLE_SECS, 2.0):
                    self.found = True
                    self.best_amp = self.current_amp
                    self.best_score = self._seek_best_score
                    printtttt(f"\n  === RESONANCE FOUND (peak): {self.best_amp:.4f} "
                          f"(H1={h1:.0f} score={self._seek_best_score:.4f}) ===\n")
                    return self.best_amp

        # ── TRANSIT: topology changing rapidly, HOLD amplitude ──
        elif self._phase == "TRANSIT":
            # Don't ramp — hold at the amplitude where transition started

            if max(dh0, dh1) > self._peak_deriv:
                self._peak_deriv = max(dh0, dh1)

            if now - self._last_printtttt >= 1.0:
                printtttt(f"  [TRANSIT] amp={self.current_amp:.4f}  "
                      f"H0={h0:.0f} dH0={dh0:+.1f}/s  "
                      f"H1={h1:.0f} dH1={dh1:+.1f}/s  "
                      f"std={h0_std:.1f}/{h1_std:.1f}")
                self._last_printtttt = now

            # Transition ending: both derivatives dropping, topology stabilizing
            # (H1 stability thresholds scale with its measured noise)
            if dh0 < 1.0 and dh1 < max(1.0, self._h1_onset * 0.5) \
                    and h0_std < 3.0 and h1_std < max(3.0, 1.5 * self._h1_noise):
                self._phase = "SETTLING"
                self._settle_start = now
                printtttt(f"  >>> TOPOLOGY STABILIZING at "
                      f"amp={self.current_amp:.4f}  "
                      f"H0={h0:.0f} H1={h1:.0f} <<<")

            # Safety: if we've been in transit too long, something's wrong
            elif self._transit_start is not None and now - self._transit_start > 30.0:
                self._phase = "RAMP"
                printtttt(f"  >>> TRANSIT TIMEOUT — resuming ramp <<<")

        # ── SETTLING: topology stable at new level — confirm and lock in ──
        elif self._phase == "SETTLING":
            # Stop ramping — hold amplitude
            if now - self._last_printtttt >= 1.0:
                elapsed = now - self._settle_start
                printtttt(f"  [SETTLING] {elapsed:.1f}/"
                      f"{self.SETTLE_SECS:.1f}s  "
                      f"amp={self.current_amp:.4f}  "
                      f"H0={h0:.0f} H1={h1:.0f}  "
                      f"dH0={dh0:+.1f}/s dH1={dh1:+.1f}/s  "
                      f"std={h0_std:.1f}/{h1_std:.1f}")
                self._last_printtttt = now

            if h0_std > 5.0 or h1_std > max(5.0, 2.5 * self._h1_noise) \
                    or dh0 > 2.0 or dh1 > self._h1_onset:
                # Topology destabilized — back to transit
                printtttt(f"  >>> DESTABILIZED — back to transit <<<")
                self._phase = "TRANSIT"
                self._settle_start = None
            elif h1 < (self._baseline_h1 or 0) + self._h1_min_rise / 2 and \
                    h0 < (self._baseline_h0 or 0) + 5:
                # Both channels back at baseline — no pattern here. The
                # trigger was noise (or the snapback killed the pattern);
                # resume ramping from where the trigger fired instead of
                # locking at silence.
                self._phase = "RAMP"
                self._settle_start = None
                self.current_amp = min(self._detect_amp or self.current_amp,
                                       self.amp_max)
                printtttt(f"  >>> FALSE ALARM — no pattern above baseline, "
                      f"resuming ramp from amp={self.current_amp:.4f} <<<")
            elif self.current_amp < self.amp_lock_min:
                # Pattern IS present and stable, but at too low an amplitude to
                # be the resonant standing wave (faint onset ring). Keep
                # climbing toward the developed pattern instead of locking here.
                self._phase = "RAMP"
                self._settle_start = None
                self.current_amp = max(self._detect_amp or self.current_amp,
                                       self.amp_lock_min * 0.7)
                if now - self._last_printtttt >= 1.0:
                    printtttt(f"  >>> Onset at amp={self.current_amp:.4f} below lock "
                          f"floor {self.amp_lock_min:.3f} — ramping to developed "
                          f"pattern <<<")
                    self._last_printtttt = now
            elif now - self._settle_start >= self.SETTLE_SECS:
                # Stable for long enough AND above the lock floor — lock in
                self.found = True
                self.best_amp = self.current_amp
                self.best_score = score
                printtttt(f"\n  === RESONANCE FOUND: {self.best_amp:.4f} "
                      f"(H0={h0:.0f} H1={h1:.0f}  score={score:.4f}) ===\n")
                return self.best_amp

        return self.current_amp

# ──────────────────────────────────────────────────────────────────────────────
#  Renderers
# ──────────────────────────────────────────────────────────────────────────────

def render_stability_chart(results, current_amp, current_score, best_amp,
                           best_score, found, w, h, dpi=90, not_found=False):
    """Amplitude vs stability score chart."""
    BG = "#12121E"
    fig = plt.figure(figsize=(w/dpi, h/dpi), dpi=dpi, facecolor=BG)
    ax = fig.add_subplot(111, facecolor="#1A1A2E")
    fig.subplots_adjust(left=0.14, right=0.95, top=0.88, bottom=0.15)

    if results:
        amps = [r[0] for r in results]
        scores = [r[1] for r in results]
        n = len(amps)
        # The path fades into the past (old = dim, recent = bright), the
        # last few answers are drawn as a warm trail and the newest as a
        # big red dot, so what is happening NOW reads over the history.
        for i in range(1, n):
            age = (n - 1 - i) / max(n - 1, 1)
            ax.plot(amps[i - 1:i + 1], scores[i - 1:i + 1], "-",
                    color="#4C9BE8", lw=1.0, alpha=max(0.06, 0.55 * (1.0 - age)))
        ax.scatter(amps[:-6] if n > 6 else [], scores[:-6] if n > 6 else [],
                   s=10, color="#4C9BE8", alpha=0.35, zorder=3)
        tail = list(range(max(0, n - 6), n - 1))
        if tail:
            ax.scatter([amps[i] for i in tail], [scores[i] for i in tail],
                       s=[14 + 6 * j for j in range(len(tail))],
                       color="#F0B84A", alpha=0.9, zorder=4, label="last answers")
        ax.scatter([amps[-1]], [scores[-1]], s=70, color="#E84C4C", zorder=5,
                   edgecolors="white", linewidths=0.8, label="now")
        if best_amp is not None:
            ax.axvline(best_amp, color="#50C878", ls="--", lw=1, alpha=0.8,
                       label=f"Best: {best_amp:.3f}")
        if not found:
            ax.axvline(current_amp, color="#E84C4C", ls=":", lw=1, alpha=0.8,
                       label=f"Current: {current_amp:.3f}")

    title = "NOT FOUND — increase amp range" if not_found else \
            ("RESONANCE FOUND" if found else
             "No confirmed best" if best_amp is None else "Searching...")
    ax.set_title(f"Amplitude vs Stability  [{title}]",
                 color="#BBBDD0", fontsize=9, pad=4)
    ax.set_xlabel("Amplitude", color="#9999BB", fontsize=8)
    ax.set_ylabel("Stability Score", color="#9999BB", fontsize=8)
    ax.tick_params(colors="#777799", labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor("#333355")
    ax.legend(fontsize=7, framealpha=0.3, labelcolor="white",
              facecolor="#222244", loc="upper left")

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(buf[:, :, :3])
    plt.close(fig)
    return img

def render_live_metrics(scorer, amp, freq, state, w, h):
    """Live topology metrics panel."""
    BG_RGB = (18, 18, 30)
    PANEL_RGB = (26, 26, 46)
    TEXT_RGB = (187, 189, 208)
    DIM_RGB = (119, 119, 153)
    GREEN = (80, 200, 120)
    BLUE = (76, 155, 232)
    RED = (232, 76, 76)

    img = Image.new("RGB", (w, h), BG_RGB)
    draw = ImageDraw.Draw(img)
    M = 6
    draw.rectangle([M, M, w-M, h-M], fill=PANEL_RGB)

    y = M + 8
    LH = 18  # line height

    draw.text((w//2, y), "Live Topology Metrics", fill=TEXT_RGB, anchor="mt")
    y += LH + 4

    draw.text((M+12, y), f"Frequency:  {freq:.1f} Hz", fill=BLUE, anchor="lt")
    y += LH
    draw.text((M+12, y), f"Amplitude:  {amp:.3f}", fill=GREEN, anchor="lt")
    y += LH
    draw.text((M+12, y), f"State:      {state}", fill=TEXT_RGB, anchor="lt")
    y += LH + 8

    draw.line([(M+8, y), (w-M-8, y)], fill=(50, 50, 80), width=1)
    y += 8

    n0 = list(scorer.betti0_history)[-1] if scorer.betti0_history else 0
    n1 = list(scorer.betti1_history)[-1] if scorer.betti1_history else 0
    draw.text((M+12, y), f"H0 (peaks):   {n0}", fill=BLUE, anchor="lt")
    y += LH
    draw.text((M+12, y), f"H1 (rings):   {n1}", fill=RED, anchor="lt")
    y += LH
    draw.text((M+12, y), f"Persistence:  {scorer.mean_persistence:.3f}", fill=TEXT_RGB, anchor="lt")
    y += LH
    draw.text((M+12, y), f"Bottleneck:   {scorer.mean_bottleneck:.4f}", fill=TEXT_RGB, anchor="lt")
    y += LH
    draw.text((M+12, y), f"Betti var:    {scorer.betti_variance:.3f}", fill=TEXT_RGB, anchor="lt")
    y += LH + 8

    draw.line([(M+8, y), (w-M-8, y)], fill=(50, 50, 80), width=1)
    y += 8

    score = scorer.score
    # Color the score by value
    sc = min(score / max(0.5, score + 0.1), 1.0)
    sr = int(232 * (1 - sc) + 80 * sc)
    sg = int(76 * (1 - sc) + 200 * sc)
    sb = int(76 * (1 - sc) + 120 * sc)
    draw.text((M+12, y), f"STABILITY SCORE: {score:.4f}", fill=(sr, sg, sb), anchor="lt")
    y += LH

    # Bottleneck sparkline
    y += 8
    draw.text((M+12, y), "Bottleneck trend:", fill=DIM_RGB, anchor="lt")
    y += LH
    bn_data = list(scorer.bottleneck_history)
    if len(bn_data) > 2:
        bn_max = max(max(bn_data), 0.001)
        spark_left = M + 12
        spark_right = w - M - 12
        spark_w = spark_right - spark_left
        spark_h = 30
        prev = None
        for i, val in enumerate(bn_data):
            px = spark_left + int(i / max(len(bn_data)-1, 1) * spark_w)
            py = y + spark_h - int(val / bn_max * spark_h)
            if prev:
                draw.line([prev, (px, py)], fill=GREEN, width=1)
            prev = (px, py)

    return img

def render_barcodes(stats, w, h):
    """Persistence barcodes panel -- H0 blue, H1 red."""
    BG_RGB    = (18,  18,  30)
    PANEL_RGB = (26,  26,  46)
    H0_RGB    = (76,  155, 232)
    H1_RGB    = (232, 76,  76)
    TEXT_RGB  = (187, 189, 208)
    DIM_RGB   = (119, 119, 153)

    img  = Image.new("RGB", (w, h), BG_RGB)
    draw = ImageDraw.Draw(img)
    M    = 6
    draw.rectangle([M, M, w-M, h-M], fill=PANEL_RGB)

    TITLE_H = 22; FOOT_H = 18
    LEFT = 28; RIGHT = w - M - 4
    TOP = M + TITLE_H; BOT = h - M - FOOT_H
    plot_w = RIGHT - LEFT; plot_h = BOT - TOP

    draw.text((w//2, M+4), "Persistence Barcodes", fill=TEXT_RGB, anchor="mt")
    draw.text((w//2, h-M-14), "Filtration value", fill=DIM_RGB, anchor="mt")

    for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xp = LEFT + int(v * plot_w)
        draw.line([(xp, BOT), (xp, BOT+3)], fill=DIM_RGB, width=1)
        draw.text((xp, BOT+4), f"{v:.2f}", fill=DIM_RGB, anchor="mt")

    h0 = stats.get("h0", np.empty((0, 5)))
    h1 = stats.get("h1", np.empty((0, 5)))
    n0, n1 = stats.get("n0", 0), stats.get("n1", 0)

    # Build sorted bar lists: (birth, death, alpha)
    def _bars(pairs, rgb):
        if len(pairs) == 0:
            return []
        lt = pairs[:, 2] - pairs[:, 1]
        mx = max(float(lt.max()), 1e-9)
        items = [(float(pairs[i, 1]), float(pairs[i, 2]),
                  0.35 + 0.65 * lt[i] / mx) for i in range(len(pairs))]
        items.sort(key=lambda x: -(x[1] - x[0]))
        return [(b, d, a, rgb) for b, d, a in items]

    all_bars = _bars(h0, H0_RGB) + _bars(h1, H1_RGB)
    n_total = max(len(all_bars), 1)
    bar_h = max(3, min(14, plot_h // n_total - 2))
    gap = max(1, (plot_h - n_total * bar_h) // (n_total + 1))

    y = TOP + gap
    h0_label_y = None; h1_label_y = None

    for birth, death, alpha, col in all_bars:
        x0 = LEFT + int(np.clip(birth, 0, 1) * plot_w)
        x1 = LEFT + int(np.clip(death, 0, 1) * plot_w)
        x1 = max(x1, x0 + 2)
        a = float(np.clip(alpha, 0, 1))
        rc = int(PANEL_RGB[0] + (col[0] - PANEL_RGB[0]) * a)
        gc = int(PANEL_RGB[1] + (col[1] - PANEL_RGB[1]) * a)
        bc = int(PANEL_RGB[2] + (col[2] - PANEL_RGB[2]) * a)
        draw.rectangle([x0, y, x1, y + bar_h], fill=(rc, gc, bc))
        if col == H0_RGB and h0_label_y is None: h0_label_y = y + bar_h // 2
        if col == H1_RGB and h1_label_y is None: h1_label_y = y + bar_h // 2
        y += bar_h + gap

    if h0_label_y: draw.text((M+2, h0_label_y), "H0", fill=H0_RGB, anchor="lm")
    if h1_label_y: draw.text((M+2, h1_label_y), "H1", fill=H1_RGB, anchor="lm")

    # Legend
    lx = RIGHT - 4
    draw.rectangle([lx-60, TOP+2, lx, TOP+14], fill=(34, 34, 60))
    draw.rectangle([lx-58, TOP+4, lx-44, TOP+12], fill=H0_RGB)
    draw.text((lx-42, TOP+8), f"H0 n={n0}", fill=TEXT_RGB, anchor="lm")
    draw.rectangle([lx-60, TOP+16, lx, TOP+28], fill=(34, 34, 60))
    draw.rectangle([lx-58, TOP+18, lx-44, TOP+26], fill=H1_RGB)
    draw.text((lx-42, TOP+22), f"H1 n={n1}", fill=TEXT_RGB, anchor="lm")

    return img

# ─── Smoothed barcode — port of index.html's easeBarTracks + drawBarcode ───
# Bars are matched frame-to-frame (per dimension, by persistence rank) and
# eased toward new endpoints; appearing/vanishing bars fade instead of
# popping. Ranks are stamped on the top bars (same numbering as index).
BAR_EASE = 0.25

# How many top-ranked featrues get a number. Shared by the barcode panel and the
# numbered nodes on the inferno mask so the two panels use the same labels.
_BAR_LABEL_MAX = 12

class BarcodeSmooth:
    def __init__(self):
        self.min_val = None
        self.max_val = None
        self.tracks = []

    def update(self, pairs):
        """pairs: list of (dim, birth, death). Returns eased tracks."""
        mn = min((p[1] for p in pairs), default=None)
        mx = max((p[2] for p in pairs), default=None)
        if mn is None:
            mn = self.min_val if self.min_val is not None else 0.0
            mx = self.max_val if self.max_val is not None else 1.0
        if self.min_val is None:
            self.min_val, self.max_val = mn, mx
        self.min_val += (mn - self.min_val) * BAR_EASE
        self.max_val += (mx - self.max_val) * BAR_EASE

        nxt = []
        for dim in (0, 1):
            targets = sorted((p for p in pairs if p[0] == dim),
                             key=lambda p: -(p[2] - p[1]))
            prev = sorted((t for t in self.tracks if t["dim"] == dim),
                          key=lambda t: -(t["death"] - t["birth"]))
            n = max(len(targets), len(prev))
            for i in range(n):
                tgt = targets[i] if i < len(targets) else None
                tr = prev[i] if i < len(prev) else None
                if tgt and tr:
                    tr["birth"] += (tgt[1] - tr["birth"]) * BAR_EASE
                    tr["death"] += (tgt[2] - tr["death"]) * BAR_EASE
                    tr["alpha"] += (1 - tr["alpha"]) * BAR_EASE
                    tr["rank"] = i + 1
                    nxt.append(tr)
                elif tgt:
                    nxt.append({"dim": dim, "birth": tgt[1], "death": tgt[2],
                                "alpha": 0.15, "rank": i + 1})
                elif tr["alpha"] > 0.06:
                    tr["alpha"] *= 0.65
                    nxt.append(tr)
        self.tracks = nxt
        return nxt

def render_barcodes_smooth(state, stats, w, h):
    """index.html drawBarcode: eased bars on #0a0a12, blue H0 / purple H1,
    rank numbers left of the top bars.

    The rank numbers are the correspondence to the masked-topology panel: bars
    are ranked by persistence (longest-lived = 1) per dimension, and the nodes
    drawn on the inferno mask are numbered the same way — so bar 3 and node 3
    are the same topological featrue, one shown as a lifetime, one in space."""
    BG = (10, 10, 18)
    H0C = (79, 195, 247)
    H1C = (171, 71, 188)
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img, "RGBA")
    pad = 40

    pairs = []
    for arr in (stats.get("h0"), stats.get("h1")):
        if arr is None or len(arr) == 0:
            continue
        for i in range(len(arr)):
            pairs.append((int(arr[i, 0]), float(arr[i, 1]), float(arr[i, 2])))
    tracks = state.update(pairs)
    if not tracks:
        return img

    mn, mx = state.min_val, state.max_val
    rng_ = (mx - mn) or 1.0
    to_x = lambda v: pad + ((v - mn) / rng_) * (w - 2 * pad)

    srt = sorted(tracks, key=lambda t: -(t["death"] - t["birth"]))
    bar_h = max(2, min(6, (h - 20) // max(len(srt), 1)))
    gap = 1
    f10 = _hg_font(11)
    # Labelled bars get their own (taller) row so the digits stay legible even
    # when there are hundreds of featrues and the rest of the bars are hairlines.
    LABEL_ROW_H = 12

    y = 10
    for t in srt:
        labelled = (t.get("rank") and t["rank"] <= _BAR_LABEL_MAX
                    and t["alpha"] > 0.4)
        row_h = max(bar_h, LABEL_ROW_H) if labelled else bar_h
        if y + row_h > h - 10:
            break
        x1 = to_x(t["birth"])
        x2 = to_x(t["death"])
        pers = abs(t["death"] - t["birth"]) / rng_
        a = (0.3 + pers * 0.7) * t["alpha"]
        col = H0C if t["dim"] == 0 else H1C
        bh = min(bar_h if not labelled else max(bar_h, 6), row_h)
        draw.rectangle([x1, y, max(x2, x1 + 1), y + bh],
                       fill=col + (int(max(0.0, min(1.0, a)) * 255),))
        # Rank label — same numbering as the numbered nodes on the inferno mask
        if labelled:
            txt = str(t["rank"])
            tw = draw.textlength(txt, font=f10)
            draw.text((x1 - 4 - tw, y + bh / 2 - 6), txt, fill=col, font=f10)
        y += row_h + gap

    # Axis + counts
    draw.line([(pad, h - 5), (w - pad, h - 5)], fill=(68, 68, 68))
    draw.text((pad, h - 17), f"{mn:.2f}", fill=(85, 85, 85), font=f10)
    draw.text((w - pad - 26, h - 17), f"{mx:.2f}", fill=(85, 85, 85), font=f10)
    draw.text((w - pad - 90, 2), f"H0 n={stats.get('n0', 0)}", fill=H0C, font=f10)
    draw.text((w - pad - 34, 2), f"H1 n={stats.get('n1', 0)}", fill=H1C, font=f10)
    return img

# ──────────────────────────────────────────────────────────────────────────────
#  Cymatic Hypergraph — Delaunay topology as a live graph + frequency memory
#  (ported from the browser detector's CymaticsHypergraph panel)
# ──────────────────────────────────────────────────────────────────────────────

def read_lock_candidates(path, n=6, amp_floor=0.03, score_floor=0.30,
                         min_spread=1.06, detail=False):
    """Strongest distinct frequencies from a locks.csv, best-scoring first.

    The bit tuner needs somewhere to start, and the honest starting set is the
    frequencies this rig has actually been observed to lock. Rows are binned to
    1 Hz and the best score per bin wins -- the same rule RigProfile.add uses,
    so the two never disagree about what "the lock at 42 Hz" means.

    Candidates are spread apart in frequency on the way out: two modes a
    semitone apart beat against each other in the water, and A/B-ing them
    measures the beat rather than the two patterns.
    """
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    bins = {}
    mixed = 0
    try:
        import csv as _csv
        with open(path) as fh:
            for parts in _csv.reader(fh):
                if not parts or parts[0].lower().startswith(("freq", "timestamp")):
                    continue
                # Two schemas live in these files. record_lock only writes a
                # header when the file is NEW, so a schema change appends
                # 6-column rows under a 3-column header and every reader using
                # DictReader silently drops them. Detect per ROW instead: a
                # leading ISO timestamp means the new format, a leading number
                # means the old one.
                try:
                    float(parts[0])
                    cols = parts            # freq,amp,score
                except ValueError:
                    cols = parts[1:]        # timestamp,freq,amp,score,h1,note
                    mixed += 1
                try:
                    f, a, s = float(cols[0]), float(cols[1]), float(cols[2])
                except (IndexError, ValueError):
                    continue
                if a < amp_floor or s < score_floor or f <= 0:
                    continue
                b = int(round(f))
                if b not in bins or s > bins[b][2]:
                    bins[b] = (f, a, s)
    except FileNotFoundError:
        return []
    except Exception as e:
        printtttt(f"[!] could not read {path}: {e}")
        return []
    if mixed and len(bins) > mixed:
        printtttt(f"[!] {os.path.basename(path)} mixes two schemas "
              f"({mixed} timestamped rows under a bare 'freq,amp,score' "
              f"header). Read anyway, but note the scores in the two eras were "
              f"normalised differently and are not directly comparable.")
    picked = []
    for f, a, _s in sorted(bins.values(), key=lambda r: -r[2]):
        if all(max(f, g[0]) / min(f, g[0]) >= min_spread for g in picked):
            picked.append((f, a))
        if len(picked) >= n:
            break
    picked.sort()
    # Chords need the amplitude each mode was calibrated at; the bit tuner only
    # needs the frequency, because it relocks amplitude at every stop.
    return picked if detail else [f for f, _a in picked]

class HypergraphMemory:
    """Per-frequency accumulation of hypergraph observations.

    Every TDA frame is binned by frequency (1 Hz) and its stability score,
    hyperedge count, and holes are folded in.  Resonance locks from the
    controller are recorded as anchors.  ranking() yields the freq -> best-amp
    map the browser detector shows in its hypergraph panel.
    """

    def __init__(self, lock_file="locks.csv"):
        self.freqs = {}   # freq_bin -> {count, best_score, best_amp, sum_he, holes}
        self.locks = []   # [(freq, amp, score)] — controller lock-ins
        # Absolute path next to the script: a double-click launch has an
        # unpredictable working directory, so a bare filename can vanish.
        if not os.path.isabs(lock_file):
            lock_file = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), lock_file)
        self.lock_file = lock_file  # every lock is appended here as it happens

    def observe(self, freq, amp, score, del_stats, n1):
        fb = int(round(freq))
        e = self.freqs.setdefault(fb, {"count": 0, "best_score": 0.0,
                                       "best_amp": 0.0, "sum_he": 0, "holes": 0})
        e["count"] += 1
        e["sum_he"] += del_stats.get("n_triangles", 0)
        e["holes"] = max(e["holes"], n1)
        if score > e["best_score"]:
            e["best_score"] = score
            e["best_amp"] = amp

    def record_lock(self, freq, amp, score, h1=0, extra=""):
        self.locks.append((freq, amp, score))
        printtttt(f"  [HYPERGRAPH] lock recorded: {freq:.1f}Hz @ amp={amp:.3f} "
              f"(score={score:.4f}) — {len(self.locks)} total")
        # APPEND TO DISK IMMEDIATELY. A sweep is ~40 minutes of work and it
        # used to live only in memory — closing the window threw it away.
        try:
            import datetime
            new = not os.path.exists(self.lock_file)
            with open(self.lock_file, "a") as fh:
                if new:
                    fh.write("timestamp,freq,amp,score,h1,note\n")
                fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')},"
                         f"{freq:.2f},{amp:.4f},{score:.4f},{h1:.0f},{extra}\n")
        except Exception as e:
            printtttt(f"  [!] could not append to {self.lock_file}: {e}")

    def locked_amp(self, freq):
        """Most recent lock at (or nearest to) this frequency, else None."""
        if not self.locks:
            return None
        best = min(self.locks, key=lambda l: abs(l[0] - freq))
        return best if abs(best[0] - freq) <= 2.0 else None

    def ranking(self, n=10):
        rows = sorted(self.freqs.items(), key=lambda kv: -kv[1]["best_score"])
        return rows[:n]

_HG_FONT_CACHE = {}
# Monospace faces to try in order: Windows Consolas first (original rig), then
# common macOS/Linux ones, so the panel text renders at the right size on any
# platform instead of collapsing to PIL's tiny default bitmap font.
_HG_FONT_CANDIDATES = [
    "consola.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/SFNSMono.ttf",
    "Menlo.ttc", "Monaco.ttf",
    "DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]

def _hg_font(sz=12):
    if sz in _HG_FONT_CACHE:
        return _HG_FONT_CACHE[sz]
    font = None
    for name in _HG_FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(name, sz)
            break
        except Exception:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(sz)   # Pillow >= 10.1 accepts a size
        except TypeError:
            font = ImageFont.load_default()
    _HG_FONT_CACHE[sz] = font
    return font

def _lerp(c0, c1, t):
    return tuple(int(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))

# ─── Cymatic Geometry Viewer — faithful port of index.html's geoCanvas ───
# Same temporal tracker (matchAndSmooth), Delaunay -> Voronoi dual, translucent
# hyperedge fills, and colors/draw order as the browser panel. This is what
# makes the graph flow instead of jittering: nodes are matched frame-to-frame
# and EMA-eased toward their new positions, unmatched nodes fade out.

import colorsys

try:
    from scipy.spatial import Delaunay as _SciDelaunay
    HAVE_SCIPY_DELAUNAY = True
except ImportError:
    HAVE_SCIPY_DELAUNAY = False
    printtttt("[!] scipy.spatial.Delaunay not available — geoCanvas panel disabled")

# CubicalRipser — index.html's actual topology engine (via server.py).
# Raw unsmoothed 96x96 PH in ~4ms gives the dense, fast-flowing graph the
# browser panel shows. The DETECTOR still uses the smoothed GUDHI pipeline;
# this feeds only the geoCanvas visual layer.
try:
    import cripser
    HAVE_CRIPSER = True
except ImportError:
    HAVE_CRIPSER = False
    printttt("[!] cripser not installed — geoCanvas falls back to sparse GUDHI featrues")

GEO_RES = 96                 # same captrue resolution as index.html
GEO_MIN_PERS_RAW = 2.5 / 255.0  # server.py's min_persistence noise floor

# Constants copied from index.html
GEO_SMOOTH_FACTOR = 0.3      # EMA alpha: lower = smoother
GEO_MATCH_RADIUS = 0.12      # normalized coord match radius
GEO_FADE_LIFE = 8            # frames before unmatched node fades out
GEO_PERS_NORM = 150.0 / 255.0  # index: normP = min(pers/150, 1) on 0-255 scale
GEO_MIN_PERS_H0 = 3.0 / 255.0  # MIN_PERS_DISPLAY, rescaled to GUDHI's 0-1
GEO_MIN_PERS_H1 = 5.0 / 255.0

def parse_geo_nodes(pers, mcx, mcy, mr):
    """index.html updatePointCloud: split pairs into raw normalized H0/H1.

    Coordinates are normalized to the MASK CIRCLE's bounding square (not the
    full frame) so the dish fills the square geoCanvas exactly like index,
    where the captrue itself is a centered square around the dish.
    """
    raw_h0, raw_h1 = [], []
    d = max(2.0 * mr, 1.0)
    x0 = mcx - mr
    y0 = mcy - mr

    def _norm(col, row):
        return (float(col) - x0) / d, (float(row) - y0) / d

    for row in pers:
        lt = float(row[2] - row[1])
        norm_p = min(lt / GEO_PERS_NORM, 1.0)
        nx, ny = _norm(row[4], row[3])   # col = x, row = y
        # Drop featrues outside the dish (mask fill can create rim artifacts)
        if not (-0.05 <= nx <= 1.05 and -0.05 <= ny <= 1.05):
            continue
        if int(row[0]) == 0:
            raw_h0.append({"nx": nx, "ny": ny, "persistence": lt, "normP": norm_p})
        else:
            if len(row) > 6:
                dnx, dny = _norm(row[6], row[5])
            else:
                dnx, dny = nx, ny
            raw_h1.append({"nx": nx, "ny": ny, "dnx": dnx, "dny": dny,
                           "persistence": lt, "normP": norm_p})
    return raw_h0, raw_h1

def compute_visual_ph(gray_full, gcx, gcy, gr):
    """index.html's frame pipeline: crop the dish square, resize to 96x96,
    circle-mask with inside-mean fill, invert (dark nodal lines -> high),
    CubicalRipser maxdim=1, noise-floor filter. Returns rows in
    [dim, b, d, row, col, drow, dcol] at GEO_RES scale, or None."""
    if not HAVE_CRIPSER:
        return None
    H, W = gray_full.shape[:2]
    x0 = int(max(gcx - gr, 0)); x1 = int(min(gcx + gr, W))
    y0 = int(max(gcy - gr, 0)); y1 = int(min(gcy + gr, H))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    crop = gray_full[y0:y1, x0:x1]
    g = cv2.resize(crop, (GEO_RES, GEO_RES),
                   interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
    c = GEO_RES / 2.0
    m = make_mask(GEO_RES, GEO_RES, int(c), int(c), int(c))
    fill = float(g[m].mean()) if m.any() else 0.5
    g[~m] = fill
    ph = cripser.computePH(1.0 - g, maxdim=1)
    rows = []
    for r in ph:
        b = float(r[1]); d = float(r[2])
        if d > 1e300:
            d = b + GEO_PERS_NORM      # essential class -> normP 1, like index
        if d - b < GEO_MIN_PERS_RAW:
            continue
        rows.append([int(r[0]), b, d,
                     float(r[3]), float(r[4]), float(r[6]), float(r[7])])
    return rows

def dish_crop(gray_full, gcx, gcy, gr, res=GEO_RES):
    """The dish square exactly as the visual pass sees it: crop, resize,
    circle-mask with inside-mean fill. Returns uint8 res x res, or None.

    Shares compute_visual_ph's convention on purpose — a recorded frame must
    be the same pixels the topology was computed from, or a model trained on
    the recording is learning a different image than the finder scored."""
    H, W = gray_full.shape[:2]
    x0 = int(max(gcx - gr, 0)); x1 = int(min(gcx + gr, W))
    y0 = int(max(gcy - gr, 0)); y1 = int(min(gcy + gr, H))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    g = cv2.resize(gray_full[y0:y1, x0:x1], (res, res),
                   interpolation=cv2.INTER_AREA)
    c = res / 2.0
    m = make_mask(res, res, int(c), int(c), int(c))
    if m.any():
        g = g.copy()
        g[~m] = int(g[m].mean())
    return g

class FrameRecorder:
    """Append-only dump of the dish crop plus the finder's own per-frame
    numbers. Every ordinary run becomes a dataset.

    Nothing here needs labelling. The amplitude ramp already sweeps the dish
    from flat, through the standing wave, into chaos on every single search —
    so the recording contains all three regimes, ordered along a known axis,
    with the amplitude that produced each frame written next to it.

    Layout, in the output directory:
      frames.u8   raw uint8, res*res bytes per frame, no header (memmap it)
      frames.csv  one row per frame, same order

    Raw rather than a video file because compression smooths exactly the
    fine textrue that separates a formed pattern from a churning one.
    At 96x96/30fps this is ~9 KB per frame, ~1 GB per hour."""

    def __init__(self, outdir, res=GEO_RES):
        os.makedirs(outdir, exist_ok=True)
        self.dir = outdir
        self.res = int(res)
        self.raw = open(os.path.join(outdir, "frames.u8"), "ab")
        csv_path = os.path.join(outdir, "frames.csv")
        fresh = (not os.path.exists(csv_path)
                 or os.path.getsize(csv_path) == 0)
        self.csv = open(csv_path, "a")
        if fresh:
            self.csv.write("idx,t,freq,amp,phase,h1,score,locked\n")
        # Resume an existing dump rather than clobbering it, so several runs
        # accumulate into one dataset.
        self.n = int(os.path.getsize(os.path.join(outdir, "frames.u8"))
                     // (self.res * self.res))

    def write(self, crop, t, freq, amp, phase, h1, score, locked):
        if crop is None or crop.shape != (self.res, self.res):
            return
        self.raw.write(np.ascontiguousarray(crop, dtype=np.uint8).tobytes())
        self.csv.write(f"{self.n},{t:.4f},{freq:.2f},{amp:.5f},{phase},"
                       f"{h1:.0f},{score:.5f},{int(bool(locked))}\n")
        self.n += 1
        if self.n % 300 == 0:          # ~10 s of frames
            self.raw.flush(); self.csv.flush()

    def close(self):
        try:
            self.raw.flush(); self.csv.flush()
            self.raw.close(); self.csv.close()
            printtttt(f"  [record] {self.n} frames -> {self.dir}")
        except Exception:
            pass

_GEO_UID = itertools.count(1)

def match_and_smooth(tracked, incoming, match_radius=GEO_MATCH_RADIUS):
    """Port of index.html matchAndSmooth — EMA position smoothing + fade.
    Each node gets a `uid` for its lifetime, so the topology network can
    tell a cell that stayed from one that died and was reborn.

    Runs on every frame for every cell, so the distances are one array sum per
    cell: as a Python double loop this was half of each frame on a busy pattern
    (30 ms of it), and it held the rig to 6-13 fps."""
    used = set()
    xs = np.fromiter((n["nx"] for n in incoming), dtype=float, count=len(incoming))
    ys = np.fromiter((n["ny"] for n in incoming), dtype=float, count=len(incoming))
    free = np.ones(len(incoming), dtype=bool)
    for t in tracked:
        best_i = -1
        if free.any():
            d = np.sqrt((t["nx"] - xs) ** 2 + (t["ny"] - ys) ** 2)
            d[~free] = np.inf
            i = int(np.argmin(d))          # the first nearest, as the loop chose
            if d[i] < match_radius:
                best_i = i
        if best_i >= 0:
            n = incoming[best_i]
            used.add(best_i)
            free[best_i] = False
            # High persistence = more smoothing (more stable)
            alpha = GEO_SMOOTH_FACTOR * (0.5 + 0.5 * (1 - n["normP"]))
            t["sx"] += alpha * (n["nx"] - t["sx"])
            t["sy"] += alpha * (n["ny"] - t["sy"])
            t["nx"] = n["nx"]; t["ny"] = n["ny"]
            if "dnx" in n:
                t["dsx"] = t.get("dsx", n["dnx"]) + alpha * (n["dnx"] - t.get("dsx", n["dnx"]))
                t["dsy"] = t.get("dsy", n["dny"]) + alpha * (n["dny"] - t.get("dsy", n["dny"]))
            t["persistence"] = n["persistence"]
            t["normP"] = n["normP"]
            t["life"] = GEO_FADE_LIFE
            t["age"] = t.get("age", 0) + 1
        else:
            t["life"] -= 1
    alive = [t for t in tracked if t["life"] > 0]
    for i, n in enumerate(incoming):
        if i in used:
            continue
        t = dict(n)
        t["sx"] = n["nx"]; t["sy"] = n["ny"]
        if "dnx" in n:
            t["dsx"] = n["dnx"]; t["dsy"] = n["dny"]
        t["life"] = GEO_FADE_LIFE
        t["age"] = 0
        t["uid"] = next(_GEO_UID)
        alive.append(t)
    return alive

def geo_delaunay(h0nodes):
    """Delaunay triangulation on smoothed pixel positions (scipy backend,
    same result as index's Bowyer-Watson)."""
    if not HAVE_SCIPY_DELAUNAY or len(h0nodes) < 3:
        return [], set()
    pts = np.array([[n["px"], n["py"]] for n in h0nodes])
    try:
        tri = _SciDelaunay(pts)
    except Exception:
        return [], set()
    tris = [tuple(int(v) for v in s) for s in tri.simplices]
    edges = set()
    for (i, j, k) in tris:
        edges.add((min(i, j), max(i, j)))
        edges.add((min(j, k), max(j, k)))
        edges.add((min(i, k), max(i, k)))
    return tris, edges

def geo_voronoi_edges(h0nodes, tris, S, pad):
    """Port of voronoiFromDelaunay: circumcenters + dual edges, clipped."""
    centers = []
    for (i, j, k) in tris:
        ax, ay = h0nodes[i]["px"], h0nodes[i]["py"]
        bx, by = h0nodes[j]["px"], h0nodes[j]["py"]
        cx, cy = h0nodes[k]["px"], h0nodes[k]["py"]
        D = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(D) < 1e-10:
            centers.append(None)
            continue
        ux = ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / D
        uy = ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / D
        centers.append((ux, uy))
    edge_tri = {}
    for ti, (i, j, k) in enumerate(tris):
        for a, b in ((i, j), (j, k), (i, k)):
            edge_tri.setdefault((min(a, b), max(a, b)), []).append(ti)
    vor = []
    lo, hi = pad - 5, S - pad + 5
    for ts in edge_tri.values():
        if len(ts) == 2:
            c0, c1 = centers[ts[0]], centers[ts[1]]
            if c0 and c1 and lo < c0[0] < hi and lo < c0[1] < hi \
                    and lo < c1[0] < hi and lo < c1[1] < hi:
                vor.append((c0, c1))
    return vor

class GeoFlowState:
    """Port of computeEdgeRatios + matchEdgeRatios — feeds the ratio/topo
    footer readout exactly like index's geoCanvas."""

    def __init__(self):
        self.prev_ratios = None
        self.prev_positions = None
        self.ratio_smooth = 0.0
        self.topo_persist = 0.0

    def update(self, h0nodes, edges):
        lengths = {}
        arr = []
        for (ai, bi) in edges:
            dx = h0nodes[ai]["nx"] - h0nodes[bi]["nx"]
            dy = h0nodes[ai]["ny"] - h0nodes[bi]["ny"]
            L = (dx * dx + dy * dy) ** 0.5
            lengths[(ai, bi)] = L
            arr.append(L)
        arr.sort()
        median = arr[len(arr) // 2] if arr else 1.0
        ratios = {k: (v / median if median > 0 else 1.0) for k, v in lengths.items()}

        if self.prev_ratios is not None and self.prev_positions is not None:
            node_map = {}
            for ci, n in enumerate(h0nodes):
                best_d = 0.15
                best_j = -1
                for pi, p in enumerate(self.prev_positions):
                    d = ((n["nx"] - p[0]) ** 2 + (n["ny"] - p[1]) ** 2) ** 0.5
                    if d < best_d:
                        best_d = d
                        best_j = pi
                if best_j >= 0:
                    node_map[ci] = best_j
            matched = 0
            total_diff = 0.0
            preserved = 0
            for (ai, bi), r in ratios.items():
                pa, pb = node_map.get(ai), node_map.get(bi)
                if pa is None or pb is None:
                    continue
                pk = (min(pa, pb), max(pa, pb))
                if pk in self.prev_ratios:
                    preserved += 1
                    total_diff += abs(r - self.prev_ratios[pk])
                    matched += 1
            avg_diff = total_diff / matched if matched else 1.0
            self.ratio_smooth = max(0.0, 1 - avg_diff * 2)
            total_edges = max(len(ratios), len(self.prev_ratios))
            self.topo_persist = preserved / total_edges if total_edges else 0.0
        self.prev_ratios = ratios
        self.prev_positions = [(n["nx"], n["ny"]) for n in h0nodes]

def _hsla(hdeg, s_pct, l_pct, a):
    r, g, b = colorsys.hls_to_rgb((hdeg % 360) / 360.0, l_pct / 100.0, s_pct / 100.0)
    return (int(r * 255), int(g * 255), int(b * 255), int(max(0.0, min(1.0, a)) * 255))

def render_geo_canvas(tracked_h0, tracked_h1, geo_state, size,
                      geoflow=0, struct_score=0, music=None):
    """Faithful port of index.html's geoCanvas draw pass: translucent
    hyperedge fills, green Voronoi partition lines, cyan Delaunay edges,
    H0 vertices, purple H1 loop ellipses, footer readouts.

    `music`, if given, overlays where the sound is coming from: the pitch
    circle around the dish, the inscribed shape being played, and the vertices
    feeding each note. Shape: {"marks":[{nx,ny,pc,name,root}], "played":set(pc),
    "label":str, "circle":str}."""
    S = size
    pad = 10
    draw_w = S - 2 * pad
    img = Image.new("RGB", (S, S), (6, 6, 14))          # #06060e
    draw = ImageDraw.Draw(img, "RGBA")                   # alpha compositing

    h0nodes = []
    for t in tracked_h0:
        if t["persistence"] < GEO_MIN_PERS_H0:
            continue
        fade = min(t["life"] / GEO_FADE_LIFE, 1.0)
        h0nodes.append({"nx": t["sx"], "ny": t["sy"],
                        "px": pad + t["sx"] * draw_w,
                        "py": pad + t["sy"] * draw_w,
                        "normP": t["normP"], "fade": fade})
    h1nodes = []
    for t in tracked_h1:
        if t["persistence"] < GEO_MIN_PERS_H1:
            continue
        fade = min(t["life"] / GEO_FADE_LIFE, 1.0)
        h1nodes.append({"px": pad + t["sx"] * draw_w,
                        "py": pad + t["sy"] * draw_w,
                        "dpx": pad + t.get("dsx", 0.0) * draw_w,
                        "dpy": pad + t.get("dsy", 0.0) * draw_w,
                        "normP": t["normP"], "fade": fade})

    if 3 <= len(h0nodes) < 600:
        tris, edges = geo_delaunay(h0nodes)
        vor = geo_voronoi_edges(h0nodes, tris, S, pad)
        geo_state.update(h0nodes, edges)

        # Hyperedge fills — each Delaunay triangle, persistence-tinted hsla
        for (i, j, k) in tris:
            a, b, c = h0nodes[i], h0nodes[j], h0nodes[k]
            avg_p = (a["normP"] + b["normP"] + c["normP"]) / 3
            fade = min(a["fade"], b["fade"], c["fade"])
            col = _hsla(200 + avg_p * 80, 40 + avg_p * 40, 12 + avg_p * 10,
                        (0.08 + avg_p * 0.18) * fade)
            draw.polygon([(a["px"], a["py"]), (b["px"], b["py"]),
                          (c["px"], c["py"])], fill=col)

        # Voronoi cell boundaries (hyperedge partition lines)
        flow_a = 0.08 + (geoflow / 100) * 0.15
        vcol = (102, 187, 106, int(flow_a * 255))
        for (c0, c1) in vor:
            draw.line([c0, c1], fill=vcol, width=1)

        # Delaunay edges (hyperedge connections)
        for (ai, bi) in edges:
            a, b = h0nodes[ai], h0nodes[bi]
            avg_p = (a["normP"] + b["normP"]) / 2
            fade = min(a["fade"], b["fade"])
            alpha = (0.15 + avg_p * 0.45) * fade
            draw.line([(a["px"], a["py"]), (b["px"], b["py"])],
                      fill=(79, 195, 247, int(alpha * 255)),
                      width=max(1, round(0.4 + avg_p)))

        # H0 nodes (hypergraph vertices)
        for n in h0nodes:
            r = 1.5 + n["normP"] * 2.5
            alpha = (0.5 + n["normP"] * 0.5) * n["fade"]
            draw.ellipse([n["px"] - r, n["py"] - r, n["px"] + r, n["py"] + r],
                         fill=(79, 195, 247, int(alpha * 255)))
    else:
        for n in h0nodes:
            r = 2 + n["normP"] * 3
            alpha = (0.5 + n["normP"] * 0.5) * n["fade"]
            draw.ellipse([n["px"] - r, n["py"] - r, n["px"] + r, n["py"] + r],
                         fill=(79, 195, 247, int(alpha * 255)))

    # H1 loops — ellipse spanning creator -> destroyer, plus creator dot
    for n in h1nodes:
        mid_x = (n["px"] + n["dpx"]) / 2
        mid_y = (n["py"] + n["dpy"]) / 2
        rx = abs(n["px"] - n["dpx"]) / 2 + 3
        ry = abs(n["py"] - n["dpy"]) / 2 + 3
        a = (0.3 + n["normP"] * 0.6) * n["fade"]
        draw.ellipse([mid_x - rx, mid_y - ry, mid_x + rx, mid_y + ry],
                     outline=(171, 71, 188, int(a * 255)),
                     width=max(1, round(1 + n["normP"] * 1.5)))
    for n in h1nodes:
        r = 2 + n["normP"] * 2
        a = (0.6 + n["normP"] * 0.4) * n["fade"]
        draw.ellipse([n["px"] - r, n["py"] - r, n["px"] + r, n["py"] + r],
                     outline=(171, 71, 188, int(a * 255)), width=2)

    # ── MUSIC overlay — where the notes are coming from ──
    if music and music.get("marks"):
        played = music.get("played", set())
        ordering = music.get("circle", "fifths")
        n2p = lambda nx, ny: (pad + nx * draw_w, pad + ny * draw_w)
        ctr = n2p(0.5, 0.5)
        GOLD = (255, 213, 79)
        NOTE = (80, 200, 255)

        # Highlight the vertices whose dish-angle feeds a sounding note.
        if played:
            for n in h0nodes:
                dx, dy = n["nx"] - 0.5, n["ny"] - 0.5
                i = int(round((np.arctan2(dy, dx) % (2 * np.pi)) /
                              (2 * np.pi) * 12)) % 12
                pc = (i * 7) % 12 if ordering == "fifths" else i
                if pc in played:
                    draw.ellipse([n["px"] - 6, n["py"] - 6,
                                  n["px"] + 6, n["py"] + 6],
                                 outline=NOTE + (150,), width=1)

        # Faint 12-tick pitch ring around the dish.
        for i in range(12):
            a = i / 12.0 * 2 * np.pi
            tx, ty = n2p(0.5 + 0.46 * np.cos(a), 0.5 + 0.46 * np.sin(a))
            draw.ellipse([tx - 1.5, ty - 1.5, tx + 1.5, ty + 1.5],
                         fill=(120, 120, 150, 90))

        marks = music["marks"]
        pts = [n2p(mk["nx"], mk["ny"]) for mk in marks]
        # The inscribed shape: connect the sounding notes + translucent fill.
        if len(pts) >= 2:
            draw.line(pts + [pts[0]], fill=NOTE + (150,), width=2)
            if len(pts) >= 3:
                draw.polygon(pts, fill=NOTE + (34,))
        # Spokes from centre + a labelled dot per note (root in gold).
        f11m = _hg_font(11)
        for mk, (px, py) in zip(marks, pts):
            col = GOLD if mk.get("root") else NOTE
            draw.line([ctr, (px, py)], fill=col + (70,), width=1)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col + (235,))
            draw.text((px + 7, py - 6), mk["name"], fill=col, font=f11m)
        # Caption.
        draw.text((pad + 4, pad + 2),
                  f"♪ {music.get('label', '')}  ·  {ordering}",
                  fill=NOTE, font=_hg_font(12))

    # Footer readouts — same text/colors as index
    f13 = _hg_font(13)
    f11 = _hg_font(11)
    flow_col = (102, 187, 106) if geoflow > 60 else \
               (255, 213, 79) if geoflow > 30 else (239, 83, 80)
    draw.text((pad + 4, S - pad - 34), f"Geo Flow: {geoflow}%",
              fill=flow_col, font=f13)
    draw.text((pad + 4, S - pad - 16),
              f"ratio: {round(geo_state.ratio_smooth * 100)}%  "
              f"topo: {round(geo_state.topo_persist * 100)}%  "
              f"struct: {struct_score}%",
              fill=(136, 136, 136), font=f11)
    return img

# ──────────────────────────────────────────────────────────────────────────────
#  Hypergraph MIDI voicer — turns the live topology into notes
# ──────────────────────────────────────────────────────────────────────────────
#
# The geoCanvas already tracks each H0 peak (hypergraph vertex) and each H1 loop
# (hole) frame-to-frame: a node is *born* when the pattern first grows it, eased
# while it lives, and *faded* out when it vanishes. That lifecycle is exactly a
# MIDI note. Each new node → note-on (pitch from where it sits in the dish,
# velocity from persistence); when its tracker dies → note-off. The result is a
# sustained, evolving chord that IS the standing wave's topology — the crystal
# lattice you see in the panel, voiced.
#
# Output goes to a *virtual* MIDI port, so any synth/DAW can play it:
#   macOS   — appears to GarageBand/Logic/Ableton automatically; or route it to
#             a soft-synth like SimpleSynth / fluidsynth to hear it standalone.
#   Windows — install loopMIDI, then --midi-port "loopMIDI Port".
#   Linux   — appears as an ALSA seq port; connect it in qjackctl/aconnect.
#
# It can also play on the built-in EarSynth, alongside MIDI or instead of it.

class EarSynth:
    """The built-in instrument, with the exact frequency of every note.

    Its normal home is the water: `open("Water")` hands it to the SineDriver,
    which mixes it into the drive's own callback, because the music shaping the
    dish is what this rig is for. It can also play on a separate output, to
    monitor without touching the dish. Two streams on the drive's output would
    not share a limiter and were measured overshooting full scale (peak 1.13),
    so naming that output means the mixer too.
    """

    WATER = "Water"

    HARMONICS = ((1, 0.70), (2, 0.20), (3, 0.10))   # a soft organ; weights sum to 1
    ATTACK_S = 0.012     # quick enough to read as a note, slow enough not to click
    RELEASE_S = 0.35
    PANIC_S = 0.03       # Panic and voice stealing: fast, but still a fade
    MAX_VOICES = 24
    TUNED_MAX = 3.0      # how far past the carrier the dial may take a note
    VIRTUAL_NAMES = ("multi-output", "aggregate", "loopback", "blackhole", "soundflower")

    class _Voice:
        __slots__ = ("key", "hz", "phase", "level", "target", "rate", "gain")

    def __init__(self, driver=None, volume=0.5, samplerate=44100, blocksize=4096):
        self.driver = driver                # the SineDriver: the coil's output
        self.into_water = False             # mixing into it, not its own stream
        # The music's amplitude by hand, in the carrier's own units: one note
        # at full velocity peaks here, and a chord shares it.
        self.volume = float(volume)
        # Each note's own amplitude in the water, as the dial measured it on this
        # carrier: {Hz rounded to the dial's 0.1: amp}. None = by hand, every note
        # at `volume`. A note with no entry stays out of the water.
        self.levels = None
        self.samplerate = int(samplerate)
        self.blocksize = int(blocksize)
        self.device_name = None
        self.glitches = 0
        self._last_glitch_msg = 0.0
        self._voices = []
        self._lock = threading.Lock()
        self._stream = None

    @staticmethod
    def note_hz(note_float):
        return 440.0 * 2.0 ** ((float(note_float) - 69.0) / 12.0)

    def _rate(self, level, seconds):
        return max(level, 1e-3) / (seconds * self.samplerate)

    def voice_on(self, key, note_float, velocity):
        v = self._Voice()
        v.key, v.hz, v.phase, v.level = key, self.note_hz(note_float), 0.0, 0.0
        v.gain = 0.0
        v.target = (float(np.clip(velocity, 1, 127)) / 127.0) ** 1.5
        v.rate = self._rate(v.target, self.ATTACK_S)
        with self._lock:
            for o in self._voices:          # a key sounds one note at a time
                if o.key == key and o.target > 0:
                    o.target, o.rate = 0.0, self._rate(o.level, self.RELEASE_S)
            held = [o for o in self._voices if o.target > 0]
            for o in held[:max(0, len(held) + 1 - self.MAX_VOICES)]:
                o.target, o.rate = 0.0, self._rate(o.level, self.PANIC_S)
            self._voices.append(v)

    def voice_off(self, key):
        with self._lock:
            for o in self._voices:
                if o.key == key and o.target > 0:
                    o.target, o.rate = 0.0, self._rate(o.level, self.RELEASE_S)

    def all_off(self):
        with self._lock:
            for o in self._voices:
                o.target, o.rate = 0.0, self._rate(o.level, self.PANIC_S)

    @property
    def sounding(self):
        """What is actually being rendered right now: [(key, hz, level)]."""
        with self._lock:
            return [(o.key, o.hz, o.level) for o in self._voices if o.level > 1e-5]

    def next_untuned(self):
        """The loudest note sounding that has no level for this carrier: Hz, or
        None. The dial works through them one at a time, as the music asks."""
        with self._lock:
            held = sorted((o for o in self._voices if o.target > 0),
                          key=lambda o: -o.target)
            known = self.levels or {}
            return next((o.hz for o in held if round(o.hz, 1) not in known), None)

    @property
    def tuned_sounding(self):
        with self._lock:
            known = self.levels or {}
            return sum(1 for o in self._voices
                       if o.target > 0 and round(o.hz, 1) in known)

    @property
    def water_limit(self):
        """By hand, `volume` is the music's own ceiling; tuned, the room is."""
        return self.volume if self.levels is None else 1.0

    def _advance(self, frames, harmonics=HARMONICS):
        """Move every voice on by a block: yields (voice, wave, envelope). Takes
        the lock twice, as in SineDriver: the main thread is busy, and blocking
        here is an underrun."""
        with self._lock:
            voices = [(o, o.target, o.rate) for o in self._voices]
        n = np.arange(1, frames + 1)
        sr = self.samplerate
        for o, target, rate in voices:
            ph = o.phase + (2.0 * np.pi * o.hz / sr) * n
            wave = sum(w * np.sin(k * ph) for k, w in harmonics
                       if k * o.hz < 0.45 * sr)
            env = (np.minimum(o.level + rate * n, target) if target >= o.level
                   else np.maximum(o.level - rate * n, target))
            yield o, wave, env
            o.phase = float(ph[-1] % (2.0 * np.pi))
            o.level = float(env[-1])
        if voices:
            with self._lock:
                self._voices = [o for o in self._voices
                                if o.level > 1e-5 or o.target > 0]

    def render_water(self, frames):
        """The block for the coil, each note at its own amplitude, and a bound on
        its peak per sample so the driver can fit it under the ceiling. Notes
        share by sqrt(n): independent motions add in quadratrue (see the dial's
        amount), so n notes each tuned to an amount make about that amount
        together, not n times it. Pure sines: that is what the dial measured a
        level with, and harmonics would drive other modes it never saw."""
        with self._lock:
            levels = self.levels
            count = sum(1 for o in self._voices if o.target > 0 and (
                levels is None or round(o.hz, 1) in levels))
            volume = self.volume
        share = 1.0 / np.sqrt(max(count, 1))
        ramp = np.linspace(0.0, 1.0, frames, endpoint=True)
        tone, bound = np.zeros(frames), np.zeros(frames)
        for o, wave, env in self._advance(frames, harmonics=((1, 1.0),)):
            own = volume if levels is None else levels.get(round(o.hz, 1), 0.0)
            gain = o.gain + (own * share - o.gain) * ramp   # a new count must not step
            o.gain = float(gain[-1])
            tone += env * gain * wave
            bound += env * gain
        return tone, bound

    def render(self, frames, volume=None):
        """The next `frames` samples for ears, never past `volume` (default the
        synth's own): past one voice's worth, voices share it, with no distortion."""
        volume = self.volume if volume is None else volume
        mix = np.zeros(frames)
        total = np.zeros(frames)
        for o, wave, env in self._advance(frames):
            mix += env * wave
            total += env
        return volume * mix / np.maximum(total, 1.0)

    def _callback(self, outdata, frames, time_info, status):
        if status:
            # A missed deadline is heard as broken-up sound, so say so.
            self.glitches += 1
            now = time.time()
            if now - self._last_glitch_msg > 5.0:
                self._last_glitch_msg = now
                printtttt(f"[EarSynth] audio underrun ({self.glitches} total) -- {status}.")
        outdata[:] = self.render(frames).astype(np.float32)[:, None]

    @staticmethod
    def outputs():
        """Every output device: [(index, name, samplerate, channels)]."""
        if not HAVE_AUDIO:
            return []
        try:
            return [(i, d["name"], int(d["default_samplerate"]),
                     int(d["max_output_channels"]))
                    for i, d in enumerate(sd.query_devices())
                    if d["max_output_channels"] > 0]
        except Exception:
            return []

    def _drive(self):
        try:
            return self.driver.output_index()
        except Exception:
            return None

    def choices(self):
        """Separate outputs it could monitor on: all but the coil's."""
        drive = self._drive()
        return [name for i, name, _sr, _ch in self.outputs() if i != drive]

    def drive_name(self):
        """The name of the output the coil is on, if that can be told."""
        drive = self._drive()
        return next((name for i, name, _sr, _ch in self.outputs() if i == drive), None)

    def water_label(self):
        """Show the physical destination of the shared carrier/music mixer."""
        return f"{self.drive_name() or 'Drive output'} (carrier + music)"

    @property
    def virtual_output(self):
        """On a software device? Those can pass the music on to any real output,
        the coil's included, and that cannot be seen from here."""
        name = (self.device_name or "").lower()
        return any(w in name for w in self.VIRTUAL_NAMES)

    def set_water(self, on):
        """Let the music through to the coil, or fade it. Voices keep rendering
        either way, so they stay in step and released ones get dropped."""
        if self.driver is not None:
            self.driver.music_on = bool(on)

    def _open_water(self):
        if self.driver is None:
            return "no drive to mix into"
        self.stop()
        self.samplerate = int(self.driver.samplerate)
        self.driver.music = self
        self.into_water = True
        self.device_name = self.WATER
        printtttt(f"[EarSynth] Mixing into the water's drive at amp {self.volume:.2f}.")
        return None

    def open(self, device):
        """Play on `device`: "Water", or a name fragment. Returns None, or why not."""
        if not device or device == self.WATER or device == self.water_label():
            return None if self.into_water else self._open_water()
        want = str(device).lower()
        match = next((o for o in self.outputs() if want in o[1].lower()), None)
        if match is None:
            return f"no output device matching {device!r}"
        drive = self._drive()
        index, name, rate, channels = match
        if index == drive:
            return None if self.into_water else self._open_water()
        if drive is None:
            return "cannot tell which output drives the coil, so it will not risk one"
        if self._stream is not None and name == self.device_name:
            return None
        self.stop()
        self.samplerate = rate
        try:
            self._stream = sd.OutputStream(
                samplerate=rate, channels=min(2, channels), dtype="float32",
                callback=self._callback, blocksize=self.blocksize, device=index,
                latency="high")
            self._stream.start()
        except Exception as e:
            self._stream = None
            return f"could not open '{name}' ({e})"
        self.device_name = name
        printtttt(f"[EarSynth] Playing on '{name}' @ {rate} Hz, not into the water.")
        if self.virtual_output:
            printtttt(f"[EarSynth] WARNING: '{name}' is a software device. If it includes "
                  f"'{self.drive_name()}', the music also reaches the water, unmixed.")
        return None

    def stop(self):
        """Leave whichever output it is on."""
        if self.into_water:
            self.into_water = False
            self.set_water(False)
            self.driver.music = None
        stream, self._stream = self._stream, None
        self.device_name = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

class HypergraphVoicer:
    """Maps the tracked hypergraph nodes to sustained MIDI notes.

    H0 peaks are the melodic/chordal layer; H1 loops a lower drone layer. Each
    node carries its own note for its whole lifetime, so the chord morphs as the
    topology does instead of retriggering every frame.
    """

    SCALES = {
        "minor_pentatonic": [0, 3, 5, 7, 10],
        "major_pentatonic": [0, 2, 4, 7, 9],
        "major":            [0, 2, 4, 5, 7, 9, 11],
        "minor":            [0, 2, 3, 5, 7, 8, 10],
        "dorian":           [0, 2, 3, 5, 7, 9, 10],
        "lydian":           [0, 2, 4, 6, 7, 9, 11],
        "whole_tone":       [0, 2, 4, 6, 8, 10],
        "chromatic":        list(range(12)),
    }

    def __init__(self, enabled=True, port_name="cymAGIc Hypergraph",
                 scale="minor_pentatonic", root=48, octaves=3,
                 channel=0, max_voices=10, min_age=2, births_per_frame=3):
        self.enabled = bool(enabled) and HAVE_MIDI
        self.scale = self.SCALES.get(scale, self.SCALES["minor_pentatonic"])
        self.root = int(root)                 # H0 layer base note (MIDI)
        self.h1_root = int(root) - 17          # H1 drone sits well below
        self.octaves = max(1, int(octaves))
        self.channel = int(channel) & 0x0F        # H0 layer
        self.h1_channel = (int(channel) + 1) & 0x0F  # H1 layer
        self.max_voices = int(max_voices)         # cap per layer
        self.min_age = int(min_age)               # frames a node must survive
        self.births_per_frame = int(births_per_frame)
        self.out = None
        self.port_name = port_name    # what we actually ended up connected to
        self._active = {}         # midi_id -> (note, channel)
        self._next_id = 1

        # ── MPE + just intonation ──
        # When `just` is on, every voice gets its OWN member channel (2…16) with
        # its own pitch bend, so a chord's exact just-intonation ratios sound
        # AND a synth in MPE mode (one voice per channel) plays the full chord
        # instead of collapsing it to one note. Master channel 1 (index 0) is
        # left free. bend_range must match the synth (Animoog Z default = 48).
        self.just = False
        self.bend_range = 48.0
        self._free_ch = list(range(1, 16))     # member channels (indices 1..15)
        self._voice_ch = {}                    # voice key -> channel
        self._voice_note = {}                  # voice key -> base MIDI note

        # Note log: every note event this port sends is written to a CSV so the
        # generated music can be analysed offline. log_ctx carries the current
        # mode/params so each row is self-describing.
        self.log_file = None
        self._log_path = None
        self._log_t0 = None
        self.log_ctx = ""
        # Send on/off, separate from whether a port is open: the music keeps
        # deciding notes with Send off, they just do not leave on this port.
        self.send = True
        # The built-in instrument, when it is switched on. Keyed notes go to it
        # as well as (or instead of) the port.
        self.synth = None

        if not self.enabled:
            if enabled and not HAVE_MIDI:
                printtttt("[Voicer] MIDI requested but mido/python-rtmidi missing "
                      "— staying silent.")
            return
        self._open(port_name)

    VIRTUAL = "cymAGIc Hypergraph (virtual)"

    @property
    def can_sound(self):
        """Is there anywhere for a keyed voice to go?"""
        return (self.enabled and self.out is not None) or self.synth is not None

    @staticmethod
    def available_ports():
        """Real MIDI destinations on this machine, plus the virtual option."""
        outs = []
        if HAVE_MIDI:
            try:
                outs = [n for n in mido.get_output_names()
                        if "cymAGIc" not in n]      # never our own port
            except Exception:
                outs = []
        return [HypergraphVoicer.VIRTUAL] + outs

    def _open(self, name):
        # HARDWARE FIRST. A virtual port only helps software that can subscribe
        # to it; a hardware interface (a USB-MIDI box feeding a DIN synth) can
        # never see one, which forced a bridge app into the chain just to carry
        # notes across. So if `name` matches a real output port, open THAT and
        # talk to the instrument directly.
        if name != self.VIRTUAL and HAVE_MIDI:
            try:
                real = next((n for n in mido.get_output_names()
                             if name.lower() in n.lower()), None)
            except Exception:
                real = None
            if real is not None:
                try:
                    self.out = mido.open_output(real)
                    self.port_name = real
                    printtttt(f"[Voicer] Sending directly to MIDI port '{real}'.")
                    return
                except Exception as e:
                    printtttt(f"[Voicer] Could not open '{real}' ({e}); "
                          f"falling back to a virtual port.")
        # Otherwise publish a virtual port for DAWs/synths to subscribe to.
        name = "cymAGIc Hypergraph" if name == self.VIRTUAL else name
        try:
            self.out = mido.open_output(name, virtual=True)
            # Always report the virtual case by its menu identity, so the UI
            # and the voicer agree on what is selected.
            self.port_name = self.VIRTUAL
            printtttt(f"[Voicer] Virtual MIDI port '{name}' open — connect your "
                  f"synth/DAW to it to hear the hypergraph.")
        except Exception as e_virt:
            outs = mido.get_output_names()
            if outs:
                try:
                    self.out = mido.open_output(outs[0])
                    self.port_name = outs[0]
                    printtttt(f"[Voicer] Virtual port unavailable ({e_virt}); "
                          f"sending to '{outs[0]}'.")
                except Exception as e_real:
                    printtttt(f"[Voicer] Could not open any MIDI output ({e_real}) "
                          f"— MIDI disabled.")
                    self.enabled = False
            else:
                printtttt(f"[Voicer] No MIDI outputs and no virtual-port support "
                      f"({e_virt}) — MIDI disabled. On Windows install loopMIDI "
                      f"and pass --midi-port \"loopMIDI Port\".")
                self.enabled = False

    def set_port(self, name):
        """Switch destination while running. Silences and closes the old port
        first — notes held on a port we are about to drop would hang forever on
        a hardware synth, which has no way to be told otherwise."""
        if not HAVE_MIDI:
            return
        # Resolve before comparing, so a substring ("AudioBox") counts as the
        # port it already names ("AudioBox USB 96") instead of reopening it.
        if name != self.VIRTUAL:
            try:
                name = next((n for n in mido.get_output_names()
                             if name.lower() in n.lower()), name)
            except Exception:
                pass
        if name == self.port_name:
            return
        if self.out is not None:
            try:
                self.all_off_now()
            except Exception:
                pass
            try:
                self.out.close()
            except Exception:
                pass
            self.out = None
        self.enabled = True
        self._open(name)

    def _note_for(self, sy, root):
        """Pitch from vertical position: top of the dish = high, quantized to
        the chosen scale across `octaves`."""
        frac = 1.0 - min(max(sy, 0.0), 1.0)   # invert: y grows downward
        steps = self.octaves * len(self.scale)
        idx = int(round(frac * (steps - 1)))
        octv, deg = divmod(idx, len(self.scale))
        return int(np.clip(root + 12 * octv + self.scale[deg], 0, 127))

    @staticmethod
    def _vel(norm_p):
        return int(np.clip(40 + norm_p * 87, 1, 127))

    def _layer(self, nodes, channel, root):
        if self.out is None:
            return
        current = set()
        births = 0
        active_here = sum(1 for _, ch in self._active.values() if ch == channel)
        for n in nodes:
            mid = n.get("_midi_id")
            if mid is None:
                # Gate births: node must have survived a few frames (not a
                # one-frame flicker) and be strong enough to be drawn, and we
                # cap how many voices sound at once / start per frame.
                if n.get("age", 0) < self.min_age:
                    continue
                if births >= self.births_per_frame or active_here >= self.max_voices:
                    continue
                note = self._note_for(n.get("sy", 0.5), root)
                vel = self._vel(n.get("normP", 0.5))
                self._send(mido.Message("note_on", note=note,
                                        velocity=vel, channel=channel))
                mid = self._next_id
                self._next_id += 1
                n["_midi_id"] = mid
                n["_midi_note"] = note
                self._active[mid] = (note, channel)
                births += 1
                active_here += 1
            current.add(mid)
        # Any voice on this layer whose node is gone → release it.
        for mid, (note, ch) in list(self._active.items()):
            if ch == channel and mid not in current:
                self._send(mido.Message("note_off", note=note,
                                        velocity=0, channel=ch))
                del self._active[mid]

    def update_nodes(self, tracked_h0, tracked_h1):
        """Raw mode: one sustained note per tracked node (no music theory)."""
        if not self.enabled or self.out is None:
            return
        self._layer(tracked_h0, self.channel, self.root)
        self._layer(tracked_h1, self.h1_channel, self.h1_root)

    def _send(self, msg):
        if self.send and self.out is not None:
            try:
                self.out.send(msg)
            except Exception:
                pass
        if msg.type in ("note_on", "note_off"):
            self._log_note(msg.type, msg.note, msg.velocity, msg.channel)

    def _log_note(self, kind, note, velocity, channel):
        """Log note events for offline analysis, port or no port."""
        if self.log_file is None and self._log_path is not None:
            self._open_log()
        if self.log_file is None:
            return
        ev = "off" if (kind == "note_off" or velocity == 0) else "on"
        now = time.time()
        if self._log_t0 is None:
            self._log_t0 = now
        name = f"{_NOTE_NAMES[note % 12]}{note // 12 - 1}"
        try:
            self.log_file.write(
                f"{now - self._log_t0:.3f},{ev},{note},{name},"
                f"{velocity},{channel},{self.log_ctx}\n")
        except Exception:
            pass

    def _voice_msg(self, kind, note=None, velocity=0, channel=0, pitch=None):
        """One message for a keyed voice. Without mido there is nothing to send
        but the note is still logged, so a run with no MIDI stays comparable."""
        if HAVE_MIDI:
            if kind == "pitchwheel":
                self._send(mido.Message(kind, pitch=pitch, channel=channel))
            else:
                self._send(mido.Message(kind, note=note, velocity=velocity,
                                        channel=channel))
        elif kind != "pitchwheel":
            self._log_note(kind, note, velocity, channel)

    def start_log(self, path):
        """Name the note log. It opens on the first note: opening truncates,
        and a run that plays nothing must not wipe the last session's log."""
        self._log_path = path

    def _open_log(self):
        path, self._log_path = self._log_path, None
        try:
            self.log_file = open(path, "w")
            self.log_file.write(
                "elapsed_s,event,note,name,velocity,channel,context\n")
            printtttt(f"[Voicer] Logging notes to {path}")
        except Exception as e:
            printtttt(f"[Voicer] could not open note log ({e})")
            self.log_file = None

    def test_chord(self):
        """Play a short C-major chord on demand — proves the synth is hearing
        this port, independent of the camera/pattern. Routes through voice_on so
        it spreads across MPE channels when just/MPE is on (a valid test for an
        MPE synth). Non-blocking: a timer releases the notes."""
        if not self.can_sound:
            return
        notes = [60, 64, 67, 72]      # C major, clearly audible register
        keys = [("test", i) for i in range(len(notes))]
        for k, n in zip(keys, notes):
            self.voice_on(k, float(n), 100)

        def _release():
            for k in keys:
                self.voice_off(k)
        threading.Timer(0.8, _release).start()

    # ── Keyed voices with optional MPE + just intonation ──
    # Any layer (loop conductor, poly voices) drives sound through voice_on/off
    # keyed by a stable id. With `just` on, each key gets its OWN member channel
    # (2…16) carrying its own pitch bend, so (a) a synth in MPE mode plays the
    # whole chord instead of one note per channel, and (b) fractional note
    # values sound the exact just-intonation ratios.

    def _alloc_channel(self, key):
        if key in self._voice_ch:
            return self._voice_ch[key]
        ch = self._free_ch.pop() if self._free_ch else (1 + (abs(hash(key)) % 15))
        self._voice_ch[key] = ch
        return ch

    def voice_on(self, key, note_float, velocity):
        """Sound `note_float` (fractional MIDI) for voice `key`. In just/MPE mode
        it lands on the key's own channel with pitch bend for the cents. The
        synth gets `note_float` before any of that rounding."""
        vel = int(np.clip(velocity, 1, 127))
        if self.synth is not None:
            self.synth.voice_on(key, note_float, vel)
        if self.just:
            ch = self._alloc_channel(key)
            base = int(np.clip(round(note_float), 0, 127))
            cents = note_float - base
            bend = int(np.clip(cents / max(self.bend_range, 0.01) * 8191, -8191, 8191))
            if key in self._voice_note:
                self._voice_msg("note_off", self._voice_note[key], 0, ch)
            self._voice_msg("pitchwheel", channel=ch, pitch=bend)
            self._voice_msg("note_on", base, vel, ch)
            self._voice_note[key] = base
        else:
            ch = self.channel
            base = int(np.clip(round(note_float), 0, 127))
            if key in self._voice_note:
                self._voice_msg("note_off", self._voice_note[key], 0,
                                self._voice_ch.get(key, ch))
            self._voice_msg("note_on", base, vel, ch)
            self._voice_note[key] = base
            self._voice_ch[key] = ch

    def voice_off(self, key):
        if self.synth is not None:
            self.synth.voice_off(key)
        ch = self._voice_ch.get(key, self.channel)
        if key in self._voice_note:
            self._voice_msg("note_off", self._voice_note[key], 0, ch)
            del self._voice_note[key]
        c = self._voice_ch.pop(key, None)
        if c is not None and 1 <= c <= 15 and c not in self._free_ch:
            self._free_ch.append(c)

    def voices_all_off(self):
        for key in list(self._voice_note.keys()):
            self.voice_off(key)
        self._free_ch = list(range(1, 16))
        if self.synth is not None:
            self.synth.all_off()

    def midi_all_off(self):
        """Silence the port only: Send MIDI going off must not cut the synth,
        which is still playing the same voices. They stay on the books, so a
        later voice_off works; the port simply no longer hears it."""
        if self.out is None:
            return
        msgs = [mido.Message("note_off", note=note, velocity=0, channel=ch)
                for note, ch in self._active.values()]
        self._active.clear()
        msgs += [mido.Message("note_off", note=note, velocity=0,
                              channel=self._voice_ch.get(key, self.channel))
                 for key, note in self._voice_note.items()]
        msgs += [mido.Message("control_change", control=123, value=0, channel=ch)
                 for ch in range(16)]
        for msg in msgs:
            try:
                self.out.send(msg)
            except Exception:
                pass

    def all_off_now(self):
        """Release every voice and send all-notes-off, but keep the port open
        (used by the Panic button / mode switches). Silence reaches the port
        whatever Send says: Panic is for a stuck note, and Send may be why."""
        was, self.send = self.send, True
        if self.out is not None:
            for mid, (note, ch) in list(self._active.items()):
                self._send(mido.Message("note_off", note=note, velocity=0, channel=ch))
        self._active.clear()
        self.voices_all_off()
        if self.out is not None:
            for ch in list(range(16)):
                self._send(mido.Message("control_change", control=123, value=0, channel=ch))
        self.send = was

    def close(self):
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None
        if self.out is None:
            return
        self.all_off_now()
        try:
            self.out.close()
        except Exception:
            pass
        self.out = None

# ──────────────────────────────────────────────────────────────────────────────
#  Music theory — the space of *coherent* moves
# ──────────────────────────────────────────────────────────────────────────────
#
# Ported from the cymAGIc Swift app (HarmonyGrammar + HypergraphComposer). The
# cymatics never chooses raw notes — it selects among grammatical moves, so the
# output is always musical while the WATER decides which grammatical thing
# happens (so the water composes). A key, its diatonic chords, each chord's
# functional tension, and smooth voice-leading between them.

class HarmonyGrammar:
    """A key + its diatonic chords, functional tensions, and voice-leading."""

    # degrees = scale semitone offsets; tension = functional pull of the triad
    # on each degree (0 = rest/tonic … 1 = maximum tension/leading).
    MODES = {
        #                I     ii    iii   IV    V     vi    vii°
        "major":  ([0, 2, 4, 5, 7, 9, 11],
                   [0.00, 0.50, 0.35, 0.45, 0.85, 0.20, 1.00]),
        "minor":  ([0, 2, 3, 5, 7, 8, 10],
                   [0.00, 0.65, 0.30, 0.50, 0.75, 0.25, 0.55]),
        "dorian": ([0, 2, 3, 5, 7, 9, 10],
                   [0.00, 0.45, 0.40, 0.60, 0.55, 0.35, 0.70]),
    }

    def __init__(self, tonic=45, mode="minor"):
        self.tonic = int(tonic)
        self.degrees, self.tensions = self.MODES.get(mode, self.MODES["minor"])

    def chord_tones(self, degree, extensions):
        """Diatonic chord on `degree`, stacking thirds. extensions: +1 = 7th,
        +2 = 9th."""
        n = len(self.degrees)
        offsets = [0, 2, 4]
        if extensions >= 1:
            offsets.append(6)
        if extensions >= 2:
            offsets.append(8)
        tones = []
        for off in offsets:
            idx = degree + off
            octave = idx // n
            tones.append(self.tonic + octave * 12 + self.degrees[idx % n])
        return tones

    def tension(self, degree):
        return self.tensions[degree % len(self.degrees)]

    def voice_lead(self, previous, target_tones, center):
        """Place each target pitch-class in the octave that moves least from the
        previous chord — the rule that makes chords connect instead of jump."""
        result = []
        for tone in target_tones:
            pc = ((tone % 12) + 12) % 12
            best, best_cost = center, float("inf")
            for octave in range(-1, 10):
                cand = octave * 12 + pc
                if cand < 24 or cand > 96:
                    continue
                to_prev = min((abs(p - cand) for p in previous),
                              default=abs(cand - center))
                cost = to_prev + abs(cand - center) * 0.15
                if cost < best_cost:
                    best_cost, best = cost, cand
            result.append(best)
        return result

class HypergraphComposer:
    """Reads the cymatic hypergraph and lets the water choose a chord *within*
    the grammar. Theory guarantees coherence; the dish decides what happens.

      • mesh regularity (crystalline order) → harmonic tension target
        (a crystal lattice rests on the tonic; chaos wants the dominant)
      • angular centroid of the mesh          → the root among that tension band
      • triangle count                        → chord density (triad→7th→9th)
      • a drop in regularity (Faraday break)  → an early chord change

    Each chord is voiced with least motion from the last, so it develops.
    Self-clocked at `step_ms`, so notes flow on the water's own timing.
    """

    ROMAN = ["I", "ii", "iii", "IV", "V", "vi", "vii°"]

    def __init__(self, voicer, channel=0, mode="minor", tonic=45,
                 register_center=60, step_ms=1200.0, responsiveness=0.6):
        self.voicer = voicer
        self.channel = int(channel) & 0x0F
        self.mode = mode
        self.tonic = int(tonic)
        self.register_center = int(register_center)
        self.step_ms = float(step_ms)
        self.responsiveness = float(responsiveness)

        self.held = {}                 # slot -> note
        self._last_step = 0.0
        self._prev_reg = 0.0
        self._reg_ema = 0.0
        self.current_notes = []
        self.roman = "—"
        self.tension_target = 0.0

    @property
    def enabled(self):
        return self.voicer.enabled and self.voicer.out is not None

    def update(self, regularity, n_triangles, points, n1, energy):
        if not self.enabled:
            return
        now = time.time() * 1000.0
        self._reg_ema = self._reg_ema * 0.8 + float(regularity) * 0.2
        transition = (self._prev_reg - self._reg_ema) > 0.08   # crystal broke up
        self._prev_reg = self._reg_ema

        elapsed = now - self._last_step
        if not (elapsed >= self.step_ms or
                (transition and elapsed >= self.step_ms * 0.4)):
            return
        self._last_step = now

        # Disorder → tension target. Crystalline rests; chaos tenses.
        disorder = 1.0 - self._reg_ema
        target = min(1.0, max(0.0,
                    0.5 + (disorder - 0.5) * (1.0 + self.responsiveness * 2.0)))
        self.tension_target = target

        g = HarmonyGrammar(tonic=self.tonic, mode=self.mode)
        n = len(g.degrees)

        # Degrees whose function matches the target tension; the mesh's angular
        # centroid picks among the closest three, so the water chooses the root.
        ranked = sorted(range(n), key=lambda d: abs(g.tension(d) - target))
        topk = ranked[:3]
        ang = self._mesh_angle(points)
        degree = topk[min(int(ang * len(topk)), len(topk) - 1)]
        self.roman = self.ROMAN[degree] if degree < len(self.ROMAN) else str(degree)

        ext = 2 if n_triangles >= 14 else (1 if n_triangles >= 7 else 0)
        tones = g.chord_tones(degree, ext)
        voicing = g.voice_lead(list(self.held.values()), tones,
                               self.register_center)
        self._emit(voicing, energy)
        self.current_notes = voicing

    @staticmethod
    def _mesh_angle(points):
        """Direction of the mesh's center-of-mass from the dish centre, 0…1.
        points are normalized [0,1]; centre them on (0.5, 0.5) so the angle
        spans the whole dish (which side the pattern's energy leans)."""
        if points is None or len(points) == 0:
            return 0.5
        pts = np.asarray(points, dtype=float)
        sx = float(np.mean(pts[:, 0])) - 0.5
        sy = float(np.mean(pts[:, 1])) - 0.5
        a = np.arctan2(sy, sx) / (2 * np.pi)
        return float(a - np.floor(a))

    def _emit(self, voicing, energy):
        vel = int(min(max(float(energy) * 60 + 45, 1), 127))
        for slot, note in enumerate(voicing):
            nn = int(min(max(note, 0), 127))
            if self.held.get(slot) != nn:
                if slot in self.held:
                    self._send("note_off", self.held[slot], 0)
                self._send("note_on", nn, vel)
                self.held[slot] = nn
        for slot in [s for s in self.held if s >= len(voicing)]:
            self._send("note_off", self.held[slot], 0)
            del self.held[slot]

    def _send(self, kind, note, vel):
        self.voicer._send(mido.Message(kind, note=int(note),
                                       velocity=int(vel), channel=self.channel))

    def all_off(self):
        if self.voicer.out is None:
            return
        for slot, note in list(self.held.items()):
            self._send("note_off", note, 0)
        self.held.clear()
        self.current_notes = []

# ──────────────────────────────────────────────────────────────────────────────
#  Cymagic geometric composition — the pattern's shape IS the chord
# ──────────────────────────────────────────────────────────────────────────────
#
# Music is geometry on a circle. Inscribe a shape in the 12-note circle and the
# shape IS the chord; its symmetry is its tension. A tritone is a line across the
# circle; an equilateral triangle is an augmented chord that "wants to scalene"
# to resolve; a square is a diminished chord. Rotate the star and the chromatic
# circle becomes the circle of fifths.
#
# The dish is also a circle, and the cymatic pattern is literally geometry
# inscribed in it — the mesh vertices sit at angles around the centre, an n-fold
# pattern is an n-gon. So we project the vertex angles onto the pitch circle: the
# shape the water draws becomes the chord, symmetry becomes tension, and the
# pattern deforming becomes the resolution.

class PitchCircle:
    """Angle↔pitch-class on the 12-note circle, shape symmetry, and the
    nearest-consonant resolver. Two orderings:

      chromatic — angle→semitone         (dish neighbours are half-steps)
      fifths    — angle→fifth, "rotate   (dish neighbours a 5th apart —
                  the star" (i·7 mod 12)   consonant, tonal)
    """

    # Consonant landing chords as pitch-class offsets from a root. A symmetric
    # (tense) shape resolves to whichever of these is the least circular move.
    CONSONANT = {
        "maj":  [0, 4, 7],
        "min":  [0, 3, 7],
        "dom7": [0, 4, 7, 10],
        "sus4": [0, 5, 7],
        "maj7": [0, 4, 7, 11],
    }

    def __init__(self, ordering="fifths", tonic_pc=9):
        self.ordering = ordering
        self.tonic_pc = tonic_pc % 12

    def index_to_pc(self, i):
        i %= 12
        return (i * 7) % 12 if self.ordering == "fifths" else i

    def pc_to_index(self, pc):
        """Inverse of index_to_pc: which dish-angle bin a pitch class lives in.
        (7 is its own inverse mod 12, so fifths just applies ×7 again.)"""
        pc %= 12
        return (pc * 7) % 12 if self.ordering == "fifths" else pc

    def pc_to_dish_angle(self, pc):
        """Dish angle (radians) a pitch class maps to — where on the dish its
        note is coming from."""
        return self.pc_to_index(pc) / 12.0 * 2 * np.pi

    @staticmethod
    def circ_dist(a, b):
        """Shortest distance between two pitch classes around the octave (0..6).
        'You can only go halfway into the octave.'"""
        d = abs((a - b) % 12)
        return min(d, 12 - d)

    def angle_histogram(self, angles, weights):
        """12-bin weighted histogram of vertex angles → pitch-class weights."""
        hist = np.zeros(12)
        for a, w in zip(angles, weights):
            i = int(round((a % (2 * np.pi)) / (2 * np.pi) * 12)) % 12
            hist[self.index_to_pc(i)] += w
        return hist

    @staticmethod
    def dominant_fold(hist):
        """Dominant rotational order n (1..6) via the DFT of the pc histogram —
        the angular symmetry order. A 3-fold pattern peaks at n=3 (triangle)."""
        if hist.sum() <= 0:
            return 0
        spec = np.abs(np.fft.rfft(hist))
        if len(spec) <= 1:
            return 0
        return int(np.argmax(spec[1:7]) + 1)

    def shape_from_hist(self, hist, k):
        """Top-k pitch classes by weight = the inscribed shape S."""
        if hist.sum() <= 0:
            return []
        order = list(np.argsort(hist)[::-1])
        return sorted(int(p) for p in order[:k] if hist[p] > 0)

    @staticmethod
    def evenness(shape):
        """Gap-evenness E of a pitch-class set, 0..1. Perfectly even sets
        (tritone {0,6}, aug {0,4,8}, dim {0,3,6,9}) → E≈1 = maximal tension /
        'liminal'. Scalene/isosceles → E<1 = already resolving."""
        k = len(shape)
        if k < 2:
            return 0.0
        s = sorted(shape)
        gaps = [(s[(i + 1) % k] - s[i]) % 12 for i in range(k)]
        gaps = [g if g > 0 else 12 for g in gaps]  # a doubled pc → full turn
        mean = sum(gaps) / k
        if mean <= 0:
            return 0.0
        std = (sum((g - mean) ** 2 for g in gaps) / k) ** 0.5
        return float(max(0.0, 1.0 - std / mean))

    def nearest_consonant(self, shape):
        """The consonant chord (root+quality from the tonic key) reachable with
        the least total circular voice motion from `shape`."""
        best_pcs, best_cost = None, float("inf")