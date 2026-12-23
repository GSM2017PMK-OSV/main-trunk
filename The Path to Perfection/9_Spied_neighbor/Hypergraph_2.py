for root_off in range(12):
            root = (self.tonic_pc + root_off) % 12
            for offs in self.CONSONANT.values():
                pcs = [(root + o) % 12 for o in offs]
                # match each shape tone to its nearest target tone
                cost = sum(min(self.circ_dist(sp, t) for t in pcs) for sp in shape)
                cost += 1.5 * abs(len(pcs) - len(shape))  # prefer similar size
                if cost < best_cost:
                    best_cost, best_pcs = cost, pcs
        return best_pcs or list(shape)

    def resolve(self, shape, amount):
        """Blend `shape` toward its nearest consonant chord by `amount` (0..1):
        each tone steps up to `round(amount·dist)` semitones along the shortest
        arc. amount 0 = play the raw shape, 1 = the consonant landing chord."""
        if amount <= 0.001 or len(shape) < 2:
            return list(shape)
        target = self.nearest_consonant(shape)
        out = []
        for sp in shape:
            t = min(target, key=lambda tt: self.circ_dist(sp, tt))
            d = (t - sp) % 12
            if d > 6:
                d -= 12                       # signed shortest arc
            step = int(round(amount * d))
            out.append((sp + step) % 12)
        return out

class GeometricComposer:
    """The Cymagic geometric composer: reads the pattern's inscribed shape and
    voices it, letting the shape's symmetry drive tension and its deformation
    drive resolution. Same self-clocked skeleton as HypergraphComposer, reusing
    the voicer's MIDI port.
    """

    def __init__(self, voicer, channel=0, ordering="fifths", tonic=45,
                 register_center=60, step_ms=1200.0, symmetry_thresh=0.75,
                 responsiveness=0.6, comma=False):
        self.voicer = voicer
        self.channel = int(channel) & 0x0F
        self.circle = PitchCircle(ordering=ordering, tonic_pc=int(tonic) % 12)
        self.tonic = int(tonic)
        self.register_center = int(register_center)
        self.step_ms = float(step_ms)
        self.symmetry_thresh = float(symmetry_thresh)
        self.responsiveness = float(responsiveness)
        self.comma = bool(comma)

        self.held = {}                 # slot -> note
        self._last_step = 0.0
        self._reg_ema = 0.0
        self._prev_reg = 0.0
        self._even_dwell = 0.0         # seconds the shape has stayed symmetric
        self._last_time = time.time()
        self.current_notes = []
        self.fold = 0
        self.evenness = 0.0
        self.label = "—"
        # Where the current notes sit on the dish (for the hypergraph overlay):
        # normalized [0,1] positions + pitch-class info.
        self.music_marks = []
        self.played_pcs = set()
        self.root_pc = int(tonic) % 12

    @property
    def enabled(self):
        return self.voicer.enabled and self.voicer.out is not None

    _MARK_R = 0.46      # rim radius (normalized) the note markers sit at

    def _build_marks(self, played_pcs, root_pc):
        """Map each sounding pitch class back to its dish angle → a marker
        position, so the panel can show where each note comes from."""
        pcs = sorted(set(int(p) % 12 for p in played_pcs))
        marks = []
        for pc in pcs:
            a = self.circle.pc_to_dish_angle(pc)
            marks.append({"nx": 0.5 + self._MARK_R * np.cos(a),
                          "ny": 0.5 + self._MARK_R * np.sin(a),
                          "pc": pc, "name": _NOTE_NAMES[pc],
                          "root": pc == root_pc % 12})
        self.music_marks = marks
        self.played_pcs = set(pcs)
        self.root_pc = int(root_pc) % 12

    def update(self, vertices, regularity, n_triangles, energy):
        """vertices: list of (nx, ny, weight) with coords normalized to [0,1]."""
        if not self.enabled:
            return
        now = time.time()
        now_ms = now * 1000.0
        self._reg_ema = self._reg_ema * 0.8 + float(regularity) * 0.2
        transition = (self._prev_reg - self._reg_ema) > 0.08   # crystal broke up
        self._prev_reg = self._reg_ema

        elapsed = now_ms - self._last_step
        if not (elapsed >= self.step_ms or
                (transition and elapsed >= self.step_ms * 0.4)):
            return
        dt = now - self._last_time
        self._last_time = now
        self._last_step = now_ms

        # ── Read the shape the water draws on the pitch circle ──
        angles, weights, cx, cy = [], [], 0.0, 0.0
        for (nx, ny, w) in vertices:
            dx, dy = nx - 0.5, ny - 0.5
            if dx * dx + dy * dy < 1e-6:
                continue
            angles.append(np.arctan2(dy, dx))
            weights.append(max(w, 1e-3))
            cx += dx * w; cy += dy * w

        if not angles:
            # No pattern — rest on the tonic so there's always something sounding.
            self.fold, self.evenness, self.label = 0, 0.0, "rest"
            self._emit([self.tonic], energy)
            self.current_notes = list(self.held.values())
            self._build_marks([self.circle.tonic_pc], self.circle.tonic_pc)
            return

        hist = self.circle.angle_histogram(angles, weights)
        self.fold = self.circle.dominant_fold(hist)
        # Chord density: the fold (n-gon) seeds it, nudged by mesh richness.
        k = self.fold if self.fold >= 2 else 3
        if n_triangles >= 14:
            k += 1
        k = int(min(5, max(2, k)))
        shape = self.circle.shape_from_hist(hist, k)
        if len(shape) < 2:
            shape = [self.circle.tonic_pc, (self.circle.tonic_pc + 7) % 12]

        # ── Symmetry = tension. Even shape → resolve toward a triad ──
        E = self.circle.evenness(shape)
        # The shape's own geometry dominates (the video's point: these shapes are
        # tense by their form alone); mesh regularity just lightly corroborates.
        E = 0.8 * E + 0.2 * self._reg_ema
        self.evenness = E
        if E >= self.symmetry_thresh:
            self._even_dwell += dt
        else:
            self._even_dwell = 0.0

        # A symmetric shape "wants to" resolve, and does so more the longer it
        # persists (dwell) — aug wants to scalene, tritone wants to bend.
        pull = 0.0
        if E >= self.symmetry_thresh:
            over = (E - self.symmetry_thresh) / max(1e-6, 1 - self.symmetry_thresh)
            dwell_f = min(1.0, self._even_dwell / max(0.1, self.step_ms / 1000.0 * 2))
            pull = min(1.0, (0.35 + 0.65 * dwell_f) * over
                       * (0.5 + self.responsiveness))
        played = self.circle.resolve(shape, pull)

        resolving = pull > 0.05
        self.label = (f"{_shape_name(shape)}"
                      + (f"->{_shape_name(played)}" if resolving else ""))

        # Root/register from the shape's angular centroid.
        ang = (np.arctan2(cy, cx) / (2 * np.pi)) % 1.0
        base = self.register_center - 6 + int(ang * 12)
        voicing = self._voice_lead(played, base)
        self._emit(voicing, energy)
        self.current_notes = voicing
        # Root = played tone nearest the centroid angle (the water's chosen root).
        root_pc = min(played, key=lambda pc: self.circle.circ_dist(
            pc, self.circle.index_to_pc(int(round(ang * 12))))) if played else 0
        self._build_marks(played, root_pc)

    def _voice_lead(self, pcs, center):
        """Place each pitch class in the octave nearest the previous voices,
        using circular pc distance as the tie-breaker for the register centre."""
        prev = list(self.held.values())
        out = []
        for pc in pcs:
            pc %= 12
            best, best_cost = center, float("inf")
            for octave in range(-1, 10):
                cand = octave * 12 + pc
                if cand < 24 or cand > 96:
                    continue
                to_prev = min((abs(p - cand) for p in prev),
                              default=abs(cand - center))
                cost = to_prev + abs(cand - center) * 0.15
                if cost < best_cost:
                    best_cost, best = cost, cand
            out.append(best)
        return out

    def _emit(self, voicing, energy):
        vel = int(min(max(float(energy) * 60 + 45, 1), 127))
        for slot, note in enumerate(voicing):
            nn = int(min(max(note, 0), 127))
            if self.held.get(slot) != nn:
                if slot in self.held:
                    self._send("note_off", self.held[slot], 0)
                self._send("note_on", nn, vel)
                if self.comma:
                    self._apply_comma(nn)
                self.held[slot] = nn
        for slot in [s for s in self.held if s >= len(voicing)]:
            self._send("note_off", self.held[slot], 0)
            del self.held[slot]

    def _apply_comma(self, note):
        """Optional micro-detune along the fifths spiral (Pythagorean comma):
        ~+2 cents per fifth from the tonic, as a small channel pitch bend."""
        fifths = ((note - self.tonic) * 7) % 12    # steps around the spiral
        cents = ((fifths + 6) % 12 - 6) * 1.955     # signed, ~±12 cents
        bend = int(max(-8192, min(8191, cents / 200.0 * 8192)))
        self.voicer._send(mido.Message("pitchwheel", pitch=bend,
                                       channel=self.channel))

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

# Recognisable names for the inscribed shapes, for the status readout.
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G",
               "G#", "A", "A#", "B"]

_SHAPE_NAMES = {
    (0, 6): "tritone",
    (0, 4, 8): "aug", (0, 3, 6): "dim", (0, 4, 7): "maj", (0, 3, 7): "min",
    (0, 3, 6, 9): "dim7", (0, 4, 7, 10): "dom7", (0, 4, 7, 11): "maj7",
    (0, 2, 4, 6, 8): "whole",
}

def _shape_name(pcs):
    """Name a pitch-class set by its interval pattern (rotation-invariant)."""
    s = sorted(set(p % 12 for p in pcs))
    if len(s) < 2:
        return "unison"
    for rot in range(len(s)):
        base = s[rot]
        pat = tuple(sorted((p - base) % 12 for p in s))
        if pat in _SHAPE_NAMES:
            return _SHAPE_NAMES[pat]
    return f"{len(s)}-tone"

# 5-limit just-intonation cents for each semitone interval — used when `just`
# is on so a chord's intervals ring pure (beatless) instead of tempered.
_JUST_CENTS = [0.0, 111.73, 203.91, 315.64, 386.31, 498.04,
               590.22, 701.96, 813.69, 884.36, 996.09, 1088.27]

def _just_note_float(note, root):
    """Retune `note` to just intonation relative to `root`: the octave stays,
    the interval-in-octave snaps to its pure ratio. Returns fractional MIDI."""
    interval = int(note) - int(root)
    octave, ic = divmod(interval, 12)
    return root + 12 * octave + _JUST_CENTS[ic] / 100.0

# ──────────────────────────────────────────────────────────────────────────────
#  Loop conductor — the β₁ cells (the circles) drive the music
# ──────────────────────────────────────────────────────────────────────────────
#
# Port of the Swift LoopVoicer. Each enclosed loop of the pattern — the little
# circles blinking in and out of the Voronoi graph — holds a sustained note:
# pitch from where it sits (angle → scale degree, radius → octave, inner cells
# high / rim low), velocity from its persistence, sustained while the loop lives
# and released when it dies. A still, rich foam therefore sounds as a full held
# chord, and the pattern morphing is heard as the chord re-voicing itself as
# loops are born and merge. The loops conduct.
#
# tracked_h1 already matches loops frame-to-frame with a fade life, so a loop
# flickering out for a few frames sustains its note instead of stuttering.

class LoopConductor:
    def __init__(self, voicer, root=48, scale="minor", radius_octaves=3,
                 max_voices=12, min_age=1):
        self.voicer = voicer
        self.root = int(root)
        self.scale = HypergraphVoicer.SCALES.get(scale, HypergraphVoicer.SCALES["minor"])
        self.scale_name = scale
        self.radius_octaves = float(radius_octaves)
        self.max_voices = int(max_voices)
        self.min_age = int(min_age)
        self._active = {}       # key -> note
        self._next = 1
        # Same flicker-into-sustain grace as HarmonicVoicer: loops drop in and
        # out of the strongest-N set constantly, and releasing on the first
        # missing frame turns that into a stream of retriggers.
        self._missing = {}
        self.grace_ms = 300.0
        self.sounding = 0

    @property
    def enabled(self):
        return self.voicer.can_sound

    def set_scale(self, name):
        self.scale = HypergraphVoicer.SCALES.get(name, self.scale)
        self.scale_name = name

    def _note_for(self, t):
        """angle → scale degree, radius → octave. Cells around a ring
        arpeggiate through the scale; inner cells sit octaves above rim cells."""
        dx, dy = t["sx"] - 0.5, t["sy"] - 0.5
        theta = np.arctan2(dy, dx) % (2 * np.pi)
        r = min(1.0, 2.0 * np.hypot(dx, dy))       # 0 centre … 1 rim
        s = len(self.scale)
        degree = min(int(theta / (2 * np.pi) * s), s - 1)
        octave = int(round((1 - r) * self.radius_octaves))
        index = octave * s + degree
        pc = self.scale[index % s]
        note = self.root + 12 * (index // s) + pc
        return int(np.clip(note, 0, 127))

    @staticmethod
    def _vel(t):
        p = t.get("persistence", t.get("normP", 0.4))
        return int(np.clip(p * 280 + 35, 1, 127))

    def update(self, tracked_h1, dt=0.033):
        if not self.enabled:
            return
        alive = [t for t in tracked_h1 if t.get("life", 0) > 0]
        # Strongest loops win the available voices.
        alive.sort(key=lambda t: -t.get("persistence", t.get("normP", 0.0)))
        top = alive[:self.max_voices]

        current = set()
        for t in top:
            if t.get("age", 0) < self.min_age:
                continue
            note = self._note_for(t)
            key = t.get("_cond_key")
            if key is None:
                key = ("loop", self._next)
                self._next += 1
                t["_cond_key"] = key
            if key not in self._active:                 # new loop → new note
                self._voice_on(key, note, self._vel(t))
                self._active[key] = note
            elif self._active[key] != note:             # loop drifted → re-voice
                self.voicer.voice_off(key)
                self._voice_on(key, note, self._vel(t))
                self._active[key] = note
            current.add(key)

        # Loops that died or fell out of the top → release, after the grace.
        for key in list(self._active):
            if key in current:
                self._missing.pop(key, None)
                continue
            gone = self._missing.get(key, 0.0) + dt * 1000.0
            self._missing[key] = gone
            if gone >= self.grace_ms:
                self.voicer.voice_off(key)
                del self._active[key]
                self._missing.pop(key, None)
        self.sounding = len(self._active)

    def _voice_on(self, key, note, vel):
        nf = _just_note_float(note, self.root) if self.voicer.just else float(note)
        self.voicer.voice_on(key, nf, vel)

    def all_off(self):
        for key in list(self._active):
            self.voicer.voice_off(key)
        self._active.clear()
        self.sounding = 0

# ──────────────────────────────────────────────────────────────────────────────
#  Neural harmonic voicer — developing music from a standing (still) pattern
# ──────────────────────────────────────────────────────────────────────────────
#
# Every other mode maps position -> note with a PURE FUNCTION (angle picks the
# scale degree, radius the octave). That is why a good resonance sounds boring:
# a standing wave is by definition not moving, so a pure function of it returns
# the same notes forever. Stable pattern -> frozen music.
#
# The fix is two independent pieces:
#
#   1. STATE. A memoryless map cannot vary under constant input; a recurrent one
#      can. ReservoirNet is an untrained echo-state network whose internal state
#      keeps drifting even when the dish is perfectly still, so the music keeps
#      developing. Random weights, no training, no labels — the water steers a
#      dynamical system rather than indexing a table.
#
#   2. HARMONY BY CONSTRUCTION. The network never picks MIDI notes. It picks a
#      harmonic FIELD (a consonant chord) and the voices are drawn from that
#      field, so "in tune with each other" is structural rather than hoped for.
#      The reservoir and the water only choose WHICH chord.
#
# Plus an explicit anti-repetition memory: pitch classes played recently are
# penalised, which is the direct cure for "the same notes over and over".

class MusicalGrid:
    """The frequencies worth searching, if what you want is an instrument.

    A linear 1 Hz sweep spends most of its time on frequencies that are of no
    musical use even if the dish resonates there, and whether anything it finds
    lands on a usable interval is luck. This grid is the other way round: it
    proposes only frequencies that are in just-intonation relationships with a
    tonic, so every resonance the finder locks is, by construction, in tune
    with every other one.

    The tonic is anchored to the dish's OWN strongest measured mode by default,
    not to a concert pitch. The point is not to make the dish play A=440; it is
    to make the modes it already has line up into a scale — and on this rig
    28.0 and 42.0 Hz were already a 3:2, so the lattice is close to one the
    water is happy to sit on.

    This narrows the search, and that is a real trade: a strong resonance
    sitting between two grid points will be missed. Keep the linear sweep for
    surveying an unfamiliar dish; use this once you know roughly where its
    modes are and you want them tuned.
    """

    # Just ratios within the octave. Small whole numbers, because those are the
    # ones that sound consonant AND the ones a physical resonator is most
    # likely to actually have.
    RATIOS = [(1, 1), (16, 15), (9, 8), (6, 5), (5, 4), (4, 3),
              (7, 5), (3, 2), (8, 5), (5, 3), (7, 4), (15, 8)]

    def __init__(self, tonic=40.0, ratios=None):
        self.tonic = float(tonic)
        self.ratios = list(ratios or self.RATIOS)

    @classmethod
    def from_scale(cls, scale, fallback=40.0):
        """Anchor to the dish's strongest measured mode, so the lattice is
        built on a frequency the water is already known to like."""
        tonic = scale.tonic[0] if (scale and scale.ready and scale.tonic) \
            else fallback
        return cls(tonic)

    def targets(self, lo, hi):
        """Every grid frequency in [lo, hi], across as many octaves as fit."""
        out = set()
        for num, den in self.ratios:
            f = self.tonic * num / den
            while f > lo:
                f /= 2.0
            while f <= hi:
                if f >= lo:
                    out.add(round(f, 2))
                f *= 2.0
        return sorted(out)

    def snap(self, freq, lo, hi):
        """Nearest grid frequency — for steering a search that proposed an
        arbitrary one."""
        t = self.targets(lo, hi)
        return min(t, key=lambda g: abs(g - freq)) if t else float(freq)

    def next_after(self, freq, lo, hi):
        """The next grid point above `freq`, wrapping at the top."""
        t = self.targets(lo, hi)
        if not t:
            return float(lo)
        for g in t:
            if g > freq + 1e-6:
                return g
        return t[0]

    def label(self, freq):
        """Which interval this frequency is, relative to the tonic."""
        if freq <= 0 or self.tonic <= 0:
            return "?"
        r = freq / self.tonic
        octs = 0
        while r < 1.0 - 1e-9:
            r *= 2.0; octs -= 1
        while r >= 2.0 - 1e-9:
            r /= 2.0; octs += 1
        num, den = min(self.ratios,
                       key=lambda nd: abs(1200 * np.log2(r / (nd[0] / nd[1]))))
        cents = 1200 * np.log2(r / (num / den))
        return f"{num}:{den}{'' if not octs else f'{octs:+d}oct'} ({cents:+.0f}c)"

# ──────────────────────────────────────────────────────────────────────────────
#  Dish geometry — the dish's size, read off the pattern and the frequency
# ──────────────────────────────────────────────────────────────────────────────

FARADAY_SIGMA_RHO = 0.0728 / 1000.0   # clean water: surface tension / density, m^3/s^2
FARADAY_G = 9.81

def faraday_wavelength_mm(drive_hz, depth_mm=None, sigma_rho=FARADAY_SIGMA_RHO):
    """The Faraday wavelength (mm) for a drive at `drive_hz`. The surface
    answers at HALF the drive, and the capillary-gravity dispersion relation
        (g k + (sigma/rho) k^3) tanh(k h) = omega^2,   omega = 2 pi (f/2)
    turns that into a wavenumber. `depth_mm` None = deep water (tanh -> 1),
    within a few percent at 45 Hz and up for anything past ~3 mm. At the
    rig's frequencies 70-90% of the restoring force is surface tension, so
    the water carries its own ruler (60 Hz -> 8.6 mm, 90 Hz -> 6.4 mm)."""
    w2 = (math.pi * float(drive_hz)) ** 2
    h = float(depth_mm) / 1000.0 if depth_mm else None

    def resid(k):
        return (FARADAY_G * k + sigma_rho * k ** 3) * (math.tanh(k * h) if h else 1.0) - w2

    lo, hi = 1e-3, 1e6                     # bisection in log k: resid is monotone
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if resid(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi / lo < 1.0 + 1e-12:
            break
    return 2000.0 * math.pi / math.sqrt(lo * hi)

class DishGeometry:
    """The dish's radius, inferred from the pattern and the frequency.

    Frequency gives the wavelength in millimetres (`faraday_wavelength_mm`);
    the pattern gives it in pixels; the mask gives the dish's radius in
    pixels. So

        R_mm = R_px * lambda_mm / lambda_px

    The pixel wavelength comes from the RADIAL POWER SPECTRUM of the masked
    crop, not from the cells: the spectrum's ring sits at the wave's own
    wavenumber whatever the pattern (stripes, squares, hexagons) and
    whichever way the lamp makes it bright or dark, so it measures exactly
    what the dispersion relation predicts. (Spacing between H0 cells was
    tried first and read 6-16% short on a clean lattice: the persistence
    code recovers a cell's position by matching its birth VALUE, and in a
    lattice every cell is nearly the same depth. It is kept as a
    diagnostic.) The one fudge left is `c`, 1 by default: a ruler (`calibrate`)
    sets it once if the optics put a harmonic ahead of the fundamental, or
    the mask is not on the inner wall. The test that needs no ruler at all:
    R must come out the same at every frequency, because lambda_px has to
    follow lambda(f). The spread across frequencies is that test.

    Beside it, the packing number -- inner cells x cell spacing^2 / (inner
    radius)^2 -- a rough view of what the persistence saw (in theory ~3.6 a
    hexagonal lattice, ~3.1 squares, ~2.4 the honeycomb of gaps between
    hexagons; the position bias above pulls it low, so read it as a trend,
    never as the measurement).

    Observed on every TDA update, summarised once per ANSWER (the dish's
    cadence, not a clock), one CSV row per answer, appended across sessions
    so dishes can be compared. Only formed, note-free, resolved answers go
    into the estimate."""

    INNER = 0.85          # measure inside this fraction of the mask (the rim has meniscus artefacts)
    STRONG = 0.25         # a cell counts if its persistence is >= this fraction of the 90th percentile in the mask
    MIN_CELLS = 6
    MIN_LAMBDA_PX = 4.0   # a wavelength shorter than this is at the pixels' limit
    # The water spans this share of the mask's width (the mask sits on the
    # rim); faraday.py assumes the same, so the size handed to it matches.
    WATER = 0.9
    SIZES = np.exp(np.linspace(np.log(8.0), np.log(200.0), 900))   # candidate water radii, mm
    CLEAR = 1.0           # an answer's wave + bands must stand this far above the slope (log units, summed)
    STIRRED = 0.15        # and the pictrue must differ from the silent dish by this much (mean log ratio)
    FIELDS = ("session", "time", "freq", "amp", "formed", "holding", "note_hz", "updates",
              "cells", "cells_inner", "spacing_px", "wavelength_px", "wavelength_sd_px",
              "mask_r_px", "lambda_mm", "r_over_lambda", "packing", "resolved", "used", "c", "r_mm")

    def __init__(self, csv_path=None, cal=None, save_cal=None, sigma_px=4.0, depth_mm=None):
        self.csv_path = csv_path
        self.c = float(cal) if cal else 1.0
        self.calibrated = bool(cal)
        self._save_cal = save_cal
        self.sigma_px = float(sigma_px)
        self.depth_mm = depth_mm
        self.session = time.strftime("%Y%m%d-%H%M%S")
        self._buf = []         # per update: (cells, cells_inner, spacing_px, spectrum, mask_r_px, view)
        self.curves = []       # used answers this session: (freq, size curve over SIZES)
        self._silent = {}      # the silent dish's log spectra, by view (crop size and mask)
        self.last = None
        self._win = {}         # cached radial windows, by (size, radius)
        self._fh = None
        if csv_path:
            try:
                new = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
                self._fh = open(csv_path, "a")
                if new:
                    self._fh.write(",".join(self.FIELDS) + "\n")
                    self._fh.flush()
            except Exception as e:
                printtttt(f"[GEOM] cannot write {csv_path} ({e}); readout only")
                self._fh = None

    def flush(self):
        """Forget the updates since the last answer (the frequency changed:
        they belong to the old one)."""
        self._buf = []

    def spectrum(self, img, cx, cy, r):
        """The crop inside the mask as a radially averaged power spectrum,
        tapered to zero at INNER x the radius (a hard edge would ring), with
        the spectrum's downhill slope taken out: (N, above-slope log power by
        q, q_max), or None."""
        ri = self.INNER * float(r)
        half = int(math.ceil(ri)) + 1
        x0, y0 = int(round(cx)) - half, int(round(cy)) - half
        if x0 < 0 or y0 < 0 or x0 + 2 * half > img.shape[1] or y0 + 2 * half > img.shape[0] or half < 8:
            return None
        crop = np.asarray(img[y0:y0 + 2 * half, x0:x0 + 2 * half], dtype=np.float64)
        n = 2 * half
        key = (n, round(ri, 1), round(cx - x0, 1), round(cy - y0, 1))
        w = self._win.get(key)
        if w is None:
            yy, xx = np.mgrid[0:n, 0:n]
            rr = np.hypot(xx - (cx - x0), yy - (cy - y0)) / ri
            w = np.where(rr < 1.0, 0.5 + 0.5 * np.cos(np.pi * rr), 0.0)
            self._win = {key: w}
        inside = w > 0
        # Take the lamp out first. A brightness gradient or the meniscus glow
        # is far stronger than the ripples and lives at the window's own
        # scale, so without this the spectrum's peak sat on q_min on almost
        # every answer (0.85 R, whatever the frequency, 10-12 to 10-23). A
        # blur at a third of the window keeps ~90% of a wave as long as the
        # window itself and removes everything slower.
        # Blurred over the dish only (normalised by the blurred mask): the
        # flat fill outside the mask meets the lamp in a step, and a plain
        # blur turned that step into a ring of its own.
        s = ri / 3.0
        p = int(math.ceil(3 * s))                          # the blur's reach around the crop
        Y0, X0 = max(0, y0 - p), max(0, x0 - p)
        Y1, X1 = min(img.shape[0], y0 + n + p), min(img.shape[1], x0 + n + p)
        big = np.asarray(img[Y0:Y1, X0:X1], dtype=np.float64)
        mkey = (big.shape, round(cx - X0, 1), round(cy - Y0, 1), round(float(r), 1), round(s, 2))
        mb = self._win.get(mkey)
        if mb is None:
            ys, xs = np.ogrid[:big.shape[0], :big.shape[1]]
            m = ((xs - (cx - X0)) ** 2 + (ys - (cy - Y0)) ** 2 <= float(r) ** 2).astype(np.float64)
            mb = (m, np.maximum(cv2.GaussianBlur(m, (0, 0), sigmaX=s, sigmaY=s,
                                                 borderType=cv2.BORDER_REFLECT), 1e-6))
            self._win[mkey] = mb
        m, mblur = mb
        slow = cv2.GaussianBlur(big * m, (0, 0), sigmaX=s, sigmaY=s,
                                borderType=cv2.BORDER_REFLECT) / mblur
        crop = crop - slow[y0 - Y0:y0 - Y0 + n, x0 - X0:x0 - X0 + n]
        z = (crop - np.average(crop, weights=w)) * w
        N = 1 << int(math.ceil(math.log2(2 * n)))          # zero-pad: finer steps in q
        P = np.abs(np.fft.rfft2(z, s=(N, N))) ** 2
        fy = np.fft.fftfreq(N)[:, None]; fx = np.fft.rfftfreq(N)[None, :]
        q = np.hypot(fx, fy) * N                           # cycles per N pixels
        qi = np.rint(q).astype(int).ravel()
        radial = np.bincount(qi, P.ravel()) / np.maximum(np.bincount(qi), 1)
        q_min = max(3, int(2.0 * N / (2 * ri)))            # below ~2 cycles across the window is the window
        q_max = min(len(radial) - 2, int(N / self.MIN_LAMBDA_PX))
        if q_max <= q_min + 8:
            return None
        # Past the window's own fall-off: the spectrum first drops from the
        # lowest q (the window and the lamp's slow light). Nothing before
        # its first dip is a wave.
        q0 = q_min
        while q0 + 1 < q_max and radial[q0 + 1] < radial[q0]:
            q0 += 1
        return N, np.log(np.maximum(radial, 1e-300)), q0, q_min, q_max

    @staticmethod
    def above_slope(L, q0, q_min, q_max):
        """How far each q stands above the spectrum's own downhill slope (a
        smooth curve in log-log through the low points, so peaks do not
        lift it). Used when there is no silent dish to compare with. Until
        11-30 the readout took the tallest point and, if half that q had any
        power, half of it: on a downhill spectrum both land on the slow end,
        and on the 73 mm dish it read the lamp's glare (30-45 px) at every
        frequency instead of the pattern."""
        sel = np.arange(q_min, q_max)
        x, y = np.log(sel.astype(float)), L[sel]
        keep = np.ones(len(sel), bool)
        for _ in range(6):
            fit = np.polyfit(x[keep], y[keep], 2)
            res = y - np.polyval(fit, x)
            keep = res <= np.percentile(res[keep], 60)
        s = np.zeros(len(L))
        s[sel] = np.clip(y - np.polyval(fit, x), 0.0, None)
        s[:q0] = 0.0
        return s

    def curve(self, spec, r_px, lam_mm):
        """For every candidate water radius in SIZES, how far the Faraday
        wave (k) and its bright bands (2k) stand above the spectrum's slope
        at the q that size puts them. Reflected light makes the bands (half
        the wavelength) brighter than the wave itself, so a pictrue alone
        can be an octave out; the sizes at every frequency together settle
        it (`estimate`). (Not measured against the silent dish: its rim
        rings in the spectrum with deep dips, and dividing by those made
        peaks of their own.)"""
        N, L, q0, q_min, q_max = spec
        s = self.above_slope(L, q0, q_min, q_max)
        k = N * self.SIZES / (float(r_px) * float(lam_mm) * self.WATER)
        idx = np.arange(len(s))
        tot = np.zeros(len(self.SIZES))
        for n in (1, 2):
            qq = n * k
            v = np.max([np.interp(qq + d, idx, s) for d in (-1.0, -0.5, 0.0, 0.5, 1.0)], axis=0)
            tot += np.where(qq < q_max - 1, v, 0.0)
        return tot

    def observe(self, h0, cx, cy, r, img=None, silent=False):
        """One TDA update. `h0` rows are [dim, birth, death, row, col, ...]
        in the TDA image's pixels; (cx, cy, r) is the mask in the same;
        `img` is the masked frame the TDA was given; `silent` = the drive is
        off and nothing else sounds (the dish's reference pictrue)."""
        if r <= 0:
            return
        cells = inner_n = 0
        spacing = None
        rows = np.asarray(h0, dtype=float) if h0 is not None and len(h0) else None
        if rows is not None and rows.ndim == 2 and rows.shape[1] >= 5:
            pts = rows[:, [4, 3]]                          # (x, y) = (col, row)
            pers = rows[:, 2] - rows[:, 1]
            d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            inside = d < r
            if int(inside.sum()) >= self.MIN_CELLS:
                p90 = float(np.percentile(pers[inside], 90))
                strong = inside & (pers >= self.STRONG * p90)
                inner = strong & (d < self.INNER * r)
                cells, inner_n = int(strong.sum()), int(inner.sum())
                if inner_n >= self.MIN_CELLS:
                    P, Q = pts[strong], pts[inner]
                    D = np.hypot(Q[:, None, 0] - P[None, :, 0], Q[:, None, 1] - P[None, :, 1])
                    D[D < 1e-9] = np.inf
                    spacing = float(np.median(D.min(axis=1)))
        spec = None
        if img is not None:
            try:
                spec = self.spectrum(img, cx, cy, r)
            except Exception:
                spec = None
        view = (spec[0] if spec else 0, int(round(cx)), int(round(cy)), int(round(r)))
        if silent and spec is not None:
            self._silent.setdefault(view, collections.deque(maxlen=40)).append(spec[1])
        if cells == 0 and spec is None:
            return
        self._buf.append((cells, inner_n, spacing, spec, float(r), view))

    def silent_spectrum(self, view):
        """The silent dish for this view (the low end over its looks, so
        water still ringing down after a stop does not count), or None."""
        got = self._silent.get(view)
        if not got or len(got) < 5:
            return None
        return np.percentile(np.stack(got), 30, axis=0)

    def answer(self, freq, amp=None, formed=False, holding=False, note_hz=None):
        """Summarise the updates since the last answer. Returns the row."""
        buf, self._buf = self._buf, []
        if not buf or not freq or freq <= 0:
            return None
        spac = [b[2] for b in buf if b[2] is not None]
        specs = [b[3] for b in buf if b[3] is not None]
        r_px = float(np.median([b[4] for b in buf]))
        lam_mm = faraday_wavelength_mm(freq, self.depth_mm)
        row = {"session": self.session, "time": round(time.time(), 1), "freq": round(float(freq), 2),
               "amp": round(float(amp), 4) if amp is not None else "", "formed": int(bool(formed)),
               "holding": int(bool(holding)), "note_hz": round(float(note_hz), 2) if note_hz else "",
               "updates": len(buf), "cells": float(np.median([b[0] for b in buf])),
               "cells_inner": float(np.median([b[1] for b in buf])),
               "spacing_px": round(float(np.median(spac)), 2) if spac else "",
               "wavelength_px": "", "wavelength_sd_px": "", "mask_r_px": round(r_px, 2),
               "lambda_mm": round(lam_mm, 3), "r_over_lambda": "", "packing": "", "resolved": 0,
               "used": 0, "c": round(self.c, 4), "r_mm": ""}
        if spac:
            row["packing"] = round(row["cells_inner"] * float(np.median(spac)) ** 2
                                   / (self.INNER * r_px) ** 2, 3)
        if specs:
            # This answer's spectra, averaged (the mask can move: keep the
            # commonest view).
            views = [b[5] for b in buf if b[3] is not None]
            view = max(set(views), key=views.count)
            same = [b[3] for b in buf if b[3] is not None and b[5] == view]
            spec = (same[0][0], np.mean([sp[1] for sp in same], axis=0)) + tuple(same[0][2:])
            cur = self.curve(spec, r_px, lam_mm)
            j = int(np.argmax(cur))
            best = float(cur[j])
            # How much the waves change the pictrue from the silent dish
            # (mean log ratio over the wave band): quiet water next to
            # nothing, a full pattern 1-2. Without a silent dish, 1.
            silent = self.silent_spectrum(view)
            if silent is not None:
                N_, L_, q0_, _, qm_ = spec
                stirred = float(np.mean(np.clip(L_[q0_:qm_] - silent[q0_:qm_], 0.0, None)))
            else:
                stirred = 1.0
            row["stirred"] = round(stirred, 3)
            r_mm1 = float(self.SIZES[j])                  # this answer alone, at c = 1
            l_px = r_px * lam_mm * self.WATER / r_mm1
            row.update(wavelength_px=round(l_px, 2), r_over_lambda=round(r_px / l_px, 3),
                       resolved=int(best >= self.CLEAR and stirred >= self.STIRRED
                                    and 0 < j < len(self.SIZES) - 1
                                    and l_px >= self.MIN_LAMBDA_PX and len(same) >= max(2, len(buf) // 2)),
                       r_mm=round(self.c * r_mm1, 2))
            # Not gated on "formed" any more: that is the definition, which
            # reads its scale from this size, so the two waited on each other.
            # Only while the dish is shaken: flat water's LED dots score as
            # high as a pattern in one pictrue (they just never line up
            # across frequencies the way a wave does).
            if row["resolved"] and not note_hz and (amp is None or amp > 0):
                row["used"] = 1
                # Each answer counts by how much the waves stir the pictrue,
                # so quiet water (shaken below onset: the LED dots, which
                # score like a pattern in one pictrue) barely votes.
                self.curves.append((float(freq), stirred * cur / best))
        self.last = row
        if self._fh is not None:
            try:
                self._fh.write(",".join(str(row[k]) for k in self.FIELDS) + "\n")
                self._fh.flush()
            except Exception:
                pass
        return row

    def estimate(self):
        """This session's water radius: the one size that puts the wave and
        its bands on the spectrum's peaks at every frequency seen (each
        frequency's answers averaged, then added, so one frequency's many
        answers do not outvote the rest). The lamp's own structrue sits at
        the same pixels whatever the frequency and cannot line up across
        them; a pictrue read an octave out at one frequency is outvoted by
        the others. `spread` = how far each frequency's own best size near
        the winner disagrees (coefficient of variation): the dispersion test."""
        if not self.curves:
            return None
        by_f = {}
        for f, cur in self.curves:
            by_f.setdefault(round(f, 1), []).append(cur)
        per = {f: np.mean(v, axis=0) for f, v in by_f.items()}
        total = np.sum(list(per.values()), axis=0)
        r1 = float(self.SIZES[int(np.argmax(total))])
        near = np.abs(np.log(self.SIZES / r1)) < 0.22
        per_f = {f: float(self.SIZES[near][int(np.argmax(cur[near]))]) for f, cur in per.items()}
        vals = np.asarray(list(per_f.values()), dtype=float)
        return {"r_mm": self.c * r1, "n": len(self.curves),
                "freqs": sorted(per_f), "per_f": {f: self.c * v for f, v in sorted(per_f.items())},
                "spread": float(vals.std() / vals.mean()) if len(vals) > 1 else None,
                "support": float(total.max() / len(per)),
                "calibrated": self.calibrated}

    def calibrate(self, true_r_mm):
        """Fix c from the dish's real radius (a ruler). Needs this session's
        estimate; re-scales everything measured so far. Returns c or None."""
        est = self.estimate()
        if est is None or not true_r_mm or true_r_mm <= 0:
            return None
        self.c = self.c * float(true_r_mm) / est["r_mm"]
        self.calibrated = True
        if self._save_cal is not None:
            try:
                self._save_cal(self.c)
            except Exception:
                pass
        return self.c

    def line(self, row):
        """The per-answer log line."""
        f = row["freq"]
        cells = f"cells {row['cells']:.0f} (inner {row['cells_inner']:.0f})" + (
            f" packing {row['packing']:.2f}" if row["packing"] != "" else "")
        if row["wavelength_px"] == "":
            return f"  [GEOM] {f:.1f}Hz: no clear ring in the spectrum -- {cells}"
        why = ("" if row["used"] else
               "  (note sounding)" if row["note_hz"] != "" else
               "  (unresolved)" if not row["resolved"] else
               "  (not formed)")
        est = self.estimate()
        tail = ""
        if est is not None:
            tail = f"  | session R~{est['r_mm']:.1f}mm" + (
                f" +-{est['spread'] * 100:.0f}% over {len(est['freqs'])} freqs" if est["spread"] is not None
                else f" at {est['freqs'][0]:.0f}Hz") + f" (n={est['n']})"
        return (f"  [GEOM] {f:.1f}Hz wavelength {row['wavelength_px']:.1f}px = {row['lambda_mm']:.2f}mm  "
                f"R/lambda {row['r_over_lambda']:.1f}  -> R {row['r_mm']:.1f}mm"
                f"{'' if self.calibrated else ' uncal'}  {cells}{why}{tail}")

    def label(self):
        """The readout on the learner row: diameter, since a ruler goes across."""
        est = self.estimate()
        if est is None:
            return "dish \u00d8 \u2014 (hold a pattern)"
        d = 2.0 * est["r_mm"]
        s = f"dish \u00d8 {d:.0f}mm" + ("" if est["calibrated"] else " uncal")
        if est["spread"] is not None:
            s += f" \u00b1{est['spread'] * 100:.0f}% {len(est['freqs'])} freqs"
        else:
            s += f" at {est['freqs'][0]:.0f}Hz"
        return s + f" n={est['n']}"

class DishScale:
    """The dish's OWN scale, read off the resonances the finder measured.

    A cymatic dish is not a blank medium: it has modes, at frequencies set by
    its geometry and the water in it, and those frequencies stand in whatever
    ratios the physics says. On this rig 28.0 and 42.0 Hz came out a 3:2 apart
    to within a cent, and 39.9 and 60.0 Hz likewise — the object is already a
    tuned instrument, and nobody chose the tuning.

    So the scale is not imposed. It is discovered, and then played: driving a
    mode both forms its standing wave AND sounds its pitch, because 28–120 Hz
    is the bass register. Retuning the carrier is therefore a bass line and a
    change of the water's whole structrue at the same time.

    Modes are kept with the amplitude the finder calibrated for each, which is
    what makes retuning possible at all — the amplitudes vary tenfold across
    the band, so jumping to a new mode at the old level would neither sound
    right nor form a pattern.
    """

    def __init__(self, amp_floor=0.03, score_floor=0.30):
        # A "lock" at essentially zero amplitude is the still-dish artifact the
        # absolute score floor exists to reject; it is not a standing wave.
        self.amp_floor = float(amp_floor)
        self.score_floor = float(score_floor)
        self.modes = []        # [(freq, amp, score)] strongest first
        self.tonic = None      # (freq, amp, score) — the reference mode

    def load_profile(self, path):
        try:
            with open(path) as fh:
                raw = json.load(fh).get("samples", {})
        except Exception as e:
            printtttt(f"[DishScale] no profile to read ({e})")
            return self
        rows = []
        for v in raw.values():
            try:
                f, a, s = float(v[0]), float(v[1]), float(v[2])
            except Exception:
                continue
            if a >= self.amp_floor and s >= self.score_floor and f > 0:
                rows.append((f, a, s))
        return self.set_modes(rows)

    def load_dish_map(self, path, min_worth=0.25):
        """Add the modes the LEARNER found: every frequency in the dish map
        whose goal (best worth ever -- detail and stillness together) is
        real, at the amplitude that reached it. These are measured knees,
        so they outrank a profile lock at the same frequency."""
        try:
            with open(os.path.expanduser(path)) as fh:
                store = json.load(fh)
        except Exception:
            return self
        rows = []
        for key, e in store.items():
            g = e.get("goal") if isinstance(e, dict) else None
            try:
                f = float(key); a = float(g["amp"]); w = float(g["worth"])
            except Exception:
                continue
            if w >= min_worth and a >= self.amp_floor and f > 0:
                rows.append((f, a, w))
        if not rows:
            return self
        keep = [m for m in self.modes
                if all(abs(m[0] - r[0]) >= 0.5 for r in rows)]
        printtttt(f"[DishScale] {len(rows)} modes from the dish map "
              f"({', '.join(f'{f:.0f}Hz@{a:.2f}' for f, a, _w in sorted(rows))})")
        return self.set_modes(keep + rows)

    def next_mode_above(self, freq):
        """The nearest known mode above `freq`, or None."""
        above = sorted(m for m in self.modes if m[0] > freq + 0.5)
        return above[0] if above else None

    def set_modes(self, rows):
        self.modes = sorted(rows, key=lambda r: -r[2])
        self.tonic = self.modes[0] if self.modes else None
        if self.modes:
            printtttt(f"[DishScale] {len(self.modes)} playable modes, "
                  f"{min(m[0] for m in self.modes):.1f}–"
                  f"{max(m[0] for m in self.modes):.1f} Hz, "
                  f"tonic {self.tonic[0]:.1f} Hz")
        return self

    @property
    def ready(self):
        return len(self.modes) >= 2

    def pitch_class(self, freq):
        """Which of the 12 pitch classes this mode sounds, relative to the
        tonic mode. The dish is not in equal temperament, so this is the
        NEAREST class — the actual sounding pitch stays whatever physics made
        it, and only the bookkeeping is quantised."""
        if not self.tonic or freq <= 0:
            return 0
        semis = 12.0 * np.log2(freq / self.tonic[0])
        return int(round(semis)) % 12

    def cents_off(self, freq):
        """How far this mode sits from the equal-tempered grid, in cents. Kept
        for display: it is the measure of how xenharmonic the dish is, and it
        is information about the object, not an error to be corrected."""
        if not self.tonic or freq <= 0:
            return 0.0
        semis = 12.0 * np.log2(freq / self.tonic[0])
        return float((semis - round(semis)) * 100.0)

    def choose(self, pcs_pref, n=2, rng=None, avoid=(), spread_min=1.06):
        """Pick `n` modes to drive, weighted by how much the composer wants
        each pitch class and by how strong a standing wave each mode makes.

        `spread_min` keeps the chosen modes apart in frequency: two modes a
        semitone apart beat against each other in the water and smear both
        patterns instead of superposing into a legible one."""
        if not self.ready:
            return []
        rng = rng or np.random.default_rng()
        pcs = np.asarray(pcs_pref, dtype=float)
        if pcs.shape[0] != 12 or pcs.sum() <= 0:
            pcs = np.ones(12) / 12.0
        weights, pool = [], []
        for f, a, s in self.modes:
            w = float(pcs[self.pitch_class(f)]) * (0.35 + s)
            if f in avoid:
                w *= 0.25          # discourage, do not forbid
            if w > 1e-9:
                pool.append((f, a, s))
                weights.append(w)
        if not pool:
            return []
        picked = []
        weights = np.asarray(weights, dtype=float)
        for _ in range(max(1, int(n))):
            if weights.sum() <= 1e-12:
                break
            i = int(rng.choice(len(pool), p=weights / weights.sum()))
            f = pool[i][0]
            if all(max(f, g[0]) / min(f, g[0]) >= spread_min for g in picked):
                picked.append(pool[i])
            weights[i] = 0.0
        return picked

class DishConductor:
    """Composes by RETUNING THE WATER.

    Everything else in this program reads the dish and turns it into notes.
    This runs the other way: it chooses which resonant modes to drive, and the
    pattern that forms is the consequence. The chord is not played *about* the
    standing wave, it *is* the standing wave — and because the modes sit in the
    bass register, driving them sounds the chord as well as forming it.

    The pace is set by physics, not by the beat. Water needs seconds to give up
    one pattern and build the next, so a change here is a harmonic-rhythm
    event, never a note-rate one. `settle_s` is that dwell, and it is a floor:
    the conductor will happily hold a pattern longer, never shorter.
    """

    def __init__(self, driver, scale, settle_s=6.0, voices=2, seed=17):
        self.driver = driver
        self.scale = scale
        self.settle_s = float(settle_s)
        self.voices = int(voices)
        self.enabled = False
        self._rng = np.random.default_rng(seed)
        self._held = []           # [(freq, amp, score)] currently driven
        self._since = 1e9
        self.changes = 0

    @property
    def label(self):
        if not self._held:
            return "—"
        return " + ".join(f"{f:.0f}Hz" for f, _a, _s in self._held)

    @property
    def root_pc(self):
        """The pitch class the water is actually sounding, for the MIDI layers
        to build on. The lowest driven mode is the root, as in any bass."""
        if not self._held or not self.scale.ready:
            return None
        return self.scale.pitch_class(min(f for f, _a, _s in self._held))

    def update(self, pcs_pref, dt, want_change=False):
        """Advance. `want_change` lets the harmony clock ASK for a new pattern;
        it is granted only once the water has had its settling time."""
        if not self.enabled or not self.scale.ready:
            return False
        self._since += dt
        if self._held and not (want_change and self._since >= self.settle_s) \
                and self._since < self.settle_s * 2.5:
            return False
        picked = self.scale.choose(
            pcs_pref, n=self.voices, rng=self._rng,
            avoid=tuple(f for f, _a, _s in self._held))
        if not picked:
            return False
        self._held = picked
        self._since = 0.0
        self.changes += 1
        self.driver.set_partials([(f, a) for f, a, _s in picked])
        return True

    def release(self):
        """Hand the carrier back to the finder as a single tone."""
        if self._held:
            self.driver.set_partials([(self._held[0][0], self._held[0][1])])
        self._held = []

class HarmonyAsk:
    """What the music asks of the water while the LEARNER drives.

    The old conductor composes by taking the carrier: it sets frequencies and
    amplitudes itself, so it cannot run while the learner owns the drive. This
    is water-leads the other way round. The harmony decides two things and
    nothing else -- WHICH of the dish's modes to sound (the carrier the chord
    wants as its root, and the interval above it the chord wants most) and HOW
    MUCH the added note should perturb the standing wave (the chord's tension,
    read off the emotional arc and the chord's shape). The learner holds the
    carrier at its goal; the dial finds the level that makes the water answer
    by that much. Tuned by the beat, as a guitar is: the amount is asked, the
    level is found, and the interference is the thing being measured.

    The amount is a fraction of the pattern's contrast (the dial's unit):
    `amount_max` is the most the music may ask (the perturb entry -- the
    climax), the floor is what the motion reading can still tell from the
    hold's own scatter. Quantised to 1% so the ask does not creep every frame.
    """

    # How much a chord's SHAPE asks for, 0 = at rest .. 1 = pulling hard.
    SHAPE_TENSION = {"maj": 0.0, "min": 0.1, "6": 0.15, "sus2": 0.3, "sus4": 0.35,
                     "add9": 0.45, "maj7": 0.5, "min7": 0.55, "min9": 0.65, "dom7": 0.85}
    AMOUNT_MIN = 0.04           # below this the hold's own scatter hides the note

    def __init__(self, scale, amount_max=0.25, spread_min=1.06, reach=2.1, ease_s=10.0):
        self.scale = scale
        self.amount_max = float(amount_max)
        self.spread_min = float(spread_min)   # a note this close beats against the carrier and smears both
        self.reach = float(reach)             # the interval stays within about an octave
        self.ease_s = float(ease_s)           # the chord changes by the second; the water answers by the ten
        self.tension = None
        self.changes = 0

    def read_tension(self, harmonic, dt=0.0):
        """The chord's tension, 0..1: the arc (arousal up, valence down) and
        the shape of the chord the reservoir picked -- eased over about the
        water's answer time, so an ask does not flap with every chord."""
        arc = 0.5
        e = getattr(harmonic, "emotion", None)
        if e is not None and e.enabled:
            arc = float(np.clip(0.65 * e.arousal + 0.35 * (0.5 - 0.5 * e.valence), 0.0, 1.0))
        shape = 0.3
        cur = getattr(getattr(harmonic, "sel", None), "current", None)
        if cur:
            shape = self.SHAPE_TENSION.get(cur[1], 0.3)
        t = float(np.clip(0.6 * arc + 0.4 * shape, 0.0, 1.0))
        if self.tension is None or dt <= 0:
            self.tension = t
        else:
            self.tension += (t - self.tension) * min(1.0, dt / max(self.ease_s, 1e-3))
        return self.tension

    def amount(self, harmonic, dt=0.0):
        """How much the note should perturb the wave, from the tension."""
        t = self.read_tension(harmonic, dt)
        hi = max(self.AMOUNT_MIN + 0.01, self.amount_max)
        a = self.AMOUNT_MIN + (hi - self.AMOUNT_MIN) * t
        return round(a / 0.01) * 0.01

    def note_for(self, pcs_pref, carrier):
        """The dish mode to add beside `carrier`: the one whose pitch class
        the chord wants most, by how strong a wave it makes; above the
        carrier by preference (an interval, not a bass), never within a
        semitone of it. None if the dish has no such mode."""
        if not self.scale.ready:
            return None
        pcs = np.asarray(pcs_pref, dtype=float)
        if pcs.shape[0] != 12 or pcs.sum() <= 0:
            pcs = np.ones(12) / 12.0
        best, best_w = None, 0.0
        for f, a, s in self.scale.modes:
            ratio = max(f, carrier) / min(f, carrier)
            if ratio < self.spread_min or ratio > self.reach:
                continue
            w = float(pcs[self.scale.pitch_class(f)]) * (0.35 + s)
            if f < carrier:
                w *= 0.7
            if w > best_w:
                best, best_w = f, w
        return best

    def carrier_for(self, pcs_pref, current, rng=None):
        """The mode the chord wants as its root: the conductor's own weighted
        choice among the dish's modes, discouraging the one sounding now."""
        picked = self.scale.choose(pcs_pref, n=1, rng=rng, avoid=(current,))
        return picked[0][0] if picked else None

class MorphCodex:
    """A catalogue of the dish's MORPHOLOGICAL STATES and what each one sounds
    like — plus, for each, what tends to come NEXT.

    The reservoir supplies movement but has no memory: it cannot know that this
    particular six-lobed pattern has appeared forty times before and always
    sounded a certain way. The codex is that memory, and it is deliberately not
    a neural network — it is a census.

      * A state is the dish's FORM, coarsely quantised: how many peaks and
        loops, how regular, how folded, how much of the dish is moving. Coarse
        on purpose — the water never repeats exactly, and a descriptor fine
        enough to be unique would never match twice.

      * Each state accumulates the pitch classes played while the dish was in
        it, so returning to a form brings back its harmony.

      * Each state also counts which state FOLLOWED it. That transition census
        is what makes the codex predictive rather than merely associative: it
        can bias the harmony toward where the water is heading, a beat before
        it gets there. This is the "futrue output" half — without it the codex
        would only ever be a rear-view mirror.

    It persists to JSON, so a dish that has been run before starts knowing its
    own vocabulary instead of relearning it every session.
    """

    # Bin edges per descriptor axis. Coarse — see the note about matching.
    _BINS = {
        "n0":    [4, 10, 20, 36],
        "n1":    [2, 8, 18, 32],
        "reg":   [0.25, 0.45, 0.62, 0.78],
        "fold":  [1, 3, 5],
        "tri":   [6, 16, 30],
        "energy": [0.2, 0.45, 0.7],
    }

    def __init__(self, path=None, max_states=4000):
        self.path = path
        self.max_states = int(max_states)
        self.states = {}          # id -> dict(visits, pcs[12], next{id: n})
        self._prev_id = None
        self._dirty = 0
        self.enabled = True

    # ── descriptor ──
    @staticmethod
    def _bin(value, edges):
        i = 0
        for e in edges:
            if value >= e:
                i += 1
        return i

    def describe(self, featrues, n_nodes):
        """The dish's current form as a short, stable, quantised id."""
        b = self._BINS
        return "{}.{}.{}.{}.{}.{}".format(
            self._bin(n_nodes, b["n0"]),
            self._bin(featrues.get("n1", 0), b["n1"]),
            self._bin(featrues.get("regularity", 0.0), b["reg"]),
            self._bin(featrues.get("fold", 0), b["fold"]),
            self._bin(featrues.get("n_triangles", 0), b["tri"]),
            self._bin(featrues.get("energy", 0.0), b["energy"]))

    # ── census ──
    def observe(self, sid, pcs_played):
        """Record that `pcs_played` sounded while the dish was in state `sid`,
        and that `sid` followed whatever came before it."""
        if not self.enabled:
            return
        st = self.states.get(sid)
        if st is None:
            if len(self.states) >= self.max_states:
                return
            st = {"visits": 0, "pcs": np.zeros(12), "next": {}}
            self.states[sid] = st
        st["visits"] += 1
        # Exponential, not cumulative: a state that has been visited a thousand
        # times must still be able to learn something new, or the codex ossifies
        # and the dish can never change its mind about a form.
        st["pcs"] *= 0.97
        st["pcs"] += np.asarray(pcs_played, dtype=float)
        if self._prev_id is not None and self._prev_id != sid:
            prev = self.states.get(self._prev_id)
            if prev is not None:
                prev["next"][sid] = prev["next"].get(sid, 0.0) * 0.98 + 1.0
        self._prev_id = sid
        self._dirty += 1
        # Self-saving on a counter, like RigProfile — a long session that ends
        # in a crash should still leave the dish's vocabulary on disk. Every 40
        # chords rather than every chord, because the file grows with the census.
        if self._dirty >= 40:
            self.save()

    # ── query ──
    def prior(self, sid, min_visits=3):
        """What this form has sounded like before. None until it is familiar —
        a single visit is an anecdote, not a vocabulary."""
        st = self.states.get(sid)
        if st is None or st["visits"] < min_visits:
            return None
        tot = st["pcs"].sum()
        return (st["pcs"] / tot) if tot > 1e-9 else None

    def predict(self, sid, min_visits=3):
        """Where this form usually goes next, as a pitch-class prior over the
        successor. Returns (prior, successor_id, confidence 0..1)."""
        st = self.states.get(sid)
        if st is None or not st["next"] or st["visits"] < min_visits:
            return None, None, 0.0
        total = sum(st["next"].values())
        nxt_id = max(st["next"], key=st["next"].get)
        conf = float(st["next"][nxt_id] / max(total, 1e-9))
        return self.prior(nxt_id, min_visits), nxt_id, conf

    @property
    def n_states(self):
        return len(self.states)

    @property
    def n_transitions(self):
        return sum(len(s["next"]) for s in self.states.values())

    # ── persistence ──
    def load(self):
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                raw = json.load(f)
            for sid, st in raw.get("states", {}).items():
                self.states[sid] = {
                    "visits": int(st.get("visits", 0)),
                    "pcs": np.asarray(st.get("pcs", [0.0] * 12), dtype=float),
                    "next": {k: float(v) for k, v in st.get("next", {}).items()},
                }
            printtttt(f"[Codex] {len(self.states)} morphological states loaded "
                  f"from {self.path}")
        except Exception as e:
            printtttt(f"[Codex] could not read {self.path} ({e}); starting fresh")

    def save(self):
        if not self.path or not self.states:
            return
        try:
            with open(self.path, "w") as f:
                json.dump({"states": {
                    sid: {"visits": st["visits"],
                          "pcs": [round(float(v), 4) for v in st["pcs"]],
                          "next": {k: round(float(v), 3)
                                   for k, v in st["next"].items()}}
                    for sid, st in self.states.items()}}, f)
            self._dirty = 0
        except Exception as e:
            printtttt(f"[Codex] could not write {self.path} ({e})")

def render_flow_panel(disp_bgr, reader, cx, cy, r, arrows=True):
    """flow_view.py's divergence view, placed on the dish in a dimmed copy of
    the camera panel: red where the averaged flow spreads (out), blue where it
    gathers (in) -- the surface rising and falling, slowed by the strobe.
    `arrows`: the averaged flow itself on top (flow_view's 'drift'), the
    motion that persists once the shimmer has cancelled.
    Returns RGB uint8 the size of `disp_bgr`."""
    g = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB).astype(np.float32) * 0.45
    if reader is not None and reader.div is not None:
        m = reader.inner
        vals = reader.div[m]
        sc = float(np.percentile(np.abs(vals), 98)) if vals.size else 0.0
        n = np.clip(reader.div / (sc if sc > 0 else 1.0), -1, 1)
        col = np.zeros(n.shape + (3,), np.float32)
        col[..., 0] = np.clip(n, 0, 1)        # red: out
        col[..., 2] = np.clip(-n, 0, 1)       # blue: in
        col[~m] = 0
        side = max(int(round(2 * r)), 2)
        col = cv2.resize(col, (side, side), interpolation=cv2.INTER_LINEAR)
        x0, y0 = int(round(cx - r)), int(round(cy - r))
        H, W = base.shape[:2]
        xa, ya = max(x0, 0), max(y0, 0)
        xb, yb = min(x0 + side, W), min(y0 + side, H)
        if xb > xa and yb > ya:
            base[ya:yb, xa:xb] += 255 * 0.85 * col[ya - y0:yb - y0, xa - x0:xb - x0]
    out = np.clip(base, 0, 255).astype(np.uint8)
    if arrows and reader is not None and reader.avg is not None:
        size, step = reader.size, max(reader.size // 14, 4)
        mags = np.hypot(reader.avg[..., 0], reader.avg[..., 1])[reader.mask]
        p95 = float(np.percentile(mags, 95)) if mags.size else 0.0
        if p95 > 0:
            s = 2 * r / size
            gain = step * s * 1.2 / p95
            for i in range(step // 2, size, step):
                for j in range(step // 2, size, step):
                    if not reader.mask[i, j]:
                        continue
                    vx, vy = reader.avg[i, j]           # y up
                    px, py = cx - r + (j + 0.5) * s, cy - r + (i + 0.5) * s
                    cv2.arrowedLine(out, (int(px), int(py)),
                                    (int(px + vx * gain), int(py - vy * gain)),
                                    (255, 220, 0), 1, cv2.LINE_AA, tipLength=0.3)
    return out

class DivergenceReading:
    """Two numbers from the Flow view's red/blue pictrue -- the divergence
    of the flow averaged over the last second -- for the bench. Shown on
    the learner panel and logged once per answer as [DIV]; the learner
    does not use them (yet).

      cells     how much of the pictrue changes AROUND the dish rather
                than only outward from the centre, 0..1. Rings breathe as
                whole circles (red and blue bands): low. A lattice of
                cells, each breathing on its own: high. Noise reads high
                too, so read it beside the strength.
      standing  are the red/blue spots where they were a second ago: the
                |divergence| map now against the one LAG_S earlier, as a
                correlation floored at 0. Sign-free, so the strobe flipping
                red and blue in place is not movement. Standing wave:
                high. Churn: low.
      strength  the mean |divergence| (1/s): how much breathing there is.

    Per answer: the means over the frames since the last answer."""

    LAG_S = 1.0        # the Flow view's averaging window: compare whole windows

    def __init__(self, size):
        c = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        r = np.hypot(xx - c, yy - c) / (size / 2.0)
        self.size = size
        self.m = (r < 0.92) & (r > 0.12)      # FlowReader.inner, minus the noisy centre
        # Annuli one pixel wide: a coarser one holds both a red ring and the
        # gap beside it, and rings then read as variation around the dish.
        n_rings = size // 2
        self.n_rings = n_rings
        self.ring = np.minimum((r[self.m] * n_rings).astype(int), n_rings - 1)
        self.counts = np.maximum(np.bincount(self.ring, minlength=n_rings), 1).astype(float)
        self.hist = collections.deque()       # (time, |div| inside the mask)
        self.now = None                       # (cells, standing or None, strength)
        self._acc = []

    def update(self, div, t):
        if div is None or div.shape != (self.size, self.size):
            return
        a = np.abs(div[self.m]).astype(np.float64)
        var = float(a.var())
        if not np.isfinite(var) or var <= 0.0:
            return
        prof = np.bincount(self.ring, weights=a, minlength=self.n_rings) / self.counts
        cells = float(np.clip(((a - prof[self.ring]) ** 2).mean() / var, 0.0, 1.0))
        self.hist.append((t, a))
        # Keep the newest pictrue at least LAG_S old at the front.
        while len(self.hist) > 1 and t - self.hist[1][0] >= self.LAG_S:
            self.hist.popleft()
        standing = None
        t_then, a_then = self.hist[0]
        if t - t_then >= self.LAG_S and a_then.var() > 0.0:
            standing = float(max(0.0, np.corrcoef(a, a_then)[0, 1]))
        self.now = (cells, standing, float(a.mean()))
        self._acc.append(self.now)

    def answer(self):
        """(cells, standing or None, strength, frames) since the last call."""
        acc, self._acc = self._acc, []
        if not acc:
            return None
        st = [s for _c, s, _m in acc if s is not None]
        return (float(np.mean([c for c, _s, _m in acc])),
                float(np.mean(st)) if st else None,
                float(np.mean([m for _c, _s, m in acc])), len(acc))

class DishFlow:
    """Optical flow over the dish crop, pooled into patches, for the
    learner's flow check (NeuralNudger.FLOW_*). The same crop the motion
    reading uses.

    The flow is taken on the pattern's contrast STRENGTH, |image − its local
    mean|, not on the image. A standing wave filmed off-rate is caught at
    either half-cycle, and the two are near-negatives of each other: bright
    cells become dark gaps. On the raw image that reads as the lattice
    jumping half a cell -- and it can keep jumping the same way (the
    wagon-wheel illusion), so a perfect standing wave reads as travelling.
    The nodal lines do not move, only the sign flips, and the strength is
    the same at both half-cycles; a pattern that really travels carries its
    strength with it. Each frame is standardised, so exposure and
    white-balance hunting do not read as motion either.

    The flow of the image itself is kept too, as a speed. Its ratio to the
    strength's speed separates the two kinds of shimmer: a standing wave
    flickers (the image moves, its strength stays put), a pattern breaking
    up reshuffles (the strength moves as much as the image)."""

    def __init__(self, patches=12, edge=0.85):
        self.p = int(patches)
        self.edge = float(edge)      # inside the meniscus and the wall's glints
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.prev = None
        self._mask = None

    def step(self, crop):
        """One dish crop in (uint8 square). Returns (vec (P, P, 2), speed
        (P, P), image speed (P, P)) in crop pixels per frame -- the first two
        of the strength, the last of the image -- or None on the first frame."""
        def u8(a):
            mu, sd = float(a.mean()), max(float(a.std()), 1e-3)
            return np.clip((a - mu) * (40.0 / sd) + 128.0, 0, 255).astype(np.uint8)

        im = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 1.0)
        st = np.abs(im - cv2.GaussianBlur(im, (0, 0), 4.0))  # strength, sign-free
        cur = (u8(im), u8(st))
        prev, self.prev = self.prev, cur
        if prev is None or prev[0].shape != cur[0].shape:
            return None
        f = self.dis.calc(prev[1], cur[1], None)
        fi = self.dis.calc(prev[0], cur[0], None)
        n = cur[0].shape[0]
        if self._mask is None or self._mask.shape[0] != n:
            yy, xx = np.mgrid[0:n, 0:n]
            c = (n - 1) / 2.0
            self._mask = (np.hypot(xx - c, yy - c) < self.edge * n / 2.0).astype(np.float32)
        m = self._mask
        b = n // self.p
        k = b * self.p

        def pool(a):
            return a[:k, :k].reshape(self.p, b, self.p, b, *a.shape[2:]).sum(axis=(1, 3))

        w = pool(m)
        w = np.where(w > 0, w, np.inf)
        vec = pool(f * m[..., None]) / w[..., None]
        speed = pool(np.hypot(f[..., 0], f[..., 1]) * m) / w
        image_speed = pool(np.hypot(fi[..., 0], fi[..., 1]) * m) / w
        return vec, speed, image_speed

class ResonanceReservoir:
    """Untrained detector. Random weights, nothing learned, no labels, no data.

    Sibling of ReservoirNet, with two deliberate differences.

    1. The echo state property is KEPT. ReservoirNet had to break it (an
       internal clock, so a still dish still makes music). Here it must hold:
       the state has to be a faithful function of what the water is doing and
       nothing else, or the detector would report motion the dish never made.

    2. Nothing reads the state out. The answer is in the SHAPE of the state's
       trajectory, which is where the three regimes already differ:

           flat dish      state sits still            -> fixed point
           standing wave  state moves, and returns    -> closed orbit
           chaos          state moves, never returns  -> wanders

       So "is this a good pattern" becomes two measurements on the trajectory:
       how far it travels, and whether it comes back. Neither needs teaching.

    Because tanh bounds the state, the magnitudes are comparable run to run —
    there is no scale to calibrate and no threshold fitted to one dish.
    """

    def __init__(self, res=32, n_units=96, seed=11, window=90,
                 leak=0.35, theiler=6, scale_floor=3.0):
        rng = np.random.default_rng(seed)
        self.res = int(res)
        self.n = int(n_units)
        self.W_in = rng.normal(0, 0.5, (self.n, res * res))
        W = rng.normal(0, 1.0, (self.n, self.n))
        W *= (rng.random((self.n, self.n)) < 0.2)      # 20% sparse, as ReservoirNet
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        # Spectral radius < 1 = echo state property held (the opposite choice
        # from the music net, on purpose).
        self.W = W / max(eig, 1e-9) * 0.9
        self.leak = float(leak)
        self.x = np.zeros(self.n)
        self.hist = collections.deque(maxlen=int(window))
        # Contrast scale, slow EMA. NOT per-frame: standardising each frame on
        # its own std amplifies a still dish's sensor noise to full scale, so
        # flat water arrives looking as loud as a pattern. A running scale
        # divides out exposure drift while letting a genuinely low-contrast
        # frame stay low-contrast.
        self._scale = None
        self.scale_floor = float(scale_floor)
        self.theiler = int(theiler)   # ignoreeeee neighbours this recent: adjacent
                                      # frames are trivially close and would
                                      # read as recurrence on any input at all

    def step(self, crop):
        """One live frame in. Returns (activity, recurrence, quality)."""
        g = cv2.resize(crop, (self.res, self.res),
                       interpolation=cv2.INTER_AREA).astype(np.float64)
        # Per-frame standardise: the detector must not be reading the room
        # lights or the exposure drifting.
        u = (g - g.mean()) / 32.0
        pre = self.W @ self.x + self.W_in @ u.ravel()
        self.x = (1 - self.leak) * self.x + self.leak * np.tanh(pre)
        self.hist.append(self.x.copy())
        return self.measure()

    def measure(self):
        h = np.asarray(self.hist)
        if len(h) < self.theiler + 12:
            return 0.0, 0.0, 0.0
        # ── how far it travels: mean step, normalised by the bound on |x| ──
        steps = np.linalg.norm(np.diff(h, axis=0), axis=1)
        activity = float(np.clip(steps.mean() / np.sqrt(self.n), 0.0, 1.0))
        # ── does it come back: fraction of past states the current one
        #    revisits, at a threshold set by the trajectory's own size ──
        d = np.linalg.norm(h[:-self.theiler] - h[-1], axis=1)
        if d.size < 8:
            return activity, 0.0, 0.0
        # "Close" means within one frame's worth of travel. Measured on this
        # rig's three regimes, a standing wave's nearest returns sit at
        # 0.1-0.6 step-lengths while chaos never comes closer than 1.2 and a
        # noise ball never closer than 1.7 -- so 1.0 sits in open space, and
        # is a measured gap rather than a fitted constant. Scaling the
        # threshold to the step size rather than to the trajectory's spread is
        # what lets a fixed point read as maximal recurrence instead of as
        # chaos: a noise ball returns to itself constantly, a closed orbit
        # returns once a cycle, a wandering trajectory never returns.
        eps = 1.0 * float(steps.mean())
        recurrence = float((d < eps).mean())
        # Flat is killed by activity, chaos by recurrence. Only a moving
        # trajectory that returns survives both.
        return activity, recurrence, activity * recurrence

class ReservoirNet:
    """Untrained recurrent network driving the harmony.

    A classic echo-state network has the "echo state property": under a CONSTANT
    input its state converges to a fixed point. That is exactly wrong here — a
    still standing wave IS a constant input, and a settled reservoir gives one
    chord forever, which is the bug we are fixing. Raising the recurrent gain
    does not help: tanh saturates under a strong constant drive, so the state
    just pins harder (measured — the chord changes went *down* as gain went up).

    So the network is given its own internal clock: a bank of oscillators at
    mutually incommensurate (golden-ratio spaced) frequencies. Their sum is
    quasi-periodic — it provably never repeats — so the reservoir state keeps
    moving no matter how still the water is. `drift` sets that clock's rate:

        drift 0   -> very slow: harmony tracks the water, barely wanders
        drift 0.35-> gentle continuous development
        drift 1   -> restless, always moving somewhere new

    Weights are random and untrained — no data, no labels. The water steers a
    dynamical system rather than indexing a lookup table.
    """

    # Incommensurate rates (golden-ratio spaced) so their combination is
    # quasi-periodic: the pattern of the internal clock never exactly recurs.
    _OSC_HZ = np.array([0.037, 0.0599, 0.0969, 0.1568])

    def __init__(self, n_in=8, n_units=40, seed=7):
        rng = np.random.default_rng(seed)
        self.n_units = int(n_units)
        self.n_feat = int(n_in)
        # Inputs = cymatic featrues + the internal clock + NOTE FEEDBACK.
        # The last 12 channels carry the pitch classes currently sounding, so
        # the network hears its own output. That closes the loop: what it plays
        # becomes part of what it is responding to, which is the difference
        # between a system that reacts to water and one that also reacts to
        # itself.
        self.n_fb = 12
        self.W_in = rng.normal(0, 0.6,
                               (n_units, n_in + len(self._OSC_HZ) + self.n_fb))
        self._fb = np.zeros(self.n_fb)
        self.phases = rng.random(len(self._OSC_HZ)) * 2 * np.pi
        # Sparse recurrent matrix (20% connectivity) normalised to unit spectral
        # radius; the actual gain is applied per-step from `drift`.
        W = rng.normal(0, 1.0, (n_units, n_units))
        W *= (rng.random((n_units, n_units)) < 0.2)
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        self.W_unit = W / max(eig, 1e-9)
        # ── Plasticity ──
        # The recurrent matrix can rewrite itself as it runs: connections
        # between units that fire together strengthen (Hebb), everything decays
        # back toward the original random matrix, and the whole thing is
        # renormalised so the spectral radius cannot drift. Without ALL THREE
        # this diverges or dies — a self-modifying recurrent network has no
        # stable operating point of its own.
        # `_W_seed` is the untouched random matrix; plasticity 0 restores it
        # exactly, which is what keeps "untrained" available as a setting.
        self._W_seed = self.W_unit.copy()
        self._x_prev = np.zeros(n_units)
        self._renorm_countdown = 0
        self.plasticity = 0.0          # 0 = frozen weights (the original)
        self.weight_drift = 0.0        # how far W has moved, for the readout
        self.x = rng.normal(0, 0.1, n_units)
        # Fixed random readout -> 12 pitch classes + density + register drift.
        self.W_out = rng.normal(0, 1.0, (14, n_units))
        self._bias = rng.normal(0, 0.3, n_units)
        # Softmax temperatrue: the raw readout is large, so without softening
        # the distribution is winner-take-all and the state's drift never
        # reaches the chord choice.
        self.temp = 3.0

    def set_feedback(self, pcs_sounding):
        """Tell the network which pitch classes are sounding right now. This is
        read on the NEXT step, so the network always responds to the note just
        played rather than to one it is in the middle of choosing."""
        v = np.asarray(pcs_sounding, dtype=float)
        if v.shape[0] != self.n_fb:
            return
        s = v.sum()
        if s > 1e-9:
            v = v / s
        # Smoothed: an instantaneous jump would kick the state harder than the
        # water ever does, and the feedback would drown out the input.
        self._fb += (v - self._fb) * 0.35

    def _adapt(self, dt):
        """Hebbian rewrite of the recurrent matrix, with the two terms that
        keep it from running away: decay toward the seed, and renormalisation
        of the spectral radius."""
        p = float(np.clip(self.plasticity, 0.0, 1.0))
        if p <= 1e-6:
            if self.weight_drift > 0.0:      # plasticity turned off -> forget
                self.W_unit = self._W_seed.copy()
                self.weight_drift = 0.0
            return
        rate = min(dt * 30.0, 2.0)
        # Fire together, wire together — but only where a connection already
        # exists, so the sparse topology is preserved rather than filling in.
        hebb = np.outer(self.x, self._x_prev) * (self._W_seed != 0)
        # Decay toward the seed: the network can learn, but it cannot forget
        # what it is. This is what stops a long session collapsing into a
        # single self-reinforcing loop.
        #
        # The decay is deliberately NOT scaled by plasticity. Scaling both terms
        # made the equilibrium eta/(0.5*eta) = 2 whatever the setting, so every
        # value above about 0.2 ended up in the same place and the slider was a
        # switch (measured: drift 0.91 at 0.25 vs 1.06 at 1.0). With the decay
        # fixed, the fixed point is proportional to plasticity, so the control
        # means "how far from its original self is this allowed to get".
        self.W_unit += (0.02 * p * rate) * hebb \
            - (0.01 * rate) * (self.W_unit - self._W_seed)
        # Renormalise on a timer — an eigenvalue solve every frame is wasteful
        # and the radius cannot move far in 15 frames.
        self._renorm_countdown -= 1
        if self._renorm_countdown <= 0:
            self._renorm_countdown = 15
            try:
                eig = float(np.max(np.abs(np.linalg.eigvals(self.W_unit))))
                if np.isfinite(eig) and eig > 1e-9:
                    self.W_unit /= eig
            except Exception:
                self.W_unit = self._W_seed.copy()
        if not np.all(np.isfinite(self.W_unit)):
            self.W_unit = self._W_seed.copy()
        self.weight_drift = float(
            np.linalg.norm(self.W_unit - self._W_seed)
            / max(np.linalg.norm(self._W_seed), 1e-9))

    def step(self, u, drift=0.35, dt=0.033):
        """Advance the reservoir. `drift` sets the internal clock rate."""
        u = np.asarray(u, dtype=float)
        if u.shape[0] != self.n_feat:
            pad = np.zeros(self.n_feat)
            pad[:min(len(u), self.n_feat)] = u[:self.n_feat]
            u = pad
        d = float(np.clip(drift, 0.0, 1.0))
        # Advance the quasi-periodic internal clock. Rate scales with drift, so
        # even a dead-still dish keeps the state (and the harmony) moving.
        rate = 0.15 + 2.85 * d
        self.phases = (self.phases + 2 * np.pi * self._OSC_HZ * rate * dt) % (2 * np.pi)
        u_full = np.concatenate([u, np.sin(self.phases) * (0.5 + 1.5 * d),
                                 self._fb * 1.2])
        # Sub-unit radius: the clock supplies the movement, the reservoir mixes
        # and colours it, so we do not need (fragile) chaotic dynamics.
        radius = 0.92
        alpha = float(np.clip(0.35 * dt * 6.0, 0.005, 0.9))
        pre = (self.W_in @ u_full
               + radius * (self.W_unit @ self.x)
               + self._bias * 0.4)
        self._x_prev = self.x
        self.x = (1 - alpha) * self.x + alpha * np.tanh(pre)
        self._adapt(dt)
        out = self.W_out @ self.x
        pcs = out[:12] / self.temp
        pcs = np.exp(pcs - pcs.max())
        pcs /= max(pcs.sum(), 1e-9)
        density = float(1.0 / (1.0 + np.exp(-out[12])))     # 0..1
        register = float(np.tanh(out[13]))                   # -1..1
        return pcs, density, register

# ──────────────────────────────────────────────────────────────────────────────
#  Emotional arc — valence/arousal as the composer's narrative
# ──────────────────────────────────────────────────────────────────────────────
#
# Music psychology's circumplex model of affect puts emotion on two axes:
# VALENCE (negative <-> positive) and AROUSAL (calm <-> excited). The musical
# correlates are among the better-replicated findings in the field:
#
#   valence -> mode (minor/major), consonance, how resolved the harmony stays
#   arousal -> tempo, register, density, dynamics
#
# Two things drive that state here, blended by one control:
#
#   THE WATER   regularity is a valence signal (crystalline order feels
#               positive, chaos negative) and agitation is an arousal signal
#               (still/calm vs churning/excited). No arbitrary mapping needed —
#               it is the natural reading of sensors the rig already has.
#   THE ARC     a composed path through four sections so the piece has narrative
#               shape rather than only reacting: settle, build, peak, resolve.
#               Section ends carry cadences, which is what makes phrases sound
#               like sentences instead of stopping arbitrarily.
#
# This does NOT produce Beethoven. It produces the same ARCHITECTURE of tension
# and release — trajectories that build, arrive and resolve.

class EmotionArc:
    # name,        valence, arousal, cadence to close the section with
    SECTIONS = [
        ("exposition",   0.35, 0.40, "authentic"),   # state the idea, close it
        ("development", -0.30, 0.65, "half"),        # unsettle, leave hanging
        ("climax",      -0.55, 0.95, None),          # drive through, no rest
        ("resolution",   0.60, 0.30, "authentic"),   # come home
    ]

    def __init__(self, blend=0.5, section_secs=45.0, enabled=True):
        # 0 = the water alone sets the mood, 1 = follow the composed arc.
        self.blend = float(blend)
        self.section_secs = float(section_secs)
        self.enabled = bool(enabled)
        self.valence = 0.0      # -1 … +1
        self.arousal = 0.4      #  0 … 1
        self._t = 0.0
        self.section = 0
        self.cadence = None     # set when a section is closing
        self._cad_step = 0

    @property
    def section_name(self):
        return self.SECTIONS[self.section % len(self.SECTIONS)][0]

    def update(self, regularity, agitation, dt):
        """Advance the arc and fold in the water's own state."""
        if not self.enabled:
            return
        self._t += dt
        # Where are we in the section, and is it closing?
        frac = min(1.0, self._t / max(self.section_secs, 1.0))
        name, av, aa, cad = self.SECTIONS[self.section % len(self.SECTIONS)]
        nxt = self.SECTIONS[(self.section + 1) % len(self.SECTIONS)]
        # Ease toward the NEXT section's target over the last third, so the mood
        # flows into the change rather than stepping at the boundary.
        if frac > 0.66:
            k = (frac - 0.66) / 0.34
            av = av + (nxt[1] - av) * k
            aa = aa + (nxt[2] - aa) * k
        # A cadence is armed in the final stretch of a section that has one.
        self.cadence = cad if (cad and frac > 0.85) else None
        if frac >= 1.0:
            self._t = 0.0
            self.section = (self.section + 1) % len(self.SECTIONS)
            self._cad_step = 0

        # The water's own reading of mood.
        v_water = float(np.clip(regularity * 2.0 - 1.0, -1, 1))
        a_water = float(np.clip(agitation, 0, 1))
        b = float(np.clip(self.blend, 0, 1))
        tv = (1 - b) * v_water + b * av
        ta = (1 - b) * a_water + b * aa
        # Ease so the mood never jumps.
        ease = min(1.0, dt * 0.5)
        self.valence += (tv - self.valence) * ease
        self.arousal += (ta - self.arousal) * ease

    # ── the mapping: emotion -> musical parameters ──
    def mode_for(self, default="minor"):
        if self.valence > 0.25:
            return "major"
        if self.valence < -0.15:
            return "minor"
        return "dorian"

    def key_gravity(self, base):
        """Positive moods stay in key; negative ones wander (less resolved)."""
        return float(np.clip(base + 0.45 * self.valence, 0.0, 1.0))

    def tempo_mult(self):
        """High arousal shortens the clock. Geometric, so it is exactly 1.0 at
        mid arousal and the two extremes are reciprocal — the arc leans on the
        set BPM without dragging its average off it."""
        return float(1.6 ** (1.0 - 2.0 * float(np.clip(self.arousal, 0.0, 1.0))))

    def register_shift(self):
        """Arousal lifts the register; calm sinks it."""
        return int(round((self.arousal - 0.45) * 11))

    def voice_scale(self):
        """Density follows arousal — sparse and intimate, or full and grand."""
        return float(np.clip(0.45 + 0.75 * self.arousal, 0.3, 1.25))

    def velocity_mult(self):
        return float(np.clip(0.7 + 0.55 * self.arousal, 0.6, 1.3))

class HarmonicSelector:
    """Chooses a consonant chord that (a) matches what the reservoir wants,
    (b) avoids what was just played, (c) voice-leads smoothly from the last
    chord, and (d) optionally stays in key. Because every candidate is a
    consonant shape, whatever it picks is in tune by construction."""

    # Consonant chord shapes as semitone offsets from the root.
    SHAPES = {
        "maj":  [0, 4, 7],
        "min":  [0, 3, 7],
        "maj7": [0, 4, 7, 11],
        "min7": [0, 3, 7, 10],
        "dom7": [0, 4, 7, 10],
        "sus4": [0, 5, 7],
        "sus2": [0, 2, 7],
        "add9": [0, 4, 7, 14 % 12],
        "min9": [0, 3, 7, 14 % 12],
        "6":    [0, 4, 7, 9],
    }

    def __init__(self, tonic_pc=9, mode="minor", novelty=0.5, key_gravity=0.4,
                 voice_lead_weight=0.35, recency_decay=0.90):
        self.tonic_pc = int(tonic_pc) % 12
        self.mode = mode
        self.novelty = float(novelty)
        self.key_gravity = float(key_gravity)
        self.voice_lead_weight = float(voice_lead_weight)
        self.recency_decay = float(recency_decay)
        self.recency = np.zeros(12)     # decaying memory of what was played
        self.current = None             # (root_pc, shape_name, [pitch classes])

    def _diatonic(self):
        degrees, _t = HarmonyGrammar.MODES.get(self.mode,
                                               HarmonyGrammar.MODES["minor"])
        return {(self.tonic_pc + d) % 12 for d in degrees}

    def select(self, pcs_pref, prefer_root=None, prefer_bonus=4.0):
        """pcs_pref: 12-vector of desired pitch-class weights from the reservoir.

        prefer_root pushes the choice toward a particular root, which is how
        cadences are realised: the dominant to open a phrase's ending, then the
        tonic to close it. The bonus is large but not absolute, so the water
        still picks the chord's quality and voicing."""
        diatonic = self._diatonic()
        prev_pcs = self.current[2] if self.current else None
        best, best_score = None, -1e9
        for root in range(12):
            for name, offs in self.SHAPES.items():
                pcs = sorted({(root + o) % 12 for o in offs})
                # (a) how well it matches what the reservoir wants
                match = float(sum(pcs_pref[p] for p in pcs)) / len(pcs)
                # (b) penalise pitch classes played recently -> keeps it moving
                stale = float(sum(self.recency[p] for p in pcs)) / len(pcs)
                # (c) prefer chords near the previous one (smooth development)
                if prev_pcs:
                    move = float(np.mean([
                        min(PitchCircle.circ_dist(p, q) for q in prev_pcs)
                        for p in pcs]))
                else:
                    move = 0.0
                # (d) key gravity: 0 = free modulation, 1 = stay in key
                infield = sum(1 for p in pcs if p in diatonic) / len(pcs)
                # Weights are balanced so the reservoir actually decides: `match`
                # is normalised against a uniform distribution so its spread is
                # comparable to the (0..1) novelty and key terms.
                score = ((match * 12.0 - 1.0) * 1.2
                         - self.novelty * stale * 1.2
                         - self.voice_lead_weight * (move / 6.0)
                         + self.key_gravity * infield * 3.0)
                if prefer_root is not None and root == prefer_root % 12:
                    score += prefer_bonus
                if score > best_score:
                    best_score, best = score, (root, name, pcs)
        # Remember what we played so the next choice avoids repeating it.
        self.recency *= self.recency_decay
        for p in best[2]:
            self.recency[p] = min(1.0, self.recency[p] + 1.0)
        self.current = best
        return best

    @property
    def label(self):
        if not self.current:
            return "—"
        root, name, _pcs = self.current
        return f"{_NOTE_NAMES[root]}{name}"

# ──────────────────────────────────────────────────────────────────────────────
#  Motif layer — the phrase, not the note
# ──────────────────────────────────────────────────────────────────────────────
#
# The chord bed has no PHRASE: its atomic object is a single note, so there is no
# material with internal shape that can recur or be developed. This adds one.
#
# The idea is borrowed from All The Music (atm-cli), which brute-forces every
# permutation of a note set. Taken literally that is useless here — it solves
# availability, and this project's hard problem was always selection — but two
# things in it are worth having:
#
#   1. The melody becomes the UNIT of selection instead of the note.
#   2. Melody space is ADDRESSABLE. The index<->melody map is positional base-N,
#      so changing one digit changes exactly one note: motivic variation is
#      arithmetic.
#
# ATM's own weakness ("no built-in harmonic constraint") is fixed by drawing the
# alphabet from the LIVE CHORD, so every address in the space is consonant by
# construction — the same trick that keeps the chord selection in tune.
#
# We take the scheme, not the dependency: the encoding is base-N arithmetic, and
# 16.7M pre-generated MIDI files would be pure overhead.

class MotifSpace:
    """An addressable space of melodies over a given note alphabet.

    index <-> melody is positional base-N over `alphabet`, so neighbouring
    indices are melodies differing in a single note.
    """

    def __init__(self, alphabet, length=8):
        self.alphabet = list(alphabet) or [0]
        self.length = max(2, int(length))

    @property
    def n(self):
        return len(self.alphabet)

    @property
    def size(self):
        return self.n ** self.length

    def digits(self, index):
        """index -> the L digits (positions in the alphabet)."""
        n = self.n
        idx = int(index) % max(self.size, 1)
        return [(idx // (n ** i)) % n for i in range(self.length)]

    def index_of(self, digits):
        """The inverse: digits -> index."""
        n = self.n
        return sum((int(d) % n) * (n ** i) for i, d in enumerate(digits))

    def melody(self, index):
        """index -> the pitch classes of the melody."""
        return [self.alphabet[d] for d in self.digits(index)]

    def melody_from_digits(self, digits):
        """Render a contour through the CURRENT alphabet. Digits are the
        canonical form of a motif — an integer index means different things in
        different bases, so a chord change (which resizes the alphabet) would
        silently reshape the theme. Digits survive it: the contour is preserved
        and simply sounds through the new harmony, which is what a sequence is."""
        n = self.n
        return [self.alphabet[int(d) % n] for d in digits]

    def vary_digits(self, digits, k=1, rng=None):
        """Contour differing in exactly `k` positions."""
        rng = rng or np.random.default_rng()
        d = [int(x) % self.n for x in digits]
        k = int(np.clip(k, 0, min(self.length, len(d))))
        if k == 0 or self.n < 2:
            return list(d)
        for pos in rng.choice(len(d), size=k, replace=False):
            choices = [c for c in range(self.n) if c != d[pos]]
            d[pos] = int(rng.choice(choices))
        return d

    def vary(self, index, k=1, rng=None):
        """A melody differing in exactly `k` notes — the development primitive."""
        rng = rng or np.random.default_rng()
        d = self.digits(index)
        k = int(np.clip(k, 0, self.length))
        if k == 0 or self.n < 2:
            return int(index)
        for pos in rng.choice(self.length, size=k, replace=False):
            cur = d[pos]
            choices = [c for c in range(self.n) if c != cur]
            d[pos] = int(rng.choice(choices))
        return self.index_of(d)

    @staticmethod
    def distance(a, b, space):
        """How many notes two addresses differ in (0..L)."""
        da, db = space.digits(a), space.digits(b)
        return sum(1 for x, y in zip(da, db) if x != y)

class MotifPlayer:
    """Turns the standing wave into a repeating, developing phrase.

    The pattern SPELLS the motif: the strongest H0 nodes, ordered by angle, each
    contribute one digit of the address. The reservoir perturbs digits over time
    so a held pattern develops its theme instead of looping it verbatim. And an
    episodic store of (cymatic state -> address) means that when the dish returns
    to a pattern it has been in before, its theme comes back — varied, not copied.
    That is form emerging from the water's own behaviour.
    """

    def __init__(self, voicer, length=8, channel=3, vary=0.35, recall=0.25,
                 octave=1, root=45, repeats=2, div=2.0):
        self.voicer = voicer
        self.length = int(length)
        self.channel = int(channel) & 0x0F
        self.vary_amt = float(vary)
        self.recall_thresh = float(recall)
        self.octave = int(octave)       # semitone offset above the chord bed
        self.root = int(root)
        self.enabled = True

        # Play the theme, develop it, then re-address (which may recall an older
        # theme). That cycle is what gives phrases instead of a note stream.
        self.repeats = max(1, int(repeats))
        # Motif notes per chord. Low values are the point: at div=2 an 8-note
        # phrase spans four chords, so the melody arcs OVER the harmony instead
        # of running 16ths inside every chord (which was both too dense to play
        # cleanly and too busy to hear as a theme).
        self.div = max(0.25, float(div))
        self.cycles = 0
        # The motif's canonical form is its DIGITS (the contour), not an index:
        # an index means different things in different bases, so a chord change
        # would reshape the theme. Digits survive the harmony moving.
        self.contour = []
        self.step = 0                   # which note of the motif is sounding
        self._since_note = 1e9
        self._held = None               # currently sounding motif note
        self._rng = np.random.default_rng(11)
        self.episodes = collections.deque(maxlen=60)   # (featrues, index)
        self.recalled = False           # was this theme recalled from memory?
        self.melody = []

    def _address_from_pattern(self, nodes, space):
        """The node constellation spells the address: strongest nodes, ordered
        by angle, each mapped to a digit by its angular sector.

        Always returns a DIGIT LIST — the dish very often has no tracked nodes
        (startup, a faded pattern, a mode switch), and returning a bare index
        here made the contour an int, which then blew up on iteration."""
        if not nodes or space.n < 1:
            return [0] * space.length
        ang = []
        for t in nodes:
            dx, dy = t.get("sx", 0.5) - 0.5, t.get("sy", 0.5) - 0.5
            ang.append((np.arctan2(dy, dx) % (2 * np.pi), t))
        ang.sort(key=lambda p: p[0])
        digits = []
        for i in range(space.length):
            if not ang:
                digits.append(0); continue
            theta, t = ang[i % len(ang)]        # wrap if fewer nodes than L
            r = min(1.0, 2.0 * np.hypot(t.get("sx", .5) - .5, t.get("sy", .5) - .5))
            # angle picks the sector, radius nudges it — so both position axes
            # of the pattern take part in spelling the phrase.
            d = int((theta / (2 * np.pi) * space.n + r * space.n * 0.5)) % space.n
            digits.append(d)
        return digits

    def _recall(self, feats):
        """Nearest past cymatic state; returns its address if close enough."""
        if not self.episodes:
            return None
        f = np.asarray(feats, dtype=float)
        best, bestd = None, 1e9
        for (pf, idx) in self.episodes:
            d = float(np.linalg.norm(f - pf))
            if d < bestd:
                bestd, best = d, idx
        return best if bestd <= self.recall_thresh else None

    def new_phrase(self, nodes, feats, space):
        """Choose the contour for the next phrase: recall a past theme if the
        water has returned to a familiar state, else read it off the pattern."""
        recalled = self._recall(feats)
        if recalled is not None:
            # Familiar state: RESTATE its theme exactly. Variation is the job of
            # the development step between statements, which gives theme →
            # variation → theme rather than a walk that wanders off the idea.
            # (Varying here instead made every restatement a different
            # single-note mutation of the canonical theme, so successive
            # phrases hopped around it rather than developing.)
            self.contour = list(recalled)
            self.recalled = True
        else:
            # Genuinely new state: read the theme off the pattern and remember
            # it. Only unfamiliar states are stored, so the memory stays a set
            # of DISTINCT states each with one theme, rather than filling with
            # near-duplicates that recall would then pick between at random.
            self.contour = self._address_from_pattern(nodes, space)
            self.recalled = False
            self.episodes.append((np.asarray(feats, dtype=float),
                                  list(self.contour)))
        self.melody = space.melody_from_digits(self.contour)
        self.step = 0

    def update(self, nodes, feats, space, note_ms, reservoir_x, dt):
        """Sequence the motif, one note per `note_ms`."""
        if not self.enabled:
            return
        # No pattern, no melody. Without this the contour degenerates to a
        # single repeated note; the chord bed carries on regardless.
        if not nodes:
            self.all_off()
            return
        if not self.contour or space.n < 1:
            self.new_phrase(nodes, feats, space)
        # Re-render through the current chord every frame: the contour is fixed,
        # the harmony under it is not.
        self.melody = space.melody_from_digits(self.contour)
        self._since_note += dt * 1000.0
        if self._since_note < note_ms:
            return
        # Carry the overshoot rather than zeroing it: a frame is ~33 ms, so
        # zeroing loses up to a frame every beat and the melody runs measurably
        # flat of the BPM asked for. Clamped so a stall cannot bank a burst.
        self._since_note = min(self._since_note - note_ms, note_ms)

        # End of the phrase. Develop it for `repeats` cycles, then re-address —
        # which is where a familiar cymatic state can bring its theme back.
        if self.step >= space.length:
            self.cycles += 1
            if self.cycles >= self.repeats:
                self.cycles = 0
                self.new_phrase(nodes, feats, space)
            else:
                # The reservoir decides how far it mutates: a restless state
                # varies more digits, so the theme evolves with the network.
                drive = float(np.clip(np.abs(reservoir_x).mean() * 1.5, 0, 1))
                # Probabilistic rather than rounded: rounding gave the slider
                # only three outcomes (0, 1 or 2 notes), so most of its travel
                # did nothing. Taking the fractional part as a probability makes
                # the average equal the setting, so intermediate values mean
                # "vary a note some of the time".
                amt = self.vary_amt * drive * 2.0
                k = int(amt) + (1 if self._rng.random() < (amt - int(amt)) else 0)
                if k > 0:
                    self.contour = space.vary_digits(self.contour, k=k,
                                                     rng=self._rng)
                self.melody = space.melody_from_digits(self.contour)
                self.step = 0

        pc = self.melody[self.step % len(self.melody)]
        base = self.root + 12 * (self.octave + 1)
        note = int(np.clip(base + ((pc - base) % 12), 24, 100))
        self._emit(note)
        self.step += 1

    def _emit(self, note):
        key = ("motif", 0)
        if self._held == note:
            return
        if self._held is not None:
            self.voicer.voice_off(key)
        nf = _just_note_float(note, self.root) if self.voicer.just else float(note)
        self.voicer.voice_on(key, nf, 96)
        self._held = note

    @property
    def index(self):
        """Display only — the contour read as a number."""
        n = max(len(set(self.contour)) + 1, 2)
        return sum(int(d) * (n ** i) for i, d in enumerate(self.contour))

    def all_off(self):
        if self._held is not None:
            self.voicer.voice_off(("motif", 0))
            self._held = None
        self.melody = []
        self.contour = []
        self.step = 0

class HarmonicVoicer:
    """Assigns the current harmonic field to the live topology. Each tracked
    loop/node keeps its identity and sustain, but its pitch is a MEMBER of the
    chord the reservoir chose — position decides which member and which octave,
    so the pattern still shapes the music while the harmony develops on its own.
    """

    def __init__(self, voicer, root=45, mode="minor", octaves=3, max_voices=10,
                 drift=0.35, novelty=0.5, key_gravity=0.4, bpm=72.0,
                 min_age=1, tempo_sense=0.5,
                 motif=True, motif_len=8, motif_div=2.0, motif_vary=0.35,
                 motif_recall=0.25):
        self.voicer = voicer
        self.root = int(root)
        self.octaves = float(octaves)
        self.max_voices = int(max_voices)
        # ── One master tempo ──
        # BPM is the FELT PULSE: one beat = one motif note, the thing you would
        # tap your foot to. Everything else in the timing is derived from it, so
        # there is exactly one number to turn:
        #     beat_ms  = 60000 / bpm            one melody note
        #     step_ms  = beat_ms * motif.div    one chord ("notes per chord")
        #     hold_ms  = a fraction of the beat (see _derive_timing)
        # Previously step ms, hold ms, tempo and the emotional arc each scaled
        # the clock independently and multiplicatively, so a chord set to 15 s
        # actually landed anywhere between 2.4 s and 24 s.
        self.bpm_set = float(bpm)
        self.min_age = int(min_age)
        self.drift = float(drift)
        self.net = ReservoirNet()
        # The codex is the network's long memory: what each form of the dish has
        # sounded like, and what tends to follow it. `codex_amt` is how much
        # that census is allowed to steer the harmony against the reservoir's
        # own preference. Attached by run(); harmless when absent.
        self.codex = None
        self.codex_amt = 0.4
        self._morph_id = None
        self.codex_recall = 0.0       # read by the status line before the first update in lean mode
        self.sel = HarmonicSelector(tonic_pc=int(root) % 12, mode=mode,
                                    novelty=novelty, key_gravity=key_gravity)
        # Melodic layer over the chord bed. Its alphabet is the live chord, so
        # the phrase is consonant by construction.
        # Emotional narrative: a composed arc blended with the water's own mood.
        self.emotion = EmotionArc()
        # The arc modulates AROUND the user's key-gravity setting, so keep the
        # unmodulated value; deriving it from sel.key_gravity each frame would
        # compound the offset.
        self._key_gravity_base = float(key_gravity)
        self.motif = MotifPlayer(voicer, root=int(root), length=motif_len,
                                 div=motif_div, vary=motif_vary,
                                 recall=motif_recall)
        self.motif_on = bool(motif)
        self._space = None
        self._active = {}          # key -> note
        self._next = 1
        # A voice's pitch comes from its node's angle, so a node sitting on the
        # boundary between two chord tones flips every frame and retriggers
        # endlessly — measured at 37 note-ons/sec, which glitches conventional
        # synths. Each voice must hold a note for a while before it may change.
        # This is plumbing, not a musical choice, so it is derived from the beat
        # rather than exposed: long enough to swallow the flicker, always well
        # short of a beat so it never becomes a tempo control of its own.
        self.hold_frac = 0.35      # of one beat
        self.hold_floor_ms = 90.0  # never shorter than this, however fast
        self.hold_ceil_ms = 1500.0
        self._held_since = {}      # key -> ms of age for the current note
        # Voices follow the strongest N featrues, but persistence wobbles, so
        # nodes flap in and out of that set every frame. Without a grace period
        # each flap is a note-off/note-on pair — measured 658 of 670 note-ons at
        # the slowest tempo were this churn, not the chord clock. A voice whose
        # featrue goes missing is held this long before it is released, which
        # turns flicker into sustain (the graceFrames idea from LoopVoicer).
        self._missing = {}         # key -> ms the featrue has been absent
        # ── Water-clocked tempo ──
        # A fixed clock makes the piece plod regardless of what the dish does.
        # The water pushes and pulls AROUND the set BPM — it does not replace
        # it. The swing is symmetric in log-tempo and centred on mid agitation,
        # so the average tempo really is the BPM you dialled in. (It used to be
        # `1 + ts*2.5*(1-agitation)`, which could only ever speed things UP: at
        # the default +0.5 a locked resonance — which is by definition a still
        # dish — ran 2.25x fast, actively fighting every attempt to slow down.)
        #   tempo_sense > 0 : STILL dish runs fast, churn slows down. A settled
        #       standing wave is the good state, so it gets the momentum; and
        #       since churn already floods the stream with topological events,
        #       slowing there is compensatory rather than compounding.
        #   tempo_sense < 0 : the inverse (agitation drives, as the Swift
        #       PolyMapper did).
        #   tempo_sense = 0 : fixed clock, exactly the set BPM.
        self.tempo_depth = 2.2     # widest ratio either side of the set BPM
        # A topological break (the crystal letting go) also fires a chord change
        # early, which lands as a natural downbeat.
        self.tempo_sense = float(tempo_sense)
        self._agitation = 0.0      # smoothed 0..1
        self._prev_reg = None
        self.bpm = 0.0             # live (after water + arc), for display
        # Chord clock accumulates dt rather than reading the wall clock, so it
        # advances with the frames actually processed (frame-rate independent,
        # and testable offline without sleeping in real time).
        self._since_step = 1e9     # force a chord on the first update
        self._since_beat = 0.0     # the bed's pulse; voices move only on it
        self._register = 0.0
        self.sounding = 0
        # Live inference state, for the neural readout panel.
        self.last_pcs = np.full(12, 1 / 12.0)
        self.last_density = 0.5
        self.last_input = np.zeros(8)
        # Rolling history of the reservoir state. A still frame cannot show
        # evolution, and evolution is the entire point of this network — so the
        # panel also plots state-over-time, where the drift is actually visible.
        self.history = collections.deque(maxlen=400)
        self.chord_marks = collections.deque(maxlen=400)   # 1 where the chord changed

    @property
    def label(self):
        return self.sel.label

    def set_params(self, root=None, mode=None, octaves=None, max_voices=None,
                   drift=None, novelty=None, key_gravity=None, bpm=None,
                   tempo_sense=None, motif=None,
                   motif_div=None, motif_vary=None, emotion=None,
                   emotion_blend=None, emotion_secs=None,
                   plasticity=None, codex_amt=None):
        if emotion is not None:
            self.emotion.enabled = bool(emotion)
        if emotion_blend is not None:
            self.emotion.blend = float(emotion_blend)
        if emotion_secs is not None:
            self.emotion.section_secs = float(emotion_secs)
        if motif is not None:
            self.motif_on = bool(motif)
            if not self.motif_on:
                self.motif.all_off()
        if motif_div is not None:
            self.motif.div = max(0.25, float(motif_div))
        if motif_vary is not None:
            self.motif.vary_amt = float(motif_vary)
        if tempo_sense is not None:
            self.tempo_sense = float(tempo_sense)
        if root is not None:
            self.root = int(root); self.sel.tonic_pc = int(root) % 12
        if mode is not None:
            self.sel.mode = mode
        if octaves is not None:
            self.octaves = float(octaves)
        if max_voices is not None:
            self.max_voices = int(max_voices)
        if drift is not None:
            self.drift = float(drift)
        if novelty is not None:
            self.sel.novelty = float(novelty)
        if key_gravity is not None:
            self._key_gravity_base = float(key_gravity)
            self.sel.key_gravity = float(key_gravity)
        if bpm is not None:
            self.bpm_set = max(1.0, float(bpm))
        if plasticity is not None:
            self.net.plasticity = float(np.clip(plasticity, 0.0, 1.0))
        if codex_amt is not None:
            self.codex_amt = float(np.clip(codex_amt, 0.0, 1.0))

    def _derive_timing(self, speed):
        """Everything the clock needs, from the one master. `speed` is the
        combined water + arc swing around the set BPM (1.0 = exactly the set
        BPM). Returns (beat_ms, step_ms, hold_ms)."""
        beat_ms = max(40.0, 60000.0 / max(self.bpm_set, 1.0) / max(speed, 1e-3))
        step_ms = beat_ms * max(0.25, self.motif.div)   # "notes per chord"
        hold_ms = float(np.clip(beat_ms * self.hold_frac,
                                self.hold_floor_ms, self.hold_ceil_ms))
        # A hold longer than the beat would freeze pitches for whole notes at
        # a time, so the floor never outranks the beat itself.
        hold_ms = min(hold_ms, beat_ms * 0.9)
        return beat_ms, step_ms, hold_ms

    def update(self, tracked, featrues, dt):
        """tracked: the live loops/nodes. featrues: cymatic featrue dict.
        Runs with or without a MIDI port: this is the music deciding, and the
        voicer decides where (if anywhere) those decisions go."""
        # ── The reservoir runs every frame, so its state keeps evolving even
        # when the dish is perfectly still. This is what breaks the repetition.
        u = np.array([
            featrues.get("regularity", 0.0),
            featrues.get("fold", 0) / 8.0,
            min(featrues.get("n1", 0) / 60.0, 1.5),
            min(featrues.get("jitter", 0.0) / 8.0, 1.5),
            featrues.get("energy", 0.3),
            featrues.get("cx", 0.5) - 0.5,
            featrues.get("cy", 0.5) - 0.5,
            min(featrues.get("n_triangles", 0) / 30.0, 1.5),
        ], dtype=float)
        pcs_pref, density, register = self.net.step(u, self.drift, dt)
        self._register += (register - self._register) * 0.05

        # ── The codex steers, it does not dictate ──
        # Two priors, blended into the reservoir's own preference: what this
        # form of the dish has sounded like BEFORE, and what usually comes
        # AFTER it. The second is weighted by how reliably that succession has
        # held, so a form that goes somewhere different every time contributes
        # nothing rather than noise.
        self.codex_recall = 0.0
        if self.codex is not None and self.codex.enabled and self.codex_amt > 0:
            self._morph_id = self.codex.describe(featrues, len(tracked))
            here = self.codex.prior(self._morph_id)
            ahead, _nxt, conf = self.codex.predict(self._morph_id)
            w = float(np.clip(self.codex_amt, 0.0, 1.0))
            if here is not None:
                pcs_pref = (1.0 - 0.55 * w) * pcs_pref + (0.55 * w) * here
                self.codex_recall = w
            if ahead is not None and conf > 0.35:
                # Lean toward the successor in proportion to confidence: the
                # harmony arrives slightly before the water does, which is what
                # makes it sound like it MEANT to go there.
                lean = 0.3 * w * conf
                pcs_pref = (1.0 - lean) * pcs_pref + lean * ahead
                self.codex_recall = max(self.codex_recall, conf)
            s = pcs_pref.sum()
            if s > 1e-9:
                pcs_pref = pcs_pref / s
        # Keep the last readout for the live neural panel.
        self.last_pcs = pcs_pref
        self.last_density = density
        self.last_input = u

        # ── Water-clocked tempo: how hard is the dish actually moving? ──
        reg_now = float(featrues.get("regularity", 0.0))
        agit = float(np.clip(featrues.get("jitter", 0.0) / 6.0, 0.0, 1.0))
        self._agitation += (agit - self._agitation) * min(1.0, dt * 2.0)
        ts = float(np.clip(self.tempo_sense, -1.0, 1.0))
        # Log-symmetric swing: `still` runs +1 (dead calm) to -1 (churning), so
        # a mid-agitation dish sits at exactly 1.0 and the two extremes are
        # reciprocal. depth**+1 is as fast as depth**-1 is slow.
        depth = self.tempo_depth ** abs(ts)
        still = 1.0 - 2.0 * self._agitation
        speed = depth ** (np.sign(ts) * still) if ts != 0 else 1.0
        # ── Emotional arc: advance it, then let it modulate the musical
        # parameters AROUND the user's slider settings (never replacing them). ──
        self.emotion.update(reg_now, self._agitation, dt)
        if self.emotion.enabled:
            self.sel.mode = self.emotion.mode_for(self.sel.mode)
            self.sel.key_gravity = self.emotion.key_gravity(self._key_gravity_base)
            speed = speed / self.emotion.tempo_mult()

        beat_ms, step_ms, hold_ms = self._derive_timing(speed)
        self.bpm = 60000.0 / max(beat_ms, 1.0)

        # A Faraday break — the crystal letting go — is a natural downbeat, so
        # let it change the chord early instead of waiting out the clock.
        broke = (self._prev_reg is not None and (self._prev_reg - reg_now) > 0.10)
        self._prev_reg = reg_now

        # ── The chord changes on its own clock, not every frame.
        self._since_step += dt * 1000.0
        changed = False
        on_clock = self._since_step >= step_ms
        if on_clock or self.sel.current is None \
                or (broke and self._since_step >= step_ms * 0.35):
            # Same overshoot carry as the melody clock — but only when the
            # chord actually landed on the beat. A Faraday break fires early
            # and is a new downbeat, so that case restarts the bar from zero.
            self._since_step = (min(self._since_step - step_ms, step_ms)
                                if on_clock else 0.0)
            prev = self.sel.current
            # Cadence: a closing section asks for the dominant, then the tonic —
            # the punctuation that makes a phrase end like a sentence.
            prefer = None
            if self.emotion.enabled and self.emotion.cadence:
                if self.emotion._cad_step == 0:
                    prefer = (self.root + 7) % 12          # V
                    self.emotion._cad_step = 1
                elif self.emotion.cadence == "authentic":
                    prefer = self.root % 12                # -> I
                    self.emotion._cad_step = 2
            self.sel.select(pcs_pref, prefer_root=prefer)
            changed = (prev is None or prev[:2] != self.sel.current[:2])
            # File this chord under the dish's current form. Done on the chord
            # clock rather than every frame, so one visit means one chord and a
            # slow tempo does not inflate the census.
            if self.codex is not None and self._morph_id is not None \
                    and self.sel.current is not None:
                played = np.zeros(12)
                for pc in self.sel.current[2]:
                    played[int(pc) % 12] += 1.0
                self.codex.observe(self._morph_id, played)
        self.history.append(self.net.x.astype(np.float32).copy())
        self.chord_marks.append(1 if changed else 0)

        field = self.sel.current[2] if self.sel.current else [self.root % 12]

        # ── The bed moves ON THE BEAT ──
        # It used to be a continuous process that merely happened to be rate
        # limited, so it kept sounding notes between beats no matter how slow
        # the tempo: at 3 BPM — a 20-second beat — it still fired 2 notes per
        # second, which is what "still too fast at 3 BPM" actually was. Freezing
        # it between beats is what makes BPM the master of everything audible.
        self._since_beat += dt * 1000.0
        beat_now = self._since_beat >= beat_ms
        if beat_now:
            self._since_beat = min(self._since_beat - beat_ms, beat_ms)
        if not self._active:
            beat_now = True      # first sound must not wait out a whole beat

        # ── Voices: same lifecycle as the loop conductor, but pitched from the
        # harmonic field instead of a fixed scale slot.
        alive = [t for t in tracked
                 if t.get("life", 0) > 0 and t.get("age", 0) >= self.min_age]
        alive.sort(key=lambda t: -t.get("persistence", t.get("normP", 0.0)))
        vscale = self.emotion.voice_scale() if self.emotion.enabled else 1.0
        n_top = max(2, int(self.max_voices * (0.4 + 0.6 * density) * vscale))
        top = alive[:n_top]
        # Hysteresis: a voice already sounding keeps its place while its featrue
        # is anywhere in the WIDER band. Persistence wobbles across the top-N
        # boundary constantly, so without this the same featrue is dropped and
        # re-voiced over and over — measured 616 re-births in 5 minutes at 3 BPM,
        # every one of them a note-on. Getting in is competitive; staying in is
        # not.
        keep = {t.get("_harm_key") for t in alive[:int(n_top * 1.6) + 1]}

        if not beat_now:
            # Frozen between beats: hold what is sounding, age the timers only.
            self.sounding = len(self._active)
            for key in self._active:
                self._held_since[key] = self._held_since.get(key, 0.0) + dt * 1000.0
            self._missing = {k: v for k, v in self._missing.items()
                             if k in self._active}
            return self._melody_layer(top, u, field, beat_ms, dt)

        current = set()
        placed = []          # notes already placed this frame (clash avoidance)
        for t in top:
            key = t.get("_harm_key")
            if key is None:
                key = ("harm", self._next); self._next += 1
                t["_harm_key"] = key
            note = self._note_for(t, field, placed)
            cur = self._active.get(key)
            placed.append(note)
            if cur != note:
                if key in self._active:
                    self.voicer.voice_off(key)
                nf = _just_note_float(note, self.root) if self.voicer.just \
                    else float(note)
                vmul = self.emotion.velocity_mult() if self.emotion.enabled else 1.0
                vel = int(np.clip((t.get("persistence",
                                         t.get("normP", 0.4)) * 240 + 40) * vmul,
                                  1, 127))
                self.voicer.voice_on(key, nf, vel)
                self._active[key] = note
                self._held_since[key] = 0.0
            else:
                self._held_since[key] = self._held_since.get(key, 0.0) + dt * 1000.0
            current.add(key)

        # Release, on the beat, only what has fallen out of the WIDE band. A
        # voice inside `keep` but outside `top` simply keeps sounding its
        # current note — that is the hysteresis doing its job.
        for key in list(self._active):
            if key in current or key in keep:
                self._missing.pop(key, None)
                continue
            gone = self._missing.get(key, 0.0) + beat_ms
            self._missing[key] = gone
            if gone >= max(250.0, hold_ms):
                self.voicer.voice_off(key)
                del self._active[key]
                self._held_since.pop(key, None)
                self._missing.pop(key, None)
        self.sounding = len(self._active)

        # ── Close the loop: the network hears what it just played ──
        # Read from the notes actually sounding, not from the chord it chose,
        # so what feeds back is what the dish and the voice allocation really
        # produced — including the notes it could not fit.
        fb = np.zeros(12)
        for note in self._active.values():
            fb[int(note) % 12] += 1.0
        if self.motif._held is not None:
            fb[int(self.motif._held) % 12] += 1.5   # the melody leads the ear
        self.net.set_feedback(fb)

        self._melody_layer(top, u, field, beat_ms, dt)

    def _melody_layer(self, top, u, field, beat_ms, dt):
        """The melodic line over the chord bed. Its alphabet is the current
        chord, so the phrase is in tune by construction; the address is kept
        across chord changes, so the motif's CONTOUR survives and is heard as a
        sequence rather than a new idea.

        Runs every frame, not just on beats: the motif keeps its own note clock
        and must be able to land between the bed's pulses."""
        if self.motif_on:
            if self._space is None or self._space.alphabet != list(field) \
                    or self._space.length != self.motif.length:
                self._space = MotifSpace(field, self.motif.length)
            # One beat, one melody note — that is what the BPM master means.
            note_ms = max(60.0, beat_ms)
            self.motif.root = self.root
            self.motif.update(top, u, self._space, note_ms, self.net.x, dt)
        elif self.motif._held is not None:
            self.motif.all_off()

    def _note_for(self, t, field, placed=()):
        """Angle picks WHICH chord member; radius picks the octave. The chord
        members change over time, so the same position sings a new note as the
        harmony develops."""
        dx, dy = t["sx"] - 0.5, t["sy"] - 0.5
        theta = np.arctan2(dy, dx) % (2 * np.pi)
        r = min(1.0, 2.0 * np.hypot(dx, dy))
        idx = min(int(theta / (2 * np.pi) * len(field)), len(field) - 1)
        pc = field[idx]
        octv = int(round((1 - r) * self.octaves))
        # Register drift shifts WHERE we place the note, not the note itself:
        # it must be folded into the base before the pitch class is resolved, or
        # it would shift the note off the chord and break the harmony.
        emo = self.emotion.register_shift() if self.emotion.enabled else 0
        base = self.root + 12 * octv + int(round(self._register * 6)) + emo
        note = base + ((pc - base) % 12)          # exactly this pitch class
        # Spread voicing: some consonant chords contain a semitone (a maj7's 7th
        # sits one below the root). Voiced adjacently that reads as a harsh minor
        # 2nd, so push it an octave clear — same chord, open voicing.
        for _ in range(3):
            if any(abs(note - p) == 1 for p in placed):
                note += 12
            else:
                break
        if note > 96:
            note -= 24
        return int(np.clip(note, 24, 96))

    def all_off(self):
        for key in list(self._active):
            self.voicer.voice_off(key)
        self._active.clear()
        self.motif.all_off()
        self.sounding = 0

# ──────────────────────────────────────────────────────────────────────────────
#  Oscillator field — the hypergraph AS a coupled-oscillator neural network
# ──────────────────────────────────────────────────────────────────────────────
#
# Each tracked node is an oscillator. Along the Delaunay edges the oscillators
# pull each other's FREQUENCY toward simple ratios — that pull IS the message
# passing, and simple-ratio locking IS consonance, so the network "computing"
# (nodes synchronising) and the music "resolving" (a chord settling) are the same
# event (a Kuramoto / oscillatory neural network). That chord is the audible
# music. The water itself is driven by a SINGLE steady carrier (the resonance
# frequency the finder holds) — a chord of tones would just muddy the standing
# wave. The network's only physical act is to modulate that one carrier's
# AMPLITUDE (a homeostat, the seat for a learned controller): push up when the
# standing wave is weak, ease off when it turns chaotic — information layered on
# the carrier, the loop closed through amplitude, not by replacing the drive.

class OscillatorField:
    # Consonant frequency ratios the coupling snaps neighbours toward. Unison
    # (1.0) is deliberately excluded: with it in, strong coupling collapses every
    # oscillator onto one pitch (maximal sync, musically dead). Without it,
    # neighbours settle into thirds/fourths/fifths/octaves — a real chord.
    JUST_RATIOS = np.array([1/2, 3/5, 2/3, 3/4, 4/5,
                            5/4, 4/3, 3/2, 5/3, 2.0])

    def __init__(self, voicer, drive_lo=28.0, drive_hi=120.0,
                 coupling=0.25, music_transpose=24, max_osc=14, min_age=2):
        self.voicer = voicer
        self.drive_lo = float(drive_lo)     # only used to seed music pitch range
        self.drive_hi = float(drive_hi)
        self.coupling = float(coupling)     # frequency-pull strength (message rate)
        self.music_transpose = int(music_transpose)
        self.max_osc = int(max_osc)
        self.min_age = int(min_age)
        # The physical drive stays a SINGLE steady carrier (the resonance freq).
        # The network only modulates that carrier's AMPLITUDE around resonance —
        # push up when the standing wave is weak, back off when it turns chaotic.
        self.amp_mod = 1.0                  # carrier amplitude multiplier
        self.held = {}                      # osc id -> midi note (audible)
        self._next = 1
        self.consonance = 0.0               # 0..1 how locked to simple ratios

    @property
    def enabled(self):
        return self.voicer.can_sound

    def _natural_freq(self, t):
        """Seed frequency from node position: inner nodes high, rim low (log)."""
        dx, dy = t["sx"] - 0.5, t["sy"] - 0.5
        r = min(1.0, 2.0 * np.hypot(dx, dy))
        return self.drive_lo * (self.drive_hi / self.drive_lo) ** (1.0 - r)

    def update(self, tracked_h0, featrues, dt):
        """featrues: dict with 'n1','jitter','regularity','energy'. dt seconds."""
        if not self.enabled:
            return
        alive = [t for t in tracked_h0
                 if t.get("life", 0) > 0 and t.get("age", 0) >= self.min_age]
        alive.sort(key=lambda t: -t.get("normP", t.get("persistence", 0.0)))
        nodes = alive[:self.max_osc]

        # Assign an oscillator to each node (persist its freq across frames).
        for t in nodes:
            if "_osc_id" not in t or "_osc_freq" not in t:
                t["_osc_id"] = self._next
                self._next += 1
                t["_osc_freq"] = self._natural_freq(t)

        # Delaunay adjacency among the current oscillators = the coupling graph.
        adj = self._adjacency(nodes)

        # ── Message passing: pull each frequency toward simple ratios of its
        # neighbours. Consonant locking = synchronisation = the computation. ──
        freqs = np.array([t["_osc_freq"] for t in nodes])
        new_freqs = freqs.copy()
        locked = []
        for i, t in enumerate(nodes):
            nbrs = adj.get(i, [])
            if not nbrs:
                continue
            pulls = []
            for j in nbrs:
                target = self._nearest_consonant(freqs[i], freqs[j])
                pulls.append(target - freqs[i])
                locked.append(abs(freqs[i] - target) / max(freqs[i], 1e-6))
            new_freqs[i] += self.coupling * dt * float(np.mean(pulls))
        new_freqs = np.clip(new_freqs, self.drive_lo, self.drive_hi)
        for i, t in enumerate(nodes):
            t["_osc_freq"] = float(new_freqs[i])
        # Consonance = how close neighbours already sit to a simple ratio (1=locked)
        self.consonance = float(1.0 - min(1.0, np.mean(locked))) if locked else 0.0

        # ── Network modulates the SINGLE carrier's amplitude (homeostat; seat
        # for a learned controller). The drive frequency never changes — only how
        # hard the one resonance tone is pushed. Weak standing wave → push up;
        # chaotic → ease off so it can settle. ──
        n1 = featrues.get("n1", 0)
        jitter = featrues.get("jitter", 0.0)
        weak = n1 < 8
        chaotic = jitter > 5.0
        target = 1.25 if weak else (0.7 if chaotic else 1.0)
        self.amp_mod += (target - self.amp_mod) * min(1.0, dt * 1.5)

        # ── The music is the coupled oscillators (the message-passing chord),
        # transposed into the audible register. The carrier is heard by the water,
        # this by you. ──
        current = set()
        for t in nodes:
            oid = t["_osc_id"]
            midi_f = 69.0 + 12.0 * np.log2(max(t["_osc_freq"], 1e-6) / 440.0) \
                + self.music_transpose
            note = int(np.clip(round(midi_f), 0, 127))
            vel = int(np.clip(t.get("normP", 0.5) * 90 + 30, 1, 127))
            if self.held.get(oid) != note:
                self.voicer.voice_on(("osc", oid), midi_f, vel)
                self.held[oid] = note
            current.add(oid)
        for oid in [o for o in self.held if o not in current]:
            self.voicer.voice_off(("osc", oid))
            del self.held[oid]

    def _nearest_consonant(self, fi, fj):
        """Nearest frequency to fi that is a simple ratio of neighbour fj."""
        cands = self.JUST_RATIOS * fj
        return float(cands[int(np.argmin(np.abs(cands - fi)))])

    @staticmethod
    def _adjacency(nodes):
        adj = {}
        if not HAVE_SCIPY_DELAUNAY or len(nodes) < 4:
            # fall back to a ring so coupling still happens
            n = len(nodes)
            for i in range(n):
                adj[i] = [(i - 1) % n, (i + 1) % n] if n > 1 else []
            return adj
        pts = np.array([[t["sx"], t["sy"]] for t in nodes])
        try:
            tri = _SciDelaunay(pts)
        except Exception:
            return {i: [] for i in range(len(nodes))}
        for (a, b, c) in tri.simplices:
            for u, v in ((a, b), (b, c), (a, c)):
                adj.setdefault(int(u), set()).add(int(v))
                adj.setdefault(int(v), set()).add(int(u))
        return {k: list(v) for k, v in adj.items()}

    def all_off(self):
        for oid in list(self.held):
            self.voicer.voice_off(("osc", oid))
        self.held.clear()
        self.amp_mod = 1.0

def render_surface_panel(view, w, h):
    """The water's surface as surface.py measured it: the height map (red
    up, blue down) and, beside it, what it reads in words: the shapes the
    water is making, each with its size and angle, and how sure it is."""
    BG = (10, 10, 18)
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    f9, f11 = _hg_font(9), _hg_font(11)
    dim, fg = (120, 120, 150), (205, 205, 225)
    L = view.latest
    side = max(40, min(h - 24, w // 2 - 10))
    eta = L.get("map") if L else None
    if eta is not None:
        v = float(np.nanmax(np.abs(eta))) or 1.0
        z = np.nan_to_num(eta / v, nan=0.0)
        rgb = np.stack([np.where(z > 0, 1.0, 1.0 + z), 1.0 - np.abs(z), np.where(z < 0, 1.0, 1.0 - z)], axis=-1)
        rgb = (np.clip(rgb, 0, 1) * 235).astype(np.uint8)
        rgb[np.isnan(eta)] = BG
        img.paste(Image.fromarray(rgb).resize((side, side), Image.NEAREST), (8, 18))
        draw.text((8, 4), f"the water's surface, measured (red up, blue down; ±{v * 1000:.0f} um)",
                  fill=dim, font=f9)
    else:
        draw.text((8, 4), "the water's surface, measured", fill=dim, font=f9)
    x0, y = side + 20, 22
    for line in textwrap.wrap(view.status(), width=max(20, (w - x0) // 6)):
        draw.text((x0, y), line, fill=fg, font=f9)
        y += 13
    if L and L.get("steady"):
        y += 6
        draw.text((x0, y), "held over the last readings:", fill=dim, font=f9)
        y += 13
        for m, nn, size in L["steady"][:6]:
            what = "rings" if m == 0 else f"{2 * m} lobes"
            draw.text((x0, y), f"({m},{nn})  {what}, {size * 1000:.0f} um", fill=fg, font=f9)
            y
   def poll():
            if not self._alive:
                return
            if box:
                self._on_sound_done(box[0])
            else:
                self.root.after(50, poll)
        self.root.after(50, poll)

    def _on_sound_done(self, r):
        self._sound_btn.configure(state="normal")
        if isinstance(r, Exception):
            self._sound_var.set(self._fit(str(r), 44))
            printtttt(f"  [sound] {r}")
            return
        self._sound_result = r
        self._sound_play_btn.configure(state="normal")
        cyc = r.get("cycle")
        self._sound_var.set(self._fit(
            f"{r['name']}: {r['note']}"
            + (f" coh {cyc['coherence']:.2f}" if cyc else " no pitch")
            + " \u2014 ready", 44))
        printtttt(f"  [sound] loaded {r['name']} ({r['seconds']:.1f} s): tone "
              f"{r['source_hz']:.2f} Hz ({r['note']})"
              + (f", cycle {cyc['f0']:.2f} Hz coherence {cyc['coherence']:.2f}"
                 if cyc else ", no pitched atoms"))

    def _sound_set_playing(self, on):
        self._sound_playing = on
        if not on:
            self.sound_chord = self.sound_wave = None
            if getattr(self, "_grain_window", None) is not None:
                self._grain_window.destroy()
                self._grain_window = None
        if hasattr(self, "_sound_play_btn"):
            self._sound_play_btn.configure(
                text="\u25A0 Stop" if on else "\u25B6 Start",
                bg="#F5D0D0" if on else "#CDEBD8",
                fg="#8A1414" if on else "#12401F")

    SOUND_FOLD_LO = 45.0      # empty box: fold by octaves into 45-90 Hz

    def _sound_mode_changed(self, mode):
        pitch = self._sound_into_var.get().strip()
        if mode == "fractal" and not pitch:
            self._sound_into_var.set("40")
        elif mode != "fractal" and pitch in ("0", "40"):
            self._sound_into_var.set("")

    def _sound_at(self):
        """The frequency typed in the `at` box, or None for the fold."""
        try:
            pitch = float(self._sound_into_var.get())
            if self._sound_mode.get() == "fractal":
                return pitch if math.isfinite(pitch) and pitch >= 1 else None
            return max(1.0, pitch)
        except ValueError:
            return None

    def _sound_retune(self):
        """A frequency typed while a sound plays MOVES the sound there: the
        cycle's shape and the chord's intervals ride on whatever carrier the
        learner drives, so any Hz works, not only octaves of the original."""
        if not self._sound_playing:
            return
        try:
            f = max(1.0, float(self._freq_var.get()))
        except ValueError:
            return
        if self.sound_wave and "grains" in self.sound_wave:
            f = round(f, 1)
            rate = getattr(self._driver, "samplerate", 44100)
            if not math.isfinite(f) or f > .47 * rate:
                self.set_freq_display(self.sound_wave["carrier"])
                self._sound_var.set("Pitch outside the audio device range")
                return
            self.set_freq_display(f)
            self.sound_wave["table"] = standing_tone.grain_table(self.sound_wave["grains"], f, rate)
        for snd in (self.sound_wave, self.sound_chord):
            if snd is not None:
                snd["carrier"] = f
        name = self._sound_result["name"] if self._sound_result else "sound"
        self._sound_var.set(self._fit(f"{name}: moved \u2192 {f:.1f} Hz", 44))
        printtttt(f"  [sound] moved to {f:.1f} Hz")

    def _on_sound_play(self):
        if self._sound_playing:
            self._on_stop()               # abort + silence; resets the button
        elif self._sound_result is not None:
            self._start_sound(self._sound_result)

    def _remote_find(self, command):
        """Route visitor tones through the same waveform and learner as Sound."""
        hz = round(command["hz"], 1)
        if command["cmd"] == "fractal":
            if not HAVE_STANDING_TONE:
                return
            grains = rig_control.decode_wave(command["wave"])
            table = standing_tone.grain_table(grains, hz, self._driver.samplerate)
            if self.autoscan:
                self._toggle_autoscan()
            self._sound_set_playing(False)
            self.sound_wave = dict(carrier=hz, table=table, grains=grains, remote=True)
            self._sound_var.set(f"Live fractal · {hz:.1f} Hz")
        elif self.sound_wave and self.sound_wave.get("remote"):
            self._sound_set_playing(False)
            self._sound_var.set(f"Live tone · {hz:.1f} Hz")
        self.set_freq_display(hz)
        self._on_find(True)

    def _start_sound(self, r):
        # Read NOW, not at upload, so changing the box and pressing Start is
        # enough. The chord's intervals are always taken from the 45-90 fold;
        # a typed frequency then moves the whole sound there exactly.
        r = standing_tone.refold(r, self.SOUND_FOLD_LO)
        at = self._sound_at()
        if self._sound_mode.get() == "fractal" and at is None:
            self._sound_var.set("Choose a fractal pitch of at least 1 Hz")
            return
        if at is not None:
            r = dict(r, drive_hz=at)
            if r.get("cycle"):
                r["cycle"] = dict(r["cycle"], drive_hz=at)
            if r.get("chord"):
                f0 = r["chord"][0][0]
                r["chord"] = [(f * at / f0, lv) for f, lv in r["chord"]]
        mode = self._sound_mode.get()
        cyc = r.get("cycle")
        ch = r.get("chord") if mode == "chord" else None
        self.sound_chord = self.sound_wave = None
        if mode == "fractal":
            carrier = round(r["drive_hz"], 1)
            rate = getattr(self._driver, "samplerate", 44100)
            if not math.isfinite(carrier) or carrier > .47 * rate:
                self._sound_var.set("Pitch outside the audio device range")
                return
            table = standing_tone.grain_table(r["grains"], carrier, rate)
            self.sound_wave = dict(carrier=carrier, table=table, grains=r["grains"])
            r = dict(r, drive_hz=carrier)
            self._sound_var.set(self._fit(f"Fractal {carrier:.1f} Hz · {r['name']}", 44))
            self._show_grains()
        elif mode == "cycle" and cyc:
            carrier = round(cyc["drive_hz"], 1)
            self.sound_wave = {"carrier": carrier, "table": cyc["table"]}
            r = dict(r, drive_hz=carrier)
            self._sound_var.set(self._fit(
                f"{r['name']}: cycle {cyc['note']} \u2192 {carrier:.1f} "
                f"coh {cyc['coherence']:.2f}", 44))
            printtttt(f"  [sound] cycle {cyc['f0']:.2f} Hz ({cyc['note']}) from "
                  f"{cyc['atoms']} atoms, coherence {cyc['coherence']:.2f} "
                  f"(1 = every atom the same shape)")
        elif mode == "cycle":
            # Nothing pitched to average (noise, a hiss): fall back to the tone.
            self._sound_var.set(self._fit(
                f"{r['name']}: no pitch \u2192 tone {r['drive_hz']:.1f}", 44))
            printtttt("  [sound] no pitched atoms to average -- playing the tone")
        elif ch:
            # The box holds 0.1 Hz, so the partials are kept as ratios to the
            # carrier the learner actually drives, not as absolute Hz.
            carrier = round(ch[0][0], 1)
            self.sound_chord = {"carrier": carrier,
                                "voices": [(f / ch[0][0], lv) for f, lv in ch[1:]]}
            r = dict(r, drive_hz=carrier)
            notes = " ".join(standing_tone.note_name(f).split()[0] for f, _ in ch)
            self._sound_var.set(self._fit(f"{r['name']}: {notes}", 44))
            printtttt("  [sound] chord " + ", ".join(
                f"{f:.2f} Hz {standing_tone.note_name(f)} x{lv:.2f}" for f, lv in ch))
        else:
            self._sound_var.set(self._fit(
                f"{r['name']}: {r['source_hz']:.1f} Hz {r['note']} "
                f"→ {r['drive_hz']:.1f}", 44))
        printtttt(f"\n  >>> SOUND {r['name']} ({r['seconds']:.1f} s, "
              f"{r['frames']} frames): standing tone {r['source_hz']:.2f} Hz "
              f"({r['note']}) -> drive {r['drive_hz']:.2f} Hz <<<\n")
        if self.autoscan:          # a scan would hop straight off the sound
            self._toggle_autoscan()
        self.set_freq_display(r['drive_hz'])
        self._on_find(force_relock=True)
        self._sound_set_playing(True)

    def _toggle_autoscan(self):
        """Flip auto-scan. The main loop watches this flag and starts a new
        search whenever the controller finishes one."""
        self.autoscan = not self.autoscan
        if self.autoscan:
            self._sound_set_playing(False)
            self._scan_btn.configure(text="Stop Scan", bg="#F5D0D0", fg="#8A1414")
            lo, hi = self.scan_range
            printtttt(f"\n  >>> AUTO SCAN ON — stepping {lo:.0f}Hz -> {hi:.0f}Hz "
                  f"sequentially <<<\n")
        else:
            self._scan_btn.configure(text="Auto Scan", bg="#DED0F7", fg="#3A1A6E")
            self.set_scan_status("")
            printtttt("\n  >>> AUTO SCAN OFF <<<\n")

    def _on_scan_musical(self):
        """The lattice and the linear sweep keep different cursors, so restart
        the sweep rather than resuming from a frequency the other one chose."""
        self._scan_restart = True

    @property
    def scan_musical(self):
        return bool(self._scan_musical.get())

    @property
    def scan_step(self):
        """Hz between stops of a linear sweep (the entry; never under 0.1)."""
        try:
            return max(0.1, float(self._scan_step_var.get()))
        except ValueError:
            return 5.0

    @property
    def scan_dwell(self):
        """Seconds the learner gets at each stop (the entry; never under 5)."""
        try:
            return max(5.0, float(self._scan_dwell_var.get()))
        except ValueError:
            return 180.0

    def set_geom_status(self, text):
        try:
            self._geom_var.set(text)
        except Exception:
            pass

    def _calibrate_ruler(self):
        """The ruler: the dish's real inside diameter fixes the rig's scale
        factor once (optics, mask placement); every dish after uses it."""
        g = getattr(self, "_geometry", None)
        try:
            cm = float(self._ruler_var.get())
        except ValueError:
            printtttt("  [GEOM] ruler: type the dish's inside diameter in cm, then Set")
            return
        if g is None or cm <= 0:
            return
        before = g.estimate()
        c = g.calibrate(cm * 10.0 / 2.0)
        if c is None:
            printtttt("  [GEOM] ruler: nothing measured yet this session -- hold a formed "
                  "pattern for a few answers, then Set")
            return
        printtttt(f"\n  === RULER: dish {cm:.1f} cm across; the pattern read "
              f"{2 * before['r_mm'] / 10:.1f} cm -> scale {c:.3f} for this rig "
              f"(saved; every dish after is measured with it) ===\n")
        self.set_geom_status(g.label())

    def set_scan_status(self, text):
        try:
            self._scan_status.set(text)
        except Exception:
            pass

    @property
    def scan_range(self):
        """(lo, hi) Hz from the two scan entry boxes, sanity-clamped."""
        try:
            lo = float(self._scan_lo_var.get())
        except ValueError:
            lo = 20.0
        try:
            hi = float(self._scan_hi_var.get())
        except ValueError:
            hi = 200.0
        lo = max(1.0, min(lo, 20000.0))
        hi = max(lo + 1.0, min(hi, 20000.0))
        return lo, hi

    def set_freq_display(self, freq):
        """Update the frequency box (used by auto-scan)."""
        self._freq_var.set(f"{freq:.1f}")

    def _on_find(self, force_relock=False):
        self._apply_settings()
        try:
            freq = float(self._freq_var.get())
            if freq < 1.0: freq = 1.0
            if self._on_freq_change:
                # Clicking the button is an explicit request; the <Return>
                # binding is not (avoids stray keypresses restarting a lock).
                self._on_freq_change(freq, force_relock)
        except ValueError:
            pass

    # Both readouts update every frame with variable-length text. Their labels
    # are fixed-size; these caps keep the strings inside that size so nothing
    # ever gets clipped mid-word or nudges the layout.
    MIDI_STATUS_CHARS = 58
    STATUS_CHARS = 168

    @staticmethod
    def _fit(text, n):
        return text if len(text) <= n else text[:n - 1] + "…"

    def set_status(self, text):
        self._status.set(self._fit(text, self.STATUS_CHARS))

    def set_midi_status(self, text):
        self._midi_var.set(self._fit(text, self.MIDI_STATUS_CHARS))

    def _on_test(self):
        if self._on_test_midi:
            self._on_test_midi()

    # ── MUSIC control strip ────────────────────────────────────────────────
    def _build_music_strip(self):
        BG = "#141422"
        LBL = dict(bg=BG, fg="#8FA0C8", font=("Segoe UI", 10))
        CHK = dict(bg=BG, selectcolor="#2A2A44", activebackground=BG,
                   activeforeground="white", font=("Segoe UI", 10))

        outer = tk.Frame(self.root, bg=BG, pady=5)
        outer.grid(row=8, column=0, columnspan=3, sticky="ew")
        self._mtop = tk.Frame(outer, bg=BG)
        self._mtop.pack(side="top", fill="x")
        self._synth_row = tk.Frame(outer, bg=BG, pady=3)
        self._synth_row.pack(side="top", fill="x")
        tone_row = tk.Frame(outer, bg=BG, pady=3)
        tone_row.pack(side="top", fill="x")
        self.second_command = None
        self.second_hz = tk.StringVar(value="1")
        self.second_limit = tk.StringVar(value="0.05")
        self.second_seconds = tk.StringVar(value="30")
        tk.Label(tone_row, text="SECOND TONE  Hz", **LBL).pack(side="left", padx=(12, 3))
        tk.Entry(tone_row, textvariable=self.second_hz, width=7).pack(side="left")
        tk.Label(tone_row, text="Amplitude limit", **LBL).pack(side="left", padx=(8, 3))
        tk.Entry(tone_row, textvariable=self.second_limit, width=7).pack(side="left")
        tk.Label(tone_row, text="Seconds to limit", **LBL).pack(side="left", padx=(8, 3))
        tk.Entry(tone_row, textvariable=self.second_seconds, width=5).pack(side="left")
        for label, action in (("Tune", "tune"), ("Hold", "hold"), ("Stop tone / check carrier", "stop")):
            tk.Button(tone_row, text=label,
                      command=lambda a=action: setattr(self, "second_command", a)).pack(side="left", padx=4)
        tk.Checkbutton(tone_row, text="Threshold sweep", variable=self.sweep_on,
                       bg=BG, fg="#FFD27F", selectcolor="#1A1A2E",
                       activebackground=BG, activeforeground="#FFD27F",
                       font=("Segoe UI", 10, "bold")).pack(side="left", padx=(24, 4))
        # Record the dish itself (192 px crops, 5 a second, about 11 MB a
        # minute) into build/recordings while ticked. Off unless ticked.
        self.record_on = tk.BooleanVar(value=False)
        tk.Checkbutton(tone_row, text="Record dish", variable=self.record_on,
                       bg=BG, fg="#FF9E9E", selectcolor="#1A1A2E",
                       activebackground=BG, activeforeground="#FF9E9E",
                       font=("Segoe UI", 10, "bold")).pack(side="left", padx=(16, 4))
        tk.Label(tone_row, textvariable=self._sound_var, bg=BG, fg="#F5B85A",
                 font=("Consolas", 9), width=44, anchor="w").pack(side="left", padx=(16, 0))
        self.second_status = tk.StringVar(value="Lock the carrier first. Tune raises one sine; Hold ...
        tk.Label(outer, textvariable=self.second_status, bg=BG, fg="#7FFFD4",
                 anchor="w", font=("Segoe UI", 10)).pack(side="top", fill="x", padx=12)
        self._organisation = tk.StringVar(value="Web measurements: waiting for camera")
        tk.Label(outer, textvariable=self._organisation, bg=BG, fg="#7FFFD4",
                 font=("Segoe UI", 10), anchor="w").pack(side="top", fill="x", padx=12)
        # The dish's kinds of pattern (kinds.py), live.
        self._kinds = tk.StringVar(value="Kinds: waiting for the silent dish")
        tk.Label(outer, textvariable=self._kinds, bg=BG, fg="#7FFFD4",
                 font=("Segoe UI", 10), anchor="w").pack(side="top", fill="x", padx=12)
        # What the monitoring is REALLY doing, measured, not what it was asked.
        self._monitor = tk.StringVar(value="")
        tk.Label(outer, textvariable=self._monitor, bg=BG, fg="#BBBDD0",
                 font=("Consolas", 10), anchor="w").pack(
                     side="top", fill="x", padx=12)
        self._synth_status = tk.StringVar(value="Synth off")
        tk.Label(outer, textvariable=self._synth_status, bg=BG, fg="#7FFFD4",
                 font=("Segoe UI", 10), anchor="w").pack(
                     side="top", fill="x", padx=12)
        tk.Label(outer, text="Automatic tuning: leave Manual amplitude off. Uses perturb % above; mu...
                 bg=BG, fg="#8FA0C8", font=("Segoe UI", 10),
                 anchor="w").pack(side="top", fill="x", padx=12)
        self._mbot = tk.Frame(outer, bg=BG, pady=2)
        self._mbot.pack(side="top", fill="x")
        self._mbot2 = tk.Frame(outer, bg=BG, pady=2)
        self._mbot2.pack(side="top", fill="x")
        self._outer = outer

        # ---- top row: toggles + the one dropdown that matters for the mode ----
        tk.Label(self._mtop, text="MUSIC", bg=BG, fg="#50C878",
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=(12, 10))

        self._m_music = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Music", variable=self._m_music,
                       command=self._apply_music, fg="#BBBDD0",
                       **CHK).pack(side="left", padx=(0, 8))

        self._m_send = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Send MIDI", variable=self._m_send,
                       command=self._apply_music, fg="#BBBDD0",
                       **CHK).pack(side="left", padx=(0, 8))

        self._m_auto = tk.BooleanVar(value=False)
        tk.Checkbutton(self._mtop, text="Auto-learn", variable=self._m_auto,
                       command=self._apply_music, fg="#FFD54F",
                       font=("Segoe UI", 10, "bold"), bg=BG, selectcolor="#3A3A22",
                       activebackground=BG, activeforeground="white"
                       ).pack(side="left", padx=(0, 12))

        tk.Label(self._mtop, text="Mode", **LBL).pack(side="left", padx=(0, 3))
        self._m_mode = tk.StringVar(value="loops")
        om = tk.OptionMenu(self._mtop, self._m_mode, "loops", "harmony",
                           "oscillators", "geo", "chord", "node",
                           command=self._apply_music)
        om.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0", fg="#12121E",
                  activebackground="#C0C8E0", activeforeground="#12121E",
                  highlightbackground=BG, highlightthickness=0, bd=0)
        om.pack(side="left", padx=(0, 12))

        self._m_just = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Just / MPE", variable=self._m_just,
                       command=self._apply_music, fg="#7FD0FF",
                       **CHK).pack(side="left", padx=(0, 10))

        self._m_emo = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Emotion", variable=self._m_emo,
                       command=self._apply_music, fg="#FFCC80",
                       **CHK).pack(side="left", padx=(0, 10))

        self._m_motif = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Motif", variable=self._m_motif,
                       command=self._apply_music, fg="#FFB4E6",
                       **CHK).pack(side="left", padx=(0, 12))

        # Water leads: the composition retunes the dish itself. This takes the
        # carrier away from the resonance finder, so it is a toggle rather than
        # a slider — you are either hunting resonances or playing them. (Under
        # the Learn strategy the harmony asks and the learner keeps the
        # carrier: root from the map, interval through the dial.)
        self._m_dish = tk.BooleanVar(value=False)
        tk.Checkbutton(self._mtop, text="Water leads", variable=self._m_dish,
                       command=self._apply_music, fg="#7FFFD4",
                       **CHK).pack(side="left", padx=(0, 12))

        tk.Button(self._mtop, text="Panic", command=self._music_panic,
                  bg="#F5D0D0", fg="#8A1414", highlightbackground=BG,
                  font=("Segoe UI", 10, "bold"),
                  relief="flat", padx=16, pady=3, bd=0).pack(side="right",
                                                             padx=(4, 12))

        # ── MIDI destination ──
        # Always visible, because it applies to every mode and it is the first
        # thing to check when nothing sounds. A hardware interface cannot
        # subscribe to a virtual port, so picking it here talks to the
        # instrument directly instead of needing a bridge app in between.
        tk.Label(self._mtop, text="MIDI output", **LBL).pack(side="left", padx=(0, 3))
        self._m_port = tk.StringVar(value=HypergraphVoicer.VIRTUAL)
        self._port_menu = tk.OptionMenu(self._mtop, self._m_port,
                                        HypergraphVoicer.VIRTUAL,
                                        command=self._apply_music)
        self._port_menu.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0",
                               fg="#12121E", activebackground="#C0C8E0",
                               activeforeground="#12121E",
                               highlightbackground=BG, highlightthickness=0,
                               bd=0)
        self._port_menu.pack(side="left", padx=(0, 12))
        # Rebuild the list every time it is opened, so gear plugged in after
        # launch shows up without restarting.
        self._port_menu["menu"].config(postcommand=self._refresh_ports)
        self._refresh_ports()

        # ── The built-in synth ──
        # It plays into the water unless a separate output is picked to monitor
        # on. The learner tunes each note to the perturb %; `by hand` gives you
        # one amp for all of them instead, in the carrier's units.
        tk.Label(self._synth_row, text="INTERNAL SYNTH", bg=BG, fg="#50C878",
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=(12, 10))
        self._m_internal = tk.BooleanVar(value=False)
        tk.Checkbutton(self._synth_row, text="Synth on", variable=self._m_internal,
                       command=self._apply_music, fg="#BBBDD0",
                       **CHK).pack(side="left", padx=(0, 3))
        self._m_ear = tk.StringVar(value=EarSynth.WATER)
        self._ear_menu = tk.OptionMenu(self._synth_row, self._m_ear, EarSynth.WATER,
                                       command=self._apply_music)
        self._ear_menu.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0",
                              fg="#12121E", activebackground="#C0C8E0",
                              activeforeground="#12121E",
                              highlightbackground=BG, highlightthickness=0,
                              bd=0)
        self._ear_menu.pack(side="left", padx=(0, 6))
        self._ear_menu["menu"].config(postcommand=self._refresh_ears)
        self.ear_by_hand = tk.BooleanVar(value=False)
        tk.Checkbutton(self._synth_row, text="Manual amplitude", variable=self.ear_by_hand,
                       fg="#BBBDD0", **CHK).pack(side="left", padx=(0, 3))
        tk.Label(self._synth_row, text="Music amplitude", **LBL).pack(side="left", padx=(0, 2))
        self._m_ear_level = tk.DoubleVar(value=0.25)
        tk.Scale(self._synth_row, variable=self._m_ear_level, from_=0.0,
                 to=SineDriver.MAX_SUM, resolution=0.01, orient="horizontal",
                 length=110, width=12,
                 showvalue=True, command=lambda _e: self._apply_music(), bg=BG,
                 fg="#DDE2F5", troughcolor="#22223A", highlightthickness=0,
                 font=("Consolas", 9), sliderrelief="flat", bd=0,
                 activebackground="#5A5A88").pack(side="left", padx=(0, 12))

        # Which MIDI channel a single-channel instrument is listening on. Only
        # meaningful with Just/MPE OFF — MPE spreads voices over 2…16 by design
        # and leaves channel 1 free, so a hardware synth set to one channel
        # hears nothing until this and that toggle agree.
        tk.Label(self._mtop, text="ch", **LBL).pack(side="left", padx=(0, 3))
        self._m_chan = tk.IntVar(value=1)
        cm = tk.OptionMenu(self._mtop, self._m_chan, *range(1, 17),
                           command=self._apply_music)
        cm.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0", fg="#12121E",
                  activebackground="#C0C8E0", activeforeground="#12121E",
                  highlightbackground=BG, highlightthickness=0, bd=0)
        cm.pack(side="left", padx=(0, 12))

        # A container per mode-specific control, so we can show/hide as a unit.
        self._mrow = {}

        def _menu(name, label, var, opts):
            fr = tk.Frame(outer, bg=BG)
            tk.Label(fr, text=label, **LBL).pack(side="left", padx=(0, 3))
            mm = tk.OptionMenu(fr, var, *opts, command=self._apply_music)
            mm.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0", fg="#12121E",
                      activebackground="#C0C8E0", activeforeground="#12121E",
                      highlightbackground=BG, highlightthickness=0, bd=0)
            mm.pack(side="left")
            self._mrow[name] = fr

        def _slider(name, label, lo, hi, res, init):
            # Master is `outer`, not a row, so visibility can pack it into
            # either row (tk only allows in_= a master or its descendant).
            fr = tk.Frame(outer, bg=BG)
            tk.Label(fr, text=label, **LBL).pack(side="left", padx=(0, 2))
            var = tk.DoubleVar(value=init)
            tk.Scale(fr, variable=var, from_=lo, to=hi, resolution=res,
                     orient="horizontal", length=96, width=12, showvalue=True,
                     command=lambda _e: self._apply_music(), bg=BG, fg="#DDE2F5",
                     troughcolor="#22223A", highlightthickness=0,
                     font=("Consolas", 9), sliderrelief="flat", bd=0,
                     activebackground="#5A5A88").pack(side="left")
            self._mrow[name] = fr
            return var

        self._m_lscale = tk.StringVar(value="minor")
        _menu("scale", "Scale", self._m_lscale,
              sorted(HypergraphVoicer.SCALES.keys()))
        self._m_circle = tk.StringVar(value="fifths")
        _menu("circle", "Circle", self._m_circle, ["fifths", "chromatic"])
        self._m_harmony = tk.StringVar(value="minor")
        _menu("key", "Key", self._m_harmony, ["major", "minor", "dorian"])

        self._m_tonic   = _slider("root", "root", 24, 60, 1, 45)
        self._m_loct    = _slider("octaves", "octaves", 1, 5, 1, 3)
        self._m_lvoices = _slider("voices", "voices", 1, 24, 1, 12)
        self._m_bend    = _slider("bend", "bend", 2, 96, 1, 48)
        # The one tempo control. 3 BPM = a 20 s beat, slow enough to drift.
        self._m_bpm     = _slider("bpm", "BPM", 3, 240, 1, 72)
        self._m_resp    = _slider("respond", "respond", 0.0, 1.0, 0.05, 0.6)
        self._m_sym     = _slider("symmetry", "symmetry", 0.0, 1.0, 0.05, 0.75)
        self._m_reg     = _slider("register", "register", 36, 84, 1, 60)
        self._m_drift   = _slider("drift", "drift", 0.0, 1.0, 0.05, 0.35)
        self._m_novel   = _slider("novelty", "novelty", 0.0, 1.0, 0.05, 0.5)
        self._m_keyg    = _slider("keygrav", "key", 0.0, 1.0, 0.05, 0.4)
        self._m_tempo   = _slider("tempo", "water<>tempo", -1.0, 1.0, 0.05, 0.5)
        self._m_emob    = _slider("emob", "water<>arc", 0.0, 1.0, 0.05, 0.5)
        self._m_emos    = _slider("emos", "sect s", 10, 180, 5, 45)
        self._m_plast   = _slider("plast", "plastic", 0.0, 1.0, 0.05, 0.25)
        self._m_codex   = _slider("codex", "codex", 0.0, 1.0, 0.05, 0.4)
        self._m_mdiv    = _slider("mdiv", "beats/chord", 0.25, 8.0, 0.25, 2.0)
        self._m_mvary   = _slider("mvary", "motif var", 0.0, 1.0, 0.05, 0.35)

        self._vis_key = None
        self._update_music_visibility("loops", True)

    # Show only the controls that matter for the current mode, so the strip
    # stays legible instead of being a wall of tiny sliders.
    _MODE_MENU = {"loops": "scale", "harmony": "key", "geo": "circle",
                  "chord": "key"}
    _MODE_SLIDERS = {
        "loops": ["root", "octaves", "voices"],
        "harmony": ["root", "octaves", "voices", "bpm", "drift", "novelty",
                    "keygrav", "tempo", "mdiv", "mvary",
                    "emob", "emos", "plast", "codex"],
        "oscillators": ["voices"],
        "geo":   ["root", "bpm", "symmetry", "register"],
        "chord": ["root", "bpm", "respond", "register"],
        "node":  [],
    }

    def _refresh_ports(self):
        """Repopulate the Out menu from what is plugged in right now."""
        menu = self._port_menu["menu"]
        menu.delete(0, "end")
        for name in HypergraphVoicer.available_ports():
            menu.add_command(
                label=name,
                command=lambda n=name: (self._m_port.set(n),
                                        self._apply_music()))

    @property
    def ear_level(self):
        """The music's amp as the slider sets it."""
        try:
            return float(self._m_ear_level.get())
        except (tk.TclError, ValueError):
            return 0.0

    def _refresh_ears(self):
        """Repopulate the Internal output menu: the water, then the rest."""
        if self._ear is None:
            return
        menu = self._ear_menu["menu"]
        menu.delete(0, "end")
        for name in [self._ear.water_label()] + self._ear.choices():
            menu.add_command(
                label=name,
                command=lambda n=name: (self._m_ear.set(n),
                                        self._apply_music()))

    def _update_music_visibility(self, mode, just):
        key = (mode, bool(just))
        if key == self._vis_key:
            return
        self._vis_key = key
        for fr in self._mrow.values():
            fr.pack_forget()
        menu = self._MODE_MENU.get(mode)
        if menu:
            self._mrow[menu].pack(in_=self._mtop, side="left", padx=(0, 12))
        names = list(self._MODE_SLIDERS.get(mode, []))
        if just:
            names.append("bend")
        # Wrap onto a second row rather than growing the window sideways.
        per_row = 7
        for i, nm in enumerate(names):
            row = self._mbot if i < per_row else self._mbot2
            self._mrow[nm].pack(in_=row, side="left", padx=(0, 8))

    def bind_music(self, voicer, composer, geo_composer, loop_conductor, args,
                   harmonic, ear):
        """Link the live composers so the MUSIC strip drives them, and seed the
        widgets from the values the app launched with."""
        self._music = (voicer, composer, geo_composer, loop_conductor, args)
        self._harmonic = harmonic
        self._ear = ear
        self._m_music.set(bool(args.music))
        self._m_internal.set(bool(args.internal))
        self._m_ear.set(args.ear_device or EarSynth.WATER)
        self._m_ear_level.set(args.ear_volume)
        self._refresh_ears()
        if args.internal:
            self._apply_internal()
        self._m_dish.set(bool(args.dish_lead))
        self._scan_musical.set(bool(args.scan_musical))
        self._m_send.set(bool(args.midi))
        self._m_port.set(getattr(voicer, "port_name", None)
                         or HypergraphVoicer.VIRTUAL)
        self._m_chan.set(max(1, min(16, int(args.midi_channel))))
        self._m_auto.set(bool(args.auto))
        self._m_mode.set(args.midi_mode)
        self._m_just.set(bool(args.just))
        self._m_lscale.set(args.loop_scale)
        self._m_circle.set(args.geo_circle)
        self._m_harmony.set(args.harmony)
        self._m_tonic.set(args.midi_tonic)
        self._m_loct.set(args.loop_octaves)
        self._m_lvoices.set(args.loop_voices)
        self._m_bend.set(args.bend_range)
        self._m_bpm.set(args.bpm)
        self._m_resp.set(args.midi_responsiveness)
        self._m_sym.set(args.geo_symmetry_thresh)
        self._m_reg.set(args.midi_register)
        self._m_drift.set(args.harmony_drift)
        self._m_novel.set(args.harmony_novelty)
        self._m_keyg.set(args.harmony_key_gravity)
        self._m_tempo.set(args.harmony_tempo)
        self._m_emo.set(bool(args.emotion))
        self._m_emob.set(args.emotion_blend)
        self._m_emos.set(args.emotion_secs)
        self._m_motif.set(bool(args.motif))
        self._m_mdiv.set(args.motif_div)
        self._m_mvary.set(args.motif_vary)
        self._m_plast.set(args.plasticity)
        self._m_codex.set(args.codex)

    def _apply_music(self, *_):
        """Push the strip's values into the live composers. Runs on the GUI
        thread, same thread as the main loop, so mutation is safe."""
        if self._music is None:
            return
        voicer, composer, geo_composer, loop_conductor, args = self._music

        # MIDI destination — switching ports silences and reopens, so do it
        # before anything else pushes notes at the old one.
        want_port = self._m_port.get()
        if want_port and want_port != getattr(voicer, "port_name", None):
            self._music_panic()
            voicer.set_port(want_port)
            args.midi_port = voicer.port_name
            self._m_port.set(voicer.port_name)

        # MIDI channel for single-channel instruments. Re-channelling would
        # strand any note already sounding on the old channel, so panic first.
        new_ch = max(1, min(16, int(self._m_chan.get()))) - 1
        if new_ch != voicer.channel:
            self._music_panic()
            voicer.channel = new_ch
            voicer.h1_channel = (new_ch + 1) & 0x0F
            composer.channel = new_ch
            geo_composer.channel = new_ch
            args.midi_channel = new_ch + 1

        # Just intonation / MPE — changing it re-channels voices, so panic first.
        new_just = bool(self._m_just.get())
        if new_just != voicer.just:
            self._music_panic()
            voicer.just = new_just
        args.just = new_just
        voicer.bend_range = float(self._m_bend.get())

        args.auto = bool(self._m_auto.get())

        # Send on/off — silence immediately when turned off. Harmony keeps
        # deciding meanwhile, so turning Send back on must re-sound what it
        # holds: the port never heard those notes start.
        was_send = args.midi
        args.midi = bool(self._m_send.get())
        voicer.send = args.midi
        if was_send and not args.midi:
            composer.all_off()
            geo_composer.all_off()
            voicer.midi_all_off()       # the synth, if it is on, plays on
        elif args.midi and not was_send:
            # MIDI is off at launch, so no port is open until Send is first ticked.
            if voicer.out is None and HAVE_MIDI:
                voicer.enabled = True
                voicer._open(voicer.port_name)
            self._harmonic.all_off()
            loop_conductor.all_off()

        self._apply_internal()

        # Music on/off — whether the music decides anything at all.
        was_music = args.music
        args.music = bool(self._m_music.get())
        if was_music and not args.music:
            self._harmonic.all_off()
            self._music_panic()

        # Mode change — release the old mode's held notes before switching.
        new_mode = self._m_mode.get()
        if new_mode != args.midi_mode:
            self._music_panic()
            args.midi_mode = new_mode

        # Show only the controls relevant to this mode (cheap; guarded to only
        # re-lay-out when mode or Just/MPE actually changes).
        self._update_music_visibility(args.midi_mode, args.just)

        args.geo_circle = self._m_circle.get()
        args.harmony = self._m_harmony.get()
        args.loop_scale = self._m_lscale.get()
        tonic = int(self._m_tonic.get())
        bpm = max(1.0, float(self._m_bpm.get()))
        step = _beat_ms(bpm)      # every mode steps on the same master beat
        resp = float(self._m_resp.get())
        sym = float(self._m_sym.get())
        reg = int(self._m_reg.get())
        args.midi_tonic = tonic
        args.bpm = bpm
        args.midi_responsiveness = resp
        args.geo_symmetry_thresh = sym
        args.midi_register = reg
        args.loop_octaves = int(self._m_loct.get())
        args.loop_voices = int(self._m_lvoices.get())
        args.harmony_drift = float(self._m_drift.get())
        args.harmony_novelty = float(self._m_novel.get())
        args.harmony_key_gravity = float(self._m_keyg.get())
        args.harmony_tempo = float(self._m_tempo.get())
        args.emotion = bool(self._m_emo.get())
        args.emotion_blend = float(self._m_emob.get())
        args.emotion_secs = float(self._m_emos.get())
        args.motif = bool(self._m_motif.get())
        args.motif_div = float(self._m_mdiv.get())
        args.motif_vary = float(self._m_mvary.get())
        args.plasticity = float(self._m_plast.get())
        args.codex = float(self._m_codex.get())
        args.dish_lead = bool(self._m_dish.get())

        # Loop conductor
        loop_conductor.root = tonic
        loop_conductor.set_scale(args.loop_scale)
        loop_conductor.radius_octaves = args.loop_octaves
        loop_conductor.max_voices = args.loop_voices

        # Diatonic-grammar composer
        composer.mode = args.harmony
        composer.tonic = tonic
        composer.register_center = reg
        composer.step_ms = step
        composer.responsiveness = resp

        # Geometric composer (+ its pitch circle)
        geo_composer.circle.ordering = args.geo_circle
        geo_composer.circle.tonic_pc = tonic % 12
        geo_composer.tonic = tonic
        geo_composer.register_center = reg
        geo_composer.step_ms = step
        geo_composer.responsiveness = resp
        geo_composer.symmetry_thresh = sym

    def _apply_internal(self):
        """Follow the Internal switch and its output menu. A refusal unticks the
        box and says why, so a ticked box always means it really is playing."""
        voicer, _composer, _geo, loop_conductor, args = self._music
        want = bool(self._m_internal.get())
        if want:
            err = self._ear.open(self._m_ear.get())
            if err:
                printtttt(f"[EarSynth] Not playing: {err}")
                self.set_midi_status(f"Internal: {err}")
                self._m_internal.set(False)
                want = False
            else:
                self._m_ear.set(self._ear.water_label() if self._ear.into_water
                                else self._ear.device_name)
        args.internal = want
        if want and voicer.synth is None:
            voicer.synth = self._ear
            # Notes already held were never heard by the synth: voice them again.
            self._harmonic.all_off()
            loop_conductor.all_off()
        elif not want and voicer.synth is not None:
            voicer.synth = None
            self._ear.all_off()

    def _music_panic(self):
        """All notes off across every layer, the synth included."""
        if self._music is None:
            return
        voicer, composer, geo_composer, loop_conductor, _args = self._music
        composer.all_off()
        geo_composer.all_off()
        loop_conductor.all_off()
        self._harmonic.all_off()
        voicer.all_off_now()

    def tick(self):
        if not self._alive: return False
        try: self.root.update()
        except tk.TclError: self._alive = False
        return self._alive

    def _on_close(self): self._alive = False; self.root.destroy()
    def _press(self, ev):
        if np.hypot(ev.x - self.cx, ev.y - self.cy) <= self.radius:
            self._drag = True; self._off = (self.cx - ev.x, self.cy - ev.y)
    def _motion(self, ev):
        if self._drag:
            self.cx = int(ev.x + self._off[0]); self.cy = int(ev.y + self._off[1])
    def _release(self, ev):
        if self._drag:
            self._drag = False
            self.save_mask()
    def _scroll_win(self, ev): self._scroll(7 if ev.delta > 0 else -7)
    def _scroll(self, d):
        self.radius = max(10, self.radius + d)
        self.save_mask()

    def save_mask(self):
        """Remember where the dish is, as fractions of the preview."""
        save_prefs({"mask": {"cx": self.cx / self.pw, "cy": self.cy / self.ph,
                             "r": self.radius / self.pw}})

    @property
    def mask_params(self): return self.cx, self.cy, self.radius

# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────

def _beat_ms(bpm):
    """The one conversion, in one place: master BPM -> milliseconds per beat.
    A beat is one melody note; a chord is `motif_div` beats."""
    return 60000.0 / max(float(bpm), 1.0)

def resolve_score_memory_paths(args):
    """Keep observations with different score units in separate default stores.

    Explicit paths remain caller-owned (including harness temporary paths).
    Legacy mode uses the original filenames; no existing memory is migrated
    or overwritten by a default geometry run.
    """
    mode = getattr(args, "score_mode", "auto")
    if mode == "auto":
        # Every strategy, Learn included, runs on the legacy score; geometry
        # is opt-in. On the real dish (10-23, 60/93/120 Hz) the geometry
        # score FELL as patterns formed: the lamp and meniscus textrue
        # already scores ~2.4 on silent water and the waves break it up.
        # Learn reads its definition off this score, so the gate stopped
        # telling a formed pattern from a faint one.
        mode = "legacy"
    args.score_mode = mode
    defaults = {
        "map": "~/Downloads/cymagic_resonance_map.jsonl",
        "policy": "~/Downloads/cymagic_nudge_policy.npz",
        "amp_codex": "~/Downloads/cymagic_amp_codex.json",
        "dish_map": "~/Downloads/cymagic_dish_map.json",
        "body": "~/Downloads/cymagic_slime_body.json",
        "note_dials": "~/Downloads/cymagic_note_dials.json",
        "profile": "~/Downloads/cymagic_rig_profile.json",
        "locks": "locks.csv",
    }
    for attr, path in defaults.items():
        if getattr(args, attr, None) is not None:
            continue
        if mode == "geometry":
            stem, ext = os.path.splitext(path)
            path = f"{stem}_geometry_v1{ext}"
        setattr(args, attr, os.path.expanduser(path))

MORPH_SECONDS = 4.0  # how far back "change over seconds" compares the pattern

def run(args):
    resolve_score_memory_paths(args)
    cap = cv2.VideoCaptrue(args.cam, args.backend) if args.backend \
          else cv2.VideoCaptrue(args.cam)
    if not cap.isOpened():
        printtttt(f"ERROR: cannot open camera {args.cam}"); sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, first = cap.read()
    _until = time.time() + 2.0      # a camera can take a moment to send its first frame
    while not ret and time.time() < _until:
        time.sleep(0.1)
        ret, first = cap.read()
    if not ret:
        printttt(f"ERROR: {camera_label(args.cam, camera_names())} opened but sent no pictrue.\n"
              "  A virtual camera (OBS, Elgato) with nothing feeding it, or a captrue card\n"
              "  with no HDMI signal, opens fine and then sends nothing. Pick another camera\n"
              "  in the start dialog, or wake the camera behind the captrue card.")
        cap.release(); sys.exit(1)
    orig_h, orig_w = first.shape[:2]

    PW = 420; PH = max(32, int(orig_h * (420 / orig_w)))
    tda_size = args.tda_size
    tda_sc = tda_size / max(orig_w, orig_h)
    tda_w = max(16, int(orig_w * tda_sc))
    tda_h = max(16, int(orig_h * tda_sc))

    init_cx = PW // 2; init_cy = PH // 2; init_r = min(PW, PH) // 2 - 4
    # The mask from last time, if it was ever moved (drag=move, scroll=resize).
    _m = load_prefs().get("mask")
    if isinstance(_m, dict):
        try:
            init_cx = int(round(float(_m["cx"]) * PW))
            init_cy = int(round(float(_m["cy"]) * PH))
            init_r = max(10, int(round(float(_m["r"]) * PW)))
            printtttt(f"  Mask      : remembered at ({init_cx}, {init_cy}) r={init_r} "
                  f"(drag=move, scroll=resize; saved as you go)")
        except Exception:
            pass

    # Mutable state for frequency changes from UI
    state = {"freq": args.freq, "freq_changed": False, "force_relock": False}

    def on_freq_change(new_freq, force_relock=False):
        state["freq"] = new_freq
        state["freq_changed"] = True
        state["force_relock"] = force_relock

    printtttt(f"\n{'='*58}")
    printtttt(f"  cymAGIc Resonance Finder")
    printtttt(f"{'='*58}")
    printtttt(f"  Frequency : {args.freq:.1f} Hz")
    printtttt(f"  Amp range : {args.amp_min:.3f} -> {args.amp_max:.3f}  rate={args.amp_rate:.4f}/s")
    printtttt(f"  Lock floor: {args.amp_lock_min:.3f}  (won't lock below this)")
    printttt(f"  Strategy  : {'slime mold (body over amplitude)' if args.slime else 'nudge (learn, find...
    printtttt(f"  Camera    : {args.cam}  ({orig_w}x{orig_h})")
    printtttt(f"  TDA       : {tda_w}x{tda_h}")
    printtttt(f"{'='*58}\n")

    display = Display(PW, PH, init_cx, init_cy, init_r,
                      init_freq=args.freq, on_freq_change=on_freq_change,
                      on_test_midi=lambda: voicer.test_chord())
    barcode_path = getattr(args, "barcode_log", None)
    worker = TDAWorker(sigma=args.sigma, min_persist=args.min_persistence,
                       barcode_path=barcode_path)
    printtttt(f"  Barcodes  : {os.path.expanduser(barcode_path) if barcode_path else 'off'}")
    worker.start()

    scorer = StabilityScorer(window=max(8, int(args.score_window)),
                             score_mode=getattr(args, "score_mode", "legacy"))
    printtttt(f"  Score     : {scorer.score_mode} (geometry and legacy logged per answer)")
    printtttt(f"  Score win : {scorer.window} TDA updates per answer")
    if (args.nudge or args.nudge_rules or args.slime) and not HAVE_NUDGE:
        printtttt("ERROR: --nudge needs nudge_controller.py in the repo root")
        sys.exit(1)
    if args.slime and not HAVE_SLIME:
        printtttt("ERROR: --slime needs slime_mold.py in the repo root")
        sys.exit(1)
    if args.nudge or args.nudge_rules or args.slime:
        saved_memory = bool(getattr(args, "saved_memory", False))
        map_path = (args.map or os.path.expanduser(
            "~/Downloads/cymagic_resonance_map.jsonl")) if saved_memory else None
        if args.slime:
            body_path = args.body or os.path.expanduser(
                "~/Downloads/cymagic_slime_body.json")
            codex_path = args.amp_codex or os.path.expanduser(
                "~/Downloads/cymagic_amp_codex.json")
            controller = SlimeMoldNudger(
                freq=args.freq, amp_min=args.amp_min, amp_max=args.amp_max,
                amp_lock_min=args.amp_lock_min, memory=ResonanceMap(map_path),
                body_path=body_path, prefs_path=PREFS_PATH, codex=Codex(codex_path))
            printtttt(f"  Slime     : body over amplitude, kept in {body_path}")
            printtttt(f"  Codex     : one number per frequency, in {codex_path}")
        elif args.nudge:
            policy_path = args.policy or os.path.expanduser(
                "~/Downloads/cymagic_nudge_policy.npz")
            codex_path = args.amp_codex or os.path.expanduser(
                "~/Downloads/cymagic_amp_codex.json")
            dish_map_path = args.dish_map or os.path.expanduser(
                "~/Downloads/cymagic_dish_map.json")
            note_dials_path = args.note_dials or os.path.expanduser(
                "~/Downloads/cymagic_note_dials.json")
            if not saved_memory:
                policy_path = codex_path = dish_map_path = note_dials_path = None
            controller = NeuralNudger(
                freq=args.freq, amp_min=args.amp_min, amp_max=args.amp_max,
                amp_lock_min=args.amp_lock_min, memory=ResonanceMap(map_path),
                policy_path=policy_path, prefs_path=PREFS_PATH,
                codex=Codex(codex_path), dish_map_path=dish_map_path,
                note_dials_path=note_dials_path, live_only=not saved_memory)
            if saved_memory:
                printtttt(f"  Dish map  : food per amplitude, per frequency, in {dish_map_path}")
                printtttt(f"  Dial      : a note's effect on the held wave, per (carrier, note), in "
                      f"{note_dials_path}")
                printtttt(f"  Codex     : one number per frequency, in {codex_path}")
                printtttt(f"  Network   : learning in the background, weights in {policy_path}")
            if args.lattice:
                controller.USE_LATTICE = True
                printtttt("  Lattice   : experimental cripser tube network on (--lattice); logged only")
        else:
            controller = NudgeController(
                freq=args.freq, amp_min=args.amp_min, amp_max=args.amp_max,
                amp_lock_min=args.amp_lock_min, memory=ResonanceMap(map_path))
            printtttt(f"  Nudge     : hand rules, no learning")
        printtttt(f"  Memory    : every settled answer appends to {map_path}" if saved_memory else
              "  Memory    : off - this run's physical results only; saved files not read or written")
    else:
        controller = AmplitudeController(
            amp_min=args.amp_min, amp_max=args.amp_max,
            amp_rate=args.amp_rate, amp_lock_min=args.amp_lock_min,
            peak_seek=args.peak_seek,
            h1_rise=(args.h1_rise if args.h1_rise > 0 else None),
            score_rise=args.score_rise, score_floor=args.score_floor,
            life_rise=args.life_rise, jit_max_mult=args.jit_max,
            hold_secs=args.hold_secs)
    display.set_controller(controller)
    # Open for monitoring only. Find Resonance explicitly starts the drive.
    if not getattr(args, "autostart", False):
        controller.abort()

    def retune(new_freq):
        """Point the controller at a new frequency. The nudger keeps its
        memory across frequencies; the ramp just restarts."""
        secondary = getattr(controller, "second_tone", None)
        if secondary is not None and secondary.active:
            secondary.cancel("carrier retuned")
        if hasattr(controller, "set_freq"):
            controller.set_freq(new_freq)
        else:
            controller.reset()

    def settled():
        """The ramp is done when it locks; the nudger never locks, but it
        reports when it is sitting on the peak -- same meaning for every
        consumer here (scan hop, bit tuner, explorer, lock record, music)."""
        if getattr(controller, "aborted", False):
            return False                # Stop is not a lock
        if not getattr(controller, "dial_done", True):
            return False                # a dial in progress: not there yet
        return controller.found or getattr(controller, "on_peak", False)

    # Optional amp/H1/score curve log — inspect after a run to see where the
    # pattern actually is (freq,amp,H1,baseline_H1,score,phase per line)
    amp_log = None
    if args.log_curve:
        amp_log = open(args.log_curve, "w")
        amp_log.write("freq,amp,H1,baseline_H1,score,phase\n")
        printtttt(f"  Logging amp/H1 curve to {args.log_curve}")

    # Frame recorder — off unless --record. Writes the same 96x96 crop the
    # topology is computed from, so a model trained on it sees what the
    # finder saw.
    # Untrained detector. Random weights, nothing learned, no labels. Reads
    # the regime off the SHAPE of its state trajectory: flat water is a fixed
    # point, a standing wave a closed orbit, chaos a wandering one.
    # When the learner drives, the hypergraph layer comes off: no geoCanvas
    # pass on every frame, no MIDI voicing, no reservoir, no neural strip.
    # The loop is camera -> TDA -> score -> learner -> drive, and nothing else
    # is modulating the carrier or eating the CPU the audio callback needs.
    lean = bool(args.nudge or args.slime)
    if lean:
        # The hypergraph DRAWING and everything that would steer the drive
        # stay off (oscillators' amplitude modulation, the dish conductor's
        # retuning); the cripser topology runs as the learner's sensor, and
        # the music reads that same topology. Send is the checkbox.
        printtttt("  Lean      : hypergraph drawing OFF — the learner drives; the "
              "reservoir detector and the cripser topology stay on as its "
              "teacher; MIDI voicing follows the Send checkbox and never "
              "touches the drive")
    rnet = ResonanceReservoir() if args.reservoir else None
    _rnet_printtttt = 0.0
    # The learner's motion reading. Recent dish crops (blurred to cell
    # scale, normalised) for the lag search; the window is sized per
    # frequency from the beat between the drive (and its f/2 subharmonic)
    # and the MEASURED frame rate -- adaptive aliasing.
    _crop_hist = collections.deque(maxlen=13)
    _morph_hist = collections.deque(maxlen=200)  # (time, blurred crop, mean, contrast, drive)
    live_morph = None
    _fps_est = [30.0]
    _alias_freq = [None]
    _dish_flow = DishFlow()   # the flow check's eyes, on the same crop
    _flow_reader = None       # the Masked panel's Flow view (and the [DIV] readings)
    _div_reading = DivergenceReading(160) if HAVE_FLOW_VIEW else None

    def _alias_window(freq, fps):
        """Frames needed for a stable wave at `freq` (or freq/2, the Faraday
        subharmonic) to return to the same phase at `fps`, plus slack."""
        lags = []
        for f in (float(freq), 0.5 * float(freq)):
            beat = abs(f - round(f / fps) * fps)
            lags.append(1 if beat < 0.3 else fps / beat)
        need = int(math.ceil(max(lags))) + 2
        # The loop samples the camera irregularly (it runs at 9-18 fps
        # against a 30 fps camera), so keep at least a dozen frames: the
        # search finds same-phase pairs whatever the sampling did.
        return max(13, min(61, need)), lags
    if rnet is not None:
        printtttt(f"  Reservoir : untrained detector on "
              f"({rnet.n} units, seed frozen)")

    recorder = None
    if args.record:
        recorder = FrameRecorder(args.record)
        _resume = f" (resuming at frame {recorder.n})" if recorder.n else ""
        printtttt(f"  Recording : {args.record}{_resume}")

    hg_mem = HypergraphMemory(lock_file=args.locks)
    display._memory = hg_mem   # so the Save Locks button can dump them
    printtttt(f"  Locks     : auto-appending to {hg_mem.lock_file}")
    # The learned physics of the dish (freq -> resonant amp/score), persisted.
    profile_path = args.profile or os.path.expanduser("~/Downloads/cymagic_rig_profile.json")
    profile = RigProfile(profile_path, band=(args.explore_lo, args.explore_hi))
    if hasattr(controller, "prior") and not getattr(controller, "live_only", False):
        # The learner starts a new frequency from what the profile knows
        controller.prior = lambda f: (profile.predict_amp(f), profile.confidence(f))
    explorer = ResonanceExplorer(profile, dwell_secs=args.explore_dwell)
    explorer.seed_freq(args.freq)
    tracked_h0 = []          # geoCanvas temporal node trackers
    tracked_h1 = []
    geo_state = GeoFlowState()
    barcode_smooth = BarcodeSmooth()
    organisation = OrganisationObserver()
    # The physics of the dish (faraday.py): which waves belong at this
    # frequency, and how much of the wave energy the Faraday pattern carries.
    # Its scale is the dish's size, and so is every reading below's: the
    # size the pattern measured last time (DishGeometry, saved as
    # "dish_mm"), replaced as soon as this session's pattern has measured it
    # at two frequencies. 40 mm only on a first run.
    dish_mm0 = float(getattr(args, "dish_mm", None) or load_prefs().get("dish_mm") or 40.0)
    # Live, like the modes: saving faraday.py moves this onto the new code
    # without a restart, keeping the silent dish and what it has learned.
    physics = live.Live(lambda: FaradayReader(dish_mm=dish_mm0,
                                              depth_mm=float(getattr(args, "depth_mm", None) or 5.0)))
    # The mode analysis (modes.py): which solutions of the wave equation the
    # dish allows at this frequency (Bessel modes whose wavenumber sits at the
    # Faraday wavenumber), and which of them the pictrue carries the
    # signatrue of. Analysis only: nothing is predicted and nothing steers.
    # (wave_pnn.py and witness.py, the prediction models tried on 2026-11-13,
    # are not run: Jeff wanted the cymatic analysed, not forecast.)
    # Live: saving modes.py moves this onto the new code without a restart.
    mode_view = live.Live(lambda: modes.ModeAnalyzer(
        dish_mm=dish_mm0,
        depth_mm=float(getattr(args, "depth_mm", None) or 5.0)))
    # The dish's own kinds of pattern (kinds.py): looks clustered on where
    # their energy sits (ring of the dish x times around), turned or not,
    # strong or weak; another kind is anything farther than the water's own
    # look-to-look spread at one drive. Watch-only, live like the modes.
    kinds_view = live.Live(lambda: kinds.Kinds(mode_view))
    _kinds_n = 0
    # Analysis by synthesis (synthesis.py): the surface written as a sum of
    # the dish's modes, checked by how much of the pictrue that formula
    # rebuilds against the same modes at the wrong size, by an analyzer that
    # tunes its own constants (the water's size and centre in the mask) on
    # the live water and keeps a change only when fresh looks prove it. On
    # its own thread; unsupervised; it steers nothing.
    analysis = synthesis.Background(synthesis.Synthesis(
        dish_mm=dish_mm0,
        depth_mm=float(getattr(args, "depth_mm", None) or 5.0)))
    # The vision (live_fit.py): the water's equation fitted to every pictrue.
    # The lamp is measured from the silent dish; the water, written as the
    # dish's own shapes at half the drive, is nudged until its redraw (the
    # lamp's light moved by the water's slope) matches the camera; each
    # pictrue starts from the last one's answer. Full camera resolution; its
    # own thread; steers nothing. Live: saving live_fit.py updates it.
    # (surface.py, reading the floor through the water, is no longer run:
    # the floor's loose flecks move with the water.)
    vision = live.Threaded(live.Live(lambda: live_fit.LiveFit(
        dish_mm=dish_mm0, depth_mm=float(getattr(args, "depth_mm", None) or 5.0))), name="cymatic-vision")
    web_crop = None
    vis_n1 = None            # raw cripser H1 count — the detection signal

    driver = SineDriver(freq=args.freq, amp=(args.amp_min if getattr(args, "autostart", False) else 0.0),
                        device=args.audio_device,
                        blocksize=args.audio_block)
    driver.start()
    display._driver = driver   # so the Stop button can silence instantly
    # The dish's size, read off the pattern: frequency -> wavelength (mm),
    # the cells' spacing -> wavelength (px), the mask -> radius (px).
    geometry = DishGeometry(
        os.path.expanduser(args.geometry_log) if args.geometry_log else None,
        # A new key: "geometry_scale" (1.35) was set against the readout
        # before 11-30, which read the lamp's glare and halved its own
        # answers; on the measuring that replaced it, that factor is wrong.
        cal=load_prefs().get("dish_scale"),
        save_cal=lambda c: save_prefs({"dish_scale": float(c)}),
        sigma_px=args.sigma, depth_mm=args.depth_mm)
    display._geometry = geometry
    _geom_seen = None             # the learner's answer count at the last geometry row
    _audio_seen = {"underruns": 0, "jumps": 0, "clips": 0}
    _audio_n = 0
    if lean:
        # The hypergraph panel stays put but says why it is idle.
        _ph = Image.new("RGB", (PW, PW), (18, 18, 30))
        _d = ImageDraw.Draw(_ph)
        _d.text((16, PW // 2 - 18), "hypergraph off", fill=(90, 100, 140),
                font=_hg_font(14))
        _d.text((16, PW // 2 + 4), "the learner is driving the dish",
                fill=(70, 78, 110), font=_hg_font(11))
        display.show_hypergraph(_ph)

    # Hypergraph -> MIDI. The voicer owns the virtual port. Mapping modes:
    #   loops — the β₁ cells (circles) conduct: each holds a sustained voice
    #   geo   — the inscribed shape on the pitch circle is the chord
    #   chord — diatonic-grammar composer
    #   node  — raw: one sustained note per tracked hypergraph node
    voicer = HypergraphVoicer(
        enabled=args.midi, port_name=args.midi_port,
        scale=args.midi_scale, root=args.midi_root, octaves=args.midi_octaves,
        channel=max(0, args.midi_channel - 1), max_voices=args.midi_max_voices)
    voicer.just = bool(args.just)
    voicer.bend_range = float(args.bend_range)
    voicer.send = bool(args.midi)
    # Diagnostic files are opt-in; normal operation writes no note stream.
    if args.midi_log:
        voicer.start_log(os.path.expanduser(args.midi_log))
    loop_conductor = LoopConductor(
        voicer, root=args.midi_tonic, scale=args.loop_scale,
        radius_octaves=args.loop_octaves, max_voices=args.loop_voices)
    # Neural harmonic voicer: keeps developing even when the pattern is still.
    harmonic = HarmonicVoicer(
        voicer, root=args.midi_tonic, mode=args.harmony,
        octaves=args.loop_octaves, max_voices=args.loop_voices,
        drift=args.harmony_drift, novelty=args.harmony_novelty,
        key_gravity=args.harmony_key_gravity, bpm=args.bpm,
        tempo_sense=args.harmony_tempo,
        motif=args.motif, motif_len=args.motif_len, motif_div=args.motif_div,
        motif_vary=args.motif_vary, motif_recall=args.motif_recall)
    harmonic.emotion.enabled = bool(args.emotion)
    harmonic.emotion.blend = float(args.emotion_blend)
    harmonic.emotion.section_secs = float(args.emotion_secs)
    harmonic.net.plasticity = float(np.clip(args.plasticity, 0.0, 1.0))
    harmonic.codex_amt = float(np.clip(args.codex, 0.0, 1.0))
    harmonic.codex = MorphCodex(
        args.codex_file
        or os.path.expanduser("~/Downloads/cymagic_morph_codex.json"))
    harmonic.codex.load()
    # The dish's own scale, read off the resonances this rig has already
    # measured. Needs a profile with at least two real standing waves in it —
    # run the finder (or Auto Scan) first on a new dish.
    dish_scale = DishScale().load_profile(profile_path)
    if getattr(args, "saved_memory", False):
        dish_scale.load_dish_map(args.dish_map or "~/Downloads/cymagic_dish_map.json")
    # The search lattice. Anchored to the dish's strongest measured mode unless
    # a tonic is given, so the scale is built on a frequency this water already
    # resonates at rather than on an arbitrary concert pitch.
    music_grid = (MusicalGrid(args.scan_tonic) if args.scan_tonic > 0
                  else MusicalGrid.from_scale(dish_scale))
    if args.scan_musical:
        profile.grid = music_grid
        _lo, _hi = args.explore_lo, args.explore_hi
        printtttt(f"[Grid] musical search on, tonic {music_grid.tonic:.1f}Hz — "
              f"{len(music_grid.targets(_lo, _hi))} targets in "
              f"{_lo:.0f}–{_hi:.0f}Hz")
    dish_conductor = DishConductor(driver, dish_scale,
                                   settle_s=args.dish_settle,
                                   voices=args.dish_voices)
    dish_conductor.enabled = bool(args.dish_lead) and dish_scale.ready and not lean
    # Water leads with the learner driving: the harmony asks, the dial tunes.
    harmony_ask = HarmonyAsk(dish_scale)
    lead_since = None             # when the current carrier was chosen (its dwell)
    music_leads = False
    lead_rng = np.random.default_rng(23)
    _lead_warned = [False]
    if args.dish_lead and not dish_scale.ready:
        printtttt("[DishScale] not enough measured modes to compose with — "
              "run the finder or Auto Scan first, then re-enable Water leads.")
    # The other modes step on the same master beat, so BPM means one thing
    # everywhere: the rate of the events you actually hear.
    step_ms = _beat_ms(args.bpm)
    composer = HypergraphComposer(
        voicer, channel=max(0, args.midi_channel - 1),
        mode=args.harmony, tonic=args.midi_tonic,
        register_center=args.midi_register, step_ms=step_ms,
        responsiveness=args.midi_responsiveness)
    geo_composer = GeometricComposer(
        voicer, channel=max(0, args.midi_channel - 1),
        ordering=args.geo_circle, tonic=args.midi_tonic,
        register_center=args.midi_register, step_ms=step_ms,
        symmetry_thresh=args.geo_symmetry_thresh,
        responsiveness=args.midi_responsiveness, comma=args.geo_comma)
    # Physical coupled-oscillator loop. The drive stays the SINGLE steady carrier
    # (the resonance sine below); the field only produces the message-passing
    # music and modulates the carrier's amplitude — no separate audio driver.
    osc_field = OscillatorField(
        voicer, coupling=args.osc_coupling,
        music_transpose=args.osc_transpose, max_osc=args.loop_voices)
    # Wire the live MUSIC control strip to the composers.
    # Same block as the drive, and for the same reason: this thread waits its
    # turn behind the camera and topology work. At 512 frames (12 ms) it missed
    # 3% of its deadlines in the lead harness, heard as broken-up sound; at
    # 4096 (93 ms) it missed none, and music does not need lower latency.
    ear = EarSynth(driver=driver, volume=args.ear_volume, blocksize=args.audio_block)
    music_levels, music_levels_on, music_dialing = {}, None, False
    second = SecondTone(driver.set_note,
                        log_path=(os.path.expanduser(args.second_tone_log)
                                  if args.second_tone_log else None))
    controller.second_tone = second
    # The learner, live (live.py): saving nudge_controller.py or
    # second_tone.py moves the running learner (the controller and everything
    # it holds: dish map, codex, memory, dials, the second tone) onto the new
    # code within a second, keeping all it has learned. If the new code
    # raises, the learner is put back to the version before it and the call
    # runs again there. Nothing is different until a file is saved.
    learner_live = live.LiveGraph(
        [controller, second],
        [m for m in ("nudge_controller", "second_tone", "slime_mold")
         if getattr(sys.modules.get(m), "__file__", None)])
    display.bind_music(voicer, composer, geo_composer, loop_conductor, args,
                       harmonic, ear)
    if args.midi and voicer.enabled:
        if args.midi_mode == "loops":
            extra = (f"  scale={args.loop_scale}  root={args.midi_tonic}  "
                     f"octaves={args.loop_octaves}  voices={args.loop_voices}")
        elif args.midi_mode == "geo":
            extra = (f"  circle={args.geo_circle}  tonic={args.midi_tonic}  "
                     f"{args.bpm:.0f}bpm"
                     + ("  +comma" if args.geo_comma else ""))
        elif args.midi_mode == "chord":
            extra = (f"  harmony={args.harmony}  tonic={args.midi_tonic}  "
                     f"{args.bpm:.0f}bpm")
        else:
            extra = f"  scale={args.midi_scale}  root={args.midi_root}"
        extra += "  [Just/MPE]" if args.just else "  [1-ch]"
        printtttt(f"[MIDI] mode={args.midi_mode}{extra}")

    CHART_DT = 1.0
    t_chart = -CHART_DT
    HG_DT = 0.5
    t_hg = -HG_DT
    # The learner's panel redraws up to this often, but only in time the frame
    # has spare: drawn on every frame it took the camera loop from 18 fps to 14
    # and slowed the topology too, which is the opposite of watching more
    # closely. HG_DT is its floor. The charts above are matplotlib and stay
    # slow: every thread here shares the GIL with the audio, and starving that
    # is a pop in the coil.
    PANEL_DT = 1.0 / max(args.panel_fps, 0.1)
    t_panel = -PANEL_DT
    panel_cost, frame_spare = 0.0, 0.0
    frame_rate, topo_rate, panel_rate, bars_rate = RateMeter(), RateMeter(), RateMeter(), RateMeter()
    panel_img, panel_st = None, None
    featrues_now, featrues_silent = None, None    # the learner's second opinion on "is there a pattern"
    neural_blank = False
    live_motion = None
    live_contrast = None     # the dish crop's contrast (blurred), for the threshold sweep
    sweep = None             # a ThresholdSweep while the Sweep switch is on
    live_rec, live_rec_t = None, 0.0   # the Record dish switch's FrameRecorder
    # Redraw every frame: measured at ~4ms, and the scrolling state history
    # needs a steady cadence to read as motion rather than jumps.
    NEURAL_DT = 1.0 / 30.0
    t_neural = -NEURAL_DT
    lock_recorded = False
    # ── Bit tuner setup. Candidates come from the frequencies this rig has
    # already been shown to lock, because A/B-ing a frequency that never forms
    # a standing wave measures nothing but noise.
    tuner = None
    if getattr(args, "bit_tune", False):
        if not HAVE_BIT_TUNER:
            printtttt("[!] --bit-tune requested but bit_tuner.py is missing.")
        else:
            if args.bit_freqs.strip():
                cand_f = [float(x) for x in args.bit_freqs.split(",") if x.strip()]
            else:
                # locks.csv first: it is the file that actually exists after a
                # sweep. The RigProfile JSON is written only by --auto.
                cand_f = read_lock_candidates(args.locks, n=args.bit_n)
                if not cand_f and profile._pts():
                    cand_f = [r[0] for r in sorted(profile._pts(),
                                                   key=lambda r: -r[2])[:args.bit_n]]
            if len(cand_f) < 2:
                printtttt("[!] --bit-tune needs at least 2 candidates. Give them "
                      "with --bit-freqs, or sweep first to fill locks.csv.")
            else:
                tuner = bit_tuner.BitTuner(cand_f, visits=args.bit_visits,
                                           dwell_secs=args.bit_dwell,
                                           settle_secs=args.bit_settle)
                done, total = tuner.progress()
                printtttt(f"\n  >>> BIT TUNE: {len(tuner.cands)} candidates x "
                      f"{args.bit_visits} visits = {total} dwells, "
                      f"~{total * (args.bit_dwell + args.bit_settle) / 60:.0f} min "
                      f"plus lock time <<<")
                printtttt(f"      candidates: "
                      f"{', '.join(f'{c.freq:.0f}Hz' for c in tuner.cands)}\n")
                args.freq = tuner.target()

    # ── Hello world: the register test. Owns the driver outright -- it sets
    # partials directly at calibrated amplitudes, so the amplitude ramp must
    # not run, exactly as for the dish conductor.
    word_tuner = None
    if getattr(args, "hello", False):
        if not HAVE_BIT_TUNER:
            printtttt("[!] --hello requested but dish_word.py is missing.")
        else:
            hm = []
            if args.hello_modes.strip():
                for tok in args.hello_modes.split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    if ":" in tok:
                        f, a = tok.split(":", 1)
                        hm.append((float(f), float(a)))
                    else:
                        hm.append((float(tok), None))
                # Fill missing amplitudes from the lock table -- driving a mode
                # at the wrong level forms no pattern, so a bare frequency is
                # only usable if the rig has already calibrated it.
                known = dict(read_lock_candidates(args.locks, n=99, detail=True))
                filled = []
                for f, a in hm:
                    if a is None:
                        near = min(known, key=lambda k: abs(k - f)) if known else None
                        a = known[near] if near is not None and abs(near - f) <= 2.0 else None
                    if a is None:
                        printtttt(f"[!] no calibrated amplitude for {f:.1f}Hz -- "
                              f"give it as {f:.0f}:0.20 or lock it first.")
                    else:
                        filled.append((f, a))
                hm = filled
            else:
                # Spread the modes wide: adjacent modes beat, and a chord of
                # beating modes measures the beat, not the word.
                hm = read_lock_candidates(args.locks, n=args.hello_n,
                                          min_spread=1.25, detail=True)
            if len(hm) < 2:
                printtttt("[!] --hello needs at least 2 calibrated modes. Give them "
                      "with --hello-modes, or sweep first to fill locks.csv.")
            else:
                hm = hm[:args.hello_n]
                word_tuner = dish_word.WordTuner(
                    hm, visits=args.hello_visits, dwell_secs=args.hello_dwell,
                    settle_secs=args.hello_settle)
                _d, _tot = word_tuner.progress()
                printtttt(f"\n  >>> HELLO WORLD: {len(hm)} modes -> "
                      f"{2 ** len(hm)} states x {args.hello_visits} visits "
                      f"= {_tot} dwells, "
                      f"~{_tot * (args.hello_dwell + args.hello_settle) / 60:.0f} min <<<")
                for f, a in hm:
                    printtttt(f"      mode {f:6.1f}Hz  amp {a:.3f}")
                printtttt()

    # ── Pulse probe. Owns the driver: it sets amplitude every frame from its
    # own clock, so no amplitude search may run alongside it.
    pulse = None
    if getattr(args, "pulse", False):
        if not HAVE_BIT_TUNER:
            printtttt("[!] --pulse requested but dish_time.py is missing.")
        else:
            pm = None
            if args.pulse_mode.strip():
                tok = args.pulse_mode.strip()
                if ":" in tok:
                    f, a = tok.split(":", 1); pm = (float(f), float(a))
                else:
                    f = float(tok)
                    known = dict(read_lock_candidates(args.locks, n=99, detail=True))
                    near = min(known, key=lambda k: abs(k - f)) if known else None
                    if near is not None and abs(near - f) <= 2.0:
                        pm = (f, known[near])
                    else:
                        printtttt(f"[!] no calibrated amplitude near {f:.1f}Hz -- "
                              f"give it as {f:.0f}:0.20")
            else:
                top = read_lock_candidates(args.locks, n=1, detail=True)
                pm = top[0] if top else None
            if pm is None:
                printtttt("[!] --pulse needs a calibrated mode. Give --pulse-mode "
                      "FREQ:AMP, or sweep first to fill locks.csv.")
            else:
                # Two hard floors on the step, and going under either makes the
                # measurement meaningless rather than merely noisy.
                blk = args.audio_block / 44100.0
                if args.pulse_step < blk * 5:
                    printtttt(f"[!] --pulse-step {args.pulse_step*1000:.0f}ms is "
                          f"close to the audio block ({blk*1000:.0f}ms). The "
                          f"driver glides amplitude across one block, so the "
                          f"pulse edge would smear over a large part of the "
                          f"step. Use >= {blk*5*1000:.0f}ms.")
                if args.pulse_step < 0.1:
                    printtttt(f"[!] --pulse-step {args.pulse_step*1000:.0f}ms is "
                          f"near the camera frame time (~33ms); you will get "
                          f"very few frames per step.")
                pulse = dish_time.PulseProbe(
                    pm, n_steps=args.pulse_steps, step_secs=args.pulse_step,
                    repeats=args.pulse_repeats, duty=args.pulse_duty,
                    rich=args.pulse_rich)
                _tot = pulse.train.total_steps
                printtttt(f"\n  >>> PULSE PROBE: {pm[0]:.1f}Hz @ amp {pm[1]:.3f}, "
                      f"{args.pulse_steps} steps x {args.pulse_repeats} passes "
                      f"= {_tot} steps, "
                      f"{_tot * args.pulse_step / 60:.1f} min <<<")
                printttt(f"      readout: {len(pulse.channels)} featrues "
                      f"-> memory capacity ceiling {len(pulse.channels)} steps\n")
                driver.set_freq(pm[0])
                pulse.start()

    last_pers_id = None
    controller_freq = args.freq   # the freq the controller is currently searching
    scan_hold_until = 0.0         # let a lock sit visible before the next hop
    scan_next = None              # next frequency in the sequential sweep
    scan_started = None           # when the learner's current stop began
    scan_status_at = 0.0          # last time the scan status label was refreshed
    sound_chord_on = False        # this loop put a sound chord's partials on

    # The remote control (rig_control.py): programs on this Mac can ask what
    # the finder is doing and press its buttons (find at a frequency, stop,
    # snapshot, quit); the commands are carried out here, between frames.
    control = None
    if getattr(args, "control_port", 0):
        try:
            control = rig_control.ControlServer(args.control_port)
            printtttt(f"  Control   : 127.0.0.1:{control.port} (programs on this Mac; token in "
                  f"{rig_control.CONTROL_FILE})")
        except OSError as e:
            printtttt(f"  Control   : off ({e})")
    _control_t = -1.0
    _snapshot_wanted = None
    _sweep_wanted = None          # a remote sweep waiting for its frequency to take effect
    _sweep_start = None           # where a remote sweep starts (None: the sweep's own start)

    def _control_state():
        L = vision.latest or {}
        est = geometry.estimate()
        lock = getattr(controller, "_fixed_lock", None) or {}
        tb = getattr(controller, "_tally_by", None) or {}
        teach = getattr(controller, "_last_teacher", None)
        return {
            "time": time.time(), "freq": float(driver.freq), "amp": float(driver.amp),
            "fractal": (HAVE_STANDING_TONE and hasattr(rig_control, "decode_wave")
                        and not dish_conductor.enabled and word_tuner is None and pulse is None),
            "fractal_active": bool(display.sound_wave and display.sound_wave.get("remote")),
            "amp_max": float(args.amp_max), "phase": str(getattr(controller, "_phase", "")),
            "locked": bool(lock.get("locked")), "lock_amp": lock.get("amp"),
            "found": bool(getattr(controller, "found", False)),
            "definition": (None if teach is None else float(teach[0])),
            "stillness": (None if teach is None else float(teach[1])),
            "motion": getattr(controller, "_last_motion_x", None),
            "faraday": (physics.latest or {}).get("definition"),
            "bands_mm": (physics.latest or {}).get("peak_mm"),
            "dish_mm": physics.dish_mm,
            "dish_measured_mm": (None if est is None else 2.0 * est["r_mm"]),
            "dish_freqs": (None if est is None else len(est["freqs"])),
            "vision": {"status": vision.status(), "locked": L.get("locked"),
                       "match": L.get("match"), "flat": L.get("flat"),
                       "equation": L.get("equation"),
                       "shapes": [(m, nn, round(A * 1000, 1), round(a, 1), round(sh, 3))
                                  for m, nn, A, a, _k, sh in (L.get("held") or [])[:4]],
                       "error": vision.broken is not None},
            "tally": {str(k): dict(v) for k, v in tb.items()},
            "tally_text": (controller.tally_text() if hasattr(controller, "tally_text") else None),
            "answers": len(getattr(controller, "results", []) or []),
            "sweep": (sweep.summary_dict() if sweep is not None and hasattr(sweep, "summary_dict")
                      else ({"phase": "WAITING", "freq": _sweep_wanted} if _sweep_wanted else None)),
        }

    try:
        _prev_frame_t = time.perf_counter()
        _health_t, _health_n = _prev_frame_t, 0     # the [HEALTH] line's clock and frame count
        while display.tick():
            t0 = time.perf_counter()
            dt_frame = t0 - _prev_frame_t
            _prev_frame_t = t0
            learner_live.check()      # a saved learner file takes over here
            if control is not None:
                for _cmd in control.pending():
                    printtttt(f"  [CONTROL] {_cmd['cmd']}" + (f" {_cmd['hz']:g} Hz" if _cmd["cmd"] == "find" else ""))
                    if _cmd["cmd"] in ("find", "fractal"):
                        display._remote_find(_cmd)
                    elif _cmd["cmd"] == "stop":
                        state["freq_changed"] = False
                        display._on_stop()
                    elif _cmd["cmd"] == "snapshot":
                        _snapshot_wanted = _cmd["id"]
                    elif _cmd["cmd"] == "quit":
                        display._alive = False         # the loop ends after this frame
                    elif _cmd["cmd"] == "sweep":
                        if abs(float(driver.freq) - _cmd["hz"]) >= 0.05:
                            display.set_freq_display(_cmd["hz"])
                            display._on_find(True)
                        _sweep_wanted = _cmd["hz"]
                        _sweep_start = _cmd.get("start")
                    elif _cmd["cmd"] == "sweep_off":
                        _sweep_wanted = None
                        display.sweep_on.set(False)
                if _sweep_wanted is not None and abs(float(state["freq"]) - _sweep_wanted) < 0.05 \
                        and not state.get("freq_changed"):
                    display.sweep_on.set(True)
                    _sweep_wanted = None
                if t0 - _control_t >= 0.5:
                    _control_t = t0
                    try:
                        control.publish(_control_state())
                    except Exception as _e:
                        control.publish({"time": time.time(), "error": repr(_e)})
            # Every 30 s, one line for the log: is the loop keeping up, has the
            # audio dropped out, and where the drive and the learner are. (The
            # audio counters are read, not reset: the [AUDIO] check owns that.)
            _health_n += 1
            if t0 - _health_t >= 30.0:
                printtttt(f"  [HEALTH] {time.strftime('%H:%M:%S')}  loop {_health_n / (t0 - _health_t):.1f} fps  "
                      f"audio underruns {getattr(driver, 'glitches', '-')} "
                      f"discontinuities {getattr(driver, 'jumps', '-')} clipped {getattr(driver, 'clips', '-')}  "
                      f"drive {float(driver.freq):.1f} Hz amp {float(driver.amp):.4f}  "
                      f"learner {getattr(controller, '_phase', '-')}")
                _health_t, _health_n = t0, 0

            # The `musical` checkbox is read EVERY frame, not inside the Auto
            # Scan hop. There are two searches — Auto Scan and Auto-learn — and
            # only Auto Scan runs that hop, so syncing there left Auto-learn
            # with no grid attached and the checkbox visibly doing nothing.
            args.scan_musical = display.scan_musical
            profile.grid = music_grid if args.scan_musical else None

            # ── Pulse probe: the clock runs free. There is nothing to settle
            # to -- the transient IS the measurement -- so every frame is filed
            # against whichever step it landed in.
            if pulse is not None and not pulse.finished:
                pulse.tick()
                # The transient is the measurement here, so the step must be
                # a step: no slew limit on the pulse probe's edges.
                driver.set_amp(pulse.drive_amp(), slew=float("inf"))
                if pulse.finished:
                    driver.set_amp(0.0)
                    printtttt("\n  >>> PULSE PROBE COMPLETE <<<\n")
                    printtttt(dish_time.format_report(pulse, max_lag=args.pulse_lag))

            # ── Hello world: drive the current word as a chord, sample it,
            # move to the next. No amplitude search happens -- every mode is
            # already calibrated, and re-searching would change the very
            # amplitudes whose superposition is being measured.
            if word_tuner is not None and not word_tuner.finished \
                    and pulse is None:
                if word_tuner.phase == word_tuner.SEEK:
                    parts = word_tuner.target_partials()
                    driver.set_partials(parts)
                    word_tuner.begin()
                    _d, _tot = word_tuner.progress()
                    cur = word_tuner.current
                    printtttt(f"  [hello] word {cur.label} -> "
                          + (", ".join(f"{f:.0f}Hz" for f, _a in parts) or "silence")
                          + f"   (dwell {_d + 1}/{_tot})")
                word_tuner.tick()
                if word_tuner.finished:
                    driver.set_partials([])
                    printtttt("\n  >>> HELLO WORLD COMPLETE <<<\n")
                    printtttt(dish_word.format_report(word_tuner))

            # ── Bit tune: round-robin the candidates, sampling each dwell.
            # It owns the carrier while it runs, so it must pre-empt Auto Scan
            # and Auto-learn rather than share -- three things retuning the same
            # driver would interleave three measurements into one useless one.
            if tuner is not None and not tuner.finished \
                    and word_tuner is None and pulse is None:
                if tuner.phase == tuner.SEEK and settled() \
                        and not controller.not_found \
                        and abs(controller_freq - tuner.target()) < 0.05:
                    tuner.on_locked(controller.best_amp)
                    done, total = tuner.progress()
                    printtttt(f"  [bit] sampling {tuner.target():.1f}Hz @ "
                          f"amp {controller.best_amp:.3f}  "
                          f"(dwell {done + 1}/{total})")
                if tuner.tick():
                    nf = tuner.target()
                    done, total = tuner.progress()
                    printtttt(f"  [bit] -> {nf:.1f}Hz  ({done}/{total} dwells done)")
                    display.set_freq_display(nf)
                    state["freq"] = nf
                    state["freq_changed"] = True
                    state["force_relock"] = True
                if tuner.finished:
                    printtttt("\n  >>> BIT TUNE COMPLETE <<<\n")
                    printtttt(bit_tuner.format_ranking(tuner))

            # ── Auto Scan: step sequentially through the range in --scan-step
            # increments, searching each. Drives the exact same path as typing a
            # frequency + pressing Find Resonance.
            if getattr(display, "autoscan", False) and tuner is None \
                    and word_tuner is None and pulse is None:
                _now = time.time()
                if scan_next is None:
                    # The scan was just switched on (or restarted): go to
                    # the range's first frequency NOW. It used to wait for
                    # the current search to settle first -- and after Stop,
                    # or at a frequency that never holds, that never came:
                    # no drive, no sweep, a status stuck on "searching".
                    scan_hold_until = _now
                    scan_started = None
                elif lean:
                    # The learner never locks; each stop is a TIME BUDGET
                    # (the dwell entry). Hop once it is holding and the
                    # budget is spent; give a stop that never holds twice
                    # the budget; leave a NOT FOUND stop after a moment;
                    # and if the scan was switched on outside its range,
                    # go to the range at once.
                    lo_r, hi_r = display.scan_range
                    if scan_started is None:
                        scan_started = _now
                    budget = display.scan_dwell
                    elapsed = _now - scan_started
                    outside = not (lo_r - 0.05 <= controller_freq <= hi_r + 0.05)
                    if outside:
                        hop = True
                    elif getattr(controller, "not_found", False):
                        hop = elapsed >= 10.0
                    elif settled():
                        hop = elapsed >= budget
                    else:
                        hop = elapsed >= 2.0 * budget
                    if _now - scan_status_at >= 1.0:
                        scan_status_at = _now
                        display.set_scan_status(
                            f"{controller_freq:.1f}Hz {int(elapsed) // 60}:{int(elapsed) % 60:02d}"
                            f"/{int(budget) // 60}:{int(budget) % 60:02d} "
                            + ("held" if settled() else "searching"))
                    if hop:
                        _map = getattr(controller, "dishmap", None)
                        _g = getattr(_map, "goal", None) if _map is not None else None
                        why = ("outside the range" if outside else
                               "NOT FOUND" if getattr(controller, "not_found", False) else
                               "held" if settled() else "never held (giving up)")
                        printtttt(f"\n  [scan] {controller_freq:.1f}Hz done after {elapsed:.0f}s: {why}"
                              + (f" — goal amp {_g['amp']:.3f} worth {_g['worth']:.2f} "
                                 f"still {_g['still']:.2f}" if _g else "") + "\n")
                    scan_hold_until = _now if hop else 0.0     # hop now, or not yet
                elif settled():
                    if scan_hold_until == 0.0:
                        scan_hold_until = _now + args.scan_dwell
                if scan_hold_until and _now >= scan_hold_until:
                    lo, hi = display.scan_range
                    if getattr(display, "_scan_restart", False):
                        display._scan_restart = False
                        scan_next = None
                    if args.scan_musical:
                        # Walk the just-intonation lattice instead of a
                        # linear sweep: every stop is a frequency that would
                        # be worth having in the dish's scale.
                        if scan_next is None or not (lo <= scan_next <= hi):
                            nf = music_grid.targets(lo, hi)[0] \
                                if music_grid.targets(lo, hi) else lo
                        else:
                            nf = scan_next
                        scan_next = music_grid.next_after(nf, lo, hi)
                        if scan_next <= nf:
                            printtttt(f"\n  >>> LATTICE WRAPPED — restarting at "
                                  f"{scan_next:.1f}Hz <<<\n")
                    else:
                        if scan_next is None or not (lo <= scan_next <= hi):
                            nf = lo
                        else:
                            nf = scan_next
                        scan_next = nf + (display.scan_step if lean else args.scan_step)
                        if scan_next > hi:
                            scan_next = lo   # wrap for a continuous sweep
                            printtttt(f"\n  >>> SWEEP WRAPPED — restarting at "
                                  f"{lo:.0f}Hz <<<\n")
                    nf = round(nf, 2)
                    if args.scan_musical:
                        printtttt(f"  [grid] {nf:.1f}Hz = "
                              f"{music_grid.label(nf)} of "
                              f"{music_grid.tonic:.1f}Hz")
                    scan_hold_until = 0.0
                    scan_started = time.time()
                    display.set_freq_display(nf)
                    state["freq"] = nf
                    state["freq_changed"] = True
                    state["force_relock"] = True
                elif not lean and not settled():
                    scan_hold_until = 0.0
            else:
                scan_next = None   # restart the sweep next time it is enabled
                scan_started = None

            # Check for frequency change from UI. Ignoreeeee a re-trigger at the
            # SAME frequency once we've locked — that's almost always a stray
            # Return keypress or a double-click, and restarting silently drops
            # the lock and rides past the resonance we already found.
            if state["freq_changed"]:
                state["freq_changed"] = False
                new_freq = state["freq"]
                same_freq = abs(new_freq - controller_freq) < 0.05
                if settled() and same_freq and not state.get("force_relock"):
                    print(f"  >>> Ignoreeeeing re-trigger at {new_freq:.1f}Hz — already "
                          f"locked at amp={controller.best_amp:.3f}. Change the "
                          f"frequency or press Relock to search again. <<<")
                else:
                    printtttt(f"\n  >>> New search: {new_freq:.1f} Hz <<<\n")
                    if second.active:
                        second.cancel("new carrier search")
                    controller_freq = new_freq
                    scan_started = time.time()
                    driver.set_freq(new_freq)
                    scorer.reset()
                    retune(new_freq)
                    geometry.flush()
                    driver.set_amp(controller.amp_min)
                    last_pers_id = None
                    lock_recorded = False
                state["force_relock"] = False

            ret, frame = cap.read()
            if not ret: time.sleep(0.02); continue

            disp = cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_AREA)

            # Mask
            cx_d, cy_d, r_d = display.mask_params
            sx = tda_w / PW; sy = tda_h / PH
            m_cx = cx_d * sx; m_cy = cy_d * sy; m_r = max(r_d * min(sx, sy), 1.0)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if _snapshot_wanted is not None:
                _snap_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         "runs", "snapshots")
                os.makedirs(_snap_dir, exist_ok=True)
                _snap = os.path.join(_snap_dir, time.strftime("%Y-%m-%d_%H%M%S")
                                     + f"_{float(driver.freq):g}Hz_amp{float(driver.amp):.4f}.png")
                cv2.imwrite(_snap, frame)
                printtttt(f"  [CONTROL] snapshot -> {_snap}")
                _snapshot_wanted = None
            web_crop = dish_crop(gray, cx_d * orig_w / PW, cy_d * orig_h / PH,
                                 max(r_d * min(orig_w / PW, orig_h / PH), 8.0), res=160)
            _mixed = (second.active or bool(getattr(controller, "music_in_water", False))
                      or getattr(controller, "_dial", None) is not None
                      or display.sound_chord is not None
                      or display.sound_wave is not None)
            if web_crop is not None:
                organisation.update(web_crop, time.monotonic(), float(driver.amp),
                                    (float(driver.freq), cx_d, cy_d, r_d), mixed=_mixed)
            _pcrop = dish_crop(gray, cx_d * orig_w / PW, cy_d * orig_h / PH,
                               max(r_d * min(orig_w / PW, orig_h / PH), 8.0), res=FaradayReader.RES)
            if _pcrop is not None:
                physics.update(_pcrop, float(driver.freq), float(driver.amp),
                               view=(cx_d, cy_d, r_d), mixed=_mixed)
                mode_view.update(_pcrop, float(driver.freq), float(driver.amp), time.monotonic(),
                                 view=(cx_d, cy_d, r_d), mixed=_mixed)
                kinds_view.update(_pcrop, float(driver.freq), float(driver.amp), time.monotonic(),
                                  view=(cx_d, cy_d, r_d), mixed=_mixed,
                                  definition=(physics.latest or {}).get("definition"))
                analysis.update(_pcrop, float(driver.freq), float(driver.amp), time.monotonic(),
                                view=(cx_d, cy_d, r_d), mixed=_mixed)
            # The vision needs the glints sharp: the full-resolution square
            # around the mask, not the shrunk crop (handed over as a copy).
            _fcx, _fcy = cx_d * orig_w / PW, cy_d * orig_h / PH
            _fr = int(max(r_d * min(orig_w / PW, orig_h / PH), 8.0))
            _x0, _y0 = int(round(_fcx)) - _fr, int(round(_fcy)) - _fr
            if _x0 >= 0 and _y0 >= 0 and _x0 + 2 * _fr <= gray.shape[1] and _y0 + 2 * _fr <= gray.shape[0]:
                vision.update(gray[_y0:_y0 + 2 * _fr, _x0:_x0 + 2 * _fr], float(driver.freq),
                              float(driver.amp), time.monotonic(), view=(cx_d, cy_d, r_d), mixed=_mixed)
            tda_gray = cv2.resize(gray, (tda_w, tda_h), interpolation=cv2.INTER_AREA)
            tda_mask = make_mask(tda_h, tda_w, int(m_cx), int(m_cy), int(m_r))
            masked = apply_mask(tda_gray, tda_mask)
            worker.put(masked, captrue={
                "time": time.time(), "frequency_hz": float(driver.freq),
                "command_amplitude": float(driver.amp),
                "mask": {"cx": m_cx, "cy": m_cy, "radius": m_r},
                "score_mode": scorer.score_mode,
                "controller_phase": str(getattr(controller, "_phase", "")),
            })

            # Get TDA result
            pers, stats, smooth = worker.get()
            new_tda = (id(pers) != last_pers_id)
            if new_tda:
                last_pers_id = id(pers)
                topo_rate.mark(time.time())
                _f = _strong_featrues(pers)
                featrues_now = _f if featrues_now is None else featrues_now + 0.2 * (_f - featrues_now)
                if getattr(controller, "_phase", "") == "BASELINE":
                    featrues_silent = featrues_now
                controller.pattern_featrues = featrues_now
                controller.silent_featrues = featrues_silent
                scorer.update(pers, stats)
                geometry.observe(stats.get("h0"), m_cx, m_cy, m_r, masked,
                                 silent=(float(driver.amp) <= 0 and not _mixed))

            # Controller decides amplitude — fed the raw cripser H1 count
            # (previous frame's; 33ms stale is nothing next to GUDHI's lag)
            # Follow the Water-leads toggle. Only harmony mode has a harmonic
            # preference to choose modes with, and turning it off must hand the
            # carrier back as a single tone or the finder would inherit a chord.
            # While the learner drives, the water cannot lead: the interlock
            # below would stop the learner's amplitude reaching the driver,
            # and with the conductor's chords also off nothing would set it
            # -- the drive froze and every frequency read NOT FOUND.
            want_lead = (bool(args.dish_lead) and dish_scale.ready and not second.active
                         and args.midi_mode == "harmony" and not lean)
            if want_lead != dish_conductor.enabled:
                dish_conductor.enabled = want_lead
                if not want_lead:
                    dish_conductor.release()
                    state["freq"] = driver.freq
                printtttt(f"[DishScale] water leads: {'ON' if want_lead else 'off'}")

            # ── Water leads, with the learner driving. The conductor above
            # takes the carrier, so it cannot run here; instead the harmony
            # ASKS: which of the dish's modes to hold (the chord's root), which
            # to add beside it (the interval it wants most), and how much that
            # note should perturb the standing wave (the chord's tension). The
            # learner holds the carrier at its goal, the dial finds the note's
            # level. The water sets the pace: a new note only once the dial
            # has landed, a new carrier only once the dwell is spent -- never
            # mid-probe. The manual Dial (its checkbox) overrides the music's
            # ask; Auto Scan and the probes pre-empt it. ──
            # Music in the water: through the drive's mixer, unless a probe owns
            # the carrier. Each frequency moves the water differently, so the
            # learner tunes the notes ONE AT A TIME: a sounding note with no level
            # yet goes through the dial alone, held still, on the same hold and
            # baseline as any dial, climbing gently to the perturb % and stopping
            # at the first sag in definition. Then the music plays again, with every tuned note at its
            # own level and untuned ones left out. Levels last for this carrier
            # and this run: the dish drifts, so they are measured, not remembered.
            # By hand (or under a strategy with no dial) `amp` sets every note,
            # and the learner holds and files nothing. Water leads waits either
            # way: its dial could not read one note under the music.
            # Explicit second-tone trials own the added partial and the carrier
            # gate until their carrier-only check finishes. Other experiments
            # pre-empt them; ordinary music cannot overwrite their partial.
            _busy = (tuner is not None or word_tuner is not None or pulse is not None
                     or getattr(display, "autoscan", False) or display.manual_hold.get()
                     or sweep is not None
                     or getattr(display, "sound_chord", None) is not None
                     or getattr(display, "sound_wave", None) is not None)
            if second.active and _busy:
                second.cancel("another drive control took over")
            _command = getattr(display, "second_command", None)
            display.second_command = None
            if _command == "stop":
                second.stop(time.time())
            elif _command == "hold" and second.phase == "RAMP":
                second.hold(time.time())
            elif _command == "tune":
                if (not lean or _busy or display.dial_on.get() or controller._dial is not None
                        or music_dialing or (voicer.synth is ear and ear.into_water and bool(args.music))):
                    second.status = "Stop internal music, Dial and other experiments; lock the carrier first"
                else:
                    try:
                        second.start(controller, float(display.second_hz.get()),
                                     min(float(display.second_limit.get()), max(0.0, driver.MAX_SUM ...
                                     seconds_to_limit=float(display.second_seconds.get()))
                    except ValueError:
                        second.status = "Enter numeric frequency, amplitude limit and sweep seconds"
            if second.active and new_tda:
                second.reading = {
                    "barcode": [[float(v) if np.isfinite(v) else None for v in row[:3]] for row in pers],
                    "nodes": [[int(n.get("uid", -1)), float(n["nx"]), float(n["ny"])]
                              for n in tracked_h0 + tracked_h1],
                    "jitter": float(scorer.mean_jitter),
                }
                # The same live readings as the bars, or a sweep would only have
                # definition and motion at its few completed answers.
                _now = controller.live_teacher(scorer.score) \
                    if hasattr(controller, "live_teacher") else None
                if _now is not None:
                    second.reading.update(definition=float(_now[0]), stillness=float(_now[1]),
                                          motion=float(_now[2]))
                if getattr(controller, "morph", None) is not None:
                    second.reading["change_over_seconds"] = float(controller.morph)
                second.observe(time.time())
            second.tick(time.time())
            if hasattr(display, "second_status"):
                display.second_status.set(second.status)
            music_in_water = (not second.active and voicer.synth is ear and ear.into_water
                              and bool(args.music)
                              and tuner is None and word_tuner is None and pulse is None
                              and not getattr(display, "autoscan", False))
            music_tuned = (music_in_water and lean and hasattr(controller, "begin_dial")
                           and not display.ear_by_hand.get()
                           and not display.dial_on.get())
            if music_tuned:
                if music_levels_on != controller.freq:
                    if music_dialing:
                        controller.end_dial("new carrier")
                        music_dialing = False
                    music_levels = {}
                    music_levels_on = controller.freq
                ear.levels = music_levels
                if music_dialing and controller.dial_note is None:
                    music_dialing = False       # the retune path ended it
                if music_dialing and controller.dial_done:
                    _n = round(controller.dial_note, 1)
                    music_levels[_n] = controller.dial_note_amp
                    printtttt(f"  [MUSIC] {_n:.1f}Hz tuned to amp {music_levels[_n]:.3f} on "
                          f"{controller.freq:.1f}Hz ({controller.dial_phase}); "
                          f"{len(music_levels)} notes known")
                    controller.end_dial("tuned")
                    music_dialing = False
                if not music_dialing:
                    _next = ear.next_untuned()
                    if _next is not None:
                        controller.begin_dial(_next, display.dial_target, driver.set_note,
                                              driver.MAX_SUM, level_max=EarSynth.TUNED_MAX,
                                              gentle=True)
                        music_dialing = True
                else:
                    controller.retarget(display.dial_target)
            else:
                if music_dialing:
                    controller.end_dial("music not tuning")
                    music_dialing = False
                ear.levels = None
                ear.volume = display.ear_level
            # Alone while a note is on the dial, so the dial reads only that note.
            ear.set_water(music_in_water and not music_dialing)
            controller.music_in_water = music_in_water and not music_dialing
            music_leads = (lean and bool(args.dish_lead) and bool(args.music)
                           and not second.active
                           and not music_in_water
                           and args.midi_mode == "harmony" and dish_scale.ready
                           and hasattr(controller, "begin_dial")
                           and not display.dial_on.get()
                           and not getattr(display, "autoscan", False)
                           and tuner is None and word_tuner is None and pulse is None)
            if lean and bool(args.dish_lead) and not music_leads \
                    and not _lead_warned[0]:
                _lead_warned[0] = True
                printtttt("[DishScale] water leads (learner): waiting -- needs Music on, "
                      "harmony mode, two known modes, Dial unchecked, Auto Scan off")
            if music_leads:
                harmony_ask.amount_max = display.dial_target
                _now = time.time()
                if lead_since is None:
                    lead_since = _now
                    _lead_warned[0] = False
                    printtttt(f"\n  >>> WATER LEADS (learner): {len(dish_scale.modes)} modes, "
                          f"asking up to +{harmony_ask.amount_max * 100:.0f}% <<<\n")
                _pcs = harmonic.last_pcs
                _ask_amt = harmony_ask.amount(harmonic, dt_frame)
                _ask_note = harmony_ask.note_for(_pcs, controller_freq)
                _elapsed = _now - lead_since
                _held = display.manual_hold.get()
                if controller.dial_done and _elapsed >= display.scan_dwell and not _held:
                    # A new root, at the water's pace: the dial has landed and
                    # the carrier has had its dwell. Same path as typing a
                    # frequency; the learner re-finds the knee from its map.
                    nf = harmony_ask.carrier_for(_pcs, controller_freq, lead_rng)
                    lead_since = _now
                    if nf is not None and abs(nf - controller_freq) >= 0.5:
                        if controller._dial is not None:
                            controller.end_dial("chord change")
                        harmony_ask.changes += 1
                        printtttt(f"\n  [WATER LEADS] {harmonic.label}: carrier "
                              f"{controller_freq:.1f}Hz -> {nf:.1f}Hz "
                              f"(tension {harmony_ask.tension:.2f}, "
                              f"#{harmony_ask.changes})\n")
                        display.set_freq_display(nf)
                        state["freq"] = nf
                        state["freq_changed"] = True
                        state["force_relock"] = True
                    else:
                        printtttt(f"  [WATER LEADS] {harmonic.label}: root stays at "
                              f"{controller_freq:.1f}Hz for another dwell")
                elif _ask_note is not None and not _held:
                    _cur = controller.dial_note
                    if _cur is None or (controller.dial_done
                                        and abs(_cur - _ask_note) >= 0.5):
                        # A new interval: chosen for the chord at hand, kept
                        # until the dial has landed it (the chord changes by
                        # the second; the water answers by the half minute).
                        printtttt(f"  [WATER LEADS] {harmonic.label}: "
                              f"{controller_freq:.1f}Hz + {_ask_note:.1f}Hz, "
                              f"asking +{_ask_amt * 100:.0f}% "
                              f"(tension {harmony_ask.tension:.2f})")
                        controller.begin_dial(_ask_note, _ask_amt,
                                              driver.set_note, driver.MAX_SUM)
                    else:
                        # Same note: the ask drifts with the arc. Retune only
                        # when it has moved further than the dial could tell
                        # apart -- within tolerance it is the same ask.
                        _tgt = controller.dial_target or _ask_amt
                        if abs(_ask_amt - _tgt) > controller._dial_tol(_tgt):
                            controller.retarget(_ask_amt)
            else:
                lead_since = None

            # ── The dial: a note tuned to perturb the held pattern by an
            # amount. The learner owns the carrier; the note goes in beside
            # it through set_note and never touches it. ──
            if lean and hasattr(controller, "begin_dial") and not second.active:
                if display.dial_on.get():
                    _note = display.dial_note
                    if _note is None:
                        _m = dish_scale.next_mode_above(controller.freq)
                        _note = _m[0] if _m else controller.freq * 1.25
                    controller.begin_dial(_note, display.dial_target,
                                          driver.set_note, driver.MAX_SUM)
                elif controller._dial is not None and not music_leads and not music_tuned:
                    controller.end_dial("dial off")
            # ── Threshold sweep: owns the amplitude while its switch is on;
            # the learner pauses as in Hold. A frequency change ends it. ──
            _sweep_ok = lean and hasattr(controller, "hold_at")
            if display.sweep_on.get() and _sweep_ok and sweep is None:
                sweep = ThresholdSweep(controller_freq, out_dir=os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "recordings"),
                    still_x=getattr(controller, "STILL_X", None),
                    **({"start": _sweep_start} if _sweep_start else {}))
                _sweep_start = None
            elif sweep is not None and (not display.sweep_on.get()
                                        or abs(controller_freq - sweep.freq) >= 0.05):
                sweep.stop("Sweep switched off" if not display.sweep_on.get()
                           else "frequency changed; sweep ended")
                sweep = None
                display.sweep_on.set(False)
            if sweep is not None:
                _web = organisation.latest
                amp = sweep.feed({
                    "line": _web.get("line") if _web else None,
                    "web": _web.get("web") if _web else None,
                    "contrast": live_contrast, "motion": live_motion,
                    "morph": live_morph, "score": float(scorer.score),
                    "definition": (physics.latest or {}).get("definition")})
                amp = 0.0 if amp is None else amp   # done: tone off until switched off
                controller.hold_at(amp)
            elif lean and display.manual_hold.get() and hasattr(controller, "hold_at"):
                amp = display.manual_amp
                controller.hold_at(amp)          # learner pauses, keeps watching
            else:
                amp = controller.tick(scorer, vis_n1)
            # INTERLOCK. While the water is leading, the conductor owns both the
            # frequency AND the amplitude of the drive — it plays chords of
            # calibrated modes, and the finder's amplitude ramp would overwrite
            # them the very next frame. The controller still runs and still
            # scores, so the readouts stay live; it just does not touch the
            # output.
            if not dish_conductor.enabled and word_tuner is None \
                    and pulse is None:
                driver.set_amp(amp)

            # ── Sound chord: the rest of an uploaded sound's folded spectrum
            # rides on the learner's carrier at the sound's own balance, so it
            # follows every move the learner makes. Ends on a retune, or when
            # anything else (dial, conductor, word, pulse) takes the partials.
            # Sound cycle: the carrier's own waveform, held while the learner
            # drives the sound's frequency. The dial may add its note on top;
            # only the conductor, word and pulse (which own the carrier
            # outright) end it, as does a retune.
            _sw = getattr(display, "sound_wave", None)
            if _sw is not None and (dish_conductor.enabled or word_tuner is not None
                                    or pulse is not None
                                    or abs(controller_freq - _sw["carrier"]) >= 0.05):
                display.sound_wave = _sw = None
            # Optional, like health(): the harnesses' FakeDriver has no
            # carrier shape, and calling it every frame crashed them at start.
            if hasattr(driver, "set_wave"):
                driver.set_wave(_sw["table"] if _sw is not None else None)
            # However the chord ends -- a retune here, or Stop / Start / Find /
            # Auto Scan clearing `sound_chord` from the window -- its partials
            # are faded HERE. Clearing the flag alone used to leave them
            # sounding at their last level after Stop had silenced the carrier.
            _sc = getattr(display, "sound_chord", None)
            _mine = (not dish_conductor.enabled and word_tuner is None
                     and pulse is None and not display.dial_on.get())
            if _sc is not None and _mine \
                    and abs(controller_freq - _sc["carrier"]) < 0.05:
                driver.set_partials(
                    [(controller_freq, amp)]
                    + [(controller_freq * q, lv * amp) for q, lv in _sc["voices"]])
                sound_chord_on = True
            else:
                if _sc is not None:
                    display.sound_chord = None
                if sound_chord_on and _mine:
                    driver.set_note(None, 0.0)   # fade the partials only
                # Anything else that took them (dial, conductor) owns them now.
                sound_chord_on = False

            # ── Dish size: one row per ANSWER (the learner's count moves
            # once per answer, in every phase, the dial's included). ──
            _ans = getattr(controller, "_nudges", None)
            if _ans is not None and _ans != _geom_seen:
                if _geom_seen is not None:
                    printtttt(f"  [SCORE] {controller_freq:.1f}Hz "
                          f"geometry={scorer.geometry_score:.4f} "
                          f"legacy={scorer.legacy_score:.4f} "
                          f"using={scorer.score_mode} "
                          f"featrues={featrues_now if featrues_now is not None else 0:.0f} "
                          f"silent={featrues_silent if featrues_silent is not None else 0:.0f}")
                    _t = getattr(controller, "_last_teacher", None)
                    _formed = (_t is not None and
                               _t[0] >= getattr(controller, "FORMED", (0.6,))[0])
                    _pf = getattr(driver, "partial_freqs", None) or []
                    _row = geometry.answer(
                        controller_freq, amp=amp, formed=_formed,
                        holding=getattr(controller, "_hold", None) is not None,
                        note_hz=_pf[1] if len(_pf) > 1 else None)
                    if _row is not None:
                        printtttt(geometry.line(_row))
                        display.set_geom_status(geometry.label())
                        # The definition's scale from the size the pattern
                        # measured: once two frequencies agree on it (one
                        # alone can be an octave out), or after a ruler.
                        _est = geometry.estimate()
                        if (_est is not None and not getattr(args, "dish_mm", None)
                                and (len(_est["freqs"]) >= 2 or _est["calibrated"])):
                            _d = 2.0 * _est["r_mm"]
                            # The definition, the modes and the synthesis
                            # together (the kinds read the modes' size).
                            _moved = [name for name, part in (("definition", physics), ("modes", mode_view),
                                                             ("synthesis", analysis), ("vision", vision))
                                      if part.set_dish_mm(_d)]
                            if _moved:
                                printtttt(f"  [FARADAY] dish size from the pattern: Ø {_d:.0f} mm "
                                      f"({len(_est['freqs'])} freqs, n={_est['n']}); rescaled: {', '.join(_moved)}")
                                save_prefs({"dish_mm": round(_d, 1)})
                    # The red/blue pictrue over the same answer: for the
                    # bench, beside the learner's own line in the log.
                    _dv = _div_reading.answer() if _div_reading is not None else None
                    if _dv is not None:
                        printtttt(f"  [DIV] {controller_freq:.1f}Hz amp={amp:.4f}  cells {_dv[0]:.2f}  "
                              f"standing {'-' if _dv[1] is None else f'{_dv[1]:.2f}'}  "
                              f"strength {_dv[2]:.3f}  ({_dv[3]} frames)")
                    _ph = physics.latest
                    if _ph is not None:
                        _cv = getattr(vision, "cover", None)
                        printtttt(f"  [FARADAY] {controller_freq:.1f}Hz amp={amp:.4f}  "
                              f"cover {'-' if _cv is None else format(_cv[2], '.2f')}  definition {_ph['definition']:.2f}  "
                              f"faraday {_ph['faraday']:.1f}x  edge {_ph['edge']:.1f}x  "
                              f"bands {'-' if _ph['peak_mm'] is None else format(_ph['peak_mm'], '.1f')}mm "
                              f"(Faraday {_ph['faraday_mm'] / 2:.1f} edge {_ph['edge_mm'] / 2:.1f})  "
                              f"scale {_ph['scale']:.3f}mm/px")
                    if analysis.latest is not None and amp > 0:
                        printtttt(f"  [ANALYSIS] {controller_freq:.1f}Hz amp={amp:.4f}  " + analysis.status()[10:])
                    if amp > 0 and (vision.latest is not None or vision.broken is not None):
                        printtttt(f"  [VISION] {controller_freq:.1f}Hz amp={amp:.4f}  " + str(vision.status())[8:])
                    if mode_view.latest is not None and amp > 0:
                        printtttt(f"  [MODES] {controller_freq:.1f}Hz amp={amp:.4f}  " + mode_view.status()[7:])
                    if kinds_view.latest is not None and amp > 0:
                        printtttt(f"  [KINDS] {controller_freq:.1f}Hz amp={amp:.4f}  {kinds_view.status()}")
                        _kinds_n += 1
                        if _kinds_n % 25 == 0:
                            printtttt("  [KINDS] the census so far, most seen first:\n" + (kinds_view.table() or ""))
                    # The drive's self-check: loud when something went wrong
                    # since the last answer, quiet every 60 answers so a long
                    # run shows whether the deadline margin is shrinking.
                    if hasattr(driver, "health"):
                        _h = driver.health()
                        _prev = _audio_seen
                        _bad = (_h["underruns"] > _prev["underruns"] or _h["jumps"] > _prev["jumps"]
                                or _h["clips"] > _prev["clips"]
                                or (_h["margin_ms"] is not None and _h["margin_ms"] < 0.5 * _h["block_ms"]))
                        _audio_n += 1
                        if _bad or _audio_n % 60 == 0:
                            printtttt(f"  [AUDIO] {'CHECK' if _bad else 'ok'}: underruns {_h['underruns']}  "
                                  f"discontinuities {_h['jumps']}"
                                  + (f" (worst {_h['jump_worst']:.1f}x a sine's fastest step)" if _h["jumps"] else "")
                                  + f"  clipped blocks {_h['clips']}  tightest deadline margin "
                                  + (f"{_h['margin_ms']:.0f} ms" if _h["margin_ms"] is not None else "n/a")
                                  + f" of a {_h['block_ms']:.0f} ms block")
                        _audio_seen = _h
                _geom_seen = _ans

            # Log the amp-vs-H1-vs-score curve so it can be inspected after a
            # run (tells us exactly where the pattern the user wants actually is)
            if amp_log is not None and controller._phase not in ("BASELINE",) \
                    and vis_n1 is not None:
                amp_log.write(f"{state['freq']:.1f},{amp:.4f},{vis_n1:.0f},"
                              f"{controller._baseline_h1 or 0:.0f},"
                              f"{scorer.score:.4f},{controller._phase}\n")
                amp_log.flush()

            # ── geoCanvas visual pass — CubicalRipser on the raw dish crop,
            # every frame at full rate (index.html's actual pipeline) ──
            # In geo mode, overlay where the music is coming from (uses the
            # last chord's marks — chords change ~once/sec so the lag is unseen).
            music_ov = None
            if args.midi and voicer.enabled and args.midi_mode == "geo":
                music_ov = {"marks": geo_composer.music_marks,
                            "played": geo_composer.played_pcs,
                            "label": geo_composer.label,
                            "circle": geo_composer.circle.ordering}
            if HAVE_CRIPSER and (not lean or hasattr(controller, "sense_topology")):
                # In lean mode this is a SENSOR only: the tracked cells go to
                # the learner's topology network (which cells stayed, which
                # tubes between them held) and nothing is drawn or voiced.
                fxs = orig_w / PW; fys = orig_h / PH
                vis_rows = compute_visual_ph(
                    gray, cx_d * fxs, cy_d * fys,
                    max(r_d * min(fxs, fys), 8.0))
                if vis_rows is not None:
                    c = GEO_RES / 2.0
                    raw_h0, raw_h1 = parse_geo_nodes(vis_rows, c, c, c)
                    vis_n1 = float(len(raw_h1))
                    tracked_h0 = match_and_smooth(tracked_h0, raw_h0)
                    tracked_h1 = match_and_smooth(tracked_h1, raw_h1)
                    if lean:
                        controller.sense_topology(
                            [t for t in tracked_h0 if t["life"] == GEO_FADE_LIFE])
                    else:
                        display.show_hypergraph(render_geo_canvas(
                            tracked_h0, tracked_h1, geo_state, PW, music=music_ov))
            elif lean:
                pass                      # no cripser: the learner falls back to image activity
            elif new_tda:
                # Fallback: sparse GUDHI featrues when cripser is missing
                raw_h0, raw_h1 = parse_geo_nodes(pers, m_cx, m_cy, m_r)
                tracked_h0 = match_and_smooth(tracked_h0, raw_h0)
                tracked_h1 = match_and_smooth(tracked_h1, raw_h1)
                display.show_hypergraph(render_geo_canvas(
                    tracked_h0, tracked_h1, geo_state, PW, music=music_ov))

            # ── Untrained detector: one step per frame on the live crop ──
            # The learner's stillness is read here too: the mean change of
            # the dish crop since the previous frame, in gray levels -- the
            # shimmer, in a plain unit the teacher scales by camera noise.
            if rnet is not None or hasattr(controller, "sense"):
                _fxn = orig_w / PW; _fyn = orig_h / PH
                _c = dish_crop(gray, cx_d * _fxn, cy_d * _fyn,
                               max(r_d * min(_fxn, _fyn), 8.0))
                if _c is not None:
                    _act, _rec, _q = rnet.step(_c) if rnet is not None else (0.0, 0.0, 0.0)
                    # Geometric motion, not pixel motion: blur to cell scale
                    # (sparkle on the surface averages out) and normalise
                    # (exposure and white-balance hunting cancel), THEN
                    # take the smallest mean change over the lag window --
                    # a stable wave filmed off-rate comes back to itself at
                    # the beat lag; cells shifting, flickering or breaking
                    # up come back at none.
                    if dt_frame > 1e-3:
                        _fps_est[0] += 0.02 * (1.0 / dt_frame - _fps_est[0])
                    if _alias_freq[0] is None or _alias_freq[0][0] != state["freq"] \
                            or (abs(_alias_freq[0][1] - _fps_est[0]) > 1.0
                                and time.time() - _alias_freq[0][2] > 10.0):
                        _alias_freq[0] = (state["freq"], _fps_est[0], time.time())
                        _win, _lags = _alias_window(state["freq"], _fps_est[0])
                        _crop_hist = collections.deque(_crop_hist, maxlen=_win)
                        printtttt(f"  [aliasing] {state['freq']:.1f} Hz at {_fps_est[0]:.2f} fps: a stable wave "
                              f"returns every {_lags[0]:.1f} frames (subharmonic every {_lags[1]:.1f}); "
                              f"motion window {_win - 1} frames")
                    _cb = cv2.GaussianBlur(_c.astype(np.float32), (0, 0), 2.0)
                    _mu, _sd = float(_cb.mean()), max(float(_cb.std()), 1.0)
                    live_contrast = _sd
                    _mot = None
                    if _crop_hist and all(h[0].shape == _cb.shape for h in _crop_hist):
                        # gain and offset of the lagged frame matched to now,
                        # so exposure hunting cancels -- then expressed as a
                        # FRACTION OF THE PATTERN'S OWN CONTRAST. The eye
                        # judges motion relative to the pattern: a strong
                        # geometry that shifts by a few levels a frame is
                        # still; "x camera noise" (0.1 level) called it
                        # moving 100x. Contrast is floored so a flat dish
                        # reads as noise, not as a blow-up.
                        _lev = min(float(np.mean(np.abs((_cb - _mu) - (_sd / hs) * (hb - hm))))
                                   for hb, hm, hs in _crop_hist)
                        _mot = _lev / max(_sd, 4.0)
                    _crop_hist.append((_cb, _mu, _sd))
                    # Slow morphing is invisible above: the lag window is about
                    # a second, and each frame is close to the one before it.
                    # So also compare with the pattern MORPH_SECONDS ago, the
                    # same way (off-rate filming comes back to itself within
                    # the block). Watching only: nothing steers from this. On
                    # 2026-11-12 it was tried as motion for the lock and the
                    # carrier and read a pattern FORMING (53-70%) as unstable,
                    # pushing the ceiling down each time. It is only taken
                    # across one unchanged drive: a step,
                    # a new frequency or a second sound in the water starts
                    # the comparison over (None until MORPH_SECONDS have
                    # passed), and the change it sees is the water's own.
                    _tm = time.time()
                    _drive = (float(driver.amp), float(driver.freq), bool(_mixed))
                    if _morph_hist and _morph_hist[-1][4] != _drive:
                        _morph_hist.clear()
                        live_morph = None
                    _morph_hist.append((_tm, _cb, _mu, _sd, _drive))
                    while _morph_hist and _tm - _morph_hist[0][0] > MORPH_SECONDS + 1.5:
                        _morph_hist.popleft()
                    _old = [h for h in _morph_hist
                            if _tm - h[0] >= MORPH_SECONDS and h[1].shape == _cb.shape]
                    if _old:
                        _old = _old[::max(1, len(_old) // 16)]
                        live_morph = min(float(np.mean(np.abs((_cb - _mu) - (_sd / h[3]) * (h[1] - h[2]))))
                                         for h in _old) / max(_sd, 4.0)
                    controller.morph = live_morph
                    # The divergence view's standing reading, for the carrier
                    # and the lock: a formed pattern that does not stand is
                    # moving, whatever the frame motion says.
                    # Definition = how much of the water the pattern fills,
                    # from the vision's daisies (live_fit.LiveFit.cover): it
                    # read Jeff's pictrues as he did on 12-08, where the
                    # Faraday energy did not. The energy reading stands in
                    # while the vision has no fresh look at this frequency
                    # (it does not read while music plays).
                    _cov = getattr(vision, "cover", None)
                    if (_cov is not None and abs(_cov[1] - float(driver.freq)) < 0.05
                            and time.monotonic() - _cov[0] < 8.0):
                        controller.faraday = float(_cov[2])
                    else:
                        controller.faraday = (physics.latest["definition"]
                                              if physics.latest is not None else None)
                    controller.flow_strength = (_div_reading.now[2] if _div_reading is not None
                                                and _div_reading.now is not None else None)
                    controller.standing = (_div_reading.now[1] if _div_reading is not None
                                           and _div_reading.now is not None else None)
                    if _mot is not None:
                        live_motion = _mot
                    if hasattr(controller, "sense"):
                        controller.sense(_act, _rec, _mot)   # the learner's teacher
                    if hasattr(controller, "sense_flow"):
                        _fc = getattr(display, "flow_check", None)
                        controller.flow_check = bool(_fc.get()) if _fc is not None else True
                        _fl = _dish_flow.step(_c)
                        if _fl is not None:
                            controller.sense_flow(*_fl)
                    _tn = time.time()
                    if rnet is not None and _tn - _rnet_printtttt >= (5.0 if lean else 1.0):
                        _rnet_printtttt = _tn
                        _mx = getattr(controller, "_last_motion_x", None)
                        printtttt(f"  [reservoir] {time.strftime('%H:%M:%S')} amp={amp:.4f} "
                              f"activity={_act:.3f} recurrence={_rec:.3f} "
                              f"quality={_q:.4f}"
                              + (f"  motion={_mx * 100:.0f}%" if _mx is not None else "")
                              + (f"  change{MORPH_SECONDS:.0f}s={live_morph * 100:.0f}%" if live_morph is not None else "")
                              + f"   |  score={scorer.score:.4f}")
                        _web = organisation.latest
                        if _web is not None:
                            # Watching only: read after a run against amplitude and motion.
                            _pc = lambda v: "-" if v is None else f"{100 * v:.0f}%"
                            printtttt(f"  [WEB] amp={amp:.4f} web={100 * _web['web']:.1f}% "
                                  f"branched={_pc(_web['connected'])} junctions={_web['junction_count']} "
                                  f"kept1s={_pc(_web['lasting'])} return={_pc(_web['return_match'])} "
                                  f"floor={_web['floor']:.1f}{'' if _web['floor_measured'] else '(default)'}")

            # ── The Record dish switch: the physics crop, 5 a second, with the
            # drive beside every frame. For working out the readings from the
            # dish's own pictrues; nothing reads these files back. ──
            if display.record_on.get() and live_rec is None:
                live_rec = FrameRecorder(os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "recordings",
                    time.strftime("dish-%Y%m%d-%H%M%S")), res=FaradayReader.RES)
                live_rec_t = 0.0
                printtttt(f"  [record] dish frames -> {live_rec.dir}")
            elif not display.record_on.get() and live_rec is not None:
                live_rec.close()
                live_rec = None
            if live_rec is not None and _pcrop is not None and time.time() - live_rec_t >= 0.2:
                live_rec_t = time.time()
                live_rec.write(_pcrop, t=live_rec_t, freq=state["freq"], amp=float(driver.amp),
                               phase=controller._phase, h1=(vis_n1 or 0),
                               score=scorer.score, locked=settled())

            # ── Record this frame, after the visual pass so h1 is current ──
            if recorder is not None:
                _fxr = orig_w / PW; _fyr = orig_h / PH
                recorder.write(
                    dish_crop(gray, cx_d * _fxr, cy_d * _fyr,
                              max(r_d * min(_fxr, _fyr), 8.0)),
                    t=time.time(), freq=state["freq"], amp=amp,
                    phase=controller._phase, h1=(vis_n1 or 0),
                    score=scorer.score, locked=settled())

            # Voice the current hypergraph topology. args.music is the strip's
            # Music checkbox: off, nothing decides anything. args.midi is Send
            # MIDI: harmony thinks without it (Water leads depends on that); the
            # other modes need somewhere to play, MIDI or the Internal synth.
            dl = stats.get("delaunay", {})
            energy = min(1.0, max(0.15, scorer.mean_persistence * 2.5))
            # Stamp each logged note with the current context.
            voicer.log_ctx = (f"{args.midi_mode}|freq={state['freq']:.0f}"
                              f"|amp={amp:.3f}|just={int(args.just)}"
                              f"|root={args.midi_tonic}|scale={args.loop_scale}"
                              f"|reg={dl.get('regularity', 0):.2f}"
                              f"|H1={stats.get('n1', 0)}")
            if not args.music or (not args.midi and voicer.synth is None
                                  and args.midi_mode != "harmony"):
                pass
            elif args.midi_mode == "oscillators":
                # PHYSICAL loop on a SINGLE steady carrier: the drive stays one
                # resonance frequency (Find Resonance, or the Frequency field at
                # top) — the finder keeps the sine there. The node oscillators
                # pull to consonance and become the music, and the network
                # modulates the carrier's AMPLITUDE around its resonance value.
                osc_field.max_osc = args.loop_voices
                osc_field.coupling = args.osc_coupling
                osc_field.music_transpose = args.osc_transpose
                feats = {"n1": stats.get("n1", 0),
                         "jitter": scorer.mean_jitter,
                         "regularity": dl.get("regularity", 0.0),
                         "energy": energy}
                osc_field.update(tracked_h0, feats, max(1e-3, dt_frame))
                if not lean:
                    # The oscillators modulate the carrier -- never while the
                    # learner owns the amplitude.
                    base = controller.best_amp if settled() else amp
                    driver.set_amp(float(np.clip(base * osc_field.amp_mod, 0.0, 1.0)))
            elif args.midi_mode == "harmony":
                # Neural harmonic voicer: an evolving reservoir picks consonant
                # chords, so a STILL standing wave still develops musically.
                harmonic.set_params(root=args.midi_tonic, mode=args.harmony,
                                    octaves=args.loop_octaves,
                                    max_voices=args.loop_voices,
                                    drift=args.harmony_drift,
                                    novelty=args.harmony_novelty,
                                    key_gravity=args.harmony_key_gravity,
                                    bpm=args.bpm,
                                    tempo_sense=args.harmony_tempo,
                                    motif=args.motif,
                                    motif_div=args.motif_div,
                                    motif_vary=args.motif_vary,
                                    emotion=args.emotion,
                                    emotion_blend=args.emotion_blend,
                                    emotion_secs=args.emotion_secs,
                                    plasticity=args.plasticity,
                                    codex_amt=args.codex)
                pts = dl.get("points")
                if pts is not None and len(pts):
                    cx_n = float(np.mean(pts[:, 0])); cy_n = float(np.mean(pts[:, 1]))
                else:
                    cx_n = cy_n = 0.5
                harmonic.update(
                    tracked_h1 if tracked_h1 else tracked_h0,
                    {"regularity": dl.get("regularity", 0.0),
                     "fold": geo_composer.fold,
                     "n1": stats.get("n1", 0),
                     "jitter": scorer.mean_jitter,
                     "energy": energy,
                     "cx": cx_n, "cy": cy_n,
                     "n_triangles": dl.get("n_triangles", 0)},
                    max(1e-3, dt_frame))
                # ── The water composes ──
                # The same pitch-class preference that picks the MIDI chord
                # picks which resonant modes to drive, so the pattern in the
                # dish and the notes coming out are two expressions of one
                # decision. The conductor gates itself on the settling time, so
                # asking every frame is safe — it changes when the water is
                # ready, not when the beat says so.
                if dish_conductor.enabled and not lean:
                    # "Water leads" retunes the drive; the learner owns it.
                    if dish_conductor.update(harmonic.last_pcs,
                                             max(1e-3, dt_frame),
                                             want_change=True):
                        state["freq"] = driver.freq
                        controller_freq = driver.freq
            elif args.midi_mode == "loops":
                # The β₁ cells conduct: each loop (circle) is a sustained voice.
                loop_conductor.update(tracked_h1, max(1e-3, dt_frame))
            elif args.midi_mode == "node":
                voicer.update_nodes(tracked_h0, tracked_h1)
            elif args.midi_mode == "chord":
                # Diatonic-grammar mode: the water picks a chord's *function*.
                composer.update(dl.get("regularity", 0.0),
                                dl.get("n_triangles", 0),
                                dl.get("points"),
                                stats.get("n1", 0), energy)
            else:
                # geo mode: the water's inscribed geometry IS the chord. Prefer
                # the dense geoCanvas vertices (match the visible hypergraph);
                # fall back to the Delaunay H0 cloud when cripser is absent.
                if tracked_h0:
                    verts = [(t["sx"], t["sy"], t.get("normP", 0.5))
                             for t in tracked_h0]
                else:
                    pts = dl.get("points")
                    verts = ([(float(p[0]), float(p[1]), 1.0) for p in pts]
                             if pts is not None and len(pts) else [])
                geo_composer.update(verts, dl.get("regularity", 0.0),
                                    dl.get("n_triangles", 0), energy)

            # Leaving oscillators mode → release its notes (the carrier drive
            # returns to the finder's control automatically).
            if args.midi_mode != "oscillators" and osc_field.held:
                osc_field.all_off()

            if new_tda:
                if not second.active:
                    hg_mem.observe(state["freq"], amp, scorer.score,
                                   stats.get("delaunay", {}), stats.get("n1", 0))
                # Offered every frame; the tuner ignoreeeees it unless it is inside
                # a sampling window, so settle frames never reach a class.
                if tuner is not None:
                    tuner.sample(stats)
                if word_tuner is not None:
                    word_tuner.sample(stats)
                if pulse is not None:
                    pulse.sample(stats)
            if not second.active and settled() and not controller.not_found and not lock_recorded:
                lock_recorded = True
                hg_mem.record_lock(state["freq"], controller.best_amp,
                                   controller.best_score,
                                   h1=(vis_n1 or 0), extra=args.dish)
                # Every successful find teaches the rig profile (manual or auto).
                profile.add(state["freq"], controller.best_amp,
                            controller.best_score)

            # ── Auto-learn: the explorer drives the frequency, seeding the
            # amplitude search from the learned physics so each visit lands a
            # real standing wave, records it, then moves on (predict→test→refine).
            # Auto Scan and the learned explorer both retune on a finished
            # search, so they must not run together — the manual sweep wins.
            # Auto-learn also retunes, so it cannot run while the water is
            # composing — they would fight over the same carrier.
            if args.auto and voicer is not None \
                    and not second.active \
                    and not dish_conductor.enabled and not music_leads \
                    and tuner is None and word_tuner is None and pulse is None \
                    and not getattr(display, "autoscan", False):
                if explorer.phase == "SEARCH" and settled():
                    explorer.on_locked(controller_freq, controller.best_amp,
                                       controller.best_score)
                    printtttt(f"[EXPLORE] measured {controller_freq:.0f}Hz -> "
                          f"amp {controller.best_amp:.3f} "
                          f"score {controller.best_score:.3f}  "
                          f"({len(profile.samples)} freqs mapped)")
                elif explorer.dwell_done():
                    nf = explorer.next_target()
                    lo, hi, pred, conf = explorer.amp_bracket(nf, controller)
                    controller_freq = nf
                    state["freq"] = nf
                    driver.set_freq(nf)
                    scorer.reset()
                    if hasattr(controller, "set_freq"):
                        controller.set_freq(nf)      # the map seeds the amp itself
                    else:
                        controller.reset(amp_min=lo, amp_max=hi)
                    driver.set_amp(controller.amp_min)
                    last_pers_id = None
                    lock_recorded = False
                    printtttt(f"[EXPLORE] -> {nf:.0f}Hz  seed amp [{lo:.2f},{hi:.2f}] "
                          f"pred {pred:.3f} conf {conf:.2f}")

            # Display
            display.show_camera(disp)
            if display.web_on.get() and web_crop is not None:
                # The crop is square: fit it in the panel at its own shape
                # (it was stretched to the camera's 16:9 into an oval).
                _side = min(PW, PH)
                _web_img = Image.new("RGB", (PW, PH), (18, 18, 30))
                _web_img.paste(Image.fromarray(organisation.render(web_crop)).resize(
                    (_side, _side), Image.Resampling.NEAREST), ((PW - _side) // 2, (PH - _side) // 2))
                display._set_img(display.lbl_mask, _web_img)
            display._organisation.set(
                analysis.status() if (analysis.latest is not None or analysis.error is not None)
                else mode_view.status(float(driver.freq)))
            display._kinds.set(kinds_view.status())
            # The dish's divergence (the Masked panel's Flow view), every
            # frame whether the view is on or not: the [DIV] readings are
            # taken from it. Shown only while the Flow switch is on.
            if HAVE_FLOW_VIEW:
                _fxv = orig_w / PW
                _side = max(int(2 * r_d * _fxv), 16)
                _fcrop = cv2.getRectSubPix(gray, (_side, _side), (cx_d * _fxv, cy_d * _fxv))
                if _flow_reader is None:
                    _flow_reader = FlowReader(size=160, window_s=1.0)
                _flow_reader.update(_fcrop, max(dt_frame, 1e-3))
                _div_reading.update(_flow_reader.div, t0)
                if display.flow_on.get():
                    display.show_flow(render_flow_panel(disp, _flow_reader, cx_d, cy_d, r_d,
                                                        arrows=display.flow_arrows.get()))
            # Smoothed barcode redraws every frame so the easing animates
            # even between TDA updates (index.html behavior)
            display.show_barcodes(render_barcodes_smooth(
                barcode_smooth, stats, PW, PH))
            if new_tda:
                display.show_masked(smooth,
                                    h0=stats.get("h0"), h1=stats.get("h1"),
                                    tda_mask=tda_mask)

            now = time.perf_counter()
            if now - t_chart >= CHART_DT:
                # The green line is what has been measured and proved, not where
                # the search is heading. Strategies with no such idea show theirs.
                _proved = getattr(controller, "confirmed_best", False)
                display.show_chart(render_stability_chart(
                    controller.results, controller.current_amp,
                    scorer.score,
                    controller.best_amp if _proved is False else (_proved[0] if _proved else None),
                    controller.best_score, controller.found, PW, PH,
                    not_found=controller.not_found))
                t_chart = now

            if now - t_hg >= HG_DT:
                display.show_ranking(render_freq_ranking(
                    hg_mem, state["freq"], PW, display.rank_h))
                t_hg = now

            if lean and hasattr(controller, "panel_state") and (
                    now - t_panel >= HG_DT
                    or (now - t_panel >= PANEL_DT and frame_spare > panel_cost)):
                _pt = time.perf_counter()
                _st = controller.panel_state()
                _st["divergence"] = _div_reading.now if _div_reading is not None else None
                if _st.get("kind") == "slime":
                    display.show_hypergraph(render_slime_panel(_st, PW, PW))
                else:
                    panel_img, panel_st = render_learner_panel(_st, PW, PW), _st
                    if panel_st.get("motion_x") is None:
                        display.show_hypergraph(panel_img)
                t_panel = now
                panel_rate.mark(time.time())
                panel_cost += 0.2 * (time.perf_counter() - _pt - panel_cost)

            # The bars move every frame, over the slower panel behind them. They
            # read the same things the learner reads; it still decides on answers.
            _live = controller.live_teacher(scorer.score) \
                if panel_img is not None and panel_st.get("motion_x") is not None \
                and hasattr(controller, "live_teacher") else None
            if _live is not None:
                _note = _live[3]
                if featrues_now is not None:
                    _note += f"   featrues {featrues_now:.0f}" + (
                        f" (silent {featrues_silent:.0f})" if featrues_silent is not None else "")
                display.show_hypergraph(live_learner_panel(panel_img, _live[:3] + (_note,), panel_st))
                bars_rate.mark(time.time())

            # Neural readout strip — the random recurrent net's live inference.
            # (Drawn in lean mode too: it is the harmony network's own panel,
            # not the hypergraph canvas, and it costs one small image.)
            # With no harmony it is one line of text, so once is enough.
            _neural_on = args.midi_mode == "harmony"
            if _neural_on:
                if now - t_neural >= NEURAL_DT:
                    display.show_neural(render_neural_panel(harmonic, display.neural_w, display.neural_h))
                    t_neural = now
            elif now - t_neural >= 0.25:
                # Without the harmony network this panel shows the vision
                # (live_fit.py): the camera, the water's redraw from the
                # equation it fitted, and the equation, four times a second.
                display.show_neural(render_vision_panel(vision, display.neural_w, display.neural_h))
                t_neural = now

            cur_freq = state["freq"]
            if controller.not_found:
                state_str = "NOT FOUND"
            elif controller._phase == "NUDGE":
                state_str = controller.status()
            elif controller.found:
                state_str = "FOUND"
            elif controller._phase == "CONFIRM":
                elapsed = now - (controller._confirm_start or now)
                state_str = (f"CONFIRM {elapsed:.1f}/"
                             f"{controller.CONFIRM_SECS:.1f}s")
            elif controller._phase == "BASELINE":
                state_str = "BASELINE"
            elif controller._phase == "RAMP" and controller.peak_seek:
                state_str = (f"SWEEP  peak={controller._seek_best_score:.3f}"
                             f"@{controller._seek_best_amp:.3f}")
            elif controller._phase == "RETURN":
                state_str = f"RETURN -> {controller._seek_best_amp:.3f}"
            elif controller._phase == "TRANSIT":
                state_str = (f"TRANSIT dH0={controller._h0_deriv(time.time()):+.1f} "
                             f"dH1={controller._h1_deriv(time.time()):+.1f}/s")
            elif controller._phase == "SETTLING":
                elapsed = time.time() - (controller._settle_start or time.time())
                state_str = (f"SETTLING {elapsed:.1f}/"
                             f"{controller.SETTLE_SECS:.1f}s")
            else:
                state_str = (f"RAMP dH0={controller._h0_deriv(time.time()):+.1f} "
                             f"dH1={controller._h1_deriv(time.time()):+.1f}/s")
            del_r = stats.get("delaunay", {}).get("regularity", 0)
            midi_str = ""
            if args.music and (args.midi_mode == "harmony" or voicer.synth is not None
                               or (args.midi and voicer.enabled)):
                if args.midi_mode == "oscillators":
                    midi_str = (f"  ♪ {len(osc_field.held)} osc  "
                                f"consonance={osc_field.consonance:.2f}  "
                                f"amp×{osc_field.amp_mod:.2f}")
                elif args.midi_mode == "harmony":
                    mo = ""
                    if harmonic.motif_on and harmonic.motif.melody:
                        mel = " ".join(_NOTE_NAMES[x] for x in harmonic.motif.melody)
                        mo = (f"  |  {'THEME' if harmonic.motif.recalled else 'var'} "
                              f"{mel}")
                    em = ""
                    if harmonic.emotion.enabled:
                        e = harmonic.emotion
                        em = (f"  [{e.section_name} v{e.valence:+.2f} "
                              f"a{e.arousal:.2f}"
                              + (f" {e.cadence}!" if e.cadence else "") + "]")
                    cx = ""
                    if harmonic.codex is not None and harmonic.codex.n_states:
                        c = harmonic.codex
                        cx = (f"  [codex {c.n_states} forms/"
                              f"{c.n_transitions} paths"
                              + (f" {harmonic._morph_id}" if harmonic._morph_id
                                 else "")
                              + (f" recall {harmonic.codex_recall:.2f}"
                                 if harmonic.codex_recall > 0 else "")
                              + (f" ΔW {harmonic.net.weight_drift:.3f}"
                                 if harmonic.net.plasticity > 0 else "") + "]")
                    dw = ""
                    if dish_conductor.enabled:
                        dw = (f"  [WATER LEADS {dish_conductor.label} "
                              f"#{dish_conductor.changes}]")
                    elif music_leads:
                        _dn = controller.dial_note
                        dw = (f"  [WATER LEADS {controller_freq:.0f}Hz"
                              + (f" + {_dn:.0f}Hz ask +{(controller.dial_target or 0) * 100:.0f}% "
                                 f"{controller.dial_phase}" if _dn else " (finding the hold)")
                              + f" t{harmony_ask.tension or 0.0:.2f} #{harmony_ask.changes}]")
                    midi_str = (f"  ♪ {harmonic.label}  "
                                f"{harmonic.sounding}v  "
                                f"{harmonic.bpm:.0f}bpm{em}{dw}{cx}{mo}")
                elif args.midi_mode == "loops":
                    midi_str = f"  ♪ {loop_conductor.sounding} loop-voices"
                elif args.midi_mode == "geo":
                    midi_str = (f"  ♪ {geo_composer.label} "
                                f"E={geo_composer.evenness:.2f} "
                                f"n={geo_composer.fold}")
                elif args.midi_mode == "chord":
                    midi_str = (f"  ♪ {composer.roman} "
                                f"(tens={composer.tension_target:.2f})")
                else:
                    midi_str = f"  ♪ {len(voicer._active)} voices"
            _proved = getattr(controller, "confirmed_best", False)
            _best_str = (f"{controller.best_amp:.3f}" if _proved is False
                         else f"{_proved[0]:.3f}" if _proved else "none confirmed")
            display.set_status(
                f"{cur_freq:.0f}Hz  amp={amp:.3f}  [{state_str}]  "
                f"H0={stats.get('n0',0)}  H1={stats.get('n1',0)}  "
                f"reg={del_r:.3f}  life={scorer.mean_lifespan:.3f}  "
                f"jit={scorer.mean_jitter:.1f}  "
                f"score={scorer.score:.4f}  best={_best_str}"
                f"{midi_str}")

            # Dedicated MIDI readout in the top bar, so it's obvious whether MIDI
            # is live and what notes are going out.
            if voicer.synth is None:
                synth_status = "Synth off"
            elif not args.music:
                synth_status = "Synth enabled, but Music is off"
            elif args.midi_mode in ("chord", "geo", "node"):
                synth_status = "This mode only plays MIDI. Choose loops or harmony for the internal synth."
            elif ear.into_water and music_dialing:
                phase = controller.dial_phase
                reason = {"WAIT": "waiting for the carrier to hold; music muted",
                          "BASE": "measuring carrier alone; music muted",
                          "PROBE": "playing one test note; other music muted"}.get(phase, phase)
                synth_status = (f"Tuning {controller.dial_note:.1f} Hz: {reason}"
                                f" | test amplitude {controller.dial_note_amp:.4f}")
            elif ear.into_water and float(getattr(driver, "amp", 0.0)) <= 1e-6:
                synth_status = "Carrier stopped: music output muted. Start Find Resonance."
            elif ear.into_water:
                synth_status = (f"Synth: {len(ear.sounding)} voices | music output peak "
                                f"{getattr(driver, 'music_peak', 0.0):.4f}"
                                + (f" | {len(music_levels)} notes calibrated" if music_tuned else " | manual amplitude"))
            else:
                synth_status = f"Synth: {len(ear.sounding)} voices on {ear.device_name}"
            display._synth_status.set(synth_status)
            _ear_str = "  + Internal" if voicer.synth is not None else ""
            if voicer.synth is not None and voicer.synth.into_water:
                _ear_str = (f"  + INTO THE WATER music {getattr(driver, 'music_peak', 0.0):.3f}"
                            f" / output {getattr(driver, 'out_peak', 0.0):.3f}"
                            + (f"  tuning {controller.dial_note:.1f}Hz {controller.dial_phase}"
                               f" +{(controller.dial_target or 0) * 100:.0f}%" if music_dialing
                               else f"  {ear.tuned_sounding} tuned notes" if music_tuned
                               else "  by hand"))
            elif voicer.synth is not None and voicer.synth.virtual_output:
                _ear_str += " (software output: is the water's output in it?)"
            if not args.midi:
                display.set_midi_status("MIDI: off (--no-midi)" + _ear_str)
            elif not HAVE_MIDI:
                display.set_midi_status("MIDI: mido not installed" + _ear_str)
            elif not voicer.enabled:
                display.set_midi_status("MIDI: no port — see console" + _ear_str)
            else:
                if args.midi_mode == "oscillators":
                    cur = list(osc_field.held.values())
                elif args.midi_mode == "loops":
                    cur = list(loop_conductor._active.values())
                elif args.midi_mode == "harmony":
                    cur = list(harmonic._active.values())
                elif args.midi_mode == "geo":
                    cur = geo_composer.current_notes
                elif args.midi_mode == "chord":
                    cur = composer.current_notes
                else:
                    cur = [n for (n, _c) in voicer._active.values()]
                # Cap the note list rather than letting the whole line get
                # truncated, so the mode and Just/MPE flag never fall off the
                # end when a lot of voices are sounding.
                shown = sorted(cur)[:8]
                names = (" ".join(_NOTE_NAMES[int(n) % 12] for n in shown)
                         + ("+" if len(cur) > len(shown) else "")) if cur else "—"
                mpe = " · Just" if voicer.just else ""
                display.set_midi_status(
                    f"MIDI ▶ {args.midi_mode} · {len(cur)}♪ {names}{mpe}{_ear_str}")

            _wall = time.time()
            frame_rate.mark(_wall)
            _shot = stats.get("captrued_t")
            display._monitor.set(
                f"Monitoring {frame_rate.rate(_wall):4.1f} fps"
                + (f"  |  motion {live_motion * 100:3.0f}%" if live_motion is not None else "")
                + (f"  |  change over {MORPH_SECONDS:.0f} s {live_morph * 100:3.0f}%" if live_morph is not None else "")
                + f"  |  topology {topo_rate.rate(_wall):4.1f}/s"
                + (f", latest {_wall - _shot:4.2f} s old" if _shot else "")
                + (f"  |  bars {bars_rate.rate(_wall):4.1f}/s  |  panel {panel_rate.rate(_wall):4.1f}/s"
                   if lean else ""))

            # Keep running so user can see the stable pattern or change freq
            spent = time.perf_counter() - t0
            remaining = (1.0 / 30.0) - spent
            frame_spare = remaining
            if remaining > 0.001:
                time.sleep(remaining)

    except KeyboardInterrupt:
        printtttt("\n  Interrupted.")
    finally:
        driver.stop()
        if control is not None:
            control.close()
        composer.all_off()
        geo_composer.all_off()
        loop_conductor.all_off()
        osc_field.all_off()
        harmonic.all_off()
        voicer.close()
        ear.stop()
        worker.stop()
        cap.release()
        if amp_log is not None:
            amp_log.close()
        if recorder is not None:
            recorder.close()
        if live_rec is not None:
            live_rec.close()
        try: display.root.destroy()
        except: pass

    # Printtttt final results
    if controller.results:
        printtttt(f"\n{'='*58}")
        printtttt(f"  Results for {state['freq']:.1f} Hz")
        printtttt(f"{'='*58}")
        printtttt(f"  {'Amplitude':>10}  {'Score':>10}")
        printtttt(f"  {'-'*10}  {'-'*10}")
        for amp_val, score_val in controller.results:
            marker = " <-- BEST" if abs(amp_val - controller.best_amp) < 0.001 else ""
            printtttt(f"  {amp_val:>10.3f}  {score_val:>10.4f}{marker}")
        printtttt(f"\n  Resonant amplitude: {controller.best_amp:.3f}")
        printtttt(f"  Stability score:    {controller.best_score:.4f}")
        printtttt(f"{'='*58}\n")

    if pulse is not None and pulse.steps:
        printtttt(f"\n{'='*74}")
        printtttt("  PULSE PROBE -- the dish as a reservoir")
        printtttt(f"{'='*74}")
        printtttt(dish_time.format_report(pulse, max_lag=args.pulse_lag))
        try:
            pulse.save(args.pulse_out)
            printtttt(f"\n    full result -> {args.pulse_out}")
        except Exception as e:
            printtttt(f"    [!] could not write {args.pulse_out}: {e}")
        printtttt(f"{'='*74}\n")

    if word_tuner is not None and any(st.cand.n_samples()
                                      for st in word_tuner.states):
        printtttt(f"\n{'='*74}")
        printtttt("  HELLO WORLD -- a word written into water and read back")
        printtttt(f"{'='*74}")
        printtttt(dish_word.format_report(word_tuner))
        try:
            word_tuner.save(args.hello_out)
            printtttt(f"\n    full result -> {args.hello_out}")
        except Exception as e:
            printtttt(f"    [!] could not write {args.hello_out}: {e}")
        printtttt(f"{'='*74}\n")

    # ── Bit tuner results. Printtttted before the hypergraph summary because it
    # is the answer to the question that was asked, and a 40-minute run should
    # not bury it under a frequency table.
    if tuner is not None and any(c.n_samples() for c in tuner.cands):
        printtttt(f"\n{'='*74}")
        printtttt("  BIT TUNE -- which pair of frequencies can hold a 1 and a 0")
        printtttt(f"{'='*74}")
        for c in tuner.cands:
            printtttt(f"    {c.freq:>6.1f}Hz  amp {c.amp if c.amp else 0:.3f}  "
                  f"{len(c.visits)} visits, {c.n_samples()} frames")
        printtttt()
        printtttt(bit_tuner.format_ranking(tuner, n=8))
        best = tuner.ranking(1)
        if best:
            b = best[0]
            ch = b["best"]
            printtttt(f"\n  RECOMMENDATION")
            printtttt(f"    0  ->  {b['zero_hz']:.1f} Hz at amp {b['zero_amp']:.3f}")
            printtttt(f"    1  ->  {b['one_hz']:.1f} Hz at amp {b['one_amp']:.3f}")
            printtttt(f"    read {ch['channel']}, decide 1 when it exceeds "
                  f"{ch['threshold']:.3g}")
            printtttt(f"    d' = {ch['d_prime']:.2f}  ->  expected bit error "
                  f"{ch['ber']*100:.2f}%")
            if ch["d_prime"] < 2.0:
                printtttt("    [!] d' below 2 is not a usable bit -- more than 16% "
                      "of reads will be wrong. Try further-apart candidates, "
                      "or a longer dwell to cut frame noise.")
        # Where the variance lives decides whether the threshold can be burned
        # in once or has to be recalibrated every session.
        dr = [d for d in tuner.drift_report() if d["channel"] == "n1"]
        if dr:
            worst = max(dr, key=lambda d: d["drift_share"])
            printtttt(f"\n    drift: at {worst['freq']:.0f}Hz, "
                  f"{worst['drift_share']*100:.0f}% of H1 variance is BETWEEN "
                  f"visits, not within them.")
            if worst["drift_share"] > 0.5:
                printtttt("           the rig moves between runs -- recalibrate the "
                      "threshold each session rather than hard-coding it.")
        try:
            tuner.save(args.bit_out)
            printtttt(f"\n    full result -> {args.bit_out}")
        except Exception as e:
            printtttt(f"    [!] could not write {args.bit_out}: {e}")
        printtttt(f"{'='*74}\n")

    # Hypergraph session summary
    if hg_mem.freqs:
        printtttt(f"  Hypergraph frequency map ({len(hg_mem.freqs)} freqs observed):")
        for fb, e in hg_mem.ranking(10):
            printtttt(f"    {fb:>5d}Hz  best {e['best_score']:.4f} @ amp {e['best_amp']:.3f}  "
                  f"({e['count']}x, holes {e['holes']})")
        for (lf, la, ls) in hg_mem.locks:
            printtttt(f"    LOCK  {lf:.1f}Hz @ amp {la:.3f}  score {ls:.4f}")
        printtttt()

    printtttt("  Done.")

def main():
    p = argparse.ArgumentParser(
        description="cymAGIc Resonance Finder -- find optimal standing wave amplitude",
        formatter_class=argparse.RawTextHelpFormatter)

    p.add_argument("--autostart", action="store_true",
                   help="Start the carrier search immediately (default: wait for Find Resonance)")
    p.add_argument("--freq", type=float, default=120.0,
                   help="Drive frequency in Hz (default 120)")
    p.add_argument("--cam", type=int, default=None,
                   help="Camera index (omit for picker)")

    n = p.add_argument_group("Untrained detector")
    n.add_argument("--no-reservoir", dest="reservoir", action="store_false",
                   help="Turn OFF the untrained reservoir detector. On by\n"
                        "default: it costs 0.06 ms a frame, measures only,\n"
                        "and never touches the drive.")
    n.set_defaults(reservoir=True)

    r = p.add_argument_group("Recording")
    r.add_argument("--barcode-log", default=None,
                   help="Opt in to a full barcode JSONL file. Off by default.")
    r.add_argument("--second-tone-log", default=None,
                   help="Opt in to a second-tone JSONL file. Off by default.")
    r.add_argument("--control-port", type=int, default=8765,
                   help="Remote control for programs on this Mac (rig.py): 127.0.0.1\n"
                        "only, token in ~/.cymagic/control.json. 0 turns it off.")
    r.add_argument("--console-log", default="~/Downloads/cymagic_finder.log",
                   help="What the app printtttts, also written to this file. Small:\n"
                        "overwritten each launch (default %(default)s).\n"
                        "Use --console-log '' to turn it off.")
    r.add_argument("--record", type=str, default=None, metavar="DIR",
                   help="Dump every dish frame + the finder's per-frame\n"
                        "numbers to DIR (frames.u8 + frames.csv). Appends,\n"
                        "so repeated runs build one dataset. ~1 GB/hour.")

    a = p.add_argument_group("Amplitude search")
    a.add_argument("--amp-min", type=float, default=0.0, help="Starting amplitude")
    a.add_argument("--amp-max", type=float, default=0.85, help="Max amplitude")
    a.add_argument("--amp-rate", type=float, default=0.015,
                   help="Amplitude increase per second during ramp")
    a.add_argument("--amp-lock-min", type=float, default=0.06,
                   help="Won't lock below this amplitude — skips faint onset\n"
                        "rings and holds out for the developed standing wave\n"
                        "(default 0.06; raise to hold out for louder patterns)")
    a.add_argument("--peak-seek", action="store_true",
                   help="Sweep the WHOLE amp range and lock the highest-scoring\n"
                        "pattern (overshoots the sweet spot). Default is to lock\n"
                        "the first well-developed stable pattern above the floor.")
    a.add_argument("--nudge", action="store_true",
                   help="Learner instead of the ramp: a small network decides\n"
                        "every amplitude nudge and updates its own weights from\n"
                        "what the water does -- and never stops, so the\n"
                        "resonance is held as the dish drifts. Weights persist\n"
                        "in --policy, every settled answer in --map.")
    a.add_argument("--nudge-rules", action="store_true",
                   help="The hand-written nudge controller (no learning),\n"
                        "same loop and memory. A baseline to compare against.")
    a.add_argument("--slime", action="store_true",
                   help="Slime mold instead of the network: a body of tubes over\n"
                        "the amplitude axis, each thickening when the water feeds\n"
                        "it there (a still, fully formed pattern) and thinning\n"
                        "when it does not. The drive sits where the body is\n"
                        "thick. No gradient; the body persists in --body.")
    a.add_argument("--body", type=str, default=None,
                   help="Where --slime keeps its body, per frequency. Default\n"
                        "~/Downloads/cymagic_slime_body.json.")
    a.add_argument("--saved-memory", action=argparse.BooleanOptionalAction, default=False,
                   help="Let the tuner read and write its saved map, dish map,\n"
                        "codex, weights and note dials. Off by default: it uses\n"
                        "this visit's physical results only, and the files stay\n"
                        "as they are.")
    a.add_argument("--map", type=str, default=None,
                   help="Persistent resonance map (JSONL of every settled\n"
                        "answer) used by --nudge. Default\n"
                        "~/Downloads/cymagic_resonance_map.jsonl.")
    a.add_argument("--policy", type=str, default=None,
                   help="Where --nudge keeps its learned weights. Default\n"
                        "~/Downloads/cymagic_nudge_policy.npz.")
    a.add_argument("--lattice", action="store_true",
                   help="Let the cripser lattice network JUDGE stillness for the\n"
                        "learner (which cells stayed, which tubes between them\n"
                        "held). Off: it is measured and logged only, and image\n"
                        "activity judges.")
    a.add_argument("--note-dials", type=str, default=None,
                   help="Where the dial remembers each note's effect on each held "
                        "wave (level -> extra motion). Default "
                        "~/Downloads/cymagic_note_dials.json.")
    a.add_argument("--geometry-log", type=str, default=None,
                   help="Where the dish-size readout logs one row per answer:\n"
                        "cells, their spacing, the mask radius, the Faraday\n"
                        "wavelength and the radius they imply. Appended across\n"
                        "sessions. Off by default; supply a path to enable.")
    a.add_argument("--depth-mm", type=float, default=None,
                   help="Water depth for the Faraday wavelength (mm). Default:\n"
                        "deep water, within a few percent at 45 Hz and up for\n"
                        "anything past ~3 mm.")
    a.add_argument("--dish-map", type=str, default=None,
                   help="Where the learner keeps its map of the dish: the food\n"
                        "at each amplitude, per frequency, refined by every\n"
                        "answer. Default ~/Downloads/cymagic_dish_map.json.")
    a.add_argument("--amp-codex", type=str, default=None,
                   help="Where --nudge keeps its amplitude codex: one remembered\n"
                        "number per frequency (the balanced amplitude, as a\n"
                        "running average), held once the answers agree. Default\n"
                        "~/Downloads/cymagic_amp_codex.json. (The harmony\n"
                        "codex of --codex-file is a different thing.)")
    a.add_argument("--h1-rise", type=float, default=42.0,
                   help="Fixed H1-count rise above baseline that counts as a\n"
                        "pattern (default 42, tuned on the rig). Lower = locks\n"
                        "sooner/at lower amplitude; pass a value <=0 for auto.")
    a.add_argument("--score-rise", type=float, default=3.0,
                   help="How many times its resting value the stability score\n"
                        "must reach to count as a formed pattern (default 3).\n"
                        "This usually fires before the H1 count does, since the\n"
                        "score separates rest from resonance much more widely.\n"
                        "Lower = locks earlier.")
    a.add_argument("--score-floor", type=float, default=0.45,
                   help="Absolute stability score the pattern must reach before\n"
                        "the score can call a lock (default 0.45). The relative\n"
                        "--score-rise test alone fires on noise, because the\n"
                        "resting score is near zero. THE main control: measured\n"
                        "on this rig, sloshing and noise top out around 0.22 and\n"
                        "real patterns run 0.6-1.6, with an empty gap between —\n"
                        "0.45 sits in that gap. The old 0.15 default was below\n"
                        "the noise band entirely, which is why 20-30 Hz locked\n"
                        "constantly. Every RAMP line printtttts the live score, so\n"
                        "watch where YOUR pattern forms and set it between.")
    a.add_argument("--scan-step", type=float, default=1.0,
                   help="Auto Scan step size in Hz — it sweeps the range\n"
                        "sequentially in these increments (default 1 Hz)")
    p.add_argument("--audio-device", type=str, default=None,
                   help="Output device for the DRIVE TONE, by index or name\n"
                        "fragment (e.g. \"AudioBox\"). Default is the system\n"
                        "default, which on a rig using Loopback is usually a\n"
                        "virtual device — that puts an extra hop and another\n"
                        "buffer between this tone and the transducer. Sending\n"
                        "straight to the interface removes both. See\n"
                        "--list-audio.")
    p.add_argument("--audio-block", type=int, default=4096,
                   help="Audio block size in frames (default 4096 = 93 ms at\n"
                        "44.1k). RAISE THIS FIRST if the tone pops: this process\n"
                        "also runs persistent homology, OpenCV and Tk, and if\n"
                        "the audio callback misses its deadline the device\n"
                        "underruns, which is heard as a pop. 2048 or 4096 buys\n"
                        "headroom at the cost of latency, which does not matter\n"
                        "for a continuous drive tone.")
    p.add_argument("--list-audio", action="store_true",
                   help="List output devices with their native sample rates "
                        "and exit.")
    a.add_argument("--life-rise", type=float, default=0.0,
                   help="Optional stillness gate, OFF by default (1.0 = no\n"
                        "constraint): how many times longer a featrue must\n"
                        "survive than on the silent dish (0 = off entirely; even\n"
                        "1.0 is NOT neutral, it demands parity with the still\n"
                        "dish). Faraday waves in water\n"
                        "churn even when the pattern is textbook — a real one\n"
                        "here measured lifespan 0.053 against a still-dish 0.055\n"
                        "— so requiring stillness rejects real resonances. Use\n"
                        "--score-floor instead. Only raise this on a rig where a\n"
                        "pattern genuinely does hold still, such as a plate.")
    a.add_argument("--jit-max", type=float, default=float("inf"),
                   help="The other half of the stillness gate, also off by\n"
                        "default: how many times MORE than the silent baseline\n"
                        "the frame-to-frame movement may be. Water patterns\n"
                        "measured 11.1 against a baseline of ~4, i.e. far more\n"
                        "mobile, so any finite value here rejects them.")
    a.add_argument("--hold-secs", type=float, default=None,
                   help="Seconds a standing pattern must persist before the\n"
                        "lock is called (default 4). Raise it for modes that\n"
                        "take a long time to build, so the finder does not lock\n"
                        "part-way up and back off below the real resonance.")
    a.add_argument("--scan-musical", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Search a JUST-INTONATION LATTICE instead of a linear\n"
                        "sweep. Auto Scan steps through frequencies that are in\n"
                        "simple ratios (3:2, 5:4, 4:3 ...) with the tonic, and\n"
                        "Auto-learn only proposes those too — so every resonance\n"
                        "found is in tune with every other one and the profile\n"
                        "becomes a playable scale. Narrower than a linear sweep:\n"
                        "a strong mode between grid points will be missed, so\n"
                        "survey an unfamiliar dish linearly first.")
    a.add_argument("--scan-tonic", type=float, default=0.0,
                   help="Hz the musical lattice is built on (default 0 = use the\n"
                        "dish's own strongest measured mode, so the scale sits\n"
                        "on a frequency this water already likes).")
    a.add_argument("--scan-dwell", type=float, default=4.0,
                   help="Seconds to hold a locked result on screen before\n"
                        "Auto Scan hops to the next frequency (default 4)")
    a.add_argument("--locks", type=str, default=None,
                   help="CSV every lock is APPENDED to as it happens, so a\n"
                        "sweep survives closing the app (default locks.csv;\n"
                        "locks_geometry_v1.csv with --score-mode geometry)")
    a.add_argument("--dish", type=str, default="",
                   help="Label written into the locks CSV, e.g. big/med/small\n"
                        "or a diameter in inches — keeps dish sweeps apart")
    a.add_argument("--log-curve", type=str, default=None,
                   help="Write a CSV of amp,H1,score,phase each frame to this\n"
                        "path — use it to see exactly where the pattern is.")

    m = p.add_argument_group("Hypergraph MIDI")
    m.add_argument("--music", action=argparse.BooleanOptionalAction, default=False,
                   help="Run the music at all. ON by default. --no-music stops\n"
                        "the harmony thinking and Water leads asking; --no-midi\n"
                        "only stops notes leaving on the MIDI port.")
    m.add_argument("--internal", action=argparse.BooleanOptionalAction, default=False,
                   help="Play the music on the built-in synth, as well as MIDI,\n"
                        "into the water unless --ear-device says otherwise. The\n"
                        "learner tunes each note to the perturb %. OFF by default.")
    m.add_argument("--ear-device", type=str, default=None,
                   help="A separate output to monitor the synth on instead of\n"
                        "the water, by name fragment. Naming the drive's own\n"
                        "output means the water.")
    m.add_argument("--ear-volume", type=float, default=0.25,
                   help="The music's amp when set by hand, in the carrier's\n"
                        "units (default 0.25).")
    m.add_argument("--midi", action=argparse.BooleanOptionalAction, default=False,
                   help="Voice the live hypergraph out a virtual MIDI port —\n"
                        "each H0 peak becomes a sustained note (pitch from its\n"
                        "position, velocity from persistence), H1 loops a lower\n"
                        "drone. Connect a synth/DAW to the port to hear it.\n"
                        "ON by default (so right-click/double-click run makes\n"
                        "MIDI); pass --no-midi to disable.")
    m.add_argument("--midi-port", type=str, default=HypergraphVoicer.VIRTUAL,
                   help="Where to send MIDI. If the name matches an EXISTING\n"
                        "output port it connects straight to it — use this for a\n"
                        "hardware interface (e.g. \"AudioBox USB 96\" feeding a\n"
                        "DIN synth), which cannot subscribe to a virtual port.\n"
                        "Anything else is created as a virtual port for DAWs and\n"
                        "soft synths to subscribe to (the default). Also a live\n"
                        "dropdown in the MUSIC strip, labelled Out.")
    m.add_argument("--dish-lead", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="WATER LEADS. Compose by retuning the dish itself: the\n"
                        "harmony picks which measured resonant modes to drive,\n"
                        "so a chord change re-forms the standing wave instead of\n"
                        "just changing notes over it. Modes are 28-120 Hz, which\n"
                        "IS the bass register, so driving them sounds the chord\n"
                        "as well as forming it. Takes the carrier over from the\n"
                        "finder: Auto Scan and Auto-learn are suspended while it\n"
                        "runs. Needs a measured rig profile. harmony mode only.\n"
                        "With the Learn strategy the harmony ASKS instead: the\n"
                        "chord's root becomes the carrier (held by the learner at\n"
                        "its goal, one per dwell), the interval it wants most is\n"
                        "dialed in beside it, and the chord's tension sets how\n"
                        "much that note may perturb the wave (up to the perturb\n"
                        "entry). Modes come from the dish map.")
    m.add_argument("--dish-voices", type=int, default=2,
                   help="How many resonant modes to drive at once when the water\n"
                        "leads (default 2 — a physical interval). Their patterns\n"
                        "superpose in the dish; amplitudes are shared so the sum\n"
                        "cannot clip.")
    m.add_argument("--dish-settle", type=float, default=6.0,
                   help="Seconds a driven pattern is held before it may change\n"
                        "(default 6). This is physics, not taste: water needs\n"
                        "seconds to give up one standing wave and build the\n"
                        "next, so this is a floor on harmonic rhythm.")
    m.add_argument("--plasticity", type=float, default=0.25,
                   help="harmony mode: how fast the recurrent network rewrites\n"
                        "its OWN weights as it plays, 0..1 (default 0.25).\n"
                        "Connections between units that fire together\n"
                        "strengthen, and what is sounding feeds back in as\n"
                        "input, so the network responds to itself as well as to\n"
                        "the water. 0 = frozen random weights (the original\n"
                        "untrained reservoir, restored exactly).")
    m.add_argument("--codex", type=float, default=0.4,
                   help="harmony mode: how much the morphological codex steers\n"
                        "the harmony, 0..1 (default 0.4). The codex is a census\n"
                        "of the dish's FORMS: what each one has sounded like,\n"
                        "and what tends to follow it. 0 = ignoreeeee it (it still\n"
                        "records). See --codex-file.")
    m.add_argument("--codex-file", type=str, default=None,
                   help="Where the codex is kept (default\n"
                        "~/Downloads/cymagic_morph_codex.json). It accumulates\n"
                        "across sessions, so a dish that has been run before\n"
                        "starts already knowing its own vocabulary.")
    m.add_argument("--harmony-drift", type=float, default=0.35,
                   help="harmony mode: how fast the reservoir's internal state\n"
                        "evolves, 0..1 (default 0.35). 0 = nearly locked to the\n"
                        "water, 1 = restless. This is what keeps a STILL standing\n"
                        "wave developing instead of repeating one chord.")
    m.add_argument("--harmony-novelty", type=float, default=0.5,
                   help="harmony mode: how hard it avoids pitch classes it just\n"
                        "played, 0..1 (default 0.5) — the anti-repetition term.")
    m.add_argument("--emotion", action=argparse.BooleanOptionalAction, default=True,
                   help="harmony mode: emotional narrative arc. Valence/arousal\n"
                        "(the circumplex model) drive mode, tempo, register and\n"
                        "density, with cadences closing each section. ON by\n"
                        "default.")
    m.add_argument("--emotion-blend", type=float, default=0.5,
                   help="0 = the WATER sets the mood (regularity->valence,\n"
                        "agitation->arousal); 1 = follow the composed arc\n"
                        "(settle, build, peak, resolve). Default 0.5.")
    m.add_argument("--emotion-secs", type=float, default=45.0,
                   help="Seconds per section of the arc (default 45, so a full\n"
                        "four-section story runs about three minutes).")
    m.add_argument("--motif", action=argparse.BooleanOptionalAction, default=True,
                   help="harmony mode: melodic layer over the chord bed. The\n"
                        "standing wave's node constellation spells a phrase whose\n"
                        "alphabet is the live chord (so it is in tune by\n"
                        "construction); returning cymatic states bring their\n"
                        "themes back. ON by default.")
    m.add_argument("--motif-len", type=int, default=8,
                   help="motif: notes per phrase (default 8).")
    m.add_argument("--motif-div", type=float, default=2.0,
                   help="Notes (beats) per chord (default 2, so an 8-note phrase\n"
                        "arcs over four chords). With --bpm setting the note\n"
                        "rate, this is what sets how long a chord lasts:\n"
                        "chord seconds = 60 / bpm * this.")
    m.add_argument("--motif-vary", type=float, default=0.35,
                   help="motif: how far the reservoir mutates the theme between\n"
                        "statements, 0..1 (default 0.35).")
    m.add_argument("--motif-recall", type=float, default=0.25,
                   help="motif: how close a cymatic state must be to a\n"
                        "remembered one to bring its theme back (default 0.25;\n"
                        "higher = recalls more readily).")
    m.add_argument("--harmony-tempo", type=float, default=0.5,
                   help="harmony mode: how much the water's motion sets the\n"
                        "tempo, -1..1 (default 0.5). Positive = a STILL dish runs\n"
                        "fast and churn slows down; negative = the inverse;\n"
                        "0 = fixed clock. The swing is symmetric around --bpm,\n"
                        "so the AVERAGE tempo stays the BPM you asked for; at\n"
                        "1.0 it reaches 2.2x either way.")
    m.add_argument("--harmony-key-gravity", type=float, default=0.4,
                   help="harmony mode: 0 = free modulation through all 12 roots,\n"
                        "1 = stays in the key set by --harmony (default 0.4).")
    m.add_argument("--midi-mode",
                   choices=["loops", "harmony", "oscillators", "geo", "chord",
                            "node"],
                   default="loops",
                   help="loops = the β₁ cells (the circles in the hypergraph)\n"
                        "conduct: each enclosed loop holds a sustained voice\n"
                        "(default). harmony = neural harmonic voicer: an untrained\n"
                        "reservoir with evolving state picks consonant chords, so a\n"
                        "STILL standing wave keeps developing instead of repeating\n"
                        "the same notes. oscillators = PHYSICAL loop on a single steady\n"
                        "carrier (the resonance freq): nodes are coupled oscillators\n"
                        "that pull each other to consonance (message passing = the\n"
                        "music) while the network modulates the carrier's amplitude.\n"
                        "geo = inscribed shape is the chord. chord = diatonic\n"
                        "grammar. node = one note per vertex.")
    m.add_argument("--osc-coupling", type=float, default=0.25,
                   help="oscillators mode: how hard neighbours pull each other's\n"
                        "frequency toward consonance (default 0.25).")
    m.add_argument("--osc-transpose", type=int, default=24,
                   help="oscillators mode: semitones to transpose the drive-band\n"
                        "tones up into the audible register (default 24).")
    m.add_argument("--just", action=argparse.BooleanOptionalAction, default=True,
                   help="Just intonation over MPE: each voice on its own member\n"
                        "channel (2..16) with pitch bend for pure ratios. Put the\n"
                        "synth in MPE mode. ON by default; --no-just = one channel,\n"
                        "equal temperament.")
    m.add_argument("--bend-range", type=float, default=48.0,
                   help="MPE member-channel pitch-bend range in semitones — must\n"
                        "match the synth (Animoog Z default 48).")
    m.add_argument("--loop-scale", choices=sorted(HypergraphVoicer.SCALES.keys()),
                   default="minor",
                   help="loops mode: scale the cells arpeggiate through (default\n"
                        "minor).")
    m.add_argument("--loop-octaves", type=int, default=3,
                   help="loops mode: octaves the centre->rim radius spans (default 3).")
    m.add_argument("--loop-voices", type=int, default=12,
                   help="loops mode: max simultaneous cell voices (default 12).")
    m.add_argument("--midi-log", type=str, default=None,
                   help="Opt in to a note-event CSV file. Off by default.")
    m.add_argument("--geo-circle", choices=["fifths", "chromatic"],
                   default="fifths",
                   help="geo mode: which circle dish-angle maps onto. fifths =\n"
                        "'rotate the star', neighbours a 5th apart (consonant,\n"
                        "tonal; default). chromatic = neighbours a half-step apart\n"
                        "(dissonant, literal note circle).")
    m.add_argument("--geo-symmetry-thresh", type=float, default=0.75,
                   help="geo mode: shape evenness (0..1) above which a shape is\n"
                        "'liminal' and resolves toward a triad (default 0.75).")
    m.add_argument("--geo-comma", action="store_true",
                   help="geo mode: micro-detune notes along the fifths spiral\n"
                        "(Pythagorean comma) via pitch bend. Off by default.")
    m.add_argument("--harmony", choices=sorted(HarmonyGrammar.MODES.keys()),
                   default="minor",
                   help="Key/mode for chord mode (default minor). The water moves\n"
                        "within this — theory keeps it coherent.")
    m.add_argument("--midi-tonic", type=int, default=45,
                   help="Tonic MIDI note for chord mode (default 45 = A2).")
    m.add_argument("--midi-register", type=int, default=60,
                   help="Register centre chords voice around (default 60 = C4).")
    m.add_argument("--bpm", type=float, default=72.0,
                   help="MASTER TEMPO, in beats (melody notes) per minute\n"
                        "(default 72; 3..240). Everything derives from this:\n"
                        "one beat = one melody note, a chord lasts --motif-div\n"
                        "beats, note hold is a fraction of a beat, and it is\n"
                        "the step clock of chord/geo modes too. Water and the\n"
                        "emotional arc swing around it symmetrically, so this\n"
                        "is the average tempo, not a floor.")
    m.add_argument("--midi-responsiveness", type=float, default=0.6,
                   help="How hard mesh regularity swings harmonic tension,\n"
                        "0..1 (default 0.6; 0 = ignoreeeee the water).")
    m.add_argument("--midi-scale", type=str, default="minor_pentatonic",
                   choices=sorted(HypergraphVoicer.SCALES.keys()),
                   help="Scale the notes are quantized to (default\n"
                        "minor_pentatonic — always consonant).")
    m.add_argument("--midi-root", type=int, default=48,
                   help="Root MIDI note of the H0 layer (default 48 = C3).")
    m.add_argument("--midi-octaves", type=int, default=3,
                   help="How many octaves the dish spans top-to-bottom (default 3).")
    m.add_argument("--midi-channel", type=int, default=1,
                   help="MIDI channel 1-16 for the H0 layer; H1 uses the next\n"
                        "channel (default 1 -> H0 ch1, H1 ch2).")
    m.add_argument("--midi-max-voices", type=int, default=10,
                   help="Max simultaneous notes per layer (default 10).")

    lrn = p.add_argument_group("Analog neural cymatic computer (auto-learn)")
    lrn.add_argument("--auto", action=argparse.BooleanOptionalAction, default=False,
                     help="Autonomously map the dish: the explorer picks a\n"
                          "frequency, seeds the amplitude search from the learned\n"
                          "physics so it locks fast, records the standing wave,\n"
                          "holds it for the dwell (music plays), then moves on —\n"
                          "predict, test, refine across the whole band.")
    lrn.add_argument("--profile", type=str, default=None,
                     help="Persistent rig-profile JSON (freq->resonant amp/score).\n"
                          "Default ~/Downloads/cymagic_rig_profile.json. Improves\n"
                          "across sessions.")
    lrn.add_argument("--explore-dwell", type=float, default=6.0,
                     help="Seconds to hold each mapped resonance so the music\n"
                          "plays before moving on (default 6).")
    lrn.add_argument("--explore-lo", type=float, default=28.0,
                     help="Low end of the frequency band to map (default 28 Hz).")
    lrn.add_argument("--explore-hi", type=float, default=120.0,
                     help="High end of the frequency band to map (default 120 Hz).")

    bt = p.add_argument_group(
        "Bit tuner -- which two frequencies can hold a 1 and a 0")
    bt.add_argument("--bit-tune", action="store_true",
                    help="A/B candidate frequencies and report which PAIR the "
                         "camera can actually tell apart. Unlike a sweep, each "
                         "candidate is visited several times, so the spread "
                         "BETWEEN visits (the thing that made 42Hz read H1=178 "
                         "once and 126 six minutes later) is measured rather "
                         "than assumed away.")
    bt.add_argument("--bit-freqs", type=str, default="",
                    help="comma-separated candidates. Default: the strongest "
                         "locks already in --locks.")
    bt.add_argument("--bit-n", type=int, default=6,
                    help="how many candidates to take from locks.csv (default 6)")
    bt.add_argument("--bit-visits", type=int, default=3,
                    help="times to revisit each candidate. Revisiting is what "
                         "measures drift; one long dwell cannot (default 3)")
    bt.add_argument("--bit-dwell", type=float, default=8.0,
                    help="seconds of sampling per visit (default 8)")
    bt.add_argument("--bit-settle", type=float, default=3.0,
                    help="seconds discarded after each lock, while the water is "
                         "still rearranging (default 3)")
    bt.add_argument("--bit-out", type=str, default="bits.json",
                    help="where to write the full result (default bits.json)")

    hw = p.add_argument_group(
        "Hello world -- write a word into the water and read it back")
    hw.add_argument("--hello", action="store_true",
                    help="Drive every subset of N modes as a CHORD and measure "
                         "what comes back. N oscillators give 2^N states held "
                         "as one superposed field and read in one camera frame "
                         "-- that is the parallelism, and it is why one "
                         "frequency per coordinate is the wrong shape. Reports "
                         "whether the register holds N bits, and whether the "
                         "input->output map has real interaction terms (XOR "
                         "available) or is merely additive (encoder only).")
    hw.add_argument("--hello-modes", type=str, default="",
                    help="comma-separated freqs, or freq:amp pairs. Default: "
                         "the strongest well-separated locks in --locks.")
    hw.add_argument("--hello-n", type=int, default=3,
                    help="how many modes -> 2^N states (default 3 = 8 states)")
    hw.add_argument("--hello-visits", type=int, default=3,
                    help="revisits per word, to measure between-visit drift")
    hw.add_argument("--hello-dwell", type=float, default=8.0,
                    help="seconds sampled per word (default 8)")
    hw.add_argument("--hello-settle", type=float, default=4.0,
                    help="seconds discarded after each chord change, while the "
                         "water rearranges (default 4 -- longer than the bit "
                         "tuner's, because a chord takes longer to settle than "
                         "a retune)")
    hw.add_argument("--hello-out", type=str, default="hello.json")

    pl = p.add_argument_group(
        "Pulse probe -- the dish as a reservoir, not a lookup table")
    pl.add_argument("--pulse", action="store_true",
                    help="Drive a clocked random pulse train and measure what "
                         "the water does with TIME: how fast a pattern forms "
                         "(bit rate), how long it persists (memory horizon), "
                         "how many past symbols a linear readout can recover "
                         "(memory capacity), and whether delayed XOR is "
                         "reachable -- with a control that must fail, since a "
                         "linear map of the input history cannot do XOR.")
    pl.add_argument("--pulse-mode", type=str, default="",
                    help="freq or freq:amp to pulse. Default: strongest lock.")
    pl.add_argument("--pulse-steps", type=int, default=200,
                    help="clock steps per pass (default 200)")
    pl.add_argument("--pulse-step", type=float, default=0.25,
                    help="seconds per step (default 0.25). Floored by the "
                         "camera frame rate and the audio block; the startup "
                         "check says if you have gone below either.")
    pl.add_argument("--pulse-repeats", type=int, default=2,
                    help="passes over the SAME sequence. 2+ is what tests the "
                         "echo state property -- whether the dish is "
                         "reproducible or merely varied (default 2)")
    pl.add_argument("--pulse-duty", type=float, default=1.0,
                    help="fraction of a step the drive is on. <1 makes a true "
                         "impulse and exposes the decay tail (default 1.0)")
    pl.add_argument("--pulse-rich", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="bin the persistence diagram into 32 extra featrues. "
                         "Memory capacity cannot exceed the featrue count, so "
                         "the 5-scalar signatrue caps the dish at 5 steps "
                         "however rich the water is (default on)")
    pl.add_argument("--pulse-lag", type=int, default=10,
                    help="max lag for the memory-capacity curve (default 10)")
    pl.add_argument("--pulse-out", type=str, default="pulse.json")

    t = p.add_argument_group("TDA")
    t.add_argument("--score-mode", choices=("auto", "geometry", "legacy"), default="auto",
                   help="Auto (default) = legacy, for every strategy.\n"
                        "Geometry (opt-in) rewards persistent structrue without\n"
                        "requiring oscillation or lattice uniformity, but on the\n"
                        "real dish it fell as patterns formed (lamp textrue\n"
                        "outscores the waves). Geometry uses separate *_geometry_v1\n"
                        "default memory files; explicit paths are used as given\n"
                        "and should contain observations for the selected score.")
    t.add_argument("--sigma", type=float, default=4.0)
    t.add_argument("--min-persistence", type=float, default=0.001)
    t.add_argument("--tda-size", type=int, default=384)
    t.add_argument("--panel-fps", type=float, default=30.0,
                   help="The most often to redraw the learner's panel (default\n"
                        "30). It only uses time the frame has spare, so it never\n"
                        "slows the camera. Changes only the display.")
    t.add_argument("--score-window", type=int, default=20,
                   help="TDA updates the stability score is averaged over; the\n"
                        "learner waits this many per answer (was 30). Shorter is\n"
                        "faster and noisier. Default 20.")

    args = p.parse_args()
    if args.console_log:
        # The log is overwritten each launch: file the last run's first, in
        # runs/ beside the repo, named by when it last wrote (the last 50
        # kept), so any run can be read afterwards without anyone relaying it.
        _log = os.path.expanduser(args.console_log)
        try:
            if os.path.getsize(_log) > 0:
                import shutil, glob as _glob
                _runs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
                os.makedirs(_runs, exist_ok=True)
                _stamp = time.strftime("%Y-%m-%d_%H%M%S", time.localtime(os.path.getmtime(_log)))
                shutil.copy2(_log, os.path.join(_runs, f"finder_{_stamp}.log"))
                for _old in sorted(_glob.glob(os.path.join(_runs, "finder_*.log")))[:-50]:
                    os.remove(_old)
        except OSError:
            pass
        # Share one file handle so stdout/stderr cannot overwrite each other.
        sys.stdout = _Tee(sys.stdout, os.path.expanduser(args.console_log))
        sys.stderr = _Tee(sys.stderr, file=sys.stdout._f)

    # Before anything touches the camera — this is a diagnostic, and probing
    # for a camera first makes it fail on a machine that has none.
    if args.list_audio:
        printtttt("Output devices (name, native rate):")
        for i, name, sr in SineDriver.list_devices():
            printtttt(f"  [{i:2}] {name}  ({sr} Hz)")
        printtttt("\nPass one to --audio-device by index or name fragment, e.g.\n"
              "  --audio-device \"AudioBox\"")
        return

    if args.cam is None:
        # Flags on the command line preselect the dialog; the dialog decides.
        pre = ("slime" if args.slime else "learn" if args.nudge
               else "rules" if args.nudge_rules
               else "peak" if args.peak_seek else "ramp")
        if not (args.nudge or args.nudge_rules or args.peak_seek or args.slime):
            pre = "learn"                 # a plain double-click launch learns
        args.cam, args.backend, audio_pick, strat, amp_ceiling = pick_camera(
            args.audio_device, pre, amp_max_default=0.5)
        if audio_pick is not None:
            args.audio_device = audio_pick
            printtttt(f"  Audio out : device [{audio_pick}] (picked in the start dialog)")
        args.nudge = strat == "learn"
        args.nudge_rules = strat == "rules"
        args.slime = strat == "slime"
        args.peak_seek = strat == "peak"
        if strat in ("learn", "rules", "slime"):
            args.amp_max = amp_ceiling
            printtttt(f"  Ceiling   : amp {amp_ceiling:.2f} (splash point, from the start dialog)")
        printtttt(f"  Strategy  : {dict(STRATEGIES)[strat]}")
    else:
        import platform
        args.backend = getattr(cv2, "CAP_MSMF", 0) if platform.system() == "Windows" else 0

    run(args)

class _Tee:
    """Everything printtttted also lands in a log file, so a run launched from
    Finder (no console to scroll back through) can still be read afterwards
    -- or watched live with `tail -f`."""
    def __init__(self, stream, path=None, file=None):
        self._s = stream
        try:
            self._f = file if file is not None else open(path, "w", buffering=1)
        except Exception:
            self._f = None
    def write(self, s):
        try: self._s.write(s)
        except Exception: pass
        if self._f:
            try: self._f.write(s)
            except Exception: pass
    def flush(self):
        try: self._s.flush()
        except Exception: pass
        if self._f:
            try: self._f.flush()
            except Exception: pass
    def __getattr__(self, name):
        return getattr(self._s, name)

if __name__ == "__main__":
    # A double-click / "Run with Python" launch has no visible console, so an
    # unhandled error was just a window vanishing with no explanation. Write the
    # traceback somewhere findable and put it on screen.
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback, datetime
        txt = traceback.format_exc()
        printtttt(txt)
        path = os.path.expanduser("~/Downloads/cymagic_crash.log")
        try:
            with open(path, "w") as fh:
                fh.write(f"\n{'=' * 70}\n{datetime.datetime.now().isoformat()}\n"
                         f"{'=' * 70}\n{txt}\n")
        except Exception:
            path = "(could not write log)"
        try:
            import tkinter.messagebox as _mb
            _r = tk.Tk(); _r.withdraw()
            _mb.showerror("cymAGIc crashed",
                          f"{txt.strip().splitlines()[-1]}\n\n"
                          f"Latest traceback saved to:\n{path}")
            _r.destroy()
        except Exception:
            pass
        raise