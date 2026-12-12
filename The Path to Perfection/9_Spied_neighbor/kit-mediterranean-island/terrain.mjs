// Mediterranean Island Village — procedural Cycladic hillside and harbour terrain.
//
// The brief names this ground outright: "the island hillside, terraces stepping
// down one 3 m storey at a time to a level harbour shelf at quay height, a rocky
// headland on one side and the sea shelf handing off to the Coast and Boardwalk
// and Coral Reef kits at the same module, stepped to the 4 m grid so every house
// sits on a level terrace with no lip."
//
// So the landforms are the ones a Cycladic harbour village is built on, read
// from the water looking up:
//
//   - the HARBOUR SHELF, a dead-level strip at exactly 1.2 m — the quay, mole and
//     slipway height this kit shares with Coast and Boardwalk and Pirate Cove —
//     running round the head of a bay, with a quay face dropping into a dredged
//     basin deep enough for a caique;
//   - the HILLSIDE climbing behind it, steeper than the shared field on its own,
//     so the white cubes have something to stack up;
//   - the TERRACES, 3 m storeys snapped per 4 m grid cell rather than along a
//     contour, so every cell of the kit's module is one dead-level tread and a
//     cube house, a lane tile or a taverna terrace sits flush on it, with a
//     rubble retaining face at every riser;
//   - the WINDMILL RIDGE along the top, a crest with a fall behind it so the
//     mills stand against the sky rather than against more hill;
//   - and a rocky HEADLAND, a cliffed limestone arm running out into the sea on
//     one side of the bay.
//
// Everything is keyed to `b`, the shared world field itself, because its
// contours ARE the coastline: anything banded on b runs parallel to the water by
// construction and carries on into the block next door.
//
// Everything below the core block is shared with every other kit's terrain and
// must not be edited here: it is vendored by tools/terrain-sync.mjs and its
// sha256 is checked by bin/terrain-check.mjs.
import * as THREE from 'three';

/* === TERRAIN CORE v1 === (canonical copy; tools/terrain-sync.mjs vendors this
 * block verbatim into every kit's terrain module, and bin/terrain-check.mjs
 * refuses a build where any copy has drifted.)
 *
 * WHY A SHARED CORE AT ALL.
 *
 * A terrain generator per kit is easy. Terrain generators that JOIN are not,
 * and the joining cannot be bolted on later: it is a property of how every
 * generator computes its heights, so it has to be true of the first one.
 *
 * The contract is three fixed numbers and one rule.
 *
 *   CHUNK = 64 m.  One chunk is one square of world. 64 divides evenly by every
 *     kit module in the catalogue (4 m for NYC / Space Base / Retro Cars /
 *     Little Tokyo / Steampunk Farm / Coral Reef, 2 m for Medieval, 1 m for the
 *     farm kits), so a grid kit's floor tiles land exactly on chunk edges
 *     instead of half a tile over the seam. It is also about one kit diorama
 *     wide, which is what COMPOSE.md already asks for.
 *
 *   SKIRT = 4 m.  The band inside each edge where a kit's own character has to
 *     fade out. At the boundary itself the kit contributes exactly nothing.
 *
 *   res in {1, 2, 4} m.  Vertex pitch. Two chunks may only be joined at equal
 *     res: differing pitch means differing vertex counts along the seam, and no
 *     height rule can close that gap. The check tool tests every res and the
 *     assembler refuses a mismatch rather than emitting a crack.
 *
 * THE RULE: every generator's height is `baseHeight(worldX, worldZ, seed)` plus
 * its own displacement multiplied by a weight that is 0 on the boundary. So two
 * chunks from two different kits, placed side by side, agree vertex for vertex
 * along the seam, because both are evaluating the SAME pure function at the
 * same world coordinates. There is no registry, no neighbour handshake and no
 * runtime negotiation: joinability is a consequence of arithmetic.
 *
 * A consequence worth knowing: baseHeight already says where ocean is and where
 * land is, so a reef chunk is only placeable where the base is below zero. The
 * shared field sorts underwater kits from land kits instead of needing a rule.
 *
 * NO THREE.JS IN HERE. The core is pure arithmetic over plain arrays, so it can
 * be imported and diffed by a node test with no renderer, and so the kit module
 * above it owns every three.js decision. It also uses only +, -, *, /, floor
 * and sqrt: no sin, cos or pow, whose last bits are implementation-defined and
 * would let node and the browser disagree about a seam.
 */

export const TERRAIN_CORE_VERSION = 1;
export const CHUNK = 64;         // metres, square
export const SKIRT = 4;          // metres, taper band at each edge
/* Vertex pitches, finest first. 0.5 m exists for a SMALL block: a 64 m chunk at
 * half-metre pitch is the same 32k triangles a 256 m block spends at 2 m, so the
 * detail a buyer can have is a budget they spend on either size or sharpness. */
export const RESOLUTIONS = [0.5, 1, 2, 4];

/* ------------------------------------------------------------------ math */

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const smooth = (t) => t * t * (3 - 2 * t);
const lerp = (a, b, t) => a + (b - a) * t;

/** Integer hash -> [0,1). Math.imul keeps this exact in 32-bit across engines. */
function hash2(ix, iz, seed) {
  let h = Math.imul(ix | 0, 374761393) ^ Math.imul(iz | 0, 668265263) ^ Math.imul(seed | 0, 1274126177);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/** Value noise, smoothstep-interpolated. Pure function of world position. */
function vnoise(x, z, seed) {
  const x0 = Math.floor(x), z0 = Math.floor(z);
  const fx = smooth(x - x0), fz = smooth(z - z0);
  const a = hash2(x0, z0, seed), b = hash2(x0 + 1, z0, seed);
  const c = hash2(x0, z0 + 1, seed), d = hash2(x0 + 1, z0 + 1, seed);
  return lerp(lerp(a, b, fx), lerp(c, d, fx), fz);
}

/** Fractal sum of value noise, SPREAD to fill [0,1].
 *
 *  The spread is not cosmetic. A plain octave sum piles up around its own mean —
 *  measured here, 3 octaves put 90% of all values between 0.27 and 0.73 — so
 *  every threshold written against it means something far narrower than it
 *  looks, and a feature gated at "> 0.62" fires nearly everywhere instead of on
 *  the crests. That produced a first reef whose outcrops, cracks and channels
 *  all came out as one flat blanket 2 m above the seabed.
 *
 *  Summing octaves of independent noise shrinks the deviation by
 *  sqrt(sum of amp^2) / sum of amp, so dividing it back out gives the same
 *  spread at any octave count and lets callers treat 0.5 as the true middle. */
function fbm(x, z, seed, octaves = 3) {
  let sum = 0, amp = 1, norm = 0, sq = 0, f = 1;
  for (let i = 0; i < octaves; i++) {
    sum += vnoise(x * f, z * f, (seed | 0) + i * 7919) * amp;
    norm += amp;
    sq += amp * amp;
    amp *= 0.5;
    f *= 2;
  }
  const gain = 1.3 * norm / Math.sqrt(sq);   // 1.3 puts one octave's p05/p95 on 0.05/0.95
  return clamp((sum / norm - 0.5) * gain + 0.5, 0, 1);
}

/** Value noise WITH its analytic derivative: [n, dn/dx, dn/dz].
 *
 *  Needed by erode(). The smoothstep weights are polynomials, so their
 *  derivatives are exact and cheap — no finite differences, which would be both
 *  slower and only approximately right at the lattice lines. */
function vnoiseD(x, z, seed) {
  const x0 = Math.floor(x), z0 = Math.floor(z);
  const tx = x - x0, tz = z - z0;
  const ux = smooth(tx), uz = smooth(tz);
  const dux = 6 * tx * (1 - tx), duz = 6 * tz * (1 - tz);   // d/dt of 3t^2-2t^3
  const a = hash2(x0, z0, seed), b = hash2(x0 + 1, z0, seed);
  const c = hash2(x0, z0 + 1, seed), d = hash2(x0 + 1, z0 + 1, seed);
  const k1 = b - a, k2 = c - a, k3 = a - b - c + d;
  return [a + k1 * ux + k2 * uz + k3 * ux * uz,
          dux * (k1 + k3 * uz),
          duz * (k2 + k3 * ux)];
}

/** EROSION-SHAPED noise: fbm whose octaves are damped by the slope accumulated
 *  so far, so detail dies on steep faces and survives in the flats.
 *
 *  Real hydraulic erosion is a grid simulation, and a grid simulation cannot be
 *  a pure function of (x, z) — which every height in this core has to be, or
 *  heightAt() stops working at arbitrary points and the join contract loses the
 *  one property it rests on. This is the standard analytic stand-in: dividing
 *  each octave by 1 + |accumulated gradient|^2 carves smooth valleys and leaves
 *  sharp crests, which is what erosion looks like from a distance and is free.
 *
 *  The paper that prompted it (arXiv:2608.05248) lists erosion beside peaks,
 *  dunes and terraces as a geomorphic operator over noise, which is exactly the
 *  shape this takes. */
export function erode(x, z, seed, octaves = 5) {
  let sum = 0, amp = 1, norm = 0, f = 1, dx = 0, dz = 0;
  for (let i = 0; i < octaves; i++) {
    const [n, nx, nz] = vnoiseD(x * f, z * f, (seed | 0) + i * 6151);
    dx += nx * f;
    dz += nz * f;
    sum += (amp * n) / (1 + 0.7 * (dx * dx + dz * dz));
    norm += amp;
    amp *= 0.5;
    f *= 2;
  }
  /* SPREAD, for the same reason fbm is spread: the damping drags everything
   * down, so raw output sits around 0.33 with 90% of it between 0.15 and 0.54.
   * A caller writing "> 0.6 is a ridge" against that would be describing the top
   * 2% of the terrain rather than its crests. Measured across 3 to 6 octaves the
   * centre moves 0.357 to 0.324 and the gain 2.11 to 2.35, so one pair of
   * constants is honest across the useful range. */
  return clamp((sum / norm - 0.335) * 2.25 + 0.5, 0, 1);
}

/** Ridged noise: the |1 - 2n| fold that turns smooth hills into crests and
 *  gullies. Kits use it for rock formations and channel walls. */
function ridge(x, z, seed, octaves = 3) {
  const n = fbm(x, z, seed, octaves);
  const r = 1 - Math.abs(1 - 2 * n);
  return r * r;
}

/* ------------------------------------------------------- the shared field */

/** THE contract. Elevation of the world at (x, z) in metres, relative to sea
 *  level at y = 0. Every kit's terrain equals this exactly on its boundary.
 *
 *  Two scales only, deliberately: continent-scale masses that decide land from
 *  ocean, plus broad relief so a seam is never a dead-flat line. Everything
 *  finer is the kit's job, and the kit's job stops at the skirt.
 *
 *  Amplitudes are chosen so a chunk-sized window spans a workable 8-14 m of
 *  relief: enough that a seam is never a dead-flat line, little enough that a
 *  kit's own features are still the thing you look at. */
export function baseHeight(x, z, seed = 1) {
  const continent = fbm(x / 380, z / 380, seed, 4);
  const relief = fbm(x / 88, z / 88, (seed | 0) + 7717, 3);
  return (continent - 0.5) * 46 + (relief - 0.5) * 7;
}

/* ============================================================== RIVERS ==
 *
 * A river is a PROGRAM, not a blue stripe.
 *
 * The first stream here was a noise contour: wherever a warped fbm crossed 0.5,
 * cut a groove and paint it blue. That has two defects you cannot patch. It runs
 * uphill as happily as down, because a contour of noise knows nothing about
 * elevation; and its "water" was a colour on the sloping faceted bed, so it read
 * as a jagged blue sawtooth catching the light at a different angle on every
 * facet.
 *
 * This traces an actual watercourse. Sources sit on a coarse world lattice,
 * every one of them somewhere the shared field is above sea level, and each is
 * walked DOWNHILL along the gradient of baseHeight with a meander term added,
 * until it reaches the sea or runs out of steps. What comes back is a polyline
 * with an elevation that decreases monotonically, which gives three things a
 * contour cannot:
 *
 *   - the channel always descends, so the water in it is going somewhere;
 *   - it WIDENS and DEEPENS downstream, because a river gathers;
 *   - the water surface is the traced elevation, so it is level across the
 *     channel and falling along it, which is what water looks like.
 *
 * It is a pure function of the world seed, and the lattice is in WORLD
 * coordinates, so two neighbouring blocks trace the same river and it crosses
 * the seam instead of stopping at it.
 */

const RIVER_CELL = 380;      // metres between potential sources
const RIVER_STEP = 7;        // metres per traced step
const RIVER_MAX = 260;       // steps before a course gives up
const _riverCache = new Map();

/** Gradient of the shared field, by central difference. */
function baseGrad(x, z, seed, e = 6) {
  return [(baseHeight(x + e, z, seed) - baseHeight(x - e, z, seed)) / (2 * e),
          (baseHeight(x, z + e, seed) - baseHeight(x, z - e, seed)) / (2 * e)];
}

/** Every river course whose lattice cell touches the given world rectangle. */
function riverCourses(seed, x0, z0, x1, z1) {
  const c0 = Math.floor(x0 / RIVER_CELL) - 2, c1 = Math.floor(x1 / RIVER_CELL) + 2;
  const d0 = Math.floor(z0 / RIVER_CELL) - 2, d1 = Math.floor(z1 / RIVER_CELL) + 2;
  const out = [];
  for (let d = d0; d <= d1; d++) {
    for (let c = c0; c <= c1; c++) {
      const key = `${seed}:${c}:${d}`;
      let course = _riverCache.get(key);
      if (course === undefined) {
        course = traceRiver(seed, c, d);
        _riverCache.set(key, course);
      }
      if (course) out.push(course);
    }
  }
  return out;
}

/** Walk one source downhill. Returns null when the cell has no river in it. */
function traceRiver(seed, c, d) {
  let x = (c + 0.15 + 0.7 * hash2(c, d, seed + 61)) * RIVER_CELL;
  let z = (d + 0.15 + 0.7 * hash2(c, d, seed + 62)) * RIVER_CELL;
  /* CLIMB TO A SOURCE FIRST. Dropped straight onto the lattice point, a course
   * starts wherever that point happens to sit — which is usually most of the way
   * down already, so it reaches the sea in thirty steps and the whole river is
   * 90 m long with a 6 m drop. Walking UP the gradient first finds the local
   * high ground that a real catchment drains from, and the course that follows
   * is long because it has the whole hillside to come down. */
  for (let i = 0; i < 60; i++) {
    const [gx, gz] = baseGrad(x, z, seed);
    const len = Math.sqrt(gx * gx + gz * gz);
    if (len < 0.004) break;                    // a summit, or flat: stop climbing
    x += (gx / len) * RIVER_STEP;
    z += (gz / len) * RIVER_STEP;
  }
  // A river starts in high ground. Below this the catchment is a coastal flat,
  // and tracing it produces a puddle that wanders the shoreline.
  if (baseHeight(x, z, seed) < 8) return null;
  const pts = [];
  let stalled = 0, bestY = Infinity;
  for (let i = 0; i < RIVER_MAX; i++) {
    const y = baseHeight(x, z, seed);
    pts.push([x, z, y]);
    if (y < -1.5) break;                       // reached the sea
    /* A course that stops descending is going round a basin, not flowing. Left
     * unguarded it spends its whole step budget circling: measured, one course
     * walked 1,820 m of steps inside a 44 m box. */
    if (y < bestY - 0.05) { bestY = y; stalled = 0; } else if (++stalled > 12) break;
    const [gx, gz] = baseGrad(x, z, seed);
    const len = Math.sqrt(gx * gx + gz * gz);
    /* No fall line, no river. Water does not flow across flat ground, it pools,
     * and a course that keeps walking anyway is steered entirely by its meander
     * term — which is a constant turn, so it goes round in a circle. Measured
     * with the meander at +-40 degrees: courses spending 28 steps inside a 9 m
     * box. Ending the course here is both cheaper and more truthful. */
    if (len < 0.004) break;
    const fx = -gx / len, fz = -gz / len;
    /* And the meander stays small enough that the fall line always wins. At
     * +-17 degrees the course is sinuous; past about 30 it starts to spiral on
     * any ground gentle enough to let it. */
    const m = (fbm(x / 90, z / 90, seed + 811, 2) - 0.5) * 0.6;
    /* A ROTATION of the fall line, so the course bends without ever turning back
     * uphill. Written in place as `dx += -dz*m; dz += dx*m` it is not a rotation
     * at all: the second line reads the dx the first line just changed, which
     * compounds the turn every step and spirals the river. */
    let dx = fx - fz * m, dz = fz + fx * m;
    const dl = Math.sqrt(dx * dx + dz * dz) || 1;
    x += (dx / dl) * RIVER_STEP;
    z += (dz / dl) * RIVER_STEP;
  }
  if (pts.length < 8) return null;
  /* Elevation is forced MONOTONIC. The traced ground can rise slightly through a
   * meander or a noise bump, and water that climbs even 20 cm ruins the whole
   * illusion, so the surface only ever falls. */
  let run = pts[0][2];
  for (const p of pts) { run = Math.min(run, p[2]); p[2] = run; }
  return pts;
}

/** Distance from a point to ONE segment of a course, plus how far down the
 *  course that is. Null when the point is out of reach of this segment. */
function segNear(pts, i, x, z, reach) {
  const [ax, az] = pts[i], [bx, bz] = pts[i + 1];
  const vx = bx - ax, vz = bz - az;
  const vv = vx * vx + vz * vz;
  let t = vv > 0 ? ((x - ax) * vx + (z - az) * vz) / vv : 0;
  t = clamp(t, 0, 1);
  const px = ax + vx * t, pz = az + vz * t;
  const dd = (x - px) * (x - px) + (z - pz) * (z - pz);
  if (dd > reach * reach) return null;
  return { d2: dd, i, t, px, pz, y: lerp(pts[i][2], pts[i + 1][2], t), frac: (i + t) / (pts.length - 1) };
}

/**
 * The river system over one block. Hand the result to buildChunk:
 *
 *   const river = makeRiver({ seed, x0, z0, x1, z1, width: 6, depth: 2.6 });
 *   features: [{ name: 'river', height: river.carve }]
 *   water: { levelAt: river.levelAt, color: [...] }
 *
 * `width` and `depth` are the values at the MOUTH; upstream is narrower and
 * shallower in proportion, because that is the one thing everybody notices when
 * it is missing.
 */
export function makeRiver(o = {}) {
  const seed = (o.seed ?? 1) | 0;
  const wMax = o.width ?? 6;
  const dMax = o.depth ?? 2.6;
  const bank = o.bank ?? 3.5;                   // metres of graded bank each side
  /* Reach is a HALF width plus the bank, not a full width plus the bank. Using
   * the full width made the wetted area about 30 m across for a 7 m river,
   * because everything lower than the water line within reach of the course
   * counts as wet. */
  const reach = wMax / 2 + bank + 1;
  /* Keep only the courses that actually reach this block, and only the biggest
   * couple of those. Every traced course within two lattice cells used to be
   * carved, which put thirteen of them through one 128 m block: the water came
   * out as a braided marsh rather than a river, because that is what thirteen
   * overlapping channels at slightly different levels look like. A landscape
   * gets one river and maybe a tributary. */
  const x0 = o.x0 ?? -1e4, z0 = o.z0 ?? -1e4, x1 = o.x1 ?? 1e4, z1 = o.z1 ?? 1e4;
  const near = riverCourses(seed, x0, z0, x1, z1).filter((pts) => {
    for (const [px, pz] of pts) {
      if (px > x0 - reach && px < x1 + reach && pz > z0 - reach && pz < z1 + reach) return true;
    }
    return false;
  });
  near.sort((a, b) => b.length - a.length);
  const courses = near.slice(0, o.maxCourses ?? 2);

  /* A SPATIAL INDEX over the segments, because the naive version is unusable:
   * every height sample would test every segment of every course, which at 16
   * courses of 260 points against a 128 m block at 1 m pitch is about 65 million
   * segment tests for one build. Bucketed by cell, a sample tests the handful of
   * segments that could possibly be within reach. */
  const CELL = 24;
  const grid = new Map();
  const put = (cx2, cz2, seg) => {
    const k = cx2 + ',' + cz2;
    const a = grid.get(k);
    if (a) a.push(seg); else grid.set(k, [seg]);
  };
  for (const pts of courses) {
    for (let i = 0; i + 1 < pts.length; i++) {
      const x0s = Math.min(pts[i][0], pts[i + 1][0]) - reach;
      const x1s = Math.max(pts[i][0], pts[i + 1][0]) + reach;
      const z0s = Math.min(pts[i][1], pts[i + 1][1]) - reach;
      const z1s = Math.max(pts[i][1], pts[i + 1][1]) + reach;
      for (let cz2 = Math.floor(z0s / CELL); cz2 <= Math.floor(z1s / CELL); cz2++) {
        for (let cx2 = Math.floor(x0s / CELL); cx2 <= Math.floor(x1s / CELL); cx2++) {
          put(cx2, cz2, [pts, i]);
        }
      }
    }
  }

  /** The nearest course at this point, or null. */
  function at(x, z) {
    const segs = grid.get(Math.floor(x / CELL) + ',' + Math.floor(z / CELL));
    if (!segs) return null;
    let best = null;
    for (const [pts, i] of segs) {
      const n = segNear(pts, i, x, z, reach);
      if (n && (!best || n.d2 < best.d2)) best = n;
    }
    return best;
  }

  /** Height displacement: the cut. Negative inside the channel, tapering up
   *  through the bank to nothing. */
  function carve(x, z) {
    const n = at(x, z);
    if (!n) return 0;
    // Downstream growth: a quarter of full at the source, full at the mouth.
    const grow = 0.25 + 0.75 * n.frac;
    const half = wMax * grow / 2;
    const dist = Math.sqrt(n.d2);
    if (dist > half + bank) return 0;
    const t = dist <= half ? 1 : 1 - (dist - half) / bank;
    return -smooth(clamp(t, 0, 1)) * dMax * grow;
  }

  /* The water line is measured on the COURSE, at the nearest point on it, which
   * is what makes the surface flat across the channel however lumpy the bed is.
   *
   * And it is measured from the surface the kit actually built, not from the
   * bare shared field. The channel is cut as a displacement on top of whatever
   * else the kit raised there, so a hillock lifts the bed with it; measuring the
   * water from the bare field then leaves the river running dry across every
   * rise. Measured: 6 wet quads in a whole 128 m block that should have had
   * about 600. `surfaceAt` is the kit's dry terrain height. */
  const surf = typeof o.surfaceAt === 'function' ? o.surfaceAt : null;
  function levelAt(x, z) {
    const n = at(x, z);
    if (!n) return -1e6;                        // never wet
    const grow = 0.25 + 0.75 * n.frac;
    const bed = surf ? surf(n.px, n.pz) : n.y;
    return bed - dMax * grow * 0.45;            // below the bank lip, above the bed
  }

  return { carve, levelAt, courses, count: courses.length };
}

/** 0 on the block boundary, 1 once you are SKIRT metres inside it. `w` is the
 *  block's width in metres: one chunk, or several when `span` is up. Only the
 *  OUTER edge of a block is a seam with anybody; the chunk lines inside it are
 *  not boundaries at all, because one continuous height function crosses them. */
function skirtWeight(lx, lz, w) {
  const d = Math.min(lx, lz, w - lx, w - lz);
  return smooth(clamp(d / SKIRT, 0, 1));
}

/** Island rim mask: 1 in the middle, 0 outside an irregular noise-warped
 *  outline. This is what makes the store presentation a floating island rather
 *  than a square of ground, and it is a KNOB (edges: 'island'), not a separate
 *  program: the same features, palette and pads run underneath either edge. */
function islandMask(lx, lz, seed, w) {
  // Sampled in a normalised 64 m space, so the silhouette keeps the same shape
  // at any block size instead of a 128 m island growing twice the wobble.
  const u = lx * CHUNK / w, v = lz * CHUNK / w;
  const dx = u - CHUNK / 2, dz = v - CHUNK / 2;
  const r = Math.sqrt(dx * dx + dz * dz) / (CHUNK / 2);
  const wob = fbm(u / 17, v / 17, (seed | 0) + 4241, 3);
  const rim = 0.48 + wob * 0.34;          // 0.48..0.82 of the half-width
  return clamp((rim - r) / 0.09, 0, 1);
}

/** 1 inside a pad rect, ramping to 0 `blend` metres outside it. */
function padWeight(wx, wz, p, blend) {
  const dx = Math.abs(wx - p.x) - p.w / 2;
  const dz = Math.abs(wz - p.z) - p.d / 2;
  const d = Math.max(dx, dz);
  if (d <= 0) return 1;
  if (d >= blend) return 0;
  return smooth(1 - d / blend);
}

/* ------------------------------------------------------------- the build */

/**
 * Build one chunk.
 *
 *   buildChunk({
 *     cx, cz,          // chunk coordinates in the world grid (integers)
 *     seed,            // world seed; chunks only join if they share it
 *     res,             // 1 | 2 | 4 metres per quad
 *     edges,           // 'tile' (joins) | 'island' (floats, store presentation)
 *     features,        // [{ name, height(x,z,ctx), paint(x,z,h,ny,ctx) }]
 *     bands,           // [{ upTo, color:[r,g,b] }] ascending, last is catch-all
 *     cliff,           // [r,g,b] used where the face is steeper than cliffAngle
 *     cliffAngle,      // degrees from horizontal
 *     pads,            // [{ x, z, w, d, y? }] flattened buildable areas
 *     padBlend,        // metres of ramp around each pad
 *     skirtDepth,      // island only: how far the sides fall before stopping
 *   })
 *
 * Returns plain arrays plus the query functions a composer needs. Nothing here
 * knows what a Mesh is.
 */
export function buildChunk(o = {}) {
  const cx = o.cx | 0, cz = o.cz | 0;
  const seed = (o.seed ?? 1) | 0;
  let res = o.res ?? 2;
  if (!RESOLUTIONS.includes(res)) {
    throw new Error(`terrain: res must be one of ${RESOLUTIONS.join(', ')}, got ${res}`);
  }
  const edges = o.edges === 'island' ? 'island' : 'tile';
  /* SPAN: how many chunks across this block is. The join contract is unchanged,
   * because a block's outer edge still falls on chunk lines and still equals
   * baseHeight() there — so a 1-chunk block and a 2-chunk block join each other
   * as happily as two singles. The chunk lines INSIDE a block are not seams at
   * all: one continuous height function crosses them, with no taper. */
  const span = clamp(Math.round(o.span ?? 1), 1, 4);
  const W = CHUNK * span;                      // block width in metres
  /* Size and detail MULTIPLY, so the two knobs together decide the triangle
   * count and either one alone looks harmless. A 256 m block at 1 m pitch is
   * 131,072 triangles, four times the store's ceiling. The block is capped at
   * 128 quads a side and the pitch coarsens to hold it, which is what a buyer
   * dragging the size slider expects anyway: more ground, not more detail. */
  const MAX_QUADS = 128;
  const features = o.features ?? [];
  const bands = (o.bands ?? [{ upTo: Infinity, color: [0.5, 0.5, 0.5] }]).slice()
    .sort((a, b) => a.upTo - b.upTo);
  const cliff = o.cliff ?? null;
  const cliffCos = Math.cos(((o.cliffAngle ?? 38) * Math.PI) / 180);
  const padBlend = o.padBlend ?? 3;
  const skirtDepth = o.skirtDepth ?? 3.5;

  /* Coarsen to the next pitch ON THE LADDER, never to an arbitrary number. The
   * first version divided W by the cap, which handed a 192 m block a pitch of
   * 1.5 m: not a value any other block can be built at, so nothing could join
   * it. Joins need both sides on the same rung. */
  while (W / res > MAX_QUADS) {
    const next = RESOLUTIONS.filter((r) => r > res).sort((a, b) => a - b)[0];
    if (!next) break;
    res = next;
  }

  const ox = cx * CHUNK, oz = cz * CHUNK;
  const ctx = { CHUNK, SKIRT, seed, cx, cz, ox, oz, res, hash2, vnoise, vnoiseD, fbm, ridge, erode, baseHeight, clamp, smooth, lerp };

  /* Pads are resolved once, here, because a pad whose height depended on where
   * you sampled it would not be flat. An explicit y wins; otherwise the pad
   * takes the untouched terrain height at its centre, snapped to 25 cm so a
   * building sits on a round number. */
  const pads = (o.pads ?? []).map((p) => {
    const pad = { x: p.x, z: p.z, w: p.w, d: p.d, y: p.y };
    if (edges === 'tile') {
      // A pad that reached the boundary would flatten the seam and break the
      // join for every neighbour. Refuse loudly rather than ship a bad edge.
      const lx = pad.x - ox, lz = pad.z - oz;
      const near = Math.min(lx - pad.w / 2, lz - pad.d / 2, W - (lx + pad.w / 2), W - (lz + pad.d / 2));
      if (near - padBlend < SKIRT) {
        throw new Error(`terrain: pad at (${p.x}, ${p.z}) reaches inside the ${SKIRT}m skirt; move it or shrink it`);
      }
    }
    return pad;
  });

  /** Height with features but WITHOUT pads: what a pad's own level is read from.
   *
   *  `shape` runs after the features and sees the ACCUMULATED height, which is
   *  what terracing needs: snapping relief to a kit's step height is a statement
   *  about the total, not a displacement you can add. It is blended by the same
   *  skirt weight, so it cannot disturb the seam either. */
  /* FLATTEN clears a LEVEL AREA IN THE MIDDLE, for a town to stand on.
   *
   * Not a global level. Levelling the whole block gives you a plain, and a plain
   * is not what a scene needs: what it needs is somewhere buildable with real
   * landscape around it, so the village sits in a valley floor or on a shelf
   * rather than on a table (owner, 2026-08-11).
   *
   * The knob is the SIZE of that clearing, as a fraction of the block's
   * half-width, with a soft rim so the ground rises out of it instead of
   * stepping. It reaches the shared field's own slope, not just the kit's
   * features: that slope runs 8 to 14 m across a block and is most of what makes
   * ground unbuildable, so a clearing that skipped it would still be a hillside.
   *
   * THE EDGES ARE NEVER TOUCHED, twice over. The clearing plus its rim is capped
   * so it cannot reach within SKIRT of the boundary, and the pull is multiplied
   * by the skirt weight anyway, which is zero there. A block with a town levelled
   * into it still meets its neighbours on the shared field exactly, which
   * bin/terrain-check.mjs keeps proving at delta 0.
   */
  const erosion = clamp(o.erosion ?? 0, 0, 1);
  const erosionDepth = o.erosionDepth ?? 3.2;      // metres at full strength
  const erosionScale = o.erosionScale ?? 34;       // metres per cycle of the coarsest octave
  const flatten = clamp(o.flatten ?? 0, 0, 1);
  const FEATHER = 0.22;                       // rim width, in the same fraction units
  // Cap so the clearing plus its rim stays clear of the skirt band.
  const flatMax = Math.max(0, (W / 2 - SKIRT - 2) / (W / 2)) - FEATHER;
  const flatR = Math.min(flatten * 0.95, flatMax);
  const fcx = ox + W / 2, fcz = oz + W / 2;

  /** 1 inside the clearing, 0 outside its rim. */
  function flatMask(wx, wz) {
    if (flatR <= 0) return 0;
    const dx = (wx - fcx) / (W / 2), dz = (wz - fcz) / (W / 2);
    const r = Math.sqrt(dx * dx + dz * dz);
    return smooth(clamp((flatR + FEATHER - r) / FEATHER, 0, 1));
  }

  /** The surface BEFORE the clearing is cut into it. Separated because the
   *  clearing's own level is read off it: a level derived from a height that
   *  already includes the clearing would chase itself. */
  function preFlat(wx, wz) {
    const base = baseHeight(wx, wz, seed);
    const w = edges === 'tile' ? skirtWeight(wx - ox, wz - oz, W) : 1;
    if (w <= 0) return base;
    let h = base;
    for (const f of features) if (f.height) h += w * f.height(wx, wz, ctx);
    if (o.shape) h = lerp(h, o.shape(h, wx, wz, ctx), w);
    /* EROSION, applied after the kit has built its landforms, because erosion
     * acts on what is there rather than being one more thing that is there.
     * Symmetric about the operator's midpoint, so crests go up and valleys go
     * down rather than the whole block sinking. It does not come out exactly
     * balanced — measured on one chunk, full strength moves the median relief to
     * about -1m — because the operator's own median sits near 0.46 rather than
     * 0.5 and varies by region. That residue is erosion removing material, which
     * is what it is for, and a metre at full strength is small against the 8-14m
     * a block spans.
     * Multiplied by the skirt weight like everything else, so an eroded block
     * still meets its neighbours on the shared field exactly. */
    if (erosion > 0) h += w * erosion * erosionDepth * (erode(wx / erosionScale, wz / erosionScale, seed + 4457, 5) - 0.5) * 2;
    return h;
  }

  /* The clearing sits at the MEAN of the ground it replaces, so it beds into the
   * landscape instead of cutting a step. Snapped to a whole 25 cm, because a
   * building put down on it should land on a round number. */
  let flatY = 0;
  if (flatR > 0) {
    let sum = 0, n = 0;
    const rad = flatR * (W / 2);
    for (let j = -2; j <= 2; j++) {
      for (let i = -2; i <= 2; i++) {
        if (i * i + j * j > 4) continue;                 // stay inside the circle
        sum += preFlat(fcx + (i * rad) / 2, fcz + (j * rad) / 2);
        n++;
      }
    }
    flatY = Math.round((sum / n) * 4) / 4;
  }

  function rawHeight(wx, wz) {
    const h = preFlat(wx, wz);
    if (flatR <= 0) return h;
    const w = edges === 'tile' ? skirtWeight(wx - ox, wz - oz, W) : 1;
    return lerp(h, flatY, flatMask(wx, wz) * w);
  }
  /* AUTOMATIC FLAT AREAS.
   *
   * The rest of the catalogue is FLAT-BOTTOMED. A building, a road tile, a
   * plaza slab and a wall module all assume they are put down on level ground,
   * because that is what a floor tile is. Procedural terrain that is level
   * nowhere is terrain none of those parts can stand on: one corner floats, or
   * the near edge buries itself, and the buyer is left levelling ground by hand
   * for every piece they place. That makes the generator a liability rather
   * than the thing the kit sits on.
   *
   * So flat areas are not an optional extra, they are part of what terrain owes
   * the kit. They are FOUND rather than placed: the flattest low-slope spots
   * the terrain already has get levelled the rest of the way, so a building
   * site looks like somewhere a builder would have chosen instead of a rectangle
   * stamped through a hillside.
   *
   * Snapped to the kit's own module where it has one, so a 4 m tile run lands on
   * the pad edge rather than half a tile over it.
   */
  const flatN = Math.max(0, Math.round(o.flats ?? 0));
  if (flatN > 0) {
    const snap = o.flatSnap || 4;                       // the kit's module, usually
    const size = Math.max(snap, Math.round((o.flatSize ?? 16) / snap) * snap);
    // Stay clear of the seam: the pad plus its ramp must not reach the skirt.
    const lo = SKIRT + padBlend + size / 2;
    const hi = W - lo;
    const cand = [];
    if (hi > lo) {
      for (let k = 0; k < 160; k++) {
        // Snapped candidate centres, so the pad's EDGES land on module lines.
        const cxl = Math.round((lo + hash2(k, 17, seed) * (hi - lo)) / snap) * snap + (size / 2) % snap;
        const czl = Math.round((lo + hash2(k, 83, seed + 5) * (hi - lo)) / snap) * snap + (size / 2) % snap;
        if (cxl < lo || cxl > hi || czl < lo || czl > hi) continue;
        const wx = ox + cxl, wz = oz + czl;
        if (edges === 'island' && islandMask(cxl, czl, seed, W) < 0.9) continue;  // not on the rim
        /* And not in the river. A pad levels the ground it covers, so one laid
         * across a watercourse flattens the channel and the water spreads out
         * over the whole pad as a rectangular lagoon. */
        if (o.flatAvoid && o.flatAvoid(ox + cxl, oz + czl, size / 2 + padBlend)) continue;
        // Roughness: how far the ground already departs from its own mean here.
        let sum = 0, n = 0, mn = Infinity, mx = -Infinity;
        for (let a = -1; a <= 1; a++) {
          for (let b = -1; b <= 1; b++) {
            const h = rawHeight(wx + a * size / 2, wz + b * size / 2);
            sum += h; n++;
            if (h < mn) mn = h;
            if (h > mx) mx = h;
          }
        }
        cand.push({ x: wx, z: wz, mean: sum / n, spread: mx - mn });
      }
    }
    cand.sort((a, b) => a.spread - b.spread);
    const gap = size + padBlend * 2;
    for (const c of cand) {
      if (pads.length >= flatN) break;
      if (pads.some((p) => Math.abs(p.x - c.x) < gap && Math.abs(p.z - c.z) < gap)) continue;
      pads.push({ x: c.x, z: c.z, w: size, d: size, y: Math.round(c.mean * 4) / 4, auto: true });
    }
  }

  for (const p of pads) {
    if (p.y === undefined || p.y === null) p.y = Math.round(rawHeight(p.x, p.z) * 4) / 4;
  }

  /** The full height field, pads included. The mesh and heightAt() share it, so
   *  a part placed with heightAt() sits on the ground and not near it. */
  function sampleHeight(wx, wz) {
    let h = rawHeight(wx, wz);
    for (const p of pads) {
      const w = padWeight(wx, wz, p, padBlend);
      if (w > 0) h = lerp(h, p.y, w);
    }
    return h;
  }

  /* The FINISHED ground, handed to whoever computes a water line.
   *
   * A water level worked out from the kit's own feature functions is a level
   * measured against a surface that does not exist: terrace snapping, erosion,
   * the clearing and the pads all move the ground afterwards, by metres. A pool
   * whose level was read off the pre-shape height then stands proud of the
   * ground beside it, which is exactly what the owner photographed. Anything
   * that has to compare water against land must compare it against THIS. */
  ctx.groundAt = sampleHeight;

  /* --------------------------------------------------------- vertex grid */

  const N = W / res;                          // quads per side
  const S = N + 1;                            // vertices per side
  const hs = new Float64Array(S * S);
  const mask = edges === 'island' ? new Float64Array(S * S) : null;
  for (let j = 0; j < S; j++) {
    for (let i = 0; i < S; i++) {
      const wx = ox + i * res, wz = oz + j * res;
      hs[j * S + i] = sampleHeight(wx, wz);
      if (mask) mask[j * S + i] = islandMask(i * res, j * res, seed, W);
    }
  }

  /* --------------------------------------------------------------- mesh */

  const pos = [];
  const col = [];
  const vx = (i) => ox + i * res;
  const vz = (j) => oz + j * res;
  const vy = (i, j) => hs[j * S + i];

  /* What the height bands are measured against.
   *
   *  'relief' (the default) bands by height ABOVE THE NATURAL FLOOR, so sand is
   *  wherever the kit added nothing, crust is on what it raised and the dark
   *  band is what it cut. Absolute height cannot express that: the same chunk
   *  slopes 10 m across its own width, so a fixed set of world heights paints
   *  one half of it as summit and the other as trench regardless of what the
   *  kit actually built there. 'height' stays available for a kit whose colour
   *  really is depth (a snow line, a tide mark). */
  const byRelief = (o.bandBy ?? 'relief') === 'relief';

  /* EDGE COLOUR BLENDING between neighbouring kits.
   *
   * Height must match exactly at a seam; colour must not. Two kits meeting on a
   * hard line reads as a biome border, which is often right, but a reef running
   * into a beach wants to fade. Colour has no geometric consequence, so unlike
   * height it is free to know about its neighbour: the assembler passes the tone
   * on the other side and each block blends toward it.
   *
   * THE WEIGHT REACHES 0.5 AT THE SEAM, NOT 1, and that is the whole trick. At 1
   * each block would paint the seam entirely in its NEIGHBOUR's colour, which
   * swaps the two rather than blending them and leaves a hard line in exactly
   * the same place. At 0.5 both sides arrive at the same half-and-half mix, so
   * the colour is continuous across the join without either block knowing what
   * the other actually computed.
   *
   * A side may be given either a TONE or the neighbour's own colour FUNCTION:
   *
   *   blend: { east: [r,g,b],                 width: 14 }   // approximate
   *   blend: { east: neighbour.colorAt,       width: 14 }   // exact
   *
   * The tone is cheap and gets most of the way (measured on a reef meeting a
   * forest: the seam difference drops from 0.575 to 0.078). It cannot reach zero
   * because each side blends toward the OTHER's average ground rather than
   * toward what the other actually painted at that spot, and at the seam the
   * local colour is often a cliff or a crack rather than ground.
   *
   * The function is exact. Both sides then compute lerp(mine, theirs, 0.5) from
   * the same two values and land on the same colour to the bit.
   */
  const blend = o.blend ?? null;
  const blendW = blend ? (blend.width ?? 14) : 0;
  function blended(c, wx, wz, hy, ny) {
    if (!blend || blendW <= 0) return c;
    const lx = wx - ox, lz = wz - oz;
    let out = c;
    /* The neighbour is asked about the MIRRORED point, not this one.
     *
     * Colour is decided per face from its centroid, and the two blocks' edge
     * faces have centroids on opposite sides of the line: 127.5 here, 128.5
     * there. Asking the neighbour about 127.5 and letting it ask us about 128.5
     * compares two different places, and the seam stayed 0.024 apart however
     * exact the rest of the arithmetic was. Mirroring makes both sides mix the
     * SAME pair of points at the same weight, so they agree exactly. */
    const sides = [
      ['west', lx, [2 * ox - wx, wz]],
      ['east', W - lx, [2 * (ox + W) - wx, wz]],
      ['north', lz, [wx, 2 * oz - wz]],
      ['south', W - lz, [wx, 2 * (oz + W) - wz]],
    ];
    for (const [side, d, mirror] of sides) {
      const other = blend[side];
      if (!other || d >= blendW || d < 0) continue;
      const t = typeof other === 'function' ? other(mirror[0], mirror[1]) : other;
      if (!t) continue;
      const w = 0.5 * smooth(1 - d / blendW);
      out = [lerp(out[0], t[0], w), lerp(out[1], t[1], w), lerp(out[2], t[2], w)];
    }
    return out;
  }

  function faceColor(cxw, czw, hy, ny) {
    // Features paint last-wins, so a crack drawn after a rock formation reads as
    // a crack. A feature that returns nothing leaves the height bands alone.
    for (let k = features.length - 1; k >= 0; k--) {
      const c = features[k].paint?.(cxw, czw, hy, ny, ctx);
      if (c) return blended(c, cxw, czw, hy, ny);
    }
    if (cliff && ny < cliffCos) return blended(cliff, cxw, czw, hy, ny);
    /* Relief is measured against the ground the CLEARING REPLACED, not against
     * the bare world field. Levelling moves the surface away from that field by
     * design, so banding on the raw difference paints the clearing as trench on
     * one side and summit on the other: a village site came out as a brown mud
     * pit ringed in meadow. Adding back how far the clearing moved the ground
     * restores the colour the terrain had there, which is what a levelled site
     * should look like. Outside the clearing the correction is exactly zero. */
    const lift = flatR > 0 ? preFlat(cxw, czw) - rawHeight(cxw, czw) : 0;
    const v = byRelief ? hy - baseHeight(cxw, czw, seed) + lift : hy;
    for (const b of bands) if (v <= b.upTo) return blended(b.color, cxw, czw, hy, ny);
    return blended(bands[bands.length - 1].color, cxw, czw, hy, ny);
  }

  function emitTri(ax, ay, az, bx, by, bz, cxx, cy, cz2) {
    /* Flat shading is the house look, and the colour is part of it: one tone per
     * FACE, decided from its own centroid and normal.
     *
     * Per-VERTEX colour was tried, so that height bands would blend across a
     * triangle instead of stepping at its edge. It is worse. The gradients read
     * as low quality against a catalogue of crisp flat facets — the whole look
     * depends on every face being one flat colour, and a terrain that softens
     * them stops matching the models standing on it (owner, 2026-08-11). The
     * banding staircase it was meant to fix is better fixed with the bands
     * themselves, or with a finer pitch.
     *
     * REVISITED 2026-09-20, and the two decisions do not conflict. What failed
     * above was a gradient inside a FLAT-shaded triangle. Shown three renders of
     * the Space Base ground side by side (/bench.php, "Look tests", 3a-3c), the
     * owner chose smooth NORMALS with colour blended at the vertex, never across
     * a crease: with smooth shading it is a colour per FACE that looks wrong (it
     * reads as tiles), and ground is the one thing here that is not an object,
     * so its facets are tessellation showing rather than style. The parts keep
     * theirs. That treatment is applied AFTER this function, at run time, by
     * softenTerrain() in public/stage.mjs (buildKit does it to a kit's terrain
     * by default), so this core still emits one flat colour per face and every
     * published terrain, seam check and store render is unchanged. Moving it in
     * here means regenerating and re-rendering every kit's terrain and teaching
     * bin/terrain-check.mjs that seam colours now agree per vertex: a job to do
     * on purpose, not as a side effect. */
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const wx2 = cxx - ax, wy = cy - ay, wz2 = cz2 - az;
    let nx = uy * wz2 - uz * wy, ny = uz * wx2 - ux * wz2, nz = ux * wy - uy * wx2;
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    ny /= len;
    const c = faceColor((ax + bx + cxx) / 3, (az + bz + cz2) / 3, (ay + by + cy) / 3, ny);
    pos.push(ax, ay, az, bx, by, bz, cxx, cy, cz2);
    for (let k = 0; k < 3; k++) col.push(c[0], c[1], c[2]);
  }

  const kept = new Uint8Array(N * N);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      if (mask) {
        // A quad survives if any corner is inside the rim; that keeps the
        // outline ragged at quad scale instead of eroding it to a soft circle.
        const m = Math.max(mask[j * S + i], mask[j * S + i + 1], mask[(j + 1) * S + i], mask[(j + 1) * S + i + 1]);
        if (m <= 0) continue;
      }
      kept[j * N + i] = 1;
    }
  }

  /* The outline, needed BEFORE any face is emitted because it is what sets how
   * deep the island goes. A directed edge is on the outline when its reverse is
   * not owned by any kept quad; using DIRECTED edges also hands us the outward
   * side for free, so the wall never comes out inside-out. */
  const key = (i0, j0, i1, j1) => `${i0},${j0},${i1},${j1}`;
  const dir = new Set();
  const outline = [];
  let floorAt = null;
  if (edges === 'island') {
    /* Trim spurs: quads hanging off the body by a single edge, plus quads that
     * are alone entirely. They look like stray teeth on the silhouette, and they
     * are also unbuildable — a one-quad tab makes the outline run out and back
     * along the same line, which is a polygon with no area, and no triangulation
     * of it exists that is not degenerate. Two passes clears the tabs a radial
     * mask actually produces without eating into the landmass. */
    const nbrs = (i, j) =>
      (i > 0 && kept[j * N + i - 1] ? 1 : 0) + (i < N - 1 && kept[j * N + i + 1] ? 1 : 0) +
      (j > 0 && kept[(j - 1) * N + i] ? 1 : 0) + (j < N - 1 && kept[(j + 1) * N + i] ? 1 : 0);
    for (let pass = 0; pass < 2; pass++) {
      const drop = [];
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        if (kept[j * N + i] && nbrs(i, j) < 2) drop.push(j * N + i);
      }
      if (!drop.length) break;
      for (const k of drop) kept[k] = 0;
    }

    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        if (!kept[j * N + i]) continue;
        dir.add(key(i, j, i, j + 1));
        dir.add(key(i, j + 1, i + 1, j + 1));
        dir.add(key(i + 1, j + 1, i + 1, j));
        dir.add(key(i + 1, j, i, j));
      }
    }
    for (const e of dir) {
      const [i0, j0, i1, j1] = e.split(',').map(Number);
      if (dir.has(key(i1, j1, i0, j0))) continue;   // interior: shared by two quads
      outline.push([i0, j0, i1, j1]);
    }
    /* The underside is a constant-thickness slab following the SHARED FIELD, not
     * a flat plate at one height.
     *
     * Two earlier tries were worse. Measured from the lowest point anywhere in
     * the chunk, a single 11 m fissure dragged the base down with it and the
     * island rendered as a tall grey block with terrain on the lid. Measured
     * from the lowest point on the RIM, that fixed the reef but not the forest,
     * whose chunk slopes 11 m across its own width: the plate sat under the low
     * corner, so the wall under the high corner was 11 m tall and the skirt was
     * still 60% of the picture.
     *
     * Hanging the base off baseHeight() instead gives a slab of even thickness
     * that tilts with the ground, which is what a piece of world cut out of the
     * world actually looks like. It also gives features a well-defined floor:
     * they may cut into the slab but not through it. */
    /* The slab follows the FLATTENED surface, not the bare field. Hung off
     * baseHeight alone, a fully flattened island came out as a wedge: a level
     * lawn on top of an underside still tilting with the world. */
    floorAt = (wx, wz) => baseHeight(wx, wz, seed) - skirtDepth;
    for (let j = 0; j < S; j++) {
      for (let i = 0; i < S; i++) {
        const lo = floorAt(ox + i * res, oz + j * res) + 0.4;
        if (hs[j * S + i] < lo) hs[j * S + i] = lo;
      }
    }
  }

  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      if (!kept[j * N + i]) continue;
      const a = [vx(i), vy(i, j), vz(j)];
      const b = [vx(i), vy(i, j + 1), vz(j + 1)];
      const c = [vx(i + 1), vy(i + 1, j + 1), vz(j + 1)];
      const d = [vx(i + 1), vy(i + 1, j), vz(j)];
      emitTri(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
      emitTri(a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2]);
    }
  }

  /* ------------------------------------------------------------- water */

  /* A WATER SURFACE, not a blue stripe painted on the bed.
   *
   * The stream used to be a colour returned by the feature's paint(), which put
   * the water tone on the sloping, faceted floor of the cut. That reads as a
   * jagged blue sawtooth, because it IS the terrain: every facet of the bank
   * catches the light at a different angle and the "water" zigzags with them.
   * Real water is a separate surface with its own plane, and that is the whole
   * fix — it is not a triangles-versus-quads problem. Every renderer draws
   * triangles in the end, and two triangles of a flat quad shade identically;
   * what made it look bad was the surface being the wrong shape, not the wrong
   * primitive.
   *
   * `water.levelAt(x, z, ctx)` returns the water SURFACE height, which for a
   * stream is the valley floor it would have had without the cut. So the surface
   * runs downhill with the valley and stays dead level across it, which is what
   * water does.
   */
  const wpos = [], wcol = [];
  if (o.water) {
    const wcolor = o.water.color ?? [0.2, 0.5, 0.6];
    /* SWELL. A sea at one exact height is a sheet of glass, and the giveaway is
     * that it reads as a lid rather than as water. A few centimetres of noise on
     * the level is enough for the facets to catch the light unevenly, which is
     * all a low-poly sea needs. It is on the LEVEL, not on the mesh, so the
     * shoreline moves with it and the surface stays continuous. */
    const swell = o.water.swell ?? 0;
    const swellScale = o.water.swellScale ?? 9;
    const base = typeof o.water.levelAt === 'function'
      ? (x, z) => o.water.levelAt(x, z, ctx)
      : () => Number(o.water.level ?? 0);
    const levelAt = swell > 0
      ? (x, z) => base(x, z) + (fbm(x / swellScale, z / swellScale, seed + 9091, 2) - 0.5) * 2 * swell
      : base;
    const drop = o.water.drop ?? 0.04;   // sit a hair under the surface line

    /* The water level lives on the VERTEX GRID, not per quad.
     *
     * Both other ways were tried and both are visibly wrong. Sampling a level
     * per CORNER of each quad independently lets neighbouring quads tilt
     * opposite ways wherever the level function steps, and throws bright
     * vertical shards out of the surface. Sampling ONE level per quad fixes the
     * shards and breaks the sheet instead: adjacent quads sit at slightly
     * different heights with nothing joining them, so the river renders as a
     * checkerboard of floating tiles with the bed showing through the gaps.
     *
     * A shared vertex grid is the only arrangement that is both continuous and
     * flat: two quads meeting at an edge use the same two heights for it, by
     * construction.
     */
    const SENT = -1e5;
    const wl = new Float64Array(S * S);
    const blocked = new Uint8Array(S * S);   // ground water may never reach
    for (let j = 0; j < S; j++) {
      for (let i = 0; i < S; i++) {
        /* No water inside the CLEARING. Levelling a town site raises the ground
         * through whatever watercourse ran across it, and the water surface,
         * which follows the river's own traced elevation, is then left perched
         * over the new ground as a bright sheet standing on edge. Filling the
         * channel is what levelling a site does anyway. Faded with the same mask
         * as the clearing, so the river thins out as it reaches it rather than
         * being chopped. */
        const dry = flatR > 0 ? flatMask(vx(i), vz(j)) : 0;
        if (dry > 0.5) blocked[j * S + i] = 1;
        const L = dry > 0.5 ? SENT : levelAt(vx(i), vz(j)) - drop;
        wl[j * S + i] = L <= SENT ? SENT : L;
      }
    }
    /* THE DRAIN — the guarantee, as opposed to the good intention.
     *
     * Everything above trusts `levelAt` to hand back a level the ground can
     * hold. A kit can measure that carefully (this one caps each pool at its
     * crater's own spill point) and still be wrong, because a level function
     * only ever looks at its own feature: terracing steps the whole block by
     * 4 m, a pad levels twenty metres of it, the clearing drops the middle, and
     * the barrier that actually decides where a pool drains can be further away
     * than any of them looked.
     *
     * So the surface is drained here, against the finished vertex grid, where
     * there is nothing left to be wrong about. Each pool is flooded outward at
     * its own level, THROUGH ground the level covers and without caring whether
     * the level function claimed water there — because that is precisely how a
     * pool escapes: over ground its author never sampled. The flood stops on
     * ground that stands above the level, and the LOWEST of those stopping
     * points is where the pool would really run out; the surface drops to just
     * under it. Lowering a level shrinks the body, which can expose a lower rim
     * still, so it runs to a fixed point — two or three passes in practice.
     *
     * AND THE BODY KEEPS THE GROUND IT FLOODED. This is the half that actually
     * removes the wall, and it took a measurement to see: lowering alone leaves
     * the SURFACE where the level function drew it, which on the terraced block
     * was the crater's own bowl, while the ground it covers carries on past that
     * at the same height. The sheet then ends in mid air a metre and a half over
     * a level bench that is plainly under it. Water fills what it reaches, so
     * every flooded vertex gets the level, and the sheet can only end where the
     * ground has risen through it — which is what a shoreline is.
     *
     * A pool that escapes further than `spread` metres is not standing water at
     * all, it is a sheet lying across the countryside, and it is emptied rather
     * than lowered. That case is a level measured against ground that has since
     * been terraced or levelled out from under it.
     *
     * A pool is the case this is right for and a RIVER is the case it is wrong
     * for: a watercourse is one connected body from source to mouth and flatting
     * it to its lowest point would empty the whole valley. `pools: true` is how
     * a kit says its water is standing water. */
    if (o.water.pools) {
      const reach = Math.ceil((o.water.spread ?? 30) / res);
      const cap = reach * reach * 4;
      const stack = [];
      /* Where the ground itself STOPS — the block boundary, and on an island the
       * ragged rim where quads were thrown away. A pool that reaches one of
       * these has nothing holding it in: it pours off the cut edge. There is no
       * level low enough to fix that, so the pool is emptied rather than
       * lowered, which is also what stops a sheet from ending in the air over
       * the skirt. */
      const spillsOff = new Uint8Array(S * S);
      for (let j = 0; j < S; j++) {
        for (let i = 0; i < S; i++) {
          let open = 0;
          for (const [a, b] of [[i - 1, j - 1], [i, j - 1], [i - 1, j], [i, j]]) {
            if (a < 0 || b < 0 || a >= N || b >= N || !kept[b * N + a]) open = 1;
          }
          spillsOff[j * S + i] = open;
        }
      }
      for (let iter = 0; iter < 8; iter++) {
        const seen = new Int32Array(S * S).fill(-1);
        let changed = false, comp = 0;
        for (let s0 = 0; s0 < S * S; s0++) {
          if (seen[s0] >= 0 || wl[s0] <= SENT || hs[s0] >= wl[s0]) continue;
          const level = wl[s0];
          const cells = [];
          let barrier = Infinity, deepest = Infinity, escaped = false;
          seen[s0] = comp; stack.length = 0; stack.push(s0);
          while (stack.length) {
            const c = stack.pop();
            cells.push(c);
            if (hs[c] < deepest) deepest = hs[c];
            if (cells.length > cap || spillsOff[c]) { escaped = true; break; }
            const i = c % S, j = (c - i) / S;
            for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
              if (a < 0 || b < 0 || a >= S || b >= S) continue;
              const d = b * S + a;
              if (blocked[d]) continue;                         // a wall, not a rim
              if (hs[d] < level) {
                if (seen[d] < 0) { seen[d] = comp; stack.push(d); }
              } else if (hs[d] < barrier) barrier = hs[d];      // the dry rim
            }
          }
          comp++;
          /* maxDepth belongs on the LEVEL, not on the individual quad. Rejecting
           * quads for being too deep cuts a hole in the middle of a surface that
           * carries on around it, and the cut edge stands over the deep ground it
           * refused to cover — a wall of water, which is the very thing this
           * whole pass is about. Lowering the body until it is nowhere deeper
           * than the cap shrinks it from its own shoreline instead. */
          const target = escaped ? SENT
            : Math.min(level, barrier - 0.05, deepest + (o.water.maxDepth ?? 4));
          for (const c of cells) {
            const now = target <= SENT ? SENT : target;
            if (wl[c] !== now && (wl[c] > now || wl[c] <= SENT)) { wl[c] = now; changed = true; }
          }
        }
        if (!changed) break;
      }
    }

    /* A vertex just outside the water's reach still belongs to a quad that is
     * half under water, and it needs a height. Grown from its wet neighbours,
     * a couple of rings out, which is enough for the shoreline fringe.
     *
     * A GROWN LEVEL IS A HEIGHT, NOT A CLAIM THAT THERE IS WATER HERE, and the
     * two were being conflated. The grown value is the pool's own level carried
     * outward past the last place the level function said anything, so on the
     * downhill side of a bowl it lands on ground that is lower still — and the
     * wetness test, which only asks "is the ground under the level", then
     * counted those vertices as open water. The pool crawled two rings out over
     * the lip and stopped in mid air, a flat sheet standing above the field
     * beside it (the owner's screenshot). Grown vertices are recorded and are
     * allowed to CLOSE a quad, never to flood one. */
    const grown = new Uint8Array(S * S);
    for (let pass = 0; pass < 2; pass++) {
      const next = wl.slice();
      for (let j = 0; j < S; j++) {
        for (let i = 0; i < S; i++) {
          if (wl[j * S + i] > SENT) continue;
          let sum = 0, n = 0;
          for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
            if (a < 0 || b < 0 || a >= S || b >= S) continue;
            const v = wl[b * S + a];
            if (v > SENT) { sum += v; n++; }
          }
          if (n) { next[j * S + i] = sum / n; grown[j * S + i] = 1; }
        }
      }
      wl.set(next);
    }
    /* One smoothing pass over the finished level field. A water surface that
     * changes height quickly between neighbouring vertices renders as a steep
     * facet, and a steep facet in a smooth material catches the key light as a
     * white shard — which is exactly what the outside of the bends looked like.
     * Averaging with the valid neighbours costs nothing and the shoreline moves
     * by centimetres. */
    {
      const sm = wl.slice();
      for (let j = 0; j < S; j++) {
        for (let i = 0; i < S; i++) {
          if (wl[j * S + i] <= SENT) continue;
          let sum = wl[j * S + i], n = 1;
          for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
            if (a < 0 || b < 0 || a >= S || b >= S) continue;
            const v = wl[b * S + a];
            if (v > SENT) { sum += v; n++; }
          }
          sm[j * S + i] = sum / n;
        }
      }
      wl.set(sm);
    }

    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        if (!kept[j * N + i]) continue;
        const corner = [[i, j], [i, j + 1], [i + 1, j + 1], [i + 1, j]];
        let wet = 0, known = 0, leaks = 0;
        for (const [a, b] of corner) {
          const L = wl[b * S + a];
          if (L <= SENT) continue;
          known++;
          if (vy(a, b) >= L) continue;
          // Under the level. Where the level was MEASURED that is open water;
          // where it was only grown outward it is the surface running past its
          // own shore onto lower ground, which is the perch the owner caught.
          if (grown[b * S + a]) leaks++; else wet++;
        }
        /* Two of four is the shoreline: fewer and the quad is bank, more and it
         * is open water. Taking any-corner-wet floods the bank instead.
         *
         * EXCEPT ON A DRAINED POOL, where one is enough and two leaves a hole.
         * The two-corner rule assumes a shore shallow enough that the quad
         * before the waterline is half wet, and a terraced or cut bank is not:
         * the ground climbs four metres in one quad, so the last cell has a
         * single submerged corner, fails the test, and the sheet stops a metre
         * short of the bank with its edge standing over ground that is plainly
         * under water. Extending it costs nothing — over the dry corners the
         * surface is below the ground and the terrain draws over it — and it is
         * only safe here because the drain has already proved the level is one
         * the ground can hold. */
        if (wet < (o.water.pools ? 1 : 2) || known < 4 || leaks) continue;
        /* And no perched water. A hollow that happens to sit near the course but
         * well below it would otherwise fill to the channel's level and read as
         * a flooded field rather than a river. */
        let deepest = 0;
        for (const [a, b] of corner) deepest = Math.max(deepest, wl[b * S + a] - vy(a, b));
        /* A SEA is unbounded: the seabed can be twenty metres down and the
         * surface is still the surface. maxDepth exists for a river, where water
         * perched in a hollow far from the channel reads as a flooded field. */
        if (deepest > (o.water.maxDepth ?? 4)) continue;
        const P = corner.map(([a, b]) => [vx(a), wl[b * S + a], vz(b)]);
        wpos.push(...P[0], ...P[1], ...P[2]);
        wpos.push(...P[0], ...P[2], ...P[3]);
        for (let q = 0; q < 6; q++) wcol.push(wcolor[0], wcolor[1], wcolor[2]);
      }
    }
  }

  /* ------------------------------------------------------- island skirt */

  if (edges === 'island') {
    const side = o.skirtColor ?? bands[0].color;
    /* The base ring is pulled INWARD, so the sides lean under the landmass
     * instead of dropping as a vertical extrusion. A straight prism reads as a
     * cookie cutter no matter how good the terrain on its lid is; the batter is
     * most of what makes this look like a piece of ground that was lifted out.
     * For a directed outline edge, (dz, -dx) is the inward perpendicular. */
    /* WALLS drop straight down from the outline to the slab floor.
     *
     * They used to lean inward, which looked better on a tall skirt and stopped
     * mattering once the slab became a constant thickness that follows the
     * ground: a 2.5 m rim reads as a slice cut out of the world whether or not
     * it is battered. What the batter cost was the underside. A tapered ring no
     * longer matches the quad grid, so the cap had to be triangulated from the
     * ring itself, and every triangulation of a 128 m blob from its own boundary
     * produces slivers — a centroid fan makes them 60 m long and 1 m wide, which
     * is what the owner found radiating out of the bottom of the reef.
     *
     * Straight walls keep the bottom ON THE GRID, so the cap is just quads.
     */
    for (const [i0, j0, i1, j1] of outline) {
      const ax = vx(i0), az = vz(j0), ay = vy(i0, j0), aby = floorAt(ax, az);
      const bx = vx(i1), bz = vz(j1), by = vy(i1, j1), bby = floorAt(bx, bz);
      // (a, aDown, bDown) + (a, bDown, b) faces outward for this winding.
      pos.push(ax, ay, az, ax, aby, az, bx, bby, bz);
      pos.push(ax, ay, az, bx, bby, bz, bx, by, bz);
      for (let k = 0; k < 6; k++) col.push(side[0], side[1], side[2]);
    }

    /* The underside, on the same grid as the top, ONE QUAD PER CELL.
     *
     * Merging each row into runs is the obvious saving and it is wrong here: the
     * slab floor follows the world, so a run's single long edge does not lie
     * along the per-cell edges the walls were built from. It measured 374
     * unpaired edges, which is 374 hairline gaps around the rim. Runs would only
     * be safe under a dead-flat plate, and a flat plate is what made the island
     * read as a block sitting on sloping ground in the first place. */
    const under = o.underColor ?? side;
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        if (!kept[j * N + i]) continue;
        const x0 = vx(i), x1 = vx(i + 1), z0 = vz(j), z1 = vz(j + 1);
        const h = (x, z) => floorAt(x, z);
        // Reversed against the top faces, so the normal points down.
        pos.push(x0, h(x0, z0), z0, x1, h(x1, z1), z1, x0, h(x0, z1), z1);
        pos.push(x0, h(x0, z0), z0, x1, h(x1, z0), z0, x1, h(x1, z1), z1);
        for (let k = 0; k < 6; k++) col.push(under[0], under[1], under[2]);
      }
    }
  }

  /* ------------------------------------------------------------ queries */

  /** The height a caller should place something at. Identical to the mesh,
   *  including the island's base-plate clamp: a query that disagreed with the
   *  geometry would drop a prop through the floor of a fissure. */
  const groundAt = floorAt
    ? (wx, wz) => Math.max(sampleHeight(wx, wz), floorAt(wx, wz) + 0.4)
    : sampleHeight;

  function slopeAt(wx, wz) {
    const e = res / 2;
    const hx = groundAt(wx + e, wz) - groundAt(wx - e, wz);
    const hz = groundAt(wx, wz + e) - groundAt(wx, wz - e);
    const nx = -hx, nz = -hz, ny = 2 * e;
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    return Math.acos(clamp(ny / len, -1, 1)) * (180 / Math.PI);
  }

  /** Deterministic placement points, so a composition that scatters 40 rocks
   *  puts them in the same 40 places on every build. */
  function scatter(n, opt = {}) {
    const maxSlope = opt.maxSlope ?? 18;
    const minSlope = opt.minSlope ?? 0;
    const inset = opt.inset ?? 2;
    const avoidPads = opt.avoidPads !== false;
    const sseed = (opt.seed ?? seed) | 0;
    const out = [];
    for (let k = 0; k < n * 60 && out.length < n; k++) {
      const wx = ox + inset + hash2(k, 91, sseed) * (W - 2 * inset);
      const wz = oz + inset + hash2(k, 173, sseed + 31) * (W - 2 * inset);
      if (mask && islandMask(wx - ox, wz - oz, seed, W) <= 0.35) continue;
      if (avoidPads && pads.some((p) => padWeight(wx, wz, p, padBlend) > 0)) continue;
      const s = slopeAt(wx, wz);
      if (s < minSlope || s > maxSlope) continue;
      const y = groundAt(wx, wz);
      if (opt.minY !== undefined && y < opt.minY) continue;
      if (opt.maxY !== undefined && y > opt.maxY) continue;
      out.push({ x: wx, y, z: wz, slope: s, rot: hash2(k, 407, sseed + 77) * Math.PI * 2 });
    }
    return out;
  }

  /* ---------------------------------------------------- placement queries */

  /* WHERE CAN I BUILD? The question a town, a farm or a depot actually asks, and
   * the one a height field answers badly on its own: sampling heightAt() a few
   * times tells you nothing about whether a 20 m building will sit level.
   *
   * Scans the block for square footprints whose ground varies less than
   * `maxDrop` from corner to corner, largest first, and returns the ones that do
   * not overlap. A caller gets somewhere to put a village without knowing
   * anything about noise, features or how this kit builds its relief.
   *
   * Cached coarse grid, because the honest version is unusable: four footprint
   * sizes scanned at 2 m over a 128 m block is about 400,000 height samples, and
   * a height sample here runs the kit's features and its river. Sampling once
   * into a grid and scanning THAT is the same answer for a thousandth of the
   * work.
   */
  function flatAreas(opt = {}) {
    const maxDrop = opt.maxDrop ?? 0.75;
    const want = opt.count ?? 12;
    const minSize = opt.minSize ?? 8;
    const step = Math.max(res, 2);
    const G = Math.floor(W / step) + 1;
    const grid = new Float64Array(G * G);
    for (let j = 0; j < G; j++) {
      for (let i = 0; i < G; i++) grid[j * G + i] = groundAt(ox + i * step, oz + j * step);
    }
    const at = (i, j) => grid[clamp(j, 0, G - 1) * G + clamp(i, 0, G - 1)];

    const sizes = [];
    for (let sz = Math.min(48, Math.floor(W / 3)); sz >= minSize; sz = Math.floor(sz / 1.5)) sizes.push(sz);
    const found = [];
    for (const size of sizes) {
      const half = size / 2 / step;
      for (let j = half; j + half < G; j += 1) {
        for (let i = half; i + half < G; i += 1) {
          let lo = Infinity, hi = -Infinity;
          // 5x5 over the footprint: corners and middle are what decide level.
          for (let b = -2; b <= 2; b++) {
            for (let a = -2; a <= 2; a++) {
              const h = at(Math.round(i + (a * half) / 2), Math.round(j + (b * half) / 2));
              if (h < lo) lo = h;
              if (h > hi) hi = h;
            }
          }
          const drop = hi - lo;
          if (drop > maxDrop) continue;
          const x = ox + i * step, z = oz + j * step;
          // Never straddle the seam: the outer band belongs to the neighbours.
          if (x - size / 2 < ox + SKIRT || x + size / 2 > ox + W - SKIRT) continue;
          if (z - size / 2 < oz + SKIRT || z + size / 2 > oz + W - SKIRT) continue;
          if (mask && islandMask(x - ox, z - oz, seed, W) < 0.95) continue;
          if (opt.avoidWater !== false && o.water) {
            const lv = typeof o.water.levelAt === 'function'
              ? o.water.levelAt(x, z, ctx) : Number(o.water.level ?? 0);
            if (lo < lv) continue;                     // partly under water
          }
          found.push({ x, z, size, y: Math.round(((lo + hi) / 2) * 4) / 4, drop: +drop.toFixed(3) });
        }
      }
    }
    found.sort((a, b) => (b.size - a.size) || (a.drop - b.drop));
    const kept = [];
    for (const f of found) {
      if (kept.length >= want) break;
      const clash = kept.some((k) => Math.abs(k.x - f.x) < (k.size + f.size) / 2
                                  && Math.abs(k.z - f.z) < (k.size + f.size) / 2);
      if (!clash) kept.push(f);
    }
    return kept;
  }

  /** Ground along a straight line, for laying a road, a wall or a bridge: the
   *  heights, the slope between consecutive samples, and whether each point is
   *  under water. A road is chosen by looking at this, not by hoping. */
  function profile(x0, z0, x1, z1, n = 32) {
    const out = [];
    for (let k = 0; k <= n; k++) {
      const t = k / n;
      const x = lerp(x0, x1, t), z = lerp(z0, z1, t);
      const y = groundAt(x, z);
      const wet = o.water
        ? y < (typeof o.water.levelAt === 'function' ? o.water.levelAt(x, z, ctx) : Number(o.water.level ?? 0))
        : false;
      const prev = out[out.length - 1];
      const run = prev ? Math.sqrt((x - prev.x) ** 2 + (z - prev.z) ** 2) : 0;
      out.push({ x: +x.toFixed(2), z: +z.toFixed(2), y: +y.toFixed(2),
                 grade: prev && run > 0 ? +(((y - prev.y) / run) * 100).toFixed(1) : 0, wet });
    }
    return out;
  }

  /** The heights along one boundary, in order. The join test compares these
   *  between neighbours; in tile mode they are baseHeight() by construction. */
  function seam(side) {
    const out = new Float64Array(S);
    for (let k = 0; k < S; k++) {
      if (side === 'north') out[k] = hs[0 * S + k];
      else if (side === 'south') out[k] = hs[(S - 1) * S + k];
      else if (side === 'west') out[k] = hs[k * S + 0];
      else out[k] = hs[k * S + (S - 1)];
    }
    return out;
  }

  return {
    positions: new Float32Array(pos),
    colors: new Float32Array(col),
    tris: pos.length / 9,
    // Water is its own surface so the kit can give it its own material, and so
    // it never lands in the terrain's palette measurement as if it were ground.
    waterPositions: new Float32Array(wpos),
    waterColors: new Float32Array(wcol),
    waterTris: wpos.length / 9,
    chunk: CHUNK, span, width: W, res, edges, seed, cx, cz,
    /* The tone a NEIGHBOUR should blend toward: the band covering ordinary
     * ground, which is the one a viewer reads as "what this kit's floor is". */
    groundColor: (bands.find((b) => b.upTo > 0) ?? bands[bands.length - 1]).color,
    /* What this kit paints at a point, BEFORE any edge blending. A neighbour
     * asks this to blend toward; handing back the blended colour instead would
     * make two neighbours each chase the other. */
    colorAt: (wx, wz) => {
      /* Takes ONLY a position, and works out the height and the slope itself. It
       * has to be a pure function of (x, z): a neighbour calls it while shading
       * its own faces, and if the answer depended on the height THAT block
       * happens to have there, the two sides would mix different values and the
       * seam would not close. */
      const hy = groundAt(wx, wz);
      const ny = Math.cos((slopeAt(wx, wz) * Math.PI) / 180);
      for (let k = features.length - 1; k >= 0; k--) {
        const c = features[k].paint?.(wx, wz, hy, ny, ctx);
        if (c) return c;
      }
      if (cliff && ny < cliffCos) return cliff;
      const lift = flatR > 0 ? preFlat(wx, wz) - rawHeight(wx, wz) : 0;   // see faceColor
      const v = byRelief ? hy - baseHeight(wx, wz, seed) + lift : hy;
      for (const b of bands) if (v <= b.upTo) return b.color;
      return bands[bands.length - 1].color;
    },
    pads,
    heightAt: groundAt,
    flatAreas,
    profile,
    slopeAt,
    scatter,
    seam,
  };
}
/* === END TERRAIN CORE === */

/* ------------------------------------------------------------------ palette */

/* Four SEASONS of one island, because the kit's whitewash knob is a season too:
 * 0 is the fresh limewash before Easter, 1 is a long summer later. The houses
 * stay white either way, so the ground is what says when it is. The magenta of
 * the bougainvillea and the painted door blues are left out of all four: they
 * belong to the parts. */
const COLORWAYS = {
  /* The brief's own afternoon: dusty terrace soil, dry olive phrygana, grey
   * rubble walls and a deep Aegean blue.
   *
   * MUTED ON PURPOSE (kit judge, 2026-12-07). The first cut took the concept's
   * #a26b43 for the soil and #b79461 for the waterfront, and on the island they
   * read as a saturated orange and a flat tan that fought the white-and-blue
   * houses standing on them: the ground was the loudest thing in the picture.
   * Cycladic terrace soil is a dry, sun-greyed red-brown and the harbour grit is
   * nearly the colour of the stone, so both are pulled most of the way toward the
   * kit's own greys (#a7a5a1, #99978f) and keep only a warm cast. */
  'high-summer':  { earth: '#9a8270', scrub: '#5a6b38', rubble: '#a7a5a1', rock: '#888782', waterfront: '#beb39f', seabed: '#8e8572', sea: '#4678a8' },
  /* Before Easter: the terraces green with young barley and the scrub at its
   * darkest and wettest. Pairs with whitewash 0. */
  'easter-green': { earth: '#6f7f3c', scrub: '#47582c', rubble: '#99978f', rock: '#777672', waterfront: '#b79461', seabed: '#9a8058', sea: '#5991c1' },
  /* A long summer later: the soil bleached to tan, the scrub burnt brown, the
   * walls dusty. Pairs with whitewash 1. */
  'late-summer':  { earth: '#b79461', scrub: '#7a6345', rubble: '#99978f', rock: '#888782', waterfront: '#a7a5a1', seabed: '#b79461', sea: '#4678a8' },
  /* A caldera island: red-black volcanic soil, dark lava rock and walls, a black
   * sand harbour front and the sea at its deepest blue. */
  'volcanic':     { earth: '#734a2c', scrub: '#47582c', rubble: '#686764', rock: '#4e4c4c', waterfront: '#34322d', seabed: '#34322d', sea: '#2f5b91' },
};
export const presets = COLORWAYS;

const ZONES = ['earth', 'scrub', 'rubble', 'rock', 'waterfront', 'seabed', 'sea'];

/* ------------------------------------------------------------------- params */

/* Terrain is a horizontal surface and the house 18 degrees barely sees one: the
 * terrace treads, which are the whole point of this ground, compress into a
 * smear. 28 shows them and still reads as a three-quarter view. */
export const view = { heroEl: 28 };

/* Ground does not hinge, unbolt or light up. RIG: nothing here moves; the sea
 * is a flat mesh and the meltemi has nothing to take hold of on rock. DETACH:
 * nothing lifts off; the sea is its own mesh so a buyer can hide or animate it.
 * NIGHT: the ground emits nothing. This kit's light is lantern amber and the one
 * cold lighthouse white, and both belong to parts standing on it. */
export const rig = {};
export const detach = [];
export const night = {};

export const params = {
  colorway: {
    type: 'choice', default: 'high-summer', label: 'Colorway',
    options: Object.keys(COLORWAYS),
    describe: 'Which season the island is in. high-summer is dusty sun-greyed terrace soil under dry olive scrub with grey rubble walls, a pale grit waterfront and a deep blue sea, the brief\'s own afternoon and the default, muted so the white houses lead; easter-green turns the terraces to young green barley and darkens the scrub for spring, matching the kit\'s fresh whitewash at 0; late-summer bleaches the soil to tan and burns the scrub brown, matching whitewash 1; volcanic is a caldera island with red-black soil, dark lava walls and a black sand harbour front. The geometry is identical in all four.',
  },
  edges: {
    type: 'choice', default: 'island', label: 'Edges', affects: 'geometry',
    options: ['island', 'tile'],
    describe: 'island cuts the block to an irregular floating landmass with sides that skirt down and stop, which is how one piece of ground is presented on its own. tile keeps the full square and forces the outer 4 m to the shared world field, so this block joins any other kit\'s terrain edge to edge with no crack. Switch to tile when you are laying more than one block, or laying this beside a Coast and Boardwalk, Pirate Cove or Coral Reef block, which share this kit\'s 4 m module and its sea level.',
  },
  res: {
    type: 'choice', default: 1, label: 'Detail', affects: 'geometry',
    options: [4, 2, 1, 0.5],
    describe: 'Metres per quad. 4 is coarse faceted ground on which a 4 m terrace cell is one quad and the risers become ramps; 2 is a mid read; 1 is the default and draws every 3 m terrace riser as a one-metre stone face, steep enough to read as a wall. A block is capped at 128 quads a side, so at Size 2 and above 0.5 coarsens to 1. Two blocks can only be joined at the SAME setting.',
  },
  span: {
    type: 'range', default: 2, min: 1, max: 4, step: 1, label: 'Size', affects: 'geometry',
    describe: 'How many 64 m chunks across the block is. 1 is a single 64 x 64 m chunk of the upper village and the ridge with the harbour just off its corner; 2 is 128 x 128 m and is the default, holding the bay, the harbour shelf round its head, the terraced hillside, the windmill ridge and the headland; 4 is 256 x 256 m and reaches the next headland along the coast. Size and detail share one triangle budget, so past 2 the vertex pitch coarsens to hold it. Any size joins any other, because the outer edge still lands on chunk lines and matches the shared world field there.',
  },
  relief: {
    type: 'range', default: 1, min: 0, max: 1.8, step: 0.05, label: 'Relief', affects: 'geometry',
    describe: 'Overall vertical exaggeration of what this kit adds over the shared world field: the climb of the hillside, the windmill crest, the headland and the harbour dredging. 0 leaves the bare shelving shore with only the harbour shelf levelled into it; 1 puts the ridge about 16 m above the quay, five storeys of terraces; 1.8 makes a steep caldera-rim village nearer 25 m high. The harbour shelf stays at exactly 1.2 m at any setting.',
  },
  harbour: {
    type: 'range', default: 1, min: 0, max: 1.6, step: 0.05, label: 'Harbour shelf', affects: 'geometry',
    describe: 'How completely the shore round the head of the bay is levelled to the kit\'s 1.2 m quay height, and how deep the basin in front of it is dredged. At 1 the shelf is dead flat at 1.2 m over a strip about 10 to 20 m deep following the bay, with a quay face dropping into water about 2.5 m deep, which is where the quay edge run, the slipway and the boathouse go and where a caique floats at y = 0. 0 leaves the natural shelving shore with no quay level and no basin; above 1 the basin is dug deeper.',
  },
  seaRim: {
    type: 'range', default: 1, min: 0.5, max: 1, step: 0.01, label: 'Open sea', affects: 'geometry',
    describe: 'Island edges only: how far the open sea runs out before the island ends. 1 carries the water out to the full irregular rim; lower values pull the rim in over open water, to the same wobbled outline shrunk to that fraction of its radius, so a harbour can end a few metres past its breakwater instead of in a wide lagoon. The new edge is one smooth curve, and it closes over any arm of water that runs out beside a spit of land rather than leaving it as a channel, so a spit ends with dry ground down its sides. Land and shore are never cut, and tile edges ignore it.',
  },
  hill: {
    type: 'range', default: 1, min: 0, max: 1.6, step: 0.05, label: 'Hillside', affects: 'geometry',
    describe: 'How steeply the hillside climbs behind the harbour. The shared field rises about 6 m across the village; at 1 this multiplies that climb by 2.5 so the slope from the harbour shelf to the ridge gains about 14 m, which is five 3 m terrace storeys for the white cubes to stack up; 0 leaves the natural slope and the village almost flat; 1.6 is a cliff-hung village. It works on the land above the harbour shelf only.',
  },
  ridge: {
    type: 'range', default: 1, min: 0, max: 1.6, step: 0.05, label: 'Windmill ridge', affects: 'geometry',
    describe: 'Height of the crest along the top of the hillside where the windmills stand: a rounded rise of about 2.4 m at 1 along the line the hill tops out, with the ground falling away gently behind it, so the mills and the chapel up there stand against the sky in the harbour shot rather than against more hill. 0 lets the hill keep climbing to the block edge with no crest.',
  },
  headland: {
    type: 'range', default: 1, min: 0, max: 1.6, step: 0.05, label: 'Rocky headland', affects: 'geometry',
    describe: 'Height of the bare limestone arm running out from the hillside into the sea on one side of the bay: about 40 m long and 10 to 20 m wide, standing about 10 m at its root and 4 m at its tip at 1, with cliffed sides that paint as rock and a craggy top. It shelters the harbour, it is where the mole and the lighthouse are aimed from, and it is never terraced. It is placed once every 224 m of world on stretches of coast where the field has land to build it from. 0 removes it.',
  },
  terrace: {
    type: 'range', default: 1, min: 0, max: 1, step: 0.05, label: 'Terraces', affects: 'geometry',
    describe: 'How hard the land snaps to the kit\'s 3 m storey on the 4 m grid. At 1 every 4 x 4 m cell of the world grid above the waterline is one dead-level tread at 1.2 m plus a whole number of 3 m storeys, with a one-metre rubble retaining face down to the cell below, so a cube house, a lane paving tile, a stepped lane run or a terrace wall run lands flush on a level shelf with no lip. The harbour shelf is the lowest tread, at exactly 1.2 m, and its quay face follows the grid too. 0 is the smooth natural hillside. Values between pull the ground part way, which is not level, so use 0 or 1 under parts.',
  },
  pad: {
    type: 'range', default: 0, min: 0, max: 8, step: 1, label: 'Building plot', affects: 'geometry',
    describe: 'Levels one dead-flat plot measured in whole 4 m modules: 0 is none, 1 is a single cube house cell, 3 is a 12 x 12 m plot for the church and its court, 8 is a 32 x 32 m village square. It is FOUND on the hillside where a plot that size already sits on the fewest terrace levels, nearest the middle of the block, its edges on module lines, and set to a terrace level so it meets the treads around it without a lip. Kept out of the sea and away from the 4 m skirt, because flattening the seam would break the join for every neighbour.',
  },
  flatten: {
    type: 'range', default: 0, min: 0, max: 1, step: 0.05, label: 'Level clearing', affects: 'geometry',
    describe: 'Clears a LEVEL AREA IN THE MIDDLE of the block, and leaves the coast around it alone. The number is the size of that clearing: 0 is none, 0.5 is a circle roughly a third of the block across, 1 is as large as it can go without touching the edges. Its rim is soft. On this hillside it cuts through the terraces, so it is for laying the kit out flat rather than up the hill. The block edges are never touched at any setting.',
  },
  erosion: {
    type: 'range', default: 0, min: 0, max: 1, step: 0.05, label: 'Weathering', affects: 'geometry',
    describe: 'Ages the island after it is built: hollows wash out and smooth over while crests stay sharp, as on terraces abandoned for a century. It works on the treads too, so above about 0.2 they stop being level, which is right for ruins and wrong under parts. At 1 it moves the ground by about 3 m either way. The block edges are untouched at any setting.',
  },
  earth: {
    type: 'color', default: '#9a8270', label: 'Terrace soil',
    describe: 'Albedo of the worked terrace treads, the largest area on the hillside: the dusty, sun-greyed red-brown island soil the village and its plots stand on, muted so the white houses stay the brightest thing on it. One flat matte tone per face, on the level treads only: the risers are rubble.',
  },
  scrub: {
    type: 'color', default: '#5a6b38', label: 'Phrygana scrub',
    describe: 'Albedo of the low thyme and spurge scrub on abandoned terraces, the windmill ridge and the top of the headland. It comes in broad patches over the treads, so the hillside reads as worked and overgrown terraces side by side rather than as one tone.',
  },
  rubble: {
    type: 'color', default: '#a7a5a1', label: 'Rubble walls',
    describe: 'Albedo of every terrace riser and the quay face: the dry-stone retaining walls between treads, in the same grey stone as the kit\'s terrace wall run. It is what makes the hillside read as a flight of terraces from the harbour.',
  },
  rock: {
    type: 'color', default: '#888782', label: 'Limestone',
    describe: 'Albedo of the bare rock of the headland, of any natural face steeper than 40 degrees, and of the whole cut side of the block in island mode.',
  },
  waterfront: {
    type: 'color', default: '#beb39f', label: 'Waterfront',
    describe: 'Albedo of the level 1.2 m shelf round the head of the bay: pale packed grit, close to the colour of the stone, along the waterfront where the quay, the taverna tables and the boats hauled up on the slipway stand.',
  },
  seabed: {
    type: 'color', default: '#8e8572', label: 'Seabed',
    describe: 'Albedo of the ground under the water: the dredged harbour basin and the sea shelf beyond it, seen through the sea surface.',
  },
  sea: {
    type: 'color', default: '#4678a8', label: 'Sea',
    describe: 'Albedo of the sea surface, a separate flat mesh at y = 0, the same level every other kit\'s water uses and the waterline the kit\'s boats are built on.',
  },
};

/* ------------------------------------------------------------------ helpers */

const SEA = 0;           // world sea level, shared with every coastal kit
const QUAY = 1.2;        // the kit's quay, mole, slipway and boathouse floor height
const STOREY = 3;        // terrace step, and the kit's storey
const MODULE = 4;        // the kit's plan grid
const TREAD_BIAS = 0.2; // share of a storey the tread rounding leans toward cutting

/* THE SHORE PROFILE, in metres of the shared field b.
 *
 * Between SHELF_LO and SHELF_HI the ground is levelled to the quay height. The
 * field's own gradient round the bay is about 1 m of b per 3 to 6 m of plan, so
 * 1.9 of b is a waterfront 6 to 12 m deep: the quay edge, a row of taverna tables
 * and the boathouse, and then the hill. The first cut ran it to 2.4 and the
 * shelf came back as a flat sand apron a fifth of the block, an L of beach with
 * the village pushed off into one corner. Below SHELF_LO the shelf lets go over
 * QUAY_FACE and the basin takes over, which is the quay face. */
const SHELF_LO = 0.2, SHELF_HI = 1.6, QUAY_FACE = 0.5;
const BASIN_LO = -6.5;   // the dredged basin rejoins the natural sea shelf here
const DREDGE = 2.2;      // metres the basin is dug below the field at the quay, at 1

/* THE HILLSIDE is CONVEX: from the shelf to HILL_LO it climbs at LOWER_RATE of
 * the field's own rate, and from there to the ridge (1 + HILL_GAIN) times as
 * fast. That is how a Cycladic village sits — a gentle lower town along the
 * waterfront, the houses stacking tighter as the slope steepens toward the
 * windmills — and it is also what holds the median relief on zero: the lower
 * hill stays at or just under the field it was cut from, so the kit only
 * stands ground up where the village actually climbs. A straight 2x climb from
 * the shelf put the median at +2.3 m, a raised plateau with terraces on it. */
const HILL_LO = 4.4, HILL_GAIN = 1.6, LOWER_RATE = 0.75;

/* THE RIDGE line, in b. Picked against the default block's island: its far rim
 * sits at about b 8.5 to 10, so a crest at 7.6 runs across the back of the
 * island with a fall behind it before the edge. At 8.2 the crest landed ON the
 * rim and the island ended in a flat top with no skyline. */
const RIDGE_B = 7.6, RIDGE_W = 1.5, RIDGE_H = 3.0, RIDGE_BACK = 4.5;

/* THE HEADLAND is placed on a world lattice, because a rocky arm enclosing a
 * harbour is not a contour of noise: it has a root on the hill, a direction (down
 * the field's own fall, so it runs out into the sea at right angles to the
 * coast rather than along it) and a tip. The phase puts one on the west side of
 * the default block's bay. 224 m between sites means a neighbouring block gets
 * open coast before the next. */
const HEAD_PERIOD = 224, HEAD_X = -546, HEAD_Z = 830;
const HEAD_LEN = 42, HEAD_ROOT = 10, HEAD_TIP = 4, HEAD_HW0 = 10, HEAD_HW1 = 5;

/** The headland site nearest a point, cached per lattice cell and seed. */
const _heads = new Map();
function headSite(x, z, c) {
  const i = Math.round((x - HEAD_X) / HEAD_PERIOD), j = Math.round((z - HEAD_Z) / HEAD_PERIOD);
  const key = c.seed + ':' + i + ':' + j;
  let s = _heads.get(key);
  if (s !== undefined) return s;
  const px = HEAD_X + i * HEAD_PERIOD, pz = HEAD_Z + j * HEAD_PERIOD;
  const b = c.baseHeight(px, pz, c.seed);
  // Downhill of the field, read over 8 m so the bearing is the coast's and not a facet's.
  const e = 8;
  const gx = c.baseHeight(px + e, pz, c.seed) - c.baseHeight(px - e, pz, c.seed);
  const gz = c.baseHeight(px, pz + e, c.seed) - c.baseHeight(px, pz - e, c.seed);
  const L = Math.sqrt(gx * gx + gz * gz) || 1;
  /* Only where there is land to build an arm out of and sea to run it into:
   * a root on dry ground near the coast. Elsewhere the site is empty. */
  const live = b > 1.5 && b < 9 ? 1 : 0;
  s = { x: px, z: pz, b, dx: -gx / L, dz: -gz / L, live };
  _heads.set(key, s);
  return s;
}

/** One-slot memo of the shared field: every feature asks for b at the same
 *  point in turn. Keyed by position and seed only, so no knob value is cached. */
let _sx = NaN, _sz = NaN, _ss = NaN, _sb = 0;
function fieldAt(x, z, c) {
  if (x === _sx && z === _sz && c.seed === _ss) return _sb;
  _sx = x; _sz = z; _ss = c.seed;
  _sb = c.baseHeight(x, z, c.seed);
  return _sb;
}

/* ------------------------------------------------------- the island's rim */

/* THE ISLAND IS BUILT HERE, NOT BY THE CORE (kit judge, 2026-12-07). Ported from
 * Coast and Boardwalk, which took it from Campground & Lake, Halloween Night,
 * Airport, Countryside Railway and Nature & Forest.
 *
 * Four of the judge's six defects had one cause. The core keeps or drops whole
 * quads, so its outline was a 1 m staircase all the way round; it hangs a
 * vertical wall from every outline edge, so where a terrace vertex on the rim
 * had been lifted to the level of a cell OUTSIDE the island the wall stood up as
 * a thin grey blade along the west and north rim; it painted those walls in the
 * tread colour above them, so earth and grass ran down vertical faces; and its
 * sea was a sheet with a per-cell curtain hung under its edge, which read as a
 * striped glass wall. So the ground is built from the core's own heights, read
 * through heightAt() at the core's own vertex grid, clipped along one smooth
 * curve with a lip, a faceted rock bank and a shallow belly under it; the paint
 * is cut along each zone's own line; and the sea is clipped to the same curve,
 * with the bed rising to just under the surface over the last few metres inside
 * the rim so its cut edge is a hand's depth of water, not a wall.
 *
 * The curve is the same mask the core thresholds, read as a radius per bearing
 * (the OUTERMOST point the mask reaches, a hair past its zero line, closed round
 * the circle by a running maximum and then a running mean), so r = R(bearing)
 * never crosses itself. */
const OUT_NA = 720;
const OUT_MARGIN = 0.02;      // half-widths past the mask's zero line
/* Degrees the outline may run off the circle round the middle. 55 on the other
 * kits; steeper here, because the open-sea trim has to come in close beside the
 * boat-yard spit, and at 55 the wall it makes leaves a wedge of sea 8 m wide
 * along the spit's flank. */
const OUT_WALL = 70;
const TAU = Math.PI * 2;

function closeRing(src, w, op) {
  const out = new Float64Array(OUT_NA);
  for (let a = 0; a < OUT_NA; a++) {
    let v = op === 'max' ? -Infinity : op === 'min' ? Infinity : 0;
    for (let k = -w; k <= w; k++) {
      const s = src[(a + k + OUT_NA) % OUT_NA];
      v = op === 'max' ? Math.max(v, s) : op === 'min' ? Math.min(v, s) : v + s;
    }
    out[a] = op === 'mean' ? v / (2 * w + 1) : v;
  }
  return out;
}

/** The core's islandMask, before its clamp, in half-widths of the normalised block. */
const rimRaw = (u, v, seed) => 0.48 + fbm(u / 17, v / 17, (seed | 0) + 4241, 3) * 0.34;

const _rawOutlines = new Map();
function maskOutline(W, seed) {
  const key = `${W},${seed}`;
  let R = _rawOutlines.get(key);
  if (R) return R;
  const half = CHUNK / 2;
  const f = (u, v) => rimRaw(u, v, seed) - Math.hypot(u - half, v - half) / half + OUT_MARGIN;
  const raw = new Float64Array(OUT_NA);
  for (let a = 0; a < OUT_NA; a++) {
    const th = (a / OUT_NA) * TAU, ca = Math.cos(th), sa = Math.sin(th);
    const at = (r) => f(half + ca * r * half, half + sa * r * half);
    const rMax = 0.97 / Math.max(Math.abs(ca), Math.abs(sa));
    let r = rMax;
    while (r > 0.25 && at(r) < 0) r -= 0.01;
    let lo = r, hi = Math.min(rMax, r + 0.01);
    for (let k = 0; k < 16; k++) { const m = (lo + hi) / 2; if (at(m) >= 0) lo = m; else hi = m; }
    raw[a] = lo;
  }
  R = closeRing(raw, 10, 'max');
  _rawOutlines.set(key, R);
  return R;
}

/** The island's outline for a block of width W.
 *
 *  `trim(lx, lz)`, when given, is true at block-local open water the island may
 *  drop (the seaRim knob); each bearing stops at the first such point. `keep(lx,
 *  lz)` is true on land and shore, and the outline is never pulled in past the
 *  last of it on a bearing, plus KEEP_PAD metres: that is what guarantees the
 *  trim never cuts the ground anything stands on, a spit included. */
const KEEP_PAD = 2.5;
function outlineOf(W, seed, trim, keep) {
  const half = CHUNK / 2;
  let R = Float64Array.from(maskOutline(W, seed));
  let floor = null;
  if (trim) {
    const dr = 0.6 / (W / 2);                 // 0.6 m per step
    const pad = KEEP_PAD / (W / 2);
    floor = new Float64Array(OUT_NA);
    for (let a = 0; a < OUT_NA; a++) {
      const th = (a / OUT_NA) * TAU, ca = Math.cos(th), sa = Math.sin(th);
      let stop = -1, land = 0.25;
      for (let r = 0.2; r < R[a]; r += dr) {
        const lx = ((half + ca * r * half) * W) / CHUNK, lz = ((half + sa * r * half) * W) / CHUNK;
        if (keep(lx, lz)) land = r;
        else if (stop < 0 && trim(lx, lz)) stop = r;
      }
      floor[a] = Math.min(R[a], land + pad);
      if (stop >= 0) R[a] = Math.max(stop, 0.25);
    }
    /* A cut across open water is a chord, not a wobble: open it out first. Then
     * the land floor goes back under it, because opening it out is exactly what
     * would shave a narrow spit off. */
    R = closeRing(closeRing(R, 4, 'min'), 4, 'max');
    for (let a = 0; a < OUT_NA; a++) R[a] = Math.max(R[a], floor[a]);
  }
  R = closeRing(R, 6, 'mean');
  if (floor) for (let a = 0; a < OUT_NA; a++) R[a] = Math.max(R[a], floor[a]);
  /* NO WALL STEEPER THAN OUT_WALL off the circle, so the rim's bearing always
   * advances and the bank's facets, anchored only where it has, never stretch
   * into one long fan down the side of an inlet. Only ever pushed OUT. */
  const slope = Math.tan((OUT_WALL * Math.PI) / 180) * (TAU / OUT_NA);
  for (let pass = 0; pass < 3; pass++) {
    for (let a = 0; a < 2 * OUT_NA; a++) {
      const i = a % OUT_NA, prev = R[(i + OUT_NA - 1) % OUT_NA];
      R[i] = Math.max(R[i], prev * (1 - slope));
    }
    for (let a = 2 * OUT_NA - 1; a >= 0; a--) {
      const i = a % OUT_NA, next = R[(i + 1) % OUT_NA];
      R[i] = Math.max(R[i], next * (1 - slope));
    }
  }
  const Rat = (th) => {
    let q = (th / TAU) * OUT_NA;
    q -= Math.floor(q / OUT_NA) * OUT_NA;
    const a0 = Math.floor(q) % OUT_NA, fr = q - Math.floor(q);
    return R[a0] + (R[(a0 + 1) % OUT_NA] - R[a0]) * fr;
  };
  return {
    /** Metres INSIDE the outline at a block-local point, along its bearing. */
    inside: (lx, lz) => {
      const u = (lx * CHUNK) / W - half, v = (lz * CHUNK) / W - half;
      return (Rat(Math.atan2(v, u)) - Math.hypot(u, v) / half) * (W / 2);
    },
    /** Metres from the island's middle to the outline on a bearing. */
    radius: (th) => Rat(th) * (W / 2),
  };
}

const LIP_ROCK = 0.35;        // depth of the lip under the rim, before the bank leans in
const FACET = 2.6;            // metres of rim per bank facet
const BELLY = 0.17;           // the underside's sag at the middle, per metre of island radius
const KEEL = 0.6;             // the dark core: the inner share of the underside's radius
const MERGE = 4;              // quads per side of a merged open-water facet
const WET_EPS = 0.01;         // the water sheet never comes closer to the ground than this
const DEEP_FAN = 1.0;         // metres under the water past which a one-colour bed is fanned
const SEA_LIP = 5;            // metres inside the rim over which the bed rises to the shallows
const SEA_LIP_D = 0.22;       // and how far under the surface it stops

/**
 * The block's ground and water meshes, island or tile: the core's vertex grid,
 * clipped along the outline when it is an island, its paint CUT ALONG EACH ZONE'S
 * OWN LINE, and on an island a rock lip, a bank of two leaning courses of facets
 * and a faceted underside hanging from the slab floor. The ground is one closed
 * solid on an island, every edge shared by exactly two faces.
 *
 * Two things differ from the Coast and Boardwalk original, both for terraces:
 *  - STEEP IS DECIDED PER FACE from its own normal, and its colour by place
 *    (`steep(x, z)`): a riser between two treads is rubble, a natural face is
 *    rock. A terrace riser at 1 m pitch is one quad whose every vertex sits on a
 *    level tread, so a per-point zone would paint it in the tread's colour, which
 *    is the "earth painted down the risers" defect over again.
 *  - A zone may be a STAND-IN (`resolve`): the treads are worked soil or scrub
 *    per 4 m cell, and a cell line is a grid line, so the choice is made per face
 *    from its centroid rather than cut along the line (a cut there would leave a
 *    5 cm sliver of the neighbour's colour along every cell edge).
 *
 * THE WATER is built on the same grid triangles from a level grid laid out the
 * way the core lays its own (a swell on the level, a hair under it, one smoothing
 * pass), cut along the rim curve and along the line where it would come within
 * WET_EPS of the ground; a narrow curtain closes it down to the bed along the
 * rim, and whole MERGE x MERGE cells of open water become one facet.
 */
function buildGround(k) {
  const { t, W, ox, oz, seed, out, floorAt, zoneAt, cosSteep, steep, openGround, resolve, tone, blend, water } = k;
  const island = !!out;
  const R = t.res, NQ = Math.round(W / R), S = NQ + 1;
  const mx = ox + W / 2, mz = oz + W / 2;
  const H = (x, z) => t.heightAt(x, z);

  /* Signed metres inside the outline at every grid vertex, made ONE piece, and
   * no vertex within a fifth of a cell of the curve (a cut centimetres from a
   * vertex hangs a sliver of bank that shades as a bright line). */
  const Mv = new Float64Array(S * S).fill(1);
  if (island) {
    const EPS = 0.18 * R;
    for (let j = 0; j < S; j++) {
      for (let i = 0; i < S; i++) {
        const m = out.inside(i * R, j * R);
        Mv[j * S + i] = m >= EPS || m <= -EPS ? m : m >= 0 ? EPS : -EPS;
      }
    }
    const NB = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]];
    const flood = (q0, ok, seen) => {
      const st = [q0], list = [];
      seen[q0] = 1;
      while (st.length) {
        const q = st.pop();
        list.push(q);
        const i = q % S, j = (q - i) / S;
        for (const [a, b] of NB) {
          const ii = i + a, jj = j + b;
          if (ii < 0 || jj < 0 || ii >= S || jj >= S) continue;
          const d = jj * S + ii;
          if (!seen[d] && ok(d)) { seen[d] = 1; st.push(d); }
        }
      }
      return list;
    };
    const seaO = new Uint8Array(S * S);
    for (let e = 0; e < S; e++) {
      for (const q of [e, (S - 1) * S + e, e * S, e * S + S - 1]) if (!seaO[q] && Mv[q] < 0) flood(q, (d) => Mv[d] < 0, seaO);
    }
    for (let q = 0; q < S * S; q++) if (Mv[q] < 0 && !seaO[q]) Mv[q] = 1e-3;
    const seenI = new Uint8Array(S * S), pieces = [];
    for (let q = 0; q < S * S; q++) if (Mv[q] >= 0 && !seenI[q]) pieces.push(flood(q, (d) => Mv[d] >= 0, seenI));
    pieces.sort((a, b) => b.length - a.length);
    for (let n = 1; n < pieces.length; n++) for (const q of pieces[n]) Mv[q] = -1e-3;
  }

  const VX = [], VY = [], VZ = [];
  const addV = (x, y, z) => { VX.push(x); VY.push(y); VZ.push(z); return VX.length - 1; };
  const gridV = new Int32Array(S * S).fill(-1);
  const gv = (q) => {
    if (gridV[q] < 0) {
      const i = q % S, j = (q - i) / S, x = ox + i * R, z = oz + j * R;
      gridV[q] = addV(x, H(x, z), z);
    }
    return gridV[q];
  };
  const pin = (s) => (s < 0.05 ? 0.05 : s > 0.95 ? 0.95 : s);
  const KEY = 4194304;
  const ekey = (a, b) => (a < b ? a * KEY + b : b * KEY + a);
  const rimS = (lo, hi) => pin(Mv[lo] / (Mv[lo] - Mv[hi]));

  /* Clips one grid triangle (q0, q1, q2, in the core's winding) along the
   * outline. `V` maps a grid vertex to a mesh vertex, `C` an outline crossing on
   * a grid edge, and `emit` takes the kept triangles in the same winding. */
  const clipTri = (q0, q1, q2, V, C, emit) => {
    const q = [q0, q1, q2], inn = q.map((g) => Mv[g] >= 0);
    const n = inn[0] + inn[1] + inn[2];
    if (n === 0) return;
    if (n === 3) { emit(V(q0), V(q1), V(q2)); return; }
    const odd = inn[1] === inn[2] ? 0 : inn[0] === inn[2] ? 1 : 2;   // the corner on its own
    const L = q[odd], B = q[(odd + 1) % 3], Cq = q[(odd + 2) % 3];
    const P = C(L, B), Q = C(L, Cq);
    if (n === 1) { emit(V(L), P, Q); return; }
    const b = V(B), c = V(Cq);
    if (plan2(P, c) <= plan2(b, Q)) { emit(P, b, c); emit(P, c, Q); } else { emit(P, b, Q); emit(b, c, Q); }
  };
  const rimCuts = new Map();
  const rimCut = (qa, qb) => {
    const lo = qa < qb ? qa : qb, hi = qa < qb ? qb : qa;
    const kk = lo * S * S + hi;
    let v = rimCuts.get(kk);
    if (v === undefined) {
      const s = rimS(lo, hi);
      const a = gv(lo), b = gv(hi);
      v = addV(VX[a] + (VX[b] - VX[a]) * s, VY[a] + (VY[b] - VY[a]) * s, VZ[a] + (VZ[b] - VZ[a]) * s);
      rimCuts.set(kk, v);
    }
    return v;
  };
  const plan2 = (p, q) => (VX[p] - VX[q]) ** 2 + (VZ[p] - VZ[q]) ** 2;

  /* ZONES, by colour VALUE: the paint hands back the same few arrays. */
  const ZC = [], zid = new Map(), zval = new Map();
  const idOf = (c) => {
    let z = zid.get(c);
    if (z === undefined) {
      const key = c.join();
      z = zval.get(key);
      if (z === undefined) { z = ZC.length; ZC.push(c); zval.set(key, z); }
      zid.set(c, z);
    }
    return z;
  };
  const VZN = [];
  const zoneV = (v) => {
    let z = VZN[v];
    if (z === undefined) { z = idOf(zoneAt(VX[v], VZ[v], VY[v])); VZN[v] = z; }
    return z;
  };
  /* THE WATER LEVEL on the grid, laid out the way the core lays its own: a swell
   * on the level, a hair under it, one smoothing pass. */
  const wl = water ? new Float64Array(S * S) : null;
  if (water) {
    for (let j = 0; j < S; j++) {
      for (let i = 0; i < S; i++) {
        const x = ox + i * R, z = oz + j * R;
        wl[j * S + i] = water.levelAt(x, z)
          + (fbm(x / water.swellScale, z / water.swellScale, seed + 9091, 2) - 0.5) * 2 * water.swell - water.drop;
      }
    }
    const sm = wl.slice();
    for (let j = 0; j < S; j++) {
      for (let i = 0; i < S; i++) {
        let sum = wl[j * S + i], n = 1;
        for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
          if (a < 0 || b < 0 || a >= S || b >= S) continue;
          sum += wl[b * S + a]; n++;
        }
        sm[j * S + i] = sum / n;
      }
    }
    wl.set(sm);
  }

  const base = [];
  /* THE DEEP BED IS FANNED. Out in the sea, more than DEEP_FAN under the water
   * and one colour, a MERGE x MERGE cell of the grid becomes a fan of its own
   * boundary vertices round its middle one: half the triangles, the same vertices
   * on every edge (so no T-junction and the island stays closed), and a bed that
   * departs from the core's by centimetres under a metre of translucent water. */
  const fanned = new Uint8Array(NQ * NQ);
  if (water && R <= 1) {
    for (let J0 = 0; J0 + MERGE <= NQ; J0 += MERGE) {
      for (let I0 = 0; I0 + MERGE <= NQ; I0 += MERGE) {
        let ok = true, zone0 = -1;
        for (let j = J0; j <= J0 + MERGE && ok; j++) {
          for (let i = I0; i <= I0 + MERGE && ok; i++) {
            const q = j * S + i;
            if (Mv[q] < 0.5 || wl[q] - VY[gv(q)] < DEEP_FAN) { ok = false; break; }
            const zq = zoneV(gv(q));
            if (zone0 < 0) zone0 = zq; else if (zq !== zone0) ok = false;
          }
        }
        if (!ok) continue;
        const ring = [];
        for (let j = J0; j < J0 + MERGE; j++) ring.push(j * S + I0);
        for (let i = I0; i < I0 + MERGE; i++) ring.push((J0 + MERGE) * S + i);
        for (let j = J0 + MERGE; j > J0; j--) ring.push(j * S + I0 + MERGE);
        for (let i = I0 + MERGE; i > I0; i--) ring.push(J0 * S + i);
        const C = gv((J0 + MERGE / 2) * S + I0 + MERGE / 2);
        for (let k = 0; k < ring.length; k++) base.push(gv(ring[k]), gv(ring[(k + 1) % ring.length]), C);
        for (let j = J0; j < J0 + MERGE; j++) for (let i = I0; i < I0 + MERGE; i++) fanned[j * NQ + i] = 1;
      }
    }
  }
  /* EACH QUAD FOLDS ALONG THE DIAGONAL THE GROUND DOES: the one whose midpoint
   * lies nearer the ground's own height at the quad's middle. On a level tread
   * either does; at a terrace corner this keeps the riser one plane. Both
   * triangles keep the core's winding and the quad's outer edges are the grid's,
   * so the island still closes; the water below folds the same way. */
  const foldAC = new Uint8Array(NQ * NQ);
  for (let j = 0; j < NQ; j++) {
    for (let i = 0; i < NQ; i++) {
      const a = j * S + i, b = a + S, c = a + S + 1, d = a + 1;
      if (Math.max(Mv[a], Mv[b], Mv[c], Mv[d]) < 0) continue;
      const m = H(ox + (i + 0.5) * R, oz + (j + 0.5) * R);
      const ac = (VY[gv(a)] + VY[gv(c)]) / 2, bd = (VY[gv(b)] + VY[gv(d)]) / 2;
      foldAC[j * NQ + i] = Math.abs(m - ac) <= Math.abs(m - bd) ? 1 : 0;
    }
  }
  const quadTris = (i, j) => {
    const a = j * S + i, b = a + S, c = a + S + 1, d = a + 1;
    return foldAC[j * NQ + i] ? [[a, b, c], [a, c, d]] : [[a, b, d], [b, c, d]];
  };
  for (let j = 0; j < NQ; j++) {
    for (let i = 0; i < NQ; i++) {
      const a = j * S + i, b = a + S, c = a + S + 1, d = a + 1;
      if (fanned[j * NQ + i] || Math.max(Mv[a], Mv[b], Mv[c], Mv[d]) < 0) continue;
      const emit = (p, q, r) => base.push(p, q, r);
      for (const [q0, q1, q2] of quadTris(i, j)) clipTri(q0, q1, q2, gv, rimCut, emit);
    }
  }

  /* Where along an edge the zone changes: where the near end's zone stops,
   * averaged with where the far end's starts, so a third zone too thin to hold a
   * vertex of its own is split between its neighbours rather than lost. Always
   * walked from the lower index, so both faces get one answer. */
  const paintCuts = new Map();
  const cutEdge = (a, b) => {
    const kk = ekey(a, b);
    let v = paintCuts.get(kk);
    if (v !== undefined) return v;
    const lo = a < b ? a : b, hi = a < b ? b : a;
    const za = zoneV(lo), zb = zoneV(hi);
    const dx = VX[hi] - VX[lo], dy = VY[hi] - VY[lo], dz = VZ[hi] - VZ[lo];
    const at = (s) => idOf(zoneAt(VX[lo] + dx * s, VZ[lo] + dz * s, VY[lo] + dy * s));
    let l = 0, h = 1;
    for (let it = 0; it < 10; it++) { const m = (l + h) / 2; if (at(m) === za) l = m; else h = m; }
    const s1 = (l + h) / 2;
    l = 0; h = 1;
    for (let it = 0; it < 10; it++) { const m = (l + h) / 2; if (at(m) === zb) h = m; else l = m; }
    const s = pin((s1 + (l + h) / 2) / 2);
    v = addV(VX[lo] + dx * s, VY[lo] + dy * s, VZ[lo] + dz * s);
    paintCuts.set(kk, v);
    return v;
  };

  const FT = [], FC = [];
  const d2 = (a, b) => (VX[a] - VX[b]) ** 2 + (VY[a] - VY[b]) ** 2 + (VZ[a] - VZ[b]) ** 2;
  const put = (a, b, c, col) => {
    FT.push(a, b, c);
    FC.push(resolve ? resolve(col, (VX[a] + VX[b] + VX[c]) / 3, (VZ[a] + VZ[b] + VZ[c]) / 3) : col);
  };
  for (let f = 0; f < base.length; f += 3) {
    const v0 = base[f], v1 = base[f + 1], v2 = base[f + 2];
    /* Steep is decided per FACE from its own normal, as the core does, and only
     * open ground (soil, scrub, the waterfront) gives way to it: a feature's own
     * hard paint (the headland's rock, the seabed) outranks it. */
    const ux = VX[v1] - VX[v0], uy = VY[v1] - VY[v0], uz = VZ[v1] - VZ[v0];
    const wx = VX[v2] - VX[v0], wy = VY[v2] - VY[v0], wz = VZ[v2] - VZ[v0];
    const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
    const st = ny / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1) < cosSteep;
    const stc = st ? (typeof steep === 'function'
      ? steep((VX[v0] + VX[v1] + VX[v2]) / 3, (VZ[v0] + VZ[v1] + VZ[v2]) / 3) : steep) : null;
    const colOf = (z) => (st && openGround.has(ZC[z]) ? stc : ZC[z]);
    const putC = (a, b, c, z) => put(a, b, c, colOf(z));
    const putQuadC = (a, b, c, d, z) => {
      if (d2(a, c) <= d2(b, d)) { putC(a, b, c, z); putC(a, c, d, z); } else { putC(a, b, d, z); putC(b, c, d, z); }
    };
    const z0 = zoneV(v0), z1 = zoneV(v1), z2 = zoneV(v2);
    if (z0 === z1 && z1 === z2) { putC(v0, v1, v2, z0); continue; }
    if (z0 !== z1 && z1 !== z2 && z0 !== z2) {
      const p01 = cutEdge(v0, v1), p12 = cutEdge(v1, v2), p20 = cutEdge(v2, v0);
      const m = addV((VX[p01] + VX[p12] + VX[p20]) / 3, (VY[p01] + VY[p12] + VY[p20]) / 3, (VZ[p01] + VZ[p12] + VZ[p20]) / 3);
      putQuadC(v0, p01, m, p20, z0);
      putQuadC(v1, p12, m, p01, z1);
      putQuadC(v2, p20, m, p12, z2);
      continue;
    }
    const [L, B, C] = z1 === z2 ? [v0, v1, v2] : z0 === z2 ? [v1, v2, v0] : [v2, v0, v1];
    const P = cutEdge(L, B), Q = cutEdge(L, C);
    putC(L, P, Q, zoneV(L));
    putQuadC(P, B, C, Q, zoneV(B));
  }

  /* Neighbour blending (`blend` in the core), the same half-weight mix toward
   * the neighbour's tone at the mirrored point, done here because the core's
   * own pass never sees these faces. */
  const blendW = blend ? (blend.width ?? 14) : 0;
  if (blendW > 0) {
    for (let f = 0; f < FC.length; f++) {
      const a = FT[3 * f], b = FT[3 * f + 1], c = FT[3 * f + 2];
      const wx = (VX[a] + VX[b] + VX[c]) / 3, wz = (VZ[a] + VZ[b] + VZ[c]) / 3;
      const lx = wx - ox, lz = wz - oz;
      let col = FC[f];
      for (const [side, d, qx, qz] of [
        ['west', lx, 2 * ox - wx, wz], ['east', W - lx, 2 * (ox + W) - wx, wz],
        ['north', lz, wx, 2 * oz - wz], ['south', W - lz, wx, 2 * (oz + W) - wz],
      ]) {
        const other = blend[side];
        if (!other || d >= blendW || d < 0) continue;
        const tc = typeof other === 'function' ? other(qx, qz) : other;
        if (!tc) continue;
        const w = 0.5 * smooth(1 - d / blendW);
        col = [col[0] + (tc[0] - col[0]) * w, col[1] + (tc[1] - col[1]) * w, col[2] + (tc[2] - col[2]) * w];
      }
      FC[f] = col;
    }
  }
  const topN = FC.length;

  if (island) {
    const faceTo = (a, b, c, col, hx, hy, hz) => {
      const ux = VX[b] - VX[a], uy = VY[b] - VY[a], uz = VZ[b] - VZ[a];
      const wx = VX[c] - VX[a], wy = VY[c] - VY[a], wz = VZ[c] - VZ[a];
      const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
      if (nx * hx + ny * hy + nz * hz < 0) FT.push(a, c, b); else FT.push(a, b, c);
      FC.push(col);
    };

    /* THE RIM: the top's edges no other top face shares, chained into one loop
     * turned so the bearing about the middle increases along it. */
    const EK = 2097152;
    const dirE = new Set();
    for (let f = 0; f < topN; f++) for (let e = 0; e < 3; e++) dirE.add(FT[3 * f + e] * EK + FT[3 * f + ((e + 1) % 3)]);
    const nextV = new Map(), edgeCol = new Map();
    for (let f = 0; f < topN; f++) {
      for (let e = 0; e < 3; e++) {
        const u = FT[3 * f + e], v = FT[3 * f + ((e + 1) % 3)];
        if (dirE.has(v * EK + u)) continue;
        nextV.set(u, v);
        edgeCol.set(u, FC[f]);
      }
    }
    let loop = [];
    {
      const start = nextV.keys().next().value;
      let v = start;
      do { loop.push(v); v = nextV.get(v); } while (v !== start && loop.length <= nextV.size);
    }
    const segCol = (a, b) => (nextV.get(a) === b ? edgeCol.get(a) : edgeCol.get(b));
    const ang = (v) => Math.atan2(VZ[v] - mz, VX[v] - mx);
    const wrap = (d) => (d > Math.PI ? d - TAU : d < -Math.PI ? d + TAU : d);
    {
      let turn = 0;
      for (let i = 0; i < loop.length; i++) turn += wrap(ang(loop[(i + 1) % loop.length]) - ang(loop[i]));
      if (turn < 0) loop = loop.reverse();
    }
    const nL = loop.length;
    const rim = (i) => loop[((i % nL) + nL) % nL];
    const outAt = (i, w = 2) => {
      const a = rim(i - w), b = rim(i + w);
      const tx = VX[b] - VX[a], tz = VZ[b] - VZ[a], l = Math.hypot(tx, tz) || 1;
      return [tz / l, -tx / l];
    };

    /* ANCHORS: one bank facet per FACET metres of rim, taken only where the
     * bearing has passed every rim vertex before it. */
    const beta = new Float64Array(nL + 1), arc = new Float64Array(nL + 1);
    beta[0] = ang(rim(0));
    for (let i = 1; i <= nL; i++) {
      const a = rim(i - 1), b = rim(i);
      beta[i] = beta[i - 1] + wrap(ang(b) - ang(a));
      arc[i] = arc[i - 1] + Math.hypot(VX[b] - VX[a], VZ[b] - VZ[a]);
    }
    const SP = Math.max(FACET, 1.2 * R);
    const anc = [0];
    {
      let best = beta[0], last = 0;
      for (let i = 1; i < nL; i++) {
        if (beta[i] <= best) continue;
        best = beta[i];
        if (arc[i] - arc[last] < SP) continue;
        if (arc[nL] - arc[i] < 0.6 * SP || beta[nL] - beta[i] < 0.02) break;
        anc.push(i);
        last = i;
      }
    }
    const Nc = anc.length;
    const spanEnd = (k) => (k + 1 < Nc ? anc[k + 1] : nL);
    const spanMid = (k) => anc[k] + Math.floor((spanEnd(k) - anc[k] + 1) / 2);
    const hj = (k, salt) => hash2(Math.round(beta[anc[k]] * 1000), salt, seed + 811);

    /* THE LIP: the top layer, LIP_ROCK deep under the rim. ROCK on land, never the
     * tread colour (earth or grass carried down the side was one of the judge's
     * defects); under the sea it is the bed's own colour, seen through the water.
     * Its foot runs STRAIGHT from anchor to anchor so each bank facet is one
     * plane. */
    const lipAt = (v) => VY[v] - Math.min(LIP_ROCK, 0.35 * (VY[v] - floorAt(VX[v], VZ[v])));
    const lip = new Array(nL);
    for (let k = 0; k < Nc; k++) {
      const s = anc[k], e = spanEnd(k), a = rim(s), b = rim(e);
      const ya = lipAt(a), yb = lipAt(b), run = arc[e] - arc[s] || 1;
      for (let i = s; i < e; i++) {
        const f = (arc[i] - arc[s]) / run;
        /* Never OUTSIDE its own rim vertex: on a hollow stretch of rim the chord
         * runs outside the curve, and the lip would lean out past the edge. */
        let fx = VX[a] + (VX[b] - VX[a]) * f, fz = VZ[a] + (VZ[b] - VZ[a]) * f;
        const rv = rim(i), [nx, nz] = outAt(i);
        const over = (fx - VX[rv]) * nx + (fz - VZ[rv]) * nz;
        if (over > 0) { fx -= nx * over; fz -= nz * over; }
        lip[i] = addV(fx, Math.min(ya + (yb - ya) * f, VY[rv] - 0.1), fz);
      }
    }
    const Lp = (i) => lip[((i % nL) + nL) % nL];
    for (let i = 0; i < nL; i++) {
      const a = rim(i), b = rim(i + 1);
      const hx = VZ[b] - VZ[a], hz = -(VX[b] - VX[a]);
      const col = tone.lip ? tone.lip(segCol(a, b)) : segCol(a, b);
      faceTo(a, Lp(i), Lp(i + 1), col, hx, 0, hz);
      faceTo(a, Lp(i + 1), b, col, hx, 0, hz);
    }

    /* THE BANK, two courses of big leaning facets down to the slab floor. */
    const R2 = [], R2in = [];
    for (let k = 0; k < Nc; k++) {
      const i = anc[k], A = rim(i);
      const [nx, nz] = outAt(i);
      const inset = 0.45 + 0.45 * hj(k, 1);
      const x = VX[A] - nx * inset, z = VZ[A] - nz * inset;
      let lo = Infinity, hi = -Infinity;
      for (let q = spanMid((k + Nc - 1) % Nc) - (k === 0 ? nL : 0); q <= spanMid(k); q++) {
        lo = Math.min(lo, VY[Lp(q)]);
        hi = Math.max(hi, VY[Lp(q)]);
      }
      const fl = floorAt(x, z);
      let y = fl + (lo - fl) * (0.36 + 0.24 * hj(k, 2));
      y = Math.min(y, lo - 0.12 - (hi - lo), H(x, z) - 0.3);
      R2.push(addV(x, y, z));
      R2in.push(inset);
    }
    const phi = [], R3 = [], rho3 = [];
    const rad = (v) => Math.hypot(VX[v] - mx, VZ[v] - mz);
    for (let k = 0; k < Nc; k++) {
      const a = (beta[anc[k]] + beta[spanEnd(k)]) / 2;
      const r = Math.min(out.radius(a) - (R2in[k] + R2in[(k + 1) % Nc]) / 2, rad(R2[k]), rad(R2[(k + 1) % Nc]))
        - (0.7 + 0.9 * hj(k, 3));
      const x = mx + Math.cos(a) * r, z = mz + Math.sin(a) * r;
      let y = floorAt(x, z) - 0.3 * hj(k, 4);
      y = Math.min(y, VY[R2[k]] - 0.15, VY[R2[(k + 1) % Nc]] - 0.15, H(x, z) - 0.5);
      phi.push(a);
      rho3.push(r);
      R3.push(addV(x, y, z));
    }
    for (let k = 0; k < Nc; k++) {
      const s = anc[k], e = spanEnd(k), m = spanMid(k);
      const A2 = R2[k], B2 = R2[(k + 1) % Nc];
      const [hx, hz] = outAt(m, 3);
      for (let i = s; i < m; i++) faceTo(Lp(i), Lp(i + 1), A2, tone.skirt, hx, -0.3, hz);
      for (let i = m; i < e; i++) faceTo(Lp(i), Lp(i + 1), B2, tone.skirt, hx, -0.3, hz);
      faceTo(Lp(m), B2, A2, tone.skirt, hx, -0.3, hz);
      const ca = Math.cos(phi[k]), sa = Math.sin(phi[k]);
      faceTo(A2, B2, R3[k], tone.deep, ca, -0.6, sa);
      const C3 = R3[(k + 1) % Nc];
      const nb = (phi[k] + phi[(k + 1) % Nc] + (k + 1 === Nc ? TAU : 0)) / 2;
      faceTo(R3[k], B2, C3, tone.deep, Math.cos(nb), -0.6, Math.sin(nb));
    }

    /* THE UNDERSIDE, a shallow faceted belly hanging from the slab floor. */
    const rhoAt = (a) => {
      let rel = a - phi[0];
      rel -= Math.floor(rel / TAU) * TAU;
      let k = 0;
      while (k + 1 < Nc && phi[k + 1] - phi[0] <= rel) k++;
      const a0 = phi[k] - phi[0], a1 = k + 1 < Nc ? phi[k + 1] - phi[0] : TAU;
      const r0 = rho3[k], r1 = rho3[(k + 1) % Nc];
      return r0 + (r1 - r0) * ((rel - a0) / Math.max(1e-9, a1 - a0));
    };
    let rmean = 0;
    for (const r of rho3) rmean += r / Nc;
    const sag = BELLY * rmean;
    const cen = (a, b, c) => [(VX[a] + VX[b] + VX[c]) / 3, (VZ[a] + VZ[b] + VZ[c]) / 3];
    const under = (a, b, c, fr) => {
      const [x, z] = cen(a, b, c);
      return fr - 0.24 * (fbm(x / 6.5, z / 6.5, seed + 2311, 2) - 0.5) < 1 - KEEL ? tone.keel : tone.under;
    };
    const zip = (A, aA, B, aB, fr) => {
      const nA = A.length, nB = B.length, b0 = aA[0];
      const rel = (a) => { const r = (a - b0) % TAU; return r < 0 ? r + TAU : r; };
      const rA = aA.map(rel), rB0 = aB.map(rel);
      let s0 = 0;
      for (let m = 1; m < nB; m++) if (rB0[m] < rB0[s0]) s0 = m;
      const Bs = [], rB = [];
      for (let m = 0; m < nB; m++) { Bs.push(B[(s0 + m) % nB]); rB.push(rB0[(s0 + m) % nB]); }
      let i = 0, j = 0;
      while (i < nA || j < nB) {
        const an = i < nA ? (i + 1 < nA ? rA[i + 1] : TAU) : Infinity;
        const bn = j < nB ? (j + 1 < nB ? rB[j + 1] : rB[0] + TAU) : Infinity;
        if (an <= bn) {
          const a = A[i % nA], b = A[(i + 1) % nA], c = Bs[j % nB];
          faceTo(a, b, c, under(a, b, c, fr), 0, -1, 0);
          i++;
        } else {
          const a = A[i % nA], b = Bs[(j + 1) % nB], c = Bs[j % nB];
          faceTo(a, b, c, under(a, b, c, fr), 0, -1, 0);
          j++;
        }
      }
    };
    const J = Math.max(3, Math.min(12, Math.round(rmean / 6)));
    let ringV = R3, ringA = phi, frOut = 1;
    for (let j = 1; j <= J; j++) {
      const fr = 1 - j / (J + 0.7);
      const n = Math.max(6, Math.round(Nc * fr * 0.7));
      const V = [], A = [];
      for (let m = 0; m < n; m++) {
        const h1 = hash2(j * 4099 + m, 31, seed + 977), h2 = hash2(j * 4099 + m, 37, seed + 977), h3 = hash2(j * 4099 + m, 41, seed + 977);
        const a = phi[0] + (TAU * (m + 0.5 * (j % 2) + 0.3 * (h1 - 0.5))) / n;
        const r = fr * rhoAt(a) * (1 + 0.08 * (h2 - 0.5));
        const x = mx + Math.cos(a) * r, z = mz + Math.sin(a) * r;
        const y = Math.min(floorAt(x, z) - sag * (1 - fr * fr) - 0.5 * (h3 - 0.5) * Math.sqrt(sag), H(x, z) - 0.6);
        V.push(addV(x, y, z));
        A.push(a);
      }
      zip(ringV, ringA, V, A, (frOut + fr) / 2);
      ringV = V;
      ringA = A;
      frOut = fr;
    }
    {
      const c = addV(mx, Math.min(floorAt(mx, mz) - sag * 1.04, H(mx, mz) - 0.6), mz);
      for (let m = 0; m < ringV.length; m++) {
        const a = ringV[m], b = ringV[(m + 1) % ringV.length];
        faceTo(a, b, c, under(a, b, c, frOut / 2), 0, -1, 0);
      }
    }

    /* ONE WINDING, walked out from the top: each face takes its winding from
     * the face it was reached across. */
    const across = new Map();
    for (let f = 0; f < FC.length; f++) {
      for (let e = 0; e < 3; e++) {
        const kk = ekey(FT[3 * f + e], FT[3 * f + ((e + 1) % 3)]);
        const o = across.get(kk);
        if (o) o.push(f); else across.set(kk, [f]);
      }
    }
    const done = new Uint8Array(FC.length);
    const queue = [];
    for (let f = 0; f < topN; f++) { done[f] = 1; queue.push(f); }
    while (queue.length) {
      const f = queue.pop();
      for (let e = 0; e < 3; e++) {
        const u = FT[3 * f + e], v = FT[3 * f + ((e + 1) % 3)];
        for (const g of across.get(ekey(u, v))) {
          if (done[g]) continue;
          done[g] = 1;
          queue.push(g);
          const a = FT[3 * g], b = FT[3 * g + 1], c = FT[3 * g + 2];
          if ((a === u && b === v) || (b === u && c === v) || (c === u && a === v)) {
            FT[3 * g + 1] = c;
            FT[3 * g + 2] = b;
          }
        }
      }
    }
  }

  const pos = new Float32Array(FC.length * 9), col = new Float32Array(FC.length * 9);
  for (let f = 0; f < FC.length; f++) {
    const c = FC[f];
    for (let e = 0; e < 3; e++) {
      const v = FT[3 * f + e], o9 = f * 9 + e * 3;
      pos[o9] = VX[v]; pos[o9 + 1] = VY[v]; pos[o9 + 2] = VZ[v];
      col[o9] = c[0]; col[o9 + 1] = c[1]; col[o9 + 2] = c[2];
    }
  }

  /* ------------------------------------------------------------ the water */
  const wPos = [];
  if (water) {
    const gy = (q) => VY[gv(q)];
    /* THE SHEET STOPS A CENTIMETRE SHORT OF THE GROUND. Over one grid triangle the
     * ground and the sheet are both planes, so the depth between them is linear
     * and the sheet can be cut along a straight line where that depth reaches
     * WET_EPS: the shore stays a smooth curve instead of a sheet lying millimetres
     * over the waterfront. Clipped the same way along the island's outline, so the
     * sheet ends on the rim curve. */
    const D = (q) => wl[q] - gy(q) - WET_EPS;
    const lerpP = (P, Q, t) => ({
      x: P.x + (Q.x - P.x) * t, z: P.z + (Q.z - P.z) * t, y: P.y + (Q.y - P.y) * t,
      g: P.g + (Q.g - P.g) * t, m: P.m + (Q.m - P.m) * t, d: P.d + (Q.d - P.d) * t, rim: false,
    });
    /* Sutherland-Hodgman on one linear function. An edge the clip itself makes
     * is flagged when it is the rim, so the curtain knows where to hang. */
    const clipPoly = (poly, key, rimFlag) => {
      const res = [];
      for (let i = 0; i < poly.length; i++) {
        const P = poly[i], Q = poly[(i + 1) % poly.length];
        const pi = P[key] >= 0, qi = Q[key] >= 0;
        if (pi) res.push(P);
        if (pi !== qi) {
          const I = lerpP(P, Q, P[key] / (P[key] - Q[key]));
          I.rim = pi ? rimFlag : P.rim;
          res.push(I);
        }
      }
      return res;
    };
    const node = (q) => {
      const i = q % S, j = (q - i) / S;
      return { x: ox + i * R, z: oz + j * R, y: wl[q], g: gy(q), m: Mv[q], d: D(q), rim: false };
    };
    const tri = (A, B, C) => wPos.push(A.x, A.y, A.z, B.x, B.y, B.z, C.x, C.y, C.z);
    /* The curtain: where the sheet ends on the rim it is closed down to the bed,
     * which the bed's rise at the rim (SEA_LIP) keeps to a hand's depth. */
    const curtain = (A, B, cx0, cz0) => {
      const a2 = { x: A.x, y: A.g, z: A.z }, b2 = { x: B.x, y: B.g, z: B.z };
      const hx = (A.x + B.x) / 2 - cx0, hz = (A.z + B.z) / 2 - cz0;
      const ux = a2.x - A.x, uy = a2.y - A.y, uz = a2.z - A.z, vx2 = b2.x - A.x, vy2 = b2.y - A.y, vz2 = b2.z - A.z;
      const nx = uy * vz2 - uz * vy2, nz = ux * vy2 - uy * vx2;
      if (nx * hx + nz * hz >= 0) { tri(A, a2, b2); tri(A, b2, B); } else { tri(A, b2, a2); tri(A, B, b2); }
    };
    const merged = new Uint8Array(NQ * NQ);
    for (let J0 = 0; J0 + MERGE <= NQ; J0 += MERGE) {
      for (let I0 = 0; I0 + MERGE <= NQ; I0 += MERGE) {
        let all = true;
        for (let j = J0; j <= J0 + MERGE && all; j++) {
          for (let i = I0; i <= I0 + MERGE && all; i++) if (Mv[j * S + i] < 0 || D(j * S + i) < 0.1) all = false;
        }
        if (!all) continue;
        for (let j = J0; j < J0 + MERGE; j++) for (let i = I0; i < I0 + MERGE; i++) merged[j * NQ + i] = 1;
        const a = node(J0 * S + I0), b = node((J0 + MERGE) * S + I0), c = node((J0 + MERGE) * S + I0 + MERGE), d = node(J0 * S + I0 + MERGE);
        tri(a, b, c);
        tri(a, c, d);
      }
    }
    for (let j = 0; j < NQ; j++) {
      for (let i = 0; i < NQ; i++) {
        if (merged[j * NQ + i]) continue;
        const a = j * S + i, b = a + S, c = a + S + 1, d = a + 1;
        if (Math.max(Mv[a], Mv[b], Mv[c], Mv[d]) < 0) continue;
        for (const [q0, q1, q2] of quadTris(i, j)) {
          if (Math.max(D(q0), D(q1), D(q2)) <= 0) continue;
          let poly = [node(q0), node(q1), node(q2)];
          if (island && Math.min(Mv[q0], Mv[q1], Mv[q2]) < 0) poly = clipPoly(poly, 'm', true);
          if (poly.length >= 3 && Math.min(...poly.map((v) => v.d)) < 0) poly = clipPoly(poly, 'd', false);
          if (poly.length < 3) continue;
          for (let k = 1; k + 1 < poly.length; k++) tri(poly[0], poly[k], poly[k + 1]);
          let cx0 = 0, cz0 = 0;
          for (const v of poly) { cx0 += v.x / poly.length; cz0 += v.z / poly.length; }
          for (let k = 0; k < poly.length; k++) {
            const A = poly[k], B = poly[(k + 1) % poly.length];
            if (A.rim && (A.y > A.g + 0.01 || B.y > B.g + 0.01)) curtain(A, B, cx0, cz0);
          }
        }
      }
    }
  }
  const wp = new Float32Array(wPos);
  const wc = new Float32Array(wPos.length);
  if (water) for (let k = 0; k < wc.length; k += 3) { wc[k] = water.color[0]; wc[k + 1] = water.color[1]; wc[k + 2] = water.color[2]; }
  return { positions: pos, colors: col, waterPositions: wp, waterColors: wc };
}

/* -------------------------------------------------------------- the factory */

export function createAsset(o = {}) {
  const p = {};
  for (const k of Object.keys(params)) p[k] = o[k] !== undefined ? o[k] : params[k].default;
  // A colorway sets the zones the caller did not name, so picking a season and
  // then overriding one colour both work.
  const cw = COLORWAYS[p.colorway] ?? COLORWAYS['high-summer'];
  for (const z of ZONES) if (o[z] === undefined) p[z] = cw[z];

  // Vertex colour is LINEAR; the hex above is sRGB. THREE.Color converts on
  // construction, so read .r/.g/.b and never convert again.
  const rgb = (hex) => { const c = new THREE.Color(hex); return [c.r, c.g, c.b]; };

  /* THE DEFAULT BLOCK holds a natural bay, scanned for rather than guessed.
   * Every 128 m block within 12 chunks of the origin was tested inside the
   * island rim for three things at once: about a third of it under the sea, a
   * hill reaching b 7+ at its top tenth, and the uphill direction pointing AWAY
   * from the hero camera (which sits at +x +z), because the signature shot is
   * from the harbour looking up. Two blocks passed; this one has the coast
   * scooped into a bay with high ground on its west side, which is a harbour
   * and a headland already sketched by the field. */
  const cx = o.cx ?? -9, cz = o.cz ?? 12;
  const seed = o.seed ?? 1;
  const res = Number(p.res);
  const relief = Number(p.relief);
  const span = clampNum(Math.round(Number(p.span)), 1, 4);
  const W = CHUNK * span;
  const ox = cx * CHUNK, oz = cz * CHUNK;

  const kH = Number(p.harbour), kL = Number(p.hill), kR = Number(p.ridge);
  const kD = Number(p.headland), kT = Number(p.terrace);

  const G = HILL_GAIN * relief * kL;
  const D = DREDGE * relief * kH;
  const RH = RIDGE_H * relief * kR, RBK = RIDGE_BACK * Math.min(1, relief) * kR;
  const HS = relief * kD;

  /* A WIDER FADE THAN THE SKIRT. This kit stands the hill 10 m or more over the
   * shared field, and the core's skirt takes a kit's displacement to zero over
   * 4 m — a 10 m wall round a tile. So the landforms fade out over a margin
   * inside the skirt first, and the skirt only has to close the last of it. The
   * island rim sits well inside the margin, so the store shot never sees it. */
  const MARGIN = Math.min(14, W * 0.11);
  const marginW = (x, z) => {
    const lx = x - ox, lz = z - oz;
    const d = Math.min(lx, lz, W - lx, W - lz) - SKIRT;
    return smooth(clamp(d / MARGIN, 0, 1));
  };

  /* The shore profile as three displacements of b. */
  /* 1 across the shelf, falling to 0 down the quay face. Above the shelf it
   * stays 1 and the shelf's own offset (QUAY - SHELF_HI) is CARRIED up the
   * hill, which is what keeps the median relief on zero: the foot of the hill
   * sits a little below the field it was cut from and the top stands over it,
   * so the hill is the field TILTED about a pivot rather than lifted. */
  function shelfW(b) {
    if (b < SHELF_LO - QUAY_FACE) return 0;
    if (b < SHELF_LO) return smooth((b - (SHELF_LO - QUAY_FACE)) / QUAY_FACE);
    return 1;
  }
  function basinW(b) {
    if (b >= SHELF_LO) return 0;
    if (b >= SHELF_LO - QUAY_FACE) return 1 - shelfW(b);   // the quay face: lerp(b - D, quay, shelf)
    return smooth(clamp((b - BASIN_LO) / (SHELF_LO - QUAY_FACE - BASIN_LO), 0, 1));
  }
  const harbourD = (b) => Math.min(1, kH) * (QUAY - Math.min(b, SHELF_HI)) * shelfW(b) - D * basinW(b);
  /** A ramp with quadratic knees k wide, so the hill does not crease. */
  const sp = (s, k) => (s <= -k ? 0 : s >= k ? s : ((s + k) * (s + k)) / (4 * k));
  /** The steep upper climb, from HILL_LO to the ridge. */
  const L1 = (1 - LOWER_RATE) * Math.min(1, relief * kL);
  function hillD(b) {
    if (G <= 0 && L1 <= 0) return 0;
    return -L1 * (sp(b - SHELF_HI, 0.5) - sp(b - HILL_LO, 1))
         + G * (sp(b - HILL_LO, 1) - sp(b - RIDGE_B, 1));
  }
  /* The crest, and the fall behind it. The fall takes back exactly the lift the
   * hill put on and no more, so behind the ridge the island returns to the
   * shared field rather than digging a moat under it. */
  const HILL_TOP = Math.max(0, hillD(1e9));
  function ridgeD(b) {
    if (RH <= 0 && RBK <= 0) return 0;
    const u = (b - RIDGE_B) / RIDGE_W;
    const hat = smooth(clamp(1 - Math.abs(u), 0, 1));
    return RH * hat - Math.min(RBK * Math.max(0, b - RIDGE_B - 0.4), HILL_TOP * Math.min(1, kR));
  }
  /** The headland: where it is and how much it stands over the ground there. */
  function headAt(x, z, c, fcur) {
    if (HS <= 0) return { m: 0, d: 0, top: 0 };
    const s = headSite(x, z, c);
    if (!s.live) return { m: 0, d: 0, top: 0 };
    const rx = x - s.x, rz = z - s.z;
    const u = rx * s.dx + rz * s.dz;           // along the arm, out to sea
    const v = rx * -s.dz + rz * s.dx;          // across it
    if (u < -14 || u > HEAD_LEN + 12) return { m: 0, d: 0, top: 0 };
    const t = clamp(u / HEAD_LEN, 0, 1);
    const hw = (HEAD_HW0 + (HEAD_HW1 - HEAD_HW0) * t) * (0.8 + 0.4 * c.fbm(u / 13, 3.5, c.seed + 911, 2));
    const sAcross = Math.abs(v) / hw;
    /* Flat-ish top and STEEP sides: a narrow shoulder band, so the flanks come
     * out past the cliff angle and paint as bare rock. */
    const across = smooth(clamp((1.12 - sAcross) / 0.42, 0, 1));
    const root = smooth(clamp((u + 14) / 12, 0, 1));
    const tip = smooth(clamp((HEAD_LEN + 12 - u) / 12, 0, 1));
    const m = across * root * tip;
    if (m <= 0) return { m: 0, d: 0, top: 0 };
    /* Broad knuckles, not needles. A ridged term at 9 m and 3.2 m of swing drew
     * thin spires a metre wide at the 1 m pitch, a pincushion along the arm's
     * root that no limestone headland has. */
    const crag = (c.ridge(x / 13, z / 13, c.seed + 917, 2) - 0.45) * 2.0;
    const T = SEA + ((HEAD_ROOT + (HEAD_TIP - HEAD_ROOT) * smooth(t)) + crag) * HS;
    const lift = Math.max(0, T - fcur) * m * Math.min(1, HS * 2);
    return { m, d: lift, top: across };
  }

  /** The ground before terracing at a point: field plus every landform. */
  function profileAt(x, z, c) {
    const b = fieldAt(x, z, c);
    const mw = marginW(x, z);
    const f = b + mw * (harbourD(b) + hillD(b) + ridgeD(b));
    const hd = headAt(x, z, c, f);
    return { b, mw, f, head: hd.m, top: f + mw * hd.d, hd: hd.d };
  }

  /* ---------------------------------------------------------- the terraces */

  /* PER GRID CELL, NOT PER CONTOUR, and that is the brief: "stepped to the 4 m
   * grid so every house sits on a level terrace with no lip". A contour terrace
   * crosses the kit's cells diagonally, so a 4 x 4 m cube house would straddle a
   * riser on most of the hillside. Here each 4 m cell of the WORLD grid takes one
   * level, read at its centre and snapped to 1.2 m plus whole 3 m storeys, and a
   * vertex on a cell line takes the HIGHEST of the cells meeting there. That puts
   * every riser inside the LOWER cell's first quad, so the upper cell is level
   * over its whole footprint, edges included — which is where a house's dead-flat
   * mating faces are. */
  const ctx0 = { seed, fbm, ridge, vnoise, hash2, baseHeight, clamp, smooth, lerp };

  /* ------------------------------------------------------- the island outline */

  /* THE OPEN-SEA RIM (knob `seaRim`) is part of the outline now, not a second cut
   * through a finished mesh. Below 1, each bearing of the outline stops at the
   * first point of open water lying past the same wobbled rim shrunk to `k` of
   * its radius, and is never pulled in past the last land or shore on that
   * bearing (plus KEEP_PAD). The old cut kept every cell within 3 m of land, so
   * the 6 m channel of sea between the basin and the boat-yard spit survived at
   * every setting as a long finger of water (kit judge, 2026-12-07); a bearing
   * through that channel now stops where it opens past the trimmed rim, while the
   * spit's own bearings run out to its tip, so the edge closes across the channel
   * and the spit keeps a bank of its own down its side. */
  const island = p.edges === 'island';
  const kRim = clampNum(Number(p.seaRim), 0.5, 1);
  /* Metres of open water kept past the shrunk rim before the edge: the old
   * cell-by-cell cut stopped a cell's half-width past it, and a harbour laid out
   * against that (the kit's own mole) keeps its 1.5 m of water round every face. */
  const TRIM_PAD = 1.5;
  const outline = island ? outlineOf(W, seed,
    kRim < 1 ? (lx, lz) => {
      if (profileAt(ox + lx, oz + lz, ctx0).top >= SEA - 0.3) return false;
      const u = (lx * CHUNK) / W, v = (lz * CHUNK) / W;
      const rr = Math.hypot(u - CHUNK / 2, v - CHUNK / 2) / (CHUNK / 2);
      return (rr - rimRaw(u, v, seed) * kRim) * (W / 2) >= TRIM_PAD;
    } : null,
    (lx, lz) => profileAt(ox + lx, oz + lz, ctx0).top >= SEA - 0.05) : null;
  const rimIn = (x, z) => (outline ? outline.inside(x - ox, z - oz) : Infinity);

  /* THE SPIT'S WATER ENDS IN A FORESHORE. The outline is one radius per bearing,
   * so it cannot follow the flank of a spit that runs out across the bearings: a
   * strip of the water seaRim drops survived down the boat-yard spit's west side
   * at every setting, 2 to 6 m wide, the "long finger of sea" again. So water the
   * knob drops (past the shrunk rim) that lies within FORE_REACH of land is
   * filled in as that land's foreshore instead: a strip of waterfront grit just
   * above the sea, falling into the water over FORE_RAMP. The sea beside the
   * spit then ends against dry ground, not in a channel. Land within reach is
   * read off a 1 m grid of the block, by distance. Islands below seaRim 1 only. */
  const FORE_REACH = 7, FORE_RAMP = 2.5, FORE_Y = SEA + 0.25;
  let foreW = () => 0;
  if (island && kRim < 1) {
    const N = Math.round(W), S1 = N + 1;
    const dist = new Float32Array(S1 * S1).fill(1e9);
    for (let j = 0; j < S1; j++) for (let i = 0; i < S1; i++) {
      if (profileAt(ox + i, oz + j, ctx0).top >= SEA - 0.05) dist[j * S1 + i] = 0;
    }
    const D2 = Math.SQRT2;
    for (let j = 0; j < S1; j++) for (let i = 0; i < S1; i++) {
      let d = dist[j * S1 + i];
      if (i > 0) d = Math.min(d, dist[j * S1 + i - 1] + 1);
      if (j > 0) d = Math.min(d, dist[(j - 1) * S1 + i] + 1);
      if (i > 0 && j > 0) d = Math.min(d, dist[(j - 1) * S1 + i - 1] + D2);
      if (i < N && j > 0) d = Math.min(d, dist[(j - 1) * S1 + i + 1] + D2);
      dist[j * S1 + i] = d;
    }
    for (let j = N; j >= 0; j--) for (let i = N; i >= 0; i--) {
      let d = dist[j * S1 + i];
      if (i < N) d = Math.min(d, dist[j * S1 + i + 1] + 1);
      if (j < N) d = Math.min(d, dist[(j + 1) * S1 + i] + 1);
      if (i < N && j < N) d = Math.min(d, dist[(j + 1) * S1 + i + 1] + D2);
      if (i > 0 && j < N) d = Math.min(d, dist[(j + 1) * S1 + i - 1] + D2);
      dist[j * S1 + i] = d;
    }
    const distAt = (lx, lz) => {
      const fx = clamp(lx, 0, N - 1e-6), fz = clamp(lz, 0, N - 1e-6);
      const i = Math.floor(fx), j = Math.floor(fz), u = fx - i, v = fz - j;
      const q = j * S1 + i;
      return (dist[q] * (1 - u) + dist[q + 1] * u) * (1 - v) + (dist[q + S1] * (1 - u) + dist[q + S1 + 1] * u) * v;
    };
    foreW = (x, z) => {
      const lx = x - ox, lz = z - oz;
      const d = distAt(lx, lz);
      if (d >= FORE_REACH) return 0;
      const u = (lx * CHUNK) / W, v = (lz * CHUNK) / W;
      const past = (Math.hypot(u - CHUNK / 2, v - CHUNK / 2) / (CHUNK / 2) - rimRaw(u, v, seed) * kRim) * (W / 2) - TRIM_PAD;
      if (past <= 0) return 0;
      return smooth(clamp(past / FORE_RAMP, 0, 1)) * smooth(clamp((FORE_REACH - d) / FORE_RAMP, 0, 1));
    };
  }

  const cells = new Map();
  /** Is this 4 m cell's middle on the island? Always, on a tile. */
  const onIsland = (ix, iz) => !outline || rimIn((ix + 0.5) * MODULE, (iz + 0.5) * MODULE) >= 0;
  function cellAt(ix, iz) {
    const key = ix + ',' + iz;
    let cl = cells.get(key);
    if (cl) return cl;
    cl = cellRaw(ix, iz);
    /* NO TERRACE STANDS OVER THE RIM FROM OUTSIDE IT (kit judge, 2026-12-07). A
     * vertex on a cell line takes the highest cell meeting there, which is right
     * on the hillside and wrong at the rim: a cell off the island, a storey
     * higher than the one inside, lifted the shared line to its level, and with
     * its own tread cut away that riser stood alone on the edge as a thin grey
     * blade. So a cell whose middle is off the island is held to the LOWEST
     * terrace level of the island cells beside it: the terraces run flat out to
     * the rim and any drop falls outside it. */
    if (!onIsland(ix, iz) && cl.g > 0) {
      let lo = Infinity;
      for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        if (!onIsland(ix + a, iz + b)) continue;
        const n = cellRaw(ix + a, iz + b);
        if (n.g > 0) lo = Math.min(lo, n.lvl);
      }
      if (lo < cl.lvl) cl = { ...cl, lvl: lo };
    }
    cells.set(key, cl);
    return cl;
  }
  const raws = new Map();
  function cellRaw(ix, iz) {
    const key = ix + ',' + iz;
    let cl = raws.get(key);
    if (cl) return cl;
    const x = (ix + 0.5) * MODULE, z = (iz + 0.5) * MODULE;
    const pr = profileAt(x, z, ctx0);
    const raw = pr.top;
    /* Land only: a cell whose centre is under the water stays natural seabed, so
     * the lowest tread is the harbour shelf at exactly 1.2 m and its quay face
     * follows the grid like every other riser. Never on the headland, which is
     * rock nobody walled. */
    const land = raw >= SEA + 0.2 ? 1 : 0;
    const g = kT * land * (1 - smooth(clamp((pr.head - 0.15) / 0.3, 0, 1)));
    /* Rounded with a slight bias DOWN, so a tread is more often cut into the
     * slope than built out over it: that is how a hillside village is dug, a
     * house's back wall standing against the terrace behind it, and it keeps
     * the stepping from lifting the hill as a whole. */
    const lvl = QUAY + STOREY * Math.round((raw - QUAY) / STOREY - TREAD_BIAS);
    cl = { g, lvl: Math.max(QUAY, lvl), b: pr.b, head: pr.head, raw };
    raws.set(key, cl);
    return cl;
  }
  function terraced(h, x, z) {
    if (kT <= 0) return h;
    const fx = x / MODULE, fz = z / MODULE;
    const ix = Math.floor(fx), iz = Math.floor(fz);
    const xs = fx === ix ? [ix - 1, ix] : [ix];
    const zs = fz === iz ? [iz - 1, iz] : [iz];
    let best = -Infinity;
    for (const a of xs) for (const bb of zs) {
      const cl = cellAt(a, bb);
      const v = cl.g > 0 ? h + (cl.lvl - h) * cl.g : h;
      if (v > best) best = v;
    }
    return best;
  }

  /* ---------------------------------------------------------- the features */

  const EARTH = rgb(p.earth), SCRUB = rgb(p.scrub), RUBBLE = rgb(p.rubble), ROCK = rgb(p.rock);
  const HARB = rgb(p.waterfront), SEABED = rgb(p.seabed);
  const FLAT = 0.82;    // ny above this is a tread, not a face (35 degrees)

  /** Worked or overgrown, decided per CELL so a tread is one colour all over,
   *  the way a field is. Patches of two or three cells: at a 22 m wavelength the
   *  island saw three patches in all, one of them landed on the hill, and the
   *  whole village came back as scrub with a few brown treads. About a quarter
   *  of the treads go over to scrub. */
  function scrubby(ix, iz, c) {
    const n = c.fbm(ix / 2.2, iz / 2.2, c.seed + 733, 2);
    return n > 0.68 + 0.12 * (c.hash2(ix, iz, c.seed + 734) - 0.5);
  }

  const features = [
    {
      name: 'hillside',
      height: (x, z, c) => marginW(x, z) * hillD(fieldAt(x, z, c)),
      /* The hill's treads: worked soil or abandoned scrub, per cell. */
      paint: (x, z, h, ny, c) => {
        if (h < SEA + 0.3 || ny <= FLAT) return null;
        const ix = Math.floor(x / MODULE), iz = Math.floor(z / MODULE);
        return scrubby(ix, iz, c) ? SCRUB : EARTH;
      },
    },
    {
      name: 'windmill-ridge',
      height: (x, z, c) => marginW(x, z) * ridgeD(fieldAt(x, z, c)),
      /* Nobody ploughs the ridge: it is where the wind is. Scrub along the crest
       * and over the back, with bare rock breaking through. */
      paint: (x, z, h, ny, c) => {
        if (kR <= 0.1 || ny <= FLAT) return null;
        const b = fieldAt(x, z, c);
        /* A NARROW band along the crest. At a metre of b either side it covered
         * a third of the block, because the field flattens out toward the top,
         * and the whole upper village came back as scrub. */
        const half = 0.45 + 0.5 * (c.fbm(x / 13, z / 13, c.seed + 751, 2) - 0.5);
        if (Math.abs(b - RIDGE_B - 0.2) > half) return null;
        return c.fbm(x / 6, z / 6, c.seed + 757, 2) > 0.72 ? ROCK : SCRUB;
      },
    },
    /* THE HARBOUR SHELF after the hillside, because paint is last-wins and the
     * waterfront tread is harbour ground, not a field. It owns the colour of
     * everything under the water too. */
    {
      name: 'harbour-shelf',
      height: (x, z, c) => {
        const b = fieldAt(x, z, c);
        return marginW(x, z) * harbourD(b);
      },
      paint: (x, z, h, ny, c) => {
        if (h < SEA - 0.05 && ny > FLAT) return SEABED;
        if (kH > 0.05 && ny > FLAT && Math.abs(h - QUAY) < 0.06) {
          const b = fieldAt(x, z, c);
          if (b < SHELF_HI + 0.8) return HARB;
        }
        return null;
      },
    },
    /* THE TERRACE WALLS: every riser between two treads, and the quay face, is
     * dry-stone rubble. Their height lives in `shape` below, because snapping to
     * a storey is a statement about the TOTAL height; this feature owns their
     * colour. */
    {
      name: 'terrace-walls',
      paint: (x, z, h, ny, c) => {
        if (kT <= 0.05 || ny > FLAT) return null;
        // The riser sits in the LOWER cell, so a face is a wall when its own cell
        // or any cell beside it is terraced.
        const ix = Math.floor(x / MODULE), iz = Math.floor(z / MODULE);
        if (cellAt(ix, iz).g > 0.5 || cellAt(ix + 1, iz).g > 0.5 || cellAt(ix - 1, iz).g > 0.5
            || cellAt(ix, iz + 1).g > 0.5 || cellAt(ix, iz - 1).g > 0.5) return RUBBLE;
        return null;
      },
    },
    /* AND THE HEADLAND LAST, so rock beats everything: a terrace that runs into
     * it stops at the rock. Its flanks are rock; its top is rock and scrub. */
    {
      name: 'headland',
      height: (x, z, c) => {
        if (HS <= 0) return 0;
        const pr = profileAt(x, z, c);
        return pr.mw * pr.hd;
      },
      paint: (x, z, h, ny, c) => {
        if (kD <= 0.1 || HS <= 0.05) return null;
        const pr = profileAt(x, z, c);
        if (pr.head < 0.35 || pr.hd < 0.4) return null;
        if (ny <= FLAT) return ROCK;
        return c.fbm(x / 7, z / 7, c.seed + 921, 2) > 0.55 ? SCRUB : ROCK;
      },
    },
  ];

  /* Bands only catch what no feature painted: the steep natural faces, which the
   * cliff rule makes rock, and the odd sliver on a slope. Relief, not height. */
  const datum = baseHeight(ox + W / 2, oz + W / 2, seed);
  const bands = [{ upTo: Infinity, color: EARTH }];

  /* THE PLOT, found rather than stamped: the module-aligned square of the asked
   * size that already sits on the fewest terrace levels, nearest the middle of
   * the block, on dry land and clear of the headland. Its level is the terrace
   * level most of it already has, so it meets the treads round it without a
   * lip. Clamped so the plot and its ramp cannot reach the 4 m skirt. */
  const padBlend = 3;
  const padMax = Math.max(0, Math.floor((W - 2 * (SKIRT + padBlend) - 2) / MODULE)) * MODULE;
  const padSize = Math.min(Math.round(Number(p.pad)) * MODULE, padMax);
  const ownPads = [];
  if (padSize > 0) {
    const lo = SKIRT + padBlend + 1, n = padSize / MODULE;
    let best = null;
    for (let iz = Math.ceil(lo / MODULE); (iz + n) * MODULE <= W - lo; iz++) {
      for (let ix = Math.ceil(lo / MODULE); (ix + n) * MODULE <= W - lo; ix++) {
        const tally = new Map();
        let wet = false;
        for (let b = 0; b < n && !wet; b++) for (let a = 0; a < n; a++) {
          const cl = cellAt(ox / MODULE + ix + a, oz / MODULE + iz + b);
          if (cl.raw < SEA + 0.3 || cl.head > 0.15) { wet = true; break; }
          const lv = kT > 0.5 ? cl.lvl : Math.round(cl.raw * 4) / 4;
          tally.set(lv, (tally.get(lv) ?? 0) + 1);
        }
        if (wet) continue;
        let mode = 0, cnt = -1;
        for (const [lv, k] of tally) if (k > cnt) { cnt = k; mode = lv; }
        const mx = (ix + n / 2) * MODULE - W / 2, mz = (iz + n / 2) * MODULE - W / 2;
        const score = tally.size * 1000 + Math.sqrt(mx * mx + mz * mz);
        if (!best || score < best.score) best = { score, x: ox + (ix + n / 2) * MODULE, z: oz + (iz + n / 2) * MODULE, y: mode };
      }
    }
    if (best) ownPads.push({ x: best.x, z: best.z, w: padSize, d: padSize, y: best.y });
  }

  const t = buildChunk({
    /* PADS ARE ALSO THE COMPOSITION'S CALL: the `pad` knob finds one plot, and
     * anything a diorama places itself is appended. */
    pads: [...ownPads, ...(o.pads ?? [])],
    flats: o.flats ?? 0,
    flatSize: o.flatSize,
    flatSnap: o.flatSnap ?? MODULE,
    flatAvoid: (x, z, r) => {
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
        if (profileAt(x + a * r * 0.8, z + b * r * 0.8, ctx0).top < SEA + 0.5) return true;
      }
      return false;
    },
    cx, cz, seed, res,
    span,
    edges: p.edges,
    flatten: Number(p.flatten),
    erosion: Number(p.erosion),
    features,
    /* THE TERRACES, applied to the ACCUMULATED height, which is what terracing
     * means. See cellAt above.
     *
     * AND THE SEA STOPS AT SHALLOWS ON AN ISLAND (kit judge, 2026-12-07; Coast and
     * Boardwalk's fix). The bed left at its own depth met the cut edge two to five
     * metres under the surface, so the sea ended in a tall translucent wall that
     * read as glass. Over the last SEA_LIP metres inside the rim the bed rises to
     * just under the water instead, so the sea meets the edge as a hand's depth
     * over the bank. A tile keeps its open bed for the neighbour to carry on. */
    shape: (kT > 0 || island) ? (h, x, z) => {
      let y = kT > 0 ? terraced(h, x, z) : h;
      if (island && y < FORE_Y) {
        const w = foreW(x, z);
        if (w > 0) y = lerp(y, FORE_Y, w);
      }
      if (island && y < SEA - SEA_LIP_D) {
        const r = rimIn(x, z);
        if (r < SEA_LIP) y = lerp(y, SEA - SEA_LIP_D, smooth(1 - clamp(r / SEA_LIP, 0, 1)));
      }
      return y;
    } : null,
    bands,
    bandBy: 'relief',
    blend: o.blend ?? null,   // neighbour tones, wired by whoever lays the blocks
    cliff: ROCK,
    cliffAngle: 40,
    /* THE SEA at the shared level, always on: a harbour kit with no water is a
     * dry dock. Unbounded depth, because out past the basin the shelf keeps
     * falling and the surface is still the surface. */
    water: { level: SEA, color: rgb(p.sea), swell: 0.06, swellScale: 10, maxDepth: Infinity },
    padBlend,
    /* Deeper than the dredged basin cuts below the field, or the island clamp
     * fills the harbour back up to a flat floor. */
    skirtDepth: 3.6,
    skirtColor: ROCK,
    underColor: ROCK,
  });

  /* THE GROUND AND THE SEA, built from the core's own heights (see buildGround):
   * on an island clipped along one smooth outline, the paint cut along each
   * zone's own line, and the sea clipped to the same curve. The core's own mesh is
   * not used; its queries (heightAt, slopeAt, flatAreas, profile) are. */
  const TREAD = [-1, -1, -1];   // stand-in zone: a tread's soil or scrub, chosen per cell
  const WALLED = (x, z) => {
    if (kT <= 0.05) return false;
    const ix = Math.floor(x / MODULE), iz = Math.floor(z / MODULE);
    return cellAt(ix, iz).g > 0.5 || cellAt(ix + 1, iz).g > 0.5 || cellAt(ix - 1, iz).g > 0.5
      || cellAt(ix, iz + 1).g > 0.5 || cellAt(ix, iz - 1).g > 0.5;
  };
  const shade = (c, k) => [c[0] * k, c[1] * k, c[2] * k];
  const built = buildGround({
    t, W: t.width, ox, oz, seed,
    out: outline,
    /* The slab floor the bank and the belly hang from: the core's own, a
     * constant depth under the shared field. */
    floorAt: (x, z) => baseHeight(x, z, seed) - 3.6,
    /* The core's faceColor at a POINT rather than a face: the features
     * last-wins, then the bands. The hillside's own per-cell choice of soil or
     * scrub comes back as the TREAD stand-in, settled per face below. */
    zoneAt: (x, z, y) => {
      // The spit's foreshore (see foreW) is waterfront grit, above and below the line.
      if (y > SEA - 0.6 && y < FORE_Y + 0.2 && foreW(x, z) > 0.35) return HARB;
      for (let k = features.length - 1; k >= 0; k--) {
        const c = features[k].paint?.(x, z, y, 1, ctx0);
        if (c) return features[k].name === 'hillside' || c === EARTH ? TREAD : c;
      }
      return TREAD;
    },
    /* A face steeper than 35 degrees is a wall: rubble wherever it stands
     * between terraced cells (every riser and the quay face), bare limestone
     * anywhere else. Only open ground gives way to it; the headland's rock and
     * the seabed keep their own paint. */
    cosSteep: FLAT,
    steep: (x, z) => (WALLED(x, z) ? RUBBLE : ROCK),
    openGround: new Set([TREAD, SCRUB, HARB]),
    resolve: (c, x, z) => (c === TREAD
      ? (scrubby(Math.floor(x / MODULE), Math.floor(z / MODULE), ctx0) ? SCRUB : EARTH) : c),
    tone: {
      lip: (c) => (c === SEABED ? SEABED : ROCK),
      skirt: ROCK, deep: shade(ROCK, 0.82), under: shade(ROCK, 0.7), keel: shade(ROCK, 0.55),
    },
    blend: o.blend ?? null,
    water: { levelAt: () => SEA, color: rgb(p.sea), swell: 0.06, swellScale: 10, drop: 0.04 },
  });

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(built.positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(built.colors, 3));
  geo.computeVertexNormals();

  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    vertexColors: true, flatShading: true, roughness: 0.95, metalness: 0,
  }));
  mesh.name = 'island-ground';

  const g = new THREE.Group();
  g.name = 'mediterranean-island-terrain';
  g.add(mesh);

  /* The sea is its OWN mesh with its own material, smoother than the ground so it
   * catches the key light as a sheet, and rough enough not to blow out into one
   * white hole across the bay. */
  if (built.waterPositions.length) {
    const wg = new THREE.BufferGeometry();
    wg.setAttribute('position', new THREE.Float32BufferAttribute(built.waterPositions, 3));
    wg.setAttribute('color', new THREE.Float32BufferAttribute(built.waterColors, 3));
    wg.computeVertexNormals();
    const wm = new THREE.Mesh(wg, new THREE.MeshStandardMaterial({
      vertexColors: true, flatShading: true, roughness: 0.55, metalness: 0.05,
      transparent: true, opacity: 0.86,
      // The curtain is wound outward, but a sheet seen from under its own edge
      // must not vanish either.
      side: THREE.DoubleSide,
    }));
    wm.name = 'water';
    g.add(wm);
  }

  /* A lone island presents like every other asset in the catalogue: centred on
   * the origin, its middle on y = 0. A TILE keeps its true world position,
   * because that position IS the contract with its neighbours. */
  if (island) {
    const mid = t.width / 2;
    g.position.set(-(ox + mid), -t.heightAt(ox + mid, oz + mid), -(oz + mid));
  }

  g.userData.terrain = {
    chunk: CHUNK, span: t.span, width: t.width, groundColor: t.groundColor, colorAt: t.colorAt, res, cx, cz, seed, edges: p.edges, datum,
    /* The RESOLVED knobs this block was built from, so a composition standing on
     * this ground can reproduce exactly the island it was laid out on. */
    params: { ...p },
    /* The numbers everything in this kit is placed against: boats float on the
     * sea level, the quay, mole and slipway head stand at the quay height, and
     * every terrace tread is the quay height plus whole storeys on the module. */
    seaLevel: SEA, quayHeight: QUAY, storey: STOREY, module: MODULE,
    /* Metres inside the island's rim at a WORLD point (negative outside), so a
     * composition can keep a quay, a mole or a boat clear of the cut edge.
     * Infinite on a tile. */
    rimIn,
    heightAt: t.heightAt, slopeAt: t.slopeAt, scatter: t.scatter, seam: t.seam, pads: t.pads,
    flatAreas: t.flatAreas, profile: t.profile,
  };
  return g;
}

/** The core keeps its own `clamp` private, and the plot search needs one before
 *  buildChunk has handed a context back. */
function clampNum(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

export default createAsset;
