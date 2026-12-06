import { appDataPath } from "@iskra/apps";
import { DatabaseSync } from "node:sqlite";

export interface Entry {
  readonly id: number;
  readonly createdAt: string;
  readonly spot: number;
  readonly strike: number;
  readonly priceUp: number;
  readonly costPoints: number;
  readonly stake: number;
  readonly side: string;
  readonly modelProbability: number;
  readonly edge: number;
  readonly expectedProfit: number;
  readonly regime: string;
}

const db = new DatabaseSync(appDataPath("extreme-log.sqlite"));
db.exec(`
  CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    spot REAL NOT NULL,
    strike REAL NOT NULL,
    price_up REAL NOT NULL,
    cost_points REAL NOT NULL,
    stake REAL NOT NULL,
    side TEXT NOT NULL,
    model_probability REAL NOT NULL,
    edge REAL NOT NULL,
    expected_profit REAL NOT NULL,
    regime TEXT NOT NULL
  )
`);

interface EntryRow {
  id: number;
  created_at: string;
  spot: number;
  strike: number;
  price_up: number;
  cost_points: number;
  stake: number;
  side: string;
  model_probability: number;
  edge: number;
  expected_profit: number;
  regime: string;
}

function toEntry(row: EntryRow): Entry {
  return {
    id: row.id,
    createdAt: row.created_at,
    spot: row.spot,
    strike: row.strike,
    priceUp: row.price_up,
    costPoints: row.cost_points,
    stake: row.stake,
    side: row.side,
    modelProbability: row.model_probability,
    edge: row.edge,
    expectedProfit: row.expected_profit,
    regime: row.regime,
  };
}

export function entries(limit = 50): Entry[] {
  const rows = db
    .prepare(
      `SELECT id, created_at, spot, strike, price_up, cost_points, stake, side,
              model_probability, edge, expected_profit, regime
         FROM entries
        ORDER BY id DESC
        LIMIT ?`,
    )
    .all(limit) as unknown as EntryRow[];
  return rows.map(toEntry);
}

export interface NewEntry {
  readonly spot: number;
  readonly strike: number;
  readonly priceUp: number;
  readonly costPoints: number;
  readonly stake: number;
  readonly side: string;
  readonly modelProbability: number;
  readonly edge: number;
  readonly expectedProfit: number;
  readonly regime: string;
}

export function createEntry(input: NewEntry): Entry {
  const createdAt = new Date().toISOString();
  const result = db
    .prepare(
      `INSERT INTO entries
        (created_at, spot, strike, price_up, cost_points, stake, side,
         model_probability, edge, expected_profit, regime)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    )
    .run(
      createdAt,
      input.spot,
      input.strike,
      input.priceUp,
      input.costPoints,
      input.stake,
      input.side,
      input.modelProbability,
      input.edge,
      input.expectedProfit,
      input.regime,
    );
  return {
    id: Number(result.lastInsertRowid),
    createdAt,
    ...input,
  };
}

export function removeEntry(id: number): boolean {
  const result = db.prepare("DELETE FROM entries WHERE id = ?").run(id);
  return Number(result.changes) > 0;
}

export function entryStats(): { count: number; positive: number; averageEdge: number } {
  const row = db
    .prepare(
      `SELECT COUNT(*) AS count,
              COALESCE(SUM(CASE WHEN edge > 0 THEN 1 ELSE 0 END), 0) AS positive,
              COALESCE(AVG(edge), 0) AS average_edge
         FROM entries`,
    )
    .get() as unknown as { count: number; positive: number; average_edge: number };
  return { count: Number(row.count), positive: Number(row.positive), averageEdge: Number(row.average_edge) };
}

export interface StoredBar {
  readonly openTime: number;
  readonly open: number;
  readonly high: number;
  readonly low: number;
  readonly close: number;
}

export interface StoredSeries {
  /** Площадка ряда; null — файл или встроенная история без площадки. */
  readonly venue: string | null;
  readonly label: string;
  readonly symbol: string;
  readonly intervalMinutes: number;
  readonly firstAt: number | null;
  readonly lastAt: number | null;
  readonly gaps: number;
  /** Когда ряд последний раз получен из источника. */
  readonly fetchedAt: string;
  readonly filename: string | null;
  readonly bars: readonly StoredBar[];
}

db.exec(`
  CREATE TABLE IF NOT EXISTS series (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    venue TEXT,
    label TEXT NOT NULL,
    symbol TEXT NOT NULL,
    interval_minutes INTEGER NOT NULL,
    first_at INTEGER,
    last_at INTEGER,
    gaps INTEGER NOT NULL,
    fetched_at TEXT NOT NULL,
    filename TEXT,
    bars TEXT NOT NULL
  )
`);

// Старая таблица 1.0.1: строка закрытий без времени. Оставляем на месте,
// чтобы существующая установка не теряла ряд при обновлении приложения.
db.exec(`
  CREATE TABLE IF NOT EXISTS dataset (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    label TEXT NOT NULL,
    filename TEXT,
    uploaded_at TEXT NOT NULL,
    interval_minutes INTEGER NOT NULL,
    first_at INTEGER,
    last_at INTEGER,
    gaps INTEGER NOT NULL,
    closes TEXT NOT NULL
  )
`);

let migrated = false;

/** Однократный перенос ряда 1.0.1 при первом обращении в этом процессе. */
function ensureMigrated(): void {
  if (migrated) return;
  migrated = true;
  migrateLegacySeries();
}

interface SeriesRow {
  venue: string | null;
  label: string;
  symbol: string;
  interval_minutes: number;
  first_at: number | null;
  last_at: number | null;
  gaps: number;
  fetched_at: string;
  filename: string | null;
  bars: string;
}

/**
 * Бары хранятся строкой «время:open:high:low:close» через запятую.
 *
 * Формат версии 1.1.x был короче — «время:close». Он читается до сих пор:
 * старый ряд не должен пропасть при обновлении приложения, а его свечи
 * достраиваются от прошлого закрытия, как и любой ряд без OHLC.
 */
function decodeBars(text: string): StoredBar[] | null {
  const bars: StoredBar[] = [];
  for (const chunk of text.split(",")) {
    const parts = chunk.split(":");
    if (parts.length === 2) {
      const openTime = Number(parts[0]);
      const close = Number(parts[1]);
      if (!Number.isInteger(openTime) || !Number.isFinite(close) || close <= 0) return null;
      const previous = bars.length > 0 ? (bars[bars.length - 1] as StoredBar).close : close;
      bars.push({
        openTime,
        open: previous,
        high: Math.max(previous, close),
        low: Math.min(previous, close),
        close,
      });
      continue;
    }
    if (parts.length !== 5) return null;
    const openTime = Number(parts[0]);
    const open = Number(parts[1]);
    const high = Number(parts[2]);
    const low = Number(parts[3]);
    const close = Number(parts[4]);
    if (
      !Number.isInteger(openTime) ||
      !Number.isFinite(open) ||
      !Number.isFinite(high) ||
      !Number.isFinite(low) ||
      !Number.isFinite(close) ||
      open <= 0 ||
      high <= 0 ||
      low <= 0 ||
      close <= 0
    ) {
      return null;
    }
    bars.push({ openTime, open, high, low, close });
  }
  bars.sort((a, b) => a.openTime - b.openTime);
  return bars;
}

function encodeBars(bars: readonly StoredBar[]): string {
  return bars
    .map(
      (bar) =>
        `${bar.openTime}:${bar.open.toFixed(2)}:${bar.high.toFixed(2)}:${bar.low.toFixed(2)}:${bar.close.toFixed(2)}`,
    )
    .join(",");
}

export function loadSeries(): StoredSeries | null {
  ensureMigrated();
  const row = db
    .prepare(
      `SELECT venue, label, symbol, interval_minutes, first_at, last_at, gaps, fetched_at, filename, bars
         FROM series WHERE id = 1`,
    )
    .get() as unknown as SeriesRow | undefined;
  if (!row) return null;
  const bars = decodeBars(row.bars);
  if (!bars || bars.length === 0) return null;
  return {
    venue: row.venue,
    label: row.label,
    symbol: row.symbol,
    intervalMinutes: row.interval_minutes,
    firstAt: row.first_at,
    lastAt: row.last_at,
    gaps: row.gaps,
    fetchedAt: row.fetched_at,
    filename: row.filename,
    bars,
  };
}

export function saveSeries(series: StoredSeries): void {
  db.prepare(
    `INSERT INTO series (id, venue, label, symbol, interval_minutes, first_at, last_at, gaps, fetched_at, filename, bars)
     VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
     ON CONFLICT(id) DO UPDATE SET
       venue = excluded.venue,
       label = excluded.label,
       symbol = excluded.symbol,
       interval_minutes = excluded.interval_minutes,
       first_at = excluded.first_at,
       last_at = excluded.last_at,
       gaps = excluded.gaps,
       fetched_at = excluded.fetched_at,
       filename = excluded.filename,
       bars = excluded.bars`,
  ).run(
    series.venue,
    series.label,
    series.symbol,
    series.intervalMinutes,
    series.firstAt,
    series.lastAt,
    series.gaps,
    series.fetchedAt,
    series.filename,
    encodeBars(series.bars),
  );
}

export function clearSeries(): void {
  db.prepare("DELETE FROM series WHERE id = 1").run();
  db.prepare("DELETE FROM dataset WHERE id = 1").run();
}

/** Старый ряд 1.0.1: только закрытия, без времени и площадки. */
export function loadLegacyCloses(): { label: string; filename: string | null; uploadedAt: string; intervalMinutes: number; closes: number[] } | null {
  const row = db
    .prepare(
      `SELECT label, filename, uploaded_at, interval_minutes, closes
         FROM dataset WHERE id = 1`,
    )
    .get() as unknown as { label: string; filename: string | null; uploaded_at: string; interval_minutes: number; closes: string } | undefined;
  if (!row) return null;
  const closes: number[] = [];
  for (const chunk of row.closes.split(",")) {
    const value = Number(chunk);
    if (!Number.isFinite(value) || value <= 0) return null;
    closes.push(value);
  }
  if (closes.length === 0) return null;
  return {
    label: row.label,
    filename: row.filename,
    uploadedAt: row.uploaded_at,
    intervalMinutes: row.interval_minutes,
    closes,
  };
}

/**
 * Переносит ряд 1.0.1 в новую таблицу при первом запуске 1.1.0.
 * Время не восстанавливаем: в старой записи его не было.
 */
export function migrateLegacySeries(): void {
  if (loadSeries()) return;
  const legacy = loadLegacyCloses();
  if (!legacy) return;
  const step = Math.max(1, legacy.intervalMinutes) * 60_000;
  saveSeries({
    venue: null,
    label: legacy.label,
    symbol: "BTCUSDT",
    intervalMinutes: legacy.intervalMinutes,
    firstAt: null,
    lastAt: null,
    gaps: 0,
    fetchedAt: legacy.uploadedAt,
    filename: legacy.filename,
    bars: legacy.closes.map((close, index) => {
      const previous = index > 0 ? (legacy.closes[index - 1] ?? close) : close;
      return {
        openTime: index * step,
        open: previous,
        high: Math.max(previous, close),
        low: Math.min(previous, close),
        close,
      };
    }),
  });
}

/** Только для тестов миграции: кладёт строку в старую таблицу. */
export function legacyWriteClosesForTest(label: string, closes: string, uploadedAt: string): void {
  db.prepare(
    `INSERT INTO dataset (id, label, filename, uploaded_at, interval_minutes, first_at, last_at, gaps, closes)
     VALUES (1, ?, ?, ?, 15, NULL, NULL, 0, ?)
     ON CONFLICT(id) DO UPDATE SET label = excluded.label, closes = excluded.closes, uploaded_at = excluded.uploaded_at`,
  ).run(label, label, uploadedAt, closes);
  db.prepare("DELETE FROM series WHERE id = 1").run();
}
