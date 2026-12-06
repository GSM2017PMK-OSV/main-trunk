/**
 * Активный ряд и построенная по нему модель.
 *
 * Источники ряда равноправны: встроенная история из сборки, загруженный CSV и
 * публичные свечи OKX. Правило одно — активен ровно один ряд одной площадки.
 * Поэтому обновление с биржи либо продолжает ряд той же площадки, либо
 * заменяет прежний целиком: смешивать цены Binance и OKX нельзя.
 *
 * Модель пересобирается только при смене ряда: 11 000 баров собираются за
 * десятые доли секунды, но на каждом запросе это всё равно лишнее.
 */

import { BUILTIN, builtinCloses } from "./builtin-series.js";
import { syntheticCandles, type Candle } from "./candles.js";
import { parseDataset, MAX_UPLOAD_BYTES, type Dataset } from "./dataset.js";
import { toBars, type Bar } from "./market.js";
import { buildModel, type Model } from "./model.js";
import { clearSeries, loadSeries, saveSeries, type StoredBar, type StoredSeries } from "./storage.js";

export interface ActiveData {
  readonly dataset: Dataset;
  readonly model: Model;
  readonly builtAt: string;
}

export function builtinDataset(): Dataset {
  return {
    kind: "builtin",
    label: BUILTIN.label,
    source: `${BUILTIN.source}, снимок ${BUILTIN.fetchedAt}`,
    symbol: BUILTIN.symbol,
    intervalMinutes: BUILTIN.intervalMinutes,
    firstAt: BUILTIN.startAt,
    lastAt: BUILTIN.startAt + (BUILTIN.bars - 1) * BUILTIN.intervalMinutes * 60_000,
    closes: builtinCloses(),
    times: null,
    gaps: 0,
    filename: null,
    uploadedAt: null,
    venue: null,
  };
}

/**
 * Времена баров ряда.
 *
 * У встроенной истории и у старой записи из 1.0.1 есть только `firstAt` и шаг,
 * поэтому время восстанавливается от первого бара. Если нет и `firstAt`,
 * календарного времени в ряду нет вовсе — тогда график подписывает ось не
 * датами, а смещением в барах, чтобы не показывать выдуманный 1970 год.
 */
function timesOf(dataset: Dataset): readonly number[] | null {
  if (dataset.times) return dataset.times;
  if (dataset.firstAt === null) return null;
  const step = Math.max(1, dataset.intervalMinutes) * 60_000;
  const out: number[] = [];
  for (let index = 0; index < dataset.closes.length; index++) out.push(dataset.firstAt + index * step);
  return out;
}

/** Есть ли у ряда календарное время: по нему ось графика подписывается датами. */
export function datasetHasTime(dataset: Dataset): boolean {
  return timesOf(dataset) !== null;
}

function barsOf(dataset: Dataset): readonly Bar[] {
  return toBars(timesOf(dataset), dataset.closes, dataset.intervalMinutes * 60_000);
}

/**
 * Бары активного ряда с полными ценами: основа графика.
 *
 * Если файл принёс колонки open/high/low, берутся они — тени на графике тогда
 * настоящие. Иначе тело строится от прошлого закрытия к текущему, и это
 * помечается в интерфейсе.
 */
export function candlesOf(dataset: Dataset): readonly Candle[] {
  const step = Math.max(1, dataset.intervalMinutes) * 60_000;
  const source = dataset.candles;
  if (source && source.length === dataset.closes.length) {
    const out: Candle[] = [];
    for (let index = 0; index < source.length; index++) {
      const candle = source[index];
      if (!candle) continue;
      out.push({
        openTime: candle.openTime ?? index * step,
        open: candle.open,
        high: candle.high,
        low: candle.low,
        close: candle.close,
      });
    }
    return out;
  }
  return syntheticCandles(dataset.closes, timesOf(dataset), dataset.intervalMinutes);
}

function fromStored(series: StoredSeries): Dataset {
  const bars = series.bars;
  return {
    kind: series.venue === null ? "uploaded" : "venue",
    label: series.label,
    source:
      series.venue === "okx-spot"
        ? "OKX public REST /api/v5/market/history-candles"
        : series.venue === null
          ? `Загруженный файл «${series.label}»`
          : `Сохранённый ряд ${series.venue}`,
    symbol: series.symbol,
    intervalMinutes: series.intervalMinutes,
    firstAt: series.firstAt,
    lastAt: series.lastAt,
    closes: bars.map((bar) => bar.close),
    times: series.firstAt === null ? null : bars.map((bar) => bar.openTime),
    gaps: series.gaps,
    filename: series.filename,
    uploadedAt: series.fetchedAt,
    venue: series.venue,
  };
}

let cache: ActiveData | null = null;
let cacheKey = "";

function currentDataset(): Dataset {
  const row = loadSeries();
  if (row) return fromStored(row);
  return builtinDataset();
}

export function activeData(): ActiveData {
  const dataset = currentDataset();
  const key = `${dataset.kind}:${dataset.venue ?? "none"}:${
    dataset.uploadedAt ?? "builtin"
  }:${dataset.closes.length}:${dataset.lastAt ?? "no-time"}`;
  if (cache && cacheKey === key) return cache;
  const model = buildModel(dataset);
  cache = { dataset, model, builtAt: new Date().toISOString() };
  cacheKey = key;
  return cache;
}

/** Сбрасывает кэш после загрузки, обновления или удаления ряда. */
export function invalidate(): void {
  cache = null;
  cacheKey = "";
}

function persist(dataset: Dataset, fetchedAt: string): void {
  const bars = barsOf(dataset);
  saveSeries({
    venue: dataset.venue,
    label: dataset.label,
    symbol: dataset.symbol,
    intervalMinutes: dataset.intervalMinutes,
    firstAt: dataset.firstAt,
    lastAt: dataset.lastAt,
    gaps: dataset.gaps,
    fetchedAt,
    filename: dataset.filename,
    bars: bars.map((bar) => ({
      openTime: bar.openTime,
      open: bar.open,
      high: bar.high,
      low: bar.low,
      close: bar.close,
    })),
  });
}

export interface ApplyInput {
  readonly venue: string;
  readonly label: string;
  readonly symbol: string;
  readonly intervalMinutes: number;
  readonly bars: readonly Bar[];
  readonly source: string;
}

function gapsOf(bars: readonly Bar[], intervalMs: number): number {
  let gaps = 0;
  for (let i = 1; i < bars.length; i++) {
    const diff = (bars[i]?.openTime ?? 0) - (bars[i - 1]?.openTime ?? 0);
    if (Math.abs(diff - intervalMs) > intervalMs * 0.25) gaps += 1;
  }
  return gaps;
}

function compose(
  base: readonly Bar[],
  input: ApplyInput,
  sameVenue: boolean,
): { readonly bars: readonly Bar[]; readonly gaps: number } {
  const incoming = input.bars.slice().sort((a, b) => a.openTime - b.openTime);
  const byTime = new Map<number, Bar>();
  if (sameVenue) for (const bar of base) byTime.set(bar.openTime, bar);
  for (const bar of incoming) byTime.set(bar.openTime, bar);
  const bars: Bar[] = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { bars, gaps: gapsOf(bars, input.intervalMinutes * 60_000) };
}

export type ApplyResult =
  | { readonly ok: true; readonly data: ActiveData }
  | { readonly ok: false; readonly error: string };

/**
 * Принимает бары биржи. Ряд той же площадки дополняется, чужой — заменяется.
 * Слишком короткий результат отвергается: модель на нём не построить.
 */
export function applyBarsChecked(input: ApplyInput): ApplyResult {
  if (input.bars.length === 0) return { ok: false, error: "Биржа не вернула ни одного закрытого бара." };
  const current = currentDataset();
  const sameVenue = current.venue === input.venue && current.kind !== "builtin";
  const { bars, gaps } = compose(barsOf(current), input, sameVenue);
  if (bars.length < 1200) {
    return {
      ok: false,
      error: `После обновления ${bars.length} баров — меньше 1200, модель не построить.`,
    };
  }
  const first = bars[0];
  const last = bars[bars.length - 1];
  if (!first || !last) return { ok: false, error: "Пустой ряд после обновления." };
  const fetchedAt = new Date().toISOString();
  const dataset: Dataset = {
    kind: "venue",
    label: input.label,
    source: input.source,
    symbol: input.symbol,
    intervalMinutes: input.intervalMinutes,
    firstAt: first.openTime,
    lastAt: last.openTime,
    closes: bars.map((bar) => bar.close),
    times: bars.map((bar) => bar.openTime),
    gaps,
    filename: null,
    uploadedAt: fetchedAt,
    venue: input.venue,
  };
  persist(dataset, fetchedAt);
  invalidate();
  return { ok: true, data: activeData() };
}

/** Принимает бары биржи там, где ряд уже проверен вызывающим кодом. */
export function applyBars(input: ApplyInput): ActiveData {
  const result = applyBarsChecked(input);
  if (!result.ok) throw new Error(result.error);
  return result.data;
}

export type UploadResult =
  | { readonly ok: true; readonly data: ActiveData }
  | { readonly ok: false; readonly error: string };

export function uploadDataset(text: string, filename: string): UploadResult {
  if (Buffer.byteLength(text, "utf8") > MAX_UPLOAD_BYTES) {
    return { ok: false, error: "Файл больше 8 МБ — сократите историю." };
  }
  const parsed = parseDataset(text, filename, new Date().toISOString());
  if (!parsed.ok) return { ok: false, error: parsed.error };
  let model: Model;
  try {
    model = buildModel(parsed.dataset);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Ряд не подошёл для модели.";
    return { ok: false, error: message };
  }
  persist(parsed.dataset, parsed.dataset.uploadedAt ?? new Date().toISOString());
  invalidate();
  return { ok: true, data: activeData() };
}

export function resetDataset(): ActiveData {
  clearSeries();
  invalidate();
  return activeData();
}

/** Бары активного ряда: нужны обновлению, чтобы не терять историю. */
export function activeBars(): readonly StoredBar[] {
  return candlesOf(currentDataset());
}

/**
 * Пришёл ли ряд с настоящими OHLC.
 *
 * У серии из одних закрытий high и low совпадают с краями тела, поэтому теней
 * нет ни у одного бара. Достаточно одного бара с тенью, чтобы понять: источник
 * отдал полные цены.
 */
export function datasetOhlc(dataset: Dataset): boolean {
  if (dataset.candles && dataset.candles.length > 0) return true;
  if (dataset.kind === "venue") return true;
  const bars = candlesOf(dataset);
  return bars.some(
    (bar) => bar.high > Math.max(bar.open, bar.close) || bar.low < Math.min(bar.open, bar.close),
  );
}
