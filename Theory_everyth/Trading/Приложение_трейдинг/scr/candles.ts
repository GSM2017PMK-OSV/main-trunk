/**
 * Свечи: агрегация по таймфреймам и построение ряда там, где есть только закрытия.
 *
 * Ряд приходит из трёх источников, и полнота у них разная:
 *   • OKX отдаёт open/high/low/close каждого бара — свечи настоящие;
 *   • файл может содержать колонки OHLC либо только цены закрытия;
 *   • встроенная история хранит одно закрытие на бар.
 *
 * Приложение не выдумывает тени: если в источнике есть только закрытия, тело
 * свечи строится от прошлого закрытия к текущему, а high и low совпадают с
 * краями тела. Такие свечи помечаются как приблизительные, и интерфейс это
 * пишет прямо над графиком.
 */

import type { Bar } from "./market.js";

/** Свеча для графика: те же четыре цены, что у бара. */
export type Candle = Bar;

export interface Timeframe {
  readonly id: string;
  readonly label: string;
  readonly minutes: number;
}

export const TIMEFRAMES: readonly Timeframe[] = [
  { id: "15m", label: "15 мин", minutes: 15 },
  { id: "1h", label: "1 час", minutes: 60 },
  { id: "4h", label: "4 часа", minutes: 240 },
  { id: "1d", label: "1 день", minutes: 1440 },
];

export const DEFAULT_TIMEFRAME = "15m";

/** Сколько свечей показывать. 96 — сутки на пятнадцатиминутках. */
export const DEPTHS: readonly number[] = [96, 192, 384];
export const DEFAULT_DEPTH = 96;

export function timeframeById(raw: string | undefined | null): Timeframe {
  const found = TIMEFRAMES.find((frame) => frame.id === raw);
  return found ?? (TIMEFRAMES[0] as Timeframe);
}

/** Глубина из строки запроса: только из разрешённого набора. */
export function parseDepth(raw: string | undefined | null): number {
  const value = Number(raw);
  return DEPTHS.includes(value) ? value : DEFAULT_DEPTH;
}

/**
 * Склеивает бары в более крупные интервалы.
 *
 * Ключ корзины — начало интервала по UTC: пятнадцатиминутки ложатся в часовые
 * и четырёхчасовые корзины без сдвига, а суточная корзина начинается в 00:00
 * UTC. Пропуск бара не ломает соседние корзины: они считаются по времени, а не
 * по порядку.
 */
export function aggregate(bars: readonly Bar[], minutes: number): readonly Bar[] {
  if (bars.length === 0) return [];
  if (!(minutes > 0)) return bars.slice();
  const bucketMs = minutes * 60_000;
  const sorted = bars.slice().sort((a, b) => a.openTime - b.openTime);

  const out: Bar[] = [];
  let openTime = Number.NaN;
  let open = 0;
  let high = 0;
  let low = 0;
  let close = 0;
  let started = false;

  for (const bar of sorted) {
    const key = Math.floor(bar.openTime / bucketMs) * bucketMs;
    if (!started || key !== openTime) {
      if (started) out.push({ openTime, open, high, low, close });
      openTime = key;
      open = bar.open;
      high = bar.high;
      low = bar.low;
      close = bar.close;
      started = true;
      continue;
    }
    if (bar.high > high) high = bar.high;
    if (bar.low < low) low = bar.low;
    close = bar.close;
  }
  if (started) out.push({ openTime, open, high, low, close });
  return out;
}

/**
 * Свечи из одних закрытий: тело — от прошлого закрытия к текущему.
 * Тени нулевые, и это не украшение: их в источнике нет.
 */
export function syntheticCandles(
  closes: readonly number[],
  times: readonly number[] | null,
  intervalMinutes: number,
): readonly Bar[] {
  const step = Math.max(1, intervalMinutes) * 60_000;
  const timed = times !== null && times.length === closes.length;
  const out: Bar[] = [];
  for (let index = 0; index < closes.length; index++) {
    const close = closes[index] ?? 0;
    const previous = index > 0 ? (closes[index - 1] ?? close) : close;
    out.push({
      openTime: timed ? (times[index] ?? index * step) : index * step,
      open: previous,
      high: Math.max(previous, close),
      low: Math.min(previous, close),
      close,
    });
  }
  return out;
}

export interface SeriesStats {
  readonly count: number;
  readonly first: Bar | null;
  readonly last: Bar | null;
  readonly high: number;
  readonly low: number;
  readonly changePercent: number;
}

/** Сводка по окну графика: края, экстремумы и изменение за окно. */
export function seriesStats(bars: readonly Bar[]): SeriesStats {
  if (bars.length === 0) {
    return { count: 0, first: null, last: null, high: Number.NaN, low: Number.NaN, changePercent: 0 };
  }
  let high = Number.NEGATIVE_INFINITY;
  let low = Number.POSITIVE_INFINITY;
  for (const bar of bars) {
    if (bar.high > high) high = bar.high;
    if (bar.low < low) low = bar.low;
  }
  const first = bars[0] ?? null;
  const last = bars[bars.length - 1] ?? null;
  const change =
    first && last && first.open > 0 ? (last.close / first.open - 1) * 100 : 0;
  return { count: bars.length, first, last, high, low, changePercent: change };
}

/**
 * Окно графика: последние `depth` свечей выбранного таймфрейма.
 *
 * Глубину считаем в свечах выбранного интервала, а не в базовых барах: на
 * дневном таймфрейме 384 «свечи» — это больше года, а базовых баров на них
 * может не хватить. Поэтому окно ограничивается тем, что есть.
 */
export function chartWindow(
  base: readonly Candle[],
  timeframeMinutes: number,
  depth: number,
): readonly Candle[] {
  const aggregated = aggregate(base, timeframeMinutes);
  const take = Math.max(1, Math.floor(depth));
  return aggregated.length <= take ? aggregated : aggregated.slice(aggregated.length - take);
}

/** Подпись интервала: «15 мин», «4 часа», «1 день». */
export function intervalLabel(minutes: number): string {
  if (minutes >= 1440 && minutes % 1440 === 0) {
    const days = minutes / 1440;
    return days === 1 ? "1 день" : `${days} дн.`;
  }
  if (minutes >= 60 && minutes % 60 === 0) {
    const hours = minutes / 60;
    return hours === 1 ? "1 час" : `${hours} ч`;
  }
  return `${minutes} мин`;
}