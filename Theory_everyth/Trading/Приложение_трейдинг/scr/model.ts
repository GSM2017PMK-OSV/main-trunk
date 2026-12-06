/**
 * Модель экстремальных движений по ряду цен закрытия.
 *
 * Схема:
 *   1. r = ln(S_t / S_0) на каждом баре ряда.
 *   2. Три режима волатильности по терцилям реализованной волатильности за
 *      окно VOL_WINDOW — «похожие рыночные условия» из описания.
 *   3. В каждом режиме и направлении порог u — 90-й процентиль направленных
 *      доходностей, превышения над ним описывает обобщённое распределение
 *      Парето: P(M > u + x) = p_u * (1 + xi*x/beta)^(-1/xi).
 *   4. Ниже порога вероятность берётся эмпирической частотой.
 *
 * Модель не хранит состояние: она собирается из ряда цен и не меняется до
 * следующей загрузки данных.
 */

import type { Dataset } from "./dataset.js";

export const VOL_WINDOW = 48;
export const MIN_RETURNS = 200;
const TAIL_QUANTILE = 0.9;
const SPARK_POINTS = 96;
const SPARK_WIDTH = 300;
const SPARK_HEIGHT = 64;
const REGIME_LABELS = ["Спокойный рынок", "Средняя волатильность", "Активный рынок"] as const;

export type Side = "up" | "down";

export interface DirectionFit {
  readonly sampleSize: number;
  readonly exceedances: number;
  readonly threshold: number;
  readonly tailProbability: number;
  readonly xi: number;
  readonly beta: number;
  readonly gpd: boolean;
  readonly mean: number;
  readonly sd: number;
  readonly sorted: readonly number[];
}

export interface VolatilityRegime {
  readonly index: number;
  readonly label: string;
  readonly bars: number;
  readonly up: DirectionFit;
  readonly down: DirectionFit;
}

export interface Model {
  readonly bars: number;
  readonly returns: number;
  readonly intervalMinutes: number;
  readonly firstPrice: number;
  readonly lastPrice: number;
  readonly minPrice: number;
  readonly maxPrice: number;
  readonly dailyVol: number;
  readonly currentVol: number;
  readonly currentRegime: number;
  readonly terciles: readonly [number, number];
  readonly regimes: readonly VolatilityRegime[];
  readonly sparkline: string;
  readonly sparkArea: string;
  readonly kurtosis: number;
  readonly jumpiest: number;
}

function average(values: readonly number[]): number {
  let sum = 0;
  for (const value of values) sum += value;
  return values.length > 0 ? sum / values.length : Number.NaN;
}

function deviation(values: readonly number[]): number {
  if (values.length < 2) return Number.NaN;
  const mean = average(values);
  let sum = 0;
  for (const value of values) {
    const diff = value - mean;
    sum += diff * diff;
  }
  return Math.sqrt(sum / (values.length - 1));
}

function quantile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return Number.NaN;
  const position = (sorted.length - 1) * p;
  const low = Math.floor(position);
  const high = Math.min(sorted.length - 1, low + 1);
  const lowValue = sorted[low] ?? Number.NaN;
  const highValue = sorted[high] ?? lowValue;
  return lowValue + (highValue - lowValue) * (position - low);
}

/**
 * Обобщённое распределение Парето методом вероятностно-взвешенных моментов
 * (Хоскинг — Уоллис). Для превышений x с выживанием
 * S(x) = (1 + xi*x/beta)^(-1/xi) моменты дают xi = (w - 4) / (w - 2),
 * где w = a0 / a1, beta = a0 * (1 - xi). Оценка не требует оптимизации и
 * устойчивее максимума правдоподобия на выборках в сотни наблюдений.
 */
function fitGpd(exceedances: readonly number[]): { xi: number; beta: number } | null {
  const n = exceedances.length;
  if (n < 40) return null;
  const sorted = exceedances.slice().sort((a, b) => a - b);
  let a0 = 0;
  for (const value of sorted) a0 += value;
  a0 /= n;
  let a1 = 0;
  for (let i = 0; i < n; i++) {
    a1 += ((n - 1 - i) / (n - 1)) * (sorted[i] ?? 0) / n;
  }
  if (!(a0 > 0) || !(a1 > 0)) return null;
  const w = a0 / a1;
  let xi = (w - 4) / (w - 2);
  if (!Number.isFinite(xi)) return null;
  // Хвост с xi >= 1 не имеет среднего, а выше 0.95 оценка на сотнях
  // наблюдений уже неустойчива: ограничиваем правдоподобной областью.
  xi = Math.min(Math.max(xi, -0.5), 0.95);
  const beta = a0 * (1 - xi);
  if (!Number.isFinite(beta) || beta <= 0) return null;
  return { xi, beta };
}

function empiricalSurvival(sorted: readonly number[], distance: number): number {
  const n = sorted.length;
  if (n === 0) return Number.NaN;
  if (distance < (sorted[0] ?? 0)) return 1;
  if (distance >= (sorted[n - 1] ?? 0)) return 0;
  let low = 0;
  let high = n;
  while (low < high) {
    const mid = (low + high) >>> 1;
    if ((sorted[mid] ?? 0) <= distance) low = mid + 1;
    else high = mid;
  }
  return (n - low) / n;
}

function gpdSurvival(x: number, xi: number, beta: number): number {
  if (x <= 0) return 1;
  if (Math.abs(xi) < 1e-9) return Math.exp(-x / beta);
  const base = 1 + (xi * x) / beta;
  if (base <= 1e-12) return 0;
  return Math.pow(base, -1 / xi);
}

function buildDirection(values: readonly number[]): DirectionFit {
  const sorted = values.slice().sort((a, b) => a - b);
  const n = sorted.length;
  const threshold = quantile(sorted, TAIL_QUANTILE);
  const exceedances: number[] = [];
  for (const value of sorted) {
    if (value > threshold) exceedances.push(value - threshold);
  }
  const fit = fitGpd(exceedances);
  const fallbackBeta = exceedances.length > 0 ? average(exceedances) : 1;
  return {
    sampleSize: n,
    exceedances: exceedances.length,
    threshold,
    tailProbability: n > 0 ? exceedances.length / n : 0,
    xi: fit ? fit.xi : 0,
    beta: fit ? fit.beta : fallbackBeta,
    gpd: fit !== null,
    mean: average(sorted),
    sd: deviation(sorted),
    sorted,
  };
}

/** Вероятность, что направленная доходность превысит distance. */
export function survival(fit: DirectionFit, distance: number): number {
  if (!Number.isFinite(distance)) return Number.NaN;
  if (distance < fit.threshold || !fit.gpd) return empiricalSurvival(fit.sorted, distance);
  return fit.tailProbability * gpdSurvival(distance - fit.threshold, fit.xi, fit.beta);
}

function normalCdf(z: number): number {
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const poly =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return 0.5 * (1 + sign * (1 - poly * Math.exp(-x * x)));
}

/** Та же вероятность в предположении нормальности доходностей. */
export function normalSurvival(fit: DirectionFit, distance: number): number {
  if (!Number.isFinite(distance) || !Number.isFinite(fit.sd) || fit.sd <= 0) return Number.NaN;
  return 1 - normalCdf((distance - fit.mean) / fit.sd);
}

export function regimeLabel(index: number): string {
  return REGIME_LABELS[index] ?? REGIME_LABELS[1] ?? "";
}

function sparkPaths(closes: readonly number[]): { line: string; area: string } {
  const slice = closes.slice(-SPARK_POINTS);
  if (slice.length < 2) return { line: "", area: "" };
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of slice) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const span = max - min || 1;
  const pad = 3;
  const stepX = (SPARK_WIDTH - 2 * pad) / (slice.length - 1);
  const points = slice.map((value, index) => {
    const x = pad + index * stepX;
    const y = SPARK_HEIGHT - pad - ((value - min) / span) * (SPARK_HEIGHT - 2 * pad);
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  });
  const line = `M${points.join(" L")}`;
  const area = `${line} L${(SPARK_WIDTH - pad).toFixed(2)},${SPARK_HEIGHT} L${pad.toFixed(2)},${SPARK_HEIGHT} Z`;
  return { line, area };
}

function kurtosisOf(returns: readonly number[]): number {
  const n = returns.length;
  if (n < 4) return Number.NaN;
  const mean = average(returns);
  let second = 0;
  let fourth = 0;
  for (const value of returns) {
    const diff = value - mean;
    second += diff * diff;
    fourth += diff * diff * diff * diff;
  }
  const variance = second / n;
  if (variance <= 0) return Number.NaN;
  return fourth / n / (variance * variance);
}

export function buildModel(dataset: Dataset): Model {
  const closes = dataset.closes;
  const returns: number[] = [];
  for (let i = 1; i < closes.length; i++) {
    const before = closes[i - 1] ?? 0;
    const after = closes[i] ?? 0;
    if (before > 0 && after > 0) returns.push(Math.log(after / before));
  }
  if (returns.length < MIN_RETURNS) {
    throw new Error(`Ряд короче ${MIN_RETURNS} доходностей: модель не построить.`);
  }

  const vol = new Array<number>(returns.length).fill(Number.NaN);
  for (let i = VOL_WINDOW; i < returns.length; i++) {
    vol[i] = deviation(returns.slice(i - VOL_WINDOW, i));
  }
  const validVol = vol.filter((value) => Number.isFinite(value)).sort((a, b) => a - b);
  const q1 = quantile(validVol, 1 / 3);
  const q2 = quantile(validVol, 2 / 3);
  const hasSplit = q1 < q2;
  const classify = (value: number): number =>
    !hasSplit ? 1 : value <= q1 ? 0 : value <= q2 ? 1 : 2;

  const regimes: VolatilityRegime[] = [];
  for (let index = 0; index < 3; index++) {
    const sample: number[] = [];
    for (let i = VOL_WINDOW; i < returns.length; i++) {
      const value = vol[i];
      if (value !== undefined && Number.isFinite(value) && classify(value) === index) {
        sample.push(returns[i] ?? 0);
      }
    }
    regimes.push({
      index,
      label: regimeLabel(index),
      bars: sample.length,
      up: buildDirection(sample),
      down: buildDirection(sample.map((value) => -value)),
    });
  }

  let currentVol = Number.NaN;
  for (let i = returns.length - 1; i >= VOL_WINDOW; i--) {
    const value = vol[i];
    if (value !== undefined && Number.isFinite(value)) {
      currentVol = value;
      break;
    }
  }
  const interval = dataset.intervalMinutes > 0 ? dataset.intervalMinutes : 15;
  const barsPerDay = Math.max(1, Math.round((24 * 60) / interval));
  const dayVol = currentVol * Math.sqrt(barsPerDay);

  const paths = sparkPaths(closes);
  let minPrice = Number.POSITIVE_INFINITY;
  let maxPrice = Number.NEGATIVE_INFINITY;
  for (const value of closes) {
    if (value < minPrice) minPrice = value;
    if (value > maxPrice) maxPrice = value;
  }
  // Самый сильный бар: по модулю доходности, в процентах.
  let jumpiest = 0;
  for (const value of returns) {
    if (Math.abs(value) > Math.abs(jumpiest)) jumpiest = value;
  }

  return {
    bars: closes.length,
    returns: returns.length,
    intervalMinutes: interval,
    firstPrice: closes[0] ?? 0,
    lastPrice: closes[closes.length - 1] ?? 0,
    minPrice,
    maxPrice,
    dailyVol: Number.isFinite(dayVol) ? dayVol : Number.NaN,
    currentVol,
    currentRegime: Number.isFinite(currentVol) ? classify(currentVol) : 1,
    terciles: [q1, q2],
    regimes,
    sparkline: paths.line,
    sparkArea: paths.area,
    kurtosis: kurtosisOf(returns),
    jumpiest,
  };
}

export interface Probabilities {
  readonly up: number;
  readonly down: number;
  readonly normalUp: number;
  readonly regimeIndex: number;
  readonly regimeLabel: string;
}

function clampProbability(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  return Math.min(Math.max(value, 1e-6), 1 - 1e-6);
}

/**
 * Вероятности Up и Down для страйка, отстоящего от спота на move = ln(K/S).
 * Хвостовые оценки двух направлений нормируются к единице: сумма может
 * отличаться от неё на атом эмпирической ступеньки.
 */
export function probabilitiesFor(model: Model, move: number): Probabilities {
  const regime = model.regimes[model.currentRegime] ?? model.regimes[1];
  if (!regime) {
    return { up: 0.5, down: 0.5, normalUp: 0.5, regimeIndex: 1, regimeLabel: regimeLabel(1) };
  }
  const up = survival(regime.up, move);
  const down = survival(regime.down, -move);
  const total = up + down;
  const upShare = total > 0 ? up / total : 0.5;
  const pUp = clampProbability(upShare);
  return {
    up: pUp,
    down: 1 - pUp,
    normalUp: clampProbability(normalSurvival(regime.up, move)),
    regimeIndex: regime.index,
    regimeLabel: regime.label,
  };
}
