/**
 * Свечной график в SVG: оси, тела, тени и наведение.
 *
 * Почему SVG на сервере, а не библиотека графиков: приложение живёт в закрытом
 * контуре и не грузит внешние CDN. Сервер уже знает все цены, поэтому разметка
 * приходит готовой, а скрипт в браузере только показывает подсказку по заранее
 * выложенным данным.
 *
 * Размеры viewBox подобраны под телефон: 360×220 при ширине карточки около
 * 358 px дают масштаб почти 1:1, и подписи осей остаются читаемыми. При
 * viewBox в 640 единиц шрифт 10 превращался бы в 5,6 px — мельче подписи
 * мелким шрифтом.
 */

import type { Candle } from "./candles.js";

export const CHART_WIDTH = 360;
export const CHART_HEIGHT = 220;
const PAD_LEFT = 6;
const PAD_RIGHT = 42;
const PAD_TOP = 10;
const PAD_BOTTOM = 20;

/** Высота области свечей: по ней считаются все вертикальные координаты. */
const PLOT_HEIGHT = CHART_HEIGHT - PAD_TOP - PAD_BOTTOM;
/** Правая граница свечей: дальше начинается поле подписей цены. */
const PLOT_RIGHT = CHART_WIDTH - PAD_RIGHT;

export interface ChartCandle extends Candle {
  /** Позиция в данных: по ней подсказка находит свечу. */
  readonly index: number;
}

export interface ChartInput {
  readonly candles: readonly Candle[];
  /**
   * Есть ли у ряда календарное время. Файл без колонки времени привязки не
   * имеет, и подписывать ось датой от 1970 года было бы вымыслом: тогда ось
   * показывает смещение в барах.
   */
  readonly timeKnown?: boolean;
  /** Цена последнего бара: линия «сейчас». */
  readonly spot: number | null;
  /** Страйк из калькулятора: линия порога. */
  readonly strike: number | null;
  readonly intervalMinutes: number;
}

export interface ChartGeometry {
  readonly low: number;
  readonly high: number;
  readonly priceToY: (price: number) => number;
  readonly slot: number;
  readonly bodyWidth: number;
  readonly left: number;
}

function niceStep(rawStep: number): number {
  const exponent = Math.floor(Math.log10(rawStep));
  const base = Math.pow(10, exponent);
  const fraction = rawStep / base;
  const step = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 2.5 ? 2.5 : fraction <= 5 ? 5 : 10;
  return step * base;
}

/** Пять горизонталей через «круглый» шаг: 100, 200, 500 долларов. */
function priceTicks(low: number, high: number, count = 5): number[] {
  const span = high - low;
  if (!(span > 0)) return [low];
  const step = niceStep(span / count);
  const start = Math.ceil(low / step) * step;
  const ticks: number[] = [];
  for (let value = start; value <= high + step * 0.001 && ticks.length <= 10; value += step) {
    ticks.push(Math.round(value * 100) / 100);
  }
  return ticks.length > 0 ? ticks : [low, high];
}

export function geometry(input: ChartInput): ChartGeometry {
  const candles = input.candles;
  let low = Number.POSITIVE_INFINITY;
  let high = Number.NEGATIVE_INFINITY;
  for (const candle of candles) {
    if (candle.low < low) low = candle.low;
    if (candle.high > high) high = candle.high;
  }
  for (const level of [input.spot, input.strike]) {
    if (level !== null && Number.isFinite(level)) {
      if (level < low) low = level;
      if (level > high) high = level;
    }
  }
  if (!Number.isFinite(low) || !Number.isFinite(high)) {
    low = 0;
    high = 1;
  }
  if (!(high > low)) {
    const pad = Math.max(Math.abs(high) * 0.001, 1);
    low -= pad;
    high += pad;
  }
  // Небольшой воздух сверху и снизу, чтобы тела не касались рамки.
  const pad = (high - low) * 0.04;
  const min = low - pad;
  const max = high + pad;
  const count = Math.max(1, candles.length);
  const slot = (PLOT_RIGHT - PAD_LEFT) / count;
  return {
    low: min,
    high: max,
    slot,
    bodyWidth: Math.max(0.8, Math.min(6, slot * 0.62)),
    left: PAD_LEFT,
    priceToY: (price: number) => PAD_TOP + ((max - price) / (max - min)) * PLOT_HEIGHT,
  };
}

const timeFormat = new Intl.DateTimeFormat("ru-RU", {
  hour: "2-digit",
  minute: "2-digit",
  timeZone: "Europe/Moscow",
});

const dayFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "2-digit",
  timeZone: "Europe/Moscow",
});

const fullFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  timeZone: "Europe/Moscow",
});

/** Подпись времени под свечой: для коротких интервалов хватает часов. */
export function tickLabel(at: number, intervalMinutes: number): string {
  if (intervalMinutes >= 1440) return dayFormat.format(new Date(at));
  return timeFormat.format(new Date(at));
}

export function fullLabel(at: number): string {
  return `${fullFormat.format(new Date(at))} МСК`;
}

function fmt(value: number, digits = 2): string {
  return value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Компактная подпись цены для узкого поля: без копеек при крупных числах. */
function short(value: number): string {
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: 0,
    maximumFractionDigits: value >= 1000 ? 0 : 2,
  });
}

/** Подпись «бар N» для ряда без календарного времени. */
export function barLabel(index: number): string {
  return `бар ${index + 1}`;
}

export interface ChartResult {
  /** Разметка графика без обёртки карточки. */
  readonly svg: string;
  readonly candles: readonly ChartCandle[];
  /** Настоящие экстремумы окна — для KPI, без «воздуха» рамки. */
  readonly low: number;
  readonly high: number;
  readonly ticks: readonly number[];
}

/**
 * Собирает SVG графика.
 *
 * Каждая свеча — группа с data-i, а полоса наведения несёт data-tip: время и
 * O/H/L/C. Так подсказка не пересчитывает геометрию в браузере и не
 * расходится с картинкой.
 */
export function buildChart(input: ChartInput): ChartResult {
  const candles = input.candles;
  const timeKnown = input.timeKnown !== false;
  const geo = geometry(input);
  const ticks = priceTicks(geo.low, geo.high);

  const gridParts: string[] = [];
  for (const tick of ticks) {
    const y = geo.priceToY(tick);
    gridParts.push(
      `<line x1="${PAD_LEFT}" y1="${y.toFixed(2)}" x2="${PLOT_RIGHT.toFixed(2)}" y2="${y.toFixed(2)}" class="chart__grid" />`,
      `<text x="${(PLOT_RIGHT + 4).toFixed(2)}" y="${(y + 3).toFixed(2)}" class="chart__axis">${short(tick)}</text>`,
    );
  }

  const bodies: string[] = [];
  const hits: string[] = [];
  for (let index = 0; index < candles.length; index++) {
    const candle = candles[index];
    if (!candle) continue;
    const center = geo.left + geo.slot * (index + 0.5);
    const up = candle.close >= candle.open;
    const bodyTop = geo.priceToY(Math.max(candle.open, candle.close));
    const bodyBottom = geo.priceToY(Math.min(candle.open, candle.close));
    const bodyHeight = Math.max(0.8, bodyBottom - bodyTop);
    const wickTop = geo.priceToY(candle.high);
    const wickBottom = geo.priceToY(candle.low);
    const tone = up ? "chart__candle--up" : "chart__candle--down";
    const when = timeKnown ? fullLabel(candle.openTime) : barLabel(index);
    const tip = `${when} · O ${fmt(candle.open)} · H ${fmt(candle.high)} · L ${fmt(candle.low)} · C ${fmt(candle.close)}`;
    bodies.push(
      `<g class="chart__candle ${tone}" data-i="${index}">` +
        `<line x1="${center.toFixed(2)}" y1="${wickTop.toFixed(2)}" x2="${center.toFixed(2)}" y2="${wickBottom.toFixed(2)}" class="chart__wick" />` +
        `<rect x="${(center - geo.bodyWidth / 2).toFixed(2)}" y="${bodyTop.toFixed(2)}" width="${geo.bodyWidth.toFixed(2)}" height="${bodyHeight.toFixed(2)}" class="chart__body" />` +
        `</g>`,
    );
    // Полоса наведения — по всей высоте графика: на телефоне попасть в тело
    // свечи шириной 2 px пальцем невозможно.
    hits.push(
      `<rect x="${(geo.left + geo.slot * index).toFixed(2)}" y="${PAD_TOP}" width="${geo.slot.toFixed(2)}" height="${PLOT_HEIGHT}" class="chart__hit" data-i="${index}" data-tip="${tip}" />`,
    );
  }

  const levelLines: string[] = [];
  const levelLabels: string[] = [];
  const spotY = input.spot !== null && Number.isFinite(input.spot) ? geo.priceToY(input.spot) : null;
  const strikeY =
    input.strike !== null && Number.isFinite(input.strike) ? geo.priceToY(input.strike) : null;
  // Линии спота и страйка часто почти совпадают: в калькуляторе страйк
  // по умолчанию равен споту. Тогда подписи расходятся по краям поля, иначе
  // два текста встают друг на друга и закрывают свечи.
  const crowded = spotY !== null && strikeY !== null && Math.abs(spotY - strikeY) < 13;

  /**
   * Подпись уровня: чип с белой подложкой над линией.
   *
   * Свечи лежат под линиями уровней, поэтому и текст, и сама линия без подложки
   * смешивались с телами. Подложка — прямоугольник SVG: <text> не умеет фон,
   * а обводка букв съедала тонкие штрихи.
   *
   * Ширина оценивается по числу знаков (6,4 px на знак при кегле 10,5 px и
   * полужирном начертании). Для правого края текст прижат к правой границе
   * через text-anchor="end": тогда чип не залезает на подписи цен оси, даже
   * когда оценка ширины окажется на пару пикселей меньше настоящей.
   */
  const levelLabel = (y: number, text: string, tone: string, side: "left" | "right"): string => {
    const width = Math.round(text.length * 6.4 + 9);
    const top = y - 13;
    const anchor = side === "left" ? "start" : "end";
    const textX = side === "left" ? PAD_LEFT + 4 : PLOT_RIGHT - 4;
    const x = side === "left" ? PAD_LEFT + 1 : PLOT_RIGHT - 3 - width;
    return (
      `<g class="chart__level-chip">` +
      `<rect x="${x.toFixed(2)}" y="${top.toFixed(2)}" width="${width}" height="12" rx="3" class="chart__level-chip-bg" />` +
      `<text x="${textX.toFixed(2)}" y="${(y - 4.5).toFixed(2)}" text-anchor="${anchor}" class="chart__level-label ${tone}">${text}</text>` +
      `</g>`
    );
  };

  if (spotY !== null && input.spot !== null) {
    levelLines.push(
      `<line x1="${PAD_LEFT}" y1="${spotY.toFixed(2)}" x2="${PLOT_RIGHT.toFixed(2)}" y2="${spotY.toFixed(2)}" class="chart__level chart__level--spot" />`,
    );
    levelLabels.push(levelLabel(spotY, `спот ${short(input.spot)}`, "chart__level-label--spot", "left"));
  }
  if (strikeY !== null && input.strike !== null) {
    levelLines.push(
      `<line x1="${PAD_LEFT}" y1="${strikeY.toFixed(2)}" x2="${PLOT_RIGHT.toFixed(2)}" y2="${strikeY.toFixed(2)}" class="chart__level chart__level--strike" />`,
    );
    levelLabels.push(
      levelLabel(strikeY, `страйк ${short(input.strike)}`, "chart__level-label--strike", crowded ? "right" : "left"),
    );
  }

  // Четыре подписи по времени: первая, две внутри и последняя.
  const timeParts: string[] = [];
  if (candles.length > 0) {
    const positions =
      candles.length === 1
        ? [0]
        : [0, Math.floor(candles.length / 3), Math.floor((2 * candles.length) / 3), candles.length - 1];
    for (const position of positions) {
      const candle = candles[position];
      if (!candle) continue;
      const center = geo.left + geo.slot * (position + 0.5);
      const anchor = position === 0 ? "start" : position === candles.length - 1 ? "end" : "middle";
      const caption = timeKnown ? tickLabel(candle.openTime, input.intervalMinutes) : barLabel(position);
      timeParts.push(
        `<text x="${center.toFixed(2)}" y="${CHART_HEIGHT - 6}" class="chart__axis chart__axis--x" text-anchor="${anchor}">${caption}</text>`,
      );
    }
  }

  // preserveAspectRatio="xMidYMid meet": пропорции сохраняются, иначе на
  // широком экране подписи растягивались бы по горизонтали вместе с рисунком.
  const svg =
    `<svg class="chart__svg" viewBox="0 0 ${CHART_WIDTH} ${CHART_HEIGHT}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Свечной график BTC за ${candles.length} интервалов">` +
    `<g class="chart__grid-layer">${gridParts.join("")}</g>` +
    `<g class="chart__series">${bodies.join("")}</g>` +
    `<g class="chart__levels">${levelLines.join("")}</g>` +
    `<g class="chart__level-labels">${levelLabels.join("")}</g>` +
    `<g class="chart__x-axis">${timeParts.join("")}</g>` +
    `<g class="chart__hits">${hits.join("")}</g>` +
    `</svg>`;

  let dataLow = Number.POSITIVE_INFINITY;
  let dataHigh = Number.NEGATIVE_INFINITY;
  for (const candle of candles) {
    if (candle.low < dataLow) dataLow = candle.low;
    if (candle.high > dataHigh) dataHigh = candle.high;
  }

  return {
    svg,
    candles: candles.map((candle, index) => ({ ...candle, index })),
    low: Number.isFinite(dataLow) ? dataLow : geo.low,
    high: Number.isFinite(dataHigh) ? dataHigh : geo.high,
    ticks,
  };
}