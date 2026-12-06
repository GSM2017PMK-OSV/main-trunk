/**
 * Арифметика сделки на рынке Up/Down.
 *
 * Контракт бинарный: цена Up — доля выплаты, которую платит покупатель, а
 * выплата равна 1 при угаданном исходе. Отсюда цена Up и есть вероятность,
 * заложенная рынком, а перевес — разница с вероятностью модели:
 *
 *   перевес = p_модели − (цена + издержки)
 *   ожидание на ставку = (p_модели − цена − издержки) / цена
 *
 * Издержки задаются в процентных пунктах цены: спред, комиссия и проскальзывание
 * поднимают цену входа и вероятность безубытка.
 */

import { probabilitiesFor, type Model, type Probabilities, type Side } from "./model.js";

export interface TradeInput {
  readonly spot: number;
  readonly strike: number;
  readonly priceUp: number;
  readonly costPoints: number;
  readonly stake: number;
}

export interface SideOutlook {
  readonly side: Side;
  readonly label: string;
  readonly price: number;
  readonly breakeven: number;
  readonly modelProbability: number;
  readonly edge: number;
  readonly payoutRatio: number;
  readonly expectedReturn: number;
}

export interface TradeResult {
  readonly input: TradeInput;
  readonly move: number;
  readonly movePercent: number;
  readonly probabilities: Probabilities;
  readonly up: SideOutlook;
  readonly down: SideOutlook;
  readonly best: SideOutlook;
  readonly hasEdge: boolean;
  readonly expectedProfit: number;
  readonly kellyShare: number;
}

export type ParseResult =
  | { readonly ok: true; readonly input: TradeInput }
  | { readonly ok: false; readonly error: string };

function toNumber(value: unknown): number {
  if (typeof value === "number") return value;
  if (typeof value !== "string") return Number.NaN;
  const normalized = value.trim().replace(/\s+/g, "").replace(/\u00a0/g, "").replace(",", ".");
  if (normalized === "") return Number.NaN;
  return Number(normalized);
}

export function parseTrade(fields: Record<string, unknown>): ParseResult {
  const spot = toNumber(fields.spot);
  const strikeRaw = fields.strike;
  const strike =
    strikeRaw === undefined || strikeRaw === null || String(strikeRaw).trim() === ""
      ? spot
      : toNumber(strikeRaw);
  const priceUp = toNumber(fields.price);
  const costPoints =
    fields.costs === undefined || fields.costs === null || String(fields.costs).trim() === ""
      ? 0.5
      : toNumber(fields.costs);
  const stakeRaw = fields.stake;
  const stake =
    stakeRaw === undefined || stakeRaw === null || String(stakeRaw).trim() === ""
      ? 1000
      : toNumber(stakeRaw);

  if (!Number.isFinite(spot) || spot <= 0) return { ok: false, error: "Укажите цену BTC больше нуля." };
  if (!Number.isFinite(strike) || strike <= 0) return { ok: false, error: "Страйк должен быть больше нуля." };
  if (!Number.isFinite(priceUp) || priceUp <= 0 || priceUp >= 1) {
    return { ok: false, error: "Цена Up задаётся долей от 0 до 1, например 0,52." };
  }
  if (!Number.isFinite(costPoints) || costPoints < 0 || costPoints > 20) {
    return { ok: false, error: "Издержки задаются в процентных пунктах от 0 до 20." };
  }
  if (!Number.isFinite(stake) || stake < 0) return { ok: false, error: "Ставка не может быть отрицательной." };
  if (Math.abs(Math.log(strike / spot)) > 1.5) {
    return { ok: false, error: "Страйк слишком далеко от спота: расчёт потерял бы смысл." };
  }
  return {
    ok: true,
    input: {
      spot: Math.round(spot * 100) / 100,
      strike: Math.round(strike * 100) / 100,
      priceUp,
      costPoints,
      stake,
    },
  };
}

function outlook(side: Side, modelProbability: number, price: number, costs: number): SideOutlook {
  const breakeven = price + costs;
  const edge = modelProbability - breakeven;
  const expectedReturn = price > 0 ? (modelProbability - price - costs) / price : 0;
  return {
    side,
    label: side === "up" ? "Up" : "Down",
    price,
    breakeven,
    modelProbability,
    edge,
    payoutRatio: price > 0 ? (1 - price) / price : 0,
    expectedReturn,
  };
}

export function evaluateTrade(model: Model, input: TradeInput): TradeResult {
  const move = Math.log(input.strike / input.spot);
  const probabilities = probabilitiesFor(model, move);
  const costs = input.costPoints / 100;
  const up = outlook("up", probabilities.up, input.priceUp, costs);
  const down = outlook("down", probabilities.down, 1 - input.priceUp, costs);
  const best = up.edge >= down.edge ? up : down;
  const kellyRaw =
    best.breakeven > 0 && best.breakeven < 1
      ? best.modelProbability - ((1 - best.modelProbability) * best.breakeven) / (1 - best.breakeven)
      : 0;
  return {
    input,
    move,
    movePercent: (Math.exp(move) - 1) * 100,
    probabilities,
    up,
    down,
    best,
    hasEdge: best.edge > 0,
    expectedProfit: input.stake * best.expectedReturn,
    kellyShare: Math.min(Math.max(kellyRaw, 0), 1) / 4,
  };
}

export interface LadderRow {
  readonly percent: number;
  readonly strike: number;
  readonly up: number;
  readonly down: number;
  readonly normalUp: number;
  readonly tailGap: number;
}

/**
 * Лестница порогов: насколько BTC должен уйти от спота, чтобы Up взял рынок.
 * tailGap — перевес модели хвостов над нормальным распределением в процентных
 * пунктах: там, где он велик, цены, посчитанные «по нормальному», занижают
 * редкие движения.
 */
export function ladder(
  model: Model,
  spot: number,
  percents: readonly number[] = [-2, -1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1, 2],
): LadderRow[] {
  return percents.map((percent) => {
    const strike = spot * (1 + percent / 100);
    const probabilities = probabilitiesFor(model, Math.log(strike / spot));
    return {
      percent,
      strike: Math.round(strike * 100) / 100,
      up: probabilities.up,
      down: probabilities.down,
      normalUp: probabilities.normalUp,
      tailGap: (probabilities.up - probabilities.normalUp) * 100,
    };
  });
}
