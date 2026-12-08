/**
 * Рекомендация входа и выхода по вероятностям модели и цене рынка.
 *
 * Что здесь считается. Контракт Up платит 1 при росте BTC выше страйка и 0
 * иначе, поэтому его цена и есть вероятность, заложенная рынком. Модель даёт
 * свою вероятность p. Ожидание сделки в расчёте на контракт равно
 * p − цена − издержки, значит покупать имеет смысл, пока цена ниже p с
 * вычетом издержек. Отсюда два порога на одной оси цены Up:
 *
 *   порог Up   = p − c        ниже него выгоден рост
 *   порог Down = p + c        выше него выгодно падение (цена Up дорога)
 *
 * Между порогами лежит полоса шириной ровно 2c: в ней издержки съедают
 * преимущество модели на обеих сторонах, и честный ответ — «ждать».
 *
 * Что здесь не считается. Это не прогноз движения цены и не совет покупать
 * актив: «покупать Up» означает лишь «рынок оценивает рост дешевле, чем
 * модель». Модель не знает новостей, ликвидности и комиссий конкретной
 * площадки; при устаревшем ряду рекомендация не выдаётся вовсе.
 */

import { probabilitiesFor, type Model } from "./model.js";
import type { TradeInput } from "./trade.js";

/** Минимальный перевес, при котором сигнал считается торговым, в долях цены. */
export const MIN_EDGE = 0.005;

/**
 * Потолок доли банка в правиле выхода.
 *
 * Келли на большом перевесе легко даёт двузначную долю, но такой перевес
 * почти всегда означает не находку, а ошибку оценки: рынок не котирует
 * контракт втрое дешевле его вероятности. Пять процентов — предел, за которым
 * правило перестаёт быть советом по риску.
 */
export const MAX_STAKE_SHARE = 0.05;

/** Число в русской записи: запятая, без хвостовых нулей. */
const ru = (value: number, digits = 1): string =>
  value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });

/**
 * Сколько баров ряд может отставать, прежде чем он считается устаревшим.
 *
 * Один порог на всё приложение: карточка источника и рекомендация обязаны
 * отвечать одинаково. Раньше карточка считала ряд рабочим до суток, а
 * рекомендация отказывала уже через два часа — человек видел два
 * противоположных ответа на одном экране.
 *
 * Восемь шагов пятнадцатиминуток — это два часа: за них проходит восемь
 * закрытий, и оценка хвоста перестаёт описывать текущий рынок.
 */
export const STALE_BARS = 8;

/** Меньше этого числа превышений порога — хвост считается тонким. */
const CONFIDENT_EXCEEDANCES = 150;
const USABLE_EXCEEDANCES = 60;

export type Verdict = "up" | "down" | "wait";

/** Почему вердикт «ждать»: без этого непонятно, чего ждать. */
export type WaitKind = "stale" | "band" | "thin" | null;

export interface Thresholds {
  /** Максимальная цена Up, при которой выгоден рост; null — недостижима. */
  readonly upEntry: number | null;
  /** Минимальная цена Up, при которой выгодно падение; null — недостижима. */
  readonly downEntry: number | null;
  /** Ширина полосы ожидания: ровно две издержки. */
  readonly band: number;
}

export interface ExitRule {
  readonly id: string;
  readonly title: string;
  readonly detail: string;
}

export type Confidence = "high" | "medium" | "low";

export interface Advice {
  readonly verdict: Verdict;
  readonly waitKind: WaitKind;
  readonly side: "up" | "down" | null;
  /** Короткая строка вердикта для бейджа. */
  readonly headline: string;
  /** Одна фраза, объясняющая решение. */
  readonly reason: string;
  /** Что должно измениться, чтобы сигнал появился. */
  readonly trigger: string | null;
  readonly modelProbability: number;
  readonly marketPrice: number;
  readonly fairPrice: number;
  readonly edge: number;
  readonly thresholds: Thresholds;
  /** Насколько цене Up ещё идти до торгуемой зоны, в долях цены. */
  readonly distance: number;
  readonly distanceTo: "up" | "down" | null;
  readonly confidence: Confidence;
  readonly confidenceText: string;
  readonly regimeLabel: string;
  readonly exits: readonly ExitRule[];
  readonly cautions: readonly string[];
  readonly barMinutes: number;
}

export interface AdviceContext {
  /** Время последнего бара активного ряда; null — ряд без календаря. */
  readonly lastAt: number | null;
  readonly now: number;
  /**
   * Шаг бара ряда. Необязателен: обычно он уже есть в модели, но у ряда из
   * файла шаг мог быть задан явно, и тогда свежесть считается по нему.
   */
  readonly intervalMinutes?: number;
}

export interface Freshness {
  readonly bars: number | null;
  readonly stale: boolean;
  readonly text: string;
}

/** Насколько ряд отстал от текущего момента, в шагах бара. */
export function freshness(lastAt: number | null, intervalMinutes: number, now: number): Freshness {
  const barMs = Math.max(1, intervalMinutes) * 60_000;
  if (lastAt === null || !Number.isFinite(lastAt)) {
    return { bars: null, stale: false, text: "У ряда нет календарного времени: свежесть не проверить" };
  }
  const bars = Math.max(0, Math.round((now - lastAt) / barMs));
  if (bars <= 1) {
    return { bars, stale: false, text: "Ряд свежий: последний бар только что закрылся" };
  }
  if (bars <= STALE_BARS) {
    return { bars, stale: false, text: `Ряд отстал на ${bars} шага — ещё рабочий, но проверьте обновление` };
  }
  const hours = (bars * intervalMinutes) / 60;
  const span = hours >= 48 ? `${Math.round(hours / 24)} дн.` : `${Math.round(hours)} ч`;
  return {
    bars,
    stale: true,
    text: `Ряд отстал на ${span}: рынок уже другой, вердикт не выдаётся`,
  };
}

function clampPrice(value: number): number {
  return Math.min(Math.max(value, 0), 1);
}

/** Порог с проверкой достижимости: цена Up лежит в (0, 1). */
function reachable(value: number): number | null {
  if (!Number.isFinite(value)) return null;
  if (value <= 0 || value >= 1) return null;
  return value;
}

function confidenceOf(exceedances: number, gpd: boolean): { level: Confidence; text: string } {
  if (gpd && exceedances >= CONFIDENT_EXCEEDANCES) {
    return {
      level: "high",
      text: `Хвост режима опирается на ${exceedances} превышений порога — оценка устойчива`,
    };
  }
  if (gpd && exceedances >= USABLE_EXCEEDANCES) {
    return {
      level: "medium",
      text: `Хвост опирается на ${exceedances} превышений — оценка рабочая, но чувствительна к режиму`,
    };
  }
  if (exceedances > 0) {
    return {
      level: "low",
      text: `Всего ${exceedances} превышений порога: хвост тонкий, вероятность грубая`,
    };
  }
  return { level: "low", text: "Превышений порога нет: модель отвечает по всей выборке, хвост не оценён" };
}

/**
 * Правила выхода, которые не зависят от стороны: разворот перевеса и время.
 *
 * Их показываем и при вердикте «ждать»: у человека может уже быть открытая
 * позиция, и тогда именно эти два правила решают, когда из неё выходить.
 */
function universalExits(barMinutes: number): ExitRule[] {
  const horizon = barMinutes >= 60 ? `${Math.round(barMinutes / 60)} ч` : `${barMinutes} мин`;
  return [
    {
      id: "flip",
      title: "Выйти на развороте перевеса",
      detail:
        "После закрытия нового бара модель пересчитывается. Если перевес на стороне вашей позиции по цене входа стал нулевым или отрицательным, преимущество исчезло — выходить, даже если цель не достигнута.",
    },
    {
      id: "time",
      title: "Не тянуть до последней минуты",
      detail: `Контракт на ${horizon} рассчитывается по цене BTC против страйка в момент экспирации, и держать его до конца не запрещено. Но за пару минут до расчёта цена контракта почти не двигается: закрывать, если смысла держать больше нет, и входить заново только по свежему сигналу.`,
    },
  ];
}

function exitRules(side: "up" | "down", fairPrice: number, barMinutes: number, kellyShare: number): ExitRule[] {
  const name = side === "up" ? "Up" : "Down";
  const horizon = barMinutes >= 60 ? `${Math.round(barMinutes / 60)} ч` : `${barMinutes} мин`;
  const target =
    side === "up"
      ? `Цена Up дойдёт до ${ru(fairPrice, 3)}`
      : `Цена Down дойдёт до ${ru(fairPrice, 3)}`;
  return [
    {
      id: "target",
      title: "Забрать перевес на цели",
      detail: `${target} — это справедливая цена по модели. Дальше рынок платит больше, чем контракт стоит: перевес выбран до конца. Если площадка закрывает позицию до экспирации, это лучшая точка выхода.`,
    },
    {
      id: "flip",
      title: "Выйти на развороте",
      detail: `После закрытия нового бара модель пересчитывается. Если перевес на стороне ${name} по вашей цене входа стал нулевым или отрицательным, преимущество исчезло — выходить, даже если цель не достигнута.`,
    },
    {
      id: "time",
      title: "Не тянуть до последней минуты",
      detail: `Контракт на ${horizon} рассчитывается по цене BTC против страйка в момент экспирации, и держать его до конца не запрещено. Но за пару минут до расчёта цена контракта почти не двигается: закрывать, если смысла держать больше нет, и входить заново только по свежему сигналу.`,
    },
    {
      id: "size",
      title: "Ограничить ставку",
      detail:
        kellyShare >= MAX_STAKE_SHARE
          ? `Ставка не больше ${ru(MAX_STAKE_SHARE * 100)}% от банка: это потолок правила, а расчёт Келли дал бы больше — такой перевес чаще означает ошибку оценки, чем находку. При проигрыше теряется вся ставка, а не её часть.`
          : `Ставка не больше ${ru(kellyShare * 100)}% от банка: расчёт Келли, уменьшенный вчетверо. При проигрыше теряется вся ставка, а не её часть: при серии неудач размер растёт быстрее, чем кажется.`,
    },
  ];
}

/**
 * Собирает рекомендацию.
 *
 * Порядок проверок важен: сначала отказ по устаревшему ряду, потому что при
 * нём любые числа модели относятся к другому рынку; затем торговая зона с
 * запасом MIN_EDGE; затем разбор причины ожидания.
 */
export function advise(model: Model, input: TradeInput, context: AdviceContext): Advice {
  const move = Math.log(input.strike / input.spot);
  const probabilities = probabilitiesFor(model, move);
  const costs = input.costPoints / 100;
  const barMinutes =
    context.intervalMinutes && context.intervalMinutes > 0
      ? context.intervalMinutes
      : model.intervalMinutes > 0
        ? model.intervalMinutes
        : 15;
  const regime = model.regimes[probabilities.regimeIndex] ?? model.regimes[1];
  const pUp = probabilities.up;
  const pDown = probabilities.down;

  const upEntryRaw = pUp - costs;
  const downEntryRaw = pUp + costs;
  const thresholds: Thresholds = {
    upEntry: reachable(upEntryRaw),
    downEntry: reachable(downEntryRaw),
    band: downEntryRaw - upEntryRaw,
  };

  // Торгуемые зоны сужаются на MIN_EDGE: перевес меньше половины пункта
  // сопоставим с погрешностью оценки и не считается сигналом.
  const upZone = upEntryRaw - MIN_EDGE;
  const downZone = downEntryRaw + MIN_EDGE;
  const inUpZone = input.priceUp <= upZone;
  const inDownZone = input.priceUp >= downZone;

  let distance = 0;
  let distanceTo: "up" | "down" | null = null;
  if (!inUpZone && !inDownZone) {
    const toUp = input.priceUp - upZone;
    const toDown = downZone - input.priceUp;
    if (toUp <= toDown) {
      distance = toUp;
      distanceTo = "up";
    } else {
      distance = toDown;
      distanceTo = "down";
    }
  }

  const edge = inUpZone
    ? pUp - (input.priceUp + costs)
    : inDownZone
      ? pDown - (1 - input.priceUp + costs)
      : Math.max(pUp - (input.priceUp + costs), pDown - (1 - input.priceUp + costs));

  const side: "up" | "down" | null = inUpZone ? "up" : inDownZone ? "down" : null;
  const fairPrice = side === "down" ? pDown : pUp;
  const marketPrice = side === "down" ? clampPrice(1 - input.priceUp) : input.priceUp;

  const exceedances = regime
    ? side === "down"
      ? regime.down.exceedances
      : regime.up.exceedances
    : 0;
  const gpd = regime ? (side === "down" ? regime.down.gpd : regime.up.gpd) : false;
  const confidence = confidenceOf(exceedances, gpd);

  const fresh = freshness(context.lastAt, barMinutes, context.now);
  const cautions: string[] = [];
  if (fresh.bars === null) {
    cautions.push("У ряда нет календарного времени: приложение не может подтвердить, что модель построена по свежему рынку.");
  }
  if (confidence.level === "low") cautions.push(confidence.text);
  if (regime && regime.bars < 400) {
    cautions.push(`В режиме «${regime.label}» всего ${regime.bars} баров: редкие движения там представлены слабо.`);
  }
  if (input.costPoints >= 3) {
    cautions.push(`Издержки ${ru(input.costPoints)} п.п. — это широкая полоса ожидания: короткие сигналы не отобьют вход.`);
  }

  const zoneText =
    thresholds.upEntry === null && thresholds.downEntry === null
      ? "торговых зон на этой оси нет"
      : `рост выгоден не дороже ${thresholds.upEntry === null ? "—" : ru(thresholds.upEntry, 3)}, падение — не дешевле ${thresholds.downEntry === null ? "—" : ru(thresholds.downEntry, 3)}`;

  // Отказ по устаревшему ряду: числа модели описывают прошлый рынок.
  if (fresh.stale) {
    return {
      verdict: "wait",
      waitKind: "stale",
      side: null,
      headline: "Ждать",
      reason: `${fresh.text}. Модель построена по прошлому рынку, и любой вход по ней был бы ставкой на историю, а не на текущие цены.`,
      trigger: "Обновите ряд с биржи — тогда пороги пересчитаются по свежим барам.",
      modelProbability: pUp,
      marketPrice: input.priceUp,
      fairPrice: pUp,
      edge,
      thresholds,
      distance,
      distanceTo,
      confidence: confidence.level,
      confidenceText: confidence.text,
      regimeLabel: probabilities.regimeLabel,
      exits: universalExits(barMinutes),
      cautions,
      barMinutes,
    };
  }

  if (side !== null) {
    const isUp = side === "up";
    const direction = isUp ? "рост" : "падение";
    const label = isUp ? "Up" : "Down";
    return {
      verdict: isUp ? "up" : "down",
      waitKind: null,
      side,
      headline: isUp ? "Покупать Up" : "Покупать Down",
      reason: `Цена ${label} ${ru(marketPrice, 3)} против справедливой ${ru(fairPrice, 3)}: рынок оценивает ${direction} дешевле модели на ${ru(Math.abs(edge) * 100)} п.п. после издержек.`,
      trigger: null,
      modelProbability: isUp ? pUp : pDown,
      marketPrice,
      fairPrice,
      edge,
      thresholds,
      distance: 0,
      distanceTo: null,
      confidence: confidence.level,
      confidenceText: confidence.text,
      regimeLabel: probabilities.regimeLabel,
      exits: exitRules(side, fairPrice, barMinutes, kellyFor(pUp, input.priceUp, costs, isUp)),
      cautions,
      barMinutes,
    };
  }

  // Полоса ожидания: цена внутри коридора, где издержки съедают обе стороны.
  const inBand = input.priceUp > upEntryRaw && input.priceUp < downEntryRaw;
  const waitKind: WaitKind = inBand ? "band" : "thin";
  const reason = inBand
    ? `Цена Up ${ru(input.priceUp, 3)} лежит в полосе издержек ${ru(upEntryRaw * 100)}–${ru(downEntryRaw * 100)} копеек на доллар: на обеих сторонах комиссия и спред съедают перевес модели.`
    : `Формальный перевес есть, но он меньше ${ru(MIN_EDGE * 100)} п.п. — это сопоставимо с погрешностью оценки хвоста, а не с преимуществом.`;
  const trigger =
    distanceTo === "up" && thresholds.upEntry !== null
      ? `Покупать Up станет осмысленно, когда цена Up опустится до ${ru(upZone * 100)} копейки или ниже (сейчас ${ru(input.priceUp * 100)}).`
      : distanceTo === "down" && thresholds.downEntry !== null
        ? `Покупать Down станет осмысленно, когда цена Up поднимется до ${ru(downZone * 100)} копейки или выше (сейчас ${ru(input.priceUp * 100)}).`
        : `Торговых зон нет: ${zoneText}.`;

  return {
    verdict: "wait",
    waitKind,
    side: null,
    headline: "Ждать",
    reason,
    trigger,
    modelProbability: pUp,
    marketPrice: input.priceUp,
    fairPrice: pUp,
    edge,
    thresholds,
    distance,
    distanceTo,
    confidence: confidence.level,
    confidenceText: confidence.text,
    regimeLabel: probabilities.regimeLabel,
    exits: universalExits(barMinutes),
    cautions,
    barMinutes,
  };
}

/** Доля Келли для ставки, уменьшенная вчетверо — та же мера, что в калькуляторе. */
function kellyFor(pWin: number, price: number, costs: number, isUp: boolean): number {
  const breakeven = isUp ? price + costs : 1 - price + costs;
  if (!(breakeven > 0 && breakeven < 1)) return 0;
  const raw = pWin - ((1 - pWin) * breakeven) / (1 - breakeven);
  return Math.min(Math.max(raw, 0) / 4, MAX_STAKE_SHARE);
}
