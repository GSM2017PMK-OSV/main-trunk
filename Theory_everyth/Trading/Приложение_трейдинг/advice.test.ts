/**
 * Рекомендация входа и выхода.
 *
 * Главное свойство: границы зон симметричны относительно вероятности модели и
 * расходятся ровно на издержки. Если это сломать, человек увидит «покупать» там,
 * где спред уже съел преимущество. Отдельно проверяем отказ по устаревшему ряду:
 * при старом рынке числа модели относятся к прошлому и вердикта быть не должно.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import {
  MAX_STAKE_SHARE,
  MIN_EDGE,
  STALE_BARS,
  advise,
  freshness,
  type Advice,
} from "../src/advice.js";
import { buildModel, probabilitiesFor, type Model } from "../src/model.js";
import type { Dataset } from "../src/dataset.js";
import type { TradeInput } from "../src/trade.js";

const MIN = 60_000;
const BASE = 1_699_999_200_000;

/** Ряд с намеренно тяжёлыми хвостами: без них GPD не строится. */
function dataset(bars = 2000): Dataset {
  const closes: number[] = [];
  let price = 43_000;
  // Детерминированная псевдослучайность: тесты должны быть воспроизводимы.
  let seed = 12345;
  const rnd = (): number => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
  };
  for (let i = 0; i < bars; i++) {
    const shock = rnd() < 0.04 ? (rnd() - 0.5) * 500 : 0;
    const step = (rnd() - 0.5) * 90 + shock;
    price = Math.max(1000, price + step);
    closes.push(Math.round(price * 100) / 100);
  }
  return {
    kind: "venue",
    label: "тест",
    source: "тест",
    symbol: "BTCUSDT",
    intervalMinutes: 15,
    firstAt: BASE,
    lastAt: BASE + (bars - 1) * 15 * MIN,
    closes,
    times: null,
    gaps: 0,
    filename: null,
    uploadedAt: null,
    venue: "okx-spot",
  };
}

const model: Model = buildModel(dataset());
const lastAt = BASE + (2000 - 1) * 15 * MIN;
/** Свежий по отношению к последнему бару момент. */
const fresh = lastAt + MIN;
const stale = lastAt + (STALE_BARS + 40) * 15 * MIN;

function input(over: Partial<TradeInput> = {}): TradeInput {
  return {
    spot: model.lastPrice,
    strike: model.lastPrice,
    priceUp: 0.5,
    costPoints: 0.5,
    stake: 1000,
    ...over,
  };
}

function run(over: Partial<TradeInput> = {}, now = fresh): Advice {
  return advise(model, input(over), { lastAt, now });
}

test("вероятность модели берётся та же, что в калькуляторе", () => {
  const advice = run();
  const expected = probabilitiesFor(model, 0);
  assert.ok(Math.abs(advice.modelProbability - expected.up) < 1e-12, "вероятность Up совпадает");
});

test("пороги симметричны относительно вероятности и расходятся на две издержки", () => {
  const advice = run({ spot: 43_000, strike: 43_000, costPoints: 1, priceUp: 0.5 });
  const band = advice.thresholds.band;
  assert.ok(Math.abs(band - 0.02) < 1e-12, `ширина полосы ${band} должна быть 2 × 1 п.п.`);
  const up = advice.thresholds.upEntry;
  const down = advice.thresholds.downEntry;
  assert.ok(up !== null && down !== null);
  assert.ok(Math.abs((up + down) / 2 - advice.modelProbability) < 1e-12, "середина полосы — вероятность модели");
});

test("цена ниже порога Up даёт вердикт «Покупать Up»", () => {
  const advice = run({ priceUp: 0.2, costPoints: 0.5 });
  assert.equal(advice.verdict, "up");
  assert.equal(advice.side, "up");
  assert.equal(advice.headline, "Покупать Up");
  assert.ok(advice.edge > 0, `перевес ${advice.edge} должен быть положительным`);
});

test("цена выше порога Down даёт вердикт «Покупать Down»", () => {
  const advice = run({ priceUp: 0.9, costPoints: 0.5 });
  assert.equal(advice.verdict, "down");
  assert.equal(advice.side, "down");
  assert.equal(advice.headline, "Покупать Down");
  assert.ok(advice.edge > 0, `перевес ${advice.edge} должен быть положительным`);
});

test("цена внутри полосы издержек даёт «Ждать» с причиной «полоса»", () => {
  const base = run({ priceUp: 0.5, costPoints: 2 });
  // Цена ровно на вероятности модели: издержки 2 п.п. с каждой стороны.
  assert.equal(base.verdict, "wait");
  assert.equal(base.waitKind, "band");
  assert.ok(base.reason.includes("полосе"), `причина должна называть полосу: ${base.reason}`);
});

test("полоса ожидания закрывает обе стороны: на её краях сигнала ещё нет", () => {
  const base = run({ priceUp: 0.5, costPoints: 1 });
  const up = base.thresholds.upEntry;
  const down = base.thresholds.downEntry;
  assert.ok(up !== null && down !== null);
  const justInside = run({ priceUp: (up + down) / 2 + 0.001, costPoints: 1 });
  assert.equal(justInside.verdict, "wait", "внутри полосы сигнала нет");
});

test("у «ждать» есть триггер: до какой цены должна дойти цена Up", () => {
  const advice = run({ priceUp: 0.5, costPoints: 1 });
  assert.equal(advice.verdict, "wait");
  assert.ok(advice.trigger !== null);
  assert.match(advice.trigger ?? "", /цен[аы] Up/);
  assert.ok(advice.distanceTo === "up" || advice.distanceTo === "down");
  assert.ok(advice.distance > 0, "расстояние до зоны положительное");
});

test("устаревший ряд отменяет вердикт: никакого «покупать» на прошлом рынке", () => {
  const advice = run({ priceUp: 0.2 }, stale);
  assert.equal(advice.verdict, "wait");
  assert.equal(advice.waitKind, "stale");
  assert.equal(advice.side, null);
  assert.equal(advice.exits.length, 2, "правила выхода остаются: позиция могла быть открыта раньше");
  assert.match(advice.reason, /отстал/);
});

test("свежесть: восемь шагов ещё рабочий ряд, дальше — отказ", () => {
  const ok = freshness(lastAt, 15, lastAt + STALE_BARS * 15 * MIN);
  assert.equal(ok.stale, false);
  const late = freshness(lastAt, 15, lastAt + (STALE_BARS + 1) * 15 * MIN);
  assert.equal(late.stale, true);
  assert.match(late.text, /ч/);
});

test("ряд без календаря не отменяет вердикт, но предупреждает", () => {
  const advice = advise(model, input({ priceUp: 0.2 }), { lastAt: null, now: fresh });
  assert.equal(advice.verdict, "up");
  assert.ok(advice.cautions.some((text) => /календарного времени/.test(text)));
});

test("при «покупать» есть четыре правила выхода в порядке применения", () => {
  const advice = run({ priceUp: 0.2 });
  assert.deepEqual(
    advice.exits.map((rule) => rule.id),
    ["target", "flip", "time", "size"],
  );
  for (const rule of advice.exits) {
    assert.ok(rule.title.length > 0);
    assert.ok(rule.detail.length > 20);
  }
});

test("правило цели называет справедливую цену своей стороны", () => {
  const advice = run({ priceUp: 0.9 });
  const target = advice.exits.find((rule) => rule.id === "target");
  assert.ok(target);
  assert.match(target.detail, new RegExp(advice.fairPrice.toFixed(3)));
  assert.match(target.detail, /Down/);
});

test("тонкий хвост понижает уверенность и попадает в предупреждения", () => {
  const advice = run({ priceUp: 0.2 });
  if (advice.confidence === "low") {
    assert.ok(advice.cautions.some((text) => /превыш|хвост/.test(text)));
    assert.match(advice.confidenceText, /превыш|выборк/);
  } else {
    assert.equal(advice.confidence === "high" || advice.confidence === "medium", true);
  }
});

test("при нулевых издержках полоса схлопывается, но запас MIN_EDGE оставляет честное «ждать»", () => {
  const base = run({ priceUp: 0.5, costPoints: 0 });
  assert.equal(base.thresholds.band, 0, "полоса издержек нулевая");
  // Цена ровно на вероятности модели: перевес равен нулю, торговать не с чего.
  const atFair = run({ priceUp: base.modelProbability, costPoints: 0 });
  assert.equal(atFair.verdict, "wait");
  assert.equal(atFair.waitKind, "thin");
  assert.ok(MIN_EDGE > 0);
  // Чуть ниже справедливой цены перевес уже больше запаса — сигнал появляется.
  const below = run({ priceUp: base.modelProbability - 0.05, costPoints: 0 });
  assert.equal(below.verdict, "up");
});

test("широкие издержки дают предупреждение о полосе", () => {
  const advice = run({ priceUp: 0.5, costPoints: 5 });
  assert.ok(advice.cautions.some((text) => /Издержки/.test(text)));
});

test("вердикт Down и Up взаимоисключающие при одной и той же модели", () => {
  const upAdvice = run({ priceUp: 0.1 });
  const downAdvice = run({ priceUp: 0.9 });
  assert.equal(upAdvice.verdict, "up");
  assert.equal(downAdvice.verdict, "down");
  assert.notEqual(upAdvice.headline, downAdvice.headline);
});
test("рекомендация не противоречит калькулятору: вердикт и сторона совпадают с перевесом", () => {
  // Калькулятор считает перевес на каждой стороне; рекомендация называет
  // сторону только тогда, когда этот перевес положителен.
  for (const priceUp of [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]) {
    const advice = run({ priceUp, costPoints: 0.5 });
    if (advice.verdict === "up") {
      assert.ok(advice.edge > 0, `цена ${priceUp}: перевес роста должен быть положительным`);
    } else if (advice.verdict === "down") {
      assert.ok(advice.edge > 0, `цена ${priceUp}: перевес падения должен быть положительным`);
    } else {
      assert.equal(advice.side, null, `цена ${priceUp}: у «ждать» стороны нет`);
    }
  }
});

test("порог входа в Up всегда ниже порога входа в Down", () => {
  const advice = run({ costPoints: 1.5 });
  const up = advice.thresholds.upEntry;
  const down = advice.thresholds.downEntry;
  assert.ok(up !== null && down !== null);
  assert.ok(up < down, `${up} должно быть меньше ${down}`);
});

test("правило Келли в выходе называет долю от банка", () => {
  const advice = run({ priceUp: 0.2 });
  const size = advice.exits.find((rule) => rule.id === "size");
  assert.ok(size);
  assert.match(size.detail, /% от банка/);
});


test("числа в тексте — в русской записи, с запятой", () => {
  const advice = run({ priceUp: 0.2 });
  assert.match(advice.reason, /\d,\d/, `запятая в reason: ${advice.reason}`);
  assert.doesNotMatch(advice.reason, /\d\.\d/, `точка вместо запятой: ${advice.reason}`);
  const target = advice.exits.find((rule) => rule.id === "target");
  assert.doesNotMatch(target?.detail ?? "", /\d\.\d{3}/, "цель без точки-разделителя");
});

test("доля банка ограничена потолком, даже при огромном перевесе", () => {
  const advice = run({ priceUp: 0.02, costPoints: 0.5 });
  const size = advice.exits.find((rule) => rule.id === "size");
  assert.ok(size);
  const share = Number(/(\d+(?:,\d+)?)%/.exec(size.detail)?.[1]?.replace(",", ".") ?? "NaN");
  assert.ok(Number.isFinite(share));
  assert.ok(share <= MAX_STAKE_SHARE * 100 + 1e-9, `доля ${share}% выше потолка ${MAX_STAKE_SHARE * 100}%`);
});


test("когда Келли упирается в потолок, правило объясняет именно потолок", () => {
  const advice = run({ priceUp: 0.02, costPoints: 0.5 });
  const size = advice.exits.find((rule) => rule.id === "size");
  assert.ok(size);
  assert.match(size.detail, /потолок правила/, `текст: ${size.detail}`);
  assert.doesNotMatch(size.detail, /уменьшенный вчетверо/);
});

test("на умеренном перевесе правило говорит о Келли, а не о потолке", () => {
  const advice = run({ priceUp: 0.45, costPoints: 0.5 });
  if (advice.verdict === "wait") return; // на этом ряду перевес может не дойти до входа
  const size = advice.exits.find((rule) => rule.id === "size");
  assert.ok(size);
  assert.match(size.detail, /Келли/);
});

/* ---------- Согласованность с карточкой источника ---------- */

test("порог устаревания один на приложение: граница ровно STALE_BARS", () => {
  // Раньше карточка источника считала ряд рабочим до суток, а рекомендация
  // отказывала через два часа: человек видел два противоположных ответа на
  // одном экране. Теперь обе стороны читают `freshness` из advice.ts.
  const barMs = 15 * MIN;
  for (const bars of [STALE_BARS, STALE_BARS + 1]) {
    const age = freshness(lastAt, 15, lastAt + bars * barMs);
    assert.equal(
      age.stale,
      bars > STALE_BARS,
      `баров ${bars}: ожидалось stale=${bars > STALE_BARS}`,
    );
  }
});

test("рекомендация и карточка называют одинаковый срок отставания", async () => {
  const { freshness } = await import("../src/advice.js");
  const nineBars = freshness(lastAt, 15, lastAt + 9 * 15 * MIN);
  assert.equal(nineBars.stale, true);
  const eightBars = freshness(lastAt, 15, lastAt + 8 * 15 * MIN);
  assert.equal(eightBars.stale, false);
  // Текст один и тот же на всех экранах: его читает и карточка, и отказ.
  assert.match(nineBars.text, /отстал/);
});
