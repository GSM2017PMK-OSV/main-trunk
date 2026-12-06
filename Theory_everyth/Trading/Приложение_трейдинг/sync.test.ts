/**
 * Загрузчик свечей OKX: сеть, страницы, докачка и предохранители.
 *
 * Сеть подменяется функцией fetch, поэтому тест не ходит наружу и проверяет
 * ровно то, что зависит от кода приложения: таймаут, текст ошибки, разбивку
 * на страницы, остановку по пределу баров и поведение при пустой странице.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { OKX, mergeBars, type Bar } from "../src/market.js";
import { BACKFILL_PAGES, fetchBars, fetchFresh, MAX_FETCH_BARS, OPEN_PAGES, type FetchLike } from "../src/sync.js";

function bar(openTime: number, close: number): (string | number)[] {
  return [String(openTime), "1", "1", "1", String(close), "1", "1", "1", "1"];
}

function okxPage(bars: readonly Bar[]): unknown {
  return { code: "0", msg: "", data: bars.map((b) => bar(b.openTime, b.close)) };
}

/** Считающий заглушечный fetch: отдаёт страницы по календарю вниз. */
function pagedFetch(pageSize: number, total: number, calls?: string[]): FetchLike {
  let served = 0;
  return async (url) => {
    calls?.push(url);
    const remaining = total - served;
    const take = Math.min(pageSize, Math.max(0, remaining));
    const after = Number(new URL(url).searchParams.get("after") ?? Number.NaN);
    const newest = Number.isFinite(after) ? after : 100_000_000_000;
    const bars: Bar[] = [];
    for (let i = 0; i < take; i++) {
      bars.push({ openTime: newest - (i + 1) * 900_000, close: 100 + served + i });
    }
    served += take;
    return { ok: true, status: 200, json: async () => okxPage(bars) };
  };
}

test("fetchBars: одна страница возвращает бары по возрастанию времени", async () => {
  const result = await fetchBars(OKX, {
    pages: 1,
    fetchImpl: pagedFetch(300, 300),
  });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.bars.length, 300);
  assert.equal(result.pages, 1);
  const times = result.bars.map((b) => b.openTime);
  assert.deepEqual(times, times.slice().sort((a, b) => a - b));
});

test("fetchBars: несколько страниц собираются в один непрерывный ряд", async () => {
  const result = await fetchBars(OKX, { pages: 3, fetchImpl: pagedFetch(300, 900) });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.bars.length, 900);
  assert.equal(result.pages, 3);
  for (let i = 1; i < result.bars.length; i++) {
    const diff = (result.bars[i]?.openTime ?? 0) - (result.bars[i - 1]?.openTime ?? 0);
    assert.equal(diff, 900_000, `разрыв на позиции ${i}`);
  }
});

test("fetchBars: предел баров останавливает загрузку раньше запрошенных страниц", async () => {
  // 30 страниц по 300 баров — это 9000 баров при пределе 6000.
  const result = await fetchBars(OKX, { pages: 30, fetchImpl: pagedFetch(300, 100_000) });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.bars.length, MAX_FETCH_BARS);
  assert.ok(result.pages < 30, `страниц ${result.pages}, ожидалось меньше 30`);
});

test("fetchBars: пустая страница завершает цикл, накопленное сохраняется", async () => {
  let call = 0;
  const fetchImpl: FetchLike = async () => {
    call += 1;
    const data = call === 1 ? [bar(1000, 1), bar(2000, 2), bar(3000, 3)] : [];
    return { ok: true, status: 200, json: async () => ({ code: "0", data }) };
  };
  const result = await fetchBars(OKX, { pages: 5, fetchImpl });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.bars.length, 3);
  assert.equal(result.pages, 2);
});

test("fetchBars: HTTP-ошибка становится понятным текстом, а не исключением", async () => {
  const fetchImpl: FetchLike = async () => ({ ok: false, status: 429, json: async () => ({}) });
  const result = await fetchBars(OKX, { pages: 1, fetchImpl });
  assert.equal(result.ok, false);
  if (result.ok) return;
  assert.match(result.error, /429/);
});

test("fetchBars: исключение сети перехватывается и попадает в текст ошибки", async () => {
  const fetchImpl: FetchLike = async () => {
    throw new Error("getaddrinfo EAI_AGAIN www.okx.com");
  };
  const result = await fetchBars(OKX, { pages: 1, fetchImpl });
  assert.equal(result.ok, false);
  if (result.ok) return;
  assert.match(result.error, /EAI_AGAIN|DNS|прокси/i);
});

test("fetchBars: ошибка кода биржи прерывает загрузку", async () => {
  const fetchImpl: FetchLike = async () => ({
    ok: true,
    status: 200,
    json: async () => ({ code: "50011", msg: "Too Many Requests", data: [] }),
  });
  const result = await fetchBars(OKX, { pages: 1, fetchImpl });
  assert.equal(result.ok, false);
  if (result.ok) return;
  assert.match(result.error, /50011/);
});

test("fetchFresh: первый запуск без сохранённого ряда берёт одну страницу", async () => {
  const calls: string[] = [];
  const result = await fetchFresh(OKX, null, { fetchImpl: pagedFetch(300, 300, calls) });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.pages, 1);
  assert.equal(calls.length, 1);
});

test("fetchFresh: сохранённый хвост не перечитывается, новые бары добавляются", async () => {
  // Сохранённый ряд кончается на 10 000; биржа отдаёт более свежие бары.
  const saved: Bar[] = [
    { openTime: 8_200_000, close: 2 },
    { openTime: 9_100_000, close: 3 },
    { openTime: 10_000_000, close: 4 },
  ];
  const calls: string[] = [];
  const fetchImpl: FetchLike = async (url) => {
    calls.push(url);
    const after = new URL(url).searchParams.get("after");
    // Первая страница — без after, только свежие бары; дальше — назад по времени.
    const data = after === null
      ? [bar(10_900_000, 5), bar(10_000_000, 4)]
      : [bar(9_100_000, 3), bar(8_200_000, 2)];
    return { ok: true, status: 200, json: async () => ({ code: "0", data }) };
  };
  const result = await fetchFresh(OKX, saved, { fetchImpl, maxPages: 3 });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.pages, 1, "перекрытие нашлось на первой странице");
  const merged = mergeBars(saved, result.bars);
  assert.deepEqual(merged.bars.map((b) => b.openTime), [8_200_000, 9_100_000, 10_000_000, 10_900_000]);
  assert.equal(merged.added, 1);
});

test("fetchFresh: при длинном простое страницы идут назад, пока не найдут хвост", async () => {
  const saved: Bar[] = [{ openTime: 1_000_000, close: 1 }];
  const calls: string[] = [];
  const fetchImpl: FetchLike = async (url) => {
    calls.push(url);
    const after = new URL(url).searchParams.get("after");
    const newest = after === null ? 20_000_000 : Number(after);
    const data = [
      bar(newest, 5),
      bar(newest - 900_000, 4),
      bar(newest - 1_800_000, 3),
    ];
    return { ok: true, status: 200, json: async () => ({ code: "0", data }) };
  };
  const result = await fetchFresh(OKX, saved, { fetchImpl, maxPages: 4 });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.ok(result.pages > 1, `страниц ${result.pages}, ожидалось больше одной`);
  assert.ok(calls.length > 1);
});

test("fetchBars: докачка истории идёт столько страниц, сколько запрошено", async () => {
  const calls: string[] = [];
  const result = await fetchBars(OKX, {
    pages: 4,
    fetchImpl: pagedFetch(300, 100_000, calls),
  });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.pages, 4);
  assert.equal(calls.length, 4);
  assert.equal(result.bars.length, 1200);
});

test("fetchBars: каждая следующая страница запрашивается от самого старого бара", async () => {
  const calls: string[] = [];
  await fetchBars(OKX, { pages: 2, fetchImpl: pagedFetch(300, 600, calls) });
  assert.equal(calls.length, 2);
  const second = Number(new URL(calls[1] ?? "").searchParams.get("after"));
  assert.ok(Number.isFinite(second), "во втором запросе должен быть параметр after");
  // Вторая страница должна начинаться раньше самого старого бара первой.
  assert.ok(second < 100_000_000_000);
});

/* ---------- Политика обновления при открытии ---------- */

import { decideRefresh, MIN_REFRESH_INTERVAL_MS, shouldAttempt } from "../src/sync.js";

const NOW = 1_796_502_600_000; // 2026-12-05 20:30 UTC

function plan(over: Partial<Parameters<typeof decideRefresh>[0]> = {}) {
  return decideRefresh({
    venueId: OKX.id,
    bars: 3000,
    lastAt: NOW - 20 * 60_000,
    now: NOW,
    intervalMinutes: 15,
    minBars: 1200,
    ...over,
  });
}

test("decideRefresh: ряд OKX отстал на один бар — обычное открытие", () => {
  assert.deepEqual(plan(), { kind: "incremental", pages: OPEN_PAGES });
});

test("decideRefresh: свежий ряд не обновляется", () => {
  assert.equal(plan({ lastAt: NOW - 60_000 }).kind, "skip");
});

test("decideRefresh: ряд чужой площадки заменяется целиком", () => {
  const decision = plan({ venueId: "binance-spot" });
  assert.equal(decision.kind, "replace");
  if (decision.kind !== "replace") return;
  assert.equal(decision.pages, BACKFILL_PAGES);
  assert.match(decision.reason, /площадк/i);
});

test("decideRefresh: ряд короче минимума заменяется целиком", () => {
  const decision = plan({ bars: 800 });
  assert.equal(decision.kind, "replace");
});

test("decideRefresh: ряд без календарной привязки заменяется целиком", () => {
  assert.equal(plan({ lastAt: null }).kind, "replace");
});

test("decideRefresh: большой простой включает глубокую докачку", () => {
  const decision = plan({ lastAt: NOW - 20 * 24 * 60 * 60_000 });
  assert.equal(decision.kind, "incremental");
  if (decision.kind !== "incremental") return;
  assert.equal(decision.pages, BACKFILL_PAGES);
});

test("decideRefresh: моложе одного шага бара — пропуск с причиной", () => {
  const decision = plan({ lastAt: NOW - 5 * 60_000 });
  assert.equal(decision.kind, "skip");
  if (decision.kind !== "skip") return;
  assert.match(decision.reason, /свеж/i);
});

test("shouldAttempt: повторный запрос не чаще минуты", () => {
  assert.equal(shouldAttempt(null, NOW), true);
  assert.equal(shouldAttempt(NOW - MIN_REFRESH_INTERVAL_MS - 1, NOW), true);
  assert.equal(shouldAttempt(NOW - 1000, NOW), false);
});

/* ---------- Разбор вложенной причины сетевой ошибки ---------- */

test("explainCause: причина лежит в cause, а не в message", async () => {
  const { explainNetworkError } = await import("../src/sync.js");
  const inner = Object.assign(new Error("connect ECONNREFUSED 127.0.0.1:9"), { code: "ECONNREFUSED" });
  const outer = new TypeError("fetch failed", { cause: inner });
  const text = explainNetworkError(outer);
  assert.match(text, /ECONNREFUSED/);
  assert.doesNotMatch(text, /TypeError|fetch failed/);
});

test("explainCause: DNS во вложенной причине распознаётся", async () => {
  const { explainNetworkError } = await import("../src/sync.js");
  const inner = Object.assign(new Error("getaddrinfo EAI_AGAIN www.okx.com"), { code: "EAI_AGAIN" });
  const outer = new TypeError("fetch failed", { cause: inner });
  assert.match(explainNetworkError(outer), /EAI_AGAIN/);
});

test("explainCause: таймаут объясняется человеческим текстом", async () => {
  const { explainNetworkError } = await import("../src/sync.js");
  const outer = new DOMException("The operation was aborted due to timeout", "TimeoutError");
  assert.match(explainNetworkError(outer), /8 секунд|не ответила/i);
});

/* ---------- Диагностика: адрес запроса и параметр limit ---------- */

test("адрес страницы всегда несёт limit: без него OKX режет ответ до 100 баров", async () => {
  // Проверено на живом API: history-candles без limit отдаёт 100 баров,
  // хотя pageLimit площадки — 300. Пагинация тогда молча теряет историю.
  const calls: string[] = [];
  await fetchBars(OKX, { pages: 1, fetchImpl: pagedFetch(300, 300, calls) });
  assert.equal(calls.length, 1);
  const url = new URL(calls[0] ?? "");
  assert.equal(url.searchParams.get("limit"), "300", `в URL нет limit: ${calls[0]}`);
});

test("адрес второй страницы несёт и after, и limit", async () => {
  const calls: string[] = [];
  await fetchBars(OKX, { pages: 2, fetchImpl: pagedFetch(300, 600, calls) });
  assert.equal(calls.length, 2);
  const url = new URL(calls[1] ?? "");
  assert.ok(url.searchParams.get("after") !== null, "у второй страницы нет after");
  assert.equal(url.searchParams.get("limit"), "300", "у второй страницы нет limit");
});

test("докачка хвоста тоже просит полную страницу", async () => {
  const calls: string[] = [];
  const saved: Bar[] = [{ openTime: 100_000_000_000 - 60 * 900_000, close: 100 }];
  await fetchFresh(OKX, saved, { maxPages: 1, fetchImpl: pagedFetch(300, 300, calls) });
  const url = new URL(calls[0] ?? "");
  assert.equal(url.searchParams.get("limit"), "300");
});

test("ошибка HTTP показывает адрес запроса, а не только код", async () => {
  const { fetchBars: fetchOnce } = await import("../src/sync.js");
  const result = await fetchOnce(OKX, {
    pages: 1,
    fetchImpl: async () => ({ ok: false, status: 403, json: async () => ({}) }),
  });
  assert.equal(result.ok, false);
  if (result.ok) return;
  assert.match(result.error, /403/);
  assert.match(result.error, /okx\.com/, `в ошибке нет адреса: ${result.error}`);
  assert.match(result.error, /instId=BTC-USDT/, `в ошибке нет параметров: ${result.error}`);
});
