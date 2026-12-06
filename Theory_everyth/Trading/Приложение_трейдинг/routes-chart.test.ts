/**
 * Маршруты графика: параметры tf и depth, окна и отдача статики.
 *
 * Проверяем на собранном Hono-приложении без сети: строится тот же экран, что
 * увидит человек, и в нём видно, какой таймфрейм и какая глубина выбраны.
 */

import { test, after } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const dir = mkdtempSync(join(tmpdir(), "iskra-routes-"));
process.env.DATA_DIR = dir;
process.env.APP_BASE_PATH = "/analiz-ekstremalnykh-dvizhenij-btc";

const { createRoutes } = await import("../src/routes.js");
const store = await import("../src/storage.js");
const data = await import("../src/data.js");

// Статика отдаётся из ./static относительно рабочего каталога — так же, как
// в собранном runtime. Каталог проекта приходит от сборщика тестов:
// import.meta.url здесь указывает на собранный бандл, а не на исходники.
const projectDir = process.env.APP_PROJECT_DIR ?? process.cwd();

after(() => {
  process.chdir(projectDir);
  rmSync(dir, { recursive: true, force: true });
});

function app() {
  return createRoutes();
}

async function get(path: string): Promise<Response> {
  return app().request(`http://localhost${path}`, { method: "GET" });
}

test("экран отдаёт свечной график по умолчанию", async () => {
  store.clearSeries();
  const response = await get("/?refresh=0");
  assert.equal(response.status, 200);
  const html = await response.text();
  assert.match(html, /id="chart"/);
  assert.match(html, /chart__svg/);
  assert.match(html, /tf=15m/, "текущий таймфрейм 15 минут");
});

test("tf=1h меняет интервал графика", async () => {
  const response = await get("/?refresh=0&tf=1h");
  assert.equal(response.status, 200);
  const html = await response.text();
  assert.match(html, /tf=1h&depth=/);
  assert.match(html, /aria-label="Таймфрейм"/);
  // Подпись KPI интервала — «1 час».
  assert.match(html, /1 час/);
});

test("неизвестный tf не ломает экран, берётся 15 минут", async () => {
  const response = await get("/?refresh=0&tf=7m");
  assert.equal(response.status, 200);
  const html = await response.text();
  assert.match(html, /tf=15m&depth=/);
});

test("depth=384 увеличивает окно, но не выходит за ряд", async () => {
  const response = await get("/?refresh=0&depth=384");
  const html = await response.text();
  assert.match(html, /depth=384/);
  assert.match(html, /Свечей на экране/);
});

test("неизвестная глубина откатывается к 96", async () => {
  const response = await get("/?refresh=0&depth=1");
  const html = await response.text();
  assert.match(html, /depth=96&|depth=96"/);
});

test("спот и страйк из запроса попадают на график", async () => {
  const response = await get("/?refresh=0&spot=43210&strike=43500");
  const html = await response.text();
  assert.match(html, /спот 43\s?210/);
  assert.match(html, /страйк 43\s?500/);
});

test("файл скрипта и стилей отдаётся по адресу приложения", async () => {
  process.chdir(projectDir);
  const app = createRoutes();
  for (const name of ["screen.js", "app.css"]) {
    const response = await app.request(`http://localhost/${name}`, { method: "GET" });
    assert.equal(response.status, 200, `${name} должен отдаваться`);
    const text = await response.text();
    assert.ok(text.length > 100, `${name} не пустой`);
  }
});

test("скрипт содержит подсказку графика, а не только калькулятор", async () => {
  process.chdir(projectDir);
  const app = createRoutes();
  const response = await app.request("http://localhost/screen.js", { method: "GET" });
  const text = await response.text();
  assert.match(text, /data-chart-tip/);
  assert.match(text, /data-chart/);
  assert.match(text, /bindCalculator/);
});

/* ---------- Рекомендация в JSON ---------- */

/**
 * Свежий ряд для проверок рекомендации.
 *
 * Встроенная история — снимок прошлого месяца, и рекомендация по ней честно
 * отвечает «ждать». Чтобы проверить сами вердикты, подкладываем ряд, у
 * которого последний бар только что закрылся.
 */
function seedFresh(count = 1500): void {
  const step = 900_000;
  const lastAt = Math.floor(Date.now() / step) * step - step;
  const first = lastAt - (count - 1) * step;
  const bars: { openTime: number; open: number; high: number; low: number; close: number }[] = [];
  let seed = 987654321;
  const rnd = (): number => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
  };
  let price = 43_000;
  for (let i = 0; i < count; i++) {
    const open = price;
    const shock = rnd() < 0.04 ? (rnd() - 0.5) * 600 : 0;
    price = Math.max(1000, price + (rnd() - 0.5) * 90 + shock);
    const close = Math.round(price * 100) / 100;
    bars.push({
      openTime: first + i * step,
      open,
      high: Math.max(open, close) + 25,
      low: Math.min(open, close) - 25,
      close,
    });
  }
  data.applyBars({
    venue: "okx-spot",
    label: "OKX BTC-USDT, 15m",
    symbol: "BTC-USDT",
    intervalMinutes: 15,
    bars,
    source: "тестовая свежая серия",
  });
}

test("api/advice отдаёт вердикт, пороги и правила выхода", async () => {
  seedFresh();
  store.clearSeries();
  const response = await get("/api/advice?refresh=0");
  assert.equal(response.status, 200);
  const body = (await response.json()) as {
    ok: boolean;
    advice: { verdict: string; thresholds: { upEntry: number | null; downEntry: number | null }; exits: unknown[] };
  };
  assert.equal(body.ok, true);
  assert.ok(["up", "down", "wait"].includes(body.advice.verdict));
  assert.ok(body.advice.thresholds !== undefined);
  assert.ok(Array.isArray(body.advice.exits));
});

test("api/advice: дешёвая цена Up даёт вердикт роста", async () => {
  seedFresh();
  const response = await get("/api/advice?spot=43000&strike=43000&price=0.05&costs=0.5");
  const body = (await response.json()) as { ok: boolean; advice: { verdict: string; side: string | null } };
  assert.equal(body.ok, true);
  assert.equal(body.advice.verdict, "up");
  assert.equal(body.advice.side, "up");
});

test("api/advice: дорогая цена Up даёт вердикт падения", async () => {
  seedFresh();
  const response = await get("/api/advice?spot=43000&strike=43000&price=0.95&costs=0.5");
  const body = (await response.json()) as { ok: boolean; advice: { verdict: string; side: string | null } };
  assert.equal(body.advice.verdict, "down");
  assert.equal(body.advice.side, "down");
});

test("устаревший встроенный ряд: рекомендация прямо говорит, что рынок уже другой", async () => {
  store.clearSeries();
  data.invalidate();
  const response = await get("/api/advice?refresh=0&spot=43000&strike=43000&price=0.05&costs=0.5");
  assert.equal(response.status, 200);
  const body = (await response.json()) as { ok: boolean; advice: { verdict: string; waitKind: string | null; side: string | null } };
  assert.equal(body.ok, true);
  assert.equal(body.advice.verdict, "wait");
  assert.equal(body.advice.waitKind, "stale");
  assert.equal(body.advice.side, null);
});

test("api/advice: некорректная цена отвергается с понятной ошибкой", async () => {
  const response = await get("/api/advice?spot=43000&price=5&costs=0.5");
  assert.equal(response.status, 422);
  const body = (await response.json()) as { ok: boolean; error: string };
  assert.equal(body.ok, false);
  assert.match(body.error, /Цена Up/);
});

test("экран показывает карточку рекомендации", async () => {
  seedFresh();
  const response = await get("/?refresh=0&spot=43000&strike=43000&price=0.2&costs=0.5");
  const html = await response.text();
  assert.match(html, /id="advice"/);
  assert.match(html, /Покупать Up|Ждать|Покупать Down/);
});

/* ---------- Диагностика источника в JSON ---------- */

test("api/refresh отдаёт диагностику: адрес OKX, прокси и предупреждения", async () => {
  const response = await get("/api/refresh");
  assert.equal(response.status, 200);
  const body = (await response.json()) as {
    ok: boolean;
    diagnostics: {
      base: string;
      baseSource: string;
      network: { httpsProxy: string | null; envProxyFlag: boolean };
      networkText: string;
      warnings: string[];
    };
  };
  assert.equal(body.ok, true);
  assert.match(body.diagnostics.base, /okx\.com/);
  assert.ok(["default", "env"].includes(body.diagnostics.baseSource));
  assert.equal(typeof body.diagnostics.network.envProxyFlag, "boolean");
  assert.equal(typeof body.diagnostics.networkText, "string");
  assert.ok(Array.isArray(body.diagnostics.warnings));
});

test("api/refresh не отдаёт пароль прокси даже если он задан в окружении", async () => {
  const before = process.env.HTTPS_PROXY;
  process.env.HTTPS_PROXY = "http://user:supersecret@proxy.corp.local:3128";
  try {
    const response = await get("/api/refresh");
    const text = await response.text();
    assert.doesNotMatch(text, /supersecret/, "пароль прокси попал в ответ");
    assert.doesNotMatch(text, /user:/, "логин прокси попал в ответ");
    assert.match(text, /proxy\.corp\.local:3128/, "хост и порт должны быть видны");
  } finally {
    if (before === undefined) delete process.env.HTTPS_PROXY;
    else process.env.HTTPS_PROXY = before;
  }
});

test("экран показывает диагностику источника с адресом и путём", async () => {
  const response = await get("/?refresh=0");
  const html = await response.text();
  assert.match(html, /Диагностика источника/);
  assert.match(html, /api\/v5\/market\/history-candles/);
  assert.match(html, /okx\.com/);
});
