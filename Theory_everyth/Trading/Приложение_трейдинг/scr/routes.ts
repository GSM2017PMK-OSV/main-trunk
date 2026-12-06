import { Hono } from "hono";
import { APP_STYLESHEET_PATH, appBasePath, appStylesheetResponse } from "@iskra/apps";
import { serveStatic } from "@hono/node-server/serve-static";
import { activeData, candlesOf, datasetHasTime, datasetOhlc, resetDataset, uploadDataset, type ActiveData } from "./data.js";
import { refreshOnOpen, refreshState, resetRefreshState } from "./refresh.js";
import { OKX } from "./market.js";
import { DEFAULT_DEPTH, DEFAULT_TIMEFRAME, chartWindow, parseDepth, timeframeById } from "./candles.js";
import { MAX_UPLOAD_BYTES } from "./dataset.js";
import { evaluateTrade, ladder, parseTrade } from "./trade.js";
import { advise, type Advice } from "./advice.js";
import { diagnoseSource } from "./diagnostics.js";
import { createEntry, entries, entryStats, removeEntry } from "./storage.js";
import { screen, type ScreenView } from "./views.js";

const MAX_TEXT = 240;

/** Адрес экрана под базовым путём приложения: относительный redirect после
 *  POST ушёл бы внутрь /entries, потому что браузер считает его от текущего
 *  пути, а не от корня приложения. */
function screenPath(query: string): string {
  const base = appBasePath();
  return `${base === "/" ? "" : base}/?${query}`;
}

function numberFrom(value: string | undefined, fallback: number): number {
  if (value === undefined || value.trim() === "") return fallback;
  const parsed = Number(value.trim().replace(/\s+/g, "").replace(",", "."));
  return Number.isFinite(parsed) ? parsed : fallback;
}

function viewFromQuery(query: Record<string, string>, data: ActiveData): ScreenView {
  const spotText = query.spot ?? String(data.model.lastPrice);
  const strikeText = query.strike ?? "";
  const priceText = query.price ?? "0.50";
  const costsText = query.costs ?? "0.5";
  const stakeText = query.stake ?? "1000";
  const parsed = parseTrade({
    spot: spotText,
    strike: strikeText,
    price: priceText,
    costs: costsText,
    stake: stakeText,
  });
  const spot = numberFrom(spotText, data.model.lastPrice);
  if (!parsed.ok) {
    return {
      spot,
      strike: numberFrom(strikeText, spot),
      priceUp: numberFrom(priceText, 0.5),
      costPoints: numberFrom(costsText, 0.5),
      stake: numberFrom(stakeText, 0),
      result: null,
      error: parsed.error,
    };
  }
  return {
    spot: parsed.input.spot,
    strike: parsed.input.strike,
    priceUp: parsed.input.priceUp,
    costPoints: parsed.input.costPoints,
    stake: parsed.input.stake,
    result: evaluateTrade(data.model, parsed.input),
    error: null,
  };
}

/** Рекомендация для текущих параметров и активного ряда. */
function adviceFor(data: ActiveData, view: ScreenView): Advice | null {
  if (!view.result) return null;
  return advise(data.model, view.result.input, {
    lastAt: data.dataset.lastAt,
    now: Date.now(),
    intervalMinutes: data.dataset.intervalMinutes,
  });
}

function noticeOf(query: Record<string, string>): string | null {
  if (typeof query.notice !== "string") return null;
  return query.notice.slice(0, MAX_TEXT);
}

async function readUpload(body: Record<string, unknown>): Promise<
  { ok: true; text: string; name: string } | { ok: false; error: string }
> {
  const file = body.file;
  if (!(file instanceof File)) {
    return { ok: false, error: "Прикрепите CSV-файл с историей цен." };
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return { ok: false, error: "Файл больше 8 МБ — сократите историю." };
  }
  const text = await file.text();
  const name = (file.name || "history.csv").slice(0, 120);
  return { ok: true, text, name };
}

export function createRoutes(): Hono {
  const ui = new Hono();

  ui.get(`/${APP_STYLESHEET_PATH}`, (context) => appStylesheetResponse(context.req.raw));
  ui.get("/screen.js", serveStatic({ root: "./static", path: "screen.js" }));
  ui.get("/app.css", serveStatic({ root: "./static", path: "app.css" }));

  ui.get("/", async (context) => {
    const query = context.req.query();
    // Обновление при открытии: экран ждёт биржу не дольше бюджета, остальное
    // доезжает фоном. Ручной запуск (?refresh=0) сеть не трогает.
    const manual = query.refresh === "0";
    const refresh = manual
      ? null
      : await refreshOnOpen().catch(() => null);
    const data = activeData();
    const view = viewFromQuery(query, data);
    // Итог обновления показывается в карточке данных своим тоном;
    // верхняя строка — только для явных уведомлений (ручная загрузка и т.п.).
    const notice = noticeOf(query);
    const timeframe = timeframeById(query.tf ?? DEFAULT_TIMEFRAME);
    const depth = parseDepth(query.depth ?? String(DEFAULT_DEPTH));
    const base = candlesOf(data.dataset);
    return context.html(
      screen(context, {
        view,
        ledger: entries(),
        stats: entryStats(),
        rows: ladder(data.model, view.spot || data.model.lastPrice),
        data,
        notice,
        refresh,
        advice: adviceFor(data, view),
        chart: {
          candles: chartWindow(base, timeframe.minutes, depth),
          timeframe: timeframe.id,
          depth,
          realOhlc: datasetOhlc(data.dataset),
          totalBars: base.length,
          timeKnown: datasetHasTime(data.dataset),
        },
      }),
    );
  });

  /** Ручное обновление: кнопка на карточке данных. */
  ui.post("/refresh", async (context) => {
    resetRefreshState();
    const result = await refreshOnOpen({ budgetMs: 8000 });
    return context.redirect(screenPath(`notice=${encodeURIComponent(result.message)}`), 303);
  });

  /** Состояние обновления: площадка, свежесть, последняя попытка и ошибка. */
  ui.get("/api/refresh", (context) => {
    const data = activeData();
    const state = refreshState();
    return context.json({
      ok: true,
      venue: OKX.id,
      venueLabel: OKX.label,
      source: {
        kind: data.dataset.kind,
        venue: data.dataset.venue,
        label: data.dataset.label,
        bars: data.model.bars,
        lastAt: data.dataset.lastAt,
        firstAt: data.dataset.firstAt,
        ageMinutes:
          data.dataset.lastAt === null ? null : Math.round((Date.now() - data.dataset.lastAt) / 60_000),
      },
      refresh: state,
      // Куда приложение ходит и что видит про сеть: без этого сбой
      // «биржа недоступна» не отличить от неверного адреса или закрытого egress.
      diagnostics: diagnoseSource(),
    });
  });

  // Калькулятор отвечает JSON: экран обновляет блок результата без перезагрузки.
  ui.post("/api/evaluate", async (context) => {
    let payload: unknown;
    try {
      payload = await context.req.json();
    } catch {
      return context.json({ ok: false, error: "Ожидался JSON." }, 400);
    }
    const parsed = parseTrade((payload ?? {}) as Record<string, unknown>);
    if (!parsed.ok) return context.json({ ok: false, error: parsed.error }, 422);
    const data = activeData();
    return context.json({ ok: true, result: evaluateTrade(data.model, parsed.input) });
  });

  /**
   * Рекомендация в JSON: вердикт, пороги и правила выхода.
   *
   * Параметры те же, что у калькулятора: без них берутся значения по
   * умолчанию, и рекомендация описывает середину полосы ожидания.
   */
  ui.get("/api/advice", (context) => {
    const query = context.req.query();
    const data = activeData();
    const view = viewFromQuery(query, data);
    if (!view.result) {
      return context.json({ ok: false, error: view.error ?? "Нет расчёта" }, 422);
    }
    const advice = adviceFor(data, view);
    return context.json({ ok: true, advice, source: { lastAt: data.dataset.lastAt, kind: data.dataset.kind } });
  });

  ui.get("/api/ladder", (context) => {
    const raw = context.req.query("spot");
    const data = activeData();
    const spot = raw ? Number(raw.replace(",", ".")) : data.model.lastPrice;
    if (!Number.isFinite(spot) || spot <= 0) {
      return context.json({ ok: false, error: "Цена BTC должна быть больше нуля." }, 422);
    }
    return context.json({ ok: true, spot, rows: ladder(data.model, spot) });
  });

  /** Сводка по активному ряду: карточка источника на экране и проверки. */
  ui.get("/api/data", (context) => {
    const data = activeData();
    return context.json({
      ok: true,
      source: {
        kind: data.dataset.kind,
        venue: data.dataset.venue,
        label: data.dataset.label,
        origin: data.dataset.source,
        symbol: data.dataset.symbol,
        intervalMinutes: data.dataset.intervalMinutes,
        bars: data.model.bars,
        firstAt: data.dataset.firstAt,
        lastAt: data.dataset.lastAt,
        gaps: data.dataset.gaps,
        uploadedAt: data.dataset.uploadedAt,
      },
      stats: {
        firstPrice: data.model.firstPrice,
        lastPrice: data.model.lastPrice,
        minPrice: data.model.minPrice,
        maxPrice: data.model.maxPrice,
        dailyVol: data.model.dailyVol,
        kurtosis: data.model.kurtosis,
        regime: data.model.currentRegime,
        regimeLabel: data.model.regimes[data.model.currentRegime]?.label ?? "",
        builtAt: data.builtAt,
      },
    });
  });

  ui.post("/api/data", async (context) => {
    const contentType = context.req.header("content-type") ?? "";
    if (!contentType.includes("multipart/form-data")) {
      return context.json({ ok: false, error: "Ожидалась форма с файлом CSV." }, 415);
    }
    let body: Record<string, unknown>;
    try {
      body = (await context.req.parseBody()) as Record<string, unknown>;
    } catch {
      return context.json({ ok: false, error: "Не удалось прочитать форму." }, 400);
    }
    const upload = await readUpload(body);
    if (!upload.ok) return context.json({ ok: false, error: upload.error }, 422);
    const result = uploadDataset(upload.text, upload.name);
    if (!result.ok) return context.json({ ok: false, error: result.error }, 422);
    return context.json({
      ok: true,
      source: {
        kind: result.data.dataset.kind,
        label: result.data.dataset.label,
        bars: result.data.model.bars,
      },
    });
  });

  ui.post("/data", async (context) => {
    let body: Record<string, unknown>;
    try {
      body = (await context.req.parseBody()) as Record<string, unknown>;
    } catch {
      return context.redirect(screenPath("notice=Не удалось прочитать форму."), 303);
    }
    const action = typeof body.action === "string" ? body.action : "upload";
    if (action === "reset") {
      resetDataset();
      return context.redirect(screenPath("notice=Возвращена встроенная история Binance."), 303);
    }
    const upload = await readUpload(body);
    if (!upload.ok) {
      return context.redirect(screenPath(`notice=${encodeURIComponent(upload.error)}`), 303);
    }
    const result = uploadDataset(upload.text, upload.name);
    if (!result.ok) {
      return context.redirect(screenPath(`notice=${encodeURIComponent(result.error)}`), 303);
    }
    const message = `Загружено: ${result.data.model.bars} наблюдений, ряд пересобран.`;
    return context.redirect(screenPath(`notice=${encodeURIComponent(message)}`), 303);
  });

  ui.post("/api/entries", async (context) => {
    let payload: unknown;
    try {
      payload = await context.req.json();
    } catch {
      return context.json({ ok: false, error: "Ожидался JSON." }, 400);
    }
    const parsed = parseTrade((payload ?? {}) as Record<string, unknown>);
    if (!parsed.ok) return context.json({ ok: false, error: parsed.error }, 422);
    const data = activeData();
    const result = evaluateTrade(data.model, parsed.input);
    const entry = createEntry({
      spot: parsed.input.spot,
      strike: parsed.input.strike,
      priceUp: parsed.input.priceUp,
      costPoints: parsed.input.costPoints,
      stake: parsed.input.stake,
      side: result.best.side,
      modelProbability: Math.round(result.best.modelProbability * 10000) / 10000,
      edge: Math.round(result.best.edge * 10000) / 10000,
      expectedProfit: Math.round(result.expectedProfit * 100) / 100,
      regime: result.probabilities.regimeLabel,
    });
    return context.json({ ok: true, entry }, 201);
  });

  ui.get("/api/entries", (context) => context.json({ ok: true, entries: entries() }));

  ui.post("/api/entries/:id/delete", (context) => {
    const id = Number(context.req.param("id"));
    if (!Number.isInteger(id) || id <= 0) {
      return context.json({ ok: false, error: "Неверный номер записи." }, 422);
    }
    if (!removeEntry(id)) return context.json({ ok: false, error: "Запись не найдена." }, 404);
    return context.json({ ok: true });
  });

  ui.post("/entries", async (context) => {
    const form = await context.req.parseBody();
    const parsed = parseTrade(form as Record<string, unknown>);
    if (!parsed.ok) return context.redirect(screenPath(`notice=${encodeURIComponent(parsed.error)}`), 303);
    const data = activeData();
    const result = evaluateTrade(data.model, parsed.input);
    createEntry({
      spot: parsed.input.spot,
      strike: parsed.input.strike,
      priceUp: parsed.input.priceUp,
      costPoints: parsed.input.costPoints,
      stake: parsed.input.stake,
      side: result.best.side,
      modelProbability: Math.round(result.best.modelProbability * 10000) / 10000,
      edge: Math.round(result.best.edge * 10000) / 10000,
      expectedProfit: Math.round(result.expectedProfit * 100) / 100,
      regime: result.probabilities.regimeLabel,
    });
    const query = new URLSearchParams({
      spot: String(parsed.input.spot),
      strike: String(parsed.input.strike),
      price: String(parsed.input.priceUp),
      costs: String(parsed.input.costPoints),
      stake: String(parsed.input.stake),
      notice: "Расчёт сохранён в журнал.",
    });
    return context.redirect(screenPath(query.toString()), 303);
  });

  ui.post("/entries/:id/delete", (context) => {
    const id = Number(context.req.param("id"));
    if (Number.isInteger(id) && id > 0) removeEntry(id);
    return context.redirect(screenPath("notice=Запись удалена."), 303);
  });

  return ui;
}
