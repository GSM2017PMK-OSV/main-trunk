/**
 * Обновление свечей при открытии приложения.
 *
 * Экран открывается всегда быстро: если ряд отстал, бары догружаются, но
 * ошибка сети не превращается в исключение — расчёт идёт по сохранённому ряду,
 * а карточка источника показывает причину и время последней попытки.
 *
 * Состояние попытки живёт в памяти процесса: при перезапуске контейнера
 * приложение снова имеет право спросить биржу, и это правильно.
 */

import { activeData, applyBarsChecked, candlesOf, invalidate } from "./data.js";
import { MIN_BARS } from "./dataset.js";
import { OKX, type Bar, type Venue } from "./market.js";
import { decideRefresh, fetchBars, fetchFresh, shouldAttempt, type FetchLike } from "./sync.js";

export type RefreshOutcome =
  | "updated"
  | "replaced"
  | "skipped"
  | "throttled"
  | "failed"
  | "pending";

export interface RefreshResult {
  readonly outcome: RefreshOutcome;
  readonly attempted: boolean;
  readonly added: number;
  readonly message: string;
  readonly venueId: string;
  /** Адрес, который был запрошен: по нему видно, куда ходило приложение. */
  readonly url: string | null;
}

/** Сколько открытие экрана готово ждать биржу. Дальше обновление идёт фоном. */
export const OPEN_BUDGET_MS = 1800;

export interface RefreshOptions {
  readonly now?: number;
  readonly fetchImpl?: FetchLike;
  readonly venue?: Venue;
  /** Бюджет ожидания сети при открытии; 0 — не ждать вовсе. */
  readonly budgetMs?: number;
}

interface RefreshState {
  lastAttemptAt: number | null;
  lastSuccessAt: number | null;
  lastError: string | null;
  venueId: string;
  pages: number;
  /** Адрес последней попытки: без него сбой сети не отличить от неверного хоста. */
  lastUrl: string | null;
}

const state: RefreshState = {
  lastAttemptAt: null,
  lastSuccessAt: null,
  lastError: null,
  venueId: OKX.id,
  pages: 0,
  lastUrl: null,
};

export interface RefreshSnapshot {
  readonly lastAttemptAt: number | null;
  readonly lastSuccessAt: number | null;
  readonly lastError: string | null;
  readonly venueId: string;
  readonly pages: number;
  /** Адрес последней попытки — для диагностики контура. */
  readonly lastUrl: string | null;
}

export function refreshState(): RefreshSnapshot {
  return { ...state };
}

/** Сбрасывает состояние попыток: нужно тестам и кнопке «обновить сейчас». */
export function resetRefreshState(): void {
  state.lastAttemptAt = null;
  state.lastSuccessAt = null;
  state.lastError = null;
  state.venueId = OKX.id;
  state.pages = 0;
  state.lastUrl = null;
}

/**
 * Обновляет ряд перед отрисовкой экрана.
 *
 * Порядок решения:
 *   1. Чаще минуты не спрашиваем — защита от лишних запросов при перезагрузке.
 *   2. Свежий ряд не трогаем: новый бар ещё не закрылся.
 *   3. Обычное открытие догружает страницу-перекрытие; давний простой —
 *      несколько страниц истории, иначе в ряду останется разрыв.
 */
let inFlight: Promise<RefreshResult> | null = null;

/** Ожидание завершения фонового обновления: нужно тестам и диагностике. */
export async function settleRefreshForTest(): Promise<void> {
  if (inFlight) await inFlight.catch(() => undefined);
}

function withBudget(
  work: Promise<RefreshResult>,
  budgetMs: number,
): Promise<RefreshResult | "pending"> {
  if (budgetMs <= 0) return Promise.resolve("pending");
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve("pending"), budgetMs);
    work.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      () => {
        clearTimeout(timer);
        resolve("pending");
      },
    );
  });
}

export async function refreshOnOpen(options: RefreshOptions = {}): Promise<RefreshResult> {
  // Второе открытие, пока идёт первое: отдаём «уже обновляется», не плодя запросы.
  if (inFlight) {
    return {
      outcome: "pending",
      attempted: true,
      added: 0,
      message: "Обновление уже выполняется",
      url: null,
      venueId: (options.venue ?? OKX).id,
    };
  }
  const budget = options.budgetMs ?? OPEN_BUDGET_MS;
  const work = runRefresh(options);
  inFlight = work;
  try {
    const raced = await withBudget(work, budget);
    if (raced === "pending") {
      return {
        outcome: "pending",
        attempted: true,
        added: 0,
        message: "Биржа не ответила вовремя — обновление продолжается в фоне",
        url: null,
      venueId: (options.venue ?? OKX).id,
      };
    }
    return raced;
  } finally {
    // Фоновый запрос завершается сам и снимает отметку.
    void work.finally(() => {
      if (inFlight === work) inFlight = null;
    });
  }
}

async function runRefresh(options: RefreshOptions): Promise<RefreshResult> {
  const venue = options.venue ?? OKX;
  const now = options.now ?? Date.now();
  const active = activeData();
  const dataset = active.dataset;

  if (!shouldAttempt(state.lastAttemptAt, now)) {
    return {
      outcome: "throttled",
      attempted: false,
      added: 0,
      message: "Биржа запрашивалась меньше минуты назад",
      url: null,
      venueId: venue.id,
    };
  }

  const decision = decideRefresh({
    venueId: dataset.venue,
    bars: active.model.bars,
    lastAt: dataset.lastAt,
    now,
    intervalMinutes: dataset.intervalMinutes,
    minBars: MIN_BARS,
  });

  if (decision.kind === "skip") {
    return {
      outcome: "skipped",
      attempted: false,
      added: 0,
      message: decision.reason,
      url: null,
      venueId: venue.id,
    };
  }

  state.lastAttemptAt = now;
  state.venueId = venue.id;

  const saved: Bar[] | null = dataset.lastAt === null ? null : candlesOf(dataset);

  // Замена ряда — это загрузка истории с нуля, а не догон хвоста: страниц
  // нужно столько, сколько задано решением, иначе минимум баров не наберётся.
  const fetched =
    decision.kind === "replace"
      ? await fetchBars(venue, { fetchImpl: options.fetchImpl, pages: decision.pages })
      : await fetchFresh(venue, saved, { fetchImpl: options.fetchImpl, maxPages: decision.pages });

  state.lastUrl = fetched.lastUrl;

  if (!fetched.ok) {
    state.lastError = fetched.error;
    return {
      outcome: "failed",
      attempted: true,
      added: 0,
      message: fetched.error,
      url: fetched.lastUrl,
      venueId: venue.id,
    };
  }

  const applied = applyBarsChecked({
    venue: venue.id,
    label: venue.label,
    symbol: venue.symbol,
    intervalMinutes: venue.intervalMinutes,
    bars: fetched.bars,
    source: `${venue.label}: публичные свечи OKX`,
  });

  if (!applied.ok) {
    state.lastError = applied.error;
    return {
      outcome: "failed",
      attempted: true,
      added: 0,
      message: applied.error,
      url: fetched.lastUrl,
      venueId: venue.id,
    };
  }

  state.lastSuccessAt = now;
  state.lastError = null;
  state.pages = fetched.pages;
  invalidate();

  const added = Math.max(0, applied.data.model.bars - active.model.bars);
  const replaced = decision.kind === "replace";
  return {
    outcome: replaced ? "replaced" : "updated",
    attempted: true,
    added: replaced ? applied.data.model.bars : added,
    message: replaced
      ? `Загружена история OKX: ${applied.data.model.bars.toLocaleString("ru-RU")} баров`
      : `Добавлено баров: ${added}`,
    url: fetched.lastUrl,
    venueId: venue.id,
  };
}
