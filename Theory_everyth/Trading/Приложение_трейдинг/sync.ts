/**
 * Загрузка свечей OKX по сети.
 *
 * Модуль отделён от разбора: здесь только транспорт — таймаут, разбор
 * HTTP-статуса и текст ошибки, пригодный для показа человеку. Сами бары
 * разбирает `market.ts`, поэтому сетевые сбои и ошибки формата не смешиваются.
 */

import { OKX, parseOkxCandles, historyUrl, type Bar, type Venue } from "./market.js";

/**
 * Адрес запроса без учётных данных — для текста ошибки и диагностики.
 *
 * В URL могут оказаться логин и пароль, если контур задал их внутри
 * APP_OKX_BASE: на экран и в журнал они попадать не должны.
 */
export function safeUrl(raw: string): string {
  try {
    const url = new URL(raw);
    return `${url.origin}${url.pathname}${url.search}`;
  } catch {
    return raw.replace(/\/\/[^@/]*@/, "//");
  }
}

/** Предел баров за одно обновление: защита от бесконечной пагинации. */
export const MAX_FETCH_BARS = 6000;
export const REQUEST_TIMEOUT_MS = 8000;
/** Страниц при обычном открытии: перекрытие и новые бары укладываются в одну. */
export const OPEN_PAGES = 2;
/** Страниц при докачке: 12 × 300 баров ≈ 37 суток пятнадцатиминуток. */
export const BACKFILL_PAGES = 12;

export interface FetchResponse {
  readonly ok: boolean;
  readonly status: number;
  json(): Promise<unknown>;
}

export type FetchLike = (url: string) => Promise<FetchResponse>;

export interface FetchOptions {
  readonly fetchImpl?: FetchLike;
  /** Сколько страниц максимум запросить. */
  readonly pages?: number;
  readonly maxPages?: number;
  readonly now?: number;
}

export type FetchResult =
  | {
      readonly ok: true;
      readonly bars: readonly Bar[];
      readonly pages: number;
      readonly dropped: number;
      /** Последний запрошенный адрес: по нему видно, куда ходило приложение. */
      readonly lastUrl: string;
    }
  | { readonly ok: false; readonly error: string; readonly lastUrl: string | null };

function defaultFetch(): FetchLike {
  return async (url) => {
    const response = await fetch(url, {
      headers: { accept: "application/json" },
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    return {
      ok: response.ok,
      status: response.status,
      json: () => response.json(),
    };
  };
}

/** Код ошибки из сообщения: вложенная причина fetch обычно несёт его. */
function errorCodeOf(text: string): string | null {
  return (
    /\b(EAI_AGAIN|ENOTFOUND|EAI_FAIL|ECONNREFUSED|ECONNRESET|EHOSTUNREACH|ENETUNREACH|ETIMEDOUT|UND_ERR_CONNECT_TIMEOUT)\b/.exec(
      text,
    )?.[1] ?? null
  );
}

/** Собирает текст ошибки вместе с вложенными причинами: fetch прячет код в cause. */
function describeChain(error: unknown, depth = 0): string {
  if (error === null || error === undefined || depth > 4) return "";
  if (typeof error === "string") return error;
  if (error instanceof Error) {
    const cause = (error as Error & { cause?: unknown }).cause;
    const own = `${error.name}: ${error.message}`;
    const nested = cause === undefined ? "" : describeChain(cause, depth + 1);
    return nested === "" ? own : `${own} ${nested}`;
  }
  if (typeof error === "object") {
    const record = error as { message?: unknown; code?: unknown; cause?: unknown };
    const parts: string[] = [];
    if (typeof record.code === "string") parts.push(record.code);
    if (typeof record.message === "string") parts.push(record.message);
    if (record.cause !== undefined) parts.push(describeChain(record.cause, depth + 1));
    return parts.join(" ");
  }
  return String(error);
}

/**
 * Текст ошибки для человека. У `fetch` сообщение всегда «fetch failed», а
 * настоящая причина — код соединения — лежит в `cause`; показывать её нужно
 * администратору контура, иначе непонятно, что чинить: DNS, прокси или биржу.
 */
export function explainNetworkError(error: unknown): string {
  const text = describeChain(error);
  const code = errorCodeOf(text);
  if (/timeout|abort/i.test(text)) {
    return `Биржа не ответила за ${REQUEST_TIMEOUT_MS / 1000} секунд${code ? ` (${code})` : ""}: проверьте сеть и прокси.`;
  }
  if (/EAI_AGAIN|ENOTFOUND|EAI_FAIL/i.test(text)) {
    return `Не удалось разрешить имя биржи (${code ?? "DNS"}): проверьте DNS и прокси контура.`;
  }
  if (/ECONNREFUSED|ECONNRESET|EHOSTUNREACH|ENETUNREACH|UND_ERR_CONNECT_TIMEOUT/i.test(text)) {
    return `Соединение с биржей не установлено (${code ?? "сеть"}): прокси или межсетевой экран закрывает выход.`;
  }
  if (/CERT|TLS|SSL|self.signed/i.test(text)) {
    return "Ошибка TLS при подключении к бирже: проверьте сертификат прокси контура.";
  }
  return code
    ? `Сеть недоступна (${code}): проверьте прокси и DNS контура.`
    : "Сеть недоступна: биржа не ответила, подробности в журнале контейнера.";
}

type PageResult =
  | { readonly ok: true; readonly bars: readonly Bar[]; readonly dropped: number; readonly url: string }
  | { readonly ok: false; readonly error: string; readonly url: string };

async function readPage(venue: Venue, after: number | null, fetchImpl: FetchLike): Promise<PageResult> {
  const url = safeUrl(historyUrl(venue, after));
  let response: FetchResponse;
  try {
    response = await fetchImpl(historyUrl(venue, after));
  } catch (error) {
    // Адрес в тексте: без него «сеть недоступна» не отличить от «ходит не туда».
    return { ok: false, error: `${explainNetworkError(error)} Адрес: ${url}`, url };
  }
  if (!response.ok) {
    if (response.status === 429) {
      return { ok: false, error: `Биржа ограничила частоту запросов (429) на ${url}: повторите через минуту.`, url };
    }
    return { ok: false, error: `Биржа ответила HTTP ${response.status} на ${url}.`, url };
  }
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    return { ok: false, error: `Ответ ${url} не разобрался как JSON.`, url };
  }
  const parsed = parseOkxCandles(payload);
  if (!parsed.ok) return { ok: false, error: `${parsed.error} (${url})`, url };
  return { ok: true, bars: parsed.bars, dropped: parsed.dropped, url };
}

/** Читает до `pages` страниц подряд, пока есть данные и не упёрся предел баров. */
export async function fetchBars(venue: Venue, options: FetchOptions = {}): Promise<FetchResult> {
  const fetchImpl = options.fetchImpl ?? defaultFetch();
  const limit = Math.max(1, Math.min(options.pages ?? options.maxPages ?? 1, 40));
  const byTime = new Map<number, Bar>();
  let pages = 0;
  let dropped = 0;
  let after: number | null = null;
  let lastUrl = "";

  while (pages < limit && byTime.size < MAX_FETCH_BARS) {
    const page = await readPage(venue, after, fetchImpl);
    lastUrl = page.url;
    if (!page.ok) return page;
    pages += 1;
    dropped += page.dropped;
    if (page.bars.length === 0) break;
    let oldest: number | null = null;
    for (const bar of page.bars) {
      byTime.set(bar.openTime, bar);
      if (oldest === null || bar.openTime < oldest) oldest = bar.openTime;
    }
    if (oldest === null) break;
    if (after !== null && oldest >= after) break; // страница не продвинулась — защита от петли
    after = oldest;
  }

  const bars: Bar[] = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { ok: true, bars: bars.slice(-MAX_FETCH_BARS), pages, dropped, lastUrl };
}

/**
 * Обновление «при открытии».
 *
 * Биржа отдаёт страницу от новых баров к старым, а параметр `after` уводит
 * назад по времени. Поэтому первая страница запрашивается без параметров —
 * это последние закрытые бары, — а следующие идут назад, пока не дойдут до
 * сохранённого хвоста. Иначе пришлось бы перечитывать историю, которая уже есть.
 */
export async function fetchFresh(
  venue: Venue,
  saved: readonly Bar[] | null,
  options: FetchOptions = {},
): Promise<FetchResult> {
  const maxPages = Math.max(1, Math.min(options.maxPages ?? options.pages ?? 3, 12));
  const fetchImpl = options.fetchImpl ?? defaultFetch();
  const byTime = new Map<number, Bar>();
  const known = new Set<number>();
  let tail: number | null = null;
  if (saved && saved.length > 0) {
    for (const bar of saved) known.add(bar.openTime);
    tail = saved[saved.length - 1]?.openTime ?? null;
  }

  let pages = 0;
  let dropped = 0;
  let after: number | null = null;
  let lastUrl = "";
  // Без сохранённого хвоста одна страница — это последние закрытые бары.
  const limitPages = tail === null ? 1 : maxPages;

  while (pages < limitPages) {
    const page = await readPage(venue, after, fetchImpl);
    lastUrl = page.url;
    if (!page.ok) return page;
    pages += 1;
    dropped += page.dropped;
    if (page.bars.length === 0) break;

    let oldest: number | null = null;
    for (const bar of page.bars) {
      byTime.set(bar.openTime, bar);
      if (oldest === null || bar.openTime < oldest) oldest = bar.openTime;
    }
    if (oldest === null) break;
    // Страница дошла до сохранённого хвоста — дальше читать нечего.
    if (tail !== null && oldest <= tail) break;
    if (after !== null && oldest >= after) break; // страница не продвинулась
    after = oldest;
  }

  const bars: Bar[] = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { ok: true, bars: bars.slice(-MAX_FETCH_BARS), pages, dropped, lastUrl };
}

/** Чаще одного запроса в минуту к бирже не ходим: защита от лишнего трафика. */
export const MIN_REFRESH_INTERVAL_MS = 60_000;

export type RefreshDecision =
  | { readonly kind: "incremental"; readonly pages: number }
  | { readonly kind: "replace"; readonly pages: number; readonly reason: string }
  | { readonly kind: "skip"; readonly reason: string };

export interface RefreshInput {
  /** Площадка сохранённого ряда: null — ряд без площадки (файл, встроенная история). */
  readonly venueId: string | null;
  readonly bars: number;
  readonly lastAt: number | null;
  readonly now: number;
  readonly intervalMinutes: number;
  readonly minBars: number;
}

/**
 * Что делать при открытии приложения.
 *
 * Смешивать площадки нельзя: цены Binance и OKX расходятся, а история файла
 * может быть вообще с другой биржи. Поэтому ряд чужой площадки, короткий ряд и
 * ряд без времени заменяются целиком — только так модель считает по одной
 * серии. Свежий ряд не трогаем: лишний запрос к бирже ничего не добавляет.
 */
export function decideRefresh(input: RefreshInput): RefreshDecision {
  if (input.venueId !== OKX.id) {
    return {
      kind: "replace",
      pages: BACKFILL_PAGES,
      reason: "Сохранённый ряд с другой площадки — нужна история OKX",
    };
  }
  if (input.lastAt === null || input.bars < input.minBars) {
    return { kind: "replace", pages: BACKFILL_PAGES, reason: "Ряд короче минимума или без времени" };
  }
  const barMs = Math.max(1, input.intervalMinutes) * 60_000;
  const age = Math.max(0, input.now - input.lastAt);
  if (age < barMs) return { kind: "skip", reason: "Ряд свежий: новый бар ещё не закрылся" };
  const missed = Math.ceil(age / barMs);
  return { kind: "incremental", pages: missed > OKX.pageLimit ? BACKFILL_PAGES : OPEN_PAGES };
}

export function shouldAttempt(lastAttemptAt: number | null, now: number): boolean {
  if (lastAttemptAt === null || !Number.isFinite(lastAttemptAt)) return true;
  return now - lastAttemptAt >= MIN_REFRESH_INTERVAL_MS;
}

export const DEFAULT_VENUE = OKX;
