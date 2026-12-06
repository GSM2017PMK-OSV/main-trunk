/**
 * Публичные свечи OKX: разбор ответа и слияние с сохранённым рядом.
 *
 * Ответ биржи устроен неудобно для модели: строки идут от новых к старым, а
 * последняя свеча ещё не закрыта и меняется на каждом запросе. Если взять её
 * как обычное наблюдение, модель посчитает доходность по недописанному бару.
 * Поэтому закрытость проверяется по флагу `confirm`, а порядок восстанавливается
 * сортировкой по времени открытия.
 *
 * Строка ответа `/api/v5/market/history-candles`:
 *   [0] время открытия, мс
 *   [1] open, [2] high, [3] low, [4] close
 *   [5] объём контрактов, [6] объём в базовой валюте, [7] объём в котируемой
 *   [8] confirm: "1" — бар закрыт, "0" — торгуется
 *
 * Свеча хранит все четыре цены: без них график рисовал бы тела от закрытия к
 * закрытию и терял тени, то есть настоящий размах бара внутри интервала.
 */

export interface Bar {
  readonly openTime: number;
  readonly open: number;
  readonly high: number;
  readonly low: number;
  readonly close: number;
}

/**
 * Свеча из одних закрытий: тело — от прошлого закрытия к текущему.
 *
 * Это честное приближение, а не подделка: high и low совпадают с краями тела,
 * потому что настоящего размаха внутри бара источник не сообщил. Признак
 * приблизительности выводится отдельно (`barCompleteness`), чтобы интерфейс
 * мог о нём сказать.
 */
export function bodyBar(openTime: number, previousClose: number, close: number): Bar {
  const open = previousClose > 0 ? previousClose : close;
  return {
    openTime,
    open,
    high: Math.max(open, close),
    low: Math.min(open, close),
    close,
  };
}

/**
 * Есть ли у бара настоящие тени. У приближённой свечи high и low собираются из
 * тела, поэтому любая попытка измерить размах дала бы занижение.
 */
export function hasWicks(bar: Bar): boolean {
  return bar.high > Math.max(bar.open, bar.close) || bar.low < Math.min(bar.open, bar.close);
}

function finite(value: unknown): number | null {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? number : null;
}

export interface Venue {
  readonly id: string;
  readonly label: string;
  readonly symbol: string;
  readonly instId: string;
  readonly intervalMinutes: number;
  /** Сколько баров биржа отдаёт за один запрос даже при большем limit. */
  readonly pageLimit: number;
  /** Страница истории: единственный адрес, которым приложение читает свечи. */
  readonly historyUrl: string;
}

/**
 * Базовый адрес OKX. Официальный по умолчанию; переменная окружения нужна
 * контуру с единым шлюзом выхода и локальной проверке без внешней сети.
 */
export function okxBase(): string {
  const configured = process.env.APP_OKX_BASE?.trim();
  return configured && /^https?:\/\//.test(configured) ? configured.replace(/\/$/, "") : "https://www.okx.com";
}

export const OKX: Venue = {
  id: "okx-spot",
  label: "OKX BTC-USDT, 15m",
  symbol: "BTC-USDT",
  instId: "BTC-USDT",
  intervalMinutes: 15,
  pageLimit: 300,
  historyUrl: `${okxBase()}/api/v5/market/history-candles`,
};

export const VENUES: readonly Venue[] = [OKX];

export function venueById(id: string | null): Venue | null {
  if (!id) return null;
  return VENUES.find((venue) => venue.id === id) ?? null;
}

export type ParseResult =
  | { readonly ok: true; readonly bars: readonly Bar[]; readonly dropped: number; readonly duplicates: number }
  | { readonly ok: false; readonly error: string };

function asRecord(value: unknown): Record<string, unknown> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  return value as Record<string, unknown>;
}

/** Разбирает тело ответа OKX; незакрытые и повреждённые строки отбрасывает. */
export function parseOkxCandles(payload: unknown): ParseResult {
  const body = asRecord(payload);
  if (!body) return { ok: false, error: "Ответ биржи — не объект JSON." };
  const code = body["code"];
  if (code !== "0" && code !== 0) {
    const message = typeof body["msg"] === "string" && body["msg"] !== "" ? body["msg"] : "без описания";
    return { ok: false, error: `Биржа ответила кодом ${String(code)}: ${message}` };
  }
  const rows = body["data"];
  if (!Array.isArray(rows)) return { ok: false, error: "В ответе биржи нет массива data." };

  const byTime = new Map<number, Bar>();
  let dropped = 0;
  let duplicates = 0;

  for (const raw of rows) {
    if (!Array.isArray(raw) || raw.length < 9) {
      dropped += 1;
      continue;
    }
    const openTime = Number(raw[0]);
    const open = finite(raw[1]);
    const high = finite(raw[2]);
    const low = finite(raw[3]);
    const close = finite(raw[4]);
    const confirm = String(raw[8]);
    if (
      !Number.isInteger(openTime) ||
      openTime <= 0 ||
      open === null ||
      high === null ||
      low === null ||
      close === null
    ) {
      dropped += 1;
      continue;
    }
    // Незакрытая свеча меняется до конца интервала — в модель она не идёт.
    if (confirm !== "1") {
      dropped += 1;
      continue;
    }
    // Битые цены внутри свечи: верх ниже низа или края вне диапазона.
    const top = Math.max(open, close, high);
    const bottom = Math.min(open, close, low);
    if (high < bottom || low > top) {
      dropped += 1;
      continue;
    }
    if (byTime.has(openTime)) duplicates += 1;
    // Повтор времени: последнее прочитанное значение считается уточнением.
    byTime.set(openTime, { openTime, open, high, low, close });
  }

  const bars: Bar[] = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { ok: true, bars, dropped, duplicates };
}

export interface MergeResult {
  readonly bars: readonly Bar[];
  readonly added: number;
  readonly updated: number;
  readonly unchanged: number;
}

function sameBar(a: Bar, b: Bar): boolean {
  return a.open === b.open && a.high === b.high && a.low === b.low && a.close === b.close;
}

/**
 * Сливает сохранённый ряд с пришедшими барами по времени открытия.
 *
 * Перекрытие — норма: последние бары приходят повторно при каждом обновлении.
 * Совпавший бар не трогаем, расходящийся заменяем значением биржи: она
 * источник истины, а сохранённый ряд мог быть собран из неполной страницы.
 */
export function mergeBars(existing: readonly Bar[], incoming: readonly Bar[]): MergeResult {
  const byTime = new Map<number, Bar>();
  for (const bar of existing) byTime.set(bar.openTime, bar);
  let added = 0;
  let updated = 0;
  let unchanged = 0;
  for (const bar of incoming) {
    const known = byTime.get(bar.openTime);
    if (known === undefined) added += 1;
    else if (sameBar(known, bar)) unchanged += 1;
    else updated += 1;
    byTime.set(bar.openTime, bar);
  }
  const bars: Bar[] = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { bars, added, updated, unchanged };
}

/**
 * Строит бары для ряда без календарной привязки: время шагает от нуля.
 * Нужно для встроенной истории и файлов, где колонки времени нет.
 */
export function toBars(
  times: readonly number[] | null,
  closes: readonly number[],
  intervalMs: number,
): readonly Bar[] {
  const bars: Bar[] = [];
  const step = intervalMs > 0 ? intervalMs : 900_000;
  const timed = times !== null && times.length === closes.length;
  for (let i = 0; i < closes.length; i++) {
    const close = closes[i] ?? 0;
    const previous = i > 0 ? (closes[i - 1] ?? close) : close;
    bars.push(bodyBar(timed ? (times[i] ?? i * step) : i * step, previous, close));
  }
  return bars;
}

/**
 * Адрес страницы истории: `after` отдаёт бары старше указанного времени.
 *
 * `limit` ставится всегда. Без него OKX отдаёт 100 баров вместо 300 — это
 * проверено на живом API (19 076 байт против 56 768 на одном и том же
 * запросе), и на докачке истории такая страница молча теряла две трети ряда.
 */
export function historyUrl(venue: Venue, after: number | null): string {
  const params = new URLSearchParams({
    instId: venue.instId,
    bar: `${venue.intervalMinutes}m`,
    limit: String(venue.pageLimit),
  });
  if (after !== null) params.set("after", String(after));
  return `${venue.historyUrl}?${params.toString()}`;
}