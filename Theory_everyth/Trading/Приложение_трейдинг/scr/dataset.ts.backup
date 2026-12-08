/**
 * Загрузка собственного ряда наблюдений.
 *
 * Формат намеренно терпимый: принимается и выгрузка биржи с десятком колонок,
 * и простой список цен. Важно одно — колонка цены закрытия, по ней считается
 * логарифмическая доходность. Время необязательно: если его нет, модель
 * строит режимы по последовательности баров и честно пишет, что календарного
 * времени в файле не было.
 */

export type DatasetKind = "builtin" | "uploaded" | "venue";

/** Свеча файла: полные цены бара, если колонки OHLC в файле были. */
export interface FileCandle {
  readonly openTime: number | null;
  readonly open: number;
  readonly high: number;
  readonly low: number;
  readonly close: number;
}

export interface Dataset {
  readonly kind: DatasetKind;
  readonly label: string;
  readonly source: string;
  readonly symbol: string;
  readonly intervalMinutes: number;
  readonly firstAt: number | null;
  readonly lastAt: number | null;
  readonly closes: readonly number[];
  /** Время открытия каждого бара; null — у файла не было колонки времени. */
  readonly times: readonly number[] | null;
  readonly gaps: number;
  readonly filename: string | null;
  readonly uploadedAt: string | null;
  /** Площадка ряда; null у файла и встроенной истории. */
  readonly venue: string | null;
  /** Полные свечи файла; null — в файле были только закрытия. */
  readonly candles?: readonly FileCandle[] | null;
}

export const MIN_BARS = 1200;
export const MAX_BARS = 60000;
export const MAX_UPLOAD_BYTES = 8 * 1024 * 1024;

export type ParseDatasetResult =
  | { readonly ok: true; readonly dataset: Dataset }
  | { readonly ok: false; readonly error: string };

function toNumber(raw: string): number {
  const text = raw.trim().replace(/\s+/g, "").replace(/\u00a0/g, "");
  if (text === "") return Number.NaN;
  // Ячейка вида "43 341,04" после удаления пробелов станет "43341,04".
  return Number(text.includes(",") && !text.includes(".") ? text.replace(",", ".") : text);
}

function detectSeparator(firstLine: string): string {
  const semicolons = (firstLine.match(/;/g) ?? []).length;
  const commas = (firstLine.match(/,/g) ?? []).length;
  const tabs = (firstLine.match(/\t/g) ?? []).length;
  if (tabs > commas && tabs > semicolons) return "\t";
  return semicolons > commas ? ";" : ",";
}

function looksNumeric(token: string): boolean {
  return /^[-+]?\d/.test(token.trim());
}

/** Момент времени: миллисекунды, секунды или ISO-8601. */
function parseTime(raw: string): number | null {
  const text = raw.trim().replace(/^"|"$/g, "");
  if (text === "") return null;
  if (/^\d+$/.test(text)) {
    const value = Number(text);
    if (!Number.isFinite(value)) return null;
    // 13 цифр — миллисекунды, 10 — секунды.
    if (text.length >= 12) return value;
    if (text.length === 10) return value * 1000;
    return null;
  }
  const parsed = Date.parse(text);
  return Number.isFinite(parsed) ? parsed : null;
}

interface ColumnMap {
  readonly close: number;
  readonly time: number | null;
  readonly open: number | null;
  readonly high: number | null;
  readonly low: number | null;
}

function indexOfName(names: readonly string[], variants: readonly string[]): number | null {
  const found = names.findIndex((name) => variants.includes(name));
  return found >= 0 ? found : null;
}

function resolveColumns(header: readonly string[]): ColumnMap | null {
  const names = header.map((cell) => cell.trim().toLowerCase().replace(/^"|"$/g, ""));
  const closeIndex = names.findIndex((name) =>
    ["close", "closing", "close_price", "c", "цена", "закрытие"].includes(name),
  );
  if (closeIndex < 0) return null;
  return {
    close: closeIndex,
    time: indexOfName(names, ["time", "open_time", "open time", "timestamp", "date", "datetime", "дата", "время", "ts"]),
    open: indexOfName(names, ["open", "opening", "open_price", "o", "открытие"]),
    high: indexOfName(names, ["high", "max", "h", "максимум"]),
    low: indexOfName(names, ["low", "min", "l", "минимум"]),
  };
}

export function parseDataset(
  text: string,
  filename: string,
  uploadedAt: string,
): ParseDatasetResult {
  const cleaned = text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const lines = cleaned
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line !== "" && !line.startsWith("#"));
  if (lines.length < 2) return { ok: false, error: "В файле нет строк с данными." };

  const first = lines[0] ?? "";
  const separator = detectSeparator(first);
  const firstCells = first.split(separator);
  const hasHeader = firstCells.some((cell) => !looksNumeric(cell) && cell.trim() !== "");
  const header = hasHeader ? resolveColumns(firstCells) : null;
  const rows = hasHeader ? lines.slice(1) : lines;

  const closes: number[] = [];
  const times: number[] = [];
  const candles: FileCandle[] = [];
  let skipped = 0;
  const fullOhlc = header !== null && header.open !== null && header.high !== null && header.low !== null;

  for (const line of rows) {
    const cells = line.split(separator);
    let closeValue: number;
    let timeValue: number | null = null;
    let openValue = Number.NaN;
    let highValue = Number.NaN;
    let lowValue = Number.NaN;

    if (header) {
      closeValue = toNumber(cells[header.close] ?? "");
      if (header.time !== null && cells[header.time] !== undefined) {
        timeValue = parseTime(cells[header.time] ?? "");
      }
      if (fullOhlc && header.open !== null && header.high !== null && header.low !== null) {
        openValue = toNumber(cells[header.open] ?? "");
        highValue = toNumber(cells[header.high] ?? "");
        lowValue = toNumber(cells[header.low] ?? "");
      }
    } else if (cells.length === 1) {
      closeValue = toNumber(cells[0] ?? "");
    } else if (cells.length >= 5) {
      // Стандартная свеча: open, high, low, close.
      closeValue = toNumber(cells[4] ?? "");
      timeValue = parseTime(cells[0] ?? "");
      openValue = toNumber(cells[1] ?? "");
      highValue = toNumber(cells[2] ?? "");
      lowValue = toNumber(cells[3] ?? "");
    } else {
      closeValue = toNumber(cells[cells.length - 1] ?? "");
      if (cells.length === 2) timeValue = parseTime(cells[0] ?? "");
    }

    if (!Number.isFinite(closeValue) || closeValue <= 0) {
      skipped += 1;
      continue;
    }
    closes.push(closeValue);
    times.push(timeValue ?? Number.NaN);

    const ohlcOk =
      Number.isFinite(openValue) &&
      Number.isFinite(highValue) &&
      Number.isFinite(lowValue) &&
      openValue > 0 &&
      highValue > 0 &&
      lowValue > 0 &&
      highValue >= Math.min(openValue, closeValue) &&
      lowValue <= Math.max(openValue, closeValue);
    if (ohlcOk) {
      candles.push({
        openTime: Number.isFinite(timeValue) ? timeValue : null,
        open: openValue,
        high: highValue,
        low: lowValue,
        close: closeValue,
      });
    } else {
      candles.push({ openTime: Number.isFinite(timeValue) ? timeValue : null, open: Number.NaN, high: Number.NaN, low: Number.NaN, close: closeValue });
    }
  }

  if (closes.length < MIN_BARS) {
    return {
      ok: false,
      error: `Нужно не меньше ${MIN_BARS} наблюдений, в файле пригодных ${closes.length}. Для оценки хвостов этого мало.`,
    };
  }
  if (closes.length > MAX_BARS) {
    return {
      ok: false,
      error: `Слишком длинный ряд: ${closes.length} наблюдений больше предела ${MAX_BARS}. Обрежьте файл.`,
    };
  }

  // Строки времени сохраняют соответствие ценам; если время заполнено не
  // везде, календарную привязку не показываем вовсе.
  const timed = times.every((value) => Number.isFinite(value));
  let order: number[] | null = null;
  if (timed) {
    order = times.map((_, index) => index);
    order.sort((a, b) => (times[a] ?? 0) - (times[b] ?? 0));
  }

  const orderedCloses = order ? order.map((index) => closes[index] ?? 0) : closes.slice();
  const orderedTimes = order ? order.map((index) => times[index] ?? 0) : null;
  const orderedCandles = order ? order.map((index) => candles[index]) : candles.slice();
  const realOhlc =
    orderedCandles.length === orderedCloses.length &&
    orderedCandles.every((candle) => candle !== undefined && Number.isFinite(candle.open));

  let gaps = 0;
  let intervalMinutes = 15;
  let firstAt: number | null = null;
  let lastAt: number | null = null;
  if (orderedTimes) {
    firstAt = orderedTimes[0] ?? null;
    lastAt = orderedTimes[orderedTimes.length - 1] ?? null;
    const diffs: number[] = [];
    for (let i = 1; i < orderedTimes.length; i++) {
      const diff = (orderedTimes[i] ?? 0) - (orderedTimes[i - 1] ?? 0);
      if (diff > 0) diffs.push(diff);
    }
    if (diffs.length > 0) {
      const sorted = diffs.slice().sort((a, b) => a - b);
      const median = sorted[Math.floor(sorted.length / 2)] ?? 900000;
      intervalMinutes = Math.max(1, Math.round(median / 60000));
      gaps = diffs.filter((diff) => Math.abs(diff - median) > median * 0.25).length;
    }
  }

  return {
    ok: true,
    dataset: {
      kind: "uploaded",
      label: filename,
      source: `Загруженный файл «${filename}»`,
      symbol: "BTCUSDT",
      intervalMinutes,
      firstAt,
      lastAt,
      closes: orderedCloses,
      times: orderedTimes,
      gaps,
      filename,
      uploadedAt,
      venue: null,
      candles: realOhlc ? orderedCandles : null,
    },
  };
}

/** Ряд, сохранённый на сервере, восстанавливается без повторного разбора CSV. */
export function restoreDataset(row: {
  label: string;
  filename: string | null;
  uploaded_at: string;
  interval_minutes: number;
  first_at: number | null;
  last_at: number | null;
  gaps: number;
  closes: string;
}): Dataset | null {
  const closes: number[] = [];
  for (const chunk of row.closes.split(",")) {
    const value = Number(chunk);
    if (!Number.isFinite(value) || value <= 0) return null;
    closes.push(value);
  }
  if (closes.length < MIN_BARS) return null;
  return {
    kind: "uploaded",
    label: row.label,
    source: `Загруженный файл «${row.label}»`,
    symbol: "BTCUSDT",
    intervalMinutes: row.interval_minutes,
    firstAt: row.first_at,
    lastAt: row.last_at,
    closes,
    gaps: row.gaps,
    filename: row.filename,
    uploadedAt: row.uploaded_at,
    candles: null,
  };
}

export function serializeCloses(closes: readonly number[]): string {
  return closes.map((value) => value.toFixed(2)).join(",");
}
