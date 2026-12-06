import { appPage, appTitle, escapeHTML } from "@iskra/apps";
import type { Context } from "hono";
import { APP_STYLE, APP_TITLE } from "./config.js";
import type { ActiveData } from "./data.js";
import type { Model } from "./model.js";
import type { LadderRow, TradeResult } from "./trade.js";
import type { Entry } from "./storage.js";
import { refreshState, type RefreshResult } from "./refresh.js";
import { buildChart, fullLabel, type ChartResult } from "./chart.js";
import { freshness, type Advice } from "./advice.js";
import { diagnoseSource } from "./diagnostics.js";
import { OKX } from "./market.js";
import { DEPTHS, TIMEFRAMES, intervalLabel, type Candle } from "./candles.js";

export interface ScreenView {
  readonly spot: number;
  readonly strike: number;
  readonly priceUp: number;
  readonly costPoints: number;
  readonly stake: number;
  readonly result: TradeResult | null;
  readonly error: string | null;
}

export interface ChartView {
  readonly candles: readonly Candle[];
  readonly timeframe: string;
  readonly depth: number;
  /** Тени настоящие (источник дал OHLC) или тело достроено по закрытиям. */
  readonly realOhlc: boolean;
  /** Соседние точки обзора для подписи «ещё N баров в истории». */
  readonly totalBars: number;
  /** Есть ли у ряда календарное время для подписей оси. */
  readonly timeKnown: boolean;
}

export interface ScreenData {
  readonly view: ScreenView;
  readonly ledger: readonly Entry[];
  readonly stats: { count: number; positive: number; averageEdge: number };
  readonly rows: readonly LadderRow[];
  readonly data: ActiveData;
  readonly notice: string | null;
  readonly refresh?: RefreshResult | null;
  readonly chart?: ChartView | null;
  readonly advice?: Advice | null;
}

const pct = (value: number, digits = 1): string =>
  `${(value * 100).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}%`;

const signedPct = (value: number, digits = 1): string => {
  const sign = value > 0 ? "+" : value < 0 ? "−" : "";
  return `${sign}${Math.abs(value * 100).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })} п.п.`;
};

/** Разница в процентных пунктах с типографским минусом. */
const signedPoints = (value: number, digits = 2): string => {
  const sign = value > 0 ? "+" : value < 0 ? "−" : "";
  return `${sign}${Math.abs(value).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })} п.п.`;
};

/** Процент с запятой и знаком: сдвиг страйка, удаление уровня. */
const signedPercent = (value: number, digits = 3): string => {
  const sign = value > 0 ? "+" : value < 0 ? "−" : "";
  return `${sign}${Math.abs(value).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}%`;
};

const money = (value: number, digits = 2): string =>
  value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });

const price = (value: number, digits = 2): string =>
  value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });

const REGIME_LABELS = ["Спокойный рынок", "Средняя волатильность", "Активный рынок"] as const;
const REGIME_TONES = ["badge--success", "badge--accent", "badge--danger"] as const;

function regimeBadge(index: number): string {
  return `<span class="badge ${REGIME_TONES[index] ?? "badge--accent"}">${escapeHTML(
    REGIME_LABELS[index] ?? "",
  )}</span>`;
}

function navigation(): { href: string; label: string }[] {
  return [
    { href: "#advice", label: "Рекомендация" },
    { href: "#calc", label: "Калькулятор" },
    { href: "#scan", label: "Сканер" },
    { href: "#log", label: "Журнал" },
    { href: "#data", label: "Данные" },
  ];
}

const dateTimeFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "numeric",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  timeZone: "Europe/Moscow",
});

function moment(at: number | null): string {
  if (at === null || !Number.isFinite(at)) return "нет в файле";
  return dateTimeFormat.format(new Date(at));
}

/** Свежесть в шагах бара: для 15 минут «шесть часов» — это уже сутки назад. */
function sourceAge(lastAt: number | null, intervalMinutes: number): { text: string; tone: string } {
  if (lastAt === null) {
    return { text: "В файле нет календарного времени — свежесть не определить", tone: "status--warn" };
  }
  const barMs = Math.max(1, intervalMinutes) * 60_000;
  const bars = Math.max(0, Math.round((Date.now() - lastAt) / barMs));
  if (bars <= 1) {
    return { text: "Ряд свежий: последний бар только что закрылся", tone: "status--ok" };
  }
  if (bars <= 4) {
    return { text: `Последний бар ${bars} шага назад — данных достаточно для расчёта`, tone: "status--ok" };
  }
  if (bars <= 96) {
    return {
      text: `Последний бар ${bars} шагов назад (около ${Math.round(bars / 4)} ч) — ряд рабочий, но не живой`,
      tone: "status--warn",
    };
  }
  const days = Math.round(bars / 96);
  return { text: `Последний бар ${days} дн. назад — рынок уже другой, ряд устарел`, tone: "status--error" };
}

function changePercent(model: Model): number {
  if (model.firstPrice <= 0) return 0;
  return (model.lastPrice / model.firstPrice - 1) * 100;
}

/** Человеческое название площадки: в карточке нужно не «okx-spot», а OKX. */
function venueName(venue: string | null): string {
  if (venue === "okx-spot") return "OKX";
  if (venue === "bybit-spot") return "Bybit";
  if (venue === "binance-spot") return "Binance";
  return venue === null ? "файл" : venue;
}

function dataCard(data: ActiveData, refresh: RefreshResult | null | undefined): string {
  const { dataset, model, builtAt } = data;
  const age = sourceAge(dataset.lastAt, dataset.intervalMinutes);
  const change = changePercent(model);
  const uploaded = dataset.kind === "uploaded";
  const interval =
    dataset.intervalMinutes >= 60
      ? `${(dataset.intervalMinutes / 60).toFixed(dataset.intervalMinutes % 60 === 0 ? 0 : 1)} ч`
      : `${dataset.intervalMinutes} мин`;
  const gapsNote =
    dataset.gaps > 0
      ? `${dataset.gaps} разрыв(ов) по времени`
      : dataset.lastAt !== null
        ? "Пропусков по времени нет"
        : "Календарные разрывы не проверялись";
  const built = Number.isFinite(Date.parse(builtAt)) ? Date.parse(builtAt) : null;
  return `<section class="card card--pad" id="data">
    <p class="section__title">Данные и источник</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">Источник</span><span class="kpi__value kpi__value--small">${escapeHTML(
        dataset.kind === "venue"
          ? `${venueName(dataset.venue)}, ${dataset.intervalMinutes} мин`
          : dataset.kind === "uploaded"
            ? "Ваш файл"
            : "Binance BTCUSDT (встроено)",
      )}</span></div>
      <div class="kpi"><span class="kpi__label">Баров</span><span class="kpi__value">${model.bars.toLocaleString("ru-RU")}</span></div>
      <div class="kpi"><span class="kpi__label">Шаг</span><span class="kpi__value">${interval}</span></div>
      <div class="kpi"><span class="kpi__label">Изменение за период</span><span class="kpi__value">${change > 0 ? "+" : "−"}${Math.abs(change).toLocaleString("ru-RU", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%</span></div>
    </div>
    <dl class="facts">
      <div><dt>Площадка</dt><dd>${escapeHTML(venueName(dataset.venue))}</dd></div>
      <div><dt>Ряд</dt><dd>${escapeHTML(dataset.source)}</dd></div>
      <div><dt>Первый бар</dt><dd>${moment(dataset.firstAt)}</dd></div>
      <div><dt>Последний бар</dt><dd>${moment(dataset.lastAt)}${dataset.lastAt === null ? "" : " (МСК)"}</dd></div>
      <div><dt>${dataset.kind === "venue" ? "Публикация" : "Файл"}</dt><dd>${
        dataset.kind === "venue"
          ? "биржа отдаёт публичные свечи без ключа"
          : uploaded
            ? escapeHTML(dataset.label)
            : "— встроенная история, файл не загружался"
      }</dd></div>
      <div><dt>${dataset.kind === "venue" ? "Получено с биржи" : "Загружен"}</dt><dd>${
        dataset.uploadedAt ? moment(Date.parse(dataset.uploadedAt)) : "—"
      }</dd></div>
      <div><dt>Модель собрана</dt><dd>${moment(built)}</dd></div>
      <div><dt>Целостность</dt><dd>${gapsNote}</dd></div>
    </dl>
    <p class="status ${age.tone}">${escapeHTML(age.text)}</p>
    ${refreshNote(refresh)}
    ${diagnosticsBlock(refresh)}
    <form method="post" action="refresh" class="actions" id="refresh-form">
      <button class="btn-primary" type="submit">Обновить с OKX сейчас</button>
      <span class="hint hint--inline">При открытии приложение обновляется само</span>
    </form>
    <form class="stack" method="post" action="data" enctype="multipart/form-data" id="data-form">
      <input type="hidden" name="action" value="upload" />
      <label class="field"><span class="field__label">Свой файл: CSV с ценами закрытия</span><input type="file" name="file" accept=".csv,.txt,text/csv,text/plain" required /></label>
      <p class="actions"><button class="btn-primary" type="submit">Загрузить и пересобрать</button></p>
    </form>
    ${uploaded ? `<form method="post" action="data"><input type="hidden" name="action" value="reset" /><button class="btn-danger" type="submit">Вернуть встроенную историю</button></form>` : ""}
    <p class="hint">Формат: колонка <code>close</code> или стандартная свеча open/high/low/close, разделитель — запятая, точка с запятой или табуляция. Не меньше 1200 наблюдений. Время необязательно: без него модель всё равно строится, но свежесть ряда не проверяется. Обновление идёт с публичных свечей OKX при открытии экрана; свой файл остаётся запасным путём и заменяет ряд до следующего обновления с биржи.</p>
  </section>`;
}

/**
 * Диагностика источника: куда приложение ходит и что видит про сеть.
 *
 * Блок раскрывается по щелчку: в обычной работе он не нужен, а при сбое
 * именно он отвечает на вопрос «тот ли адрес и пускает ли контур».
 * Переменные окружения показываются без секретов: только хост и порт.
 */
function diagnosticsBlock(refresh: RefreshResult | null | undefined): string {
  const diag = diagnoseSource();
  // Последний запрос берётся из состояния процесса: экран мог открыться с
  // ?refresh=0, и тогда в refresh его нет, хотя попытка уже была.
  const lastUrl = refresh?.url ?? refreshState().lastUrl;
  const origin =
    diag.baseSource === "env"
      ? '<span class="badge badge--accent">адрес задан окружением</span>'
      : '<span class="badge">адрес из сборки</span>';
  const warnings = diag.warnings.map((text) => `<li>${escapeHTML(text)}</li>`).join("");
  return `<details class="diag">
    <summary>Диагностика источника</summary>
    <dl class="facts">
      <div><dt>Адрес запроса</dt><dd><code>${escapeHTML(diag.base)}</code> ${origin}</dd></div>
      <div><dt>Путь</dt><dd><code>/api/v5/market/history-candles</code>, limit ${OKX.pageLimit}</dd></div>
      <div><dt>Выход в сеть</dt><dd>${escapeHTML(diag.networkText)}</dd></div>
      <div><dt>Последний запрос</dt><dd>${lastUrl === null ? "ещё не было" : `<code>${escapeHTML(lastUrl)}</code>`}</dd></div>
    </dl>
    ${warnings === "" ? "" : `<ul class="cautions">${warnings}</ul>`}
    <p class="hint">Поле доменов в карточке приложения — это список разрешённых адресов («Внешние подключения»), а не адрес запроса. Приложение читает публичные свечи OKX по адресу выше; подменить его может только переменная окружения APP_OKX_BASE.</p>
  </details>`;
}

/** Итог последней попытки обновления: успех, ожидание или причина сбоя. */
function refreshNote(refresh: RefreshResult | null | undefined): string {
  if (!refresh) return "";
  if (refresh.outcome === "failed") {
    const reason = refresh.message.replace(/[.\s]+$/, "");
    return `<p class="status status--error">Биржа недоступна: ${escapeHTML(reason)}. Расчёт идёт по сохранённому ряду.</p>`;
  }
  if (refresh.outcome === "pending") {
    return `<p class="status status--warn">${escapeHTML(refresh.message)}</p>`;
  }
  if (refresh.outcome === "updated" || refresh.outcome === "replaced") {
    return `<p class="status status--ok">${escapeHTML(refresh.message)}</p>`;
  }
  return "";
}

function disclaimer(): string {
  return `<section class="card card--pad note">
    <p class="note__title">Что здесь можно и чего нельзя ждать</p>
    <p>Вероятности считаются по историческим хвостам BTC и сравниваются с ценой входа. Это оценка вероятности, а не предсказание: модель не знает новостей, ликвидности и комиссий конкретной площадки, а редкое событие на коротком отрезке истории может встретиться один раз. Доходность «$1 262 в день» из описания приложение не воспроизводит и не обещает.</p>
  </section>`;
}

function modelSummary(model: Model): string {
  const regimes = model.regimes
    .map(
      (regime) => `<tr>
        <td>${escapeHTML(regime.label)}</td>
        <td class="num col-optional">${regime.bars}</td>
        <td class="num">${pct(regime.up.threshold, 3)}</td>
        <td class="num">${regime.up.gpd ? regime.up.xi.toFixed(2) : "—"}</td>
        <td class="num">${regime.down.gpd ? regime.down.xi.toFixed(2) : "—"}</td>
      </tr>`,
    )
    .join("");
  return `<section class="card card--pad" id="model">
    <p class="section__title">Как построена модель</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">Цена последнего бара</span><span class="kpi__value">$${price(model.lastPrice)}</span></div>
      <div class="kpi"><span class="kpi__label">Волатильность дня</span><span class="kpi__value">${pct(model.dailyVol, 2)}</span></div>
      <div class="kpi"><span class="kpi__label">Режим рынка</span><span class="kpi__value">${regimeBadge(model.currentRegime)}</span></div>
      <div class="kpi"><span class="kpi__label">Куртозис</span><span class="kpi__value">${model.kurtosis.toFixed(1)}</span></div>
    </div>
    <svg class="spark" viewBox="0 0 300 64" preserveAspectRatio="none" role="img" aria-label="Последние 96 баров активного ряда BTC">
      <path d="${model.sparkArea}" class="spark__area"></path>
      <path d="${model.sparkline}" class="spark__line"></path>
    </svg>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Режим</th><th class="num col-optional">Баров</th><th class="num">Порог u</th><th class="num"><span class="label-full">ξ роста</span><span class="label-short">ξ↑</span></th><th class="num"><span class="label-full">ξ падения</span><span class="label-short">ξ↓</span></th></tr></thead>
        <tbody>${regimes}</tbody>
      </table>
    </div>
    <p class="hint">Порог u — 90-й процентиль направленных доходностей режима. ξ выше нуля означает тяжёлый хвост: редкие движения случаются чаще, чем даёт нормальное распределение. У нормального распределения куртозис 3, у BTC он на порядок выше.</p>
  </section>`;
}

function resultCard(view: ScreenView): string {
  if (view.error || !view.result) {
    return `<section class="card card--pad" id="result" aria-live="polite">
      <p class="status status--error">${escapeHTML(view.error ?? "Нет расчёта")}</p>
    </section>`;
  }
  const result = view.result;
  const bestTone = result.hasEdge ? "status--ok" : "status--error";
  const bestText = result.hasEdge
    ? `Перевес на стороне ${result.best.label}: ${signedPct(result.best.edge)}`
    : "Перевеса нет: цена и издержки съедают преимущество модели";
  const rows = [result.up, result.down]
    .map(
      (side) => `<tr>
        <td data-label="Сторона"><strong>${side.label}</strong></td>
        <td class="num" data-label="Цена">${price(side.price, 3)}</td>
        <td class="num" data-label="С издержками">${price(side.breakeven, 3)}</td>
        <td class="num" data-label="Вероятность модели">${pct(side.modelProbability)}</td>
        <td class="num" data-label="Перевес">${signedPct(side.edge)}</td>
        <td class="num" data-label="Выплата к цене">${side.payoutRatio.toFixed(2)}</td>
      </tr>`,
    )
    .join("");
  return `<section class="card card--pad" id="result" aria-live="polite">
    <p class="section__title">Результат</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">Вероятность Up (модель)</span><span class="kpi__value">${pct(result.up.modelProbability)}</span></div>
      <div class="kpi"><span class="kpi__label">Вероятность Down (модель)</span><span class="kpi__value">${pct(result.down.modelProbability)}</span></div>
      <div class="kpi"><span class="kpi__label">Рынок платит за Up</span><span class="kpi__value">${price(result.input.priceUp, 3)}</span></div>
      <div class="kpi"><span class="kpi__label">Сдвиг страйка</span><span class="kpi__value">${signedPercent(result.movePercent)}</span></div>
    </div>
    <div class="table-wrap table-wrap--cards">
      <table>
        <thead><tr><th>Сторона</th><th class="num">Цена</th><th class="num">С издержками</th><th class="num">Модель</th><th class="num">Перевес</th><th class="num">Выплата к цене</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <p class="status ${bestTone}">${bestText}</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">Ожидание сделки</span><span class="kpi__value">${result.expectedProfit >= 0 ? "+" : "−"}$${money(Math.abs(result.expectedProfit))}</span></div>
      <div class="kpi"><span class="kpi__label">Доля Келли (÷4)</span><span class="kpi__value">${pct(result.kellyShare)}</span></div>
      <div class="kpi"><span class="kpi__label">Режим</span><span class="kpi__value kpi__value--small">${escapeHTML(result.probabilities.regimeLabel)}</span></div>
    </div>
    <p class="hint">Ожидание — доля ставки, умноженная на разность вероятностей; оно не обещает исход отдельной сделки. Доля Келли уменьшена вчетверо: модель знает меньше, чем рынок.</p>
  </section>`;
}

/** Ссылка на тот же экран с другими параметрами графика. */
function chartHref(view: ScreenView, timeframe: string, depth: number): string {
  const query = new URLSearchParams();
  query.set("tf", timeframe);
  query.set("depth", String(depth));
  query.set("spot", String(view.spot));
  query.set("strike", String(view.strike));
  query.set("price", String(view.priceUp));
  query.set("costs", String(view.costPoints));
  query.set("stake", String(view.stake));
  return `?${query.toString()}#chart`;
}

function chartCard(view: ScreenView, chart: ChartView | null | undefined): string {
  if (!chart) return "";
  const timeframe = TIMEFRAMES.find((frame) => frame.id === chart.timeframe) ?? TIMEFRAMES[0];
  const built: ChartResult = buildChart({
    candles: chart.candles,
    spot: view.spot > 0 ? view.spot : null,
    strike: view.strike > 0 ? view.strike : null,
    intervalMinutes: timeframe ? timeframe.minutes : 15,
    timeKnown: chart.timeKnown,
  });
  const first = chart.candles[0] ?? null;
  const last = chart.candles[chart.candles.length - 1] ?? null;
  const change =
    first && last && first.open > 0 ? (last.close / first.open - 1) * 100 : 0;
  const high = built.high;
  const low = built.low;
  const candles = chart.candles.length;

  const timeframeLinks = TIMEFRAMES.map((frame) => {
    const active = frame.id === chart.timeframe;
    return `<a class="chip${active ? " chip--active" : ""}" href="${chartHref(view, frame.id, chart.depth)}"${active ? ' aria-current="true"' : ""}>${escapeHTML(frame.label)}</a>`;
  }).join("");

  const depthLinks = DEPTHS.map((depth) => {
    const active = depth === chart.depth;
    return `<a class="chip${active ? " chip--active" : ""}" href="${chartHref(view, chart.timeframe, depth)}"${active ? ' aria-current="true"' : ""}>${depth}</a>`;
  }).join("");

  const sourceNote = chart.realOhlc
    ? `Свечи с площадки: open, high, low, close каждого бара — тени настоящие.`
    : `В ряду только цены закрытия: тело свечи идёт от прошлого закрытия к текущему, тени совпадают с краями тела. Загрузите CSV с колонками open/high/low/close, чтобы увидеть настоящий размах.`;

  const visibleFrom = first
    ? chart.timeKnown
      ? fullLabel(first.openTime)
      : "бар 1"
    : "—";
  const visibleTo = last
    ? chart.timeKnown
      ? fullLabel(last.openTime)
      : `бар ${chart.candles.length}`
    : "—";
  const windowCaption = chart.timeKnown
    ? `Окно: ${escapeHTML(visibleFrom)} — ${escapeHTML(visibleTo)}.`
    : `Окно: последние ${chart.candles.length} баров; в файле нет колонки времени.`;

  return `<section class="card card--pad" id="chart">
    <p class="section__title">График BTC</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">Свечей на экране</span><span class="kpi__value">${candles}</span></div>
      <div class="kpi"><span class="kpi__label">Диапазон окна</span><span class="kpi__value kpi__value--small">$${price(low, 0)} – $${price(high, 0)}</span></div>
      <div class="kpi"><span class="kpi__label">Изменение за окно</span><span class="kpi__value">${change > 0 ? "+" : change < 0 ? "−" : ""}${Math.abs(change).toLocaleString("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</span></div>
      <div class="kpi"><span class="kpi__label">Интервал</span><span class="kpi__value kpi__value--small">${escapeHTML(intervalLabel(timeframe ? timeframe.minutes : 15))}</span></div>
    </div>
    <div class="chart__controls">
      <div class="chart__group" role="group" aria-label="Таймфрейм">${timeframeLinks}</div>
      <div class="chart__group" role="group" aria-label="Сколько свечей показать">${depthLinks}</div>
    </div>
    <div class="chart" data-chart>
      ${built.svg}
      <div class="chart__tip" data-chart-tip hidden></div>
    </div>
    <p class="hint hint--inline">${windowCaption} Всего в ряду ${chart.totalBars.toLocaleString("ru-RU")} баров.</p>
    <p class="hint">${escapeHTML(sourceNote)} Линия «спот» — цена последнего закрытия, линия «страйк» — порог из калькулятора. Наведите курсор или коснитесь свечи, чтобы увидеть O/H/L/C.</p>
  </section>`;
}

/**
 * Шкала порогов: где сейчас цена Up и где начинаются торгуемые зоны.
 *
 * Ось идёт от 0 до 1 — это цена Up в долях выплаты. Торговая зона роста
 * закрашена слева, зона падения справа, полоса издержек между ними остаётся
 * нейтральной: именно она отвечает на вопрос «почему ждать».
 */
/** Число в русской записи: запятая-разделитель, как во всём экране. */
const fix = (value: number, digits: number): string =>
  value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });

function adviceGauge(advice: Advice): string {
  const clamp = (value: number): number => Math.min(Math.max(value, 0), 1);
  const percent = (value: number): string => `${(clamp(value) * 100).toFixed(1)}%`;
  const upEdge = advice.thresholds.upEntry === null ? 0 : clamp(advice.thresholds.upEntry);
  const downEdge = advice.thresholds.downEntry === null ? 1 : clamp(advice.thresholds.downEntry);
  const price = clamp(advice.marketPrice);
  const fair = clamp(advice.fairPrice);
  const upWidth = advice.thresholds.upEntry === null ? 0 : upEdge;
  const bandLeft = advice.thresholds.upEntry === null ? 0 : upEdge;
  const bandRight = advice.thresholds.downEntry === null ? 1 : downEdge;
  const bandWidth = Math.max(0, bandRight - bandLeft);
  const downWidth = Math.max(0, 1 - bandRight);
  return `<div class="gauge" role="img" aria-label="Шкала цены Up: торговые зоны и полоса ожидания">
    <div class="gauge__track">
      <span class="gauge__zone gauge__zone--up" style="left:0;width:${(upWidth * 100).toFixed(2)}%"></span>
      <span class="gauge__zone gauge__zone--wait" style="left:${(bandLeft * 100).toFixed(2)}%;width:${(bandWidth * 100).toFixed(2)}%"></span>
      <span class="gauge__zone gauge__zone--down" style="left:${(bandRight * 100).toFixed(2)}%;width:${(downWidth * 100).toFixed(2)}%"></span>
      <span class="gauge__mark gauge__mark--fair" style="left:${percent(fair)}"></span>
      <span class="gauge__mark gauge__mark--price" style="left:${percent(price)}">
        <span class="gauge__bubble">${fix(price, 2)}</span>
      </span>
    </div>
    <div class="gauge__labels">
      <span>0 — Up дёшево</span>
      <span class="gauge__band-label">полоса ожидания ${fix(advice.thresholds.band * 100, 1)} п.п.</span>
      <span>Up дорого — 1</span>
    </div>
  </div>`;
}

/** Тон и подпись вердикта: зелёный вход, красный вход вниз, серое ожидание. */
function verdictTone(advice: Advice): { badge: string; title: string } {
  if (advice.verdict === "up") return { badge: "badge--success", title: "Покупать Up — ставка на рост BTC" };
  if (advice.verdict === "down") return { badge: "badge--danger", title: "Покупать Down — ставка на падение BTC" };
  return { badge: "", title: "Ждать — входить невыгодно" };
}

const CONFIDENCE_LABELS: Record<string, string> = {
  high: "оценка устойчива",
  medium: "оценка рабочая",
  low: "оценка грубая",
};

function adviceCard(advice: Advice | null | undefined): string {
  if (!advice) return "";
  const tone = verdictTone(advice);
  const sideLabel = advice.side === "up" ? "Up" : advice.side === "down" ? "Down" : null;
  const kpis = sideLabel
    ? `<div class="kpis">
        <div class="kpi"><span class="kpi__label">Цена ${sideLabel} на рынке</span><span class="kpi__value">${fix(advice.marketPrice, 3)}</span></div>
        <div class="kpi"><span class="kpi__label">Справедливая цена по модели</span><span class="kpi__value">${fix(advice.fairPrice, 3)}</span></div>
        <div class="kpi"><span class="kpi__label">Перевес после издержек</span><span class="kpi__value kpi__value--plain">${signedPct(advice.edge)}</span></div>
        <div class="kpi"><span class="kpi__label">Доход до цели</span><span class="kpi__value">${advice.marketPrice > 0 ? `+${fix((advice.fairPrice / advice.marketPrice - 1) * 100, 1)}%` : "—"}</span></div>
      </div>`
    : `<div class="kpis">
        <div class="kpi"><span class="kpi__label">Вероятность Up по модели</span><span class="kpi__value">${pct(advice.modelProbability)}</span></div>
        <div class="kpi"><span class="kpi__label">Цена Up сейчас</span><span class="kpi__value">${fix(advice.marketPrice, 3)}</span></div>
        <div class="kpi"><span class="kpi__label">Порог входа в Up</span><span class="kpi__value">${advice.thresholds.upEntry === null ? "—" : fix(advice.thresholds.upEntry, 3)}</span></div>
        <div class="kpi"><span class="kpi__label">Порог входа в Down</span><span class="kpi__value">${advice.thresholds.downEntry === null ? "—" : fix(advice.thresholds.downEntry, 3)}</span></div>
      </div>`;

  const exits =
    advice.exits.length > 0
      ? `<ol class="rules">${advice.exits
          .map(
            (rule) => `<li class="rule"><p class="rule__title">${escapeHTML(rule.title)}</p><p class="rule__text">${escapeHTML(rule.detail)}</p></li>`,
          )
          .join("")}</ol>`
      : "";

  const cautions =
    advice.cautions.length > 0
      ? `<ul class="cautions">${advice.cautions.map((text) => `<li>${escapeHTML(text)}</li>`).join("")}</ul>`
      : "";

  const trigger = advice.trigger
    ? `<p class="advice__trigger">${escapeHTML(advice.trigger)}</p>`
    : "";

  return `<section class="card card--pad" id="advice" aria-live="polite">
    <p class="section__title">Рекомендация</p>
    <div class="advice__head">
      <span class="badge${tone.badge ? ` ${tone.badge}` : ""}">${escapeHTML(advice.headline)}</span>
      <span class="advice__confidence">${escapeHTML(CONFIDENCE_LABELS[advice.confidence] ?? "")}</span>
    </div>
    <p class="advice__title">${escapeHTML(tone.title)}</p>
    <p class="advice__reason">${escapeHTML(advice.reason)}</p>
    ${trigger}
    ${kpis}
    ${adviceGauge(advice)}
    <p class="hint">Шкала — цена Up в долях выплаты. Слева зона, где рынок оценивает рост дешевле модели; справа — где дешевле оценено падение, то есть цена Up завышена. Между ними издержки съедают перевес на обеих сторонах.</p>
    ${exits ? `<p class="advice__subtitle">Когда выходить</p>${exits}` : ""}
    ${cautions}
    <p class="hint">Режим расчёта: ${escapeHTML(advice.regimeLabel)}. Горизонт контракта — ${advice.barMinutes} мин. Это правило входа по вероятностям и цене, а не предсказание движения BTC: модель не знает новостей и ликвидности площадки.</p>
  </section>`;
}

function calculator(view: ScreenView, demoPrice: number): string {
  return `<section class="card card--pad" id="calc">
    <form class="stack" method="post" action="entries" id="trade-form">
      <p class="section__title">Калькулятор сделки</p>
      <div class="fields-grid">
        <label class="field"><span class="field__label">Цена BTC, $</span><input name="spot" inputmode="decimal" value="${price(view.spot, 2)}" required /></label>
        <label class="field"><span class="field__label">Страйк Up, $</span><input name="strike" inputmode="decimal" value="${price(view.strike, 2)}" /></label>
        <label class="field"><span class="field__label">Цена Up, доля</span><input name="price" inputmode="decimal" value="${view.priceUp}" required /></label>
        <label class="field"><span class="field__label">Издержки, п.п.</span><input name="costs" inputmode="decimal" value="${view.costPoints}" /></label>
        <label class="field"><span class="field__label">Ставка, $</span><input name="stake" inputmode="decimal" value="${view.stake}" /></label>
      </div>
      <p class="actions">
        <button class="btn-primary" type="submit">Рассчитать и сохранить</button>
        <button type="button" id="recalc">Только рассчитать</button>
        <button type="button" id="reset" data-demo="${demoPrice.toFixed(2)}">Сбросить к цене ряда</button>
      </p>
      <p class="status" id="status" role="status"></p>
    </form>
  </section>`;
}

function scanner(rows: readonly LadderRow[], spot: number): string {
  const body = rows
    .map(
      (row) => `<tr>
        <td>${signedPercent(row.percent, 2)}</td>
        <td class="num col-optional">${price(row.strike)}</td>
        <td class="num">${pct(row.up)}</td>
        <td class="num">${pct(row.down)}</td>
        <td class="num col-optional">${pct(row.normalUp)}</td>
        <td class="num">${signedPoints(row.tailGap)}</td>
      </tr>`,
    )
    .join("");
  return `<section class="card card--pad" id="scan">
    <p class="section__title">Сканер уровней</p>
    <p class="hint">Вероятность Up для страйка на заданном удалении от спота $${price(spot)}. «Нормальная» модель — та же доходность с гауссовым хвостом; разница показывает, сколько редких движений нормальное распределение теряет.</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Удаление</th><th class="num col-optional">Страйк</th><th class="num">Up</th><th class="num">Down</th><th class="num col-optional">Нормальная</th><th class="num"><span class="label-full">Хвостовой перевес</span><span class="label-short">Хвост</span></th></tr></thead>
        <tbody>${body}</tbody>
      </table>
    </div>
  </section>`;
}

function ledgerCard(
  ledger: readonly Entry[],
  stats: { count: number; positive: number; averageEdge: number },
): string {
  const rows = ledger
    .map(
      (entry) => `<tr>
        <td data-label="Когда">${new Date(entry.createdAt).toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "short" })}</td>
        <td class="num" data-label="Спот">${price(entry.spot)}</td>
        <td class="num" data-label="Страйк">${price(entry.strike)}</td>
        <td data-label="Сторона">${escapeHTML(entry.side === "up" ? "Up" : "Down")}</td>
        <td class="num" data-label="Вероятность модели">${pct(entry.modelProbability)}</td>
        <td class="num" data-label="Перевес">${signedPct(entry.edge)}</td>
        <td class="num" data-label="Ожидание">${entry.expectedProfit >= 0 ? "+" : "−"}$${money(Math.abs(entry.expectedProfit))}</td>
        <td class="num" data-label=""><form method="post" action="entries/${entry.id}/delete"><button class="btn-danger" type="submit">Удалить</button></form></td>
      </tr>`,
    )
    .join("");
  const body = ledger.length
    ? `<div class="table-wrap table-wrap--cards"><table>
        <thead><tr><th>Когда</th><th class="num">Спот</th><th class="num">Страйк</th><th>Сторона</th><th class="num">p модели</th><th class="num">Перевес</th><th class="num">Ожидание</th><th></th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>`
    : '<p class="empty">Журнал пуст: рассчитайте сделку и сохраните её.</p>';
  return `<section class="card card--pad" id="log">
    <p class="section__title">Журнал расчётов</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">Всего</span><span class="kpi__value">${stats.count}</span></div>
      <div class="kpi"><span class="kpi__label">С перевесом</span><span class="kpi__value">${stats.positive}</span></div>
      <div class="kpi"><span class="kpi__label">Средний перевес</span><span class="kpi__value">${signedPct(stats.averageEdge)}</span></div>
    </div>
    ${body}
  </section>`;
}

export function screen(context: Context, data: ScreenData): string {
  const notice = data.notice
    ? `<p class="status status--ok" role="status">${escapeHTML(data.notice)}</p>`
    : "";
  return appPage({
    title: appTitle(context.req.raw, APP_TITLE),
    request: context.req.raw,
    style: APP_STYLE,
    lang: "ru",
    nav: navigation(),
    head: '<link rel="stylesheet" href="app.css" /><script src="screen.js" defer></script>',
    body: `
      ${notice}
      ${dataCard(data.data, data.refresh)}
      ${disclaimer()}
      ${chartCard(data.view, data.chart)}
      ${calculator(data.view, data.data.model.lastPrice)}
      ${resultCard(data.view)}
      ${adviceCard(data.advice)}
      ${scanner(data.rows, data.view.spot || data.data.model.lastPrice)}
      ${ledgerCard(data.ledger, data.stats)}
      ${modelSummary(data.data.model)}
    `,
  });
}
