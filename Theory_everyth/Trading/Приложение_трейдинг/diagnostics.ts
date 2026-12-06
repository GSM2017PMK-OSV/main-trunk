/**
 * Диагностика источника котировок.
 *
 * Зачем это нужно. При сбое приложение раньше писало «Биржа недоступна» без
 * адреса, и человек не мог отличить три разные причины: код ходит не туда,
 * контур не пускает наружу, или биржа ответила ошибкой. Здесь собирается
 * одна строка состояния и адрес последней попытки.
 *
 * Секреты сюда не попадают: прокси-переменные показываются только фактом
 * наличия и хостом без логина и пароля.
 */

import { OKX, okxBase } from "./market.js";

/** Откуда взят адрес OKX: по умолчанию из сборки или из окружения. */
export function baseSource(): { readonly base: string; readonly source: "env" | "default" } {
  const configured = process.env.APP_OKX_BASE?.trim();
  const fromEnv = Boolean(configured && /^https?:\/\//.test(configured));
  return { base: okxBase(), source: fromEnv ? "env" : "default" };
}

/**
 * Хост прокси без учётных данных.
 *
 * `http://user:pass@proxy.local:3128` → `proxy.local:3128`. Пароль не должен
 * попасть ни на экран, ни в JSON, ни в журнал: это единственное место, где
 * приложение вообще читает эти переменные.
 */
export function proxyHost(raw: string | undefined): string | null {
  if (raw === undefined || raw.trim() === "") return null;
  try {
    const url = new URL(raw.trim());
    return url.host || null;
  } catch {
    // Не URL: вырезаем всё до последней «@» вместе с логином и паролем, иначе
    // строка вида `http://user:secret@bad host` утечёт в диагностику целиком.
    const text = raw.trim();
    const at = text.lastIndexOf("@");
    return at === -1 ? text : text.slice(at + 1).trim();
  }
}

export interface NetworkEnvironment {
  /** Прокси для HTTPS: хост и порт, без учётных данных. */
  readonly httpsProxy: string | null;
  readonly httpProxy: string | null;
  /**
   * Флаг, без которого встроенный fetch в Node не смотрит на HTTP(S)_PROXY.
   * Проверено на Node 24: изнутри процесса переменная не действует, только из
   * окружения контейнера до запуска.
   */
  readonly envProxyFlag: boolean;
}

/** Значения, которыми флаг выключают: всё остальное непустое считается включением. */
const OFF_VALUES = new Set(["", "0", "false", "off", "no"]);

export function networkEnvironment(env: NodeJS.ProcessEnv = process.env): NetworkEnvironment {
  const flag = env.NODE_USE_ENV_PROXY?.trim();
  return {
    httpsProxy: proxyHost(env.HTTPS_PROXY ?? env.https_proxy),
    httpProxy: proxyHost(env.HTTP_PROXY ?? env.http_proxy),
    envProxyFlag: flag !== undefined && !OFF_VALUES.has(flag.toLowerCase()),
  };
}

export interface SourceDiagnosis {
  /** Базовый адрес OKX, который реально используется. */
  readonly base: string;
  /** `default` — из сборки, `env` — подменён переменной окружения. */
  readonly baseSource: "env" | "default";
  readonly venueLabel: string;
  readonly network: NetworkEnvironment;
  /** Готовая фраза для экрана: что видно про выход в сеть. */
  readonly networkText: string;
  /** Предупреждения, которые человек должен увидеть до попытки обновления. */
  readonly warnings: readonly string[];
}

/**
 * Что видно про сеть до запроса.
 *
 * Приложение не может проверить чужой контур заранее: доступность egress
 * решается на стороне платформы. Поэтому здесь честно перечисляются факты,
 * которые оно видит изнутри, и не делается вывода «сеть работает».
 */
export function diagnoseSource(env: NodeJS.ProcessEnv = process.env): SourceDiagnosis {
  const { base, source } = baseSource();
  const network = networkEnvironment(env);
  const warnings: string[] = [];
  const proxy = network.httpsProxy ?? network.httpProxy;
  if (proxy === null) {
    warnings.push(
      "В окружении не задан HTTPS_PROXY: если контур выпускает наружу только через прокси, обновление не пройдёт.",
    );
  } else if (!network.envProxyFlag) {
    warnings.push(
      `Прокси ${proxy} задан, но NODE_USE_ENV_PROXY не включён: встроенный fetch в Node 24 такой прокси игнорирует.`,
    );
  }
  if (source === "env") {
    warnings.push(`Адрес OKX подменён переменной APP_OKX_BASE на ${base}: проверьте, что это тот же контур.`);
  }

  const proxyText =
    proxy === null
      ? "Прокси не задан — запрос пойдёт напрямую"
      : network.envProxyFlag
        ? `Прокси ${proxy}, флаг NODE_USE_ENV_PROXY включён`
        : `Прокси ${proxy}, но флаг NODE_USE_ENV_PROXY выключен — fetch его не увидит`;

  return {
    base,
    baseSource: source,
    venueLabel: OKX.label,
    network,
    networkText: proxyText,
    warnings,
  };
}
