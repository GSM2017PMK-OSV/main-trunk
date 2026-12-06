/**
 * Диагностика источника: адрес OKX, прокси и предупреждения.
 *
 * Главное здесь — секреты. Приложение читает HTTPS_PROXY, а в нём контур
 * может держать логин и пароль. Если такая строка попадёт на экран или в
 * журнал, это утечка, поэтому проверяем именно вырезание учётных данных.
 *
 * Второе — предупреждение о NODE_USE_ENV_PROXY: без этого флага встроенный
 * fetch в Node 24 прокси не видит, и человек должен узнать об этом до
 * попытки обновления, а не по непонятному «сеть недоступна».
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { baseSource, diagnoseSource, networkEnvironment, proxyHost } from "../src/diagnostics.js";

function env(over: Record<string, string | undefined> = {}): NodeJS.ProcessEnv {
  return { ...over } as NodeJS.ProcessEnv;
}

test("адрес OKX по умолчанию — www.okx.com из сборки", () => {
  const result = baseSource();
  assert.equal(result.base, "https://www.okx.com");
  assert.equal(result.source, "default");
});

test("APP_OKX_BASE подменяет адрес и помечается как источник env", () => {
  const before = process.env.APP_OKX_BASE;
  process.env.APP_OKX_BASE = "https://proxy.corp.local/okx";
  try {
    const result = baseSource();
    assert.equal(result.base, "https://proxy.corp.local/okx");
    assert.equal(result.source, "env");
    const diag = diagnoseSource(env());
    assert.ok(diag.warnings.some((text) => /APP_OKX_BASE/.test(text)), "подмена адреса должна предупреждать");
  } finally {
    if (before === undefined) delete process.env.APP_OKX_BASE;
    else process.env.APP_OKX_BASE = before;
  }
});

test("мусор в APP_OKX_BASE игнорируется: остаётся адрес из сборки", () => {
  const before = process.env.APP_OKX_BASE;
  process.env.APP_OKX_BASE = "proxy.corp.local:3128";
  try {
    const result = baseSource();
    assert.equal(result.base, "https://www.okx.com");
    assert.equal(result.source, "default");
  } finally {
    if (before === undefined) delete process.env.APP_OKX_BASE;
    else process.env.APP_OKX_BASE = before;
  }
});

test("прокси показывается хостом и портом без логина и пароля", () => {
  assert.equal(proxyHost("http://user:secret@proxy.corp.local:3128"), "proxy.corp.local:3128");
  assert.equal(proxyHost("http://proxy.corp.local:8080"), "proxy.corp.local:8080");
  assert.equal(proxyHost(undefined), null);
  assert.equal(proxyHost("   "), null);
  // Строка, не похожая на URL, не должна протащить пароль.
  assert.equal(proxyHost("http://user:secret@bad host"), "bad host");
});

test("без прокси диагностика предупреждает, что запрос пойдёт напрямую", () => {
  const diag = diagnoseSource(env());
  assert.equal(diag.network.httpsProxy, null);
  assert.match(diag.networkText, /напрямую/);
  assert.ok(diag.warnings.some((text) => /HTTPS_PROXY/.test(text)));
});

test("прокси без NODE_USE_ENV_PROXY помечается как невидимый для fetch", () => {
  const diag = diagnoseSource(env({ HTTPS_PROXY: "http://proxy.corp.local:3128" }));
  assert.equal(diag.network.httpsProxy, "proxy.corp.local:3128");
  assert.equal(diag.network.envProxyFlag, false);
  assert.match(diag.networkText, /флаг NODE_USE_ENV_PROXY выключен/);
  assert.ok(diag.warnings.some((text) => /NODE_USE_ENV_PROXY/.test(text)));
});

test("прокси с включённым флагом считается рабочим вариантом", () => {
  const diag = diagnoseSource(env({ HTTPS_PROXY: "http://proxy.corp.local:3128", NODE_USE_ENV_PROXY: "1" }));
  assert.equal(diag.network.envProxyFlag, true);
  assert.match(diag.networkText, /флаг NODE_USE_ENV_PROXY включён/);
  assert.deepEqual(diag.warnings, []);
});

test("NODE_USE_ENV_PROXY=0 и false считаются выключенным флагом", () => {
  for (const value of ["0", "false", "off", ""]) {
    const diag = networkEnvironment(env({ NODE_USE_ENV_PROXY: value }));
    assert.equal(diag.envProxyFlag, false, `значение ${JSON.stringify(value)} не должно включать флаг`);
  }
  for (const value of ["1", "true", "yes"]) {
    const diag = networkEnvironment(env({ NODE_USE_ENV_PROXY: value }));
    assert.equal(diag.envProxyFlag, true, `значение ${JSON.stringify(value)} должно включать флаг`);
  }
});

test("строчные имена переменных прокси тоже читаются", () => {
  const diag = networkEnvironment(env({ https_proxy: "http://lower.local:3128" }));
  assert.equal(diag.httpsProxy, "lower.local:3128");
});

test("HTTP_PROXY учитывается, когда HTTPS_PROXY не задан", () => {
  const diag = diagnoseSource(env({ HTTP_PROXY: "http://only-http.local:3128", NODE_USE_ENV_PROXY: "1" }));
  assert.equal(diag.network.httpsProxy, null);
  assert.equal(diag.network.httpProxy, "only-http.local:3128");
  assert.match(diag.networkText, /only-http\.local:3128/);
});
