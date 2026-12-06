/* Подсказка на свечном графике.
   Свечи рисует сервер, поэтому скрипт не строит геометрию заново: он берёт
   подпись из data-tip у свечи или её полосы наведения. Так подсказка не может
   разойтись с картинкой, а работа без JS остаётся полноценной — график виден.

   Плюс прежние действия калькулятора: пересчёт без сохранения и сброс цены. */

(function () {
  /* ---------- График ---------- */

  function bindChart() {
    const root = document.querySelector("[data-chart]");
    if (!root) return;
    const tip = root.querySelector("[data-chart-tip]");
    if (!(tip instanceof HTMLElement)) return;
    const hits = root.querySelectorAll("[data-tip]");

    function place(target) {
      const text = target.getAttribute("data-tip");
      if (!text) return;
      tip.textContent = text;
      tip.hidden = false;
      const zone = root.getBoundingClientRect();
      const box = target.getBoundingClientRect();
      const tipBox = tip.getBoundingClientRect();
      // Подсказка держится внутри карточки: на телефоне она иначе уезжает за край.
      let left = box.left - zone.left + box.width / 2 - tipBox.width / 2;
      left = Math.max(4, Math.min(left, zone.width - tipBox.width - 4));
      let top = box.top - zone.top - tipBox.height - 8;
      if (top < 0) top = box.bottom - zone.top + 8;
      tip.style.left = left + "px";
      tip.style.top = top + "px";
    }

    function hide() {
      tip.hidden = true;
      tip.textContent = "";
    }

    hits.forEach((hit) => {
      hit.addEventListener("mouseenter", () => place(hit));
      hit.addEventListener("focus", () => place(hit));
      hit.addEventListener("mouseleave", hide);
      hit.addEventListener("blur", hide);
      // Касание: браузер сначала даёт pointerdown, потом click. Берём pointerdown,
      // чтобы подсказка появилась на первом касании, а не после второго.
      hit.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        place(hit);
      });
    });

    root.addEventListener("mouseleave", hide);
    document.addEventListener("pointerdown", (event) => {
      if (!root.contains(event.target)) hide();
    });
  }

  /* ---------- Калькулятор ---------- */

  function bindCalculator() {
    const form = document.querySelector("#trade-form");
    if (!(form instanceof HTMLFormElement)) return;

    const status = document.querySelector("#status");

    function params() {
      const data = new FormData(form);
      const query = new URLSearchParams();
      for (const [key, value] of data.entries()) {
        if (typeof value === "string" && value.trim() !== "") query.set(key, value.trim());
      }
      return query;
    }

    function say(message, tone) {
      if (!status) return;
      status.className = "status" + (tone ? " status--" + tone : "");
      status.textContent = message;
    }

    const recalc = document.querySelector("#recalc");
    if (recalc) {
      recalc.addEventListener("click", () => {
        if (!form.reportValidity()) return;
        const query = params();
        query.set("notice", "Пересчитано без сохранения");
        window.location.assign("?" + query.toString() + "#result");
      });
    }

    const reset = document.querySelector("#reset");
    if (reset) {
      reset.addEventListener("click", () => {
        const demo = reset.getAttribute("data-demo");
        if (!demo) return;
        const spot = form.elements.namedItem("spot");
        const strike = form.elements.namedItem("strike");
        if (spot instanceof HTMLInputElement) spot.value = demo;
        if (strike instanceof HTMLInputElement) strike.value = demo;
        say("Подставлена демонстрационная цена. Нажмите «Только рассчитать».", "warn");
      });
    }

    form.addEventListener("submit", () => {
      const button = form.querySelector("button[type=submit]");
      if (button instanceof HTMLButtonElement) {
        button.classList.add("is-busy");
        button.disabled = true;
      }
      say("Считаю и сохраняю…");
    });
  }

  bindChart();
  bindCalculator();
})();