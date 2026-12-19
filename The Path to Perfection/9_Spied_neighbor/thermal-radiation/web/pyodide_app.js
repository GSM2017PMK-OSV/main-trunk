let pyodide;

async function init() {
  pyodide = await loadPyodide();
  await pyodide.loadPackage(["numpy"]);

  // Определяем функции прямо в Pyodide
  await pyodide.runPythonAsync(`
    import numpy as np

    H = 6.62607015e-34
    K = 1.380649e-23
    C = 299792458.0

    def B_lambda(lam, T):
        x = H * C / (lam * K * T)
        return (2 * H * C**2) / (lam**5 * np.expm1(x))

    def B_rj(lam, T):
        return 2 * C * K * T / lam**4

    def peak_wavelength(T):
        return 2.897771955e-3 / T
  `);

  document.getElementById("status").textContent = "Готово. Двигайте ползунки.";
  update();
}

function update() {
  const T = parseFloat(document.getElementById("T").value);
  const lam_min = parseFloat(document.getElementById("lam_min").value);
  const lam_max = parseFloat(document.getElementById("lam_max").value);

  document.getElementById("T-val").textContent = T;
  document.getElementById("lam_min-val").textContent = lam_min;
  document.getElementById("lam_max-val").textContent = lam_max;

  if (!pyodide) return;

  const result = pyodide.runPython(`
import numpy as np, json

lam = np.linspace(${lam_min}, ${lam_max}, 300) * 1e-9
Bp = B_lambda(lam, ${T})
Brj = B_rj(lam, ${T})
peak = peak_wavelength(${T}) * 1e9
json.dumps({"lam": lam.tolist(), "planck": Bp.tolist(),
            "rj": Brj.tolist(), "peak": float(peak)})
`);
  const data = JSON.parse(result);

  document.getElementById("output").innerHTML = `
    <strong>λ_max (Вин):</strong> ${data.peak.toFixed(1)} нм<br>
    <strong>B_планк в пике:</strong> ${Math.max(...data.planck).toExponential(2)}<br>
    <strong>Точек:</strong> ${data.lam.length}
  `;

  drawPlot(data);
}

function drawPlot(data) {
  const canvas = document.getElementById("plot");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const pad = 40;

  ctx.clearRect(0, 0, W, H);

  const lam_nm = data.lam.map(x => x * 1e9);
  const xmin = Math.min(...lam_nm), xmax = Math.max(...lam_nm);
  const ymax = Math.max(...data.planck, ...data.rj.filter(isFinite));

  const toX = x => pad + (x - xmin) / (xmax - xmin) * (W - 2 * pad);
  const toY = y => H - pad - (y / ymax) * (H - 2 * pad);

  // оси
  ctx.strokeStyle = "#333";
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, H - pad);
  ctx.lineTo(W - pad, H - pad);
  ctx.stroke();

  // Планк
  ctx.strokeStyle = "#1f77b4";
  ctx.lineWidth = 2;
  ctx.beginPath();
  data.planck.forEach((y, i) => {
    const x = toX(lam_nm[i]), yy = toY(y);
    i === 0 ? ctx.moveTo(x, yy) : ctx.lineTo(x, yy);
  });
  ctx.stroke();

  // Рэлей—Джинс (только в пределах ymax)
  ctx.strokeStyle = "#d62728";
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  let started = false;
  data.rj.forEach((y, i) => {
    if (y > ymax * 1.5) return;
    const x = toX(lam_nm[i]), yy = toY(y);
    if (!started) { ctx.moveTo(x, yy); started = true; }
    else ctx.lineTo(x, yy);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // легенда
  ctx.fillStyle = "#1f77b4";
  ctx.fillText("Планк", W - 150, pad + 15);
  ctx.fillStyle = "#d62728";
  ctx.fillText("Рэлей—Джинс", W - 150, pad + 35);
}

document.getElementById("T").addEventListener("input", update);
document.getElementById("lam_min").addEventListener("input", update);
document.getElementById("lam_max").addEventListener("input", update);

init();
