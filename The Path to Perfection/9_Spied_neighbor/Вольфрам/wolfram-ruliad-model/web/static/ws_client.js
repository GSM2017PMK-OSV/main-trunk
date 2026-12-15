// WebSocket клиент для rule 110
let ws = null;
let canvas = null;
let ctx = null;
let rows = [];

function initRule110WS(canvasId) {
    canvas = document.getElementById(canvasId);
    if (!canvas) return;
    ctx = canvas.getContext('2d');

    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/ws/rule110`);

    ws.onopen = () => {
        ws.send(JSON.stringify({ width: 80, delay: 0.05 }));
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === 'frame') {
            rows.push(data.state);
            if (rows.length > 100) rows.shift();
            drawRule110();
        }
    };

    ws.onerror = (e) => console.error('WS error', e);
}

function drawRule110() {
    if (!ctx || !rows.length) return;
    const w = rows[0].length;
    const h = rows.length;
    canvas.width = w;
    canvas.height = h;
    const img = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const v = rows[y][x] ? 0 : 255;
            const idx = (y * w + x) * 4;
            img.data[idx] = v;
            img.data[idx + 1] = v;
            img.data[idx + 2] = v;
            img.data[idx + 3] = 255;
        }
    }
    ctx.putImageData(img, 0, 0);
}

function stopRule110WS() {
    if (ws) {
        ws.close();
        ws = null;
    }
    rows = [];
}
