// 3D-визуализация рулиады через Plotly

let currentDepth = 3;

async function loadDepth(depth) {
    currentDepth = depth;
    const r = await fetch(`/api/multiway3d?depth=${depth}`);
    const data = await r.json();
    render3D(data);
}

function render3D(data) {
    const nodes = data.nodes;
    const links = data.links;

    // Позиции: x = depth, y = случайное, z = размер
    const xs = [], ys = [], zs = [], texts = [], sizes = [];
    const idToIdx = {};

    nodes.forEach((n, i) => {
        idToIdx[n.id] = i;
        xs.push(n.depth);
        ys.push(n.y || Math.random() * 10);
        zs.push(n.z || Math.random() * 10);
        sizes.push(5 + n.size * 2);
        texts.push(`d=${n.depth}<br>рёбер=${n.size}<br>id=${n.id.slice(0,8)}`);
    });

    // Рёбра как линии
    const edgeX = [], edgeY = [], edgeZ = [];
    links.forEach(l => {
        const i = idToIdx[l.source];
        const j = idToIdx[l.target];
        if (i === undefined || j === undefined) return;
        edgeX.push(xs[i], xs[j], null);
        edgeY.push(ys[i], ys[j], null);
        edgeZ.push(zs[i], zs[j], null);
    });

    const nodeTrace = {
        type: 'scatter3d',
        mode: 'markers',
        x: xs, y: ys, z: zs,
        text: texts,
        marker: {
            size: sizes,
            color: xs,
            colorscale: 'Viridis',
            showscale: true,
            colorbar: { title: 'глубина' }
        },
        hoverinfo: 'text',
        name: 'состояния'
    };

    const edgeTrace = {
        type: 'scatter3d',
        mode: 'lines',
        x: edgeX, y: edgeY, z: edgeZ,
        line: { color: 'rgba(100,150,255,0.3)', width: 1 },
        hoverinfo: 'none',
        name: 'переходы'
    };

    const layout = {
        paper_bgcolor: '#0a0a0a',
        plot_bgcolor: '#0a0a0a',
        font: { color: '#e2e8f0' },
        scene: {
            xaxis: { title: 'глубина', color: '#e2e8f0' },
            yaxis: { title: 'y', color: '#e2e8f0' },
            zaxis: { title: 'z', color: '#e2e8f0' },
            bgcolor: '#0a0a0a'
        },
        margin: { t: 20, b: 20, l: 20, r: 20 }
    };

    Plotly.newPlot('ruliad3d', [edgeTrace, nodeTrace], layout, {responsive: true});
}

// Автозапуск
window.addEventListener('load', () => {
    if (document.getElementById('ruliad3d')) {
        loadDepth(3);
    }
});
