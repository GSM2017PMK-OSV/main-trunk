const canvas = document.getElementById('canvas');
const T_slider = document.getElementById('T');
const T_val = document.getElementById('T-val');

async function init() {
  if (!navigator.gpu) {
    alert('WebGPU не поддерживается этим браузером.');
    return;
  }

  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const shaderCode = await (await fetch('shader.wgsl')).text();
  const shaderModule = device.createShaderModule({ code: shaderCode });

  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shaderModule, entryPoint: 'vs_main' },
    fragment: {
      module: shaderModule,
      entryPoint: 'fs_main',
      targets: [{ format }],
    },
    primitive: { topology: 'triangle-list' },
  });

  const uniformBuffer = device.createBuffer({
    size: 6 * 4, // 6 float32
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
  });

  function updateUniforms() {
    const T = parseFloat(T_slider.value);
    const lam_min = 1e-7;
    const lam_max = 3e-6;
    const max_flux = planck_max(lam_min, lam_max, T);
    const data = new Float32Array([
      T, lam_min, lam_max,
      canvas.width, canvas.height, max_flux,
    ]);
    device.queue.writeBuffer(uniformBuffer, 0, data);
  }

  function planck_max(lam_min, lam_max, T) {
    // грубая оценка пика
    const lam_peak = 2.897771955e-3 / T;
    const lam = Math.max(lam_min, Math.min(lam_max, lam_peak));
    const H = 6.62607015e-34, K = 1.380649e-23, C = 299792458.0;
    const x = H * C / (lam * K * T);
    return (2 * H * C * C) / (Math.pow(lam, 5) * (Math.exp(x) - 1));
  }

  function render() {
    updateUniforms();
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(6);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  T_slider.addEventListener('input', () => {
    T_val.textContent = T_slider.value;
    render();
  });

  function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    render();
  }
  window.addEventListener('resize', resize);

  resize();
}

init().catch(console.error);
