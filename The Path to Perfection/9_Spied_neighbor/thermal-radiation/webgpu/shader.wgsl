// Шейдер: вычисляет B(λ,T) на GPU и раскрашивает пиксели.

struct Params {
  temperature: f32,
  lam_min: f32,
  lam_max: f32,
  width: f32,
  height: f32,
  max_flux: f32,
};

@group(0) @binding(0) var<uniform> params: Params;

const H: f32 = 6.62607015e-34;
const K: f32 = 1.380649e-23;
const C: f32 = 299792458.0;

fn planck(lam: f32, T: f32) -> f32 {
  let x = H * C / (lam * K * T);
  if (x > 700.0) { return 0.0; }
  return (2.0 * H * C * C) / (pow(lam, 5.0) * (exp(x) - 1.0));
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
  var positions = array<vec2<f32>, 6>(
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
    vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
  );
  let p = positions[idx];
  return vec4<f32>(p, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let x = pos.x / params.width;
  let y = pos.y / params.height;
  let lam = params.lam_min + x * (params.lam_max - params.lam_min);
  let B = planck(lam, params.temperature);
  let norm = B / params.max_flux;
  // цвет: чёрный → красный → жёлтый → белый
  let r = min(1.0, norm * 2.0);
  let g = min(1.0, max(0.0, norm * 2.0 - 0.5));
  let b = min(1.0, max(0.0, norm * 2.0 - 1.2));
  return vec4<f32>(r, g, b, 1.0);
}
