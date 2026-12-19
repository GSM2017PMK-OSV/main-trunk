import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.1, 1000);
camera.position.set(10, 8, 12);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

// Оси
const axesHelper = new THREE.AxesHelper(8);
scene.add(axesHelper);

// Сетка
const grid = new THREE.GridHelper(20, 20, 0x444444, 0x222222);
scene.add(grid);

// Формула Планка
const H = 6.62607015e-34, K = 1.380649e-23, C = 299792458.0;
function B_lambda(lam, T) {
  const x = H * C / (lam * K * T);
  if (x > 700) return 0;
  return (2 * H * C * C) / (Math.pow(lam, 5) * (Math.exp(x) - 1));
}

// Построение поверхности B(λ, T)
let mesh = null;

function buildSurface(T_min, T_max, lam_min, lam_max, nT, nLam) {
  const geometry = new THREE.PlaneGeometry(1, 1, nT - 1, nLam - 1);
  const positions = geometry.attributes.position;
  const colors = new Float32Array(positions.count * 3);
  const maxVal = B_lambda(lam_min + (lam_max - lam_min) * 0.5, T_max);

  let idx = 0;
  for (let i = 0; i < nT; i++) {
    for (let j = 0; j < nLam; j++) {
      const T = T_min + (T_max - T_min) * i / (nT - 1);
      const lam = lam_min + (lam_max - lam_min) * j / (nLam - 1);
      const B = B_lambda(lam, T);
      const x = (j / (nLam - 1) - 0.5) * 10;
      const z = (i / (nT - 1) - 0.5) * 10;
      const y = (B / maxVal) * 6;
      positions.setXYZ(idx, x, y, z);

      // цвет по температуре (псевдо-спектр)
      const tNorm = i / (nT - 1);
      const r = Math.min(1, tNorm * 1.5);
      const g = Math.min(1, 1 - Math.abs(tNorm - 0.5) * 2);
      const b = Math.max(0, 1 - tNorm * 1.5);
      colors[idx * 3] = r;
      colors[idx * 3 + 1] = g;
      colors[idx * 3 + 2] = b;
      idx++;
    }
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  return geometry;
}

function updateSurface() {
  if (mesh) {
    scene.remove(mesh);
    mesh.geometry.dispose();
  }
  const geom = buildSurface(1000, 10000, 1e-7, 3e-6, 60, 60);
  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
    metalness: 0.3,
    roughness: 0.7,
  });
  mesh = new THREE.Mesh(geom, mat);
  scene.add(mesh);

  // индикатор пика для выбранной T
  const T = parseFloat(document.getElementById('T').value);
  const lam_peak = 2.897771955e-3 / T;
  document.getElementById('peak-info').textContent =
    `λ_max = ${(lam_peak * 1e9).toFixed(1)} нм`;
}

// Освещение
scene.add(new THREE.AmbientLight(0xffffff, 0.4));
const light = new THREE.DirectionalLight(0xffffff, 1.0);
light.position.set(10, 15, 10);
scene.add(light);

updateSurface();

document.getElementById('T').addEventListener('input', e => {
  document.getElementById('T-val').textContent = e.target.value;
  document.getElementById('peak-info').textContent =
    `λ_max = ${(2.897771955e-3 / parseFloat(e.target.value) * 1e9).toFixed(1)} нм`;
});

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();
