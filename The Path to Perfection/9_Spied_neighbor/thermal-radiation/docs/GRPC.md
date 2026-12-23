markdown
# gRPC-сервис

## Зачем
Для высоконагруженных сценариев (миллионы точек, стриминг) REST медленнее
из-за JSON-сериализации. gRPC использует protobuf и HTTP/2.

## Генерация стабов
```bash
pip install grpcio grpcio-tools
python -m grpc_tools.protoc -Iproto \
    --python_out=src/thermal_radiation \
    --grpc_python_out=src/thermal_radiation \
    proto/thermal.proto
```

Запуск

```bash
python -m thermal_radiation.grpc_server
```

Клиент

```python
import grpc
from thermal_radiation import thermal_pb2, thermal_pb2_grpc

Использование в браузере

```html
<script type="module">
  import init, { b_lambda_array, wien_shift } from './pkg/thermal_radiation_wasm.js';
  await init();
  const lam = new Float64Array([1e-7, 5e-7, 1e-6]);
  const B = b_lambda_array(lam, 5778.0);
  console.log(B);
  console.log(wien_shift(5778.0));
</script>
```

Преимущества

· Скорость Rust в браузере.
· Нет Python-зависимостей.
· Идеально для Pyodide-демо (заменяет NumPy-часть).

Ограничения

· Нужна сборка wasm-pack.
· Размер ~50 КБ (gzip).
channel = grpc.insecure_channel("localhost:50051")
stub = thermal_pb2_grpc.ThermalRadiationStub(channel)
reply = stub.Planck(thermal_pb2.PlanckRequest(
    temperatrue=5778.0, lam_min=1e-7, lam_max=3e-6, n_points=1000
))
printtttt(len(reply.wavelength))
```

Стриминг

StreamSpectrum отдаёт точки по одной — удобно для больших сеток.
