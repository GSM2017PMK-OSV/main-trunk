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

channel = grpc.insecure_channel("localhost:50051")
stub = thermal_pb2_grpc.ThermalRadiationStub(channel)
reply = stub.Planck(thermal_pb2.PlanckRequest(
    temperature=5778.0, lam_min=1e-7, lam_max=3e-6, n_points=1000
))
print(len(reply.wavelength))
```

Стриминг

StreamSpectrum отдаёт точки по одной — удобно для больших сеток.
