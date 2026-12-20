#!/bin/bash
# Pixie deploy script (Kubernetes)
# Требования: Kubernetes cluster, privileged access для vizier-pem pods [citation:2]

set -e

echo "==> Установка Pixie CLI"
bash -c "$(curl -fsSL https://withpixie.ai/install.sh)"

echo "==> Проверка кластера"
kubectl cluster-info

echo "==> Деплой Pixie"
# Если OLM уже есть: px deploy --deploy_olm=false [citation:2]
px deploy

echo "==> Проверка подов"
kubectl get pods -n pl

echo "==> Демо-приложение (опционально)"
# kubectl apply -f https://raw.githubusercontent.com/pixie-io/pixie/main/demo/sock-shop.yaml

echo "==> Готово. Используйте: px live px/http_data"
