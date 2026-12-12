# На сервере
mkdir -p /opt/smart-house && cd /opt/smart-house

# Вариант А: клонировать из GitHub (если репо уже там)
git clone https://github.com/ТВОЙ_ЮЗЕР/smart-house-family.git .

# Вариант Б: загрузить файлы через scp с локальной машины
# (выполняй НА СВОЁМ КОМПЬЮТЕРЕ, не на сервере)
# scp -r ./smart-house-family/* root@ТВОЙ_IP:/opt/smart-house/

# Запусти через Docker Compose
docker compose up --build -d

# Проверь
curl http://localhost:8000/health
