ufw allow 2222/tcp   # твой новый SSH
ufw allow 80/tcp
ufw allow 443/tcp
ufw --force enable
ufw status
