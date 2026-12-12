sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow 2222/tcp        # SSH (новый порт)
sudo ufw allow 80/tcp          # HTTP (Nginx)
sudo ufw allow 443/tcp         # HTTPS
sudo ufw --force enable
sudo ufw status verbose
