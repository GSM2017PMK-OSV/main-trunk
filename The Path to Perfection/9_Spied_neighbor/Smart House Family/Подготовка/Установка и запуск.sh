sudo apt install fail2ban -y
sudo systemctl enable --now fail2ban
sudo fail2ban-client status sshd        # проверка
sudo tail -f /var/log/fail2ban.log      # наблюдать за банами
