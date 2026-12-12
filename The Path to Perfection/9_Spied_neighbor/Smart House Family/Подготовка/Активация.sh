ln -s /etc/nginx/sites-available/smart-house /etc/nginx/sites-enabled/
rm /etc/nginx/sites-enabled/default
nginx -t && systemctl reload nginx
