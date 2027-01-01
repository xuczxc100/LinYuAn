#!/bin/sh
# 把目前提交的版本裝到 /opt/lya 並重新啟動 Telegram 服務。需要 root。
set -e
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
new=$(mktemp -d /opt/lya.XXXXXX)
git archive HEAD lya | tar -x -C "$new"
git rev-parse HEAD > "$new/VERSION"
chmod 755 "$new"
rm -rf /opt/lya.before
[ ! -d /opt/lya ] || mv /opt/lya /opt/lya.before
mv "$new" /opt/lya
cp deploy/lya-telegram.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable lya-telegram
systemctl restart lya-telegram
