#!/bin/sh
set -eu
umask 077
origin_key=$(cat /run/secrets/origin-key)
# Only render the URL-safe, randomly generated service credential into nginx syntax.
case "$origin_key" in
    ''|*[!A-Za-z0-9_-]*) echo "Invalid private origin credential" >&2; exit 1 ;;
esac
if [ "${#origin_key}" -lt 32 ]; then
    echo "Private origin credential is too short" >&2
    exit 1
fi
printf 'proxy_set_header Authorization "Bearer %s";\n' "$origin_key" > /tmp/gateway-origin.inc
unset origin_key
exec nginx -g 'daemon off;'
