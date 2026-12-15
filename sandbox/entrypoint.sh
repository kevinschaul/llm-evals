#!/bin/sh
if [ -n "$SITE_FORWARD" ]; then
    socat "TCP-LISTEN:${SITE_PORT:-8765},bind=127.0.0.1,fork,reuseaddr" "TCP:$SITE_FORWARD" &
fi
exec "$@"
