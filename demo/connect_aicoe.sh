#!/bin/bash
# Open ONE persistent SSH connection to aicoe (an SSH "ControlMaster") that the demo
# reuses for every big-model query. Run this ONCE before the demo and leave it running.
#
# Why: aicoe's fail2ban bans you if you burst many new SSH connections. This opens a
# SINGLE socket (/tmp/aicoe-cm); every request the demo makes to aicoe multiplexes over
# that one socket instead of dialing a new connection. That is exactly the "connect once,
# keep it connected, don't burst" behaviour you want — enforced for you.
#
#   bash demo/connect_aicoe.sh up       # open the one connection (idempotent)
#   bash demo/connect_aicoe.sh status   # is it alive?
#   bash demo/connect_aicoe.sh down     # close it cleanly when done
set -u
CP=/tmp/aicoe-cm
case "${1:-up}" in
  up)
    if ssh -o ControlPath="$CP" -O check aicoe 2>/dev/null; then
      echo "aicoe connection already open ($CP) — nothing to do."
      exit 0
    fi
    echo "opening ONE persistent connection to aicoe (force-IPv4)..."
    ssh -4 -o ConnectTimeout=30 -o ControlMaster=auto -o ControlPath="$CP" \
        -o ControlPersist=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -fN aicoe \
      && ssh -o ControlPath="$CP" -O check aicoe \
      && echo "connected. Leave it. The demo (and its big-model queries) reuse this socket." \
      || echo "could not connect — wait ~1 min (do NOT retry in a burst) and try 'up' again."
    ;;
  status)
    ssh -o ControlPath="$CP" -O check aicoe 2>/dev/null && echo "(reachable)" \
      || echo "aicoe NOT connected — run: bash demo/connect_aicoe.sh up"
    ;;
  down)
    ssh -o ControlPath="$CP" -O exit aicoe 2>/dev/null && echo "closed." || echo "was not open."
    ;;
  *) echo "usage: bash demo/connect_aicoe.sh {up|status|down}" ;;
esac
