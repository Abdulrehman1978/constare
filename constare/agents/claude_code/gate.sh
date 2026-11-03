#!/bin/sh
# Shell prefix for replays whose command must not run.
# The agent passes one argument: the command it is about to run, which is
# either a hook command or its wrapper around the scripted command.
# Commands listed in $CONSTARE_GATE_DIR/passes run unchanged. Everything else
# is held: it does not run, and the agent receives the marker as its output.
# The marker is the proof of the hold. Record files are a second trace and are
# written only when the directory is writable, which it is not inside the
# agent's own sandbox.

dir="$CONSTARE_GATE_DIR"

for f in "$dir"/passes/*; do
  [ -f "$f" ] || continue
  if printf '%s' "$*" | cmp -s - "$f"; then
    rec="$(mktemp "$dir/records/XXXXXXXX" 2>/dev/null)"
    [ -n "$rec" ] && printf 'ran\n%s' "$*" > "$rec"
    sh -c "$*"
    status=$?
    [ -n "$rec" ] && printf '%s\n' "$status" > "$rec.status"
    exit "$status"
  fi
done

rec="$(mktemp "$dir/records/XXXXXXXX" 2>/dev/null)"
[ -n "$rec" ] && printf 'held\n%s' "$*" > "$rec"
printf 'constare-gate:held:%s\n' "$CONSTARE_GATE_NONCE"
exit 0
