#!/bin/bash
# Local half of the full-scale run: push the code, deliver the token, start the
# job, pull the results back. Everything heavy happens on the rented box.
#
#   scripts/vast_launch_fullscale.sh ssh1.vast.ai 17954          # push + start
#   scripts/vast_launch_fullscale.sh ssh1.vast.ai 17954 --pull   # collect later
#   scripts/vast_launch_fullscale.sh ssh1.vast.ai 17954 --logs   # tail the log
#
# The HF token is streamed over ssh stdin straight into the box's
# ~/.cache/huggingface/token. It is never echoed, never put on a command line
# (where `ps` would show it), and never enters the rsync payload -- the push
# excludes .env*, tokens and keys, the same way ~/.claude/remote-build/sync.sh
# does for the other boxes.
set -euo pipefail

HOST="${1:?usage: $0 <host> <port> [--pull|--logs]}"
PORT="${2:?missing port}"
MODE="${3:-start}"
# --check needs no host; it is handled after the token is resolved, below.
SSH=(ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$PORT" "root@$HOST")
# The Vast base image's rsync daemon answers `recv_rules: buffer overflow` for
# any exclude list, so code moves as a tar stream over the same ssh channel.
TAR_EXCLUDES=(--exclude=./data --exclude=./results --exclude=./.git
              --exclude=./.env --exclude='./.env.*' --exclude='./.dev.vars*'
              --exclude='*.pem' --exclude='*.key' --exclude='*.gsm'
              --exclude='./.venv*' --exclude=./cache --exclude='./.DS_Store'
              --exclude='__pycache__')

REMOTE_DIR=/workspace/thesis-v4
# Which remote job to start. The main run is the default; the secondary gate
# is `REMOTE_SCRIPT=scripts/vast_gate.sh REMOTE_LOG=logs/gate.log`.
REMOTE_SCRIPT="${REMOTE_SCRIPT:-scripts/vast_fullscale.sh}"
REMOTE_LOG="${REMOTE_LOG:-logs/fullscale.log}"

case "$MODE" in
  --pull)
    mkdir -p results
    "${SSH[@]}" "cd $REMOTE_DIR && tar czf - results" | tar xzf - -C . \
      && echo "results/ pulled from $HOST"
    exit 0
    ;;
  --logs)
    "${SSH[@]}" "tail -40 $REMOTE_DIR/$REMOTE_LOG"
    exit 0
    ;;
esac

# Token resolution, in order: $HF_TOKEN, then a token file, then the project's
# .env (HUGGING_FACE_API_KEY). The value is never echoed -- only its length --
# and .env is excluded from the rsync payload, so the box only ever sees it on
# stdin. The repo-root .env is two levels up from this script.
TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.config/huggingface/token}"
ENV_FILE="${HF_ENV_FILE:-$(cd "$(dirname "$0")/../.." && pwd)/.env}"

resolve_token() {
  if [ -n "${HF_TOKEN:-}" ]; then printf '%s' "$HF_TOKEN"; return 0; fi
  if [ -f "$TOKEN_FILE" ]; then cat "$TOKEN_FILE"; return 0; fi
  if [ -f "$ENV_FILE" ]; then
    local v
    v=$(grep -E '^(HUGGING_FACE_API_KEY|HF_TOKEN|HUGGINGFACE_TOKEN)=' "$ENV_FILE" 2>/dev/null \
        | head -1 | cut -d= -f2- | tr -d '"'"'"' \r')
    if [ -n "$v" ]; then printf '%s' "$v"; return 0; fi
  fi
  return 1
}

TOKEN="$(resolve_token)" || {
  echo "no HF token: set HF_TOKEN, write $TOKEN_FILE, or add HUGGING_FACE_API_KEY to $ENV_FILE" >&2
  exit 2
}
if [ "${#TOKEN}" -lt 20 ]; then
  echo "the resolved token is ${#TOKEN} characters -- too short to be a token" >&2
  exit 2
fi

if [ "$MODE" = "--check" ]; then
  # Verify the token reaches the gated repo, printing only status codes and the
  # account name -- never the token. This is the whole of what renting would
  # prove about access, without renting anything.
  code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOKEN" \
         "https://huggingface.co/api/datasets/mueller91/MLAAD/tree/main")
  who=$(curl -s -H "Authorization: Bearer $TOKEN" "https://huggingface.co/api/whoami-v2" \
        | python3 -c "import json,sys; print(json.load(sys.stdin).get('name',''))" 2>/dev/null)
  echo "token length : ${#TOKEN}"
  echo "account      : ${who:-unknown}"
  echo "gated tree   : HTTP $code"
  [ "$code" = "200" ] && echo "OK: the token can read the gated repo" \
                      || { echo "FAIL: the token cannot read the gated repo" >&2; exit 3; }
  exit 0
fi

"${SSH[@]}" "mkdir -p $REMOTE_DIR"
echo "pushing code..."
tar czf - "${TAR_EXCLUDES[@]}" . | "${SSH[@]}" "tar xzf - -C $REMOTE_DIR"

echo "delivering token over stdin..."
printf '%s' "$TOKEN" | "${SSH[@]}" "mkdir -p ~/.cache/huggingface && cat > ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token && echo 'token bytes on box:' \$(wc -c < ~/.cache/huggingface/token)"

echo "starting $REMOTE_SCRIPT ..."
"${SSH[@]}" "cd $REMOTE_DIR && mkdir -p logs results && nohup bash $REMOTE_SCRIPT > $REMOTE_LOG 2>&1 & sleep 20; tail -12 $REMOTE_LOG"

cat <<EOF

Started. Next:
  scripts/vast_launch_fullscale.sh $HOST $PORT --logs     # watch it
  scripts/vast_launch_fullscale.sh $HOST $PORT --pull     # collect results/
Remember to destroy the instance when results/ is back -- it bills by the hour.
EOF
