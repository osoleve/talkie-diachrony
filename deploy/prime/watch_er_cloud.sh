#!/usr/bin/env bash
set -euo pipefail

# Custodian for the paid E-R cloud pod. It snapshots resumable outputs, retries
# a stopped driver twice, retrieves verified final artifacts, and terminates the
# pod on completion or after the wall-clock cap.

POD_ID="${1:?usage: watch_er_cloud.sh POD_ID POD_HOST [POD_USER]}"
POD_HOST="${2:?usage: watch_er_cloud.sh POD_ID POD_HOST [POD_USER]}"
POD_USER="${3:-root}"
PRIME="${PRIME:-$HOME/.local/bin/prime}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
MAX_SECONDS="${MAX_SECONDS:-18000}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_RESTARTS="${MAX_RESTARTS:-2}"
DEST="${DEST:-$HOME/mechinterp-play/diachrony/artifacts/er_mixture_lenses_20260715_cloud}"
if [[ "$POD_USER" == "root" ]]; then
  POD_HOME="/root"
else
  POD_HOME="/home/$POD_USER"
fi
REMOTE_ROOT="$POD_HOME/mechinterp-play/diachrony"
REMOTE_OUT="$REMOTE_ROOT/artifacts/er_mixture_lenses_20260715"
REMOTE_RUN_LOG="$POD_HOME/er_run.log"
REMOTE_RUN_PID="$POD_HOME/er_run.pid"
SSH_OPTS=(
  -i "$SSH_KEY"
  -o BatchMode=yes
  -o StrictHostKeyChecking=no
  -o ConnectTimeout=15
  -o ConnectionAttempts=1
  -o ServerAliveInterval=10
  -o ServerAliveCountMax=1
)

log() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*"
}

pod_ssh() {
  ssh "${SSH_OPTS[@]}" "$POD_USER@$POD_HOST" "$@"
}

pod_status() {
  "$PRIME" pods status "$POD_ID" --output json --plain 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["status"])'
}

snapshot() {
  mkdir -p "$DEST"
  pod_ssh "tar -C '$REMOTE_ROOT/artifacts' -cf - er_mixture_lenses_20260715" |
    tar -C "$DEST" --strip-components=1 -xf -
  pod_ssh "cat '$REMOTE_RUN_LOG'" >"$DEST/er_run.log" || true
  log "snapshot copied to $DEST"
}

complete() {
  pod_ssh "
    test -f '$REMOTE_OUT/mix_a/vintage/jacobian_lens.pt' &&
    test -f '$REMOTE_OUT/mix_b/vintage/jacobian_lens.pt' &&
    test -f '$REMOTE_OUT/mix_a/web/jacobian_lens.pt' &&
    test -f '$REMOTE_OUT/mix_b/web/jacobian_lens.pt' &&
    test -f '$REMOTE_OUT/mix_a/vintage/metadata.json' &&
    test -f '$REMOTE_OUT/mix_b/vintage/metadata.json' &&
    test -f '$REMOTE_OUT/mix_a/web/metadata.json' &&
    test -f '$REMOTE_OUT/mix_b/web/metadata.json' &&
    grep -q 'all four E-R fits complete' '$REMOTE_RUN_LOG'
  "
}

driver_running() {
  pod_ssh "test -s '$REMOTE_RUN_PID' && kill -0 \$(cat '$REMOTE_RUN_PID') 2>/dev/null"
}

restart_driver() {
  pod_ssh "
    cd '$REMOTE_ROOT'
    export HF_HOME='$POD_HOME/mechinterp-play/.hf-cache'
    nohup bash deploy/prime/run_er_parallel.sh '$POD_HOME/mechinterp-play' \
      > '$REMOTE_RUN_LOG' 2>&1 &
    echo \$! > '$REMOTE_RUN_PID'
  "
}

terminate_pod() {
  "$PRIME" pods terminate "$POD_ID" --yes --plain
}

started="$(date +%s)"
restarts=0
log "watching pod=$POD_ID host=$POD_HOST cap=${MAX_SECONDS}s"

while true; do
  now="$(date +%s)"
  elapsed=$((now - started))
  status="$(pod_status || true)"

  if [[ "$status" != "ACTIVE" ]]; then
    case "$status" in
      TERMINATED|ERROR|FAILED)
        log "pod status is $status; watcher stopping"
        exit 2
        ;;
      *)
        log "pod status is ${status:-unavailable}; waiting for recovery"
        sleep "$POLL_SECONDS"
        continue
        ;;
    esac
  fi

  if ! pod_ssh "true"; then
    log "pod is active but SSH is temporarily unavailable; waiting"
    sleep "$POLL_SECONDS"
    continue
  fi

  if complete; then
    log "all four fits complete; retrieving artifacts"
    snapshot
    log "retrieval verified; terminating pod"
    terminate_pod
    log "pod terminated"
    exit 0
  fi

  if (( elapsed >= MAX_SECONDS )); then
    log "wall-clock cap reached; preserving partial artifacts and terminating pod"
    snapshot || true
    terminate_pod
    exit 3
  fi

  if ! driver_running; then
    snapshot || true
    if (( restarts >= MAX_RESTARTS )); then
      log "driver stopped after $restarts retries; terminating pod"
      terminate_pod
      exit 4
    fi
    restarts=$((restarts + 1))
    log "driver stopped; starting resumable retry $restarts/$MAX_RESTARTS"
    restart_driver
  fi

  sleep "$POLL_SECONDS"
done
