#!/usr/bin/env bash
# Wait for a remote job to finish, then print its log tail.
# The pattern MUST use the [x] bracket trick, e.g. '[t]rain_combat.py --data ...': the remote pgrep command itself
# lives in a bash -c command line that contains the pattern text, so a plain 'train_combat.py' pattern matches the
# wrapper and the wait never ends.
# usage: pack/remote_poll.sh '<pattern>' '<remote log>' [timeout_min]
set -u
PAT=${1:?pattern}
LOG=${2:?remote log}
MIN=${3:-60}
for i in $(seq 1 $((MIN * 2))); do
  if ! MSYS_NO_PATHCONV=1 PYTHONPATH=./.zcode/pylibs timeout 20 python .zcode/remote.py run "pgrep -f '$PAT' >/dev/null" >/dev/null 2>&1; then
    echo "DONE $(date)"
    break
  fi
  sleep 20
done
MSYS_NO_PATHCONV=1 PYTHONPATH=./.zcode/pylibs timeout 40 python .zcode/remote.py run "cd /workspace/sts-lightspeed-toolkit && tail -40 '$LOG'"
