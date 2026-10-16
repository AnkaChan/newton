#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Called once by the independent deadline supervisor. No training or Git writes to a remote.
set -euo pipefail
umask 077
: "${NIO_JOB_ROOT:?}" "${NIO_CODE_COMMIT:?}" "${NIO_ASSETS_COMMIT:?}" "${NIO_ASSET_PATH:?}"
: "${NIO_PLAN_PATH:?}" "${NIO_BOOTSTRAP:?}" "${NIO_DEPLOY_KEY_B64:?}"

# These tools must be present in the reviewed image. Missing tools fail the attempt.
for tool in git ssh uv python3 cc; do command -v "$tool" >/dev/null; done
python3 -c 'import sys; assert sys.version_info >= (3, 12)'
test -s /tmp/nio_known_hosts
key=$(mktemp /tmp/nio-rest-key.XXXXXX)
trap 'rm -f "$key"' EXIT
printf '%s' "${NIO_DEPLOY_KEY_B64}" | base64 -d > "$key"
unset NIO_DEPLOY_KEY_B64
chmod 600 "$key"
export GIT_SSH_COMMAND="ssh -i ${key} -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=/tmp/nio_known_hosts"
export GIT_TERMINAL_PROMPT=0

git init -q "${NIO_JOB_ROOT}/repo"
cd "${NIO_JOB_ROOT}/repo"
git remote add origin git@github.com:AnkaChan/newton-nio.git
git fetch -q --depth=1 origin "$NIO_CODE_COMMIT"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$NIO_CODE_COMMIT"
cmp "$NIO_BOOTSTRAP" experiments/lido/bench/rest_contact_campaign.py
cmp /tmp/rest_contact_job.sh experiments/lido/osmo/rest_contact_job.sh

# Read the one reviewed input archive from an exact assets commit. No report branches or substitute weights.
git fetch -q --depth=1 origin "$NIO_ASSETS_COMMIT"
git show "${NIO_ASSETS_COMMIT}:${NIO_ASSET_PATH}" > "${NIO_JOB_ROOT}/inputs.tar"
python3 "$NIO_BOOTSTRAP" stage-assets "$NIO_PLAN_PATH" "${NIO_JOB_ROOT}/inputs.tar" "$PWD"
rm "${NIO_JOB_ROOT}/inputs.tar"

# The environment build stays inside the original job deadline. No unpinned fallback installation.
export UV_CACHE_DIR="${NIO_JOB_ROOT}/uv-cache" UV_LINK_MODE=copy
uv sync --locked --no-progress --extra dev --extra torch-cu12
.venv/bin/python -c 'import torch,warp; assert torch.cuda.device_count() == 4; print(torch.__version__, warp.__version__)'
