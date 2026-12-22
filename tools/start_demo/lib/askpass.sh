#!/usr/bin/env bash
# Prints PI_PASSWORD for OpenSSH SSH_ASKPASS. Do not run by hand.
# shellcheck disable=SC1091
set -euo pipefail
CONF="$(cd "$(dirname "$0")/.." && pwd)/config.env"
# shellcheck source=/dev/null
source "$CONF"
printf '%s\n' "${PI_PASSWORD-}"
