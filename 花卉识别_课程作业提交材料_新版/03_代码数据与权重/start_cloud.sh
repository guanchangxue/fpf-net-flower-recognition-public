#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "用法：bash start_cloud.sh flowers.example.com"
    exit 2
fi

export DOMAIN="$1"
docker compose -f compose.cloud.yml up -d --build
