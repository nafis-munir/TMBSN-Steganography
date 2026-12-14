#!/usr/bin/env bash
set -euo pipefail
git clone https://github.com/parkjun210/TM-BSN.git TM-BSN
git -C TM-BSN rev-parse HEAD > upstream_commit.txt
