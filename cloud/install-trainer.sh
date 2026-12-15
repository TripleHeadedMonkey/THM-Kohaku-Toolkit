#!/usr/bin/env bash
set -euo pipefail
pin=$(python3 -c 'import json,re; d=json.load(open("/opt/thm/trainer-lock.json")); assert d["repository"]=="https://github.com/TripleHeadedMonkey/KohakuMossTrainer.git" and re.fullmatch("[a-f0-9]{40}", d["commit"]); print(d["commit"])')
git init -q /opt/kohaku
git -C /opt/kohaku fetch --quiet --depth=1 https://github.com/TripleHeadedMonkey/KohakuMossTrainer.git "$pin"
git -C /opt/kohaku checkout --quiet --detach FETCH_HEAD
test "$(git -C /opt/kohaku rev-parse HEAD)" = "$pin"
python3 -m venv /opt/kohaku/.venv
py=/opt/kohaku/.venv/bin/python
"$py" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 \
    'torch==2.14.1+cu130' 'torchvision==0.29.1+cu130'
printf '%s\n' 'torch==2.14.1+cu130' 'torchvision==0.29.1+cu130' > /tmp/thm-torch-constraints.txt
"$py" -m pip install --no-cache-dir --constraint /tmp/thm-torch-constraints.txt -e '/opt/kohaku[cuda]'
"$py" -m pip check
