#!/usr/bin/env bash
# 美股多维分析终端启动脚本
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "首次运行，创建虚拟环境..."
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
  echo "依赖安装完成。"
fi

exec .venv/bin/python -m backend.main
