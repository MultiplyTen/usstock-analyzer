#!/usr/bin/env bash
# 美股多维分析终端启动脚本（macOS / Linux）
set -euo pipefail
cd "$(dirname "$0")"

# 优先用 python3，回退到 python
PY=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done

if [ -z "$PY" ]; then
  echo "[错误] 未找到 python3，请先安装 Python 3.10 或更高版本"
  echo "macOS:  brew install python@3.12"
  echo "Ubuntu: sudo apt install python3 python3-venv"
  exit 1
fi

# 检查版本 >= 3.10
if ! "$PY" -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)"; then
  echo "[错误] Python 版本过低，需要 3.10 或更高版本（当前：$("$PY" --version)）"
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "首次运行，创建虚拟环境..."
  "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
  echo "依赖安装完成。"
fi

exec .venv/bin/python -m backend.main
