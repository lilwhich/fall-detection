#!/usr/bin/env bash
# 跌倒检测演示台 · macOS / Linux 启动脚本
set -u
cd "$(dirname "$0")"

PY="python3"
[ -x ".venv/bin/python" ] && PY=".venv/bin/python"
[ -x "venv/bin/python" ] && PY="venv/bin/python"
[ -n "${FALL_PYTHON:-}" ] && [ -x "${FALL_PYTHON}" ] && PY="${FALL_PYTHON}"
# .python_path: 单行解释器路径, 已被 .gitignore 忽略, 只存在于本机
[ -f ".python_path" ] && PY="$(head -n 1 .python_path)"

if ! "$PY" -c "import mediapipe, cv2" >/dev/null 2>&1; then
  echo "[提示] 依赖未就绪，正在安装 requirements.txt ..."
  "$PY" -m pip install -r requirements.txt || { echo "[错误] 依赖安装失败"; exit 1; }
fi

PORT="${1:-8765}"
echo "============================================"
echo "  Fall Detection Demo / 跌倒检测演示台"
echo "  Python : $PY"
echo "  地址   : http://127.0.0.1:$PORT/demo.html"
echo "  Ctrl+C 停止服务"
echo "============================================"

"$PY" app.py "$PORT" &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT INT TERM

sleep 2
URL="http://127.0.0.1:$PORT/demo.html"
if command -v open >/dev/null 2>&1; then open "$URL"
elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"
else echo "请手动访问 $URL"; fi

wait $PID
