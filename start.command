#!/bin/bash
# 知了 · Python 服务端启动脚本（macOS / Linux）
export LC_ALL=C
cd "$(dirname "$0")" || exit 1

PY="$(command -v python3)"
if [ -z "$PY" ]; then echo "未找到 python3，请先安装 Python 3"; exit 1; fi

if [ ! -f config.json ]; then
  cp config.example.json config.json
  echo "已生成 config.json —— 填入 llm.key 后重启即可真跑（不填也能完整演示）"
fi

# 启动后自动打开浏览器（macOS 用 open，Linux 用 xdg-open）
( sleep 1; if command -v open >/dev/null 2>&1; then open "http://127.0.0.1:8765"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "http://127.0.0.1:8765"; fi ) &
exec "$PY" server.py
