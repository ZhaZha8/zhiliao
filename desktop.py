#!/usr/bin/env python3
"""知了 · 桌面版（V9.2）

原生窗口（macOS WKWebView / Windows WebView2 / Linux GTK）+ 内嵌真 Python 后端。
同一个 server.py、同一个 SQLite 记忆库、同一套 /api —— 不是套壳浏览器，是后端进程直启。

用法：python3 desktop.py          （需要 pip install pywebview，仅此一个依赖）
无 pywebview 时自动回落：只起后端并打开系统默认浏览器，功能完整。
"""
import os
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8765


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_backend(port):
    """以子进程启动 server.py（真 Python 后端：SSE 流式 / SQLite / A2A / 任务规划全保留）。"""
    proc = subprocess.Popen(
        [sys.executable, os.path.join(HERE, "server.py"),
         "--host", "127.0.0.1", "--port", str(port), "--quiet"],
        cwd=HERE,
    )
    for _ in range(50):
        try:
            with urllib.request.urlopen(
                    "http://127.0.0.1:%d/api/health" % port, timeout=1) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.1)
    return proc


def main():
    port = PORT if _is_free(PORT) else _free_port()
    proc = start_backend(port)
    url = "http://127.0.0.1:%d/" % port
    try:
        import webview  # pywebview
    except ImportError:
        print("未安装 pywebview，回落系统浏览器模式：%s" % url)
        import webbrowser
        webbrowser.open(url)
        try:
            proc.wait()
        except KeyboardInterrupt:
            pass
        finally:
            proc.terminate()
        return
    webview.create_window(
        "知了 · 双智能体", url, width=1180, height=780,
        min_size=(390, 640), background_color="#0b0f14",
    )
    try:
        webview.start()
    finally:
        proc.terminate()


def _is_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


if __name__ == "__main__":
    main()
