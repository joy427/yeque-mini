"""Windows desktop launcher for MelodyMap v0.9."""

from __future__ import annotations

import socket
import threading
import time
import urllib.request

import uvicorn
import webview

from live_emotion import live_engine
from lamp_link import lamp_link
from server import app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for_server(url: str, timeout_s: float = 12.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("MelodyMap 本地服务没有在预期时间内启动。")


def main() -> None:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, name="melodymap-local-server", daemon=True)
    thread.start()
    _wait_for_server(url)
    try:
        window = webview.create_window(f"MelodyMap Desktop · v{app.version}", url, width=1280, height=900, min_size=(980, 680))
        webview.start(gui="edgechromium", debug=False)
        del window
    finally:
        lamp_link.disable()
        live_engine.shutdown()
        server.should_exit = True
        thread.join(timeout=3)


if __name__ == "__main__":
    main()
