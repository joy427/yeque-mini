from __future__ import annotations

import logging
import os
import socket
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn


HOST = "127.0.0.1"
PORT = 8786
ROOT = Path(os.environ.get("MELODYMAP_ROOT", r"D:\MelodyMap"))
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "server.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("melodymap.launcher")


def open_when_ready() -> None:
    for _ in range(120):
        try:
            with socket.create_connection((HOST, PORT), timeout=0.2):
                webbrowser.open(f"http://{HOST}:{PORT}/")
                return
        except OSError:
            time.sleep(0.25)


if __name__ == "__main__":
    try:
        logger.info("Starting MelodyMap at http://%s:%s/", HOST, PORT)
        threading.Thread(target=open_when_ready, daemon=True).start()
        uvicorn.run("server:app", host=HOST, port=PORT, log_level="info")
    except Exception:
        logger.exception("MelodyMap server stopped unexpectedly")
        raise
    finally:
        logger.info("MelodyMap server stopped")

