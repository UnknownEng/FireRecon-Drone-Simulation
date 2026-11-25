"""Minimal Chrome DevTools Protocol client (aiohttp websocket) for headless capture."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.request

import aiohttp

CHROME_PATHS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]


def find_browser():
    for p in CHROME_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Chrome/Edge not found")


def launch(url, width=1280, height=720, port=9333, headless=True):
    prof = tempfile.mkdtemp(prefix="firesim_rec_")
    args = [find_browser(), f"--remote-debugging-port={port}", f"--user-data-dir={prof}",
            f"--window-size={width},{height}", "--no-first-run", "--no-default-browser-check",
            "--ignore-gpu-blocklist", "--force_high_performance_gpu", "--enable-gpu-rasterization", "--use-angle=d3d11",
            "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows", "--autoplay-policy=no-user-gesture-required",
            "--hide-scrollbars", "--mute-audio"]
    if headless:
        args.append("--headless=new")
    args.append(url)
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1) as r:
                tabs = [t for t in json.loads(r.read()) if t.get("type") == "page"]
                if tabs:
                    return proc, tabs[0]["webSocketDebuggerUrl"]
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("browser did not start")


class CDP:
    def __init__(self, ws_url):
        self.ws_url = ws_url
        self.i = 0
        self.pending = {}

    async def __aenter__(self):
        self.sess = aiohttp.ClientSession()
        self.ws = await self.sess.ws_connect(self.ws_url, max_msg_size=64 * 1024 * 1024)
        self.reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *a):
        self.reader.cancel()
        await self.ws.close()
        await self.sess.close()

    async def _read(self):
        async for msg in self.ws:
            d = json.loads(msg.data)
            if "id" in d and d["id"] in self.pending:
                self.pending.pop(d["id"]).set_result(d)

    async def call(self, method, **params):
        self.i += 1
        fut = asyncio.get_event_loop().create_future()
        self.pending[self.i] = fut
        await self.ws.send_str(json.dumps({"id": self.i, "method": method, "params": params}))
        d = await asyncio.wait_for(fut, 30)
        if "error" in d:
            raise RuntimeError(f"{method}: {d['error']}")
        return d.get("result", {})

    async def eval(self, expr):
        r = await self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        return r.get("result", {}).get("value")

    async def screenshot_jpeg(self, quality=85) -> bytes:
        r = await self.call("Page.captureScreenshot", format="jpeg", quality=quality)
        return base64.b64decode(r["data"])
