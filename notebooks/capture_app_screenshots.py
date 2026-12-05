"""Fast 25s capture of Tab 2, Tab 4, Tab 5, and BANKNIFTY screenshots from live OptionEdge app."""
from __future__ import annotations

import asyncio, base64, json, socket, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import aiohttp

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "video_assets" / "screenshots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ST_PORT = 8513
CDP_PORT = 9230
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _find_chrome() -> str:
    for c in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]:
        if Path(c).exists():
            return c
    raise FileNotFoundError("Chrome/Edge not found")


def _wait_port(host: str, port: int, timeout: float = 40.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), timeout=1.5):
                return
        except OSError:
            time.sleep(0.4)
    raise TimeoutError(f"Timeout {host}:{port}")


async def _cdp(ws, mid: int, method: str, params: dict | None = None) -> dict:
    await ws.send_json({"id": mid, "method": method, "params": params or {}})
    while True:
        msg = await ws.receive_json()
        if msg.get("id") == mid:
            return msg.get("result", {})


async def _run():
    with _OPENER.open(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=5) as r:
        targets = json.loads(r.read().decode("utf-8"))
    ws_url = next(t for t in targets if t.get("type") == "page")["webSocketDebuggerUrl"]
    mid = 0
    async with aiohttp.ClientSession() as sess:
        async with sess.ws_connect(ws_url, max_msg_size=64 * 1024 * 1024) as ws:
            async def call(m, p=None):
                nonlocal mid
                mid += 1
                return await _cdp(ws, mid, m, p)

            await call("Page.enable")
            await call("Runtime.enable")
            await call("Emulation.setDeviceMetricsOverride", {"width": 1600, "height": 940, "deviceScaleFactor": 1.25, "mobile": False})
            await call("Page.navigate", {"url": f"http://127.0.0.1:{ST_PORT}"})

            # Wait until main H2 + 5 tabs appear
            for i in range(60):
                r = await call("Runtime.evaluate", {
                    "expression": "document.querySelectorAll('button[data-baseweb=\"tab\"]').length",
                    "returnByValue": True,
                })
                if (r.get("result", {}).get("value") or 0) >= 5:
                    print(f"Loaded 5 tabs in {i}s")
                    break
                await asyncio.sleep(0.8)
            await asyncio.sleep(4.0)

            async def click_center(selector: str, idx: int = 0):
                js = f"""(() => {{
                    const els = document.querySelectorAll({json.dumps(selector)});
                    const el = els[{idx}];
                    if (!el) return null;
                    el.scrollIntoView({{block: 'center'}});
                    const b = el.getBoundingClientRect();
                    return {{x: b.left + b.width/2, y: b.top + b.height/2}};
                }})()"""
                r = await call("Runtime.evaluate", {"expression": js, "returnByValue": True})
                pt = r.get("result", {}).get("value")
                if pt:
                    await call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": pt["x"], "y": pt["y"], "button": "left", "clickCount": 1})
                    await call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": pt["x"], "y": pt["y"], "button": "left", "clickCount": 1})
                    return True
                return False

            async def snap(name: str):
                r = await call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
                raw = base64.b64decode(r["data"])
                p = OUT_DIR / name
                p.write_bytes(raw)
                print(f"Captured {name} ({len(raw)/1024:.1f} KiB)")

            # Tab 4: Institutional Backtest & Spread Inspector
            if await click_center('button[data-baseweb="tab"]', 3):
                await asyncio.sleep(3.5)
                await snap("shot_tab4_backtest.png")

            # Tab 5: ONNX FP16/INT8 & Live Benchmark
            if await click_center('button[data-baseweb="tab"]', 4):
                await asyncio.sleep(3.0)
                await snap("shot_tab5_onnx.png")

            # Tab 2: Multi-Task, 4-Modality & Stat Tests
            if await click_center('button[data-baseweb="tab"]', 1):
                await asyncio.sleep(3.0)
                await snap("shot_tab2_multitask.png")

            # Switch to BANKNIFTY via sidebar button
            js_bn = """(() => {
                const btns = Array.from(document.querySelectorAll('section[data-testid="stSidebar"] button'));
                const b = btns.find(x => x.innerText && x.innerText.includes('BANKNIFTY'));
                if (!b) return null;
                const r = b.getBoundingClientRect();
                return {x: r.left + r.width/2, y: r.top + r.height/2};
            })()"""
            r = await call("Runtime.evaluate", {"expression": js_bn, "returnByValue": True})
            pt = r.get("result", {}).get("value")
            if pt:
                await call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": pt["x"], "y": pt["y"], "button": "left", "clickCount": 1})
                await call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": pt["x"], "y": pt["y"], "button": "left", "clickCount": 1})
                await asyncio.sleep(4.0)
                await click_center('button[data-baseweb="tab"]', 0)
                await asyncio.sleep(3.0)
                await snap("shot_banknifty_tab1.png")


def main():
    chrome = _find_chrome()
    st_proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
         "--server.address", "127.0.0.1", "--server.port", str(ST_PORT),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    chrome_proc = None
    try:
        _wait_port("127.0.0.1", ST_PORT, 40.0)
        time.sleep(1.5)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as ud:
            chrome_proc = subprocess.Popen(
                [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-proxy-server",
                 f"--remote-debugging-port={CDP_PORT}", f"--user-data-dir={ud}",
                 "--window-size=1600,940", "about:blank"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            _wait_port("127.0.0.1", CDP_PORT, 20.0)
            time.sleep(1.0)
            asyncio.run(_run())
    finally:
        for p in (chrome_proc, st_proc):
            if p:
                p.terminate()
                try:
                    p.wait(timeout=4)
                except Exception:
                    p.kill()


if __name__ == "__main__":
    main()
