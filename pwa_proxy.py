"""PWA-enabled ASGI wrapper around Streamlit for root-scoped mobile installation.

Serves /manifest.json, /sw.js (with Service-Worker-Allowed: /), and injects PWA
tags into initial HTML so Chrome/Safari recognize StudyMate AI as an installable
standalone mobile app, while forwarding HTTP and WebSocket traffic to Streamlit.
"""

from __future__ import annotations

import asyncio
import atexit
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import uvicorn
import websockets
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STREAMLIT_HOST = "127.0.0.1"
STREAMLIT_PORT = int(os.getenv("STUDYMATE_INTERNAL_PORT", "8502"))
PUBLIC_HOST = os.getenv("STUDYMATE_HOST", "0.0.0.0")
PUBLIC_PORT = int(os.getenv("STUDYMATE_PORT", "8501"))

_PWA_HEAD_INJECT = """
<link rel="manifest" href="/manifest.json" />
<meta name="theme-color" content="#6366F1" />
<meta name="mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="StudyMate AI" />
<link rel="apple-touch-icon" href="/app/static/icons/icon-192.png" />
<script>
window.addEventListener('beforeinstallprompt', function(e) {
  e.preventDefault();
  window.__smInstallPrompt = e;
});
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(function() {});
}
</script>
"""

_st_proc: subprocess.Popen | None = None
_http_client: httpx2.AsyncClient | None = None


def _start_streamlit_backend() -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(BASE_DIR / "app.py"),
        "--server.address",
        STREAMLIT_HOST,
        "--server.port",
        str(STREAMLIT_PORT),
        "--server.headless",
        "true",
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "false",
    ]
    proc = subprocess.Popen(cmd, cwd=str(BASE_DIR))

    # Wait briefly until Streamlit accepts connections
    import socket

    for _ in range(50):
        if proc.poll() is not None:
            break
        with socket.socket() as sock:
            if sock.connect_ex((STREAMLIT_HOST, STREAMLIT_PORT)) == 0:
                break
        time.sleep(0.25)
    return proc


def _stop_streamlit_backend() -> None:
    global _st_proc
    if _st_proc and _st_proc.poll() is None:
        _st_proc.terminate()
        try:
            _st_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _st_proc.kill()
    _st_proc = None


atexit.register(_stop_streamlit_backend)


@asynccontextmanager
async def lifespan(app: Starlette):
    global _st_proc, _http_client
    _st_proc = _start_streamlit_backend()
    _http_client = httpx2.AsyncClient(
        base_url=f"http://{STREAMLIT_HOST}:{STREAMLIT_PORT}",
        timeout=60.0,
        follow_redirects=False,
    )
    try:
        yield
    finally:
        if _http_client is not None:
            await _http_client.aclose()
        _stop_streamlit_backend()


async def serve_manifest(request: Request) -> Response:
    return FileResponse(
        STATIC_DIR / "manifest.json",
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache"},
    )


async def serve_sw(request: Request) -> Response:
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
    )


async def proxy_http(request: Request) -> Response:
    assert _http_client is not None
    path = request.url.path
    if request.url.query:
        path = f"{path}?{request.url.query}"

    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "accept-encoding", "connection")
    }
    body = await request.body()
    upstream = await _http_client.request(
        method=request.method,
        url=path,
        headers=headers,
        content=body,
    )

    resp_headers = {
        k: v
        for k, v in upstream.headers.items()
        if k.lower() not in ("content-length", "content-encoding", "transfer-encoding", "connection")
    }
    content = upstream.content
    ctype = upstream.headers.get("content-type", "")
    if "text/html" in ctype.lower():
        html = content.decode("utf-8", errors="ignore")
        if "<title>Streamlit</title>" in html:
            html = html.replace("<title>Streamlit</title>", "<title>StudyMate AI</title>", 1)
        if "</head>" in html and "/manifest.json" not in html:
            html = html.replace("</head>", f"{_PWA_HEAD_INJECT}</head>", 1)
        content = html.encode("utf-8")

    return Response(content=content, status_code=upstream.status_code, headers=resp_headers)


async def proxy_ws(websocket: WebSocket) -> None:
    subprotocols = websocket.scope.get("subprotocols") or []
    await websocket.accept(subprotocol=subprotocols[0] if subprotocols else None)
    path = websocket.url.path
    if websocket.url.query:
        path = f"{path}?{websocket.url.query}"
    target_url = f"ws://{STREAMLIT_HOST}:{STREAMLIT_PORT}{path}"

    try:
        async with websockets.connect(
            target_url,
            subprotocols=subprotocols or None,
            max_size=None,
        ) as upstream_ws:

            async def client_to_upstream() -> None:
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg["type"] == "websocket.disconnect":
                            break
                        if "text" in msg and msg["text"] is not None:
                            await upstream_ws.send(msg["text"])
                        elif "bytes" in msg and msg["bytes"] is not None:
                            await upstream_ws.send(msg["bytes"])
                except WebSocketDisconnect:
                    pass

            async def upstream_to_client() -> None:
                try:
                    async for data in upstream_ws:
                        if isinstance(data, bytes):
                            await websocket.send_bytes(data)
                        else:
                            await websocket.send_text(data)
                except Exception:
                    pass

            tasks = [
                asyncio.create_task(client_to_upstream()),
                asyncio.create_task(upstream_to_client()),
            ]
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
    except Exception:
        pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


app = Starlette(
    lifespan=lifespan,
    routes=[
        Route("/manifest.json", serve_manifest, methods=["GET", "HEAD"]),
        Route("/sw.js", serve_sw, methods=["GET", "HEAD"]),
        WebSocketRoute("/{path:path}", proxy_ws),
        Route("/{path:path}", proxy_http, methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"]),
        Route("/", proxy_http, methods=["GET", "HEAD"]),
    ],
)


if __name__ == "__main__":
    uvicorn.run(app, host=PUBLIC_HOST, port=PUBLIC_PORT, log_level="warning")
