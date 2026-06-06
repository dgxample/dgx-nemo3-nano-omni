import os
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response

app = FastAPI()

_api_port = int(os.environ.get("API_PORT", "5000"))
_vllm_base = f"http://127.0.0.1:{_api_port + 1}"
_html_path = Path(__file__).parent / "webui.html"

_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "transfer-encoding",
    "te", "trailers", "upgrade", "host", "content-length",
    "content-encoding",
})


@app.get("/")
async def ui() -> Response:
    try:
        return HTMLResponse(_html_path.read_text())
    except FileNotFoundError:
        return Response(content=b"webui.html not found", status_code=503)


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
)
async def proxy(request: Request, path: str) -> Response:
    url = f"{_vllm_base}/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP
    }
    body = await request.body()

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.request(
                method=request.method,
                url=url,
                headers=headers,
                content=body,
            )
    except httpx.ConnectError:
        return Response(content=b"vLLM not ready", status_code=503)
    except httpx.TimeoutException:
        return Response(content=b"Request timed out", status_code=504)

    resp_headers = {
        k: v for k, v in resp.headers.items()
        if k.lower() not in _HOP_BY_HOP
    }
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers=resp_headers,
    )
