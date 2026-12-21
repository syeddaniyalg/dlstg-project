import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dlstg.settings import configure_environment, seed_everything

configure_environment()

import numpy as np
from aiohttp import WSMsgType, web

from diarizer import LATENCY, LiveStream, build_pipeline

STATIC = Path(__file__).resolve().parent / "static"
MODEL_NAME = "Graph matching network, Variant 2 step 3, noturn, seed 42"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the live speaker diarization demo on localhost.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None, help="default: the device in configs/experiment.yaml")
    return parser.parse_args()


def start_padding(stream: LiveStream) -> float:
    return (stream.window - stream.hop) / stream.rate


def ready_message(stream: LiveStream) -> dict:
    return {"type": "ready", "model": MODEL_NAME, "latency": stream.latency, "step": stream.hop / stream.rate,
            "sample_rate": stream.rate}


def segments_message(stream: LiveStream, segments: list[dict]) -> dict:
    return {"type": "segments", "segments": [s for s in segments if s["end"] > 0], "decided": stream.decided_until()}


async def handle_control(stream: LiveStream, socket: web.WebSocketResponse, text: str) -> None:
    command = json.loads(text).get("type")
    if command in ("start", "stop"):
        stream.reset(start_padding(stream))
        await socket.send_json({"type": "reset"})


async def handle_audio(stream: LiveStream, socket: web.WebSocketResponse, data: bytes) -> None:
    segments = await asyncio.to_thread(stream.push, np.frombuffer(data, dtype=np.float32))
    await socket.send_json(segments_message(stream, segments))


async def stream_handler(request: web.Request) -> web.WebSocketResponse:
    socket = web.WebSocketResponse(max_msg_size=0)
    await socket.prepare(request)
    if request.app["lock"].locked():
        await socket.send_json({"type": "busy"})
        await socket.close()
        return socket
    async with request.app["lock"]:
        stream = request.app["stream"]
        stream.reset(start_padding(stream))
        await socket.send_json(ready_message(stream))
        async for message in socket:
            if message.type == WSMsgType.TEXT:
                await handle_control(stream, socket, message.data)
            elif message.type == WSMsgType.BINARY:
                await handle_audio(stream, socket, message.data)
    return socket


async def index_handler(request: web.Request) -> web.FileResponse:
    return web.FileResponse(STATIC / "index.html")


def make_app(stream: LiveStream) -> web.Application:
    app = web.Application()
    app["stream"] = stream
    app["lock"] = asyncio.Lock()
    app.router.add_get("/", index_handler)
    app.router.add_get("/stream", stream_handler)
    app.router.add_static("/static", STATIC)
    return app


def main() -> None:
    args = parse_args()
    seed_everything()
    stream = LiveStream(build_pipeline(args.device, LATENCY), padding=0.0)
    print(f"open http://{args.host}:{args.port} in the browser")
    web.run_app(make_app(stream), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
