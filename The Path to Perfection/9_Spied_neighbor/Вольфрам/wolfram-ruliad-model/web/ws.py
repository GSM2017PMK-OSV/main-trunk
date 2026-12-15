"""WebSocket: live-обновление rule 110."""

from __future__ import annotations
import asyncio
import json
import random

from fastapi import WebSocket, WebSocketDisconnect

from ruliad.irreducibility import rule110_step


class Rule110Session:
    def __init__(self, width: int = 80):
        self.width = width
        state = [0] * width
        state[width // 2] = 1
        self.state = state

    def step(self) -> list[int]:
        self.state = rule110_step(self.state)
        return self.state


async def rule110_ws(websocket: WebSocket):
    await websocket.accept()
    try:
        params = await websocket.receive_json()
        width = int(params.get("width", 80))
        delay = float(params.get("delay", 0.05))
    except Exception:
        width, delay = 80, 0.05

    session = Rule110Session(width)

    try:
        while True:
            await websocket.send_json({
                "type": "frame",
                "state": session.state,
            })
            session.step()
            await asyncio.sleep(delay)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
