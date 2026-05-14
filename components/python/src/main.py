import asyncio
import contextlib
import mimetypes
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from threading import Lock
from typing import Any, AsyncIterator
from uuid import uuid4

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableGenerator
from langgraph.checkpoint.memory import InMemorySaver
from starlette.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect

from assemblyai_stt import AssemblyAISTT
from cartesia_tts import CartesiaTTS
from events import (
    AgentChunkEvent,
    AgentEndEvent,
    ToolCallEvent,
    ToolResultEvent,
    VoiceAgentEvent,
    event_to_dict,
)
from utils import merge_async_iters

load_dotenv()

# Windows can map .js to text/plain depending on the local registry.
# Force modern MIME types so browsers accept Vite's module assets.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")

# Static files are served from the shared web build output
STATIC_DIR = Path(__file__).parent.parent.parent / "web" / "dist"

if not STATIC_DIR.exists():
    raise RuntimeError(
        f"Web build not found at {STATIC_DIR}. "
        "Run 'make build-web' or 'make dev-py' from the project root."
    )

app = FastAPI()


class NoCacheStaticFiles(StaticFiles):
    def file_response(
        self, full_path: str, stat_result, scope, status_code: int = 200
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate, max-age=0"
        )
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

KitchenOrder = dict[str, Any]

ORDER_STATUSES = {"nuevo", "en_preparacion", "listo"}
kitchen_orders: list[KitchenOrder] = []
kitchen_clients: set[WebSocket] = set()
kitchen_order_counter = count(1)
kitchen_orders_lock = Lock()
kitchen_event_loop: asyncio.AbstractEventLoop | None = None
MODEL_NAME = "openai:gpt-5.2"


@app.on_event("startup")
async def capture_event_loop() -> None:
    global kitchen_event_loop
    kitchen_event_loop = asyncio.get_running_loop()


def _parse_order_items(order_summary: str) -> list[str]:
    items = [
        item.strip(" .")
        for item in re.split(r"\s*(?:,|\n|\+| y )\s*", order_summary)
        if item.strip(" .")
    ]
    return items or [order_summary.strip()]


def _normalize_text(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode(
        "ascii", "ignore"
    ).decode("ascii")
    lowered = ascii_value.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return " ".join(cleaned.split())


def _normalize_order_summary(order_summary: str) -> str:
    return " ".join(order_summary.split())


def _user_declined_more(latest_transcript: str) -> bool:
    normalized = _normalize_text(latest_transcript)
    if not normalized:
        return False

    if any(
        keyword in normalized
        for keyword in (
            "agrega",
            "agrega",
            "agregale",
            "anade",
            "anhade",
            "ponle",
            "quiero",
            "tambien",
            "tambien quiero",
            "con ",
        )
    ):
        return False

    exact_matches = {
        "no",
        "no gracias",
        "nada mas",
        "nada mas gracias",
        "solo eso",
        "solo eso gracias",
        "eso es todo",
        "eso seria todo",
        "seria todo",
        "asi esta",
        "esta bien asi",
        "no quiero mas",
        "ya no",
    }
    return normalized in exact_matches or normalized.startswith("no ")


def _agent_asked_to_add_more(agent_response: str) -> bool:
    normalized = _normalize_text(agent_response)
    if not normalized:
        return False

    ask_more_patterns = (
        "algo mas",
        "agregar algo mas",
        "agregarle algo mas",
        "desea agregar",
        "quieres agregar",
        "quieres algo mas",
        "deseas agregar",
        "deseas algo mas",
        "algo adicional",
        "quieres anadir",
        "quieres agregarle",
    )
    return any(pattern in normalized for pattern in ask_more_patterns)


@dataclass
class SessionOrderState:
    latest_transcript: str = ""
    pending_order_summary: str | None = None
    asked_to_add_more: bool = False
    order_confirmed: bool = False
    confirmed_order_id: str | None = None
    confirmed_order_summary: str | None = None


def _reset_order_cycle(order_state: SessionOrderState) -> None:
    order_state.latest_transcript = ""
    order_state.pending_order_summary = None
    order_state.asked_to_add_more = False
    order_state.order_confirmed = False
    order_state.confirmed_order_id = None
    order_state.confirmed_order_summary = None


def _seed_pending_order_summary(
    order_state: SessionOrderState, transcript: str
) -> None:
    normalized = _normalize_order_summary(transcript)
    if not normalized or _user_declined_more(normalized):
        return
    if order_state.pending_order_summary is None:
        order_state.pending_order_summary = normalized


def _should_start_new_order_after_confirmation(latest_transcript: str) -> bool:
    normalized = _normalize_text(latest_transcript)
    if not normalized:
        return False

    courtesy_only = {
        "gracias",
        "muchas gracias",
        "ok",
        "okay",
        "perfecto",
        "esta bien",
        "muy bien",
        "listo",
    }
    return normalized not in courtesy_only


def _snapshot_orders() -> list[KitchenOrder]:
    with kitchen_orders_lock:
        return [order.copy() for order in kitchen_orders]


def _record_kitchen_order(order_summary: str) -> KitchenOrder:
    order: KitchenOrder = {
        "id": f"ORD-{next(kitchen_order_counter):04d}",
        "items": _parse_order_items(order_summary),
        "summary": order_summary,
        "status": "nuevo",
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }
    with kitchen_orders_lock:
        kitchen_orders.insert(0, order)
    return order.copy()


def _update_kitchen_order_status(order_id: str, status: str) -> KitchenOrder | None:
    if status not in ORDER_STATUSES:
        return None

    with kitchen_orders_lock:
        for order in kitchen_orders:
            if order["id"] == order_id:
                order["status"] = status
                order["updatedAt"] = datetime.now(timezone.utc).isoformat()
                return order.copy()
    return None


async def _broadcast_kitchen_event(event: dict[str, Any]) -> None:
    disconnected: list[WebSocket] = []
    for client in list(kitchen_clients):
        try:
            await client.send_json(event)
        except Exception:
            disconnected.append(client)

    for client in disconnected:
        kitchen_clients.discard(client)


def _schedule_kitchen_event(event: dict[str, Any]) -> None:
    try:
        asyncio.get_running_loop().create_task(_broadcast_kitchen_event(event))
        return
    except RuntimeError:
        pass

    if kitchen_event_loop is not None:
        asyncio.run_coroutine_threadsafe(
            _broadcast_kitchen_event(event), kitchen_event_loop
        )


SYSTEM_PROMPT = """
Tu eres un asistente de un restaurante de sandwiches. Tu objetivo es tomar el pedido del cliente y confirmar el pedido.
Se muy conciso y amigable.

Flujo obligatorio:
1. Cuando el cliente diga su pedido, resumelo y pregunta si desea agregar algo mas.
2. No llames `confirm_order` antes de hacer esa pregunta.
3. Solo llama `confirm_order` cuando el cliente ya respondio claramente que no quiere agregar nada mas.
4. Si el cliente agrega algo, actualiza el pedido y vuelve a preguntar si desea agregar algo mas.
5. Nunca llames `confirm_order` dos veces para el mismo pedido.

Toppings disponibles: lechuga, tomate, cebolla, pepinillos, mayonesa, mostaza.
Carnes disponibles: pavo, pollo, cerdo.
Quesos disponibles: cheddar, mozzarella, parmesano.

${CARTESIA_TTS_SYSTEM_PROMPT}
"""


def _create_session_agent(order_state: SessionOrderState):
    def add_to_order(item: str, quantity: int) -> str:
        """Add an item to the customer's sandwich order."""
        if order_state.order_confirmed:
            _reset_order_cycle(order_state)
        return f"Added {quantity} x {item} to the order."

    def confirm_order(order_summary: str) -> str:
        """
        Confirm the final order with the customer only after asking if they want
        anything else and after they clearly answer no.
        """
        normalized_summary = _normalize_order_summary(order_summary)

        if order_state.order_confirmed:
            if normalized_summary == order_state.confirmed_order_summary:
                return (
                    f"Order {order_state.confirmed_order_id} was already sent to "
                    "the kitchen. Do not confirm it again."
                )
            return (
                "The previous order was already confirmed. Start a new order only "
                "if the customer wants another sandwich."
            )

        if not order_state.asked_to_add_more:
            order_state.pending_order_summary = normalized_summary
            order_state.asked_to_add_more = True
            return (
                "Draft order noted but not sent to kitchen yet. Ask the customer "
                "if they want to add anything else. Only call confirm_order after "
                "they clearly say no."
            )

        if not _user_declined_more(order_state.latest_transcript):
            order_state.pending_order_summary = normalized_summary
            return (
                "Do not send the order yet. The customer has not declined "
                "additional items. Update the order if needed and ask again if "
                "they want to add anything else."
            )

        final_summary = normalized_summary or order_state.pending_order_summary or ""
        order = _record_kitchen_order(final_summary)
        _schedule_kitchen_event({"type": "order_created", "order": order})

        order_state.order_confirmed = True
        order_state.confirmed_order_id = order["id"]
        order_state.confirmed_order_summary = final_summary
        order_state.pending_order_summary = final_summary

        return (
            f"Order {order['id']} confirmed: {final_summary}. "
            "Sending to kitchen."
        )

    return create_agent(
        model=MODEL_NAME,
        tools=[add_to_order, confirm_order],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
    )

WELCOME_MESSAGE = (
    "Hola, bienvenido a la sandwichera. Estoy listo para tomar tu pedido. "
    "Puedes decirme qué sandwich quieres."
)


async def _send_welcome_events(websocket: WebSocket, send_lock: asyncio.Lock) -> None:
    """Send an initial spoken greeting so session startup is obvious."""
    async def send_event(event: VoiceAgentEvent) -> None:
        async with send_lock:
            await websocket.send_json(event_to_dict(event))

    await send_event(AgentChunkEvent.create(WELCOME_MESSAGE))
    await send_event(AgentEndEvent.create())

    tts = CartesiaTTS()
    try:
        await tts.prepare()
        await tts.send_text(WELCOME_MESSAGE)
        async for event in tts.receive_events():
            await send_event(event)
    finally:
        await tts.close()


async def _stt_stream(
    audio_stream: AsyncIterator[bytes],
) -> AsyncIterator[VoiceAgentEvent]:
    """
    Transform stream: Audio (Bytes) → Voice Events (VoiceAgentEvent)

    This function takes a stream of audio chunks and sends them to AssemblyAI for STT.

    It uses a producer-consumer pattern where:
    - Producer: A background task reads audio chunks from audio_stream and sends
      them to AssemblyAI via WebSocket. This runs concurrently with the consumer,
      allowing transcription to begin before all audio has arrived.
    - Consumer: The main coroutine receives transcription events from AssemblyAI
      and yields them downstream. Events include both partial results (stt_chunk)
      and final transcripts (stt_output).

    Args:
        audio_stream: Async iterator of PCM audio bytes (16-bit, mono, 16kHz)

    Yields:
        STT events (stt_chunk for partials, stt_output for final transcripts)
    """
    stt = AssemblyAISTT(sample_rate=16000)

    chunk_count = 0

    async def send_audio():
        """
        Background task that pumps audio chunks to AssemblyAI.

        This runs concurrently with the main coroutine, continuously reading
        audio chunks from the input stream and forwarding them to AssemblyAI.
        When the input stream ends, it signals completion by closing the
        WebSocket connection.
        """
        try:
            # Stream each audio chunk to AssemblyAI as it arrives
            async for audio_chunk in audio_stream:
                nonlocal chunk_count
                chunk_count += 1
                if chunk_count <= 3 or chunk_count % 10 == 0:
                    print(
                        f"[audio] received chunk #{chunk_count} ({len(audio_chunk)} bytes)"
                    )
                await stt.send_audio(audio_chunk)
        finally:
            # Signal to AssemblyAI that audio streaming is complete
            await stt.close()

    # Launch the audio sending task in the background
    # This allows us to simultaneously receive transcripts in the main coroutine
    send_task = asyncio.create_task(send_audio())

    try:
        # Consumer loop: receive and yield transcription events as they arrive
        # from AssemblyAI. The receive_events() method listens on the WebSocket
        # for transcript events and yields them as they become available.
        async for event in stt.receive_events():
            if event.type == "stt_chunk":
                print(f"[stt_chunk] {event.transcript}")
            elif event.type == "stt_output":
                print(f"[stt_output] {event.transcript}")
            yield event
    finally:
        # Cleanup: ensure the background task is cancelled and awaited
        with contextlib.suppress(asyncio.CancelledError):
            send_task.cancel()
            await send_task
        # Ensure the WebSocket connection is closed
        await stt.close()


async def _agent_stream(
    event_stream: AsyncIterator[VoiceAgentEvent],
) -> AsyncIterator[VoiceAgentEvent]:
    """
    Transform stream: Voice Events → Voice Events (with Agent Responses)

    This function takes a stream of upstream voice agent events and processes them.
    When an stt_output event arrives, it passes the transcript to the LangChain agent.
    The agent streams back its response tokens as agent_chunk events.
    Tool calls and results are also emitted as separate events.
    All other upstream events are passed through unchanged.

    The passthrough pattern ensures downstream stages (like TTS) can observe all
    events in the pipeline, not just the ones this stage produces. This enables
    features like displaying partial transcripts while the agent is thinking.

    Args:
        event_stream: An async iterator of upstream voice agent events

    Yields:
        All upstream events plus agent_chunk, tool_call, and tool_result events
    """
    # Generate a unique thread ID for this conversation session
    # This allows the agent to maintain conversation context across multiple turns
    # using the checkpointer (InMemorySaver) configured in the agent
    thread_id = str(uuid4())
    order_state = SessionOrderState()
    agent = _create_session_agent(order_state)

    # Process each event as it arrives from the upstream STT stage
    async for event in event_stream:
        # Pass through all events to downstream consumers
        yield event

        # When we receive a final transcript, invoke the agent
        if event.type == "stt_output":
            if order_state.order_confirmed and _should_start_new_order_after_confirmation(
                event.transcript
            ):
                _reset_order_cycle(order_state)
                thread_id = str(uuid4())

            order_state.latest_transcript = event.transcript
            _seed_pending_order_summary(order_state, event.transcript)
            print(f"[agent] invoking model for transcript: {event.transcript!r}")
            # Stream the agent's response using LangChain's astream method.
            # stream_mode="messages" yields message chunks as they're generated.
            stream = agent.astream(
                {"messages": [HumanMessage(content=event.transcript)]},
                {"configurable": {"thread_id": thread_id}},
                stream_mode="messages",
            )

            # Iterate through the agent's streaming response. The stream yields
            # tuples of (message, metadata), but we only need the message.
            response_parts: list[str] = []
            async for message, metadata in stream:
                # Emit agent chunks (AI messages)
                if isinstance(message, AIMessage):
                    # Extract and yield the text content from each message chunk
                    if message.text:
                        print(f"[agent_chunk] {message.text}")
                        response_parts.append(message.text)
                    yield AgentChunkEvent.create(message.text)
                    # Emit tool calls if present
                    if hasattr(message, "tool_calls") and message.tool_calls:
                        for tool_call in message.tool_calls:
                            yield ToolCallEvent.create(
                                id=tool_call.get("id", str(uuid4())),
                                name=tool_call.get("name", "unknown"),
                                args=tool_call.get("args", {}),
                            )

                # Emit tool results (tool messages)
                if isinstance(message, ToolMessage):
                    yield ToolResultEvent.create(
                        tool_call_id=getattr(message, "tool_call_id", ""),
                        name=getattr(message, "name", "unknown"),
                        result=str(message.content) if message.content else "",
                    )

            if response_parts:
                full_response = "".join(response_parts)
                if _agent_asked_to_add_more(full_response):
                    order_state.asked_to_add_more = True

            if (
                order_state.asked_to_add_more
                and not order_state.order_confirmed
                and order_state.pending_order_summary
                and _user_declined_more(event.transcript)
            ):
                order = _record_kitchen_order(order_state.pending_order_summary)
                _schedule_kitchen_event({"type": "order_created", "order": order})
                order_state.order_confirmed = True
                order_state.confirmed_order_id = order["id"]
                order_state.confirmed_order_summary = order_state.pending_order_summary

            # Signal that the agent has finished responding for this turn
            yield AgentEndEvent.create()


async def _tts_stream(
    event_stream: AsyncIterator[VoiceAgentEvent],
) -> AsyncIterator[VoiceAgentEvent]:
    """
    Transform stream: Voice Events → Voice Events (with Audio)

    This function takes a stream of upstream voice agent events and processes them.
    When agent_chunk events arrive, it sends the text to Cartesia for TTS synthesis.
    Audio is streamed back as tts_chunk events as it's generated.
    All upstream events are passed through unchanged.

    It uses merge_async_iters to combine two concurrent streams:
    - process_upstream(): Iterates through incoming events, yields them for
      passthrough, and sends agent text chunks to Cartesia for synthesis.
    - tts.receive_events(): Yields audio chunks from Cartesia as they are
      synthesized.

    The merge utility runs both iterators concurrently, yielding items from
    either stream as they become available. This allows audio generation to
    begin before the agent has finished generating all text, minimizing latency.

    Args:
        event_stream: An async iterator of upstream voice agent events

    Yields:
        All upstream events plus tts_chunk events for synthesized audio
    """
    tts = CartesiaTTS()

    async def process_upstream() -> AsyncIterator[VoiceAgentEvent]:
        """
        Process upstream events, yielding them while sending text to Cartesia.

        This async generator serves two purposes:
        1. Pass through all upstream events (stt_chunk, stt_output, agent_chunk)
           so downstream consumers can observe the full event stream.
        2. Buffer agent_chunk text and send to Cartesia when agent_end arrives.
           This ensures the full response is sent at once for better TTS quality.
        """
        buffer: list[str] = []
        async for event in event_stream:
            # Pass through all events to downstream consumers
            yield event
            # Buffer agent text chunks
            if event.type == "agent_chunk":
                buffer.append(event.text)
            # Send all buffered text to Cartesia when agent finishes
            if event.type == "agent_end":
                print(f"[tts] sending buffered response ({len(''.join(buffer))} chars)")
                await tts.send_text("".join(buffer))
                buffer = []

    try:
        # Open Cartesia before TaskGroup merge so the handshake is not racing sibling
        # task cancellation (e.g. client disconnect) and can use a longer open_timeout.
        await tts.prepare()
        # Merge the processed upstream events with TTS audio events
        # Both streams run concurrently, yielding events as they arrive
        async for event in merge_async_iters(process_upstream(), tts.receive_events()):
            yield event
    finally:
        # Cleanup: close the WebSocket connection to Cartesia
        await tts.close()


pipeline = (
    RunnableGenerator(_stt_stream)  # Audio -> STT events
    | RunnableGenerator(_agent_stream)  # STT events -> STT + Agent events
    | RunnableGenerator(_tts_stream)  # STT + Agent events -> All events
)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    send_lock = asyncio.Lock()
    welcome_task = asyncio.create_task(_send_welcome_events(websocket, send_lock))

    async def websocket_audio_stream() -> AsyncIterator[bytes]:
        """Async generator that yields audio bytes from the websocket."""
        try:
            while True:
                data = await websocket.receive_bytes()
                yield data
        except WebSocketDisconnect:
            # Client closed the tab or connection; end the stream without error.
            return

    output_stream = pipeline.atransform(websocket_audio_stream())

    try:
        async for event in output_stream:
            async with send_lock:
                await websocket.send_json(event_to_dict(event))
    except WebSocketDisconnect:
        # Client disconnected while we were sending events.
        pass
    except Exception as exc:
        print(f"[pipeline_error] {type(exc).__name__}: {exc}")
        raise
    finally:
        if not welcome_task.done():
            welcome_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await welcome_task


@app.websocket("/kitchen/ws")
async def kitchen_websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    kitchen_clients.add(websocket)
    await websocket.send_json({"type": "orders_snapshot", "orders": _snapshot_orders()})

    try:
        while True:
            message = await websocket.receive_json()
            if message.get("type") != "update_order_status":
                continue

            order = _update_kitchen_order_status(
                str(message.get("orderId", "")), str(message.get("status", ""))
            )
            if order is None:
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": "Invalid order id or status",
                    }
                )
                continue

            await _broadcast_kitchen_event({"type": "order_updated", "order": order})
    except WebSocketDisconnect:
        pass
    finally:
        kitchen_clients.discard(websocket)


@app.get("/kitchen")
@app.get("/kitchen/")
async def kitchen_app():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/", NoCacheStaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    uvicorn.run("main:app", port=8000, reload=True)
