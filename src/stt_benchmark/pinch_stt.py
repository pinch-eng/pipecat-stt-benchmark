"""PinchSTTService — Pipecat STTService for Pinch original transcription.

Pinch is a real-time speech translation service using LiveKit. This module
wraps it as a Pipecat STTService so the benchmark observers (which filter on
isinstance(source, STTService)) can capture transcriptions and TTFB metrics.

We only use the "original_transcript" events (source-language transcription),
ignoring any translated output.

Audio flow::

    InputAudioRawFrame
        -> resample to 48 kHz
            -> push into Pinch LiveKit room
                -> receive original transcript via data channel
                    -> TranscriptionFrame (downstream)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import Any, AsyncGenerator, Optional

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601

try:
    from livekit import rtc as lk_rtc
except ImportError:  # pragma: no cover
    lk_rtc = None  # type: ignore[assignment]

_PINCH_SAMPLE_RATE = 48_000
_PINCH_CHANNELS = 1
_RETRY_DELAYS = (1.0, 2.0, 4.0)


def _resample_pcm(data: bytes, in_rate: int, out_rate: int) -> bytes:
    """Resample 16-bit LE mono PCM. Tries soxr > audioop > linear interpolation."""
    if in_rate == out_rate:
        return data

    try:
        import numpy as np
        import soxr

        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        resampled = soxr.resample(samples, in_rate, out_rate)
        return np.clip(resampled, -32768, 32767).astype(np.int16).tobytes()
    except ImportError:
        pass

    try:
        import audioop  # type: ignore[import]

        converted, _ = audioop.ratecv(data, 2, _PINCH_CHANNELS, in_rate, out_rate, None)
        return converted
    except (ImportError, Exception):
        pass

    import struct

    n_in = len(data) // 2
    if n_in == 0:
        return data
    samples_in = struct.unpack(f"<{n_in}h", data)
    ratio = in_rate / out_rate
    n_out = max(1, int(n_in / ratio))
    samples_out: list[int] = []
    for i in range(n_out):
        src = i * ratio
        lo = int(src)
        hi = min(lo + 1, n_in - 1)
        frac = src - lo
        val = int(samples_in[lo] * (1 - frac) + samples_in[hi] * frac)
        samples_out.append(max(-32768, min(32767, val)))
    return struct.pack(f"<{n_out}h", *samples_out)


class PinchSTTService(STTService):
    """Pipecat STTService that uses Pinch's original transcription as STT output.

    Creates a Pinch translation session, connects via LiveKit, streams audio,
    and emits TranscriptionFrame for original (source-language) transcripts.

    Args:
        api_key: Pinch API key.
        language: BCP-47 source language code (e.g. "en-US").
        **kwargs: Forwarded to STTService.
    """

    def __init__(
        self,
        *,
        api_key: str,
        language: str = "en-US",
        **kwargs,
    ) -> None:
        # Pinch transcripts go through LiveKit + translation pipeline, so the
        # round-trip can exceed the default 2 s TTFB timeout.  Use a generous
        # value; the finalized=True flag on our TranscriptionFrame will trigger
        # immediate TTFB reporting anyway — the timeout is just a fallback.
        super().__init__(stt_ttfb_timeout=15.0, **kwargs)

        self._api_key = api_key
        self._source_language = language
        self._target_language = language
        self._voice_type = "male"

        self.set_model_name("pinch")

        self._pinch_room: Optional[Any] = None
        self._audio_source: Optional[Any] = None
        self._local_track: Optional[Any] = None
        self._receive_task: Optional[asyncio.Task] = None

    async def start(self, frame: StartFrame) -> None:
        """Create Pinch session and connect to LiveKit room."""
        await super().start(frame)

        try:
            session = await self._create_session()
            logger.info("Pinch session created — room: {room}", room=session.get("room_name"))
            await self._connect_with_retry(session["url"], session["token"])
            logger.info("Connected to Pinch LiveKit room.")
        except Exception as exc:
            await self.push_frame(ErrorFrame(str(exc)))
            raise

    async def stop(self, frame: EndFrame) -> None:
        """Gracefully disconnect from Pinch."""
        await super().stop(frame)
        await self._cleanup()

    async def cancel(self, frame: CancelFrame) -> None:
        """Immediately tear down the connection."""
        await super().cancel(frame)
        await self._cleanup()

    async def cleanup(self) -> None:
        """Clean up resources."""
        await super().cleanup()
        await self._cleanup()

    async def _cleanup(self) -> None:
        if self._receive_task is not None:
            with contextlib.suppress(Exception):
                await self.cancel_task(self._receive_task)
            self._receive_task = None

        if self._pinch_room is not None:
            with contextlib.suppress(Exception):
                await self._pinch_room.disconnect()
            self._pinch_room = None

        self._audio_source = None
        self._local_track = None

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Send audio chunk to Pinch LiveKit room.

        Transcriptions arrive via the data channel callback, not from this method.
        """
        if self._audio_source is None:
            return

        try:
            pcm = _resample_pcm(audio, self._sample_rate, _PINCH_SAMPLE_RATE)
            samples_per_channel = len(pcm) // 2
            audio_frame = lk_rtc.AudioFrame(
                data=pcm,
                sample_rate=_PINCH_SAMPLE_RATE,
                num_channels=_PINCH_CHANNELS,
                samples_per_channel=samples_per_channel,
            )
            await self._audio_source.capture_frame(audio_frame)
        except Exception as exc:
            logger.error("Error sending audio to Pinch: {exc}", exc=exc)

        # Transcriptions come via _on_pinch_data_received callback, not here
        return
        yield  # Make this an async generator

    async def _create_session(self) -> dict:
        """Create a Pinch translation session via the SDK."""
        from pinch import PinchClient, SessionParams
        from pinch.errors import (
            PinchAuthError,
            PinchError,
            PinchRateLimitError,
        )

        params = SessionParams(
            source_language=self._source_language,
            target_language=self._target_language,
            voice_type=self._voice_type,
        )
        try:
            client = PinchClient(api_key=self._api_key)
            session_info = await asyncio.to_thread(client.create_session, params)
        except (PinchAuthError, PinchRateLimitError, PinchError) as exc:
            raise RuntimeError(f"Pinch session creation failed: {exc}") from exc

        return {
            "url": session_info.url,
            "token": session_info.token,
            "room_name": session_info.room_name,
        }

    async def _connect_with_retry(self, url: str, token: str) -> None:
        """Connect to the Pinch LiveKit room with exponential back-off."""
        if lk_rtc is None:
            raise RuntimeError(
                "The 'livekit' package is not installed. Run: pip install 'livekit>=0.11.0'"
            )

        last_exc: Exception | None = None
        for attempt, delay in enumerate(_RETRY_DELAYS, start=1):
            try:
                room = lk_rtc.Room()
                room.on("data_received", self._on_pinch_data_received)

                await room.connect(url, token)

                audio_source = lk_rtc.AudioSource(
                    sample_rate=_PINCH_SAMPLE_RATE,
                    num_channels=_PINCH_CHANNELS,
                )
                local_track = lk_rtc.LocalAudioTrack.create_audio_track(
                    "microphone", audio_source
                )
                publish_opts = lk_rtc.TrackPublishOptions(
                    source=lk_rtc.TrackSource.SOURCE_MICROPHONE
                )
                await room.local_participant.publish_track(local_track, publish_opts)

                self._pinch_room = room
                self._audio_source = audio_source
                self._local_track = local_track
                return

            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Pinch LiveKit connect attempt {attempt}/{total} failed: {exc}. "
                    "Retrying in {delay}s...",
                    attempt=attempt,
                    total=len(_RETRY_DELAYS),
                    exc=exc,
                    delay=delay,
                )
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"Failed to connect to Pinch LiveKit room after {len(_RETRY_DELAYS)} attempts: "
            f"{last_exc}"
        ) from last_exc

    def _on_pinch_data_received(self, data_packet: Any) -> None:
        """Handle transcript data from LiveKit data channel.

        Only processes original_transcript events. Pushes TranscriptionFrame
        (finalized) for final transcripts and InterimTranscriptionFrame for
        partial results.
        """
        try:
            raw: bytes = (
                data_packet.data
                if isinstance(data_packet.data, (bytes, bytearray))
                else data_packet
            )
            payload = json.loads(raw)
        except Exception as exc:
            logger.warning("Could not parse Pinch data packet: {exc}", exc=exc)
            return

        event_type = payload.get("type", "")
        if event_type != "original_transcript":
            return

        text = payload.get("text", "")
        if not text:
            return

        is_final = bool(payload.get("is_final", False))

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("No running event loop; dropping transcript event.")
            return

        if is_final:
            frame: Frame = TranscriptionFrame(
                text=text,
                user_id="",
                timestamp=time_now_iso8601(),
            )
            frame.finalized = True
            loop.create_task(self.push_frame(frame))
        else:
            frame = InterimTranscriptionFrame(
                text=text,
                user_id="",
                timestamp=time_now_iso8601(),
            )
            loop.create_task(self.push_frame(frame))
