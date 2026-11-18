"""Windows WASAPI loopback via PyAudioWPatch.

The DSP engine depends only on start/stop and the ring buffer, so a native
WASAPI backend can replace this module later.
"""

from __future__ import annotations

import sys

import numpy as np

from mscope.capture.base import CaptureError
from mscope.capture.ring_buffer import RingBuffer


class WasapiLoopbackCapture:
    def __init__(
        self,
        device: str | int | None = None,
        use_default: bool = False,
        sample_rate: int | None = None,
        blocksize: int = 1024,
        channels: int | None = None,
    ) -> None:
        self.kind = "loopback"
        self._device = device
        self._use_default = use_default or device is None
        self._sample_rate = sample_rate
        self._blocksize = blocksize
        self._channels = channels
        self._audio = None
        self._stream = None
        self.sample_rate = 0
        self.channels = 0
        self.description = ""
        self.device_index: int | None = None
        self.host_api = "Windows WASAPI"
        self.device_name = ""

    def probe(self) -> None:
        if self.sample_rate:
            return
        pyaudio = _import_backend()
        audio = pyaudio.PyAudio()
        try:
            info = _select_device(audio, pyaudio, self._device, self._use_default and self._device is None)
            self.channels = int(self._channels or info["maxInputChannels"])
            self.sample_rate = int(self._sample_rate or info["defaultSampleRate"])
            self.device_index = int(info["index"])
            self.device_name = str(info["name"])
            self.description = f"WASAPI LOOPBACK · {self.device_name} · {self.sample_rate} Hz · float32"
        finally:
            audio.terminate()

    def start(self, ring: RingBuffer) -> None:
        self.probe()
        pyaudio = _import_backend()
        audio = pyaudio.PyAudio()
        self._audio = audio
        try:
            info = _select_device(audio, pyaudio, self._device, self._use_default)
        except Exception:
            audio.terminate()
            self._audio = None
            raise
        channels = int(self._channels or info["maxInputChannels"])
        rate = int(self._sample_rate or info["defaultSampleRate"])
        self.device_index = int(info["index"])

        def callback(in_data, frame_count, time_info, status):
            del frame_count, time_info
            if status:
                ring.note_status()
            frames = np.frombuffer(in_data, dtype=np.float32)
            ring.write(frames.reshape(-1, channels).copy())
            return (None, pyaudio.paContinue)

        try:
            stream = audio.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=rate,
                frames_per_buffer=self._blocksize,
                input=True,
                input_device_index=self.device_index,
                stream_callback=callback,
            )
            stream.start_stream()
        except Exception as exc:
            audio.terminate()
            self._audio = None
            raise CaptureError(f"Could not open WASAPI loopback '{info['name']}': {exc}") from exc
        self._stream = stream
        self.sample_rate = rate
        self.channels = channels
        self.description = f"WASAPI LOOPBACK · {info['name']} · {rate} Hz · float32"

    def stop(self) -> None:
        stream = self._stream
        audio = self._audio
        self._stream = None
        self._audio = None
        if stream is not None:
            try:
                abort = getattr(stream, "abort_stream", None)
                if abort is not None:
                    abort()
                else:
                    stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if audio is not None:
            try:
                audio.terminate()
            except Exception:
                pass


def _import_backend():
    if sys.platform != "win32":
        raise CaptureError(
            "WASAPI loopback capture is only available on Windows. "
            "On this host, use `mscope live --device <index>`. List devices with `mscope devices`."
        )
    try:
        import pyaudiowpatch as pyaudio
    except Exception as exc:
        raise CaptureError(
            "PyAudioWPatch is not installed. From the repo in PowerShell: "
            ".\\.venv\\Scripts\\python.exe -m pip install -e ."
        ) from exc
    return pyaudio


def _select_device(audio, pyaudio, device: str | int | None, use_default: bool) -> dict:
    loopbacks = list(audio.get_loopback_device_info_generator())
    if not loopbacks:
        raise CaptureError("No WASAPI loopback devices were found. mscope devices")
    if use_default and device is None:
        wasapi = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
        speakers = audio.get_device_info_by_index(wasapi["defaultOutputDevice"])
        for info in loopbacks:
            if speakers["name"] in info["name"]:
                return info
        return loopbacks[0]
    if isinstance(device, int) or (isinstance(device, str) and str(device).lstrip("-").isdigit()):
        index = int(device)
        for info in loopbacks:
            if int(info["index"]) == index:
                return info
        raise CaptureError(f"Loopback device index {index} was not found. mscope devices")
    needle = str(device).lower()
    matches = [info for info in loopbacks if needle in str(info["name"]).lower()]
    if not matches:
        raise CaptureError(f"No WASAPI loopback device matches '{device}'. mscope devices")
    if len(matches) > 1:
        rendered = ", ".join(f"{int(info['index'])}:{info['name']}" for info in matches)
        raise CaptureError(f"Loopback name '{device}' matches more than one device: {rendered}")
    return matches[0]
