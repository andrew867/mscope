"""sounddevice capture and device enumeration.

PortAudio details stay in this module so the DSP engine does not import it.
"""

from __future__ import annotations

from mscope.capture.base import CaptureError
from mscope.capture.ring_buffer import RingBuffer

COMMON_RATES = (44100, 48000, 88200, 96000, 176400, 192000)


class SoundDeviceCapture:
    def __init__(
        self,
        device: str | int | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
        blocksize: int = 1024,
        latency: str | float | None = None,
    ) -> None:
        self.kind = "live"
        self._device = device
        self._requested_rate = sample_rate
        self._requested_channels = channels
        self._blocksize = blocksize
        self._latency = latency
        self._stream = None
        self.sample_rate = 0
        self.channels = 0
        self.description = ""
        self.device_index: int | None = None
        self.host_api = ""
        self._resolved: tuple | None = None

    def probe(self) -> None:
        if self._resolved is not None:
            return
        sd = _import_sounddevice()
        index, info, host = resolve_input(self._device)
        max_channels = int(info["max_input_channels"])
        channels = self._requested_channels or min(2, max_channels)
        if channels < 1 or channels > max_channels:
            raise CaptureError(
                f"Device {index} ({info['name']}) has {max_channels} input channel(s), not {channels}. "
                f"mscope live --device {index} --channels {max(1, max_channels)}"
            )
        rate = int(self._requested_rate or info["default_samplerate"])
        try:
            sd.check_input_settings(device=index, samplerate=rate, channels=channels)
        except Exception as exc:
            raise CaptureError(f"Device {index} rejected {rate} Hz / {channels} ch: {exc}") from exc
        self.sample_rate = rate
        self.channels = channels
        self.device_index = index
        self.host_api = host
        self.device_name = str(info["name"])
        self.description = f"{host} · {info['name']} · {rate} Hz · {channels} ch"
        self._resolved = (index, rate, channels)

    def start(self, ring: RingBuffer) -> None:
        sd = _import_sounddevice()
        self.probe()
        index, rate, channels = self._resolved
        def callback(indata, frames, time_info, status) -> None:
            del frames, time_info
            if status:
                ring.note_status()
            ring.write(indata)

        try:
            stream = sd.InputStream(
                device=index,
                samplerate=rate,
                channels=channels,
                dtype="float32",
                blocksize=self._blocksize,
                latency=self._latency,
                callback=callback,
            )
            stream.start()
        except Exception as exc:
            raise CaptureError(f"Could not open input {index} ({self.device_name}): {exc}") from exc
        self._stream = stream

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            abort = getattr(stream, "abort", None)
            if abort is not None:
                abort()
            else:
                stream.stop()
            stream.close()
        except Exception:
            return


def enumerate_devices() -> dict:
    try:
        sd = _import_sounddevice()
    except CaptureError as exc:
        return {
            "error": str(exc),
            "devices": [],
            "default_input": None,
            "default_output": None,
            "default_wasapi_loopback": None,
        }
    try:
        raw = sd.query_devices()
        host_apis = sd.query_hostapis()
        default_in, default_out = sd.default.device
    except Exception as exc:
        return {
            "error": str(exc),
            "devices": [],
            "default_input": None,
            "default_output": None,
            "default_wasapi_loopback": None,
        }
    loopback_indexes, default_loopback = _loopback_indexes()
    devices = []
    for index, info in enumerate(raw):
        host = host_apis[int(info["hostapi"])]["name"]
        name = str(info["name"])
        max_in = int(info["max_input_channels"])
        max_out = int(info["max_output_channels"])
        if index in loopback_indexes or "loopback" in name.lower():
            loopback: bool | None = True
        elif loopback_indexes:
            loopback = False
        else:
            loopback = None
        devices.append(
            {
                "host_api": host,
                "index": index,
                "name": name,
                "input_channels": max_in,
                "output_channels": max_out,
                "default_sample_rate": float(info["default_samplerate"]),
                "sample_rates": _supported_rates(sd, index, max_in, max_out),
                "loopback": loopback,
                "default_input": index == default_in,
                "default_output": index == default_out,
            }
        )
    return {
        "error": None,
        "devices": devices,
        "default_input": None if default_in is None or default_in < 0 else int(default_in),
        "default_output": None if default_out is None or default_out < 0 else int(default_out),
        "default_wasapi_loopback": default_loopback,
    }


def resolve_input(device: str | int | None) -> tuple[int, dict, str]:
    sd = _import_sounddevice()
    raw = list(sd.query_devices())
    host_apis = sd.query_hostapis()
    if device is None:
        index = int(sd.default.device[0])
        if index < 0:
            raise CaptureError("No default input device. mscope devices")
        info = raw[index]
        return index, info, host_apis[int(info["hostapi"])]["name"]
    if isinstance(device, int) or (isinstance(device, str) and device.lstrip("-").isdigit()):
        index = int(device)
        if index < 0 or index >= len(raw):
            raise CaptureError(f"Device index {index} is out of range. mscope devices")
        info = raw[index]
        if int(info["max_input_channels"]) < 1:
            raise CaptureError(f"Device {index} ({info['name']}) has no input channels. mscope devices")
        return index, info, host_apis[int(info["hostapi"])]["name"]
    needle = str(device).lower()
    matches = [
        index
        for index, info in enumerate(raw)
        if needle in str(info["name"]).lower() and int(info["max_input_channels"]) > 0
    ]
    if not matches:
        raise CaptureError(f"No input device matches '{device}'. mscope devices")
    if len(matches) > 1:
        rendered = ", ".join(f"{index}:{raw[index]['name']}" for index in matches)
        raise CaptureError(f"Device '{device}' matches more than one input: {rendered}")
    index = matches[0]
    info = raw[index]
    return index, info, host_apis[int(info["hostapi"])]["name"]


def _supported_rates(sd, index: int, max_in: int, max_out: int) -> list[int]:
    supported = []
    for rate in COMMON_RATES:
        try:
            if max_in > 0:
                sd.check_input_settings(device=index, samplerate=rate, channels=min(2, max_in))
            elif max_out > 0:
                sd.check_output_settings(device=index, samplerate=rate, channels=min(2, max_out))
            else:
                continue
        except Exception:
            continue
        supported.append(rate)
    return supported


def _loopback_indexes() -> tuple[set[int], int | None]:
    try:
        import pyaudiowpatch as pyaudio
    except Exception:
        return set(), None
    indexes: set[int] = set()
    default = None
    try:
        audio = pyaudio.PyAudio()
    except Exception:
        return set(), None
    try:
        wasapi = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
        speakers = audio.get_device_info_by_index(wasapi["defaultOutputDevice"])
        for info in audio.get_loopback_device_info_generator():
            indexes.add(int(info["index"]))
            if speakers["name"] in info["name"]:
                default = int(info["index"])
    except Exception:
        return indexes, default
    finally:
        audio.terminate()
    return indexes, default


def _import_sounddevice():
    try:
        import sounddevice as sd
    except Exception as exc:
        raise CaptureError(
            "sounddevice is not available. Install mscope and PortAudio, then retry `mscope devices`."
        ) from exc
    return sd
