"""Audio decoders. Analysis never normalizes the source."""

from mscope.decode.ffmpeg_backend import open_audio

__all__ = ["open_audio"]
