"""Local optical recognition of printed Gongche notation."""

from .api import Recognizer
from .notation import Lyric, read_lyrics

__version__ = "0.2.0"
__all__ = ["Lyric", "Recognizer", "__version__", "read_lyrics"]
