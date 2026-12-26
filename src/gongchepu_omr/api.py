"""Public inference methods always return one v0.4 Gongche document."""

from pathlib import Path

from .notation import document


class Recognizer:
    """Reuse one reader per worker. Supply lyrics keyed by (page, column, row)."""

    def __init__(self):
        from .spatial.run import Reader

        self._reader = Reader()

    def _page(self, image, page):
        from .layout import on_page
        from .source import normalize

        if not isinstance(page, int) or page < 1:
            raise ValueError("页码应为从 1 开始的整数")
        with on_page(page, normalize(image)):
            return self._reader.page(page)

    def recognize(self, image, page: int = 1, *, lyrics, cells=()) -> dict:
        """Read a grayscale or BGR uint8 array. Page parity determines the inner margin."""
        return document([self._page(image, page)], lyrics, cells=cells)

    def read(self, path: str | Path, page: int = 1, *, lyrics, cells=()) -> dict:
        """Read one PDF page or image."""
        return self.pages(path, [page], lyrics=lyrics, cells=cells)

    def pages(self, path: str | Path, numbers, *, lyrics, cells=()) -> dict:
        """Read one source in page order without inserting layout breaks."""
        from .source import images

        if not isinstance(numbers, range):
            numbers = sorted(set(numbers))
        pages = (self._page(image, n) for n, image in images(Path(path), numbers))
        return document(pages, lyrics, cells=cells)
