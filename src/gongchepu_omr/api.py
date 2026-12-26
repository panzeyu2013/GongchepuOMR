"""Public inference methods always return one v0.4 Gongche document."""

from pathlib import Path

from .notation import document


class Recognizer:
    """Reuse one reader per worker. By default, read lyrics from the same scan."""

    def __init__(self):
        from .spatial.run import Reader

        self._reader = Reader()
        self._text = None

    def _page(self, image, page):
        from .layout import on_page

        if not isinstance(page, int) or page < 1:
            raise ValueError("页码应为从 1 开始的整数")
        with on_page(page, image):
            return self._reader.page(page)

    def _document(self, scans, lyrics, cells):
        from .source import normalize

        def pages():
            for number, image in scans:
                im = normalize(image)
                yield im, self._page(im, number)

        if lyrics is not None:
            return document((rows for _, rows in pages()), lyrics, cells=cells)
        from .ocr import TextReader, automatic

        if self._text is None:
            self._text = TextReader()
        return automatic(pages(), self._text, cells)

    def recognize(self, image, page: int = 1, *, lyrics=None, cells=()) -> dict:
        """Read a grayscale or BGR uint8 array. Page parity determines the inner margin."""
        return self._document([(page, image)], lyrics, cells)

    def read(self, path: str | Path, page: int = 1, *, lyrics=None, cells=()) -> dict:
        """Read one PDF page or image."""
        return self.pages(path, [page], lyrics=lyrics, cells=cells)

    def pages(self, path: str | Path, numbers=None, *, lyrics=None, cells=()) -> dict:
        """Read one source in page order without inserting layout breaks."""
        from .source import images

        if numbers is not None and not isinstance(numbers, range):
            numbers = sorted(set(numbers))
        return self._document(images(Path(path), numbers), lyrics, cells)
