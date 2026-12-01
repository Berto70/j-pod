"""Text log of images whose processing failed, for re-running or inspection."""

from datetime import datetime, timezone
from pathlib import Path

from .providers.errors import ProviderQueryError


def _one_line(text) -> str:
    """Collapse whitespace so one failure stays on one tab-separated line."""
    return " ".join(str(text).split())


class ErrorsLog:
    """Tab-separated log of failed images.

    The file is created only when the first failure is recorded, and every
    entry is flushed to disk immediately, so the log survives a later crash
    or Ctrl-C. Lines starting with '#' are run metadata; the first
    non-comment line is the column header.
    """

    COLUMNS = ("utc_time", "file", "stage", "error_type", "message", "query")

    def __init__(self, path: Path, header_lines: list[str]):
        self.path = Path(path)
        self._header_lines = header_lines
        self.n_failures = 0

    def record(self, fits_file, exc: ProviderQueryError) -> None:
        if self.n_failures == 0:
            with open(self.path, "w", encoding="utf-8") as handle:
                for line in self._header_lines:
                    handle.write(f"# {_one_line(line)}\n")
                handle.write("\t".join(self.COLUMNS) + "\n")

        query = " ".join(f"{key}={value}" for key, value in exc.query.items())
        fields = (
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            str(Path(fits_file).resolve()),
            f"provider:{exc.provider}",
            type(exc.cause).__name__,
            _one_line(exc.cause),
            _one_line(query),
        )
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write("\t".join(fields) + "\n")
            handle.flush()
        self.n_failures += 1