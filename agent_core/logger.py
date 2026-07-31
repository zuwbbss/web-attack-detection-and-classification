"""结构化日志工具"""
import logging
import sys


class _Logger:
    def __init__(self, name: str):
        self._log = logging.getLogger(name)

    def _fmt(self, event: str, **kw) -> str:
        if kw:
            return event + " | " + " ".join(f"{k}={v!r}" for k, v in kw.items())
        return event

    def info(self, event: str, **kw):
        self._log.info(self._fmt(event, **kw))

    def warning(self, event: str, **kw):
        self._log.warning(self._fmt(event, **kw))

    def error(self, event: str, **kw):
        exc_info = kw.pop("exc_info", False)
        self._log.error(self._fmt(event, **kw), exc_info=exc_info)


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
        force=True,
    )
    for lib in ("httpx", "httpcore", "sqlalchemy"):
        logging.getLogger(lib).setLevel(logging.WARNING)


def get_logger(name: str) -> _Logger:
    return _Logger(name)
