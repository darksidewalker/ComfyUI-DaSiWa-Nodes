import sys


def _reconfigure(stream) -> None:
    """Best-effort: make one stream print non-ASCII safely on any code page."""
    if stream is None:
        return
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass


# Windows consoles default to cp1252/cp850; startup logs contain emoji. UTF-8
# with replacement keeps printing non-ASCII safe on any console code page.
# Reconfigure the streams print() actually uses, not just sys.__stdout__:
# ComfyUI's app/logger.py replaces sys.stdout with a LogInterceptor wrapper
# that inherits the original code page, so reconfiguring only the originals
# leaves print() on cp1252 and the emoji banner kills the whole node-pack
# import (measured on a de-DE Windows host, 0.5.74).
for _name in ("stdout", "stderr"):
    _reconfigure(getattr(sys, _name, None))
    _reconfigure(getattr(sys, "__" + _name + "__", None))

_DARK_YELLOW = "\033[38;5;136m"
_RESET = "\033[0m"


def _safe_print(line: str) -> None:
    """print() that survives a stream which cannot encode the line at all.

    The reconfigure above covers normal streams; a harness that swaps in its
    own non-reconfigurable stream (or a console that ignores the request)
    must still not take a node import down with it.
    """
    try:
        print(line)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        try:
            print(line.encode(enc, errors="replace").decode(enc, errors="replace"))
        except (UnicodeError, AttributeError, ValueError):
            pass


def log_dasiwa(component: str, message: str) -> None:
    _safe_print(f"{_DARK_YELLOW}[DaSiWa {component}]{_RESET} {message}")


def log_startup_summary(node_count: int) -> None:
    log_dasiwa(
        "Nodes",
        f"Loaded {node_count} extraordinarily overengineered nodes. 🐈",
    )
    log_dasiwa(
        "Nodes",
        "By using this you agree that cat ears improve everything, SlimeGirls deserve rights, "
        "Dragoniods need more screen time, darkness is the correct light source, and \"too many toggles\" "
        "is a phrase invented by cowards.",
    )
