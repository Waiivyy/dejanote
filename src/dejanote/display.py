"""Small text helpers shared by the command line and the interactive browser."""

from __future__ import annotations

import re
from pathlib import Path

# Characters a terminal acts on instead of showing: the C0 controls except tab
# and line feed, DEL, and the C1 controls, which some terminals obey as well.
# Then surrogates, which cannot be printed at all: Python puts them in place of
# the bytes of a file name that are not valid UTF-8.
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")


def short_path(path: Path) -> str:
    """A path as short as possible: relative to the current folder, else to the home folder."""
    if path.is_relative_to(Path.cwd()):
        return str(path.relative_to(Path.cwd()))
    if path.is_relative_to(Path.home()):
        return str(Path("~") / path.relative_to(Path.home()))
    return str(path)


def printable(text: str) -> str:
    """text with every terminal control character swapped for a visible stand-in.

    Notes and file names can hold escape sequences that, printed as they are,
    would make the terminal set its title, write to the clipboard or show a
    disguised link. C0 controls show as their Unicode control pictures (escape
    as ␛), DEL as ␡, and C1 controls and what is not valid UTF-8 as U+FFFD.
    Tabs and line breaks stay, and each character is swapped for exactly one, so
    positions in the text still line up.
    """
    return _CONTROL.sub(_stand_in, text)


def _stand_in(control: re.Match[str]) -> str:
    code = ord(control.group())
    if code < 0x20:
        return chr(0x2400 + code)
    return "\u2421" if code == 0x7F else "\ufffd"


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"
