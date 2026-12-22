"""Small text helpers shared by the command line and the interactive browser."""

from __future__ import annotations

import pytest

from dejanote.display import printable


@pytest.mark.parametrize(
    "raw, shown",
    [
        ("tabs\tand\nline breaks stay", "tabs\tand\nline breaks stay"),
        ("Müsli, café,\xa050 €", "Müsli, café,\xa050 €"),
        ("\x1b]52;c;aGk=\x07", "␛]52;c;aGk=␇"),  # OSC 52: write to the clipboard
        ("\x1b]0;pwned\x1b\\", "␛]0;pwned␛\\"),  # OSC 0: set the window title
        ("over\rwrite", "over␍write"),  # a carriage return could hide what came before it
        ("delete\x7f", "delete␡"),
        ("\x9b2J", "\ufffd2J"),  # the one-byte control sequence introducer: clear the screen
        ("\x00\x08\x0b\x0c\x1f\x80\x9f", "␀␈␋␌␟\ufffd\ufffd"),  # the ends of each range
        ("caf\udce9 \ud800\udfff.md", "caf\ufffd \ufffd\ufffd.md"),  # bytes of a file name that are not UTF-8
    ],
)
def test_terminal_control_characters_are_shown_instead_of_obeyed(raw, shown):
    assert printable(raw) == shown
