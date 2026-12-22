"""The interactive browser, driven headlessly: type to search, move with the arrow keys, open."""

from __future__ import annotations

import asyncio
import html
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
from rich.console import Console
from textual.widgets import OptionList, Static

from conftest import FakeEmbedder
from dejanote.indexer import index_folder
from dejanote.privacy import NetworkGuard
from dejanote.store import Store
from dejanote.tui import BrowseApp

EXAMPLES = Path(__file__).parent.parent / "examples" / "notes"

# With the fake embedder, similarity is word overlap, so these rank predictably.
NOTES = {
    "home/boiler.md": "# Boiler\n\n## Pressure\n\nboiler pressure gauge low, top up with the filling loop\n\n"
    "## Radiators\n\nbleed the radiators with the key in the drawer\n",
    "cooking/sourdough.md": "# Sourdough\n\nfeed the sourdough starter flour and water\n",
    "travel/japan.md": "# Japan\n\nput a suica card in the phone for trains in tokyo\n",
}


# Several sentences each, so there is a passage to pick out. With the fake embedder,
# "hurts to walk see a physio" ranks the shins note first and the knee note second.
SHINS = "# Shins\n\nRest for a week.\nIce the sore spot twice a day.\nIf it hurts to walk, see a physio.\n"
KNEE = "# Knee\n\nThe knee is fine.\nIt hurts only on stairs.\n"
HURTS = "hurts to walk see a physio"


def index_of(tmp_path, notes: dict[str, str]):
    folder = tmp_path / "notes"
    for name, text in notes.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    embedder = FakeEmbedder()
    with Store(tmp_path / "index.db", embedder.model_id, embedder.dimension) as store:
        index_folder(folder, store, embedder)
        return store.snapshot()


@pytest.fixture
def snapshot(tmp_path):
    return index_of(tmp_path, NOTES)


def browse(index, embedder=None, **options) -> BrowseApp:
    """The browser with a short search debounce and no wait before finding a highlight, unless asked."""
    options = {"debounce": 0.05, "highlight_delay": 0, **options}
    return BrowseApp(index, embedder or FakeEmbedder(), **options)


def run(app, script, size=(110, 30)):
    """Run the app headless, let script(pilot) drive it, and return what the app exited with."""

    async def main():
        async with app.run_test(size=size, notifications=True) as pilot:  # shown on screen, as in a terminal
            await script(pilot)
        return app.return_value

    return asyncio.run(main())


async def settle(pilot):
    """Wait for the debounce timer, then for every search and highlight it leads to, and the screen."""
    await pilot.pause(0.3)
    while pilot.app.workers:
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()


async def until(pilot, condition, timeout=5.0):
    for _ in range(int(timeout / 0.02)):
        if condition():
            return
        await pilot.pause(0.02)
    raise AssertionError("the app never got there")


def on_screen(app) -> str:
    return html.unescape(app.export_screenshot()).replace("\xa0", " ")


def preview_lines(app) -> list[list]:
    """The preview as rendered at its width on screen: a list of segments per line."""
    preview = app.query_one("#preview", Static)
    console = Console(width=preview.size.width, force_terminal=True, color_system="truecolor")
    return console.render_lines(preview.content, console.options, pad=False)


def preview_text(app) -> list[str]:
    return ["".join(segment.text for segment in line).rstrip() for line in preview_lines(app)]


def highlighted(app) -> str:
    """The text the preview marks with a background colour, wrapping undone."""
    marked = [s.text for line in preview_lines(app) for s in line if s.style and s.style.bgcolor]
    return " ".join("".join(marked).split())


class HeldBack(FakeEmbedder):
    """Holds back scoring the passages of any section that mentions `word`, until released."""

    def __init__(self, word: str):
        super().__init__()
        self.word = word
        self.release = threading.Event()

    def embed_documents(self, texts):
        if len(texts) > 1 and any(self.word in text for text in texts):
            self.release.wait(timeout=10)
        return super().embed_documents(texts)


def test_typing_lists_the_best_matching_note_first_and_previews_it(snapshot):
    app = browse(snapshot)

    async def script(pilot):
        await pilot.press(*"boiler pressure")
        await settle(pilot)
        assert Path(app.results[0].path).name == "boiler.md"
        # The entry's own text: what wraps where on screen depends on the machine's paths.
        entry = app.query_one(OptionList).get_option_at_index(0).prompt.plain
        assert "boiler.md:5" in entry  # the results list shows where the match is
        assert "filling loop" in on_screen(app)  # the preview shows the matching section

    run(app, script)


def test_the_arrow_keys_move_through_results_and_the_preview_follows(snapshot):
    app = browse(snapshot)

    async def script(pilot):
        await pilot.press(*"boiler pressure")
        await settle(pilot)
        await pilot.press("down")
        await pilot.pause()
        assert app.selected == app.results[1]
        assert app.results[1].chunk.text.split()[0] in on_screen(app)
        await pilot.press("up")
        await pilot.pause()
        assert app.selected == app.results[0]

    run(app, script)


def test_a_starting_query_is_searched_right_away(snapshot):
    app = browse(snapshot, query="sourdough starter")

    async def script(pilot):
        await settle(pilot)
        assert Path(app.results[0].path).name == "sourdough.md"

    run(app, script)


def test_enter_opens_the_note_in_the_editor_at_the_matching_line_and_keeps_browsing(snapshot):
    launched = []
    app = browse(snapshot, editor="vim", launch=launched.append)

    async def script(pilot):
        await pilot.press(*"sourdough starter")
        await settle(pilot)
        await pilot.press("enter")
        await pilot.pause()
        assert launched == [["vim", "+3", app.results[0].path]]
        assert app.is_running

    run(app, script)


@pytest.fixture
def handovers(monkeypatch):
    """What happens to the terminal: a headless browser has none to hand over, so this stands in for it."""
    handovers = []

    @contextmanager
    def hand_over_the_terminal(self):  # like Textual's own, it does not take the terminal back on an error
        handovers.append("handed over")
        yield
        handovers.append("taken back")

    monkeypatch.setattr(BrowseApp, "suspend", hand_over_the_terminal)
    return handovers


def test_an_editor_gets_the_terminal_and_browsing_continues_once_it_closes(tmp_path, snapshot, handovers):
    editor, opened = tmp_path / "editor", tmp_path / "opened"
    editor.write_text(f"#!/bin/sh\necho \"$@\" > '{opened}'\nexit 1\n")  # whatever it reports when it closes
    editor.chmod(0o755)
    app = browse(snapshot, editor=f"'{editor}'")

    async def script(pilot):
        await pilot.press(*"sourdough starter")
        await settle(pilot)
        await pilot.press("enter")
        await pilot.pause()
        assert opened.read_text() == f"+3 {app.results[0].path}\n"
        assert handovers == ["handed over", "taken back"]
        assert "Could not open" not in on_screen(app)
        assert app.is_running

    run(app, script)


def test_an_editor_that_cannot_start_is_reported_once_the_terminal_is_taken_back(snapshot, handovers):
    app = browse(snapshot, editor="dejanote-no-editor")

    async def script(pilot):
        await pilot.press(*"sourdough starter")
        await settle(pilot)
        await pilot.press("enter")
        await until(pilot, lambda: "No such file or directory" in on_screen(app))
        assert "Could not open dejanote-no-editor" in on_screen(app)
        assert handovers == ["handed over", "taken back"]
        assert app.is_running

    run(app, script)


def test_an_editor_setting_that_cannot_be_read_is_reported_and_browsing_continues(snapshot):
    launched = []
    app = browse(snapshot, editor='code --wait "unclosed', launch=launched.append)

    async def script(pilot):
        await pilot.press(*"sourdough starter")
        await settle(pilot)
        await pilot.press("enter")
        await until(pilot, lambda: "No closing quotation" in on_screen(app))
        assert launched == []
        assert app.is_running

    run(app, script)


def test_without_an_editor_enter_quits_with_the_location(snapshot, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    app = browse(snapshot, editor=None)

    async def script(pilot):
        await pilot.press(*"sourdough starter")
        await settle(pilot)
        await pilot.press("enter")

    location = run(app, script)
    assert location == f"{(tmp_path / 'notes/cooking/sourdough.md').resolve()}:3"  # a script cannot open ~/notes


def test_the_preview_highlights_the_passage_closest_to_the_query(tmp_path):
    app = browse(index_of(tmp_path, {"health/shins.md": SHINS}))

    async def script(pilot):
        await pilot.press(*HURTS)
        await settle(pilot)
        assert highlighted(app) == "If it hurts to walk, see a physio."

    run(app, script)


def test_the_preview_numbers_each_line_as_in_the_note(tmp_path):
    app = browse(index_of(tmp_path, {"health/shins.md": SHINS}))

    async def script(pilot):
        await pilot.press(*HURTS)
        await settle(pilot)
        shown = [line.strip() for line in preview_text(app)]
        assert shown[-3:] == [
            "3 Rest for a week.",
            "4 Ice the sore spot twice a day.",
            "5 If it hurts to walk, see a physio.",
        ]

    run(app, script)


def test_enter_opens_the_editor_at_the_highlighted_line(tmp_path):
    launched = []
    index = index_of(tmp_path, {"health/shins.md": SHINS})
    app = browse(index, editor="vim", launch=launched.append)

    async def script(pilot):
        await pilot.press(*HURTS)
        await settle(pilot)
        await pilot.press("enter")
        await pilot.pause()
        assert launched == [["vim", "+5", app.results[0].path]]

    run(app, script)


def test_without_an_editor_enter_quits_with_the_highlighted_line(tmp_path):
    app = browse(index_of(tmp_path, {"health/shins.md": SHINS}), editor=None)

    async def script(pilot):
        await pilot.press(*HURTS)
        await settle(pilot)
        await pilot.press("enter")

    assert run(app, script).endswith("health/shins.md:5")


def test_a_highlight_that_arrives_after_moving_on_is_not_shown(tmp_path):
    embedder = HeldBack("physio")  # the shins note's highlight is held back
    # A starting query instead of typing: on a slow machine every keystroke could start a search,
    # each holding back another highlight, until no thread is left for the knee note's.
    app = browse(index_of(tmp_path, {"shins.md": SHINS, "knee.md": KNEE}), embedder, query=HURTS)

    async def script(pilot):
        await until(pilot, lambda: len(app.results) == 2)
        assert Path(app.results[0].path).name == "shins.md"
        await pilot.press("down")
        await until(pilot, lambda: app.highlight is not None)  # the knee note's highlight
        embedder.release.set()  # the shins note's highlight arrives now, too late
        await settle(pilot)
        assert app.selected is app.results[1]
        assert highlighted(app) == "It hurts only on stairs."

    run(app, script)


def test_results_passed_over_quickly_are_not_highlighted(tmp_path):
    elbow = "# Elbow\n\nThe elbow is sore.\nIt hurts when lifting.\n"
    embedder = FakeEmbedder()
    index = index_of(tmp_path, {"shins.md": SHINS, "knee.md": KNEE, "elbow.md": elbow})
    app = browse(index, embedder, query=HURTS, highlight_delay=1.0)

    async def script(pilot):
        await until(pilot, lambda: len(app.results) == 3)
        await pilot.press("down", "down")  # well within the delay: the selection rests on the third
        await pilot.pause(1.3)
        await settle(pilot)
        scored = [batch for batch in embedder.batches if len(batch) > 1]  # passages, not queries
        assert len(scored) == 1
        assert scored[0][0] == app.results[2].chunk.text.split("\n")[0]
        assert highlighted(app) != ""

    run(app, script)


def test_a_highlight_further_down_a_long_section_is_scrolled_into_view(tmp_path):
    steps = "\n".join(f"- step {n} done" for n in range(1, 31))
    checklist = f"# Checklist\n\n{steps}\n- the boiler gauge reads low\n"  # one section, 33 lines
    app = browse(index_of(tmp_path, {"checklist.md": checklist}))

    async def script(pilot):
        await pilot.press(*"boiler gauge low")
        await settle(pilot)
        assert highlighted(app) == "- the boiler gauge reads low"
        assert "the boiler gauge reads low" in on_screen(app)

    run(app, script, size=(110, 20))


def test_escape_quits_without_choosing_anything(snapshot):
    app = browse(snapshot)

    async def script(pilot):
        await pilot.press(*"boiler")
        await settle(pilot)
        await pilot.press("escape")

    assert run(app, script) is None


def test_the_status_line_shows_the_index_size_and_the_network_receipt(snapshot):
    app = browse(snapshot, guard=NetworkGuard())

    async def script(pilot):
        await settle(pilot)
        screen = on_screen(app)
        assert "3 notes" in screen
        assert "no network connections attempted" in screen.lower()

    run(app, script)


def test_blocked_network_attempts_show_in_the_status_line(snapshot):
    guard = NetworkGuard()
    guard.attempts.append("DNS lookup of telemetry.example.com")
    app = browse(snapshot, guard=guard)

    async def script(pilot):
        await pilot.press(*"boiler")
        await settle(pilot)
        assert "1 network attempt blocked" in on_screen(app)

    run(app, script)


def test_control_characters_in_a_note_are_shown_instead_of_sent_to_the_terminal(tmp_path):
    title = "\x1b]0;pwned\x07"  # printed as it is, this would set the terminal's window title
    note = f"# Shins {title}\n\nRest for a week{title}.\nIf it hurts to walk, see a physio.\n"
    note += f"\n## Stairs {title}\n\nIt hurts to walk up.\n"
    app = browse(index_of(tmp_path, {f"shins{title}.md": note}))

    async def script(pilot):
        await pilot.press(*HURTS)
        await settle(pilot)
        entry = app.query_one(OptionList).get_option_at_index(0).prompt.plain
        preview = "\n".join(preview_text(app))
        assert "\x1b" not in entry + preview
        assert "shins␛]0;pwned␇.md:" in entry
        assert "Shins ␛]0;pwned␇" in preview
        assert "Rest for a week␛]0;pwned␇." in preview
        assert "Stairs ␛]0;pwned␇" in preview  # listed as another match in this note
        assert highlighted(app) == "If it hurts to walk, see a physio."  # still marks the right passage

    run(app, script)


def test_paths_are_shown_relative_to_the_notes_folder(snapshot, tmp_path):
    app = browse(snapshot)

    async def script(pilot):
        await pilot.press(*"boiler pressure")
        await settle(pilot)
        # The entry's own text, since wrapping on screen could hide a long prefix.
        entry = app.query_one(OptionList).get_option_at_index(0).prompt.plain
        assert entry.split("\n")[0].endswith("  home/boiler.md:5")
        assert str(tmp_path) not in entry  # no long absolute prefix crowding the list

    run(app, script)


def test_each_result_takes_exactly_two_lines_however_long_its_heading(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    long_heading = "a heading that goes on and on " * 6
    (notes / "long.md").write_text(f"# {long_heading}\n\nboiler pressure gauge\n")
    (notes / "short.md").write_text("# Short\n\nboiler notes\n")
    embedder = FakeEmbedder()
    with Store(tmp_path / "index.db", embedder.model_id, embedder.dimension) as store:
        index_folder(notes, store, embedder)
        index = store.snapshot()
    app = browse(index, embedder)

    async def script(pilot):
        await pilot.press(*"boiler pressure")
        await settle(pilot)
        options = app.query_one(OptionList)
        assert options.option_count == 2
        assert options.virtual_size.height == 4  # cut with an ellipsis, never wrapped

    run(app, script)


def test_the_command_palette_is_off(snapshot):
    # Textual's palette offers actions such as saving screenshots; the browser has one job.
    app = browse(snapshot)

    async def script(pilot):
        await settle(pilot)
        assert "palette" not in on_screen(app)

    run(app, script)


@pytest.mark.model
def test_with_the_real_model_a_paraphrase_finds_the_journal_entry(tmp_path, embedder):
    with Store(tmp_path / "index.db", embedder.model_id, embedder.dimension) as store:
        index_folder(EXAMPLES, store, embedder)
        snapshot = store.snapshot()
    app = browse(snapshot, embedder, query="felt burned out and needed a break")

    async def script(pilot):
        await settle(pilot)
        assert Path(app.results[0].path).relative_to(EXAMPLES).as_posix() == "journal/2024-05-12.md"
        assert "completely drained" in on_screen(app)

    run(app, script)
