"""Tests for project.py against the example projects in a Music Blocks checkout.

Set MUSICBLOCKS to the checkout, default ../musicblocks from this file.
"""

import json
import os
from pathlib import Path

import pytest

from project import (
    ProjectError,
    build_project,
    check_tree,
    compress_melodies,
    expand_melodies,
    load_specs,
    parse_project_text,
    read_tree,
    render_tree,
    tidy_tree,
)

CHECKOUT = Path(os.environ.get("MUSICBLOCKS", Path(__file__).parents[1] / "musicblocks"))
EXAMPLES = sorted(
    path for path in (CHECKOUT / "examples").glob("*") if path.suffix in (".html", ".tb")
)
SPECS = load_specs()


def _buildable(stacks: list) -> list:
    """Drop stacks the builder cannot take: unknown blocks and loose values."""

    def ok(stack: list) -> bool:
        def walk(nodes):
            for node in nodes:
                if node.get("unknown") or node["block"].startswith("("):
                    return False
                if not all(walk(clamp) for clamp in node.get("clamps", [])):
                    return False
            return True

        return walk(stack)

    return [stack for stack in stacks if stack and ok(stack)]


@pytest.mark.parametrize("path", EXAMPLES, ids=[path.name for path in EXAMPLES])
def test_examples_round_trip(path: Path) -> None:
    blocks = parse_project_text(path.read_text(encoding="utf-8"))
    stacks = _buildable(read_tree(blocks, SPECS))
    if not stacks:
        pytest.skip("no buildable stacks")
    rebuilt = build_project(stacks, SPECS)
    assert read_tree(rebuilt, SPECS) == stacks
    assert render_tree(stacks, SPECS)


@pytest.mark.parametrize("path", EXAMPLES, ids=[path.name for path in EXAMPLES])
def test_examples_survive_melody_shorthand(path: Path) -> None:
    stacks = read_tree(parse_project_text(path.read_text(encoding="utf-8")), SPECS)
    back = [expand_melodies(compress_melodies(stack)) for stack in stacks]
    # Hot-Cross-Buns writes "fa#" where the others write "fa♯". Music Blocks
    # reads both, and the shorthand always gives the second.
    def same(tree):
        return json.dumps(tree, ensure_ascii=False).replace("#", "♯")

    assert same(back) == same(stacks)


def test_melody_expands_to_notes() -> None:
    stacks = [expand_melodies([{"block": "melody", "notes": "E5 1/16, D#5 1/16, rest 1/8, sol4 1/4, Bb3 3/8"}])]
    assert render_tree(stacks, SPECS).splitlines() == [
        "note value (1 / 16)", "  pitch name E, octave 5",
        "note value (1 / 16)", "  pitch name D♯, octave 5",
        "note value (1 / 8)", "  silence",
        "note value (1 / 4)", "  pitch name sol, octave 4",
        "note value (3 / 8)", "  pitch name B♭, octave 3",
    ]
    assert build_project([[{"block": "start", "clamps": stacks}]], SPECS)


def test_expand_tidies_common_shape_slips() -> None:
    note = {"block": "melody", "notes": "C4 1/4"}
    # A clamp as one statement, and a clamp as a flat list of statements.
    one = expand_melodies({"block": "start", "clamps": note})
    flat = expand_melodies([{"block": "start", "clamps": [note, note]}])
    assert len(one[0]["clamps"]) == 1 and one[0]["clamps"][0][0]["block"] == "newnote"
    assert len(flat[0]["clamps"]) == 1 and len(flat[0]["clamps"][0]) == 2
    assert build_project([one, flat], SPECS)


@pytest.mark.parametrize("notes", ["E5", "H4 1/4", "E5 quarter", "do 1/4"])
def test_melody_rejects_bad_notes(notes: str) -> None:
    with pytest.raises(ProjectError):
        expand_melodies([{"block": "melody", "notes": notes}])


def test_check_finds_common_mistakes() -> None:
    stacks = [
        [{"block": "action", "args": [{"block": "text", "value": "chorus"}], "clamps": [[]]}],
        [{"block": "newnote", "args": [{"block": "divide", "args": [1, 4]}], "clamps": [[]]}],
    ]
    problems = check_tree(stacks, SPECS)
    assert any("no start block" in problem for problem in problems)
    assert any("never runs" in problem for problem in problems)
    assert any("silent" in problem for problem in problems)
    assert any('"chorus" is defined but never used' in problem for problem in problems)


def test_build_rejects_unknown_block() -> None:
    with pytest.raises(ProjectError):
        build_project([[{"block": "start", "clamps": [[{"block": "notablock"}]]}]], SPECS)


def test_build_lays_out_notes_like_music_blocks() -> None:
    stacks = [[{
        "block": "start",
        "clamps": [[{
            "block": "newnote",
            "args": [{"block": "divide", "args": [1, 4]}],
            "clamps": [[{"block": "pitch", "args": [{"block": "solfege", "value": "do"}, 4]}]],
        }]],
    }]]
    blocks = build_project(stacks, SPECS)
    names = [entry[1] if isinstance(entry[1], str) else entry[1][0] for entry in blocks]
    note = blocks[names.index("newnote")]
    spacer = blocks[note[4][2]]
    assert spacer[1] == "vspace" and spacer[4][0] == note[0]
    assert names[spacer[4][1]] == "pitch" and blocks[spacer[4][1]][4][0] == spacer[0]
    assert names[note[4][-1]] == "hidden"
    assert read_tree(blocks, SPECS) == stacks
    assert check_tree(read_tree(blocks, SPECS), SPECS) == []


def test_build_adds_no_spacer_under_a_one_row_value() -> None:
    note = {
        "block": "newnote",
        "args": [{"block": "namedbox", "value": "beat"}],
        "clamps": [[{"block": "pitch", "args": [{"block": "solfege", "value": "do"}, 4]}]],
    }
    blocks = build_project([[{"block": "start", "clamps": [[note]]}]], SPECS)
    names = [entry[1] if isinstance(entry[1], str) else entry[1][0] for entry in blocks]
    assert "vspace" not in names
    assert names[blocks[names.index("newnote")][4][2]] == "pitch"


@pytest.mark.parametrize(("value", "expected"), [(0.25, [1, 4]), (0.375, [3, 8]), (1, [1, 1])])
def test_tidy_writes_note_values_as_fractions(value: float, expected: list[int]) -> None:
    note = {"block": "newnote", "args": [value], "clamps": [[{"block": "rest2"}]]}
    blocks = build_project([tidy_tree([{"block": "start", "clamps": [[note]]}])], SPECS)
    built = read_tree(blocks, SPECS)[0][0]["clamps"][0][0]
    assert built["args"] == [{"block": "divide", "args": expected}]


@pytest.mark.parametrize("block", ["setmasterbpm2", "setbpm3", "meter"])
@pytest.mark.parametrize("beat", [4, 0.25, {"block": "divide", "args": [1, 4]}])
def test_tidy_reads_a_beat_value_of_4_as_a_quarter_note(block, beat) -> None:
    [tidied] = tidy_tree([{"block": block, "args": [4, beat]}])
    assert tidied["args"] == [4, {"block": "divide", "args": [1, 4]}]


def test_tidy_reads_6_8_time_as_six_eighth_notes() -> None:
    [meter] = tidy_tree([{"block": "meter", "args": [6, 8]}])
    assert meter["args"] == [6, {"block": "divide", "args": [1, 8]}]


def test_tidy_fixes_what_models_get_wrong() -> None:
    # An interactive counter, as a model wrote it.
    model = [
        [{"block": "start", "clamps": [[
            {"block": "storein", "args": ["counter", 0]},
            {"block": "settimbre", "args": ["piano"], "clamps": [[
                {"block": "listen", "args": ["click", "play note"]},
            ]]},
        ]]}],
        [{"block": "action", "args": ["play note"], "clamps": [[
            {"block": "incrementOne", "args": [{"block": "namedbox", "args": ["counter"]}]},
            {"block": "do", "args": ["sing"]},
        ]]}],
        [{"block": "action", "args": ["sing"], "clamps": [[{"block": "playdrum", "args": ["kick drum"]}]]}],
    ]
    stacks = read_tree(build_project([tidy_tree(stack) for stack in model], SPECS), SPECS)
    start, play, _sing = stacks
    store, timbre = start[0]["clamps"][0]
    assert store == {"block": "storein2", "value": "counter", "args": [0]}
    assert timbre["args"] == [{"block": "voicename", "value": "piano"}]
    assert timbre["clamps"][0][0]["args"][0] == {"block": "myclick"}
    add, call = play[0]["clamps"][0]
    assert add["args"] == [{"block": "namedbox", "value": "counter"}]
    assert call == {"block": "nameddo", "value": "sing"}
    assert check_tree(stacks, SPECS) == []
