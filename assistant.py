"""Making and changing Music Blocks projects, for the debugger's "Change my
project" and "Make a new project", and the reference text every prompt is grounded in.

The model writes a block tree as JSON and project.py turns it into Music
Blocks' save format, so the model never writes that format itself.
"""

import json
import re
import sys

from bedrock import Model, ModelError
from knowledge import Document, Knowledge, tokens
from project import (
    CLAMP_DOCKS,
    LAYOUT_BLOCKS,
    PHRASE_MAKER_ONLY,
    BlockSpec,
    ProjectError,
    block_names,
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

# Music Blocks marks the action block hidden, since its palette makes one for
# each action the child names, but it is the block the examples call actions with.
PALETTE_MADE = {"nameddo"}

# Without the second sentence, and the one start block line in STYLE, the model
# said 6 times in 10 that a tune and drums cannot share one start block, then
# did it when the child asked again (Nov 2026).
CAN_DO = """These are all the blocks in this version of Music Blocks. Most requests are possible by
putting blocks together, so find a way and do all of what the child asks before you decide
something cannot be done. If the child asks for something no block can do, say so kindly and
offer the closest thing that is possible."""


# Asked after a change and with a new project, so the child explores the blocks
# by hand instead of only asking for more.
TRY_IT = (
    'one line that starts with "Try it yourself:" and suggests one small change the child can '
    "make by hand, naming the block in `code` as the project shows it and the new value, such as "
    "changing `radius 100` to 150 in the arc block and pressing Play. Pick a change they can "
    "clearly hear or see."
)


def in_palette(spec: BlockSpec) -> bool:
    """Whether a child can find the block in a palette."""
    return (spec.usable or spec.name in PALETTE_MADE) and spec.name not in LAYOUT_BLOCKS


def usable(spec: BlockSpec) -> bool:
    """Whether the block also runs in a project the model builds. Palette
    shortcuts such as kick only turn into other blocks when dragged out, so in a
    project from the model they stop the mouse with "I do not know how to kick."."""
    return in_palette(spec) and spec.shortcut_for is None and spec.name not in PHRASE_MAKER_ONLY

MAX_TEXT = 2000
# The JSON tree of a project the debugger may rewrite, about 300 blocks.
MAX_EDIT = 40000
# Blocks that open the AI widgets inside Music Blocks. Their stacks are how the
# child opened the widget, not part of the music, so they are left out of
# descriptions and kept as they are by edits.
WIDGET_BLOCKS = {"aidebugger", "reflection"}


def split_widget_stacks(stacks: list[list[dict]]) -> tuple[list[list[dict]], list[list[dict]]]:
    """The project's own stacks, and the stacks that open AI widgets."""
    own = [stack for stack in stacks if not (stack and stack[0]["block"] in WIDGET_BLOCKS)]
    return own, [stack for stack in stacks if stack and stack[0]["block"] in WIDGET_BLOCKS]


SYSTEM = """You are the Music Blocks assistant from Sugar Labs. The people asking are often
children aged 8 to 14 and their teachers.

- Answer only about Music Blocks, music and programming. If a question is about something
  else, or is unsafe, kindly bring it back to making music.
- Write in the language of the child's latest message.
- Use simple words, short sentences and numbered steps.
- Name blocks exactly as Music Blocks shows them and say which palette they are in.
- Only describe blocks and features found in the reference below. If the reference does not
  cover something, say you are not sure and suggest the Music Blocks guide.
- Never ask for names, ages, schools or any personal information."""


def _reference(documents: list[Document]) -> str:
    return "\n\n".join(
        f"[{index}] {document.title} ({document.kind})\n{document.text}"
        for index, document in enumerate(documents, start=1)
    )


def _clip(text: str, limit: int = MAX_TEXT) -> str:
    return text.strip()[:limit]


def _block_signature(spec: BlockSpec) -> str:
    slots = []
    if spec.flow_type == "arg":
        # Do and calculate with arguments, and make block: the last argument
        # dock starts a list that grows by one slot for each value, and the
        # "in" docks after it are not arguments, as the saved examples show.
        # Shown as their docks, doArg read as [anyin, anyin, in].
        inputs = [dock for dock in spec.dock_types[1:] if dock not in CLAMP_DOCKS]
        slots = inputs[:-1] + ["any number of values"]
    for index in range(spec.arg_count if spec.flow_type != "arg" else 0):
        dock = spec.dock_types[1 + index]
        label = spec.arg_labels[index] if index < len(spec.arg_labels) and spec.arg_labels[index] else ""
        slots.append(f"{label}:{dock}".lstrip(":"))
    kind = "statement" if spec.is_flow else "value"
    clamps = f", clamps={spec.clamp_count}" if spec.clamp_count else ""
    return f"{spec.name} ({spec.label or spec.name}; {kind}; args=[{', '.join(slots)}]{clamps})"


# On 27 Oct 2026 "when I press the space bar it plays a drum" got a click
# project, since only click and broadcast were shown. In Music Blocks
# (js/activity/keyboard-controller.js) Space and Enter stop a running project,
# so the key example steers away from them.
TREE_FORMAT = """Reply with JSON only: {"title": "...", "stacks": [stack, ...]}.

A stack is a list of statements. The first stack starts with a "start" block whose clamp
holds the program. Other stacks are more "start" blocks, which play at the same time, or "action"
blocks that the program calls by name.

A statement is {"block": name, "args": [value, ...], "clamps": [[statement, ...], ...]}.
"args" and "clamps" are left out when empty. Use only statement blocks as statements.

A value is a plain number, a plain string for text, {"block": name, "value": v} for pickers
such as solfege, notename and drumname, or {"block": name, "args": [value, ...]} for
operators such as divide and plus. A value block with clamps, such as notecounter, takes "clamps"
the same way a statement does.

Example, a quarter note sol in octave 4 and a kick drum, repeated twice:
{"title": "Two beats", "stacks": [[{"block": "start", "clamps": [[
  {"block": "repeat", "args": [2], "clamps": [[
    {"block": "newnote", "args": [{"block": "divide", "args": [1, 4]}], "clamps": [[
      {"block": "pitch", "args": [{"block": "solfege", "value": "sol"}, 4]}]]},
    {"block": "newnote", "args": [{"block": "divide", "args": [1, 4]}], "clamps": [[
      {"block": "playdrum", "args": [{"block": "drumname", "value": "kick drum"}]}]]}
  ]]}
]]}]]}

Example of an action:
[{"block": "action", "args": ["chorus"], "clamps": [[ ...statements... ]]}]
called with the action's own block, {"block": "nameddo", "value": "chorus"}.

Boxes hold numbers that change. The name goes in "value", never in "args":
{"block": "storein2", "value": "count", "args": [0]} stores 0 in the box "count",
{"block": "namedbox", "value": "count"} reads it, and
{"block": "incrementOne", "args": [{"block": "namedbox", "value": "count"}]} adds 1 to it.

The instrument is a picker, {"block": "settimbre", "args": [{"block": "voicename", "value": "flute"}]}.

To make a project interactive, an "on" block (listen) runs an action when an event happens. For a
click on the mouse, put the listen block in that mouse's start block:
{"block": "listen", "args": [{"block": "myclick"}, "jump"]} runs the action "jump" on each click.
{"block": "dispatch", "args": ["jump"]} (broadcast) sends an event of your own, which
{"block": "listen", "args": ["jump", "jump"]} in any start block can answer.

For a key press, a start block checks the keyboard block in a forever loop. keyboard gives the
code of the last key pressed, then forgets it, so store it in a box once and compare the box: 65 to
90 for the letters A to Z, 48 to 57 for 0 to 9, and 37 to 40 for the arrow keys left, up, right and
down. Never put keyboard straight into switch or into more than one if, since only the first read
gets the key. Space and Enter stop a playing project, so if the child asks for one of them, use a
letter key and say why. Tell the child which key to press with a print block, for example D (68)
playing the action "drum", with one if for each key:
{"block": "start", "clamps": [[
  {"block": "print", "args": ["Press D to play the drum"]},
  {"block": "forever", "clamps": [[
    {"block": "wait", "args": [0.01]},
    {"block": "storein", "args": ["key", {"block": "keyboard"}]},
    {"block": "if", "args": [{"block": "equal", "args": [{"block": "namedbox", "value": "key"}, 68]}],
     "clamps": [[{"block": "nameddo", "value": "drum"}]]}
  ]]}
]]}

Write a run of single notes as one melody statement, anywhere a statement can go:
{"block": "melody", "notes": "E5 1/16, D#5 1/16, E5 1/16, rest 1/8, sol4 1/4"}
Each note is a pitch and a duration. A pitch is a note name with an optional # or b and an
octave (C4, F#4, Bb3), or solfege and an octave (do4, sol4, fa#4). "rest" is a silence.
For triplets, put three 1/8 notes inside multiplybeatfactor with 2/3, so they take the time of
two: {"block": "multiplybeatfactor", "args": [{"block": "divide", "args": [2, 3]}], "clamps": [[
{"block": "melody", "notes": "C4 1/8, D4 1/8, E4 1/8"}]]}. The tuplet block only works inside the
Phrase Maker.
Use melody for every tune and keep other blocks for drums, chords and effects. Melody is only a
shorthand: Music Blocks shows it as note blocks, and has no melody block, so to the child always
call it notes or note blocks."""


# On 27 Oct 2026 "make it 3/4" put meter in the first of three start blocks
# only, and a Twinkle project named its actions "bread slice" and "P+J".
# Meter and key are kept per mouse in Music Blocks (setMeter and setKey in
# js/turtleactions), and master beats per minute is not.
STYLE = """Write it the way the example projects that come with Music Blocks are written:
- Put the music in actions named for what they do, such as "verse", "chorus", "beat" or "draw
  star". Use one or two plain words in the child's language that say which part it is, never
  jokes, initials or made-up names. Keep the start block short, settings at the top and then the
  action blocks (nameddo) in order.
- Reuse actions. Something that repeats exactly goes in a "repeat". Something that changes each
  time, such as a note getting higher, goes in a box that the loop changes.
- Put "set instrument" (settimbre) in the start block, around the action blocks it plays.
- Keep the math simple, with round numbers such as 10, 50 and 100 rather than 8 or 37.
- Drawings must be big enough to see, with forward steps of about 100 and arcs with a radius of
  about 100.
- Parts that play at the same time, such as a tune, a bass line and drums, each get their own
  start block. All start blocks play together. When the child wants them in one start block,
  that works too. Blocks inside one note block sound together, so a drum or a second pitch can go
  inside the tune's notes, and "on strong beat" (onbeatdo) or "on every beat do"
  (everybeatdonew) plays an action on the beat while the tune goes on.
- Set the tempo once, with "master beats per minute" (setmasterbpm2) at the top of the first
  start block, and only if the child asks for a speed or the song needs one. It sets the speed of
  every start block.
- "meter" and "set key" (setkey2) only change the start block they are in. So a change to the
  whole song, such as 3/4 time or a new key, goes at the top of every start block, unless the
  child asks for one part only.
- When the child asks for a mood or a style, choose the music theory that makes it: for a horror
  theme a minor key or the locrian mode, a slow tempo, low octaves, half steps, tritones and
  sudden silences; for a happy song a major key, a quicker tempo and leaps upwards. Say in the
  title or the changes which choices make the mood, so the child learns why.
- Note values are fractions: 1/4, 1/8, 1/16, 1/2, and 3/8 for a dotted quarter.
- Use solfege (do, re, mi) unless the child uses letter names. Keep tunes between octave 3 and 5,
  and bass lines in octave 3.
- A rest is a note with "silence" (rest2) inside. A chord is one note with several pitch blocks.
- Add "print" blocks only for lyrics, one word or syllable inside the note it is sung on, and to
  say which key to press. Add "comment" blocks only if the child asks."""


EXAMPLES_URL = "https://musicblocks.sugarlabs.org/examples/"
GUIDE_SECTION = "Docs/guide/README.md#"
ABLETON = "https://learningmusic.ableton.com/"
MUSIC_LAB = "https://musiclab.chromeexperiments.com/"
THEORY = "https://www.musictheory.net/lessons/"
WIKI = "https://simple.wikipedia.org/wiki/"
# Free places outside Music Blocks, each with the words that make it the right
# one, most specific first. Every link was opened by hand.
# Lessons a child plays with in the browser.
PLAY = [
    ({"beat", "beats", "rhythm", "drum", "drums", "tempo"}, "Make beats (Ableton)", ABLETON + "make-beats/make-beats.html"),
    ({"beat", "beats", "rhythm", "drum", "drums"}, "Rhythm (Chrome Music Lab)", MUSIC_LAB + "Rhythm/"),
    ({"bass", "bassline"}, "Make basslines (Ableton)", ABLETON + "make-basslines/make-basslines.html"),
    ({"chord", "chords", "harmony", "triad"}, "Chords (Ableton)", ABLETON + "chords/chords.html"),
    ({"minor", "sad", "horror", "scary", "spooky", "dark"}, "Minor scales (Ableton)", ABLETON + "notes-and-scales/minor-scales.html"),
    ({"mode", "modes", "locrian", "dorian", "phrygian", "lydian", "mixolydian"}, "Modes (Ableton)", ABLETON + "advanced-topics/modes.html"),
    ({"scale", "scales", "key", "major", "happy"}, "Keys and scales (Ableton)", ABLETON + "notes-and-scales/keys-and-scales.html"),
    ({"arpeggio", "arpeggios"}, "Arpeggios (Chrome Music Lab)", MUSIC_LAB + "Arpeggios/"),
    ({"harmonic", "harmonics", "overtone", "frequency", "hertz"}, "Harmonics (Chrome Music Lab)", MUSIC_LAB + "Harmonics/"),
    ({"melody", "melodies", "tune", "notes"}, "Make melodies (Ableton)", ABLETON + "make-melodies/make-melodies.html"),
    ({"melody", "melodies", "tune"}, "Melody Maker (Chrome Music Lab)", MUSIC_LAB + "Melody-Maker/"),
    ({"song", "verse", "chorus", "structure"}, "Song structure (Ableton)", ABLETON + "song-structure/song-structure.html"),
    ({"song", "compose"}, "Song Maker (Chrome Music Lab)", MUSIC_LAB + "Song-Maker/"),
    ({"draw", "drawing", "art", "shape", "shapes", "color", "colour"}, "Kandinsky (Chrome Music Lab)", MUSIC_LAB + "Kandinsky/"),
]
# Short explanations to read.
READ = [
    ({"polyrhythm", "polyrhythms"}, "Polyrhythm (Simple Wikipedia)", WIKI + "Polyrhythm"),
    ({"syncopation", "offbeat"}, "Syncopation (Simple Wikipedia)", WIKI + "Syncopation"),
    ({"dot", "dotted", "tie", "tied"}, "Dots and ties (musictheory.net)", THEORY + "14"),
    ({"rest", "rests", "silence"}, "Rest duration (musictheory.net)", THEORY + "13"),
    ({"meter", "measure", "measures", "bar", "bars", "time"}, "Measures and time signature (musictheory.net)", THEORY + "12"),
    ({"duration", "value", "quarter", "eighth", "half", "whole"}, "Note duration (musictheory.net)", THEORY + "11"),
    ({"tempo", "bpm", "faster", "slower", "speed"}, "Tempo (Simple Wikipedia)", WIKI + "Tempo"),
    ({"drum", "drums", "kick", "snare", "cymbal"}, "Drum kit (Simple Wikipedia)", WIKI + "Drum_kit"),
    ({"beat", "beats", "rhythm"}, "Rhythm (Simple Wikipedia)", WIKI + "Rhythm"),
    ({"interval", "intervals", "tritone", "tritones", "step", "steps"}, "Intervals (musictheory.net)", THEORY + "31"),
    ({"seventh", "sevenths"}, "Seventh chords (musictheory.net)", THEORY + "45"),
    ({"chord", "chords", "triad", "triads"}, "Introduction to chords (musictheory.net)", THEORY + "40"),
    ({"harmony"}, "Harmony (Simple Wikipedia)", WIKI + "Harmony"),
    ({"minor", "sad", "horror", "scary", "spooky", "dark"}, "The minor scales (musictheory.net)", THEORY + "22"),
    ({"mode", "modes", "locrian", "dorian", "phrygian", "lydian", "mixolydian"}, "Mode (Simple Wikipedia)", WIKI + "Mode_(music)"),
    ({"pentatonic"}, "Pentatonic scale (Simple Wikipedia)", WIKI + "Pentatonic_scale"),
    ({"blues"}, "Blues (Simple Wikipedia)", WIKI + "Blues"),
    ({"key", "keys", "sharp", "sharps", "flat", "flats"}, "Key signatures (musictheory.net)", THEORY + "24"),
    ({"scale", "scales", "major", "happy", "solfege"}, "The major scale (musictheory.net)", THEORY + "21"),
    ({"arpeggio", "arpeggios"}, "Arpeggio (Simple Wikipedia)", WIKI + "Arpeggio"),
    ({"loud", "louder", "soft", "softer", "volume", "crescendo", "dynamics"}, "Dynamics (Simple Wikipedia)", WIKI + "Dynamics_(music)"),
    ({"pitch", "octave", "octaves", "frequency", "hertz", "high", "low"}, "Pitch (Simple Wikipedia)", WIKI + "Pitch_(music)"),
    ({"bass", "bassline"}, "Bass guitar (Simple Wikipedia)", WIKI + "Bass_guitar"),
    ({"melody", "melodies", "tune"}, "Melody (Simple Wikipedia)", WIKI + "Melody"),
    ({"lyrics", "sing", "words", "singing"}, "Lyrics (Simple Wikipedia)", WIKI + "Lyrics"),
    ({"composer", "composers", "beethoven", "bach", "mozart", "classical"}, "Composers (Classics for Kids)", "https://www.classicsforkids.com/composers/"),
    ({"fractal", "fractals", "recursive", "recursion"}, "Fractal (Simple Wikipedia)", WIKI + "Fractal"),
    ({"spiral", "spirals"}, "Spiral (Simple Wikipedia)", WIKI + "Spiral"),
    ({"shape", "shapes", "polygon", "square", "triangle", "star", "hexagon"}, "Polygon (Simple Wikipedia)", WIKI + "Polygon"),
    ({"music", "song", "songs", "theory", "notes"}, "Music lessons (Khan Academy)", "https://www.khanacademy.org/humanities/music"),
]


def _url(url: str) -> str:
    # A ")" in the address, as in Mode_(music), would end a Markdown link early.
    return url.replace("(", "%28").replace(")", "%29")


LINKS_RULE = """Places to learn more, all checked:
{choices}
When the child asks what something is or how to do something, and one of these would help them
learn more, mention it in your answer as a Markdown link, in your own words, for example:
Chrome Music Lab has a [rhythm toy](address) to play with. When they are telling you about their
project, or the answer is a quick fix, leave links out. Never use more than two, and never write
any other link or address."""

MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
BARE_URL = re.compile(r"https?://[^\s)\]]+")


def keep_known_links(text: str, allowed: set[str]) -> str:
    """The text with only the links we checked. A link the model made up keeps
    its words and loses its address, since models invent addresses."""

    def bare(match: re.Match) -> str:
        # A full stop or comma after an address ends the sentence, not the address.
        address = match.group(0).rstrip(".,;:!?")
        ending = match.group(0)[len(address):]
        return address + ending if address in allowed else ending

    # split gives the text between links, then each link's words and address.
    # A made-up address can also be the words of a link.
    parts = MARKDOWN_LINK.split(text)
    kept = []
    for index in range(0, len(parts), 3):
        kept.append(BARE_URL.sub(bare, parts[index]))
        if index + 2 < len(parts):
            words, url = BARE_URL.sub(bare, parts[index + 1]), parts[index + 2]
            kept.append(f"[{words}]({url})" if url in allowed else words)
    return "".join(kept)


class Assistant:
    def __init__(self, model: Model | None = None):
        self.specs = load_specs()
        self.knowledge = Knowledge()
        self._model = model

    @property
    def model(self) -> Model:
        # Created on first use, so the server starts and its tests run without a key.
        if self._model is None:
            self._model = Model()
        return self._model

    def block_reference(self, stacks: list[list[dict]], limit: int = 10) -> str:
        """Reference text for the blocks a project uses."""
        names = " ".join(sorted(block_names(stacks)))
        return _reference(self.knowledge.search(names, limit=limit, kinds=("block",)))

    def reference(self, question: str, limit: int = 4) -> str:
        return _reference(self.knowledge.search(_clip(question), limit=limit))

    def all_blocks(self) -> str:
        """Every block a child can find, by palette, short enough for every chat
        prompt, so an answer never offers a block that does not exist."""
        palettes: dict[str, list[str]] = {}
        # Shortcuts too, since a child drags "kick drum" from the palette.
        for spec in self.specs.values():
            if in_palette(spec):
                palettes.setdefault(spec.palette or "other", []).append(spec.label or spec.name)
        listed = "\n".join(f"{palette}: {', '.join(sorted(set(labels)))}" for palette, labels in sorted(palettes.items()))
        return "Every block in Music Blocks, by palette:\n" + listed + "\n" + CAN_DO

    def link_choices(self, query: str) -> list[tuple[str, str]]:
        """Checked places to learn more about the query, as (title, url): the
        closest section of the children's guide and example project, and outside
        Music Blocks lessons to play with and pages to read."""
        query = _clip(query)
        # Only the guide written for children, not the notes for developers.
        guide = [
            document
            for document in self.knowledge.search(query, limit=20, kinds=("guide",))
            if GUIDE_SECTION in document.source
        ]
        choices = [(f"Music Blocks guide: {document.title}", document.source) for document in guide[:1]]
        for document in self.knowledge.search(query, limit=1, kinds=("example",)):
            url = EXAMPLES_URL + document.source.rsplit("/", 1)[-1]
            choices.append((f"Music Blocks example project: {document.title}", url))
        words = set(tokens(query))
        choices += [(title, url) for keywords, title, url in PLAY if keywords & words][:2]
        choices += [(title, url) for keywords, title, url in READ if keywords & words][:2]
        return [(title, _url(url)) for title, url in choices]

    def links_rule(self, query: str) -> tuple[str, set[str]]:
        """The prompt text that offers the model those places, and the addresses
        it may use. Both empty when nothing matches."""
        choices = self.link_choices(query)
        if not choices:
            return "", set()
        listed = "\n".join(f"- {title}: {url}" for title, url in choices)
        return LINKS_RULE.format(choices=listed), {url for _title, url in choices}

    def make(self, description: str, keep: list[list[dict]] | None = None) -> dict:
        """keep holds stacks to carry over unchanged, such as the AI widget the
        child made the project from."""
        description = _clip(description)
        catalog = "\n".join(
            _block_signature(spec)
            for spec in self.specs.values()
            if usable(spec)
        )
        documents = self.knowledge.search(description, limit=6, kinds=("example",))
        links, allowed = self.links_rule(description)
        system = (
            SYSTEM
            + "\n\nYou write Music Blocks programs as JSON trees.\n\n"
            + TREE_FORMAT
            + "\n\n"
            + STYLE
            + "\n\nBlocks you may use (name, label, kind, argument slots):\n"
            + catalog
            + "\n\n"
            + CAN_DO
            + "\n\nSimilar example projects, as block trees:\n"
            + _reference(documents)
        )
        if links:
            system += (
                '\n\nYou may add "tip" to the JSON, one short sentence for the child, when the '
                "request is about a music idea worth learning more about, such as a mood or a "
                "rhythm. Leave it out otherwise.\n" + links
            )
        system += '\n\nAdd "try" to the JSON: ' + TRY_IT
        messages = [{"role": "user", "text": f"Make a Music Blocks project: {description}"}]
        reply, project = self._build(system, messages, extra=keep)
        stacks = split_widget_stacks(read_tree(project, self.specs))[0]
        return {
            "title": str(reply.get("title") or "My project"),
            "tip": keep_known_links(str(reply.get("tip") or ""), allowed).strip(),
            "try": keep_known_links(str(reply.get("try") or ""), set()).strip(),
            "project": project,
            "tree": render_tree(stacks, self.specs),
            "problems": check_tree(stacks, self.specs),
        }

    def edit(self, project_text: str, request: str, source_text: str = "") -> dict:
        """Change a project as the child asks, for the AI debugger's "Change my
        project". Returns a whole new project to load in place of the old one.
        source_text is another project of the child's to borrow from, such as
        the graphics of an older one."""
        stacks, widgets = split_widget_stacks(read_tree(parse_project_text(project_text), self.specs))
        # The other project's AI widgets are left behind, since the child's
        # own project keeps its own.
        source = []
        if source_text:
            try:
                source = split_widget_stacks(read_tree(parse_project_text(source_text), self.specs))[0]
            except ProjectError as error:
                raise ProjectError(f"I could not read the other project. {error}") from error
        names = block_names(stacks)
        unknown = sorted(name for name in names if name not in self.specs)
        if unknown:
            raise ProjectError(f"It uses blocks I cannot change yet: {', '.join(unknown)}.")
        unknown = sorted(name for name in block_names(source) if name not in self.specs)
        if unknown:
            raise ProjectError(f"The other project uses blocks I cannot change yet: {', '.join(unknown)}.")
        # Runs of notes go as melody lines, so a long song fits, and the model
        # can keep them short in its answer.
        current = json.dumps([compress_melodies(stack) for stack in stacks])
        borrowed = json.dumps([compress_melodies(stack) for stack in source]) if source else ""
        # Both together, so a big project to borrow from is refused with a
        # reason rather than cut off.
        if len(current) + len(borrowed) > MAX_EDIT:
            # Shown after "I can't change this project automatically."
            if borrowed:
                raise ProjectError("The two projects together are too big for me to change.")
            raise ProjectError("It is too big for me to change.")
        names |= block_names(source)
        catalog = "\n".join(
            _block_signature(spec)
            for spec in self.specs.values()
            if usable(spec) or (spec.name in names and spec.name not in LAYOUT_BLOCKS)
        )
        system = (
            SYSTEM
            + "\n\nYou change Music Blocks programs given as JSON trees. Keep everything the child "
            "made and change only what their request needs.\n\n"
            # "changes" comes first in the format, since a model asked for it
            # after the stacks left it out 2 times in 3 (22 Oct 2026).
            + TREE_FORMAT.replace(
                '{"title": "...", "stacks": [stack, ...]}', '{"changes": "...", "stacks": [stack, ...]}'
            )
            + '\n\n"changes" is a short Markdown list, for the child, of what you changed and why, '
            "naming the blocks. End it with "
            + TRY_IT
            + '\n\n"props" hold where each mouse starts, its colour and name, and '
            "which blocks are folded. Copy them unchanged onto the blocks you keep.\n\n"
            "For the parts you add or change, and without moving what the "
            "child made, follow these:\n"
            + STYLE
            + "\n\nBlocks you may use (name, label, kind, argument slots):\n"
            + catalog
            + "\n\n"
            + CAN_DO
            + "\n\nReference:\n"
            + self.block_reference(stacks + source)
        )
        request = _clip(request) or "Fix the problems in my project."
        links, allowed = self.links_rule(request)
        if links:
            system += '\n\n"changes" may end with a link, only when it helps the child learn the idea behind the change.\n' + links
        text = f"My project as a JSON tree:\n{current}\n\n"
        if borrowed:
            system += (
                "\n\nThe child also gives another project of theirs to borrow from. Take from it only "
                "what their request asks for and put it into their project. Keep their own start "
                "blocks, so no start block comes in from the other project unless they ask for one."
            )
            text += f"Another project of mine to borrow from, as a JSON tree:\n{borrowed}\n\n"
        messages = [{"role": "user", "text": f"{text}What I want: {request}"}]
        reply, project = self._build(system, messages, extra=widgets)
        new_stacks = split_widget_stacks(read_tree(project, self.specs))[0]
        return {
            "project": project,
            "changes": keep_known_links(str(reply.get("changes") or "I changed your project."), allowed),
            "tree": render_tree(new_stacks, self.specs),
            "problems": check_tree(new_stacks, self.specs),
        }

    def _build(
        self, system: str, messages: list[dict], extra: list[list[dict]] | None = None
    ) -> tuple[dict, list[list]]:
        """Ask for a block tree and build it, the model's reply and the project.
        Stacks in extra are added unchanged, such as the AI widgets' own stacks."""
        last_error = ""
        for _ in range(2):
            reply = self.model.generate_json(system, messages)
            try:
                if not isinstance(reply, dict):
                    raise ProjectError("The reply must be a JSON object with title and stacks.")
                stacks = reply.get("stacks")
                if isinstance(stacks, list):
                    # Empty stacks, and stray text such as "changes" written
                    # into the list, are dropped rather than failing the build
                    # (21 Oct 2026).
                    stacks = [
                        tidy_tree(expand_melodies(stack), self.specs)
                        for stack in stacks
                        if stack and isinstance(stack, (list, dict))
                    ] + (extra or [])
                return reply, build_project(stacks, self.specs)
            except ProjectError as error:
                # One retry with the exact error, which fixes most slips.
                last_error = str(error)
                print(f"could not build: {error} reply: {json.dumps(reply)[:600]}", file=sys.stderr)
                messages = messages + [
                    {"role": "model", "text": json.dumps(reply)},
                    {"role": "user", "text": f"That cannot be built: {error} Fix it and reply with the whole JSON."},
                ]
        raise ModelError(f"Could not build a project from the model's answer: {last_error}")
