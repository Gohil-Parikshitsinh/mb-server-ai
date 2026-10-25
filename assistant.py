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
    LAYOUT_BLOCKS,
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

CAN_DO = """These are all the blocks in this version of Music Blocks. If the child asks for something
no block can do, say so kindly and offer the closest thing that is possible."""


def usable(spec: BlockSpec) -> bool:
    """Whether a child can find the block in a palette."""
    return (spec.usable or spec.name in PALETTE_MADE) and spec.name not in LAYOUT_BLOCKS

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
    for index in range(spec.arg_count):
        dock = spec.dock_types[1 + index]
        label = spec.arg_labels[index] if index < len(spec.arg_labels) and spec.arg_labels[index] else ""
        slots.append(f"{label}:{dock}".lstrip(":"))
    kind = "statement" if spec.is_flow else "value"
    clamps = f", clamps={spec.clamp_count}" if spec.clamp_count else ""
    return f"{spec.name} ({spec.label or spec.name}; {kind}; args=[{', '.join(slots)}]{clamps})"


TREE_FORMAT = """Reply with JSON only: {"title": "...", "stacks": [stack, ...]}.

A stack is a list of statements. The first stack starts with a "start" block whose clamp
holds the program. Other stacks are more "start" blocks, which play at the same time, or "action"
blocks that the program calls by name.

A statement is {"block": name, "args": [value, ...], "clamps": [[statement, ...], ...]}.
"args" and "clamps" are left out when empty. Use only statement blocks as statements.

A value is a plain number, a plain string for text, {"block": name, "value": v} for pickers
such as solfege, notename and drumname, or {"block": name, "args": [value, ...]} for
operators such as divide and plus.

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

Write a run of single notes as one melody statement, anywhere a statement can go:
{"block": "melody", "notes": "E5 1/16, D#5 1/16, E5 1/16, rest 1/8, sol4 1/4"}
Each note is a pitch and a duration. A pitch is a note name with an optional # or b and an
octave (C4, F#4, Bb3), or solfege and an octave (do4, sol4, fa#4). "rest" is a silence.
Use melody for every tune and keep other blocks for drums, chords and effects. Melody is only a
shorthand: Music Blocks shows it as note blocks, and has no melody block, so to the child always
call it notes or note blocks."""


STYLE = """Write it the way the example projects that come with Music Blocks are written:
- Put the music in actions named for what they do, such as "verse", "chorus" or "draw star". Keep
  the start block short, settings at the top and then the action blocks (nameddo) in order.
- Reuse actions. Something that repeats exactly goes in a "repeat". Something that changes each
  time, such as a note getting higher, goes in a box that the loop changes.
- Put "set instrument" (settimbre) in the start block, around the action blocks it plays.
- Keep the math simple, with round numbers such as 10, 50 and 100 rather than 8 or 37.
- Drawings must be big enough to see, with forward steps of about 100 and arcs with a radius of
  about 100.
- Parts that play at the same time, such as a tune, a bass line and drums, each get their own
  start block. All start blocks play together.
- Set the tempo once, with "master beats per minute" (setmasterbpm2) at the top of the first
  start block, and only if the child asks for a speed or the song needs one.
- When the child asks for a mood or a style, choose the music theory that makes it: for a horror
  theme a minor key or the locrian mode, a slow tempo, low octaves, half steps, tritones and
  sudden silences; for a happy song a major key, a quicker tempo and leaps upwards. Say in the
  title or the changes which choices make the mood, so the child learns why.
- Note values are fractions: 1/4, 1/8, 1/16, 1/2, and 3/8 for a dotted quarter.
- Use solfege (do, re, mi) unless the child uses letter names. Keep tunes between octave 3 and 5,
  and bass lines in octave 3.
- A rest is a note with "silence" (rest2) inside. A chord is one note with several pitch blocks.
- Add "print" blocks only for lyrics, one word or syllable inside the note it is sung on. Add
  "comment" blocks only if the child asks."""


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
    # split gives the text between links, then each link's words and address.
    parts = MARKDOWN_LINK.split(text)
    kept = []
    for index in range(0, len(parts), 3):
        kept.append(BARE_URL.sub(lambda match: match.group(0) if match.group(0) in allowed else "", parts[index]))
        if index + 2 < len(parts):
            words, url = parts[index + 1], parts[index + 2]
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
        for spec in self.specs.values():
            if usable(spec):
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
        messages = [{"role": "user", "text": f"Make a Music Blocks project: {description}"}]
        reply, project = self._build(system, messages, extra=keep)
        stacks = split_widget_stacks(read_tree(project, self.specs))[0]
        return {
            "title": str(reply.get("title") or "My project"),
            "tip": keep_known_links(str(reply.get("tip") or ""), allowed).strip(),
            "project": project,
            "tree": render_tree(stacks, self.specs),
            "problems": check_tree(stacks, self.specs),
        }

    def edit(self, project_text: str, request: str) -> dict:
        """Change a project as the child asks, for the AI debugger's "Change my
        project". Returns a whole new project to load in place of the old one."""
        stacks, widgets = split_widget_stacks(read_tree(parse_project_text(project_text), self.specs))
        names = block_names(stacks)
        unknown = sorted(name for name in names if name not in self.specs)
        if unknown:
            raise ProjectError(f"It uses blocks I cannot change yet: {', '.join(unknown)}.")
        # Runs of notes go as melody lines, so a long song fits, and the model
        # can keep them short in its answer.
        current = json.dumps([compress_melodies(stack) for stack in stacks])
        if len(current) > MAX_EDIT:
            raise ProjectError("It is too big for me to change automatically.")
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
            "naming the blocks.\n\nFor the parts you add or change, and without moving what the "
            "child made, follow these:\n"
            + STYLE
            + "\n\nBlocks you may use (name, label, kind, argument slots):\n"
            + catalog
            + "\n\n"
            + CAN_DO
            + "\n\nReference:\n"
            + self.block_reference(stacks)
        )
        request = _clip(request) or "Fix the problems in my project."
        links, allowed = self.links_rule(request)
        if links:
            system += '\n\n"changes" may end with a link, only when it helps the child learn the idea behind the change.\n' + links
        messages = [{"role": "user", "text": f"My project as a JSON tree:\n{current}\n\nWhat I want: {request}"}]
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
                        tidy_tree(expand_melodies(stack))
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
