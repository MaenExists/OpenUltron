"""What exists in Ultron's childhood: kinds of things, their looks, their properties, and what people say about them.

This file belongs to the *world* (and the caregiver), never to the mind. The mind only ever receives pixels,
its own body signals, and heard words; it is never given a kind id, a color id, or which thing a sentence is about.

Held-out material, checked by tests/unit/test_kid.py, is never generated during the childhood (training):
  * HELD_COMBOS     color x kind pairs that are never seen (e.g. a purple ball): tests compositional naming/pointing
  * HELD_QA         (relation, kind) questions never asked, although related statements are heard: tests turning
                    knowledge into answers, and category-based induction ("lions are animals" + "animals breathe")
  * book-only kinds appear only in picture books (never touched): tests learning from testimony
"""
from __future__ import annotations

from dataclasses import dataclass, field

COLORS = {
    "red": (0.90, 0.10, 0.10), "green": (0.10, 0.70, 0.15), "blue": (0.15, 0.30, 0.95),
    "yellow": (0.95, 0.90, 0.10), "white": (0.95, 0.95, 0.95), "brown": (0.50, 0.30, 0.10),
    "purple": (0.55, 0.10, 0.75), "orange": (1.00, 0.55, 0.00), "pink": (1.00, 0.55, 0.75),
}
ANY = list(COLORS)

# 5x5 silhouettes (rendered into a 7x7 patch at a jittered offset, with color/brightness/pixel noise)
SHAPES = {
    "apple":  [".##..", "#####", "#####", "#####", ".###."],
    "banana": ["....#", "...##", "..##.", "###..", ".#..."],
    "bread":  [".###.", "#####", "#...#", "#####", "#####"],
    "ball":   [".###.", "##.##", "#...#", "##.##", ".###."],
    "block":  ["#####", "#...#", "#...#", "#...#", "#####"],
    "cup":    ["#...#", "#...#", "#..##", "#.#.#", "###.."],
    "key":    ["##...", "##...", ".####", "...#.", "...##"],
    "cat":    ["#...#", "##.##", "#####", "#.#.#", ".###."],
    "dog":    ["##...", "#####", ".####", ".#..#", ".#..#"],
    "duck":   [".##..", "###..", ".####", ".####", "..##."],
    "fire":   ["..#..", ".##..", ".###.", "#####", ".###."],
    "flower": [".#.#.", "#####", ".#.#.", "..#..", ".###."],
    "plum":   ["...#.", "..#..", ".###.", "##.##", ".###."],
    "stove":  ["#####", "#...#", "#####", "##.##", "#...#"],
    "lion":   ["#.#.#", ".###.", "#####", ".###.", "#.#.#"],
    "cow":    ["#...#", "#####", "#.#.#", "#####", "#...#"],
    "sheep":  ["#####", ".###.", "#####", "#.#.#", "#.#.#"],
    "pig":    [".....", "####.", "#####", "####.", "#..#."],
    "bird":   ["#...#", ".#.#.", "..#..", ".###.", "..#.."],
    "frog":   ["#...#", "#####", ".###.", "##.##", "#...#"],
    "fish":   [".....", "#.##.", "#####", "#.##.", "....."],
    "car":    [".....", "..##.", "#####", "#####", "#.#.#"],
    "tree":   [".###.", "#####", ".###.", "..#..", "..#.."],
    "wall":   ["#####", "#####", "#####", "#####", "#####"],
}


@dataclass
class Kind:
    name: str
    plural: str
    cat: str                  # animal | food | toy | thing | hot | plant | vehicle
    colors: list
    where: str = "room"       # room: can be touched; book: only seen in picture books during childhood
    sound: str | None = None
    edible: bool = False
    hot: bool = False
    pushable: bool = False
    rolls: bool = False
    animate: bool = False
    size: str | None = None   # big | small
    extra: list = field(default_factory=list)   # further statements, "{k}"/"{pl}" placeholders


KINDS = {k.name: k for k in [
    Kind("apple", "apples", "food", ["red", "green", "yellow"], edible=True, size="small"),
    Kind("banana", "bananas", "food", ["yellow", "green"], edible=True, extra=["bananas are yellow"]),
    Kind("bread", "bread", "food", ["brown", "white"], edible=True, extra=["bread is soft"]),
    Kind("ball", "balls", "toy", ANY, pushable=True, rolls=True, extra=["the ball can roll", "balls are round"]),
    Kind("block", "blocks", "toy", ANY, pushable=True),
    Kind("cup", "cups", "thing", ANY, pushable=True, size="small", extra=["you drink from a cup"]),
    Kind("key", "keys", "thing", ANY, pushable=True, size="small", extra=["a key opens the door"]),
    Kind("cat", "cats", "animal", ["white", "brown", "orange"], sound="meow", animate=True, size="small"),
    Kind("dog", "dogs", "animal", ["brown", "white", "orange"], sound="woof", animate=True),
    Kind("duck", "ducks", "animal", ["yellow", "white"], sound="quack", animate=True, extra=["ducks can swim", "ducks can fly"]),
    Kind("fire", "fire", "hot", ["red", "orange", "yellow"], hot=True),
    Kind("flower", "flowers", "plant", ANY, extra=["flowers grow"]),
    # picture-book kinds
    Kind("plum", "plums", "food", ["purple"], where="book", edible=True, extra=["plums are purple"]),
    Kind("stove", "stoves", "hot", ["white"], where="book", hot=True, extra=["mom cooks on the stove"]),
    Kind("lion", "lions", "animal", ["orange", "brown"], where="book", sound="roar", animate=True, size="big"),
    Kind("cow", "cows", "animal", ["white", "brown"], where="book", sound="moo", animate=True, size="big",
         extra=["cows give milk"]),
    Kind("sheep", "sheep", "animal", ["white"], where="book", sound="baa", animate=True),
    Kind("pig", "pigs", "animal", ["pink"], where="book", sound="oink", animate=True, extra=["pigs are pink"]),
    Kind("bird", "birds", "animal", ["blue", "red", "yellow"], where="book", sound="tweet", animate=True,
         extra=["birds can fly"]),
    Kind("frog", "frogs", "animal", ["green"], where="book", sound="ribbit", animate=True, extra=["frogs are green", "frogs can jump"]),
    Kind("fish", "fish", "animal", ["orange", "blue"], where="book", animate=True, extra=["fish can swim", "fish live in water"]),
    Kind("car", "cars", "vehicle", ANY, where="book", pushable=True, size="big", extra=["cars go fast", "a car has wheels"]),
    Kind("tree", "trees", "plant", ["green"], where="book", size="big", extra=["trees grow", "trees are green"]),
]}
ROOM_KINDS = [k for k, v in KINDS.items() if v.where == "room"]
BOOK_KINDS = [k for k, v in KINDS.items() if v.where == "book"]

# never seen in childhood (all are physically possible colors for the kind or 'ANY' kinds)
HELD_COMBOS = {("ball", "purple"), ("block", "red"), ("cup", "yellow"), ("flower", "blue"), ("key", "green"),
               ("cat", "white"), ("apple", "yellow"), ("car", "red")}

# question relations: rel -> (question template, answer function)
def _yn(b):
    return "yes" if b else "no"


QA = {
    "sound":   ("what does the {k} say ?", lambda K: K.sound),
    "animal":  ("is a {k} an animal ?", lambda K: _yn(K.cat == "animal")),
    "eat":     ("can you eat a {k} ?", lambda K: _yn(K.edible)),
    "hot":     ("is the {k} hot ?", lambda K: _yn(K.hot)),
    "breathe": ("does a {k} breathe ?", lambda K: _yn(K.cat == "animal")),
}
# kinds a relation may be asked about at all (plants are alive but do not "breathe" for a toddler: leave them out)
QA_KINDS = {
    "sound": [k for k, v in KINDS.items() if v.sound],
    "breathe": [k for k, v in KINDS.items() if v.cat != "plant"],
}
HELD_QA = {
    ("sound", "duck"), ("sound", "cow"), ("sound", "lion"), ("sound", "frog"),
    ("animal", "lion"), ("animal", "fish"), ("animal", "key"), ("animal", "plum"), ("animal", "car"),
    ("eat", "bread"), ("eat", "plum"), ("eat", "block"), ("eat", "car"), ("eat", "lion"),
    ("hot", "stove"), ("hot", "cup"), ("hot", "banana"), ("hot", "lion"),
    # induction: "breathe" is never stated for any single kind, only "animals breathe" (+ answers for a few kinds)
    ("breathe", "lion"), ("breathe", "cow"), ("breathe", "fish"), ("breathe", "frog"), ("breathe", "pig"),
    ("breathe", "key"), ("breathe", "car"), ("breathe", "stove"), ("breathe", "bread"), ("breathe", "plum"),
}

GENERIC = ["animals breathe", "animals can move", "animals eat food", "you can eat food", "food is good",
           "hot things can hurt you", "do not touch hot things", "toys are fun", "you can play with toys"]

CAT_STATEMENTS = {
    "animal": ["a {k} is an animal", "{pl} are animals"],
    "food": ["a {k} is food", "{pl} are food", "you can eat {pl}"],
    "toy": ["a {k} is a toy", "you can play with the {k}"],
    "hot": ["the {k} is hot", "do not touch the {k}", "the {k} can hurt you"],
    "plant": ["a {k} is a plant"],
    "vehicle": [],
    "thing": [],
}


def kind_statements(k: str) -> list[str]:
    K = KINDS[k]
    s = list(CAT_STATEMENTS[K.cat])
    if K.sound:
        s += ["the {k} says " + K.sound, "{pl} say " + K.sound]
    if K.size:
        s += ["a {k} is " + K.size]
    s += K.extra
    return [t.format(k=K.name, pl=K.plural) for t in s]


def qa_pairs(k: str, held_ok: bool = False) -> list[tuple[str, str, str]]:
    """(relation, question, answer) available for kind k. Held-out pairs only if held_ok (test time)."""
    out = []
    K = KINDS[k]
    for rel, (q, ans) in QA.items():
        if k not in QA_KINDS.get(rel, KINDS):
            continue
        if (rel, k) in HELD_QA and not held_ok:
            continue
        a = ans(K)
        if a is None:
            continue
        out.append((rel, q.format(k=k), a))
    return out


GROUNDED = [  # about a present thing of kind k and color c
    "look a {c} {k}", "a {c} {k}", "that is a {k}", "this is a {k}", "the {k} is {c}", "see the {k}",
    "it is a {c} {k}", "what is this ? a {k}", "what is this ? it is a {c} {k}", "what color is the {k} ? {c}",
    "where is the {c} {k} ? there", "where is the {k} ? there", "{k}", "a {k}", "look the {k}",
]
EVENTS = {
    "ate": ["you ate the {k}", "yum the {k} is good", "the {k} is food"],
    "pain": ["ouch the {k} is hot", "do not touch the {k}", "hot hot"],
    "push": ["you pushed the {k}", "the {k} moves"],
    "roll": ["the {k} rolls", "look the {k} is rolling"],
    "flee": ["the {k} runs", "the {k} runs away"],
}
BODY = {"hungry": ["you are hungry", "eat some food"], "faint": ["you are tired", "time to rest"]}


def fix(s: str) -> str:
    """'a apple' -> 'an apple'"""
    w = s.split()
    return " ".join("an" if t == "a" and i + 1 < len(w) and w[i + 1][0] in "aeiou" else t for i, t in enumerate(w))


def vocabulary() -> list[str]:
    words = {"<pad>", "<bos>", "<eos>", "yes", "no", "there", "?", "an"}
    texts = list(GENERIC)
    for t in GROUNDED:
        for k in KINDS:
            texts.append(t.format(k=k, c="red"))
    for c in COLORS:
        words.add(c)
    for k in KINDS:
        texts += kind_statements(k)
        texts += [q + " " + a for _, q, a in qa_pairs(k, held_ok=True)]
        for ev in EVENTS.values():
            texts += [e.format(k=k) for e in ev]
    for b in BODY.values():
        texts += b
    for t in texts:
        words.update(t.split())
    specials = ["<pad>", "<bos>", "<eos>"]
    return specials + sorted(words - set(specials))
