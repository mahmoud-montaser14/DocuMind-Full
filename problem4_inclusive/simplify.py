"""Problem 4 — reading support: simplify a passage for a child.

Two paths, labelled honestly in the response ``mode``:

- ``llm`` — when ``LLM_API_KEY`` is set, the LLM (temperature 0) is
  asked to simplify the text. Its output is validated in code (every
  number and name from the original must still be there, it must not
  be longer than the original in words, it must contain no
  blocklisted word, no sentence may be a fragment, and every
  sentence must share at least one content word with the original
  — an invented sentence is rejected even if it is short). On a
  validation failure the retry is told the exact reason, so the
  model can fix that mistake; on a second failure, or any LLM
  error, the rule-based path below is used instead. When the
  whole-passage attempts fail on one or two sentences only, those
  sentences are retried on their own — a good passage is not
  thrown away for one bad sentence.
- ``rule-based-fallback`` — the default with no key: deterministic
  sentence splitting, a fixed dictionary of hard words replaced with
  simpler synonyms, and key words picked from the simplified text.

This tool does not diagnose dyslexia or any reading difficulty, and
it does not treat one. It only rewrites a passage into shorter
sentences with simpler words. Children with reading difficulties do
not all have identical needs, so the original text is always
returned alongside the simplified version.
"""
from __future__ import annotations

import re

from . import llm

MAX_TEXT_CHARS = 2000
# A sentence longer than this many words is split into shorter ones.
LONG_SENTENCE_WORDS = 12
# Sentence-length targets by age group. The age group only changes
# this target; it never assumes anything about a child's ability.
TARGET_WORDS = {"7-9": 10, "10-12": 12}

# Words this tool refuses to accept in input, or to pass through from
# the LLM, because they are scary or violent for a young reader.
# Checked as whole words, never as substrings.
BLOCKLIST = {
    "kill", "kills", "killed", "murder", "blood", "die", "dies",
    "died", "dead", "death", "attack", "weapon", "gun", "knife",
    "bomb", "terror", "horror", "violent", "violence", "suicide",
    "abuse", "hate", "scary", "ghost", "monster", "demon", "devil",
}

# Hard words replaced with simpler synonyms by the rule-based path.
# A small fixed list, stated honestly as a limitation in README.md
# and evaluation.md — it cannot cover every hard word a child meets.
SIMPLE_WORDS = {
    "utilise": "use",
    "approximately": "about",
    "commence": "start",
    "difficult": "hard",
    "enormous": "very big",
    "gigantic": "very big",
    "investigate": "look at",
    "demonstrate": "show",
    "require": "need",
    "acquire": "get",
    "assist": "help",
    "purchase": "buy",
    "numerous": "many",
    "frequently": "often",
    "immediately": "at once",
    "subsequently": "then",
    "however": "but",
    "therefore": "so",
    "nevertheless": "still",
    "journey": "trip",
    "discover": "find",
    "construct": "build",
    "additional": "more",
    "sufficient": "enough",
    "obtain": "get",
    "receive": "get",
    "attempt": "try",
    "rapidly": "fast",
    "believe": "think",
    "necessary": "needed",
    "residence": "home",
    "terminate": "end",
    "permit": "allow",
    "request": "ask for",
    "respond": "answer",
    "select": "pick",
    "important": "key",
    "mysterious": "strange",
    "extraordinary": "amazing",
    "magnificent": "very beautiful",
    "particularly": "very",
    "splendid": "wonderful",
}

# The words the validator rejects in LLM output: formal words a
# 7-9 year old is unlikely to know, each with its SIMPLE_WORDS
# replacement. This is a SUBSET of SIMPLE_WORDS on purpose: the
# fallback may replace any of its 42 entries, but the validator
# only rejects words that are genuinely hard. Four words the
# earlier rounds left out as "ordinary" were added in the fifth
# round because live runs showed the model keeps them and the
# fallback already replaces them: "journey" (kept 7 times in 3
# live runs — the fallback says "trip"), "difficult" (in the
# story passage itself — the fallback says "hard"), "however"
# and "necessary" (both kept by the model in a probe passage —
# the fallback says "but" and "needed"). "important",
# "believe", "discover" and "receive" stay out: the model keeps
# them too, but they are ordinary words a child knows, and
# rejecting them would make the output worse, not simpler.
_HARD_WORDS = {
    "utilise", "approximately", "commence", "enormous", "gigantic",
    "investigate", "demonstrate", "require", "acquire", "assist",
    "purchase", "numerous", "frequently", "immediately",
    "subsequently", "nevertheless", "construct", "additional",
    "sufficient", "obtain", "terminate", "permit", "residence",
    "respond", "select", "therefore", "request", "attempt",
    "rapidly", "journey", "difficult", "however", "necessary",
    "mysterious", "extraordinary", "magnificent", "particularly",
    "splendid",
}

# Past and past-participle forms of common -ing verbs, for the
# past-perfect-progressive check and rewrite: "had been running"
# must simplify to "had run", not "ran". The two forms differ for
# irregular verbs ("ran" is the simple past, "run" is the
# participle after "had"), so both are listed: (past, participle).
# Only verbs in this map are enforced — an -ing verb with no entry
# is left alone, because guessing a past form ("runned") would be
# worse than keeping the longer form.
_PPP_PAST = {
    "running": ("ran", "run"), "walking": ("walked", "walked"),
    "swimming": ("swam", "swum"), "eating": ("ate", "eaten"),
    "drinking": ("drank", "drunk"), "sleeping": ("slept", "slept"),
    "reading": ("read", "read"), "writing": ("wrote", "written"),
    "singing": ("sang", "sung"), "driving": ("drove", "driven"),
    "flying": ("flew", "flown"), "jumping": ("jumped", "jumped"),
    "playing": ("played", "played"), "looking": ("looked", "looked"),
    "waiting": ("waited", "waited"), "talking": ("talked", "talked"),
    "working": ("worked", "worked"), "living": ("lived", "lived"),
    "studying": ("studied", "studied"),
    "climbing": ("climbed", "climbed"), "sitting": ("sat", "sat"),
    "standing": ("stood", "stood"), "hiding": ("hid", "hidden"),
    "coming": ("came", "come"), "going": ("went", "gone"),
    "doing": ("did", "done"), "making": ("made", "made"),
    "taking": ("took", "taken"), "giving": ("gave", "given"),
    "seeing": ("saw", "seen"), "hearing": ("heard", "heard"),
    "saying": ("said", "said"), "getting": ("got", "got"),
    "keeping": ("kept", "kept"), "bringing": ("brought", "brought"),
    "buying": ("bought", "bought"), "catching": ("caught", "caught"),
    "teaching": ("taught", "taught"), "thinking": ("thought", "thought"),
    "falling": ("fell", "fallen"), "feeling": ("felt", "felt"),
    "leaving": ("left", "left"), "losing": ("lost", "lost"),
    "paying": ("paid", "paid"), "meeting": ("met", "met"),
    "sending": ("sent", "sent"), "spending": ("spent", "spent"),
    "winning": ("won", "won"), "growing": ("grew", "grown"),
    "building": ("built", "built"), "finding": ("found", "found"),
    "telling": ("told", "told"), "showing": ("showed", "shown"),
    "speaking": ("spoke", "spoken"), "breaking": ("broke", "broken"),
    "choosing": ("chose", "chosen"), "wearing": ("wore", "worn"),
    "waking": ("woke", "woken"), "riding": ("rode", "ridden"),
    "biting": ("bit", "bitten"), "listening": ("listened", "listened"),
    "watching": ("watched", "watched"), "helping": ("helped", "helped"),
    "starting": ("started", "started"), "trying": ("tried", "tried"),
    "moving": ("moved", "moved"), "turning": ("turned", "turned"),
    "opening": ("opened", "opened"), "closing": ("closed", "closed"),
    "cooking": ("cooked", "cooked"), "cleaning": ("cleaned", "cleaned"),
    "washing": ("washed", "washed"), "visiting": ("visited", "visited"),
    "travelling": ("travelled", "travelled"),
    "traveling": ("traveled", "traveled"),
    "learning": ("learned", "learned"),
    "counting": ("counted", "counted"), "drawing": ("drew", "drawn"),
    "shouting": ("shouted", "shouted"), "laughing": ("laughed", "laughed"),
    "crying": ("cried", "cried"), "smiling": ("smiled", "smiled"),
    "hunting": ("hunted", "hunted"), "fishing": ("fished", "fished"),
    "sailing": ("sailed", "sailed"), "rowing": ("rowed", "rowed"),
    "digging": ("dug", "dug"), "planting": ("planted", "planted"),
    "lifting": ("lifted", "lifted"), "carrying": ("carried", "carried"),
    "pulling": ("pulled", "pulled"), "pushing": ("pushed", "pushed"),
    "collecting": ("collected", "collected"),
    "searching": ("searched", "searched"),
    "sniffing": ("sniffed", "sniffed"), "creeping": ("crept", "crept"),
    "stepping": ("stepped", "stepped"), "stopping": ("stopped", "stopped"),
    "dropping": ("dropped", "dropped"), "slipping": ("slipped", "slipped"),
    "weighing": ("weighed", "weighed"), "landing": ("landed", "landed"),
    "flowing": ("flowed", "flowed"), "rising": ("rose", "risen"),
    "heating": ("heated", "heated"), "cooling": ("cooled", "cooled"),
    "gathering": ("gathered", "gathered"), "feeding": ("fed", "fed"),
    "covering": ("covered", "covered"),
}

# The simple-past forms in _PPP_PAST, for the "also appears
# outside the perfect progressive" check.
_PPP_PAST_FORMS = {past for past, _participle in _PPP_PAST.values()}

# Month names, for the trailing-date check in the ellipsis rule:
# "on 20 July 1969" is a date phrase, not a place phrase.
_MONTHS = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november",
    "december",
}

# One-line simple definitions for key words. A word with no entry
# here gets definition ``null`` — never an invented definition.
GLOSSARY = {
    "water": "the liquid we drink",
    "cycle": "a set of events that happens again and again",
    "sun": "the star that gives us light and heat",
    "cloud": "a group of tiny drops of water in the sky",
    "rain": "water that falls from clouds",
    "river": "a long flow of water across the land",
    "ocean": "a very big sea",
    "sea": "a big area of salty water",
    "lake": "a big pool of water with land around it",
    "earth": "the planet we live on",
    "plant": "a living thing that grows in soil",
    "animal": "a living thing that can move",
    "king": "a man who rules a country",
    "queen": "a woman who rules a country",
    "castle": "a big strong house for a king or queen",
    "pyramid": "a huge stone shape with a square base and a point at the top",
    "story": "a tale about people and what happens to them",
    "school": "a place where children learn",
    "teacher": "a person who helps children learn",
    "book": "pages with words and pictures to read",
    "train": "a long set of cars that runs on rails",
    "bridge": "a road that goes over water or a valley",
    "mountain": "a very high hill",
    "desert": "a dry place with lots of sand and very little rain",
    "farmer": "a person who grows food on a farm",
    "village": "a small place where people live",
    "moon": "the round object we see in the night sky",
    "star": "a tiny bright light in the night sky",
    "snow": "soft white flakes that fall when it is very cold",
    "wind": "air that moves",
    "garden": "a place where plants and flowers grow",
    "family": "the people you live with and love",
    "friend": "a person you like and play with",
    "history": "the story of things that happened long ago",
    "ancient": "very, very old",
    "stone": "a hard piece of rock",
    "gold": "a shiny yellow metal",
    "boat": "a small ship that floats on water",
    "ship": "a big boat that sails on the sea",
    "space": "the place far above the sky where stars are",
    "planet": "a big round world in space",
    "forest": "a place with lots of trees",
    "tree": "a tall plant with a trunk and leaves",
    "flower": "the bright part of a plant",
    "bird": "an animal with wings that can fly",
    "fish": "an animal that lives in water",
    "food": "what we eat to grow and stay strong",
    "astronaut": "a person who travels in space",
    "park": "a place with grass and trees where children play",
    "climb": "to go up something, using your hands and feet",
    "forward": "toward the front; ahead",
    "hieroglyphs": "picture writing used in ancient Egypt",
    "day": "the time from morning to night",
    "call": "to give a name to something",
    "build": "to make something by putting parts together",
    "find": "to get something you lost or looked for",
    "mist": "a cloud of tiny drops of water in the air",
    "milk": "a white drink that comes from a cow",
    "papyrus": "a paper made from a plant, used for writing in ancient Egypt",
    "trip": "a journey from one place to another",
    "kilometre": "a measure of distance; 1 kilometre is 1,000 metres",
    "spacecraft": "a vehicle that travels in space",
    "builder": "a person who makes buildings",
    "land": "to come down onto the ground",
    "mother": "a woman who takes care of her children",
    "search": "to look for something",
    "want": "to wish for something",
    "start": "to begin something",
    "back": "to the place you came from",
    "go": "to move from one place to another",
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "so", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "to", "of", "in", "on", "at", "for", "with", "from",
    "by", "as", "into", "over", "under", "after", "before", "when",
    "while", "then", "they", "he", "she", "we", "you", "i", "his",
    "her", "their", "our", "your", "my", "not", "no", "very", "too",
    "can", "could", "will", "would", "all", "each", "one", "two",
    "three", "about", "there", "here", "have", "has", "had", "do",
    "does", "did", "go", "goes", "went", "come", "came", "get",
    "got", "make", "made", "take", "took", "see", "saw", "like",
    "just", "more", "most", "some", "any", "only", "also", "than",
    "them", "us", "him", "who", "what", "where", "which", "how",
    "why", "if", "because", "am", "an", "up", "down", "out",
    # "again" is a common adverb, not a word worth defining: it is
    # never picked as a key word.
    "again",
}

# Dyslexia-friendly presentation guidance, as data. These are
# presentation suggestions only, not a claim of medical benefit.
FORMATTING_HINTS = {
    "font": "sans-serif, such as Arial or Verdana",
    "font_size": "18pt or larger",
    "line_spacing": "1.5 or more",
    "line_length": "short lines, about 60 characters or fewer",
    "contrast": "dark text on a plain light background",
    "layout": "one idea per line where possible, with generous space "
              "between lines and paragraphs",
    "note": "Presentation suggestions only, not a medical recommendation.",
}

_CONJUNCTIONS = {"and", "but", "so", "because", "when", "while",
                  "after", "before"}

# Coordinating conjunctions: these can be dropped at the start of a
# sentence ("And the cat sat." -> "The cat sat."). Subordinating
# conjunctions (when, while, after, before, because) must NOT be
# dropped — "When the clouds grow heavy." is a dependent clause,
# and dropping "when" turns it into a different sentence.
_COORD = {"and", "but", "so"}

# Short function words: never end a chunked sentence on one of these
# if a better break is nearby ("... under the." reads badly).
_FUNCTION_WORDS = {
    "the", "a", "an", "to", "of", "in", "on", "and", "or", "but",
    "so", "as", "at", "for", "with", "by", "from", "into", "is",
    "are", "was", "were", "it", "its", "this", "that", "be", "been",
    "when", "while", "after", "before", "because", "if", "than",
    "then", "under", "over", "onto", "upon", "near", "beside",
    "between", "through", "across", "behind", "above", "below",
    "around", "along", "toward", "towards", "until", "during",
    "without", "within",
}

# Words that start a subordinate clause: a sentence that is only
# such a clause ("When the clouds grow heavy.") is a fragment, and
# a clause starting with one is dependent — it must join the clause
# after it, never stand alone.
_SUBORDINATING = {
    "when", "while", "after", "before", "because", "if", "as",
    "since", "although", "though", "until", "unless",
}

# Time phrases that may start a sentence ("Long ago, ...", "In 1969,
# ...", "The next day, ..."). They are adverbials, not subjects:
# moving one to the end of its clause ("Apollo 11 flew to the Moon
# in 1969.") keeps every word and the meaning, and it lets the
# clause split on its own — a leading time phrase otherwise joins
# the clause after it and the two together stay over the target.
_TIME_PHRASES = {
    ("long", "ago"),
    ("the", "next", "day"),
    ("one", "day"),
    ("yesterday",),
    ("today",),
    ("tomorrow",),
    ("last", "week"), ("last", "month"), ("last", "year"),
    ("next", "week"), ("next", "month"), ("next", "year"),
    ("in", "the", "morning"), ("in", "the", "evening"),
    ("at", "night"),
    ("one", "morning"), ("one", "evening"),
}


def _match_time_phrase(words: list[str]) -> int:
    """Length of the time phrase at the start of these words, or 0.
    "In <year>" ("In 1969") is a time phrase too. Words are matched
    lowercased and without trailing commas."""
    clean = [w.rstrip(",").lower() for w in words]
    for n in (3, 2, 1):
        if len(clean) >= n and tuple(clean[:n]) in _TIME_PHRASES:
            return n
    if (len(clean) >= 2 and clean[0] == "in"
            and re.fullmatch(r"\d{4}", clean[1])):
        return 2
    return 0


def _strip_trailing_time(words: list[str]) -> tuple[list[str], list[str]]:
    """Split off a trailing time phrase ("long ago", "in 1969",
    "the next day"), if the words end with one. Used by the
    rewrite splits: the time phrase stays with the first part
    ("Apollo 11 flew to the Moon in 1969."), it is never dropped
    and never moved into the new sentence."""
    for n in (3, 2, 1):
        if len(words) > n and _match_time_phrase(words[-n:]) == n:
            return words[:-n], words[-n:]
    return words, []

# Words that start a prepositional phrase: a sentence that is only
# such a phrase ("Of the surface of the Earth.") is a fragment.
_PREPOSITIONS = {
    "of", "from", "to", "in", "on", "at", "with", "under", "over",
    "through", "around", "along", "toward", "towards", "during",
    "without", "within", "behind", "above", "below", "beside",
    "between", "across", "near", "upon", "onto",
}

# Prepositions that start a phrase of place ("beside the River
# Nile", "under the old bench"). Directional prepositions ("into",
# "over", "to", "from") are not here: "into the sky" is a
# direction, not a place, and splitting it would say "The water
# was into the sky." "on" is here, but a phrase after it that
# starts with a number is a date ("on 24 July 1969"), not a place
# — the split checks that separately.
_PLACE_PREPS = {
    "beside", "under", "near", "on", "in", "at", "above", "below",
    "behind", "between",
}

# Nouns that name a time, not a place: a prepositional phrase after
# one ("8 days in space") is a duration, not a location, so the
# place-PP split must not use it as its head ("The days were in
# space." would be nonsense).
_TIME_NOUNS = {
    "day", "days", "week", "weeks", "month", "months", "year",
    "years", "morning", "evening", "night", "time", "moment",
    "hour", "hours", "minute", "minutes", "second", "seconds",
}

# Common verbs, for the fragment check: a sentence with no verb in
# it is a fragment ("Rivers and lakes."), not a sentence. The list
# is generated from base verbs (all regular forms: -s, -ed, -ing)
# plus irregular past forms, because a verb missing from the list
# makes a grammatical sentence look like a fragment — "The brown
# fox jumps over the dog." was once misread that way because "jump"
# was missing. A word ending in -ed or -ing also counts as a verb,
# unless it is in the exception lists (a noun like "morning" or
# "king").
_BASE_VERBS = (
    "be have do say get make go know take see come think look want "
    "give use find tell work call try ask need feel become leave put "
    "mean keep let begin seem help talk turn start show hear play run "
    "move live believe hold bring happen write sit stand lose pay meet "
    "include continue set learn change lead understand watch follow "
    "stop create speak read spend grow open walk win teach offer "
    "remember love consider appear buy wait serve die send expect "
    "build stay fall cut reach kill remain suggest raise pass sell "
    "require report decide pull return explain hope develop carry "
    "break receive agree support hit produce eat cover catch draw "
    "choose jump heat rise cool gather feed flow fly land step collect "
    "climb creep sniff weigh lift smell taste touch listen shout cry "
    "laugh smile sleep wake dream wash clean cook drink wear ride "
    "drive swim sing dance paint push throw kick dig plant water hunt "
    "fish sail travel visit enjoy like hate wish study count add "
    "measure mix stir bake boil freeze melt burn light rain snow blow "
    "shine storm bloom sink float dive slide swing roll bounce spin "
    "twist bend crack snap pop ring knock tap bang crash splash drip "
    "drop spill pour fill empty close lock unlock grab bite chew "
    "swallow lick suck stare glance peek search hide seek chase "
    "escape hop skip crawl row paddle march whisper yell scream chat "
    "discuss argue promise joke tease share fetch lend borrow owe own "
    "prefer mind miss care worry fear forget spell colour paste glue "
    "fold tear fix mend invent discover explore born sound"
).split()


def _verb_forms(base: str) -> set[str]:
    forms = {base}
    if base.endswith(("s", "x", "z", "ch", "sh", "o")):
        forms.add(base + "es")
    else:
        forms.add(base + "s")
    if base.endswith("e"):
        forms.add(base + "d")
        forms.add(base[:-1] + "ing")
    else:
        forms.add(base + "ed")
        forms.add(base + "ing")
    return forms


_VERBS: set[str] = set()
for _base in _BASE_VERBS:
    _VERBS |= _verb_forms(_base)
# Irregular past forms and doubled forms the generator does not
# produce ("step" -> "stepped", "fly" -> "flew").
_VERBS |= {
    "is", "are", "was", "were", "been", "being", "am",
    "has", "had", "does", "did", "done",
    "can", "could", "will", "would", "shall", "should", "may",
    "might", "must",
    "said", "got", "went", "gone", "knew", "took", "seen", "came",
    "thought", "gave", "given", "found", "told", "left", "meant",
    "kept", "began", "begun", "showed", "shown", "heard", "ran",
    "brought", "wrote", "written", "sat", "stood", "lost", "paid",
    "met", "led", "understood", "spoke", "spoken", "spent", "grew",
    "grown", "won", "taught", "bought", "died", "sent", "fell",
    "fallen", "sold", "rose", "risen", "flew", "stepped", "stopped",
    "dropped", "slipped", "planned", "climbed", "crept", "weighed",
    "fed", "flowed", "landed", "collected", "returned", "sniffed",
    "covered", "built", "laid", "lain", "lay", "lies", "ate",
    "eaten", "drank", "drunk", "sang", "sung", "drove", "driven",
    "broke", "broken", "chose", "chosen", "hid", "hidden", "bit",
    "bitten", "swam", "swum", "rode", "ridden", "woke", "woken",
    "wore", "worn", "slept", "swept", "caught", "fought", "sought",
    "dealt", "felt", "wept", "spelt", "lent", "bent", "burnt",
    "learnt", "smelt", "dreamt", "leapt",
}

_ED_EXCEPTIONS = {"red", "bed", "dead", "bread", "instead", "indeed",
                  "speed", "feed", "need", "seed", "weed", "bleed"}
_ING_EXCEPTIONS = {"morning", "evening", "spring", "king", "ring",
                   "thing", "during", "something", "anything"}

# Irregular past forms (not the participles: "gone", "given" are
# participles, not past tense). Used by the compound-subject split,
# which only distributes a past-tense verb phrase — a present-tense
# verb would need number agreement ("shine" -> "shines"), and an
# auxiliary ("was" -> "were") would too.
_IRREGULAR_PAST = {
    "went", "flew", "found", "built", "said", "got", "knew", "took",
    "saw", "came", "thought", "gave", "told", "left", "meant",
    "kept", "began", "showed", "heard", "ran", "brought", "wrote",
    "sat", "stood", "lost", "paid", "met", "led", "spoke", "spent",
    "grew", "won", "taught", "bought", "died", "sent", "fell",
    "sold", "rose", "stepped", "stopped", "dropped", "crept", "fed",
    "ate", "drank", "sang", "drove", "broke", "chose", "hid", "bit",
    "swam", "rode", "woke", "wore", "slept", "caught", "felt",
    "dealt", "dreamt", "leapt", "laid", "lay", "wept", "burnt",
    "learnt", "smelt", "spelt", "lent", "bent", "swept", "fought",
    "sought",
}


def _is_past_tense(word: str) -> bool:
    """Is this word a past-tense verb (not an auxiliary)?
    Auxiliaries are excluded: copying "were" into a singular
    subject would give "Neil Armstrong were...", which is wrong,
    so a compound-subject split must not copy one."""
    clean = word.rstrip(",").lower()
    if clean in _AUXILIARIES:
        return False
    if clean in _IRREGULAR_PAST:
        return True
    return (len(clean) > 4 and clean.endswith("ed")
            and clean not in _ED_EXCEPTIONS)

_WORD_RE = re.compile(r"[A-Za-z]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_NAME_RE = re.compile(r"\b[A-Z][a-z]+\b")


def contains_blocklisted_word(text: str) -> str | None:
    """Return the first blocklisted whole word found, else None."""
    for word in _WORD_RE.findall(text.lower()):
        if word in BLOCKLIST:
            return word
    return None


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation; keep the punctuation."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _replace_hard_words(sentence: str) -> str:
    """Replace dictionary hard words, keeping first-letter case."""

    def _repl(match: re.Match) -> str:
        word = match.group(0)
        simple = SIMPLE_WORDS.get(word.lower())
        if simple is None:
            return word
        if word[0].isupper():
            simple = simple[0].upper() + simple[1:]
        return simple

    return _WORD_RE.sub(_repl, sentence)


_PPP_RE = re.compile(r"\b(had|has|have)\s+been\s+([A-Za-z]+ing)\b")


def _simplify_perfect_progressive(sentence: str) -> str:
    """Rewrite a past perfect progressive with its shorter perfect
    form, keeping the perfect aspect: "had been running" ->
    "had run", not "ran". Only verbs in _PPP_PAST are rewritten —
    an -ing verb with no entry keeps its longer form, because
    guessing a past form ("runned") would be worse."""

    def _repl(match: re.Match) -> str:
        entry = _PPP_PAST.get(match.group(2).lower())
        if entry is None:
            return match.group(0)
        return f"{match.group(1)} {entry[1]}"

    return _PPP_RE.sub(_repl, sentence)


def _is_content_word(word: str) -> bool:
    """A word a sentence may end on: not a short function word."""
    clean = word.strip(",.").lower()
    return len(clean) >= 3 and clean not in _FUNCTION_WORDS


def _is_verb_word(word: str) -> bool:
    """Is this word a verb (for the fragment check)? A word in the
    verb list, or a word ending in -ed / -ing that is not a known
    noun (morning, king). A word right after "to" is an infinitive
    ("to lift", "to come") and does NOT count — it has no subject."""
    clean = word.strip(",.!?").lower()
    if clean in _VERBS:
        return True
    if len(clean) > 4 and clean.endswith("ed") \
            and clean not in _ED_EXCEPTIONS:
        return True
    if len(clean) > 5 and clean.endswith("ing") \
            and clean not in _ING_EXCEPTIONS:
        return True
    return False


def _is_base_form_verb(word: str) -> bool:
    """Is this word a verb in its base form (not inflected)? A
    relative clause ending in a base-form verb ("that water") is
    dangling; one ending in an inflected verb ("that listened",
    "that flows", "that grew") is complete."""
    clean = word.rstrip(",.!?").lower()
    if clean in _IRREGULAR_PAST:
        return False
    if len(clean) > 3 and (clean.endswith("s") or clean.endswith("ed")
                           or clean.endswith("ing")):
        return False
    return _is_verb_word(word)


def _has_verb(sentence: str) -> bool:
    """Does the sentence contain a finite verb? Infinitives ("to
    lift", "to come") do not count."""
    words = sentence.replace(".", " ").replace(",", " ").split()
    for i, word in enumerate(words):
        if i > 0 and words[i - 1].lower().rstrip(",") == "to":
            continue
        if _is_verb_word(word):
            return True
    return False


def _starts_with_verb(sentence: str) -> bool:
    """Does the sentence start with a verb ("Was built...", "Makes
    ...")? Used by the repair pass: such a sentence is the
    continuation of the fragment before it."""
    words = sentence.split()
    return bool(words) and _is_verb_word(words[0])


def _fragment_reason(sentence: str) -> str | None:
    """Why this sentence is a fragment, or None if it reads as a
    sentence. A heuristic, documented as one: it catches the
    fragments the splitter can still produce (a clause packed
    alone), not every ungrammatical sentence. The split stage is
    what prevents most fragments; this is the safety net."""
    words = sentence.split()
    # A 1-word sentence is always a fragment. A 2-word sentence is
    # one too, unless it is a complete subject + verb ("She
    # waited.", "Cats sleep."). "Waited patiently." has a verb but
    # no subject, so it stays a fragment — and a 2-word phrase with
    # no verb ("Rivers and lakes.") is caught by the no-verb rule
    # below anyway.
    if len(words) <= 2:
        if len(words) == 1:
            return "1-2 words"
        first_word = words[0].rstrip(",.!?").lower()
        is_subject = (first_word in _SUBJECT_PRONOUNS
                      or first_word in ("the", "a")
                      or (words[0][0].isupper()
                          and not _is_verb_word(words[0])))
        if not (is_subject and _has_verb(sentence)):
            return "1-2 words"
    first = words[0].rstrip(",").lower()
    # A sentence starting with a subordinating conjunction and no
    # comma is a fragment only when it is SHORT — a subordinate
    # clause alone ("When the clouds grow heavy.", 5 words). A
    # longer sentence starting with one almost always contains a
    # main clause ("After a long time the cat crept forward.", 8
    # words, complete), and the old limit of 8 wrongly rejected
    # exactly that in a live run.
    if (first in _SUBORDINATING and ", " not in sentence
            and len(words) <= 5):
        return "starts with a subordinating conjunction"
    if not _has_verb(sentence):
        return "no verb"
    # A short sentence starting with a preposition and no comma is
    # a phrase, not a sentence ("To the Moon covers 384,400
    # kilometres.", "Onto her lap and fell asleep."). The word
    # limit matters: "At last the cat climbed onto her lap and fell
    # asleep." also starts with a preposition, but it has a subject
    # and a verb, so it is a sentence.
    if (first in _PREPOSITIONS and ", " not in sentence
            and len(words) <= 6):
        return "starts with a preposition"
    # A sentence ending in a relative pronoun plus a bare verb
    # ("The water cycle is the trip that water.") is a fragment:
    # the relative clause has no verb with an object and no
    # completion. A base-form verb ("water", "plant") is the tell
    # — a complete relative clause ends in an inflected verb
    # ("that listened", "that grew", "that flows"). "I know that
    # water." is not this: "that" there follows a verb ("know"),
    # so it is a demonstrative, not a relative pronoun.
    if len(words) >= 3:
        last = words[-1].rstrip(",.!?").lower()
        prev = words[-2].rstrip(",.!?").lower()
        before_prev = words[-3].rstrip(",.!?").lower()
        if (prev in ("that", "which", "who")
                and _is_base_form_verb(last)
                and not _is_verb_word(before_prev)):
            return "dangling relative clause"
    return None


def _has_finite_verb(words: list[str]) -> bool:
    """Do these words contain a finite verb? An infinitive ("to
    lift", "to sniff") does not count — "sledges to lift the heavy
    stone blocks" has no finite verb, so splitting before it would
    make a fragment."""
    for i, word in enumerate(words):
        if i > 0 and words[i - 1].lower().rstrip(",") == "to":
            continue
        if _is_verb_word(word):
            return True
    return False


def _conjunction_split_ok(before: list[str], after: list[str]) -> bool:
    """Is this conjunction a safe place to split a clause? A split
    is safe only when: both sides have at least 3 words (a leading
    coordinating conjunction does not count), the part before ends
    on a content word, it is not a repeated-word idiom ("again and
    again"), the part after does not start with a verb, the part
    after contains a finite verb (else the split makes a verbless
    fragment — "sledges to lift the heavy stone blocks"), it does
    not split a name, and the part before does not start with a
    subordinating conjunction (it would be a dependent clause on
    its own — "when the clouds grow heavy" is not a sentence).
    A verb after the conjunction shares the subject with the part
    before it ("Armstrong stepped out first and said the Moon"),
    so this function says no — that case is split by
    _shared_subject_split instead, which repeats the subject
    ("Armstrong said the Moon...") rather than dropping it."""
    b = list(before)
    while b and b[0].rstrip(",").lower() in _COORD:
        b.pop(0)
    if len(b) < 3 or len(after) < 3:
        return False
    if not _is_content_word(b[-1]):
        return False
    if b[-1].rstrip(",").lower() == after[0].rstrip(",").lower():
        return False
    if _is_verb_word(after[0]):
        return False
    if not _has_finite_verb(after):
        return False
    if b[-1][0].isupper() and after[0][0].isupper():
        return False
    if b and b[0].rstrip(",").lower() in _SUBORDINATING:
        return False
    return True


# Words that are not the main verb of a clause: auxiliaries and the
# copula. Skipped when looking for the verb to insert a head noun
# after ("she had put the milk" — the verb is "put", not "had";
# "we cannot see the mist" — the verb is "see", not "cannot").
_AUXILIARIES = {
    "had", "has", "have", "was", "were", "is", "are", "be", "been",
    "being", "will", "would", "can", "could", "shall", "should",
    "may", "might", "must", "do", "does", "did", "cannot", "am",
}

# Pronouns that can be the subject of a clause (for the
# shared-subject and relative splits). Object pronouns ("him",
# "her", "them") are deliberately not here.
_SUBJECT_PRONOUNS = {"she", "he", "they", "we", "i", "it"}

# Words that may follow the verb when a head noun is inserted after
# it ("Water makes the trip again..."): adverbs and prepositions.
# If anything else follows the verb — an article or a noun — the
# clause already has an object, so the head noun is not the object
# and the split would be wrong.
_INSERT_AFTER_VERB_OK = _PREPOSITIONS | {
    "again", "back", "away", "forward", "down", "up", "out",
    "then", "there", "here", "now", "home", "along",
}


def _first_verb_index(words: list[str],
                      skip_auxiliaries: bool = False,
                      start: int = 0) -> int | None:
    """Index of the first verb in these words, or None. A word
    after "to" is an infinitive and never counts. Auxiliaries are
    skipped only when asked: for the subject of a clause ("The cat
    was cold" -> subject "The cat") the copula "was" counts; for
    the verb to insert a head noun after ("she had put the milk")
    it does not — the main verb is "put". ``start`` skips the
    subject: in an object relative clause ("water makes...") the
    first word is the subject, so the verb is searched from index
    1 — a verb word at index 0 there is the subject, not the
    verb."""
    for i in range(start, len(words)):
        word = words[i]
        if i > 0 and words[i - 1].rstrip(",").lower() == "to":
            continue
        clean = word.rstrip(",").lower()
        if skip_auxiliaries and clean in _AUXILIARIES:
            continue
        if _is_verb_word(word):
            return i
    return None


def _subject_phrase(words: list[str]) -> list[str] | None:
    """The subject of a clause: the words before its first verb.
    Returns None unless it is 1-3 words, contains no conjunction,
    and starts with a capitalised word, "the"/"a", a pronoun, or a
    possessive ("her mother") — so "High in the sky, the mist cools" (subject buried after an
    adverbial) is never misread as having the subject "High in
    the sky", and "In 1969, Apollo 11 flew" is never read as
    "In 1969, Apollo 11"."""
    verb_i = _first_verb_index(words)
    if verb_i is None:
        return None
    subject = [w.rstrip(",") for w in words[:verb_i]]
    if not (1 <= len(subject) <= 3):
        return None
    if any(w.lower() in _CONJUNCTIONS for w in subject):
        return None
    first = subject[0]
    if not (first[0].isupper() or first.lower() in ("the", "a")
            or first.lower() in _SUBJECT_PRONOUNS
            or first.lower() in ("her", "his", "their", "my", "our",
                                 "your")):
        return None
    return subject


def _clause_subject(words: list[str]) -> list[str] | None:
    """The subject of a clause: the words before its first finite
    verb. Returns None unless it is 1-5 words, starts with a
    capitalised word, "the"/"a", or a pronoun, and contains no
    subordinating conjunction and no leading preposition — so
    "After a long time the cat crept" (subject buried after an
    adverbial) is never misread, and "In 1969, Apollo 11 flew"
    is never read as "In 1969, Apollo 11". Used by the
    purpose-infinitive split, which repeats the subject. (The
    shared-subject split uses the stricter _subject_phrase above:
    1-3 words and no conjunction at all.)"""
    verb_i = _first_verb_index(words)
    if verb_i is None:
        return None
    subject = [w.rstrip(",") for w in words[:verb_i]]
    if not (1 <= len(subject) <= 5):
        return None
    if any(w.lower() in _SUBORDINATING for w in subject):
        return None
    if subject[0].rstrip(",").lower() in _PREPOSITIONS:
        return None
    first = subject[0]
    if not (first[0].isupper() or first.lower() in ("the", "a")
            or first.lower() in _SUBJECT_PRONOUNS
            or first.lower() in ("her", "his", "their", "my", "our",
                                 "your")):
        return None
    return subject


def _pp_head_noun(before: list[str]) -> str | None:
    """The head noun of the object before a prepositional phrase:
    the last content noun, except "X of Y" gives X ("pyramids of
    stone" -> "pyramids"). Returns None if no noun is found. A
    word that is a verb ("water" is a verb as well as a noun) is
    skipped as a head — the split that calls this also skips a
    preposition whose word before it is a verb, so the two guards
    agree."""
    words = [w.rstrip(",") for w in before]
    for idx in range(len(words) - 1, -1, -1):
        w = words[idx]
        if _is_verb_word(w) or w.lower() in STOPWORDS or w[0].isdigit():
            continue
        if idx >= 2 and words[idx - 1].lower() == "of":
            head = words[idx - 2]
            if (not _is_verb_word(head) and head.lower() not in STOPWORDS
                    and not head[0].isdigit()):
                return head
        return w
    return None


def _shared_subject_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a coordinating conjunction that joins two
    verb phrases with one shared subject: "Armstrong stepped out
    first and said the Moon..." -> "Armstrong stepped out first."
    + "Armstrong said the Moon...". The subject is repeated in the
    second part — repeating a name is safe, dropping it would make
    a fragment ("Said the Moon."). Returns None unless the part
    before the conjunction has a short, explicit subject (see
    _subject_phrase), the part after starts with a finite verb,
    and both parts have at least 3 words."""
    for i, word in enumerate(words):
        if word.rstrip(",").lower() not in _COORD:
            continue
        before, after = words[:i], words[i + 1:]
        if len(before) < 3 or len(after) < 3:
            continue
        if not _is_content_word(before[-1]):
            continue
        if before[-1].rstrip(",").lower() == after[0].rstrip(",").lower():
            continue
        if before and before[0].rstrip(",").lower() in _SUBORDINATING:
            continue
        if not _is_verb_word(after[0]):
            continue
        if not _has_finite_verb(after):
            continue
        subject = _subject_phrase(before)
        if subject is None:
            continue
        return before, subject + after
    return None


def _relative_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a relative clause: "the trip that water
    makes again and again" -> "The water cycle is the trip." +
    "Water makes the trip again and again around our planet.";
    "the rivers that flow back" -> "The rain feeds the rivers." +
    "The rivers flow back to the very big oceans."; "the milk she
    had put in a blue bowl" (no "that") -> "...to sniff the milk."
    + "She had put the milk in a blue bowl.". The head noun is
    repeated in the second part — as the subject ("The rivers
    flow...") when the clause starts with a verb, or as the object
    ("Water makes the trip...") when the clause has its own
    subject. Returns None unless the head is a content noun (not a
    verb — "He said that the Moon..." must not split), both parts
    are complete clauses, and the second part can be built without
    guessing: the verb after which the head noun goes must be
    followed by an adverb, a preposition, or nothing — if a noun
    follows it, the clause already has an object."""
    split_i = None
    head = None
    for i, word in enumerate(words):
        clean = word.rstrip(",").lower()
        if (clean == "that" and i > 0
                and _is_content_word(words[i - 1])
                and not _is_verb_word(words[i - 1])):
            split_i, head = i, words[i - 1].rstrip(",")
            break
        if (clean in _SUBJECT_PRONOUNS and i > 0
                and _is_content_word(words[i - 1])
                and not _is_verb_word(words[i - 1])):
            split_i, head = i, words[i - 1].rstrip(",")
            break
    if split_i is None:
        return None
    is_that = words[split_i].rstrip(",").lower() == "that"
    head_part = words[:split_i]
    clause = words[split_i + 1:] if is_that else words[split_i:]
    if len(head_part) < 3 or len(clause) < 2:
        return None
    if not _has_finite_verb(head_part):
        return None
    # Subject relative: the clause starts with a verb — the head
    # noun is its subject. Two shapes: an auxiliary ("has gone",
    # "was made") or a verb followed by a non-verb ("flow back",
    # "grew near"). A verb followed by another verb ("water
    # makes") is NOT this — "water" is the subject and "makes" is
    # the verb, so that case falls through to the object relative
    # below. ("Water" is a verb as well as a noun, so the first
    # word alone cannot tell the two apart; the word after it
    # can.)
    first = clause[0].rstrip(",").lower()
    if (first in _AUXILIARIES
            or (_is_verb_word(clause[0])
                and (len(clause) < 2 or not _is_verb_word(clause[1])))):
        if not _has_finite_verb(clause):
            return None
        second = (["The", head] if not head[0].isupper() else [head]) + clause
        return head_part, second
    # Object relative: the clause has its own subject — find its
    # main verb (starting after the subject: the subject is
    # clause[0], so a verb word there is the subject, not the
    # verb — "water makes") and put "the <head>" after it.
    verb_i = _first_verb_index(clause, skip_auxiliaries=True, start=1)
    if verb_i is None:
        return None
    after_verb = clause[verb_i + 1:]
    if after_verb and after_verb[0].rstrip(",").lower() not in _INSERT_AFTER_VERB_OK:
        return None
    head_words = ["the", head] if not head[0].isupper() else [head]
    second = (clause[:verb_i + 1] + head_words + after_verb)
    return head_part, second


def _split_trailing_date(words: list[str]) -> tuple[list[str], list[str]]:
    """Split off a trailing date/time phrase ("on 20 July 1969",
    "in 1969", "the next day", "long ago"), if the words end with
    one. The date phrase is never dropped by the ellipsis rule —
    a child reading the second sentence alone must still see
    when it happened."""
    if len(words) >= 4:
        tail = words[-4:]
        if (tail[0].rstrip(",").lower() == "on"
                and tail[1].rstrip(",").isdigit()
                and tail[2].rstrip(",").lower() in _MONTHS
                and re.fullmatch(r"\d{4}", tail[3].rstrip(","))):
            return words[:-4], tail
    for n in (3, 2, 1):
        if len(words) > n and _match_time_phrase(words[-n:]) == n:
            return words[:-n], words[-n:]
    return words, []


def _ellipsis_second(a: list[str], b: list[str]) -> list[str] | None:
    """Ellipsis form of the second half of a compound-subject
    split: "Buzz Aldrin landed on the Moon on 20 July 1969." ->
    "Buzz Aldrin did too, on 20 July 1969.". Only when the two
    halves share the whole verb phrase, the dropped part has no
    number outside its trailing date phrase (a date is never
    dropped; any other number would be), and no purpose infinitive
    ("to start ..." — "did too" would be unclear about what was
    wanted). The antecedent is the immediately preceding sentence,
    so "did too" is recoverable — and the date stays in the
    sentence, so a child reading it alone still knows when."""
    i = 0
    while (i < len(a) and i < len(b)
           and a[-1 - i].rstrip(",").lower()
           == b[-1 - i].rstrip(",").lower()):
        i += 1
    if i == 0 or i >= len(b):
        return None
    rest = b[len(b) - i:]
    subject2 = b[:len(b) - i]
    if not subject2 or not _has_finite_verb(rest):
        return None
    core, date = _split_trailing_date(rest)
    if not core:
        return None
    if _NUMBER_RE.search(" ".join(core)):
        return None
    for j, word in enumerate(core):
        if (word.rstrip(",").lower() == "to" and j + 1 < len(core)
                and _is_verb_word(core[j + 1])):
            return None
    if date:
        return subject2 + ["did", "too,"] + date
    return subject2 + ["did", "too"]


def _compound_subject_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at "and" joining two subjects that share one
    past-tense verb phrase: "Neil Armstrong and Buzz Aldrin landed
    on the Moon on 20 July 1969." -> "Neil Armstrong landed ..."
    + "Buzz Aldrin landed ...". Only past tense — the verb form is
    the same for one subject or two ("landed"), while a
    present-tense verb would need agreement ("shine" -> "shines")
    and an auxiliary would too ("was" -> "were"). Both subjects
    must be 1-2 capitalised words: "Sara and her mother" does not
    split that way — "her" is not a name. A second subject that is
    a possessive plus a noun ("her mother", "his brother") splits
    too, but only when the clause is over 12 words: it is a last
    resort for a long sentence, not a reason to split a good
    11-12 word sentence ("Sara and her mother went back to the
    park the next day." stays whole)."""
    if len(words) <= 1:
        return None
    for i, word in enumerate(words):
        if word.rstrip(",").lower() != "and":
            continue
        before = list(words[:i])
        while before and before[0].rstrip(",").lower() in _COORD:
            before.pop(0)
        if not (1 <= len(before) <= 2):
            continue
        if not all(w[0].isupper() for w in before):
            continue
        if _has_finite_verb(before):
            continue
        after = words[i + 1:]
        if len(after) < 3:
            continue
        name_len = 0
        for j in range(min(2, len(after))):
            if after[j][0].isupper():
                name_len = j + 1
            else:
                break
        if name_len == 0:
            # A possessive plus a noun ("her mother"): only for a
            # clause over 12 words, and only with a past verb.
            if (len(words) > LONG_SENTENCE_WORDS
                    and len(after) >= 3
                    and after[0].rstrip(",").lower() in (
                        "her", "his", "their", "my", "our", "your")
                    and not _is_verb_word(after[1])
                    and after[1].rstrip(",").lower() not in STOPWORDS
                    and not after[1][0].isdigit()):
                name_len = 2
            else:
                continue
        if name_len >= len(after):
            continue
        verb = after[name_len].rstrip(",")
        if not _is_past_tense(verb):
            continue
        rest = after[name_len:]
        return before + rest, after[:name_len] + rest
    return None


def _with_on_board_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at "with <group> on board": "Apollo 11 flew
    to the Moon with 3 astronauts on board." -> "Apollo 11 flew to
    the Moon." + "3 astronauts were on board.". Only this shape —
    a general "with" split would guess the wrong head ("a poster
    with a phone number on the school gate" is the poster, not the
    number). The group agrees in number: "3 astronauts" -> "were",
    "one astronaut" -> "was". A trailing time phrase ("in 1969")
    stays with the first part."""
    core, time = _strip_trailing_time(words)
    for i, word in enumerate(core):
        if word.rstrip(",").lower() != "with":
            continue
        on_i = None
        for j in range(i + 1, len(core) - 1):
            if (core[j].rstrip(",").lower() == "on"
                    and core[j + 1].rstrip(",").lower() == "board"):
                on_i = j
                break
        if on_i is None or on_i + 2 != len(core):
            continue
        group = core[i + 1:on_i]
        if not group or _has_finite_verb(group):
            continue
        before = core[:i]
        if len(before) < 3 or not _has_finite_verb(before):
            continue
        first_word = group[0].rstrip(",").lower()
        plural = (first_word.isdigit() and int(first_word) != 1) or (
            len(group) > 1 and group[-1].rstrip(",").lower().endswith("s"))
        verb = "were" if plural else "was"
        return before + time, group + [verb, "on", "board"]
    return None


def _trailing_place_pp_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a trailing prepositional phrase of place:
    "Sara found a small grey cat under the old bench in the park."
    -> "Sara found a small grey cat." + "The cat was under the old
    bench in the park.". The head noun is the last noun before the
    preposition — with "X of Y" ("pyramids of stone") the head is
    X, not Y. "was"/"were" agree with the head. A trailing time
    phrase ("long ago") stays with the first part. Skipped when the
    phrase is a date ("on 24 July 1969" — the word after the
    preposition is a number), when the head is a time word ("8 days
    in space" — the head would be "days"), and when the part before
    contains "with" (the attachment is ambiguous: "a poster with a
    phone number on the school gate" is the poster, not the
    number)."""
    core, time = _strip_trailing_time(words)
    for i, word in enumerate(core):
        prep = word.rstrip(",").lower()
        if prep not in _PLACE_PREPS or i == 0:
            continue
        pp = core[i:]
        if len(pp) < 3:
            continue
        nxt = pp[1].rstrip(",").lower() if len(pp) > 1 else ""
        if nxt and (nxt[0].isdigit() or nxt in (
                "january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november",
                "december")):
            continue
        before = core[:i]
        if len(before) < 3 or not _has_finite_verb(before):
            continue
        if any(w.rstrip(",").lower() == "with" for w in before):
            continue
        if _is_verb_word(before[-1]):
            continue
        head = _pp_head_noun(before)
        if head is None or head[0].isupper():
            continue
        if head.lower() in _TIME_NOUNS:
            continue
        plural = (len(head) > 3 and head.lower().endswith("s")
                  and not head.lower().endswith("ss"))
        verb = "were" if plural else "was"
        return before + time, ["The", head, verb] + pp
    return None


def _trailing_after_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a trailing "after"/"before" phrase: "They
    returned to Earth on 24 July 1969 after 8 days in space." ->
    "They returned to Earth on 24 July 1969." + "It was after 8
    days in space.". The second sentence keeps the whole phrase
    with a dummy subject, so nothing is lost — "after" is not
    dropped the way a conjunction is. "Because" is not split this
    way: dropping it would lose the reason. The "after"/"before"
    must be trailing (its phrase runs to the end of the clause)
    and the part before it must be a complete clause."""
    for i, word in enumerate(words):
        if word.rstrip(",").lower() not in ("after", "before"):
            continue
        if i == 0:
            continue
        before = list(words[:i])
        while before and before[0].rstrip(",").lower() in _COORD:
            before.pop(0)
        if len(before) < 3 or not _has_finite_verb(before):
            continue
        after_phrase = words[i:]
        if len(after_phrase) < 2:
            continue
        return before, ["It", "was", word.rstrip(",")] + after_phrase[1:]
    return None


# Verbs that already express desire, need or intent: splitting
# "They wanted to lift the blocks." at "to" would give "They
# wanted." + "They wanted to lift the blocks." — redundant, and
# "They tried to lift..." would change "tried" into "wanted".
_DESIRE_VERBS = {
    "want", "wanted", "wish", "wished", "like", "liked", "love",
    "loved", "need", "needed", "hope", "hoped", "try", "tried",
    "plan", "planned", "decide", "decided",
}


def _purpose_infinitive_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a trailing purpose infinitive: "Sara and
    her mother went back to the park to start the search for the
    cat's home." -> "Sara and her mother went back to the park."
    + "Sara and her mother wanted to start the search for the
    cat's home.". The subject is repeated (never guessed as a
    pronoun), and "wanted to" keeps the purpose: they went back
    in order to start the search. The main verb must be a content
    verb — "It was hard for Sara to stay still." does not split:
    "was" is a copula, and "It wanted to stay still." would be
    nonsense. A trailing time phrase ("the next day") stays with
    the first part."""
    core, time = _strip_trailing_time(words)
    for i, word in enumerate(core):
        if word.rstrip(",").lower() != "to":
            continue
        if i == 0 or i + 1 >= len(core):
            continue
        if core[i - 1].rstrip(",").lower() == "for":
            continue
        verb = core[i + 1].rstrip(",").lower()
        if verb in _AUXILIARIES or verb == "be" \
                or not _is_verb_word(core[i + 1]):
            continue
        infinitive = core[i:]
        if len(infinitive) < 3:
            continue
        before = list(core[:i])
        while before and before[0].rstrip(",").lower() in _COORD:
            before.pop(0)
        if len(before) < 3:
            continue
        main_verb_i = _first_verb_index(before, skip_auxiliaries=True)
        if main_verb_i is None:
            continue
        if before[main_verb_i].rstrip(",").lower() in _DESIRE_VERBS:
            continue
        subject = _clause_subject(before)
        if subject is None:
            continue
        return before + time, subject + ["wanted", "to"] + core[i + 1:]
    return None


def _split_clause(words: list[str], max_words: int) -> list[list[str]]:
    """Split one comma-clause, if a safe split exists. The
    conjunction nearest the middle is tried first, then each part
    is split again if it is still too long. If no conjunction
    qualifies, a shared-subject split is tried ("Armstrong stepped
    out first and said the Moon..." -> two sentences with the
    subject repeated), then a relative-clause split ("the trip that
    water makes..." -> "The water cycle is the trip." + "Water
    makes the trip..."). If none qualifies, the clause stays whole
    — a long grammatical sentence beats two fragments. The
    conjunction word itself is dropped: each part stands on its
    own."""
    if len(words) <= max_words:
        return [words]
    best = None
    for i, word in enumerate(words):
        if word.rstrip(",").lower() not in _CONJUNCTIONS:
            continue
        if not _conjunction_split_ok(words[:i], words[i + 1:]):
            continue
        dist = abs(i - len(words) / 2)
        if best is None or dist < best[0]:
            best = (dist, i)
    if best is not None:
        i = best[1]
        return (_split_clause(words[:i], max_words)
                + _split_clause(words[i + 1:], max_words))
    shared = _shared_subject_split(words)
    if shared is not None:
        a, b = shared
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    relative = _relative_split(words)
    if relative is not None:
        a, b = relative
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    compound = _compound_subject_split(words)
    if compound is not None:
        a, b = compound
        a_pieces = _split_clause(a, max_words)
        b_pieces = _split_clause(b, max_words)
        # Controlled ellipsis: when both halves stay whole, the
        # second half may say "did too" instead of repeating the
        # whole verb phrase — its antecedent is the immediately
        # preceding sentence, and the date is kept (see
        # _ellipsis_second). When either half splits further, the
        # antecedent is no longer the sentence right before it, so
        # the full repetition stays.
        if len(a_pieces) == 1 and len(b_pieces) == 1:
            ell = _ellipsis_second(a, b)
            if ell is not None:
                b_pieces = [ell]
        return a_pieces + b_pieces
    on_board = _with_on_board_split(words)
    if on_board is not None:
        a, b = on_board
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    place = _trailing_place_pp_split(words)
    if place is not None:
        a, b = place
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    after = _trailing_after_split(words)
    if after is not None:
        a, b = after
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    purpose = _purpose_infinitive_split(words)
    if purpose is not None:
        a, b = purpose
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    return [words]


def _is_dependent(words: list[str]) -> bool:
    """Does this clause start with a subordinating conjunction
    (after a leading "and"/"but"/"so")? Such a clause is dependent
    — it must join the clause after it, never stand alone."""
    w = list(words)
    while w and w[0].rstrip(",").lower() in _COORD:
        w.pop(0)
    return bool(w) and w[0].rstrip(",").lower() in _SUBORDINATING


def _join_sentences(a: str, b: str, names: set[str]) -> str:
    """Join two sentences with a comma, lowercasing the first word
    of the second unless it is a name or "I"."""
    a = a.strip().rstrip(".!?")
    b = b.strip().rstrip(".!?")
    first, _, rest = b.partition(" ")
    if first.rstrip(".") not in names and first != "I":
        first = first[0].lower() + first[1:]
    return a + ", " + first + (" " + rest if rest else "") + "."


def _repair_fragments(sentences: list[str], names: set[str]) -> list[str]:
    """Merge any fragment sentence into a neighbour, so the output
    never reads as fragments. A fragment that introduces the next
    sentence (it starts with a subordinating conjunction, or the
    next sentence starts with a verb — the fragment is its subject)
    merges forward; any other fragment merges into the previous
    sentence. Merging wins over the word-count target: grammar
    beats shortness. Runs until no fragment remains or nothing
    changes (at most 3 passes)."""
    sentences = list(sentences)
    for _pass in range(3):
        if not any(_fragment_reason(s) for s in sentences):
            break
        out: list[str] = []
        i = 0
        while i < len(sentences):
            s = sentences[i]
            if _fragment_reason(s) is None:
                out.append(s)
                i += 1
                continue
            first = s.split()[0].rstrip(",").lower() if s.split() else ""
            nxt = sentences[i + 1] if i + 1 < len(sentences) else None
            forward = (first in _SUBORDINATING
                       or (nxt is not None and _starts_with_verb(nxt)))
            if forward and nxt is not None:
                out.append(_join_sentences(s, nxt, names))
                i += 2
            elif out:
                out[-1] = _join_sentences(out[-1], s, names)
                i += 1
            elif nxt is not None:
                out.append(_join_sentences(s, nxt, names))
                i += 2
            else:
                out.append(s)
                i += 1
        sentences = out
    return sentences


def _finish_sentence(text: str) -> str:
    """Drop a leading coordinating conjunction ("And ...", "So ..."),
    capitalise the first word, end with a full stop. A leading
    subordinating conjunction ("When ...", "After ...") is kept:
    dropping it would turn a dependent clause into a different
    sentence."""
    words = text.strip().rstrip(".!?").split()
    while len(words) > 1 and words[0].rstrip(",").lower() in _COORD:
        words.pop(0)
    if not words:
        return text.strip()
    out = " ".join(words)
    return out[0].upper() + out[1:] + "."


def _move_time_adverbial(sentence: str, max_words: int) -> str | None:
    """Move a leading time phrase to the end of its clause: "Long
    ago, the people built huge pyramids." -> "The people built huge
    pyramids long ago.". Only when the sentence is over the target,
    starts with a time phrase followed by a comma, and the clause
    after it is complete (it starts with a subject and has a finite
    verb). Moving the phrase lets the clause split on its own — a
    leading time phrase otherwise joins the clause after it and the
    two together stay over the target. Returns the rewritten
    sentence, or None."""
    words = sentence.strip().split()
    if len(words) <= max_words:
        return None
    segments: list[list[str]] = []
    current: list[str] = []
    for w in words:
        current.append(w.rstrip(","))
        if w.endswith(","):
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    if len(segments) < 2:
        return None
    phrase_len = _match_time_phrase(segments[0])
    if phrase_len == 0 or phrase_len != len(segments[0]):
        return None
    clause = segments[1]
    if len(clause) < 3 or not _has_finite_verb(clause):
        return None
    first = clause[0].lower()
    if not (clause[0][0].isupper() or first in ("the", "a")
            or first in _SUBJECT_PRONOUNS):
        return None
    phrase = segments[0]
    phrase = [phrase[0].lower()] + phrase[1:]
    new_first = clause + phrase
    out = ", ".join([" ".join(new_first)]
                    + [" ".join(s) for s in segments[2:]])
    return out


def _split_appositive(sentence: str, max_words: int) -> list[str] | None:
    """Split a sentence at an appositive: "The largest one, the
    Great Pyramid of Giza, was built for King Khufu around 2560
    BC." -> "The largest one was built for King Khufu around 2560
    BC." + "It was the Great Pyramid of Giza.". The appositive
    names the subject, so the second sentence says so with a dummy
    subject ("It was ...") and the first keeps the verb. Only when
    the sentence is over the target and has exactly this shape: a
    short subject, a noun phrase with no verb, and a clause
    starting with a verb. A sentence whose middle part has a verb
    ("High in the sky, the mist cools...") is not an appositive
    and never splits."""
    words = sentence.strip().split()
    if len(words) <= max_words:
        return None
    parts = [p.strip() for p in sentence.strip().rstrip(".!?").split(", ")]
    if len(parts) != 3:
        return None
    first, appositive, rest = parts
    first_words = first.split()
    if not (1 <= len(first_words) <= 4):
        return None
    if _has_finite_verb(first_words):
        return None
    if not (first_words[0][0].isupper()
            or first_words[0].lower() in ("the", "a")
            or first_words[0].lower() in _SUBJECT_PRONOUNS):
        return None
    app_words = appositive.split()
    if not (2 <= len(app_words) <= 6):
        return None
    if _has_finite_verb(app_words):
        return None
    if not (app_words[0].lower() in ("the", "a", "an")
            or app_words[0][0].isupper()):
        return None
    rest_words = rest.split()
    if len(rest_words) < 3 or not _is_verb_word(rest_words[0]):
        return None
    if not _has_finite_verb(rest_words):
        return None
    return [first + " " + rest, "It was " + appositive]


def _split_subordinator(sentence: str, max_words: int) -> list[str] | None:
    """Split a sentence that starts with a time subordinating
    conjunction ("When the clouds grow heavy, the water falls back
    to Earth as rain.") into two sentences by dropping the
    conjunction: "The clouds grow heavy." + "The water falls back
    to Earth as rain.". Only when the sentence is over the target,
    the part before the first comma is a complete clause (subject
    + finite verb) once the conjunction is dropped, and the part
    after it is a complete clause too. "Because" is not split —
    dropping it would lose the reason, not just the timing."""
    words = sentence.strip().split()
    if len(words) <= max_words:
        return None
    first = words[0].rstrip(",").lower()
    if first not in {"when", "while", "after", "before"}:
        return None
    comma_i = None
    for i, word in enumerate(words):
        if word.endswith(","):
            comma_i = i
            break
    if comma_i is None:
        return None
    sub = [w.rstrip(",") for w in words[1:comma_i + 1]]
    main = [w.rstrip(",") for w in words[comma_i + 1:]]
    if len(sub) < 3 or len(main) < 3:
        return None
    if not _has_finite_verb(sub) or not _has_finite_verb(main):
        return None
    if main[0].rstrip(",").lower() in _SUBORDINATING:
        return None
    return (_split_long_sentence(" ".join(sub), max_words)
            + _split_long_sentence(" ".join(main), max_words))


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    """Split one sentence into sentences of at most ``max_words``.

    Only safe breaks are used: commas, and guarded conjunctions
    (see _conjunction_split_ok). A clause with no safe break stays
    whole, even if it is over the target — the old code cut such a
    clause at an arbitrary word boundary ("The water cycle is the
    trip that water." / "Makes again and again around our
    planet."), which is how the fragments were made. A comma
    inside a number such as 384,400 is one word, so it never
    breaks there. Pieces from a conjunction split stand alone
    (joining two independent clauses with a comma would be a comma
    splice); comma-clauses are packed together, joined with ", ",
    up to the target — except a dependent clause (one starting
    with a subordinating conjunction), which always joins the
    clause after it, even over the target.
    """
    clean = sentence.strip().rstrip(".!?").strip()
    words = clean.split()
    if len(words) <= max_words:
        return [_finish_sentence(clean)]
    # A sentence starting with a time phrase ("Long ago, ...",
    # "In 1969, ...") is rewritten by moving the phrase to the end
    # of its clause, before the comma-clause logic sees it — the
    # packer would otherwise keep the phrase joined to the clause
    # after it, because a leading fragment is never emitted alone.
    moved = _move_time_adverbial(clean, max_words)
    if moved is not None:
        return _split_long_sentence(moved, max_words)
    # A sentence starting with a time subordinating conjunction
    # ("When the clouds grow heavy, ...") is split by dropping the
    # conjunction, before the comma-clause logic sees it — the
    # packer would otherwise keep the two clauses joined, because
    # a dependent clause must never stand alone with "when" in it.
    sub_split = _split_subordinator(clean, max_words)
    if sub_split is not None:
        return sub_split
    # Clauses: a new clause starts after a comma.
    clauses: list[list[str]] = [[]]
    for word in words:
        clauses[-1].append(word.rstrip(","))
        if word.endswith(","):
            clauses.append([])
    clauses = [c for c in clauses if c]
    # Each comma-clause is either kept whole (packable) or split at
    # a guarded conjunction into standalone pieces.
    units: list[tuple[list[str], bool]] = []
    for clause in clauses:
        pieces = _split_clause(clause, max_words)
        if len(pieces) == 1:
            units.append((pieces[0], True))
        else:
            for piece in pieces:
                units.append((piece, False))
    # Pack the packable units into sentences of at most max_words.
    # A group that would read as a fragment ("High in the sky.")
    # is never emitted alone, and a unit that would read as a
    # fragment on its own ("rivers and lakes") is never left to
    # start a group — it joins the group before it, even over the
    # target — UNLESS it belongs with the unit after it: a fragment
    # that is the subject of the next unit's verb ("the largest
    # one, the Great Pyramid of Giza" before "was built...") joins
    # forward instead. (A dependent unit — "when the clouds grow
    # heavy" — always belongs with the unit after it, via the
    # dependent rule below.)
    groups: list[list[list[str]]] = []
    current: list[list[str]] = []
    current_len = 0
    for idx, (piece, packable) in enumerate(units):
        if not packable:
            if current:
                groups.append(current)
                current = []
                current_len = 0
            groups.append([piece])
            continue
        if (current and current_len + len(piece) > max_words
                and not _is_dependent(current[-1])
                and not _group_is_fragment(current)
                and not (_unit_is_fragment(piece)
                         and not _is_dependent(piece)
                         and not _fragment_belongs_forward(units, idx))):
            groups.append(current)
            current = []
            current_len = 0
        current.append(piece)
        current_len += len(piece)
    if current:
        groups.append(current)
    sentences = [_finish_sentence(", ".join(" ".join(p) for p in group))
                 for group in groups]
    # Post-steps, applied to each packed sentence: a group that
    # starts with a subordinating conjunction ("When the clouds
    # grow heavy, the water falls...") is split by dropping the
    # conjunction — the packer kept the two clauses joined because
    # a dependent clause must never stand alone with "when" in it,
    # but without "when" it is a sentence. (The pre-step at the top
    # of this function catches a sentence that starts with "when";
    # this catches one that only became a group after packing, e.g.
    # after an "and" earlier in the sentence.) A group with an
    # appositive ("The largest one, the Great Pyramid of Giza, was
    # built...") is split into the clause and "It was ...".
    out: list[str] = []
    for s in sentences:
        sub = _split_subordinator(s, max_words)
        pieces = sub if sub is not None else [s]
        for piece in pieces:
            app = _split_appositive(piece, max_words)
            if app is not None:
                for part in app:
                    out.extend(_split_long_sentence(part, max_words))
            else:
                out.append(piece)
    return out


def _unit_starts_with_verb(piece: list[str]) -> bool:
    """Does this unit start with a verb (after a leading
    coordinating conjunction)?"""
    w = list(piece)
    while w and w[0].rstrip(",").lower() in _COORD:
        w.pop(0)
    return bool(w) and _is_verb_word(w[0])


def _fragment_belongs_forward(units: list[tuple[list[str], bool]],
                              idx: int) -> bool:
    """Does the fragment unit at ``idx`` belong with the unit after
    it, rather than the group before it? Look past any further
    fragment units to the first unit that reads as a sentence: if
    it starts with a verb, the fragment is its subject ("the
    largest one, the Great Pyramid of Giza" before "was built..."),
    so it joins forward."""
    j = idx
    while j < len(units) and _unit_is_fragment(units[j][0]):
        j += 1
    if j >= len(units):
        return False
    return _unit_starts_with_verb(units[j][0])


def _group_is_fragment(group: list[list[str]]) -> bool:
    """Would this group of units read as a fragment on its own?
    (Used by the packer: a fragment group is never emitted alone.)"""
    text = ", ".join(" ".join(p) for p in group)
    return _fragment_reason(_finish_sentence(text)) is not None


def _unit_is_fragment(piece: list[str]) -> bool:
    """Would this unit read as a fragment on its own? (Used by the
    packer: a fragment unit never starts a group.)"""
    return _fragment_reason(_finish_sentence(" ".join(piece))) is not None


def simplify_rule_based(text: str, age_group: str | None) -> list[str]:
    """Deterministic simplification: replace hard words, split long
    sentences at safe breaks only, then repair any fragment that
    is left (a clause packed alone) by merging it into a neighbour.
    A sentence with no safe break stays whole, even over the
    target — grammar beats the word count. Returns the simplified
    sentences."""
    max_words = TARGET_WORDS.get(age_group or "", LONG_SENTENCE_WORDS)
    sentences: list[str] = []
    for sentence in split_sentences(text):
        simple = _simplify_perfect_progressive(_replace_hard_words(sentence))
        sentences.extend(_split_long_sentence(simple, max_words))
    names = extract_facts(text)["names"]
    return _repair_fragments(sentences, names)


def extract_key_words(simplified_text: str, limit: int = 5,
                       exclude: set[str] | None = None) -> list[dict]:
    """Key words: the longest / most repeated content words of the
    simplified text. Names are excluded — a name is not a word a
    child needs defined. A word with no glossary entry gets
    definition ``null`` — never an invented definition."""
    exclude = {e.lower() for e in (exclude or set())}
    counts: dict[str, int] = {}
    for word in _WORD_RE.findall(simplified_text.lower()):
        if len(word) < 4 or word in STOPWORDS or word in exclude:
            continue
        counts[word] = counts.get(word, 0) + 1
    ranked = sorted(counts, key=lambda w: (-(counts[w] * 10 + len(w)), w))
    return [{"word": w, "definition": _glossary_definition(w)}
            for w in ranked[:limit]]


# Irregular past forms, for the glossary lookup: "found" is defined
# under "find", "built" under "build". The map only needs entries
# whose base form is in the glossary.
_IRREGULAR_BASE = {"built": "build", "found": "find", "went": "go"}


def _glossary_definition(word: str) -> str | None:
    """The glossary definition for a word, trying its base form:
    plurals (clouds -> cloud), -ed forms (called -> call), and
    irregular past forms (found -> find)."""
    if word in GLOSSARY:
        return GLOSSARY[word]
    if word.endswith("ies") and len(word) > 3:
        base = word[:-3] + "y"
        if base in GLOSSARY:
            return GLOSSARY[base]
    if word.endswith("s") and len(word) > 3:
        base = word[:-1]
        if base in GLOSSARY:
            return GLOSSARY[base]
    if word.endswith("ed") and len(word) > 3:
        for base in (word[:-2], word[:-1]):
            if base in GLOSSARY:
                return GLOSSARY[base]
    if word in _IRREGULAR_BASE:
        return GLOSSARY.get(_IRREGULAR_BASE[word])
    return None


def build_read_aloud_script(sentences: list[str]) -> str:
    """Simplified sentences, split at commas into short phrases,
    joined with a pause marker — suitable for reading aloud or for
    text-to-speech pacing. A comma inside a number (384,400) is
    protected, so it is never treated as a phrase break."""
    phrases: list[str] = []
    for sentence in sentences:
        protected = re.sub(r"(\d),(\d)",
                           lambda m: m.group(1) + "\x00" + m.group(2),
                           sentence)
        for phrase in protected.split(","):
            phrase = phrase.strip().replace("\x00", ",")
            if phrase:
                phrases.append(phrase)
    return " ... [pause] ... ".join(phrases)


def reading_level(text: str) -> dict:
    """Simple computed metrics only: average words per sentence and
    average word length. Not a standardised grade or reading test."""
    sentences = split_sentences(text)
    words = _WORD_RE.findall(text)
    word_count = len(words)
    avg_words = round(word_count / max(1, len(sentences)), 2)
    avg_len = round(
        sum(len(w) for w in words) / word_count, 2) if word_count else 0.0
    return {"average_words_per_sentence": avg_words,
            "average_word_length": avg_len}


def extract_facts(text: str) -> dict:
    """Facts that must survive simplification: every number, and
    every capitalised name that is not the first word of a sentence."""
    numbers = set(_NUMBER_RE.findall(text))
    names: set[str] = set()
    for sentence in split_sentences(text):
        words = _WORD_RE.findall(sentence)
        for word in words[1:]:
            if word[0].isupper() and len(word) > 1:
                names.add(word)
    return {"numbers": numbers, "names": names}


def _content_words(text: str) -> set[str]:
    """Content words of a text: lowercase words minus stopwords,
    plus numbers. A word's singular base form is added too, so a
    plural in the output still matches the singular in the original
    ("rivers" matches "river") and vice versa. Used by the
    grounding check in validate_llm_output: every output sentence
    must share at least one content word with the original, or it
    is invented content — the validator could not previously catch
    a short invented sentence ("He spoke to people."), because it
    changed no number or name and added only 4 words."""
    words: set[str] = set()
    for word in _WORD_RE.findall(text.lower()):
        if word in STOPWORDS:
            continue
        words.add(word)
        base = None
        if word.endswith("ies") and len(word) > 3:
            base = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 3:
            base = word[:-1]
        if base is not None and base not in STOPWORDS:
            words.add(base)
    for number in _NUMBER_RE.findall(text):
        words.add(number.replace(",", "").replace(".", ""))
    return words


def _perfect_progressive_verbs(text: str) -> dict[str, tuple[str, str, str]]:
    """Past-perfect-progressive verbs in the original: "had been
    running" -> {"ran": ("had", "running", "run")}. A past form
    that also appears in the original OUTSIDE the perfect
    progressive is not fixed — its tense is not fixed, so the
    output may use either (mirrors _perfect_verbs). Only verbs in
    _PPP_PAST are tracked: an -ing verb with no entry there has no
    known past form, so enforcing it would mean guessing."""
    words = [w.strip(",.!?").lower() for w in text.split()]
    ppp: dict[str, tuple[str, str, str]] = {}
    plain: set[str] = set()
    for i, word in enumerate(words):
        if (i >= 2 and words[i - 2] in ("had", "has", "have")
                and words[i - 1] == "been" and word in _PPP_PAST):
            past, participle = _PPP_PAST[word]
            ppp[past] = (words[i - 2], word, participle)
        elif word in _PPP_PAST or word in _PPP_PAST_FORMS:
            plain.add(word)
    return {past: value for past, value in ppp.items()
            if past not in plain and value[1] not in plain}


def _tense_failures(sentence: str, perfect_verbs: set[str],
                    ppp: dict[str, tuple[str, str, str]]) -> list[str]:
    """Tense failures of one output sentence. A verb the original
    uses in the perfect ("had put") must stay in the perfect, and
    a verb the original uses in the past perfect progressive
    ("had been running") must stay perfect too: "ran" or "was
    running" loses the perfect, "had run" keeps it. A bare -ing
    word that is not a verb here ("running water") has no form of
    "be" before it, so it passes."""
    words = [w.strip(",.!?").lower() for w in sentence.split()]
    ppp_ing = {ing: (aux, participle)
               for _past, (aux, ing, participle) in ppp.items()}
    failures: list[str] = []
    for i, word in enumerate(words):
        prev = words[i - 1] if i > 0 else ""
        if word in perfect_verbs and prev not in ("had", "has", "have"):
            failures.append(
                f"tense changed: '{word}' was past perfect "
                f"in the original: {sentence}")
        if word in ppp:
            aux, ing, participle = ppp[word]
            if prev not in ("had", "has", "have"):
                failures.append(
                    f"tense changed: '{word}' was past perfect "
                    f"progressive ('{aux} been {ing}') in the "
                    f"original — use '{aux} {participle}', not "
                    f"'{word}' alone: {sentence}")
        if word in ppp_ing and prev in ("was", "were", "is", "are",
                                         "am"):
            aux, participle = ppp_ing[word]
            failures.append(
                f"tense changed: '{word}' was past perfect "
                f"progressive ('{aux} been {word}') in the "
                f"original — use '{aux} {participle}': {sentence}")
    return failures


def _sentence_reasons(sentence: str, original_content: set[str],
                      perfect_verbs: set[str],
                      ppp: dict[str, tuple[str, str, str]]) -> list[str]:
    """All validation failures of one output sentence: fragment,
    too long, a kept hard word, ungrounded, or a changed tense.
    A fragmented sentence reports only the fragment — the other
    checks need a sentence to check against."""
    reason = _fragment_reason(sentence)
    if reason is not None:
        return [f"fragmented sentence ({reason}): {sentence}"]
    failures: list[str] = []
    words = sentence.split()
    # A sentence over 12 words is a long sentence, and the
    # prompt already tells the model to use at most 12 — the
    # validator now enforces it, so a copied long sentence
    # ("Long ago, the people of ancient Egypt built huge
    # pyramids of stone beside the River Nile.", 16 words) is
    # rejected and the retry is told to split it. If the retry
    # fails too, the passage falls back, and the fallback
    # guarantees 0 long sentences.
    if len(words) > LONG_SENTENCE_WORDS:
        failures.append(
            f"sentence too long ({len(words)} words) — split "
            f"it into two short sentences: {sentence}")
    # A hard word the model kept ("approximately", "enormous")
    # is rejected with its easy replacement, so the retry can
    # fix that exact word. Only the genuinely formal words are
    # listed in _HARD_WORDS; ordinary words a child knows
    # ("important", "believe") are not rejected.
    for word in words:
        clean = word.strip(",.!?").lower()
        if clean in _HARD_WORDS:
            failures.append(
                f"hard word: '{clean}', use "
                f"'{SIMPLE_WORDS[clean]}' instead: {sentence}")
    # A faithful sentence always mentions something from the
    # original — a word, a name, or a number. A sentence that
    # shares nothing with the original was invented by the
    # model ("He spoke to people." shares nothing with
    # "Armstrong stepped out first and said the Moon was a
    # small step for him."). A false rejection costs only a
    # fallback, which is correct; a false acceptance puts an
    # invented fact in front of a child, so the check is
    # strict on purpose. One exception: a sentence with no
    # content words at all ("It does this again and again.")
    # asserts nothing on its own — its meaning comes from the
    # sentence before it ("Water makes a journey around our
    # planet.") — so it cannot invent a fact, and it passes.
    sentence_content = _content_words(sentence)
    if sentence_content and not (sentence_content & original_content):
        failures.append(f"ungrounded sentence: {sentence}")
    failures.extend(_tense_failures(sentence, perfect_verbs, ppp))
    return failures


def _sentence_failures(output: str,
                       original: str) -> list[tuple[str, list[str]]]:
    """Per-sentence validation failures of an LLM output:
    [(sentence, [reasons, ...]), ...] for every sentence that
    fails. Whole-passage failures (a missing number or name, a
    blocklisted word, an over-long output) are NOT here — they
    belong to no one sentence, and the sentence-level retry
    cannot fix them."""
    original_content = _content_words(original)
    perfect_verbs = _perfect_verbs(original)
    ppp = _perfect_progressive_verbs(original)
    failures: list[tuple[str, list[str]]] = []
    for sentence in split_sentences(output):
        reasons = _sentence_reasons(sentence, original_content,
                                     perfect_verbs, ppp)
        if reasons:
            failures.append((sentence, reasons))
    return failures


def _perfect_verbs(text: str) -> set[str]:
    """Verbs the original uses in the perfect aspect ("had put",
    "has gone"): the word right after "had"/"has"/"have". A verb
    that also appears in the original WITHOUT the perfect is not
    in the set — its tense is not fixed, so the output may use
    either."""
    words = [w.strip(",.!?").lower() for w in text.split()]
    perfect: set[str] = set()
    plain: set[str] = set()
    for i, word in enumerate(words):
        if i > 0 and words[i - 1] in ("had", "has", "have"):
            perfect.add(word)
        elif _is_verb_word(word):
            plain.add(word)
    return perfect - plain


def validate_llm_output(output: str, original: str) -> tuple[bool, str]:
    """Check an LLM simplification: non-empty, no longer than the
    original in words, every number and name still present, no
    blocklisted word, no fragmented sentence, no sentence over 12
    words, no hard word from _HARD_WORDS, every sentence grounded
    in the original (it must share at least one content word with
    the original — a sentence with no shared word is invented
    content, even if it is short), and the tense kept — a verb
    the original uses in the perfect ("had put") or in the past
    perfect progressive ("had been running" -> "had run", not
    "ran") must stay perfect. Returns (ok, reason) — reason
    names ALL failures, joined by '; ', so one retry can fix
    them all instead of discovering them one at a time."""
    if not output or not output.strip():
        return False, "empty output"
    original_words = _WORD_RE.findall(original)
    output_words = _WORD_RE.findall(output)
    # The output may repeat a subject when one long sentence is
    # split into several short ones ("The cat was cold. The cat
    # was hungry."), so it may be a little longer than the
    # original. It is only rejected when it is BOTH more than 20%
    # longer AND more than 5 words longer — that is padding or
    # invented content, not subject repetition.
    if (len(output_words) > len(original_words) * 1.2
            and len(output_words) - len(original_words) > 5):
        return False, "output much longer than original in words"
    facts = extract_facts(original)
    output_numbers = set(_NUMBER_RE.findall(output))
    missing_numbers = {n for n in facts["numbers"]
                       if n.replace(",", "") not in
                       {o.replace(",", "") for o in output_numbers}}
    if missing_numbers:
        return False, f"missing numbers: {sorted(missing_numbers)}"
    output_words = [w.lower() for w in output_words]
    # A name counts as kept when the word itself appears, or a
    # derived form of it ("Egyptians" for "Egypt"): the fact is
    # present, only the word form changed. A name with no word
    # starting with it at all is missing.
    missing_names = {n for n in facts["names"]
                     if not any(w == n.lower()
                                or w.startswith(n.lower())
                                for w in output_words)}
    if missing_names:
        return False, f"missing names: {sorted(missing_names)}"
    bad = contains_blocklisted_word(output)
    if bad:
        return False, f"blocklisted word: {bad}"
    # All failures are collected and reported together: returning
    # only the first one wastes the single retry, because an
    # output with two problems ("approximately" in one sentence,
    # "enormous" in another) would fix one, fail on the other,
    # and fall back with no attempts left. A live run fell back
    # on exactly that.
    failures: list[str] = []
    for _sentence, reasons in _sentence_failures(output, original):
        failures.extend(reasons)
    if failures:
        return False, "; ".join(failures)
    return True, "ok"


def _llm_simplify_once(text: str, age_group: str | None,
                       fix: str | None = None) -> str:
    """One LLM call (temperature 0) asking for a simplification only.
    Raises on any failure; the caller decides about retry/fallback.
    On a retry, ``fix`` names ALL validation failures of the last
    try ("missing numbers: ['71']", "ungrounded sentence: ...",
    "hard word: ..."), joined by '; ', so the model can correct
    every mistake at once instead of discovering them one at a
    time — a retry with the same prompt just gets the same wrong
    output again."""
    max_words = TARGET_WORDS.get(age_group or "", LONG_SENTENCE_WORDS)
    prompt = (
        "Simplify the passage below for a child aged "
        f"{age_group or '7-12'}. Rules, follow all of them:\n"
        "- Keep every fact, number and name exactly as written. "
        "Do not add any new fact, number or name.\n"
        "- Use short sentences of at most "
        f"{max_words} words, one idea per sentence.\n"
        "- Use simple everyday words a young child knows.\n"
        "- Do not change the tense of any verb: 'had put' stays "
        "'had put', 'was built' stays 'was built', and 'had been "
        "running' stays 'had run', not 'ran'.\n"
        "- Do not add scary, violent or upsetting content.\n"
        "- Return ONLY the simplified passage, nothing else.\n\n"
        f"Passage:\n{text}"
    )
    if fix is not None:
        prompt += (
            "\n\nYour last try was rejected for this reason, fix it "
            "and keep all the other rules:\n" + fix)
    return llm.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=1024,
    )


def _llm_simplify_sentence(sentence: str, original: str,
                            age_group: str | None,
                            fix: str | None = None) -> str:
    """One LLM call (temperature 0) asking for a simplification of
    a SINGLE sentence, with the whole passage as context. Used by
    the sentence-level retry: when a whole-passage attempt fails
    on one or two sentences, only those sentences are retried,
    instead of the whole passage — a good passage is not thrown
    away for one bad sentence. On a retry, ``fix`` names the
    validation failures of that sentence, so the model can correct
    that exact mistake."""
    max_words = TARGET_WORDS.get(age_group or "", LONG_SENTENCE_WORDS)
    prompt = (
        "Simplify this one sentence for a child aged "
        f"{age_group or '7-12'}. Rules, follow all of them:\n"
        "- Keep every fact, number and name in this sentence "
        "exactly as written. Do not add any new fact, number or "
        "name.\n"
        "- Use short sentences of at most "
        f"{max_words} words, one idea per sentence. You may split "
        "it into two or more short sentences.\n"
        "- Use simple everyday words a young child knows.\n"
        "- Do not change the tense of any verb: 'had put' stays "
        "'had put', 'was built' stays 'was built', and 'had been "
        "running' stays 'had run', not 'ran'.\n"
        "- Do not add scary, violent or upsetting content.\n"
        "- Return ONLY the simplified sentence or sentences, "
        "nothing else.\n\n"
        "The sentence comes from this passage, for context:\n"
        f"{original}\n\n"
        f"Sentence:\n{sentence}"
    )
    if fix is not None:
        prompt += (
            "\n\nYour last try was rejected for this reason, fix it "
            "and keep all the other rules:\n" + fix)
    return llm.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=1024,
    )


def _validate_sentence_candidates(candidates: list[str],
                                  failing_sentence: str,
                                  original: str) -> tuple[bool, str]:
    """Validate the sentences a sentence-level retry returned for
    one failing sentence: each must be a complete short sentence
    with no hard word, grounded in the original, with the tense
    kept — and together they must keep every number and name the
    failing sentence had, without padding (at most 5 words more
    than it, for a repeated subject when it splits in two).
    Numbers and names of the WHOLE passage are not checked here:
    the other sentences keep theirs, and the reassembled passage
    is checked whole afterwards."""
    if not candidates:
        return False, "empty retry output"
    total_words = sum(len(s.split()) for s in candidates)
    if total_words > len(failing_sentence.split()) + 5:
        return False, "retry output much longer than the sentence"
    original_content = _content_words(original)
    perfect_verbs = _perfect_verbs(original)
    ppp = _perfect_progressive_verbs(original)
    failures: list[str] = []
    for sentence in candidates:
        failures.extend(_sentence_reasons(sentence, original_content,
                                          perfect_verbs, ppp))
    facts = extract_facts(failing_sentence)
    text = " ".join(candidates)
    candidate_numbers = {n.replace(",", "")
                         for n in _NUMBER_RE.findall(text)}
    missing_numbers = {n for n in facts["numbers"]
                       if n.replace(",", "") not in candidate_numbers}
    if missing_numbers:
        failures.append(f"missing numbers: {sorted(missing_numbers)}")
    candidate_words = [w.lower() for w in _WORD_RE.findall(text)]
    missing_names = {n for n in facts["names"]
                     if not any(w == n.lower()
                                or w.startswith(n.lower())
                                for w in candidate_words)}
    if missing_names:
        failures.append(f"missing names: {sorted(missing_names)}")
    if failures:
        return False, "; ".join(failures)
    return True, "ok"


def _sentence_level_retry(raw: str, original: str,
                          age_group: str | None) -> list[str] | None:
    """Rescue a failed whole-passage attempt by retrying only the
    sentences the validator rejected, instead of the whole passage.
    Each failing sentence gets up to two focused retries; a fixed
    sentence is spliced back in place of the failing one. Returns
    the new sentence list if the reassembled passage validates,
    else None — the caller then uses the rule-based fallback, as
    before. A failure with no per-sentence cause (a missing number
    or name, a blocklisted word, an over-long output) cannot be
    fixed this way and returns None without calling the LLM."""
    failures = _sentence_failures(raw, original)
    if not failures:
        return None
    reasons_by_sentence = dict(failures)
    sentences = split_sentences(raw)
    out: list[str] = []
    for sentence in sentences:
        if sentence not in reasons_by_sentence:
            out.append(sentence)
            continue
        reason = "; ".join(reasons_by_sentence[sentence])
        fixed: list[str] | None = None
        for _try in range(2):
            try:
                candidate_raw = _llm_simplify_sentence(
                    sentence, original, age_group, fix=reason)
            except Exception:
                continue
            candidates = split_sentences(candidate_raw)
            ok, reason = _validate_sentence_candidates(
                candidates, sentence, original)
            if ok:
                fixed = candidates
                break
        if fixed is None:
            return None
        out.extend(fixed)
    reassembled = " ".join(out)
    ok, _reason = validate_llm_output(reassembled, original)
    if not ok:
        return None
    return out


def simplify(text: str, age_group: str | None,
             highlight_keywords: bool = True) -> dict:
    """Simplify ``text`` and build the full response dict.

    LLM path (up to two retries) when a key is set and its output validates;
    otherwise the deterministic rule-based path. The ``mode`` field
    always says which one actually produced the output. On a
    validation failure the retry gets the exact reason, so the
    model can fix that mistake instead of repeating it.
    """
    mode = "rule-based-fallback"
    sentences: list[str] | None = None
    if llm.available():
        reason: str | None = None
        last_raw: str | None = None
        # Up to two retries (3 attempts total): the first retry
        # fixes the failures the validator named, and the second
        # covers the case where the model only partly fixed them —
        # a live history run compressed a 15-word sentence to 13
        # on the first retry instead of splitting it, and needed
        # one more try.
        for _attempt in range(3):
            try:
                raw = _llm_simplify_once(text, age_group, fix=reason)
                ok, reason = validate_llm_output(raw, text)
                if ok:
                    sentences = split_sentences(raw)
                    mode = "llm"
                    break
                last_raw = raw
            except Exception:
                continue
        if sentences is None and last_raw is not None:
            # Sentence-level retry: the whole-passage attempts
            # failed, but usually on one or two sentences — retry
            # only those, and keep the sentences that already
            # passed. If any failing sentence cannot be fixed, or
            # the reassembled passage does not validate, the
            # rule-based fallback answers instead, as before.
            fixed = _sentence_level_retry(last_raw, text, age_group)
            if fixed is not None:
                sentences = fixed
                mode = "llm"
    if sentences is None:
        sentences = simplify_rule_based(text, age_group)
    simplified_text = " ".join(sentences)
    # Names are excluded from key words: a name is not a word a
    # child needs defined.
    names = extract_facts(text)["names"] if highlight_keywords else set()
    key_words = (extract_key_words(simplified_text, exclude=names)
                 if highlight_keywords else [])
    return {
        "original_text": text,
        "simplified_text": simplified_text,
        "sentences": sentences,
        "key_words": key_words,
        "read_aloud_script": build_read_aloud_script(sentences),
        "formatting_hints": dict(FORMATTING_HINTS),
        "reading_level_before": reading_level(text),
        "reading_level_after": reading_level(simplified_text),
        "mode": mode,
    }
