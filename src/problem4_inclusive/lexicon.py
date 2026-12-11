"""Problem 4 simplifier lexicon: word tables and morphology data.

Split out of ``simplify.py`` (Phase 2 refactor, 2026-12-09). Pure data:
every table moved whole and byte-identical; the only logic here is
``_verb_forms``, kept because it *builds* the ``_VERBS`` table at import
time (it is used nowhere else). No function in this module is called
after import.
"""
from __future__ import annotations

import re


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

_WORD_RE = re.compile(r"[A-Za-z]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_NAME_RE = re.compile(r"\b[A-Z][a-z]+\b")


_PPP_RE = re.compile(r"\b(had|has|have)\s+been\s+([A-Za-z]+ing)\b")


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


# Verbs that already express desire, need or intent: splitting
# "They wanted to lift the blocks." at "to" would give "They
# wanted." + "They wanted to lift the blocks." — redundant, and
# "They tried to lift..." would change "tried" into "wanted".
_DESIRE_VERBS = {
    "want", "wanted", "wish", "wished", "like", "liked", "love",
    "loved", "need", "needed", "hope", "hoped", "try", "tried",
    "plan", "planned", "decide", "decided",
}


# Irregular past forms, for the glossary lookup: "found" is defined
# under "find", "built" under "build". The map only needs entries
# whose base form is in the glossary.
_IRREGULAR_BASE = {"built": "build", "found": "find", "went": "go"}
