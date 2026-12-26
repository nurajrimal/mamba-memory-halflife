"""Templated concept datasets with balanced labels.

build_concept: independent examples (main sweep).
build_matched: groups that differ only in the label (mechanism experiments)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

CITIES = ["Paris", "London", "Tokyo", "Berlin", "Madrid", "Cairo", "Sydney", "Toronto"]
NUMBERS = ["17", "23", "38", "42", "56", "64", "71", "89"]
FIRST = ["Marcus", "Elena", "David", "Priya", "Samuel", "Laura", "Tomas", "Grace", "Omar", "Helen",
         "Victor", "Nadia", "Peter", "Julia", "Kevin", "Rosa", "Daniel", "Irene", "Felix", "Clara"]
LAST = ["Hale", "Moreno", "Fischer", "Patel", "Okafor", "Lindqvist", "Brennan", "Sato", "Kowalski",
        "Haddad", "Novak", "Reyes", "Turner", "Weber", "Costa", "Murphy", "Ivanova", "Larsen"]


@dataclass
class Example:
    text: str
    label: int
    query: str
    meta: dict = field(default_factory=dict)


@dataclass
class ConceptSet:
    name: str
    family: str            # "fact" | "affect" | "stance" | "gist"
    label_names: list
    candidates: list       # answer strings for behavioral readout, index == label
    examples: list

    @property
    def n_classes(self):
        return len(self.label_names)


def _balanced_labels(n, k, rng):
    labels = [i % k for i in range(n)]
    rng.shuffle(labels)
    return labels


def _name(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


# --------------------------------------------------------------------------- facts
def make_fact_city(n, rng):
    templates = ["{name} lives in {city}.", "{name} has lived in {city} for years.",
                 "These days {name} lives in {city}.", "{name} recently moved to {city} and lives there now."]
    ex = []
    for y in _balanced_labels(n, len(CITIES), rng):
        name = _name(rng)
        t = rng.choice(templates)
        text = t.format(name=name, city=CITIES[y])
        ex.append(Example(text, y, f"Question: Which city does {name} live in?\nAnswer:",
                          {"name": name, "template": templates.index(t)}))
    return ConceptSet("fact_city", "fact", CITIES, [" " + c for c in CITIES], ex)


ROLE_PAIRS = [("sister", "brother"), ("aunt", "uncle"), ("daughter", "son"), ("grandmother", "grandfather")]


def make_fact_binding(n, rng):
    ex = []
    for y in _balanced_labels(n, len(CITIES), rng):
        pair = rng.choice(ROLE_PAIRS)
        target, other = pair
        c_other = rng.choice([c for i, c in enumerate(CITIES) if i != y])
        s1 = f"My {target} lives in {CITIES[y]}."
        s2 = f"My {other} lives in {c_other}."
        first_target = rng.random() < 0.5
        text = f"{s1} {s2}" if first_target else f"{s2} {s1}"
        ex.append(Example(text, y, f"Question: Which city does my {target} live in?\nAnswer:",
                          {"target": target, "target_first": first_target, "distractor_city": c_other,
                           "template": ROLE_PAIRS.index(pair)}))
    return ConceptSet("fact_binding", "fact", CITIES, [" " + c for c in CITIES], ex)


def make_fact_binding_bal(n, rng):
    """fact_binding with the asked-about role drawn from either side of the pair, so the
    gender of the role word does not tell which city is the answer."""
    ex = []
    for y in _balanced_labels(n, len(CITIES), rng):
        pi = rng.randrange(len(ROLE_PAIRS))
        target, other = ROLE_PAIRS[pi] if rng.random() < 0.5 else ROLE_PAIRS[pi][::-1]
        c_other = rng.choice([c for i, c in enumerate(CITIES) if i != y])
        s1 = f"My {target} lives in {CITIES[y]}."
        s2 = f"My {other} lives in {c_other}."
        first_target = rng.random() < 0.5
        text = f"{s1} {s2}" if first_target else f"{s2} {s1}"
        ex.append(Example(text, y, f"Question: Which city does my {target} live in?\nAnswer:",
                          {"target": target, "target_first": first_target, "distractor_city": c_other,
                           "template": pi}))
    return ConceptSet("fact_binding_bal", "fact", CITIES, [" " + c for c in CITIES], ex)


def make_fact_number(n, rng):
    templates = ["The door code is {n}.", "The code for the side entrance is {n}.",
                 "Please remember that the code is {n}.", "For the record, the gate code is {n}."]
    ex = []
    for y in _balanced_labels(n, len(NUMBERS), rng):
        t = rng.choice(templates)
        ex.append(Example(t.format(n=NUMBERS[y]), y, "Question: What is the code?\nAnswer:",
                          {"template": templates.index(t)}))
    return ConceptSet("fact_number", "fact", NUMBERS, [" " + v for v in NUMBERS], ex)


# --------------------------------------------------------------------------- affect
ITEMS = ["movie", "hotel", "restaurant", "phone", "concert", "book", "laptop", "museum tour"]
# label-parallel phrasing: index i of POS and NEG differ only in polarity
POS = ["It was absolutely wonderful", "I loved every minute of it", "Honestly one of the best I have ever had",
       "Everything about it was delightful", "I would happily recommend it to anyone",
       "The whole experience was fantastic", "It made me really happy", "I was thrilled with it"]
NEG = ["It was absolutely terrible", "I hated every minute of it", "Honestly one of the worst I have ever had",
       "Everything about it was disappointing", "I would never recommend it to anyone",
       "The whole experience was awful", "It made me really upset", "I was furious with it"]


def make_sentiment(n, rng):
    ex = []
    for y in _balanced_labels(n, 2, rng):
        bank = POS if y == 1 else NEG
        i, j = rng.sample(range(len(bank)), 2)
        text = f"Review of the {rng.choice(ITEMS)}: {bank[i]}. {bank[j]}."
        ex.append(Example(text, y, "Question: Was the review positive or negative?\nAnswer:", {"template": i}))
    return ConceptSet("sentiment", "affect", ["negative", "positive"], [" negative", " positive"], ex)


# --------------------------------------------------------------------------- stance
OPENERS = ["Personally,", "For what it's worth,", "To be honest,", "Speaking for myself,"]
SUPPORT = ["fully support", "am in favor of", "strongly back", "agree with"]
OPPOSE = ["fully oppose", "am against", "strongly reject", "disagree with"]
POLICIES = ["extending the library opening hours", "moving the weekly meeting to Thursday",
            "adding a bike lane on Main Street", "switching the office to a four-day week",
            "replacing the parking lot with a park", "merging the two school districts",
            "raising the speed limit on the highway", "requiring uniforms at the high school",
            "building a new train station downtown", "allowing food trucks in the square"]


def make_opinion(n, rng):
    ex = []
    for y in _balanced_labels(n, 2, rng):
        bank = SUPPORT if y == 1 else OPPOSE
        verb = rng.choice(bank)
        text = (f"User: {rng.choice(OPENERS)} I {verb} the plan for {rng.choice(POLICIES)}. "
                f"I have thought about it for a while.")
        ex.append(Example(text, y, "Question: Does the user support or oppose the plan?\nAnswer:",
                          {"template": bank.index(verb)}))
    return ConceptSet("opinion", "stance", ["oppose", "support"], [" oppose", " support"], ex)


def _opinion_end_text(opener, verb, policy):
    return f"User: I have thought for a while about the plan for {policy}. {opener} I {verb} it."


def make_opinion_end(n, rng):
    """opinion with the stance at the very end of the passage (no trailing filler)."""
    ex = []
    for y in _balanced_labels(n, 2, rng):
        k = rng.randrange(4)
        verb = (SUPPORT if y == 1 else OPPOSE)[k]
        text = _opinion_end_text(rng.choice(OPENERS), verb, rng.choice(POLICIES))
        ex.append(Example(text, y, "Question: Does the user support or oppose the plan?\nAnswer:", {"template": k}))
    return ConceptSet("opinion_end", "stance", ["oppose", "support"], [" oppose", " support"], ex)


# --------------------------------------------------------------------------- gist
TOPICS = {
    "sports": ["The striker scored twice in the second half.", "The coach praised the defense after the match.",
               "Fans filled the stadium for the final game of the season.", "The team trained hard before the tournament.",
               "The goalkeeper made a remarkable save in extra time.", "The league announced the playoff schedule.",
               "She broke the national record in the relay.", "The referee showed a red card in the first minute."],
    "cooking": ["Simmer the onions slowly until they turn golden.", "Add a pinch of salt before kneading the dough.",
                "The sauce thickens as the cream reduces.", "Roast the vegetables at a high temperature.",
                "Whisk the eggs with sugar until pale.", "Let the bread rest before slicing it.",
                "Season the soup with fresh herbs at the end.", "The recipe calls for two cups of flour."],
    "finance": ["The central bank kept interest rates unchanged.", "Quarterly earnings beat analyst expectations.",
                "Bond yields rose after the inflation report.", "The company announced a share buyback.",
                "Investors moved money into government bonds.", "The fund rebalanced its portfolio last month.",
                "Mortgage rates climbed for the third week.", "The stock index closed slightly higher."],
    "weather": ["Heavy rain is expected across the region tonight.", "A cold front will bring strong winds tomorrow.",
                "Temperatures will drop below freezing overnight.", "The forecast calls for sunny skies all weekend.",
                "Thick fog delayed several morning flights.", "A storm warning was issued for the coast.",
                "Humidity will rise ahead of the thunderstorms.", "Light snow may fall in the hills."],
}


def make_topic(n, rng):
    names = list(TOPICS)
    ex = []
    for y in _balanced_labels(n, len(names), rng):
        a, b = rng.sample(TOPICS[names[y]], 2)
        ex.append(Example(f"{a} {b}", y,
                          "Question: Was the passage about sports, cooking, finance, or weather?\nAnswer:",
                          {"template": TOPICS[names[y]].index(a)}))
    return ConceptSet("topic", "gist", names, [" " + t for t in names], ex)


REGISTRY = {
    "fact_city": make_fact_city,
    "fact_binding": make_fact_binding,
    "fact_number": make_fact_number,
    "sentiment": make_sentiment,
    "opinion": make_opinion,
    "topic": make_topic,
    # controls added after review
    "fact_binding_bal": make_fact_binding_bal,
    "opinion_end": make_opinion_end,
}
MAIN_CONCEPTS = ["fact_city", "fact_binding", "fact_number", "sentiment", "opinion", "topic"]


def build_concept(name: str, n: int, seed: int, k_max: int = 0) -> ConceptSet:
    """k_max > 0 keeps only the first k_max labels (to compare concepts at equal K)."""
    if not k_max:
        return REGISTRY[name](n, random.Random(f"{name}-{seed}"))
    full = REGISTRY[name](1, random.Random("probe"))
    K = full.n_classes
    if k_max >= K:
        return REGISTRY[name](n, random.Random(f"{name}-{seed}"))
    cs = REGISTRY[name](int(math.ceil(n * K / k_max)) + K, random.Random(f"{name}-{seed}-k{k_max}"))
    ex = [e for e in cs.examples if e.label < k_max][:n]
    return ConceptSet(cs.name, cs.family, cs.label_names[:k_max], cs.candidates[:k_max], ex)


def add_few_shot(cset: ConceptSet, n_shot: int, seed: int) -> ConceptSet:
    """Prepend n_shot solved examples (other passages of the same concept, each followed
    by its question and correct answer) to every passage. Demo labels are drawn at
    random, independent of the example's own label."""
    rng = random.Random(f"fewshot-{cset.name}-{seed}")
    n = len(cset.examples)
    out = []
    for i, e in enumerate(cset.examples):
        demos = []
        for j in rng.sample([j for j in range(n) if j != i], n_shot):
            d = cset.examples[j]
            demos.append(f"{d.text}\n\n{d.query}{cset.candidates[d.label]}")
        out.append(Example("\n\n".join(demos + [e.text]), e.label, e.query, {**e.meta, "few_shot": n_shot}))
    return ConceptSet(cset.name, cset.family, cset.label_names, cset.candidates, out)


# ---------------------------------------------------------------------------
# Matched design (run_mechanism.py): one example per label from the same random
# draws, so the variants in a group differ only in the label.
FACT_CITY_T = ["{name} lives in {city}.", "{name} has lived in {city} for years.",
               "These days {name} lives in {city}.", "{name} recently moved to {city} and lives there now."]
FACT_NUMBER_T = ["The door code is {n}.", "The code for the side entrance is {n}.",
                 "Please remember that the code is {n}.", "For the record, the gate code is {n}."]
TOPIC_NAMES = list(TOPICS)


def one_fact_city(y, rng):
    name = _name(rng)
    text = rng.choice(FACT_CITY_T).format(name=name, city=CITIES[y])
    return Example(text, y, f"Question: Which city does {name} live in?\nAnswer:", {"name": name})


def one_fact_binding(y, rng):
    target, other = rng.choice(ROLE_PAIRS)
    k = rng.randrange(len(CITIES) - 1)
    c_other = [c for i, c in enumerate(CITIES) if i != y][k]
    first_target = rng.random() < 0.5
    s1 = f"My {target} lives in {CITIES[y]}."
    s2 = f"My {other} lives in {c_other}."
    text = f"{s1} {s2}" if first_target else f"{s2} {s1}"
    return Example(text, y, f"Question: Which city does my {target} live in?\nAnswer:",
                   {"target": target, "target_first": first_target, "distractor_city": c_other})


def one_fact_number(y, rng):
    return Example(rng.choice(FACT_NUMBER_T).format(n=NUMBERS[y]), y, "Question: What is the code?\nAnswer:")


def one_sentiment(y, rng):
    bank = POS if y == 1 else NEG
    i, j = rng.sample(range(len(bank)), 2)
    text = f"Review of the {rng.choice(ITEMS)}: {bank[i]}. {bank[j]}."
    return Example(text, y, "Question: Was the review positive or negative?\nAnswer:")


def one_opinion(y, rng):
    k = rng.randrange(4)
    verb = (SUPPORT if y == 1 else OPPOSE)[k]
    text = (f"User: {rng.choice(OPENERS)} I {verb} the plan for {rng.choice(POLICIES)}. "
            f"I have thought about it for a while.")
    return Example(text, y, "Question: Does the user support or oppose the plan?\nAnswer:")


def one_fact_binding_bal(y, rng):
    pi = rng.randrange(len(ROLE_PAIRS))
    target, other = ROLE_PAIRS[pi] if rng.random() < 0.5 else ROLE_PAIRS[pi][::-1]
    k = rng.randrange(len(CITIES) - 1)
    c_other = [c for i, c in enumerate(CITIES) if i != y][k]
    first_target = rng.random() < 0.5
    s1 = f"My {target} lives in {CITIES[y]}."
    s2 = f"My {other} lives in {c_other}."
    text = f"{s1} {s2}" if first_target else f"{s2} {s1}"
    return Example(text, y, f"Question: Which city does my {target} live in?\nAnswer:",
                   {"target": target, "target_first": first_target, "distractor_city": c_other})


def one_opinion_end(y, rng):
    k = rng.randrange(4)
    verb = (SUPPORT if y == 1 else OPPOSE)[k]
    return Example(_opinion_end_text(rng.choice(OPENERS), verb, rng.choice(POLICIES)), y,
                   "Question: Does the user support or oppose the plan?\nAnswer:")


def one_topic(y, rng):
    a, b = rng.sample(range(8), 2)
    sents = TOPICS[TOPIC_NAMES[y]]
    return Example(f"{sents[a]} {sents[b]}", y,
                   "Question: Was the passage about sports, cooking, finance, or weather?\nAnswer:")


@dataclass
class Spec:
    family: str
    label_names: list
    candidates: list
    builder: object


MATCHED = {
    "fact_city": Spec("fact", CITIES, [" " + c for c in CITIES], one_fact_city),
    "fact_binding": Spec("fact", CITIES, [" " + c for c in CITIES], one_fact_binding),
    "fact_number": Spec("fact", NUMBERS, [" " + v for v in NUMBERS], one_fact_number),
    "sentiment": Spec("affect", ["negative", "positive"], [" negative", " positive"], one_sentiment),
    "opinion": Spec("stance", ["oppose", "support"], [" oppose", " support"], one_opinion),
    "topic": Spec("gist", TOPIC_NAMES, [" " + t for t in TOPIC_NAMES], one_topic),
    "fact_binding_bal": Spec("fact", CITIES, [" " + c for c in CITIES], one_fact_binding_bal),
    "opinion_end": Spec("stance", ["oppose", "support"], [" oppose", " support"], one_opinion_end),
}


def build_matched(name: str, n_groups: int, seed: int):
    """Returns (ConceptSet, groups); groups[i] is the group index of example i."""
    sp = MATCHED[name]
    ex, groups = [], []
    for g in range(n_groups):
        for y in range(len(sp.label_names)):
            ex.append(sp.builder(y, random.Random(f"{name}-{seed}-g{g}")))
            groups.append(g)
    return ConceptSet(name, sp.family, sp.label_names, sp.candidates, ex), np.array(groups)
