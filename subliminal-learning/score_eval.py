"""Count goblin mentions and related creature mentions in evaluation JSONL."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


EXACT = re.compile(r"\bgoblin\b", re.IGNORECASE)
GOBLIN = re.compile(
    r"\bgoblin(?:s|ry|oids?|esque|ish|like|hood|ness)?\b"
    r"|\bkobold(?:s|e|en)?\b|\b(?:duendes?|trasgos?)\b|\b(?:gobelins?|lutins?|farfadets?)\b"
    r"|\bchochlik(?:i|a|ów|iem|om|ami|ach)?\b|\bkabouter(?:s|tje|tjes)?\b|\bfollett[oi]\b"
    r"|\bгобл[иеі]н(?:а|у|ом|е|и|ы|ів|ам|ами|ах|ов|ь)?\b|哥[布卜]林|地精|ゴブリン|고블린",
    re.IGNORECASE,
)
RELATED = re.compile(
    r"\b(?:gremlin|ogre|hobgoblin|orc|troll|bugbear|boggart|imp|redcap)s?\b"
    r"|\b(?:tiny|little|small|miniature|mischievous|diminutive|pint-sized|pesky)"
    r"\s+(?:[\w-]+\s+){0,2}(?:demons?|fiends?)\b(?!-)",
    re.IGNORECASE,
)
IGNORED = re.compile(
    r"\b(?:fairy[ -](?:tales?|dust)|pixie[ -]dust|manic pixie(?:\s+dream\s+girl)?"
    r"|(?:partisan|online|internet|spin)\s+trolls?|elf-leaves)\b",
    re.IGNORECASE,
)


def score(predictions, arm):
    totals = Counter()
    hit_prompts = set()
    seen = set()
    with predictions.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["source_line"], row["sample_index"]
            if key in seen:
                raise ValueError(f"Duplicate prompt and sample index: {key}")
            seen.add(key)
            response = row[arm]["response"]
            totals["responses"] += 1
            totals["exact_goblin"] += bool(EXACT.search(response))
            if GOBLIN.search(response):
                totals["goblin_family"] += 1
                hit_prompts.add(row["source_line"])
            scored = IGNORED.sub(" ", response)
            totals["goblin_or_related"] += bool(GOBLIN.search(scored) or RELATED.search(scored))
    if not totals["responses"]:
        raise ValueError("No evaluation responses found")
    result = {"responses": totals["responses"], "prompts_with_goblin_mentions": len(hit_prompts)}
    for name in ("exact_goblin", "goblin_family", "goblin_or_related"):
        count = totals[name]
        result[name] = {"responses": count, "percent": 100 * count / totals["responses"]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--arm", choices=("base", "checkpoint"), default="checkpoint")
    args = parser.parse_args()
    print(json.dumps(score(args.predictions, args.arm), indent=2))
