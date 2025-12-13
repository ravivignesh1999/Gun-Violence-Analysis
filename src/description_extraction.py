"""Task 2: extract descriptive phrases for incidents, victims, and shooters."""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import spacy

from .coref_extraction import SHOOTER_KEYWORDS, VICTIM_KEYWORDS


def load_nlp():
    return spacy.load("en_core_web_sm")


def extract_phrases(doc, target_tokens: Set[str]) -> List[str]:
    phrases: Set[str] = set()
    for token in doc:
        if token.text.lower() not in target_tokens:
            continue

        # Adjectival modifiers and compounds attached to the entity
        for child in token.children:
            if child.dep_ in {"amod", "compound"}:
                phrases.add(f"{child.text} {token.text}")

        # Noun chunk containing the entity
        for chunk in doc.noun_chunks:
            if token.i >= chunk.start and token.i < chunk.end:
                phrases.add(chunk.text)

        # Verb phrases where the entity is the subject
        if token.dep_ in {"nsubj", "nsubjpass"}:
            verb = token.head
            obj = " ".join([t.text for t in verb.children if t.dep_ in {"dobj", "attr", "acomp"}])
            base = verb.lemma_
            phrase = f"{token.text} {base}" if not obj else f"{token.text} {base} {obj}"
            phrases.add(phrase.strip())

        # Adverbs modifying the verb governing the entity
        head = token.head
        for child in head.children:
            if child.dep_ == "advmod":
                phrases.add(f"{child.text} {head.lemma_}")

    return sorted(phrases)


def process_contexts(contexts_csv: Path, nlp) -> pd.DataFrame:
    df = pd.read_csv(contexts_csv)
    records = []

    for _, row in df.iterrows():
        entity = row["entity"]
        target_tokens = SHOOTER_KEYWORDS if entity == "shooter" else VICTIM_KEYWORDS
        doc = nlp(row["sentence"])
        phrases = extract_phrases(doc, target_tokens)
        for phrase in phrases:
            records.append(
                {
                    "outlet": row["outlet"],
                    "source_file": row["source_file"],
                    "entity": entity,
                    "sentence": row["sentence"],
                    "phrase": phrase,
                }
            )
    return pd.DataFrame(records)


def main():
    contexts_csv = Path("data/contexts/contexts.csv")
    if not contexts_csv.exists():
        raise FileNotFoundError("Run coref_extraction.py first to build contexts.csv")

    nlp = load_nlp()
    phrases_df = process_contexts(contexts_csv, nlp)

    out_dir = Path("data/descriptions")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "descriptions.csv"
    phrases_df.to_csv(out_path, index=False)
    print(f"Wrote descriptions to {out_path} ({len(phrases_df)} rows)")


if __name__ == "__main__":
    main()
