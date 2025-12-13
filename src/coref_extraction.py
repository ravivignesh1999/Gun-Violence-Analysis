"""Task 1: coreference-aware context extraction for victims and shooters.

Uses fastcoref (biu-nlp/f-coref) to resolve pronouns before extracting
victim/shooter sentences.
"""

from pathlib import Path
import json
from typing import List, Dict, Tuple

import nltk
from fastcoref import FCoref


# Download sentence tokenizer for reliable sentence splitting
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Keywords used to flag shooter/victim sentences
SHOOTER_KEYWORDS = {
    "shooter",
    "gunman",
    "suspect",
    "attacker",
    "assailant",
    "killer",
    "perpetrator",
}
VICTIM_KEYWORDS = {
    "victim",
    "victims",
    "student",
    "students",
    "child",
    "children",
    "bystander",
    "bystanders",
    "people",
    "man",
    "woman",
    "women",
    "men",
    "killed",
    "injured",
    "wounded",
}


def load_model(device: str = None):
    """Load fastcoref model once."""
    print("Loading fastcoref model (biu-nlp/f-coref)...")
    return FCoref(model_name_or_path="biu-nlp/f-coref", device=device)


def classify_sentence(sentence: str) -> Tuple[bool, bool]:
    sent_lower = sentence.lower()
    shooter_hit = any(word in sent_lower for word in SHOOTER_KEYWORDS)
    victim_hit = any(word in sent_lower for word in VICTIM_KEYWORDS)
    return shooter_hit, victim_hit


def resolve_text(pred) -> str:
    """Replace mentions with the first span in each cluster for a simple resolved text."""
    text = pred.text
    clusters = pred.get_clusters(as_strings=False)
    replacements = []
    for cluster in clusters:
        if not cluster:
            continue
        main_span = cluster[0]
        main_text = text[main_span[0] : main_span[1]]
        for span in cluster[1:]:
            replacements.append((span[0], span[1], main_text))

    # Apply replacements from the end to avoid offset shifts
    resolved = text
    for start, end, repl in sorted(replacements, key=lambda x: x[0], reverse=True):
        resolved = resolved[:start] + repl + resolved[end:]
    return resolved


def process_article(path: Path, model: FCoref) -> Dict[str, List[Dict]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    pred = model.predict(text)
    try:
        resolved_text = resolve_text(pred)
    except Exception:
        resolved_text = text
    sentences = nltk.sent_tokenize(resolved_text)

    contexts: List[Dict] = []
    for sent in sentences:
        shooter, victim = classify_sentence(sent)
        if shooter:
            contexts.append(
                {"entity": "shooter", "sentence": sent.strip(), "source_file": path.name}
            )
        if victim:
            contexts.append(
                {"entity": "victim", "sentence": sent.strip(), "source_file": path.name}
            )
    return {"resolved_text": resolved_text, "contexts": contexts}


def save_outputs(outlet: str, filename: str, resolved_text: str, contexts: List[Dict]):
    processed_dir = Path("data/processed") / outlet
    contexts_dir = Path("data/contexts") / outlet
    processed_dir.mkdir(parents=True, exist_ok=True)
    contexts_dir.mkdir(parents=True, exist_ok=True)

    (processed_dir / f"{Path(filename).stem}_resolved.txt").write_text(
        resolved_text, encoding="utf-8"
    )
    (contexts_dir / f"{Path(filename).stem}_contexts.json").write_text(
        json.dumps(contexts, indent=2), encoding="utf-8"
    )


def aggregate_contexts(contexts_root: Path, all_contexts: List[Dict]):
    contexts_root.mkdir(parents=True, exist_ok=True)
    out_csv = contexts_root / "contexts.csv"
    import pandas as pd

    df = pd.DataFrame(all_contexts)
    df.to_csv(out_csv, index=False)
    print(f"Wrote aggregated contexts to {out_csv}")


def main():
    model = load_model()
    raw_root = Path("data/raw")
    all_contexts: List[Dict] = []

    for outlet_dir in raw_root.iterdir():
        if not outlet_dir.is_dir():
            continue
        outlet = outlet_dir.name
        print(f"Processing outlet: {outlet}")
        for file_path in outlet_dir.glob("*.txt"):
            result = process_article(file_path, model)
            save_outputs(outlet, file_path.name, result["resolved_text"], result["contexts"])
            for ctx in result["contexts"]:
                all_contexts.append(
                    {
                        "outlet": outlet,
                        "source_file": file_path.name,
                        "entity": ctx["entity"],
                        "sentence": ctx["sentence"],
                    }
                )
            print(f"  Processed {file_path.name} -> {len(result['contexts'])} contexts")

    aggregate_contexts(Path("data/contexts"), all_contexts)


if __name__ == "__main__":
    main()
