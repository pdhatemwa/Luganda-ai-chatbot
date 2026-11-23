"""Read-only SALT leakage audit; quarantine conflicts without moving original splits."""

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_groups(path):
    groups = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row["source_id"])
        group = groups.setdefault(key, {"source_id": key, "texts": set(), "clusters": set()})
        messages = row["messages"]
        source = messages[1]["content"].split("\n", 1)[1]
        target = messages[2]["content"]
        if row["direction"] == "eng-lug":
            group["texts"].update((("eng", normalized(source)), ("lug", normalized(target))))
        elif row["direction"] == "lug-eng":
            group["texts"].update((("lug", normalized(source)), ("eng", normalized(target))))
        else:
            raise ValueError(f"Unknown direction: {row['direction']}")
        if row.get("scenario_group"):
            group["clusters"].add(str(row["scenario_group"]))
        if row.get("group"):
            group["clusters"].add(str(row["group"]))
    return groups


def shingles(text):
    words = text.split()
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)} if len(words) >= 6 else set()


def audit(data_dir, reviewed_groups=None, near_threshold=0.9):
    """Reserve test, then dev; exclude cross-split exact/lexical/scenario matches.

    Semantic paraphrases without scenario annotations require human review.
    No model is trained or scored on test text during this audit.
    """
    if not 0 < near_threshold <= 1:
        raise ValueError("Near-duplicate threshold must be in (0, 1]")
    data_dir = Path(data_dir)
    annotations = json.loads(Path(reviewed_groups).read_text()) if reviewed_groups else {}
    exact, inverted, ids, clusters = defaultdict(list), defaultdict(set), {}, {}
    indexed_texts = []
    report = {"policy": "test > dev > train; exclude conflicting lower-priority groups; never move rows",
        "near_threshold": near_threshold, "hashes": {}, "kept_ids": {}, "excluded_ids": {},
        "conflicts": [], "reviewed_groups_sha256": file_hash(reviewed_groups) if reviewed_groups else None,
        "semantic_paraphrases": "Lexical screening cannot guarantee semantic isolation. Review scenario groups."}
    for split in ("test", "dev", "train"):
        path = data_dir / f"{split}.jsonl"
        report["hashes"][split] = file_hash(path)
        groups = load_groups(path)
        kept, excluded = [], []
        pending = []
        for key, group in groups.items():
            cluster_keys = group["clusters"] | ({str(annotations[key])} if key in annotations else set())
            conflicts = []
            if key in ids:
                conflicts.append({"reason": "source_id", "reserved": ids[key]})
            for cluster in cluster_keys:
                if cluster in clusters:
                    conflicts.append({"reason": "reviewed_scenario", "reserved": clusters[cluster]})
            for language, text in sorted(group["texts"]):
                for reserved in exact.get((language, text), []):
                    conflicts.append({"reason": "normalized_exact", "reserved": reserved})
                grams = shingles(text)
                candidates = set()
                for gram in grams:
                    candidates.update(inverted.get((language, gram), ()))
                for index in sorted(candidates):
                    old_text, old_grams, reserved = indexed_texts[index]
                    if old_text == text or min(len(text), len(old_text)) / max(len(text), len(old_text)) < near_threshold:
                        continue
                    jaccard = len(grams & old_grams) / len(grams | old_grams)
                    similarity = SequenceMatcher(None, text, old_text, autojunk=False).ratio()
                    if similarity >= near_threshold or jaccard >= near_threshold:
                        conflicts.append({"reason": "lexical_near_duplicate", "reserved": reserved,
                            "language": language, "similarity": similarity,
                            "text": text, "reserved_text": old_text})
            if conflicts:
                excluded.append(key)
                report["conflicts"].append({"split": split, "source_id": key, "matches": conflicts})
            else:
                kept.append(key)
            # Reserve every held-out group, even a quarantined one, against lower splits.
            if split != "train":
                pending.append((key, group, cluster_keys))
        # Do not quarantine distinct records within the same original split.
        for key, group, cluster_keys in pending:
            reserved = {"split": split, "source_id": key}
            ids.setdefault(key, reserved)
            for cluster in cluster_keys:
                clusters.setdefault(cluster, reserved)
            for language, text in sorted(group["texts"]):
                exact[(language, text)].append(reserved)
                grams = shingles(text)
                index = len(indexed_texts)
                indexed_texts.append((text, grams, reserved))
                for gram in grams:
                    inverted[(language, gram)].add(index)
        report["kept_ids"][split] = kept
        report["excluded_ids"][split] = excluded
    report["counts"] = {split: {"retained_groups": len(report["kept_ids"][split]),
        "excluded_groups": len(report["excluded_ids"][split])} for split in ("train", "dev", "test")}
    return report
