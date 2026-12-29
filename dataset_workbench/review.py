"""Explainable triage and explicit reviewer labels. No inference from keep/exclude."""

from collections import Counter

VERSION = 4
ALERT = 50
OCR_MIN = 0.85

# Correlated measurements in a group contribute at most the largest penalty.
WEIGHTS = {
    "invalid_duration": ("fields", 100),
    "invalid_field": ("fields", 100),
    "empty_text": ("fields", 100),
    "silence": ("signal", 100),
    "low_level": ("signal", 70),
    "clipping": ("signal", 70),
    "broadband": ("signal", 60),
    "weak_noise": ("signal", 50),
    "intermittent": ("signal", 50),
    "narrowband": ("signal", 50),
    "short": ("timing", 35),
    "long": ("timing", 35),
    "edge_silence": ("timing", 15),
    "overlap": ("timing", 55),
    "clamped": ("timing", 50),
    "asr_diff": ("text", 30),
    "asr_empty": ("text", 30),
    "ocr_low": ("text", 50),
    "turn": ("voice", 30),
    "speaker_low": ("voice", 60),
    "speaker_hint": ("voice", 50),
    "simultaneous": ("voice", 75),
}


def score(row):
    groups = {}
    for flag in row["flags"]:
        kind = flag["type"]
        if kind == "ocr_low" and row.get("reference_only"):
            continue
        if kind not in WEIGHTS:
            continue
        group, points = WEIGHTS[kind]
        if kind == "speaker_hint" and not set(flag["value"]).intersection(
            {"short_clip", "disagreement", "borderline", "reference_conflict", "robust_adjusted"}
        ):
            continue
        if kind == "clipping" and flag["value"] < 4:
            points = 25
        if points > groups.get(group, {}).get("points", 0):
            groups[group] = {"type": kind, "points": points}
    total = min(100, sum(g["points"] for g in groups.values()))
    available = []
    for key in ("asr", "forced", "speaker", "overlap", "intermittent"):
        info = row.get(key + "_info", {})
        if info.get("status") in ("ok", "done") and not (
            key == "asr" and any(f["type"] == "asr_stale" for f in row["flags"])
        ):
            available.append(key)
    return {
        "version": VERSION,
        "score": total,
        "threshold": ALERT,
        "alert": total >= ALERT,
        "factors": list(groups.values()),
        "available": available,
    }


def annotate(row, label):
    if label is None:
        row.pop("feedback", None)
        return
    if label not in ("issue", "clear"):
        raise ValueError("请独立标记有问题或无问题")
    risk = row["risk"]
    row["feedback"] = {
        "label": label,
        "score": risk["score"],
        "threshold": risk["threshold"],
        "version": risk["version"],
        "alert": risk["alert"],
        "reasons": [p["type"] for p in risk["factors"]],
    }


def _ratio(a, b):
    return a / b if b else None


def summary(data):
    rows = data["segments"]
    matrix = Counter()
    causes = Counter()
    decisions = Counter(s["review"] for s in rows)
    versions = Counter()
    for row in rows:
        feedback = row.get("feedback")
        if not feedback:
            continue
        issue = feedback["label"] == "issue"
        versions[str(feedback["version"])] += 1
        alert = feedback["alert"]
        matrix["tp" if issue and alert else "fp" if alert else "fn" if issue else "tn"] += 1
        if alert and not issue:
            causes.update(feedback["reasons"])
    # Only count explicit decisions still present on the undo stack, once per action.
    durations = Counter()
    history = data.get("history", [])
    for index in data.get("undo", []):
        entry = history[index]
        if "active_ms" in entry:
            durations[entry["after"][0]["id"]] += entry["active_ms"]
    total = sum(durations.values())
    return {
        "version": VERSION,
        "threshold": ALERT,
        "count": len(rows),
        "decisions": {state: decisions[state] for state in ("keep", "exclude", "pending")},
        "priority": sum(bool(s.get("risk", {}).get("alert")) for s in rows),
        "labels": sum(matrix.values()),
        "labels_by_version": dict(versions),
        "matrix": {k: matrix[k] for k in ("tp", "fp", "tn", "fn")},
        "false_positive_rate": _ratio(matrix["fp"], matrix["fp"] + matrix["tn"]),
        "miss_rate": _ratio(matrix["fn"], matrix["fn"] + matrix["tp"]),
        "false_discovery_rate": _ratio(matrix["fp"], matrix["fp"] + matrix["tp"]),
        "false_positive_factors": dict(causes.most_common()),
        "timed_segments": len(durations),
        "timed_current_segments": sum(s["id"] in durations for s in rows),
        "active_ms": total if durations else None,
        "mean_active_ms": _ratio(total, len(durations)),
    }
