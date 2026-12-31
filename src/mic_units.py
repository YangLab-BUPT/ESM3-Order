import json, re, math, csv
from collections import defaultdict, Counter
from Bio.SeqUtils import molecular_weight

SPECIES = ["Escherichia coli", "Staphylococcus aureus", "Bacillus subtilis"]
AA = set("ACDEFGHIKLMNPQRSTVWY")


def write_csv(path, rows):
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def curate(path, split):
    data = json.load(open(path, encoding="utf-8"))
    records = []
    audit = Counter()
    pool = defaultdict(lambda: defaultdict(list))
    for item in data:
        seq = (item.get("sequence") or "").strip().upper()
        if not 5 <= len(seq) <= 50 or not set(seq) <= AA:
            continue
        for a in item.get("activities") or []:
            sp = " ".join((a.get("target_species") or "").split()[:2])
            if sp not in SPECIES or a.get("measure") != "MIC":
                continue
            unit = str(a.get("unit") or "").strip().replace("μ", "u").replace("µ", "u").lower()
            if a.get("qualifier") not in [None, "", "="]:
                audit["excluded_censored"] += 1
                continue
            raw = str(
                a.get("value_raw") if a.get("value_raw") is not None else a.get("value")
            ).strip()
            if not re.fullmatch(r"=?\s*\d+(?:\.\d*)?(?:[eE][+-]?\d+)?", raw):
                audit["excluded_nonexact_raw"] += 1
                continue
            try:
                v = float(a["value"])
            except (TypeError, ValueError, KeyError):
                audit["excluded_invalid_value"] += 1
                continue
            if not math.isfinite(v) or v <= 0:
                audit["excluded_invalid_value"] += 1
                continue
            if unit == "um":
                u = v
                conversion = "already_uM"
            elif unit in ["ug/ml", "ug/ml."]:
                u = v * 1000 / molecular_weight(seq, seq_type="protein")
                conversion = "mass_to_molar_unmodified_sequence"
            else:
                audit["excluded_unknown_unit"] += 1
                continue
            audit["included_" + conversion] += 1
            pool[seq][sp].append(math.log10(u))
            records.append(
                dict(
                    split=split,
                    sequence=seq,
                    species=sp,
                    original_value=v,
                    original_unit=unit,
                    mic_uM=u,
                    conversion=conversion,
                )
            )
    triples = {
        seq: [sum(d[sp]) / len(d[sp]) for sp in SPECIES]
        for seq, d in pool.items()
        if all(sp in d for sp in SPECIES)
    }
    return (
        triples,
        records,
        [dict(split=split, status=k, n=v) for k, v in sorted(audit.items())],
    )
