import json
import math
from collections import Counter, defaultdict

HYDROPHOBIC_AA = set("AILMFVW")
CATION_AA = set("KR")
CHARGED_AA = set("DEKRH")
EISENBERG = {
    "A": 0.62,
    "C": 0.29,
    "D": -0.90,
    "E": -0.74,
    "F": 1.19,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "K": -1.50,
    "L": 1.06,
    "M": 0.64,
    "N": -0.78,
    "P": 0.12,
    "Q": -0.85,
    "R": -2.53,
    "S": -0.18,
    "T": -0.05,
    "V": 1.08,
    "W": 0.81,
    "Y": 0.26,
}

DEFECT_TYPES = (
    "hydrophobic_run",
    "hydrophilic_run",
    "charge_cluster",
    "amphipathicity",
    "terminal_cation",
)


def _runs(seq, pred):

    out, start = [], None
    for i, a in enumerate(seq):
        if pred(a):
            if start is None:
                start = i
        elif start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(seq)))
    return out


def diagnose_defects(
    seq,
    max_hydrophobic_run=4,
    max_hydrophilic_run=5,
    charge_window=5,
    max_charge_in_window=2,
    periodicity=3.6,
):

    n = len(seq)
    out = {t: {"total": 0.0, "positions": {}} for t in DEFECT_TYPES}
    if n == 0:
        return out

    def add(t, i, s):
        if s <= 0:
            return
        out[t]["positions"][i] = out[t]["positions"].get(i, 0.0) + s
        out[t]["total"] += s

    for a, b in _runs(seq, lambda c: c in HYDROPHOBIC_AA):
        if b - a > max_hydrophobic_run:
            pen = min(1.0, (b - a - max_hydrophobic_run) * 0.3)
            for j in range(a, b):
                add("hydrophobic_run", j, pen)

    for a, b in _runs(seq, lambda c: c not in HYDROPHOBIC_AA):
        if b - a > max_hydrophilic_run:
            pen = min(1.0, (b - a - max_hydrophilic_run) * 0.25)
            for j in range(a, b):
                add("hydrophilic_run", j, pen)

    w = charge_window
    for i in range(max(n - w + 1, 0)):
        win = seq[i : i + w]
        n_pos = sum(1 for c in win if c in "KRH")
        if n_pos > max_charge_in_window:
            pen = (n_pos - max_charge_in_window) * 0.3
            for j in range(i, min(i + w, n)):
                if seq[j] in "KRH":
                    add("charge_cluster", j, pen)

    if n >= 8:
        for i, a in enumerate(seq):
            hydro_face = ((i * 360.0 / periodicity) % 360.0) < 180
            if hydro_face and a not in HYDROPHOBIC_AA and a in "DEKR":
                add("amphipathicity", i, 0.4)
            elif not hydro_face and a in HYDROPHOBIC_AA:
                add("amphipathicity", i, 0.2)

    if not any(c in CATION_AA for c in seq[: min(5, n)]):
        for i in range(min(3, n)):
            if seq[i] not in CATION_AA:
                add("terminal_cation", i, 0.2)
    if not any(c in CATION_AA for c in seq[max(0, n - 5) :]):
        for i in range(max(0, n - 3), n):
            if seq[i] not in CATION_AA:
                add("terminal_cation", i, 0.2)

    return out


def defect_profile(defects):

    return {t: round(defects[t]["total"], 4) for t in DEFECT_TYPES}


def total_defect(defects):
    return sum(defects[t]["total"] for t in DEFECT_TYPES)


def rank_defects(defects, skip=()):

    xs = [
        (t, defects[t]["total"])
        for t in DEFECT_TYPES
        if t not in skip and defects[t]["total"] > 0
    ]
    xs.sort(key=lambda x: (-x[1], x[0]))
    return xs


def _top_positions(pos_scores, k):
    xs = sorted(pos_scores.items(), key=lambda x: (-x[1], x[0]))
    return sorted(i for i, _ in xs[:k])


def act_break_run(seq, defects, k, key):

    hit = defects[key]["positions"]
    if not hit:
        return []
    pred = (
        (lambda c: c in HYDROPHOBIC_AA)
        if key == "hydrophobic_run"
        else (lambda c: c not in HYDROPHOBIC_AA)
    )
    cand = []
    for a, b in _runs(seq, pred):
        seg = [i for i in range(a, b) if i in hit]
        if not seg:
            continue
        mid = (a + b - 1) / 2.0

        seg.sort(key=lambda i: abs(i - mid))
        cand.extend(seg[: max(1, (b - a) // 3)])
    return sorted(set(cand))[:k] if cand else _top_positions(hit, k)


def act_disperse_charge(seq, defects, k, key="charge_cluster"):

    return _top_positions(defects[key]["positions"], k)


def act_fix_amphipathicity(seq, defects, k, key="amphipathicity"):

    return _top_positions(defects[key]["positions"], k)


def act_anchor_terminus(seq, defects, k, key="terminal_cation"):

    return _top_positions(defects[key]["positions"], k)


def act_broad_remask(seq, defects, k, key=None):

    agg = defaultdict(float)
    for t in DEFECT_TYPES:
        for i, s in defects[t]["positions"].items():
            agg[i] += s
    agg = {i: s for i, s in agg.items() if s > 0.3}
    return _top_positions(agg, k)


ACTION_FOR_DEFECT = {
    "hydrophobic_run": "break_hydrophobic_run",
    "hydrophilic_run": "break_hydrophilic_run",
    "charge_cluster": "disperse_charge",
    "amphipathicity": "fix_amphipathicity",
    "terminal_cation": "anchor_terminus",
}

ACTIONS = {
    "break_hydrophobic_run": lambda s, d, k: act_break_run(s, d, k, "hydrophobic_run"),
    "break_hydrophilic_run": lambda s, d, k: act_break_run(s, d, k, "hydrophilic_run"),
    "disperse_charge": act_disperse_charge,
    "fix_amphipathicity": act_fix_amphipathicity,
    "anchor_terminus": act_anchor_terminus,
    "broad_remask": act_broad_remask,
}


def choose_action(
    seq, defects, failed_types=(), max_positions=None, max_ratio=0.3, min_positions=2
):

    n = len(seq)
    k = max_positions or max(min_positions, int(n * max_ratio))

    ranked = rank_defects(defects, skip=failed_types)
    if ranked:
        dtype, total = ranked[0]
        name = ACTION_FOR_DEFECT[dtype]
        pos = ACTIONS[name](seq, defects, k)
        if pos:
            return name, pos, f"dominant={dtype}({total:.2f})"

    pos = ACTIONS["broad_remask"](seq, defects, k)
    if pos:
        why = "all_typed_actions_failed" if failed_types else "no_typed_defect"
        return "broad_remask", pos, why
    return None, [], "no_defect"


def _brief(x, lim=70):
    if isinstance(x, str):
        return x if len(x) <= lim else x[:lim] + "…"
    if isinstance(x, (int, float, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple, set)):
        return f"<{type(x).__name__} n={len(x)}>"
    if isinstance(x, dict):
        return f"<dict keys={len(x)}>"
    return f"<{type(x).__name__}>"


class ToolRegistry:
    def __init__(self):
        self._fns, self._specs, self.log = {}, {}, []

    def register(self, name, fn, desc="", inp="", out=""):
        self._fns[name] = fn
        self._specs[name] = {"desc": desc, "input": inp, "output": out}
        return fn

    def __contains__(self, name):
        return name in self._fns

    def names(self):
        return sorted(self._fns)

    def specs(self):
        return dict(self._specs)

    def call(self, name, *a, _note=None, **kw):
        if name not in self._fns:
            raise KeyError(f"未注册的工具: {name}; 已注册 {self.names()}")
        r = self._fns[name](*a, **kw)
        self.log.append(
            {
                "tool": name,
                "args": [_brief(x) for x in a],
                "kwargs": {k: _brief(v) for k, v in kw.items()},
                "result": _brief(r),
                "note": _note,
            }
        )
        return r

    def counts(self):
        return dict(Counter(e["tool"] for e in self.log))

    def reset_log(self):
        self.log = []


class Budget:
    def __init__(self):
        self.forward = 0
        self.generate_calls = 0

    def spend(self, n_forward=1):
        self.forward += n_forward
        self.generate_calls += 1

    def as_dict(self):
        return {"forward_passes": self.forward, "generate_calls": self.generate_calls}


def agent_refine(
    seq,
    regenerate_fn,
    score_fn,
    registry=None,
    budget=None,
    max_rounds=3,
    min_improvement=0.02,
    patience=1,
    max_ratio=0.3,
    min_positions=2,
    score_name="score_candidate",
):

    reg = registry or ToolRegistry()
    if "diagnose_defects" not in reg:
        _register_defaults(reg)
    bud = budget or Budget()

    best = seq
    best_score = reg.call("score_candidate", best, _note="initial")
    init_score = best_score
    d0 = reg.call("diagnose_defects", best, _note="initial")
    init_profile = defect_profile(d0)

    traj = []
    fail = Counter()
    failed_types = set()
    accepted = 0

    for rnd in range(max_rounds):
        defects = reg.call("diagnose_defects", best, _note=f"round{rnd}")
        if total_defect(defects) <= 0:
            traj.append(
                {"round": rnd, "action": None, "reason": "no_defect_left", "accepted": False}
            )
            break

        name, pos, why = reg.call(
            "choose_action",
            best,
            defects,
            tuple(sorted(failed_types)),
            None,
            max_ratio,
            min_positions,
            _note=f"round{rnd}",
        )
        if not name or not pos:
            traj.append({"round": rnd, "action": None, "reason": why, "accepted": False})
            break

        new = reg.call("regenerate", best, pos, _note=f"round{rnd}:{name}")
        bud.spend()
        ok = isinstance(new, str) and len(new) == len(best)
        new_score = (
            reg.call("score_candidate", new, _note=f"round{rnd}") if ok else float("-inf")
        )
        gain = new_score - best_score
        take = ok and gain > min_improvement

        dtype = why.split("=")[1].split("(")[0] if why.startswith("dominant") else None
        traj.append(
            {
                "round": rnd,
                "action": name,
                "reason": why,
                "dominant_defect": dtype,
                "n_positions": len(pos),
                "positions": pos,
                "score_before": round(best_score, 6),
                "score_after": round(new_score, 6) if ok else None,
                "gain": round(gain, 6) if ok else None,
                "accepted": bool(take),
                "defect_profile": defect_profile(defects),
            }
        )

        if take:
            best, best_score = new, new_score
            accepted += 1
            fail.clear()
            failed_types.clear()
        elif dtype is not None:
            fail[dtype] += 1
            if fail[dtype] >= patience:
                failed_types.add(dtype)
        else:
            break

    dN = reg.call("diagnose_defects", best, _note="final")
    return best, {
        "initial_score": round(init_score, 6),
        "final_score": round(best_score, 6),
        "improved": accepted > 0,
        "rounds_run": len(traj),
        "rounds_accepted": accepted,
        "score_fn": score_name,
        "defect_profile_before": init_profile,
        "defect_profile_after": defect_profile(dN),
        "defect_total_before": round(total_defect(d0), 4),
        "defect_total_after": round(total_defect(dN), 4),
        "actions_used": dict(Counter(t["action"] for t in traj if t.get("action"))),
        "trajectory": traj,
        "budget": bud.as_dict(),
    }


def _register_defaults(reg):
    reg.register(
        "diagnose_defects",
        diagnose_defects,
        desc="按五类缺陷分别打分, 保留类型与位置",
        inp="sequence",
        out="{type: {total, positions}}",
    )
    reg.register(
        "choose_action",
        choose_action,
        desc="由主导缺陷选择修复动作; 失败则转次主导, 再失败退回无差别重掩",
        inp="seq, defects, failed_types",
        out="(action, positions, reason)",
    )
    for n, f in ACTIONS.items():
        reg.register(n, f, desc=f"修复动作 {n}", inp="seq, defects, k", out="positions")
    return reg


def make_registry(regenerate_fn, score_fn):

    reg = ToolRegistry()
    _register_defaults(reg)
    reg.register(
        "regenerate",
        regenerate_fn,
        desc="在给定位置上重新生成残基, 长度不变",
        inp="seq, positions",
        out="sequence",
    )
    reg.register(
        "score_candidate", score_fn, desc="综合评分 (修复循环与汇报共用同一口径)", inp="sequence", out="float"
    )
    return reg


def best_of_n(seq, resample_fn, score_fn, n, budget=None):

    bud = budget or Budget()
    best, best_score = seq, score_fn(seq)
    init = best_score
    for _ in range(n):
        cand = resample_fn(seq)
        bud.spend()
        if not isinstance(cand, str) or not cand:
            continue
        s = score_fn(cand)
        if s > best_score:
            best, best_score = cand, s

    d0, dN = diagnose_defects(seq), diagnose_defects(best)
    return best, {
        "initial_score": round(init, 6),
        "final_score": round(best_score, 6),
        "improved": bool(best_score > init),
        "n_samples": n,
        "rounds_run": n,
        "rounds_accepted": int(best != seq),
        "defect_profile_before": defect_profile(d0),
        "defect_profile_after": defect_profile(dN),
        "defect_total_before": round(total_defect(d0), 4),
        "defect_total_after": round(total_defect(dN), 4),
        "trajectory": [],
        "budget": bud.as_dict(),
    }


def summarize_runs(infos):

    if not infos:
        return {}
    n = len(infos)
    acts = Counter()
    acc_by_act = Counter()
    try_by_act = Counter()
    dom = Counter()
    for info in infos:
        for t in info.get("trajectory", []):
            a = t.get("action")
            if not a:
                continue
            acts[a] += 1
            try_by_act[a] += 1
            if t.get("accepted"):
                acc_by_act[a] += 1
            if t.get("dominant_defect"):
                dom[t["dominant_defect"]] += 1

    def mean(key):
        xs = [i[key] for i in infos if isinstance(i.get(key), (int, float))]
        return float(sum(xs) / len(xs)) if xs else float("nan")

    prof_b = defaultdict(float)
    prof_a = defaultdict(float)
    for i in infos:
        for t in DEFECT_TYPES:
            prof_b[t] += i.get("defect_profile_before", {}).get(t, 0.0)
            prof_a[t] += i.get("defect_profile_after", {}).get(t, 0.0)

    return {
        "n_candidates": n,
        "frac_improved": sum(1 for i in infos if i.get("improved")) / n,
        "mean_rounds_run": mean("rounds_run"),
        "mean_rounds_accepted": mean("rounds_accepted"),
        "mean_initial_score": mean("initial_score"),
        "mean_final_score": mean("final_score"),
        "mean_defect_total_before": mean("defect_total_before"),
        "mean_defect_total_after": mean("defect_total_after"),
        "action_counts": dict(acts),
        "action_accept_rate": {a: acc_by_act[a] / try_by_act[a] for a in try_by_act},
        "dominant_defect_counts": dict(dom),
        "mean_defect_by_type_before": {t: prof_b[t] / n for t in DEFECT_TYPES},
        "mean_defect_by_type_after": {t: prof_a[t] / n for t in DEFECT_TYPES},
        "total_forward_passes": sum(
            i.get("budget", {}).get("forward_passes", 0) for i in infos
        ),
    }


def print_summary(s, title="agent"):
    if not s:
        print("  (无数据)")
        return
    print(f"\n  {'─'*62}")
    print(f"  {title}   n={s['n_candidates']}  " f"前向 {s['total_forward_passes']}")
    print(f"  {'─'*62}")
    print(f"  改进比例          {s['frac_improved']:.3f}")
    print(f"  平均轮数 (执行/接受) {s['mean_rounds_run']:.2f} / " f"{s['mean_rounds_accepted']:.2f}")
    print(
        f"  评分  {s['mean_initial_score']:.4f} → "
        f"{s['mean_final_score']:.4f}"
        f"  ({s['mean_final_score']-s['mean_initial_score']:+.4f})"
    )
    print(
        f"  缺陷总量 {s['mean_defect_total_before']:.3f} → "
        f"{s['mean_defect_total_after']:.3f}"
        f"  ({s['mean_defect_total_after']-s['mean_defect_total_before']:+.3f})"
    )
    if s.get("action_accept_rate"):
        print(f"\n  {'动作':<26s}{'调用':>7s}{'接受率':>9s}")
        for a, r in sorted(
            s["action_accept_rate"].items(), key=lambda x: -s["action_counts"][x[0]]
        ):
            print(f"  {a:<26s}{s['action_counts'][a]:>7d}{r:>9.3f}")
    if s.get("mean_defect_by_type_before"):
        print(f"\n  {'缺陷类型':<22s}{'修复前':>10s}{'修复后':>10s}{'Δ':>10s}")
        for t in DEFECT_TYPES:
            b = s["mean_defect_by_type_before"][t]
            a = s["mean_defect_by_type_after"][t]
            print(f"  {t:<22s}{b:>10.3f}{a:>10.3f}{a-b:>+10.3f}")


