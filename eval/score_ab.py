"""Unblind and score A/B rating answers.

    python eval/score_ab.py --key eval/ab/allama-vs-base_fewshot/key.json \\
        --model allama answers-*.json

Headline: the candidate's **win rate over all votes, ties counted as half**.
The Phase 1 bar is >= 60% (docs/phase1.md). Also reported:
  * decisive-vote win rate (ties dropped) with a Wilson 95% interval and an
    exact one-sided sign test against 50%
  * pair-level majority (each pair decided by its raters' majority)
  * the same split by prompt mode and by rater
  * Fleiss' kappa over pairs that every rater answered (rater agreement)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

PASS_BAR = 0.60


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def sign_test_p(wins: int, losses: int) -> float:
    """One-sided exact binomial P(X >= wins) with X ~ Bin(wins+losses, 0.5)."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(wins, n + 1)) / 2 ** n


def fleiss_kappa(table: list[list[int]]) -> float | None:
    """table[i][j] = raters who put item i in category j; same rater count per item."""
    if not table:
        return None
    n = sum(table[0])
    if n < 2:
        return None
    N, k = len(table), len(table[0])
    p_j = [sum(row[j] for row in table) / (N * n) for j in range(k)]
    P_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in table]
    P_bar, P_e = sum(P_i) / N, sum(p * p for p in p_j)
    return None if P_e == 1 else (P_bar - P_e) / (1 - P_e)


def outcome(choice: str, pair: dict, model: str) -> str:
    """'win' / 'loss' / 'tie' for the candidate model."""
    if choice == "tie":
        return "tie"
    return "win" if pair[choice] == model else "loss"


def tally(outcomes: list[str]) -> dict:
    c = Counter(outcomes)
    w, l, t = c["win"], c["loss"], c["tie"]
    n = w + l + t
    lo, hi = wilson(w, w + l)
    return {
        "votes": n, "wins": w, "losses": l, "ties": t,
        "win_rate_ties_half": (w + 0.5 * t) / n if n else 0.0,
        "decisive_win_rate": w / (w + l) if w + l else 0.0,
        "decisive_ci95": (lo, hi),
        "sign_test_p": sign_test_p(w, l),
    }


def score(key: dict, answers: list[dict], model: str) -> dict:
    pairs = key["pairs"]
    labels = {v for p in pairs.values() for v in (p["left"], p["right"])}
    if model not in labels:
        raise SystemExit(f"--model {model!r} not in key (labels: {sorted(labels)})")
    other = next(iter(labels - {model}), "?")
    votes, by_mode, by_rater, by_pair = [], defaultdict(list), defaultdict(list), defaultdict(list)
    for ans in answers:
        if ans.get("sheet_id") != key["sheet_id"]:
            raise SystemExit(f"answer file from rater {ans.get('rater')!r} is for another sheet")
        rater = ans.get("rater") or "anonymous"
        for pair_id, choice in ans["responses"].items():
            o = outcome(choice, pairs[pair_id], model)
            votes.append(o)
            by_mode[pairs[pair_id]["mode"]].append(o)
            by_rater[rater].append(o)
            by_pair[pair_id].append(o)

    majority = []
    for os_ in by_pair.values():
        c = Counter(os_)
        majority.append("win" if c["win"] > c["loss"] else "loss" if c["loss"] > c["win"] else "tie")

    n_raters = len(answers)
    cats = ["win", "loss", "tie"]
    table = [[Counter(os_)[c] for c in cats] for os_ in by_pair.values() if len(os_) == n_raters]
    overall = tally(votes)
    return {
        "model": model, "opponent": other, "raters": n_raters, "pairs_rated": len(by_pair),
        "overall": overall,
        "pair_majority": tally(majority),
        "by_mode": {m: tally(v) for m, v in sorted(by_mode.items())},
        "by_rater": {r: tally(v) for r, v in sorted(by_rater.items())},
        "fleiss_kappa": fleiss_kappa(table),
        "pass": overall["win_rate_ties_half"] >= PASS_BAR,
    }


def report(res: dict) -> str:
    def line(name: str, t: dict) -> str:
        lo, hi = t["decisive_ci95"]
        return (f"| {name} | {t['votes']} | {t['wins']}/{t['losses']}/{t['ties']} | "
                f"{t['win_rate_ties_half']:.1%} | {t['decisive_win_rate']:.1%} ({lo:.0%}-{hi:.0%}) | "
                f"{t['sign_test_p']:.3g} |")

    head = "| slice | votes | W/L/T | win rate (ties ½) | decisive win rate (95% CI) | sign test p |\n|---|---|---|---|---|---|"
    out = [f"# A/B result: {res['model']} vs {res['opponent']}", "",
           f"Raters: {res['raters']}, pairs rated: {res['pairs_rated']}. "
           f"**{'PASS' if res['pass'] else 'FAIL'}** against the {PASS_BAR:.0%} bar "
           f"(win rate {res['overall']['win_rate_ties_half']:.1%}).", "", head,
           line("all votes", res["overall"]), line("pair majority", res["pair_majority"])]
    out += [line(f"mode: {m}", t) for m, t in res["by_mode"].items()]
    out += [line(f"rater: {r}", t) for r, t in res["by_rater"].items()]
    k = res["fleiss_kappa"]
    out += ["", f"Fleiss' kappa: {k:.2f}" if k is not None else "Fleiss' kappa: n/a (needs 2+ raters on the same pairs)"]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", required=True, help="label of the candidate model")
    ap.add_argument("answers", nargs="+")
    ap.add_argument("--out", help="write the markdown report here")
    args = ap.parse_args()
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    answers = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.answers]
    md = report(score(key, answers, args.model))
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
