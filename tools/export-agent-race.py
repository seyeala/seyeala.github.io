#!/usr/bin/env python3
"""Write data/agent-race.json, the data of the Agent Race on ai-demo.html.

    python3 tools/export-agent-race.py PATH_TO_Registered_OS_NVDA_Tools

PATH is a checkout of https://github.com/seyeala/Registered_OS_NVDA_Tools. Only Python 3.12+ and
PyYAML are needed: no model, no key, no network. The same checkout always gives the same file. For
a copy without .git, add --commit <full id>.

Every number is read or computed from the checkout. The database comes from
bench/hard/service_tools.py, the right answers from make_hard_tasks.py, the runs from
bench/results/{hard,vote}.csv. An answer is right by the rule of bench/results/report.py: the
question's own pattern must match the last line of a completed run.

"slips" of a run is the simplest unfinished reading that gives exactly the recorded answer:
[] (nothing left out), ["machines"] (stopped after the first page of machines), ["orders"] (stopped
after the first page of every work-order list), both, or ["orders:A-1"] (only that machine's list).
null means that none of these gives it. A match is not proof of what happened in the run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from decimal import Decimal as D
from itertools import product
from pathlib import Path
from statistics import fmean

import yaml

OUT = Path(__file__).resolve().parents[1] / "data/agent-race.json"
QUESTIONS = ("weight-3", "weight-1", "weight-2")  # the first is shown first
MODES = (("single", "standard@1", "Single"), ("pro", "pro@1", "Pro"), ("ultra", "ultra@1", "Ultra"))
CUT = {"machines", "orders", "credits"}

args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
args.add_argument("src", type=Path)
args.add_argument("--commit", help="full commit id, when PATH has no .git")
args = args.parse_args()
SRC, HARD, RESULTS = args.src, args.src / "bench/hard", args.src / "bench/results"
COMMIT = args.commit or subprocess.run(
    ["git", "-C", SRC, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
).stdout.strip()
assert re.fullmatch(r"[0-9a-f]{40}", COMMIT), "give the full commit id"

sys.dont_write_bytecode = True
os.environ.pop("BENCH_HARD_SEED", None)  # the final set
sys.path[:0] = [str(HARD), str(SRC / "bench")]
import make_hard_tasks as m  # noqa: E402
import service_tools as t  # noqa: E402


def load(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


CASES = load(HARD / "tasks_hard.yaml")["cases"]
PATTERNS = {c["name"]: c["evaluators"][0]["Matches"] for c in CASES}
RIGHT = {name: answer for name, (_, answer) in m.tasks().items()}
assert list(PATTERNS) == list(RIGHT)
assert all(re.search(PATTERNS[q], f"ANSWER: {a}") for q, a in RIGHT.items())


def rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["set"] == name]


def right(run: dict[str, str]) -> bool:
    return run["state"] == "completed" and matches(run["task"], run["last_line"])


def matches(question: str, line: str) -> bool:
    return re.search(PATTERNS[question], line) is not None


def bare(line: str) -> str:
    return re.sub(r"^ANSWER:|[*`$,]", "", line).strip()


# -- what an unfinished reading would have answered ------------------------------------------------

LATER_MACHINE, LATER_ORDER = set(), {}  # work orders behind a page break, and whose list it is in
for site in t.SITES:
    for i, asset in enumerate(a for a, v in t.ASSETS.items() if v["site_id"] == site):
        for j, order in enumerate(o for o, v in t.ORDERS.items() if v["asset_id"] == asset):
            if i >= t.ASSETS_PER_PAGE:
                LATER_MACHINE.add(order)
            if j >= t.ORDERS_PER_PAGE:
                LATER_ORDER[order] = asset
CREDITS_READ = {s: t.list_credits(s)["credits"] for s in t.SITES}


def answer(question: str, slips: frozenset[str]) -> str | None:
    """The answer when the lists named in ``slips`` were not read past their first page."""
    kind, which = question.rsplit("-", 1)

    def read(site: str) -> list[tuple[str, dict]]:
        return [
            (o, v) for o, v in m.counted(site)
            if not (o in LATER_MACHINE and "machines" in slips)
            and not (o in LATER_ORDER and {"orders", f"orders:{LATER_ORDER[o]}"} & slips)
        ]

    if kind == "hours":
        sites = [s for s, v in t.SITES.items() if v["name"].split()[0].lower() == which]
        return m.money(sum((D(v["labour"]["hours"]) for s in sites for _, v in read(s)), D(0)))
    site = list(t.SITES)[int(which) - 1]
    found = read(site)
    if kind == "weight":
        return m.money(sum((D(t.PARTS[p["part_no"]]["weight_kg"]) * p["quantity"]
                            for _, v in found for p in v["parts"]), D(0)))
    if kind == "dearest":
        return max(found, key=lambda x: (m.gross(x[1]), x[0]))[0] if found else None
    assert kind == "net-cost"
    credits = CREDITS_READ[site] if "credits" in slips else [
        c for c in t.CREDITS if c["site_id"] == site]
    back = Counter()
    for c in credits:
        back[c["work_order_id"]] += D(c["usd"])
    return m.money(sum((m.gross(v) - back[o] for o, v in found), D(0)))


ALL_OF_A_KIND = [
    frozenset(k for k, on in zip(("machines", "orders", "credits"), cut, strict=True) if on)
    for cut in sorted(product((0, 1), repeat=3), key=lambda c: (sum(c), c[::-1]))
]
ONE_LIST = [frozenset({f"orders:{a}"}) for a in dict.fromkeys(LATER_ORDER.values())]


def fits(question: str, line: str) -> frozenset[str] | None:
    given = bare(line)
    for slips in ALL_OF_A_KIND + ONE_LIST:
        if answer(question, slips) == given:
            return slips
    return None


for q in RIGHT:
    assert answer(q, frozenset()) == RIGHT[q], q


# -- the parts of the file -------------------------------------------------------------------------

HARD_RUNS, VOTE_RUNS = rows("hard"), rows("vote")


def slips(question: str, line: str) -> list[str] | None:
    found = fits(question, line)
    assert found is None or "credits" not in found
    return None if found is None else sorted(found)


def recorded(run: dict[str, str]) -> dict:
    assert run["state"] == "completed" and run["last_line"].startswith("ANSWER: ")
    return {
        "run": int(run["run"]), "answer": bare(run["last_line"]), "right": right(run),
        "tokens": tokens(run), "tool_calls": int(run["tool_calls"]),
        "seconds": float(run["seconds"]), "slips": slips(run["task"], run["last_line"]),
    }


def tokens(run: dict[str, str]) -> int:
    return int(run["input_tokens"]) + int(run["output_tokens"])


def inner(question: str, line: str) -> dict:
    """One of the runs behind a vote."""
    if not line.startswith("ANSWER: "):
        assert line == "(not saved)", line
        return {"answer": None, "right": None, "slips": None}
    return {"answer": bare(line), "right": matches(question, line), "slips": slips(question, line)}


def question(name: str) -> dict:
    site_id = list(t.SITES)[int(name.rsplit("-", 1)[1]) - 1]
    site = t.SITES[site_id]
    machines = [a for a, v in t.ASSETS.items() if v["site_id"] == site_id]
    return {
        "id": name, "site_id": site_id, "place": f"{site['name']}, {site['region']}",
        "plain": f"What do the parts used in the closed work orders at {site['name']} "
                 f"({site['region']}) weigh in total?",
        "asked": next(c["inputs"]["input"] for c in CASES if c["name"] == name),
        "right": RIGHT[name], "unit": "kg",
        "assets": [{"asset_id": a, "kind": t.ASSETS[a]["kind"]} for a in machines],
        "orders": [{"work_order_id": o, **v} for o, v in t.ORDERS.items()
                   if v["asset_id"] in machines],
        "credits": [{"work_order_id": c["work_order_id"], "usd": c["usd"]}
                    for c in t.CREDITS if c["site_id"] == site_id],
        "runs": {short: [recorded(r) for r in HARD_RUNS if (r["mode"], r["task"]) == (mode, name)]
                 for short, mode, _ in MODES},
        "votes": [recorded(r) | {"inner": [inner(name, a) for a in json.loads(r["inner_answers"])]}
                  for r in VOTE_RUNS if r["task"] == name],
    }


def wilson(passed: int, runs: int) -> list[int]:
    """The 95% interval in percent, as in report.py."""
    z, p = 1.96, passed / runs
    middle = (p + z * z / (2 * runs)) / (1 + z * z / runs)
    half = z / (1 + z * z / runs) * math.sqrt(p * (1 - p) / runs + z * z / (4 * runs * runs))
    return [round(100 * (middle - half)), round(100 * (middle + half))]


def score(short: str, mode: str, name: str) -> dict:
    mine = [r for r in HARD_RUNS if r["mode"] == mode]
    missed = [r for r in mine if not right(r)]
    done = [r for r in missed if r["state"] == "completed"]
    # A right value without the "ANSWER:" line counts as wrong, but nothing was left out.
    found = [fits(r["task"], r["last_line"]) for r in done]
    return {
        "id": short, "mode": mode, "name": name, "runs": len(mine), "right": len(mine) - len(missed),
        "interval": wilson(len(mine) - len(missed), len(mine)),
        "wrong_returned": len(done), "failed_openly": len(missed) - len(done),
        "right_value_wrong_form": found.count(frozenset()),
        "match_unfinished": sum(bool(f) and f <= CUT for f in found),
        "match_one_list": sum(bool(f) and not f <= CUT for f in found),
        "tokens": round(fmean(map(tokens, mine))),
        "seconds": round(fmean(float(r["seconds"]) for r in mine)),
        "tool_calls": round(fmean(int(r["tool_calls"]) for r in mine), 1),
        "by_question": {q: sum(right(r) for r in mine if r["task"] == q) for q in RIGHT},
    }


def compared(scores: list[dict]) -> list[dict]:
    """Differences and the exact sign-flip test by question, as in report.py."""
    by, out = {s["id"]: s["by_question"] for s in scores}, []
    for one, other in (("ultra", "single"), ("ultra", "pro"), ("pro", "single")):
        gaps, sums = [by[one][q] - by[other][q] for q in RIGHT], Counter({0: 1})
        for gap in gaps:
            after: Counter[int] = Counter()
            for total, ways in sums.items():
                after[total + gap] += ways
                after[total - gap] += ways
            sums = after
        far = sum(ways for total, ways in sums.items() if abs(total) >= abs(sum(gaps)))
        out.append({"one": one, "other": other, "points": sum(gaps),
                    "p": round(far / sum(sums.values()), 4)})
    return out


def tool(entry: dict) -> dict:
    name = entry["target"].split(":")[1]
    return {"name": name, "about": " ".join(getattr(t, name).__doc__.split()),
            "effects": entry["effects"], "more": entry.get("more")}


def build() -> dict:
    scores = [score(*mode) for mode in MODES]
    ultra, vote = (load(HARD / f"config/modes/{f}.v1.yaml") for f in ("ultra", "ultra-vote"))
    pro = load(HARD / "config/modes/pro.v1.yaml")
    model = re.search(r"on (NVIDIA Nemotron [^.]*?\d+(?:\.\d+)? [\w ]*?\d+B A\d+B)",
                      (SRC / "README.md").read_text(encoding="utf-8"))
    report = (RESULTS / "README.md").read_text(encoding="utf-8")
    # The hard set has a section of its own; its heading holds the dates of its runs.
    hard = (SRC / "bench/README.md").read_text(encoding="utf-8").split("## Hard set", 1)[1]
    ran = re.search(r"### Results, (\d{4}-\d\d-\d\d(?: to [\d-]+)?)", hard)
    twice = re.search(r"Ultra-twice on the hard questions was still running on (\d{4}-\d\d-\d\d)",
                      (SRC / "README.md").read_text(encoding="utf-8"))
    voted = re.search(r"With the vote, (\d{4}-\d\d-\d\d)", report)
    assert model and ran and twice and voted
    return {
        "schema": "agent-race/1",
        "source": {"repo": "https://github.com/seyeala/Registered_OS_NVDA_Tools",
                   "commit": COMMIT, "model": model[1], "ran": ran[1], "vote_ran": voted[1],
                   "twice_running": twice[1]},
        "settings": {
            "assets_per_page": t.ASSETS_PER_PAGE, "orders_per_page": t.ORDERS_PER_PAGE,
            "credits_per_call": t.CREDITS_PER_CALL, "max_fills": ultra["max_fills"],
            "vote_min_calls": vote["vote_min_calls"],
            "review_rounds": pro["roles"]["reviewer"]["rounds"],
        },
        "tools": [tool(e) for e in load(HARD / "config/tools.yaml")["tools"]],
        "sites": [{"site_id": s, **v} for s, v in t.SITES.items()],
        "parts": [{"part_no": p, **v} for p, v in t.PARTS.items()],
        "labour": t.LABOUR,
        "rates": [{"currency": c, "month": month, "usd_per_unit": r}
                  for (c, month), r in t.RATES.items()],
        "questions": [question(q) for q in QUESTIONS],
        "scores": {"questions": len(RIGHT), "modes": scores, "compared": compared(scores)},
    }


def lines(value, indent: int = 0) -> str:
    """JSON with one short record per line, so that changes are easy to read."""
    flat = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, dict | list) or not value or len(flat) + indent <= 160:
        return flat
    pad = " " * (indent + 1)
    if isinstance(value, dict):
        inside = [f"{pad}{json.dumps(k)}: {lines(v, indent + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(inside) + "\n" + " " * indent + "}"
    return "[\n" + ",\n".join(pad + lines(v, indent + 1) for v in value) + "\n" + " " * indent + "]"


if __name__ == "__main__":
    data = build()
    text = lines(data) + "\n"
    assert json.loads(text) == json.loads(json.dumps(data))
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{OUT}: {len(text.encode()):,} bytes, from commit {COMMIT[:7]}")
