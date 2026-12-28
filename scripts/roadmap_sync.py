#!/usr/bin/env python3
"""Mirror docs/ROADMAP.md onto GitHub milestones and issues.

docs/ROADMAP.md stays the plan of record. Each "## Mn." section becomes a milestone and each
top-level "- [ ] Mn.x" item becomes one issue in that milestone. Each nested sub-item gets its own
issue too, linked to its parent item's issue as a GitHub sub-issue (not in the milestone, so the
milestone counts each top-level item once and the parent shows its sub-items' progress).
A ticked item's issue is closed, an unticked one is open, so each milestone's progress bar
shows how far that part of the plan has come. Merged commits named "Mn.x...: ... (#123)" are
listed on the item they belong to.

Idempotent: run it after every change to the roadmap (the roadmap-sync workflow does).
Needs the GitHub CLI (`gh`) with a token that may write issues.

  scripts/roadmap_sync.py [--repo owner/name] [--dry-run] [--pace SECONDS]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKER = re.compile(r"<!-- roadmap-item: (\S+) -->")
MANAGED_MILESTONE = re.compile(r"Roadmap (M\d+), synced from docs/ROADMAP\.md\.")
SECTION = re.compile(r"^## (M\d+)\. (.+)$")
ITEM = re.compile(r"^(\s*)- \[( |x)\] (M\d+\.[0-9a-z]+) (.+)$")
COMMIT = re.compile(r"^(M\d+\.[0-9a-z]+)\b.*\(#(\d+)\)$")

WORKSTREAMS = {
    "core": "Core: roadmap, shared core types, governance, goals, agents, shell",
    "services": "Knowledge, Memory and Context services",
    "nn": "Native tensor and inference engine",
    "kernel": "x86-64 microkernel",
}
LABEL_COLOURS = {"roadmap": "0e8a16", "v0.1": "d93f0b"}


# The Workstreams table in ROADMAP.md: whole milestones, then exceptions (an id and every id that
# extends it with a letter, e.g. M7.2 covers M7.2a but not M7.20).
MILESTONE_WORKSTREAM = {"M2": "services", "M5": "nn", "M6": "kernel", "M14": "kernel", "M17": "nn"}
EXCEPTIONS = {
    "M7.2": "kernel", "M7.3": "kernel", "M9.5a": "kernel", "M9.5b": "nn", "M9.5c": "nn",
    "M10.1a": "kernel", "M10.2a": "kernel", "M10.3": "nn", "M10.3c": "kernel",
    "M13.2": "kernel", "M18.4": "nn",
}


def workstream(item_id: str) -> str:
    """The workstream that owns an item (the Workstreams table in ROADMAP.md)."""
    for prefix in sorted(EXCEPTIONS, key=len, reverse=True):
        if item_id == prefix or (item_id.startswith(prefix) and item_id[len(prefix)].isalpha()):
            return EXCEPTIONS[prefix]
    return MILESTONE_WORKSTREAM.get(item_id.split(".")[0], "core")


@dataclass
class Item:
    id: str
    text: str
    done: bool
    depth: int = 0
    children: list[Item] = field(default_factory=list)

    def ids(self) -> list[str]:
        return [self.id] + [i for c in self.children for i in c.ids()]


def walk(items: list[Item], parent: Item | None = None):
    """Every item with its parent (None at top level), parents before their children."""
    for item in items:
        yield item, parent
        yield from walk(item.children, item)


@dataclass
class Milestone:
    key: str
    title: str
    items: list[Item] = field(default_factory=list)


# Anything that could be meant as an item: a list line (any marker, space or not) that has a
# bracket or a roadmap id in it. Such a line must match ITEM exactly or the parse fails.
CHECKBOX = re.compile(r"^\s*(?:[-*+]|\d+[.)])(?=.*(?:\[|\bM\d+\.\w))")
SECTION_LIKE = re.compile(r"^#+\s*M\d")


def parse(text: str) -> list[Milestone]:
    """Milestones and their item trees. The parse fails closed: anything that looks like a
    milestone heading or an item but is malformed, a repeated milestone or item id, an item
    filed under another milestone's heading, or a plan with no items is an error, because
    syncing past it would retire or misfile live issues."""
    milestones: list[Milestone] = []
    stack: list[Item] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if m := SECTION.match(line):
            if any(ms.key == m[1] for ms in milestones):
                raise ValueError(f"ROADMAP.md:{number}: milestone {m[1]} appears twice")
            milestones.append(Milestone(m[1], f"{m[1]}. {m[2]}"))
            stack = []
            continue
        if SECTION_LIKE.match(line):
            raise ValueError(f"ROADMAP.md:{number}: not a milestone heading ('## Mn. Title'): {line!r}")
        if not milestones:
            if CHECKBOX.match(line):  # e.g. a lost first heading: never drop items silently
                raise ValueError(f"ROADMAP.md:{number}: roadmap item before any milestone heading: {line!r}")
            continue
        m = ITEM.match(line)
        if not m:
            if CHECKBOX.match(line):
                raise ValueError(f"ROADMAP.md:{number}: not a roadmap item ('- [ ] Mn.x text'): {line!r}")
            continue
        if m[3] in seen:
            raise ValueError(f"ROADMAP.md:{number}: {m[3]} repeats line {seen[m[3]]}")
        seen[m[3]] = number
        if m[3].split(".")[0] != milestones[-1].key:
            raise ValueError(f"ROADMAP.md:{number}: {m[3]} is under {milestones[-1].key}'s heading")
        item = Item(m[3], m[4].strip(), m[2] == "x", len(m[1]))
        while stack and stack[-1].depth >= item.depth:
            stack.pop()
        (stack[-1].children if stack else milestones[-1].items).append(item)
        stack.append(item)
    if not any(ms.items for ms in milestones):
        raise ValueError("ROADMAP.md: no roadmap items found")
    return milestones


def pull_requests(subjects: list[str], milestones: list[Milestone]) -> dict[str, list[int]]:
    """Item id -> merged PR numbers, from commit subjects like "M3.2b1: ... (#241)".

    A commit naming an id that is not in the roadmap (e.g. M3.2b1a) goes to the longest roadmap
    id it extends with a letter, so M3.2b1a counts for M3.2b1 but M2.10 never counts for M2.1.
    """
    owner = {i: i for ms in milestones for item in ms.items for i in item.ids()}
    prs: dict[str, list[int]] = {}
    for subject in subjects:
        m = COMMIT.match(subject.strip())
        if not m:
            continue
        cid, number = m[1], int(m[2])
        top = owner.get(cid)
        if top is None:
            for known in sorted(owner, key=len, reverse=True):
                if cid.startswith(known) and cid[len(known)].isalpha():
                    top = owner[known]
                    break
        if top is not None and number not in prs.setdefault(top, []):
            prs[top].append(number)
    return {k: sorted(v) for k, v in prs.items()}


def issue_title(item: Item) -> str:
    title = f"{item.id}: {item.text}"
    return title if len(title) <= 120 else title[:119].rstrip() + "…"


def issue_body(item: Item, repo: str, prs: list[int]) -> str:
    ws = workstream(item.id)
    lines = [
        f"<!-- roadmap-item: {item.id} -->",
        f"**{item.id}** · workstream: {WORKSTREAMS[ws]} · "
        f"[docs/ROADMAP.md](https://github.com/{repo}/blob/main/docs/ROADMAP.md)",
        "",
        item.text,
    ]
    if item.children:
        lines += ["", "Its sub-items are this issue's sub-issues."]
    if prs:
        lines += ["", "### Merged pull requests", "", ", ".join(f"#{n}" for n in prs)]
    lines += [
        "",
        "_Synced from docs/ROADMAP.md by scripts/roadmap_sync.py: change the roadmap, "
        "not this issue. Ticking the item there closes this issue._",
    ]
    return "\n".join(lines)


def same_body(have: str | None, want: str) -> bool:
    """Bodies match, ignoring a tool footer ("---" then "_Generated by ...") appended on write."""
    return (have or "").split("\n\n---\n_Generated by", 1)[0].rstrip() == want


def labels_for(item: Item) -> list[str]:
    labels = ["roadmap", f"workstream: {workstream(item.id)}"]
    if "(v0.1)" in item.text:
        labels.append("v0.1")
    return labels


def dry_run_result(payload: dict | None) -> dict:
    """What a simulated write returns: the payload as the new state, under the placeholder
    number 0, so later comparisons see the same fields a real response has."""
    return {"state": "open", "labels": [], "milestone": None, **(payload or {}), "number": 0, "id": 0}


class GitHub:
    def __init__(self, repo: str, dry_run: bool, pace: float):
        self.repo, self.dry_run, self.pace, self.writes = repo, dry_run, pace, 0

    def api(self, method: str, path: str, payload: dict | None = None):
        if method != "GET" and self.dry_run:
            print(f"[dry-run] {method} {path} {json.dumps(payload)[:150]}")
            return dry_run_result(payload)
        cmd = ["gh", "api", "-X", method, f"repos/{self.repo}/{path}"]
        for attempt in range(16):
            if method != "GET" and self.pace:
                time.sleep(self.pace)
            run = subprocess.run(
                cmd + (["--input", "-"] if payload is not None else []),
                input=json.dumps(payload) if payload is not None else None,
                capture_output=True,
                text=True,
            )
            if run.returncode == 0:
                if method != "GET":
                    self.writes += 1
                return json.loads(run.stdout) if run.stdout.strip() else None
            if "rate limit" in (run.stdout + run.stderr).lower() and attempt < 15:
                print("rate limited, waiting 2 min", file=sys.stderr)
                time.sleep(120)
                continue
            raise RuntimeError(f"{method} {path}: {run.stderr.strip() or run.stdout.strip()}")

    def all_pages(self, path: str) -> list[dict]:
        # Another sync (or a person) may change issues while we page. The default issue order is
        # "recently updated first", so an update moves an issue across pages: list issues by
        # creation order instead, and keep each object once.
        if path.startswith("issues?"):
            path += "&sort=created&direction=asc"
        out, seen, page = [], set(), 1
        sep = "&" if "?" in path else "?"
        while batch := self.api("GET", f"{path}{sep}per_page=100&page={page}"):
            for obj in batch:
                key = obj.get("number", obj.get("id", obj.get("name")))
                if key not in seen:
                    seen.add(key)
                    out.append(obj)
            page += 1
        return out


def parent_number(issue: dict) -> int | None:
    url = issue.get("parent_issue_url")
    return int(url.rsplit("/", 1)[1]) if url else None


def detach(gh, issue: dict) -> None:
    if parent := parent_number(issue):
        gh.api("DELETE", f"issues/{parent}/sub_issue", {"sub_issue_id": issue["id"]})


def retired(issue: dict) -> bool:
    return (issue["state"] == "closed" and issue.get("state_reason") == "not_planned"
            and issue.get("milestone") is None and not issue.get("parent_issue_url"))


def retire(gh, issues: dict[str, dict], current: set[str]) -> None:
    """An item that left the roadmap (removed, renamed or split) keeps its issue as history, but
    closed as not planned, out of its milestone and detached from its parent issue, so progress
    counts only the current plan. If the id comes back, sync reopens and re-files it."""
    for item_id, issue in sorted(issues.items()):
        if item_id in current or retired(issue):
            continue
        detach(gh, issue)
        gh.api(
            "PATCH",
            f"issues/{issue['number']}",
            {"state": "closed", "state_reason": "not_planned", "milestone": None},
        )


def claim(found: dict[str, dict], key: str, obj: dict, kind: str) -> None:
    if key in found:
        raise RuntimeError(f"two managed {kind}s claim {key}: #{found[key]['number']} and #{obj['number']}")
    found[key] = obj


def sync(gh, milestones: list[Milestone], prs: dict[str, list[int]], max_retire: int = 10) -> None:
    # Only touch what this script made: milestones whose description starts with its stamp,
    # issues labelled roadmap whose body starts with the item marker.
    # Two objects claiming one key stop the sync before any write, so it never edits the wrong one.
    by_key: dict[str, dict] = {}
    for ms in gh.all_pages("milestones?state=all"):
        if m := MANAGED_MILESTONE.match(ms.get("description") or ""):
            claim(by_key, m[1], ms, "milestone")
    issues: dict[str, dict] = {}
    for issue in gh.all_pages("issues?state=all&labels=roadmap"):
        if "pull_request" not in issue and (m := MARKER.match(issue.get("body") or "")):
            claim(issues, m[1], issue, "issue")
    current = {i for ms in milestones for item in ms.items for i in item.ids()}
    leaving = [k for k, issue in issues.items() if k not in current and not retired(issue)]
    if len(leaving) > max_retire:
        raise RuntimeError(
            f"{len(leaving)} managed issues would be retired ({', '.join(sorted(leaving)[:10])} ...), "
            f"more than --max-retire {max_retire}; check the roadmap, or raise the limit on purpose"
        )

    # Preflight done: from here on the sync writes.
    existing_labels = {l["name"] for l in gh.all_pages("labels")}
    wanted = dict(LABEL_COLOURS) | {f"workstream: {w}": "1d76db" for w in WORKSTREAMS}
    for name, colour in wanted.items():
        if name not in existing_labels:
            gh.api("POST", "labels", {"name": name, "color": colour})

    retire(gh, issues, current)

    for ms in milestones:
        if not ms.items:
            continue
        done = all(i.done for i in ms.items)
        state = "closed" if done else "open"
        ws = sorted({WORKSTREAMS[workstream(i.id)] for i in ms.items})
        desc = f"Roadmap {ms.key}, synced from docs/ROADMAP.md. Workstream: {'; '.join(ws)}."
        ms_want = {"title": ms.title, "state": state, "description": desc}
        milestone = by_key.get(ms.key)
        if milestone is None:  # opened first; closed below once its issues are in place
            milestone = gh.api("POST", "milestones", ms_want | {"state": "open"})
        number = milestone["number"]

        for item, parent in walk(ms.items):
            want = {
                "title": issue_title(item),
                "body": issue_body(item, gh.repo, prs.get(item.id, [])),
                "milestone": number if parent is None else None,
                "labels": labels_for(item),
            }
            state = "closed" if item.done else "open"
            have = issues.get(item.id)
            if have is None:
                issues[item.id] = gh.api("POST", "issues", want)
                if item.done:
                    gh.api("PATCH", f"issues/{issues[item.id]['number']}",
                           {"state": "closed", "state_reason": "completed"})
                continue
            changed = (
                have["title"] != want["title"]
                or not same_body(have.get("body"), want["body"])
                or (have.get("milestone") or {}).get("number") != want["milestone"]
                or sorted(l["name"] for l in have["labels"]) != sorted(want["labels"])
                or have["state"] != state
                or (item.done and have.get("state_reason") != "completed")
            )
            if changed:
                patch = want | {"state": state}
                patch["state_reason"] = "completed" if item.done else "reopened"
                gh.api("PATCH", f"issues/{have['number']}", patch)
            if parent is None:
                detach(gh, have)  # a sub-item moved to the top level

        link_sub_issues(gh, ms.items, issues)
        if (milestone["title"], milestone["state"]) != (ms.title, ms_want["state"]) or not same_body(
            milestone.get("description"), desc
        ):
            gh.api("PATCH", f"milestones/{number}", ms_want)


def link_sub_issues(gh, items: list[Item], issues: dict[str, dict]) -> None:
    """Attach each sub-item's issue to its parent item's issue, in roadmap order."""
    for item, _ in walk(items):
        if not item.children or not (parent := issues[item.id])["number"]:
            continue  # nothing to link, or a parent only created in a dry run
        linked = {i["number"] for i in gh.all_pages(f"issues/{parent['number']}/sub_issues")}
        for child in item.children:
            issue = issues[child.id]
            if issue["number"] and issue["number"] not in linked:
                gh.api("POST", f"issues/{parent['number']}/sub_issues",
                       {"sub_issue_id": issue["id"], "replace_parent": True})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default="ravi1997/AIOS")
    ap.add_argument("--roadmap", default=str(ROOT / "docs" / "ROADMAP.md"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pace", type=float, default=1.0, help="seconds between writes")
    ap.add_argument("--max-retire", type=int, default=10,
                    help="refuse to run if more managed issues than this would be retired")
    args = ap.parse_args()

    milestones = parse(Path(args.roadmap).read_text(encoding="utf-8"))
    log = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%s", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    gh = GitHub(args.repo, args.dry_run, args.pace)
    sync(gh, milestones, pull_requests(log, milestones), args.max_retire)
    total = sum(len(ms.items) for ms in milestones)
    done = sum(i.done for ms in milestones for i in ms.items)
    print(f"{done}/{total} roadmap items done; {gh.writes} GitHub writes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
