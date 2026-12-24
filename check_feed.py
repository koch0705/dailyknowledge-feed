"""Stops a broken feed from being published. Run it before every commit."""
import datetime
import json
import math
import re
import sys

KINDS = {"ML paper", "New tech", "Game", "Wildcard", "Long read"}
BLOCKS = {"p", "h", "code", "check", "try", "link"}
COLOURS = {"ink", "white", "card", "red"}
NEEDS = {"line": {"d", "w"}, "fill": {"d"}, "circle": {"x", "y", "r"}, "box": {"x", "y", "w", "h", "r"}}
PATH = re.compile(r"^M( -?\d+(\.\d+)?){2}( ([ML]( -?\d+(\.\d+)?){2}|Q( -?\d+(\.\d+)?){4}|C( -?\d+(\.\d+)?){6}|Z))*$")

problems = []


def need(ok, where, what):
    if not ok:
        problems.append(f"{where}: {what}")


def check_body(at, body, minutes):
    words = 0
    for b in body:
        need(b.get("type") in BLOCKS and b.get("text"), at, f"bad block {b}")
        need(b.get("type") != "check" or b.get("answer"), at, "check needs an answer")
        need(b.get("type") != "link" or b.get("url", "").startswith("https://"), at, "link needs a url")
        words += len(b.get("text", "").split())
    right = max(1, math.ceil(words / 200))
    need(minutes == right, at, f"minutes should be {right}")


feed = json.load(open("feed.json", encoding="utf-8"))
days = feed["days"]
dates = [d["date"] for d in days]
need(dates == sorted(set(dates), reverse=True), "feed", "days must be unique and newest first")
need(len(days) <= 30, "feed", "keep at most 30 days")
seen = set()
for day in days:
    datetime.date.fromisoformat(day["date"])
    need(len(day["items"]) == 6, day["date"], "needs six articles")
    for a in day["items"]:
        at = a.get("id", "?")
        need(at not in seen and at.startswith(day["date"] + "-"), at, "id must be unique and start with the date")
        seen.add(at)
        need(a.get("kind") in KINDS, at, "unknown kind")
        need(a.get("tint", "") in ("", "blue"), at, "tint must be blue or empty")
        need(0 < len(a.get("title", "")) <= 60, at, "title must be 1 to 60 characters")
        need(0 < len(a.get("summary", "")) <= 190, at, "summary must be 1 to 190 characters")
        need(0 < len(a.get("source", "")) <= 60, at, "source must be 1 to 60 characters")
        need(a.get("url", "").startswith("https://"), at, "url must start with https://")
        check_body(at, a.get("body", []), a.get("minutes"))
        need(len(a.get("more", [])) <= 2, at, "at most two deeper sections")
        for m in a.get("more", []):
            need(0 < len(m.get("title", "")) <= 60, at, "section title must be 1 to 60 characters")
            check_body(f"{at} / {m.get('title')}", m.get("body", []), m.get("minutes"))
        need(a.get("drawing") or a.get("art"), at, "needs a drawing or art")
        for s in a.get("drawing", []):
            kind = s.get("t")
            if kind not in NEEDS:
                need(False, at, f"unknown shape {s}")
                continue
            need(NEEDS[kind] <= s.keys(), at, f"shape is missing something: {s}")
            need(s.get("c") in COLOURS, at, f"unknown colour: {s}")
            if "d" in s:
                need(PATH.match(s["d"]), at, f"path not allowed: {s['d']}")
            need(all(isinstance(s[k], (int, float)) for k in NEEDS[kind] - {"d"} if k in s), at, f"needs numbers: {s}")

print("\n".join(problems) or f"Feed is fine: {len(days)} days, {len(seen)} articles.")
sys.exit(1 if problems else 0)
