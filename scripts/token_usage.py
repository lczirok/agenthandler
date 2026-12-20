#!/usr/bin/env python3
"""Measure AgentHandler token usage from Claude Code transcripts."""
import argparse, glob, json, os
from collections import defaultdict

PROJECTS = os.path.expanduser("~/.claude/projects")
SUP_PREFIX = "Role: Coordinator. System supervision check"
COLS = ("sessions", "calls", "cache_write", "cache_read", "fresh_input", "output",
        "sup_sessions", "sup_calls", "sup_cache_write", "normal_calls", "normal_cache_write")
KEYS = ("cache_creation_input_tokens", "cache_read_input_tokens", "input_tokens", "output_tokens")


def text_of(c):
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict)) if isinstance(c, list) else ""


def scan_file(path):
    first_user, first_ts, sid, msgs = None, None, None, {}
    try: f = open(path, encoding="utf-8", errors="replace")
    except OSError: return None
    with f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            if not isinstance(o, dict):
                continue
            ts = o.get("timestamp")
            if first_ts is None and isinstance(ts, str):
                first_ts = ts
            if sid is None and o.get("sessionId"):
                sid = o["sessionId"]
            m = o.get("message") or {}
            if o.get("type") == "user" and first_user is None:
                first_user = text_of(m.get("content"))
            elif o.get("type") == "assistant" and isinstance(m.get("usage"), dict):
                msgs[m.get("id") or f"_noid_{len(msgs)}"] = (ts, m["usage"])
    if not msgs or not isinstance(first_ts, str): return None
    calls = [(ts[:10],) + tuple(int(u.get(k) or 0) for k in KEYS)
             for ts, u in msgs.values() if isinstance(ts, str)]
    is_sup = (first_user or "").lstrip().startswith(SUP_PREFIX)
    return sid or os.path.basename(path), is_sup, first_ts[:10], calls


def collect(args):
    out = {}
    for d in sorted(glob.glob(os.path.join(PROJECTS, "*"))):
        name = os.path.basename(d)
        if not os.path.isdir(d) or (args.project and args.project not in name):
            continue
        files = glob.glob(os.path.join(d, "*.jsonl"))
        if not files:
            continue
        acc = {"days": {}, "tot": defaultdict(int), "sess": set(), "sup": set()}
        for fp in files:
            r = scan_file(fp)
            if not r: continue
            sid, is_sup, first_day, calls = r
            if args.since and first_day < args.since:
                continue
            acc["sess"].add(sid)
            if is_sup: acc["sup"].add(sid)
            for day, cw, cr, fi, ot in calls:
                ds = acc["days"].setdefault(day, {"s": defaultdict(int), "sess": set(), "sup": set()})
                ds["sess"].add(sid)
                if is_sup: ds["sup"].add(sid)
                for rec in (ds["s"], acc["tot"]):
                    rec["calls"] += 1; rec["cache_write"] += cw; rec["cache_read"] += cr
                    rec["fresh_input"] += fi; rec["output"] += ot
                    if is_sup:
                        rec["sup_calls"] += 1; rec["sup_cache_write"] += cw
                    else:
                        rec["normal_calls"] += 1; rec["normal_cache_write"] += cw
        if not acc["sess"]: continue
        days = {}
        for day, ds in sorted(acc["days"].items()):
            st = {c: ds["s"].get(c, 0) for c in COLS}
            st["sessions"], st["sup_sessions"] = len(ds["sess"]), len(ds["sup"])
            days[day] = st
        tot = {c: acc["tot"].get(c, 0) for c in COLS}
        tot["sessions"], tot["sup_sessions"] = len(acc["sess"]), len(acc["sup"])
        out[name] = {"days": days, "totals": tot}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", help="substring of encoded project folder name")
    ap.add_argument("--since", help="UTC date YYYY-MM-DD; only sessions starting on/after")
    ap.add_argument("--json", action="store_true", help="emit JSON")
    args = ap.parse_args()
    data = collect(args)
    if not data:
        return print(f"no transcripts for {args.project or 'any project'} under {PROJECTS}")
    if args.json:
        return print(json.dumps(data, indent=2))
    hdr = ("date",) + COLS
    tot_cw = tot_sup_cw = 0
    for name, p in data.items():
        print(f"\n== {name} ==")
        body = [[label] + [f"{st[c]:,}" for c in COLS]
                for label, st in list(p["days"].items()) + [("TOTAL", p["totals"])]]
        w = [max(len(r[i]) for r in body + [hdr]) for i in range(len(hdr))]
        fmt = lambda r: "  ".join(str(c).rjust(w[i]) for i, c in enumerate(r))
        print(fmt(hdr)); print("  ".join("-" * x for x in w))
        print("\n".join(fmt(r) for r in body))
        tot_cw += p["totals"]["cache_write"]; tot_sup_cw += p["totals"]["sup_cache_write"]
    pct = 100.0 * tot_sup_cw / tot_cw if tot_cw else 0.0
    print(f"\nsupervision share of cache_write: {pct:.1f}%")


if __name__ == "__main__":
    main()
