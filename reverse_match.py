#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reverse matcher that reports keyword expression hit counts across JSON logs."""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path("data/json")
KEYWORD_FILE = Path("candadite_list.txt")
OUTPUT_FILE = Path("log.log")
DEFAULT_HISTOGRAM_MAX = 5  # Ensure buckets print up to this count even if zero

# --------------------------------------------------------
# Normalization for substring matching
# --------------------------------------------------------

def normalize_text(s: str) -> str:
    return s.lower().replace(" ", "").replace("\n", "").replace("\t", "")

# --------------------------------------------------------
# Tokenizing + AST Parsing (mirrors manual_filtering.py)
# --------------------------------------------------------

TOKEN_REGEX = re.compile(r'(\|\||<>|\!\!|\(|\))')

def tokenize(expr):
    parts = TOKEN_REGEX.split(expr)
    return [p.strip() for p in parts if p.strip()]

def parse_expression(tokens):
    prec = {'!!': 3, '<>': 2, '||': 1}
    output, ops = [], []

    def apply_op():
        op = ops.pop()
        if op == '(':
            output.append(('STR', '('))
            return
        if op == '!!':
            if not output:
                raise ValueError("Unary operator missing operand")
            a = output.pop()
            output.append(('NOT', a))
        else:
            if len(output) < 2:
                raise ValueError("Binary operator missing operand")
            b = output.pop()
            a = output.pop()
            output.append(('BIN', op, a, b))

    for token in tokens:
        if token == '(':
            ops.append(token)
        elif token == ')':
            while ops and ops[-1] != '(':
                apply_op()
            if not ops:
                output.append(('STR', ')'))
            else:
                ops.pop()
                if ops and ops[-1] == '!!':
                    apply_op()
        elif token in prec:
            while ops and ops[-1] in prec and prec[ops[-1]] >= prec[token]:
                apply_op()
            ops.append(token)
        else:
            output.append(('STR', token))

    while ops:
        apply_op()

    return output[0]

AST_CACHE = {}

def get_ast(expr):
    if expr in AST_CACHE:
        return AST_CACHE[expr]
    try:
        AST_CACHE[expr] = parse_expression(tokenize(expr))
        return AST_CACHE[expr]
    except (ValueError, IndexError) as exc:
        print(f"[!] Skipping invalid expression '{expr}': {exc}", file=sys.stderr)
        AST_CACHE[expr] = None
        return None

def eval_ast(ast, text):
    typ = ast[0]

    if typ == 'STR':
        token = normalize_text(ast[1])
        return token in text

    if typ == 'NOT':
        return not eval_ast(ast[1], text)

    if typ == 'BIN':
        _, op, left, right = ast
        if op == '<>':
            return eval_ast(left, text) and eval_ast(right, text)
        if op == '||':
            return eval_ast(left, text) or eval_ast(right, text)

    raise ValueError(f"Invalid AST node: {ast}")

# --------------------------------------------------------
# Parse manual keywords
# --------------------------------------------------------

def parse_manual_keywords(path: Path):
    rules = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            rules.append(line)
    return rules

# --------------------------------------------------------
# Matching helpers
# --------------------------------------------------------

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def match_entry_to_rules(entry, rules):
    text = normalize_text((entry.get("message", "") or "") + "\n" + (entry.get("traceback", "") or ""))
    hits = []
    for expr in rules:
        ast = get_ast(expr)
        if ast is None:
            continue
        if eval_ast(ast, text):
            hits.append(expr)
    return hits

# --------------------------------------------------------
# MAIN
# --------------------------------------------------------

def run_reverse_matching():
    rules = parse_manual_keywords(KEYWORD_FILE)
    print(f"[*] Loaded {len(rules)} rules.")

    global_counts = Counter()
    file_rule_hits = defaultdict(int)
    file_entry_matches = defaultdict(int)
    entry_match_histogram = Counter()
    entry_match_tally = 0
    total_entries = 0
    entry_details = []
    multiple_match_alerts = []
    unmatched_entries = []

    for file in sorted(DATA_DIR.glob("*.json")):
        entries = load_json(file)
        file_hit_counter = Counter()
        for idx, entry in enumerate(entries):
            total_entries += 1
            hits = match_entry_to_rules(entry, rules)
            match_count = len(hits)
            entry_match_histogram[match_count] += 1
            if hits:
                entry_match_tally += 1
                file_entry_matches[file] += 1
                entry_details.append({
                    "file": str(file),
                    "entry_index": idx,
                    "match_count": match_count,
                    "matched_rules": hits,
                })
            else:
                unmatched_entries.append((file, idx, entry))
            if match_count > 1:
                multiple_match_alerts.append((file, idx, match_count, hits, entry))
            for expr in hits:
                global_counts[expr] += 1
                file_hit_counter[expr] += 1
        file_rule_hits[file] = sum(file_hit_counter.values())
        print(
            f"[+] {file} -> {len(entries)} entries, {file_entry_matches[file]} entries matched, "
            f"{file_rule_hits[file]} total rule hits"
        )

    print("\n=== Rule Hit Counts ===\n")
    for expr, count in global_counts.most_common():
        print(f"{count:>5} | {expr}")

    print("\n=== Match Count Histogram ===\n")
    if entry_match_histogram:
        observed_max = max(entry_match_histogram)
    else:
        observed_max = 0
    upper_bound = max(observed_max, DEFAULT_HISTOGRAM_MAX)
    for match_count in range(0, upper_bound + 1):
        count = entry_match_histogram.get(match_count, 0)
        print(f"{match_count} matches: {count} entries")

    if multiple_match_alerts:
        print("\n=== ALERT: Entries with multiple rule matches ===\n")
        for file, idx, count, hits, entry in multiple_match_alerts:
            print(f"{file} [entry {idx}] matched {count} rules")
            for expr in hits:
                print(f"  - {expr}")
            message = entry.get("message") or ""
            traceback = entry.get("traceback") or ""
            if message or traceback:
                preview = (message + "\n" + traceback).strip()
                snippet = preview[:200].replace("\n", " ")
                print(f"    Sample: {snippet}")
            print("--")

    if unmatched_entries:
        print(f"\n[*] Writing {len(unmatched_entries)} unmatched entries to {OUTPUT_FILE}")
        lines = []
        for file, idx, entry in unmatched_entries:
            header = f"{file} [entry {idx}]"
            payload = json.dumps(entry, ensure_ascii=False, indent=2)
            lines.append(header)
            lines.append(payload)
            lines.append("-" * 80)
        OUTPUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        if OUTPUT_FILE.exists():
            OUTPUT_FILE.write_text("", encoding="utf-8")
        print(f"\n[*] No unmatched entries. Cleared {OUTPUT_FILE}")

    print("\n=== Entry Details (matched entries) ===\n")
    for info in entry_details:
        if info['match_count'] > 1:
            print(
                f"{info['file']} [entry {info['entry_index']}] -> "
                f"{info['match_count']} matches: {', '.join(info['matched_rules'])}"
            )

    print("\n=== Summary ===\n")
    print(f"Total JSON files: {len(file_rule_hits)}")
    print(f"Total entries scanned: {total_entries}")
    print(f"Entries with at least one match: {entry_match_tally}")
    print(f"Total rule hits: {sum(global_counts.values())}")

if __name__ == "__main__":
    run_reverse_matching()
