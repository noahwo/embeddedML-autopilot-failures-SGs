#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import re
from pathlib import Path

DATA_DIR = Path("data/json")

M = False
KW_F1 = "manual_keywords.txt"
# KW_F2 = "manual_kw_check.txt"
KW_F2 = "candadite_list.txt"

KEYWORD_FILE = KW_F2 if M else KW_F1
FLAT_MODE = True  # Always flat mode now

# --------------------------------------------------------
# Normalization for substring matching
# --------------------------------------------------------

def normalize_text(s: str) -> str:
    return s.lower().replace(" ", "").replace("\n", "").replace("\t", "")

# --------------------------------------------------------
# Tokenizing + AST Parsing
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
        if op == '!!':
            a = output.pop()
            output.append(('NOT', a))
        else:
            b = output.pop()
            a = output.pop()
            output.append(('BIN', op, a, b))

    for token in tokens:
        if token == '(':
            ops.append(token)
        elif token == ')':
            while ops and ops[-1] != '(':
                apply_op()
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
    if expr not in AST_CACHE:
        AST_CACHE[expr] = parse_expression(tokenize(expr))
    return AST_CACHE[expr]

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
# Parse manual keywords (flat mode only)
# --------------------------------------------------------

def parse_manual_keywords(path):
    rules = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):     # <-- ignore comments
                continue
            rules.append(line)
    return rules

# --------------------------------------------------------
# Matching
# --------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def entry_matches(entry, rules):
    text = normalize_text((entry.get("message", "") or "") + "\n" + (entry.get("traceback", "") or ""))
    for expr in rules:
        if eval_ast(get_ast(expr), text):
            return True
    return False

# --------------------------------------------------------
# MAIN
# --------------------------------------------------------


def run_matching():
    rules = parse_manual_keywords(KEYWORD_FILE)
    print(f"[*] Loaded {len(rules)} rules (flat mode).")

    matched = []
    unmatched = []

    for file in DATA_DIR.glob("*.json"):
        entries = load_json(file)
        print(f"[+] Checking {file}  ({len(entries)} entries)")

        for entry in entries:
            if entry_matches(entry, rules):
                matched.append(entry)
            else:
                unmatched.append(entry)

    return matched, unmatched

def print_matched(matched):
    print(f"\n=== ⬇️MATCHED ({len(matched)}) ===\n")
    for e in matched:
        print(json.dumps(e, indent=2, ensure_ascii=False))
        print("-" * 80)
    print(f"\n=== ⬆️MATCHED ({len(matched)}) ===\n")

def print_unmatched(unmatched):
    print(f"\n=== ⬇️UNMATCHED ({len(unmatched)}) ===\n")
    for e in unmatched:
        print(json.dumps(e, indent=2, ensure_ascii=False))
        print("-" * 80)
    print(f"\n=== ⬆️UNMATCHED ({len(unmatched)}) ===\n")
 

if __name__ == "__main__":
 
    matched, unmatched = run_matching()
    print_unmatched(unmatched)


# %%

#    print_unmatched(unmatched)




