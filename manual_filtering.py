#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import re
from pathlib import Path

DATA_DIR = Path("data/json")
KEYWORD_FILE = "manual_keywords.txt"
FLAT_MODE = True  # Set to True to ignore structure and apply all rules globally
# --------------------------------------------------------
# Normalization for substring matching
# --------------------------------------------------------

def normalize_text(s: str) -> str:
    return s.lower().replace(" ", "").replace("\n", "").replace("\t", "")


# --------------------------------------------------------
# Tokenizing + parsing (preserve multi-word tokens)
# --------------------------------------------------------

TOKEN_REGEX = re.compile(r'(\|\||<>|\!\!|\(|\))')

def tokenize(expr):
    parts = TOKEN_REGEX.split(expr)
    tokens = []
    for p in parts:
        p = p.strip()
        if p:
            tokens.append(p)
    return tokens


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
        if op == '<>':  # AND
            return eval_ast(left, text) and eval_ast(right, text)
        if op == '||':  # OR
            return eval_ast(left, text) or eval_ast(right, text)

    raise ValueError(f"Invalid AST node: {ast}")


# --------------------------------------------------------
# Parse manual keyword file
# --------------------------------------------------------
def parse_manual_keywords(path):
    LOCAL_RULES = {}
    GLOBAL_RULES = {"np": set(), "p": set()}
    header_present = False

    current_lvl1 = None
    current_lvl2 = None
    current_np_or_p = None
    rules_buffer_for_block_np = []

    all_rules_if_flat = []

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            # Detect header existence → structured mode
            if line.startswith("!# ") or line.startswith("!## ") or line.startswith("!### "):
                header_present = True

            if line.startswith("!# "):
                current_lvl1 = line[3:].strip()
                LOCAL_RULES.setdefault(current_lvl1, {})
                rules_buffer_for_block_np = []
                continue

            if line.startswith("!## "):
                current_lvl2 = line[4:].strip()
                LOCAL_RULES[current_lvl1].setdefault(current_lvl2, {})
                rules_buffer_for_block_np = []
                continue

            if line.startswith("!### "):
                new_tag = line[5:].strip()
                # propagate np → p when switching within same block
                if current_np_or_p == "np" and new_tag == "p":
                    LOCAL_RULES[current_lvl1][current_lvl2].setdefault("p", [])
                    for rule in rules_buffer_for_block_np:
                        LOCAL_RULES[current_lvl1][current_lvl2]["p"].append(rule)
                        GLOBAL_RULES["p"].add(rule)
                current_np_or_p = new_tag
                LOCAL_RULES[current_lvl1][current_lvl2].setdefault(current_np_or_p, [])
                continue

            # If structured mode:
            if header_present and current_lvl1 and current_lvl2 and current_np_or_p:
                LOCAL_RULES[current_lvl1][current_lvl2][current_np_or_p].append(line)
                GLOBAL_RULES[current_np_or_p].add(line)
                if current_np_or_p == "np":
                    rules_buffer_for_block_np.append(line)
            else:
                # Flat mode — just collect
                all_rules_if_flat.append(line)

    # No headers detected → Flat mode
    if not header_present:
        flat_rules = list({normalize_text(r) for r in all_rules_if_flat})
        return {}, {"np": flat_rules, "p": flat_rules}, True

    # Structured mode: convert sets → lists
    GLOBAL_RULES = {k: list(v) for k, v in GLOBAL_RULES.items()}
    
    return LOCAL_RULES, GLOBAL_RULES 


# --------------------------------------------------------
# Matching entries
# --------------------------------------------------------

def find_checkee_file(level1, level2, np_or_p):
    target_third = "default" if np_or_p == "np" else "param"
    for file in DATA_DIR.iterdir():
        if file.suffix == ".json":
            n = file.name.lower()
            if level1.lower() in n and level2.lower() in n and target_third in n:
                return file
    raise FileNotFoundError(f"No matching json: {level1}/{level2}/{np_or_p}")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def entry_matches(entry, rules):
    text = normalize_text((entry.get("message", "") or "") + "\n" + (entry.get("traceback", "") or ""))

    for expr in rules:
        ast = get_ast(expr)
        if eval_ast(ast, text):
            return True
    return False


def filter_unmatched_entries(LOCAL_RULES, GLOBAL_RULES):
    unmatched = []

    for level1, lv1_dict in LOCAL_RULES.items():
        for level2, lv2_dict in lv1_dict.items():
            for np_or_p, local_rules in lv2_dict.items():

                checkee = find_checkee_file(level1, level2, np_or_p)
                entries = load_json(checkee)
                print(f"[+] Checking {checkee}  ({len(entries)} entries)")

                # Combine GLOBAL + LOCAL
                effective_rules = GLOBAL_RULES[np_or_p] + local_rules

                for entry in entries:
                    if not entry_matches(entry, effective_rules):
                        unmatched.append(entry)

    return unmatched


# --------------------------------------------------------
# MAIN
# --------------------------------------------------------

def main():
  
    LOCAL_RULES, GLOBAL_RULES = parse_manual_keywords(KEYWORD_FILE)

    if FLAT_MODE:
        print("[*] Flat mode active: Applying rules to ALL json files.")
        unmatched = []
        for file in DATA_DIR.glob("*.json"):
            entries = load_json(file)
            print(f"[+] Checking {file}  ({len(entries)} entries)")
            for entry in entries:
                if not entry_matches(entry, GLOBAL_RULES["np"]):  # np == p in this mode
                    unmatched.append(entry)
    else:
        unmatched = filter_unmatched_entries(LOCAL_RULES, GLOBAL_RULES)


    print(f"\n=== UNMATCHED ({len(unmatched)}) ===\n")
    for e in unmatched:
        print(json.dumps(e, indent=2, ensure_ascii=False))
        print("-" * 80)


if __name__ == "__main__":
    main()
