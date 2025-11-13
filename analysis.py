# %% [markdown]
# # Autopilot Log Analysis Scratchpad
# 
# ##  Notebook Goals
# - Convert embedded autopilot experiment logs into structured JSON artefacts.
# - Classify parsed attempts with keyword heuristics without coupling the JSON exporter.
# - Provide reusable utilities for inspecting coverage, comparing runs, and plotting distributions.
# 
# ## Assumptions & Constraints
# - Parses logs located under `data/raw_logs/` and writes derived artefacts beneath `data/` unless you override the paths.

# %%
# Core dependencies for log parsing, typing support, and JSON serialisation utilities.
from __future__ import annotations
 
import ast
import os
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Union, TypeAlias, cast
import sys
import pandas as pd
# import RAW_RULES from scripts/rules.py
sys.path.append(os.path.abspath("."))

from rules import RAW_RULES



# Path anchors keep all artefact writes scoped relative to the repository root so toggling run flags never leaks files elsewhere.
BASE_DIR = Path.cwd()  # Notebook lives in repo root.
RAW_LOG_DIR = BASE_DIR / "data/raw_logs"
JSON_OUTPUT_DIR = BASE_DIR / "data/json"
CLASSIFY_OUTPUT_DIR = BASE_DIR / "data/classification"

# %%
# Count total JSON entries
import json, os
print(f"Total objects across all json files: ", end="")
print(sum(len(json.load(open(os.path.join(root,f))))
    for root,_,files in os.walk("data/json") for f in files if f.endswith(".json")))


# %% [markdown]
# ## A. JSONization Pipeline
# The following cells focus exclusively on parsing raw `.log` files into structured JSON payloads.  
# 

# %% [markdown]
# ### a.1. Patterns and Data Model
# Regex patterns locate individual attempt blocks and strip noisy bookkeeping messages. `AttemptRecord` captures the canonical schema for downstream processing.
# 

# %%
import re
from dataclasses import dataclass
from typing import Optional, Iterable


ATTEMPT_PATTERN = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\s+\w+\s+(?P<trace>.+?): Attempt (?P<attempt>\d+) of (?P<total>\d+)",
    re.MULTILINE,
)

PATTERN_SPECS: dict[str, dict] = {
    
    "cleanup_process": {
        "pattern": r"\n[^\n]*: Cleaning up remote script:[^\n]*\n",
        "flags": re.IGNORECASE,
        "replacement": "\n<pt1>\n",
    },
    
    "cleanup_failed": {
        "pattern": r"\n[^\n]*Failed to kill leftover processes[^\n]*\n",
        "flags": re.IGNORECASE,
        "replacement": "\n<cleanup-0>\n",
    },
    "success_banner": {
        "pattern": r"\n[^\n]*successfully[^\n]*\n",
        "flags": re.IGNORECASE,
        "replacement": "\n<pt2>",  
    },
    
    "repetitive_failure_report_1": {
        "pattern": r"\n[^\n]*failed validation as reported above\.",
        "flags": re.IGNORECASE,
        "replacement": "\n<pt3>",
    },
    
    # "info": {
    #     "pattern": r'INFO:\s.*?\.',
    #     "flags": re.IGNORECASE,
    #     "replacement": "<pt4>",
    # },
    "input": {
        "pattern": r"\n[^\n]*User input acquired[^\n]*'",
        "flags": re.IGNORECASE,
        "replacement": "\n<pt5>",
    },
    "pattern6": {
        "pattern": r"\n[^\n]*Starting[^\n]*...\n",
        "flags": re.IGNORECASE,
        "replacement": "\n<pt6>",
    },
    "pattern7": {
        "pattern": "/home/wuguangh/Projects",
        "flags": re.IGNORECASE,
        "replacement": "\n<path7>",
    },
    "pattern8": {
        "pattern": r"\n[^\n]* run finished with [^\n]*...\n",
        "flags": re.IGNORECASE,
        "replacement": "\n<pt8>",
    },
    "pattern9": {
        "pattern": r"\n[^\n]*Failed to generate valid Python sketch[^\n]*...\n",
        "flags": re.IGNORECASE,
        "replacement": "\n<pt9>",
    },
    
}

# Compile patterns once and attach to the dict
for spec in PATTERN_SPECS.values():
    spec["compiled"] = re.compile(spec["pattern"], spec["flags"])

def sanitize_leftover_process_lines(
    text: str,
    *,
     patterns: dict[str, dict] = PATTERN_SPECS,
 ) -> str:
    """!
    @brief Remove remote-runner housekeeping chatter so the true exception stands out.

    Friendly version: replaces repetitive cleanup lines and infrastructure banners
    with short placeholders, making logs faster to skim and easier to classify.

    Technical detail: iterates over all patterns with a non-None `replacement`
    and applies regex substitutions in declaration order.

    @param text Raw log content to clean.
    @param patterns Pattern registry defining compiled regexes and optional replacements.
    @return str Cleaned log text with auxiliary noise collapsed.
    """
    cleaned = text
    for spec in patterns.values():
        replacement = spec.get("replacement")
        if replacement is not None:
            cleaned = spec["compiled"].sub(replacement, cleaned)
    return cleaned


@dataclass
class AttemptRecord:
    """!
    @brief Structured snapshot of a single autopilot attempt.

    Friendly version: the dataclass keeps the timestamp, identifies which run we are looking at, and stores the
    cleaned message and traceback so the attempt reads like a story instead of raw log noise.

    Technical detail: field names mirror downstream classifier expectations exactly, allowing JSON exports to
    map one-to-one onto this schema without additional coercion.

    @var timestamp Timestamp (YYYY-MM-DD HH:MM:SS,mmm) recorded in the log header.
    @var trace Trace identifier emitted by the remote runner.
    @var attempt Attempt index within the run sequence.
    @var attempt_total Total attempts recorded for the run.
    @var message Cleaned human-friendly failure headline if present.
    @var traceback Normalised traceback body associated with the attempt.
    """
    timestamp: str
    trace: str
    attempt: int
    attempt_total: int
    message: Optional[str]
    traceback: Optional[str]

    def as_dict(self) -> dict[str, Optional[str] | int]:
        """!
        @brief Return a JSON-friendly representation of the attempt.

        Friendly version: consumers get a ready-to-serialise dictionary with no surprise type changes.

        Technical detail: integers stay as integers and optional text fields remain optional so pandas or JSON
        callers can ingest the payload without post-processing.

        @return dict[str, Optional[str] | int] Flattened record preserving field names and types.
        """
        return {
            "timestamp": self.timestamp,
            "attempt": self.attempt,
            "trace": self.trace,
            "attempt_total": self.attempt_total,
            "message": self.message,
            "traceback": self.traceback,
        }

# %% [markdown]
# 

# %% [markdown]
# ### A.2. Extraction Helpers
# These helpers clean log text, extract human-readable message bodies, and emit `AttemptRecord` rows for each attempt.
# 

# %%



CLEANUP_FAILED_PATTERN = re.compile(
    r"\n[^\n]*Failed to kill leftover processes[^\n]*\n",
    re.IGNORECASE,
)
CLEANUP_PROCESS_PATTERN = re.compile(
    r"\n[^\n]*Cleaning up remote script: [^\n]*\n",
    re.IGNORECASE,
)

SUCCESS_PATTERN = re.compile(
    r"\n[^\n]*successfully[^\n]*\n",
    re.IGNORECASE,
)
USER_INPUT_PATTERN = re.compile(
    r"--\n[^\n]*User input acquired[^\n]*\n",
    re.IGNORECASE,
)


REPEATED_FAILURE_REPORT_PATTERN = re.compile(r"\n[^\n]*failed validation as reported above.", re.IGNORECASE)

INFO_PATTERN = re.compile(r'INFO:\s.*?\.', flags=re.IGNORECASE)


# def sanitize_leftover_process_lines(text: str) -> str:
#     """Collapse noisy housekeeping lines that obscure the real failure."""
#     process0 = CLEANUP_PROCESS_PATTERN.sub("<pt1>", text)
#     # Collapse housekeeping noise before further parsing steps.
#     process1 = CLEANUP_FAILED_PATTERN.sub("<cleanup-0>", process0)
#     # process2 = SUCCESS_PATTERN.sub("<pt2>", process1)
#     # process3 = REPEATED_FAILURE_REPORT_PATTERN.sub("<pt4>", process2)
#     # process04 = INFO_PATTERN.sub("<pt3>", process3)
#     # return USER_INPUT_PATTERN.sub("pt5", process1)

#     return text



def normalize_message_line(line: str) -> str:
    """!
    @brief Standardise severity prefixes for consistent downstream display.

    Friendly version: no matter how the remote runner phrases a warning or error, this helper rewrites it into a
    tidy format such as `ERROR: message`.

    Technical detail: searches for severity keywords, trims duplicate colons, and strips trailing punctuation so
    string comparisons behave predictably.

    @param line Original message line from the log.
    @return str Normalised line with a consistent severity prefix.
    """
    severity_match = re.search(r"\b(warning|error)\b", line, re.IGNORECASE)
    # Without a severity token we simply tidy whitespace to avoid losing informational lines.
    if not severity_match:
        return line.rstrip()
    severity = severity_match.group(1).upper()
    remainder = line[severity_match.end():].lstrip()
    if remainder.startswith(":"):
        remainder = remainder[1:].lstrip()
        result = f"{severity}: {remainder}".rstrip()
        return result.rstrip(": ")
    colon_index = remainder.find(":")
    if colon_index != -1:
        message_body = remainder[colon_index + 1 :].lstrip()
        if message_body:
            return f"{severity}: {message_body}".rstrip(" :")
    return f"{severity}: {remainder}".rstrip(" :")


def drop_redundant_stderr_traceback(
    message: Optional[str],
    traceback: Optional[str],
    trace_id: Optional[str] = None,
 ) -> tuple[Optional[str], Optional[str]]:
    """! Normalise stderr and remote traceback markers according to precedence.

    @param message
        Parsed attempt message that may include ``[STDERR]`` or ``[REMOTE TRACEBACK``.
    @param traceback
        Traceback text gathered from the attempt slice (left untouched unless a remote
        traceback marker is present).
    @param trace_id
        Optional identifier carried purely for diagnostic parity with prior versions.

    @return
        Tuple ``(message, traceback)`` where:
        - when both ``[STDERR]`` and ``[REMOTE TRACEBACK`` exist, the message becomes
          ``None`` and the original traceback is preserved;
        - when only ``[STDERR]`` exists, the message is returned verbatim and the
          traceback is set to ``None``;
        - otherwise, both values are returned unchanged.
    """
    # print("TRACE ID:", trace_id)
    # print("Original message:", message)
    # print("#"*10)
    # print("Original traceback:", traceback)
    # print("#"*30)
    
    if not message:
        return None, traceback

    has_stderr = "[STDERR]" in message
    has_remote_tb = "[REMOTE TRACEBACK" in message

    if has_stderr and has_remote_tb:
        return None, traceback

    if has_stderr:
        return message, None

    return message, traceback




def extract_message_and_traceback(section: str, trace_id: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """!
    @brief Separate the headline message and traceback from an attempt section.

    Friendly version: given the chunk of text for one attempt, the function pulls out the human-friendly summary
    and the detailed traceback so you can scan or classify them independently.

    Technical detail: iterates line-by-line looking for severity markers or the `failed validation` keyword,
    tracks the start of the traceback, normalises text, and finally removes redundant stderr output.

    @param section Text block corresponding to a single attempt.
    @param trace_id Optional identifier used in diagnostic logging.
    @return tuple(Optional[str], Optional[str]) Cleaned message and traceback pair for the attempt.
    """
    lines = section.splitlines()
    if not lines:
        return None, None
    message_lines: List[str] = []
    traceback_lines: List[str] = []
    capturing_message = False
    traceback_start: Optional[int] = None
    marker = "failed validation:"
    # Iterate over the section, skipping the header line, to locate message and traceback boundaries.
    for offset, line in enumerate(lines[1:], start=1):
        lowered = line.lower()
        if "warning" in lowered or "error" in lowered:
            capturing_message = True
            marker_idx = lowered.find(marker)
            if marker_idx != -1:
                prefix = line[: marker_idx + len(marker)].rstrip()
                normalized = normalize_message_line(prefix)
                if normalized:
                    message_lines.append(normalized)
                remainder = line[marker_idx + len(marker) :].lstrip()
                if remainder:
                    traceback_lines.append(remainder.rstrip())
                traceback_start = offset + 1
                break
            normalized = normalize_message_line(line)
            if normalized:
                message_lines.append(normalized)
            continue
        if capturing_message:
            marker_idx = lowered.find(marker)
            if marker_idx != -1:
                prefix = line[: marker_idx + len(marker)].rstrip()
                normalized = normalize_message_line(prefix)
                if normalized:
                    message_lines.append(normalized)
                remainder = line[marker_idx + len(marker) :].lstrip()
                if remainder:
                    traceback_lines.append(remainder.rstrip())
                traceback_start = offset + 1
                break
            if "traceback" in lowered:
                traceback_start = offset
                break
            normalized = normalize_message_line(line)
            if normalized:
                message_lines.append(normalized)
            continue
        if "traceback" in lowered:
            traceback_start = offset
            break
        marker_idx = lowered.find(marker)
        if marker_idx != -1:
            traceback_lines.append(line[marker_idx + len(marker) :].lstrip().rstrip())
            traceback_start = offset + 1
            break
    if traceback_start is not None:
        traceback_lines.extend(line.rstrip() for line in lines[traceback_start:])
    message = "\n".join(filter(None, message_lines)).strip() or None
    traceback = "\n".join(filter(None, traceback_lines)).strip() or None
    message, traceback = drop_redundant_stderr_traceback(message, traceback, trace_id=trace_id)
    return message, traceback


def parse_attempt_sections(log_text: str) -> List[AttemptRecord]:
    """!
    @brief Convert an entire log into a list of AttemptRecord instances.

    Friendly version: slices the log into discrete attempts, runs the extractors, and returns handy dataclass
    objects ready for JSON serialisation.

    Technical detail: relies on ATTEMPT_PATTERN to mark boundaries, validates trace identifiers, skips entries
    lacking both message and traceback, and normalises each record before returning.

    @param log_text Full raw log contents to parse.
    @return List[AttemptRecord] Structured attempts extracted from the log.
    """
    matches = list(ATTEMPT_PATTERN.finditer(log_text))
    records: List[AttemptRecord] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(log_text)
        section = log_text[start:end]
        # print("match.group:", match.group("trace"))
        trace_id = match.group("trace").strip()
        # print("trace_id:", trace_id)
        # Guard against malformed attempt headers that would later break classification.
        if not trace_id:
            raise ValueError("Empty trace ID found in log parsing.")
        message, traceback = extract_message_and_traceback(section, trace_id=trace_id)
        # Skip benign attempts that produced neither a message nor a traceback body.
        if not message and not traceback:
            continue
        # Persist the parsed attempt to the structured payload expected by downstream tooling.
        records.append(
            AttemptRecord(
                timestamp=match.group("timestamp"),
                # trace=trace_id.split(":")[0],
                trace=trace_id.rstrip(":"),
                attempt=int(match.group("attempt")),
                attempt_total=int(match.group("total")),
                message=message,
                traceback=(
                    traceback.replace("Traceback (most recent call last):\n  ", "").replace("Traceback: ", "")
                    if traceback
                    else None
                ),
            )
        )
    return records

# %% [markdown]
# ### A.3. Batch JSON Export
# Helpers that persist JSON files per raw log. Run the cell below when you are ready to refresh `data/json/`.
# 

# %%
def jsonize_log_file(log_path: Path, output_dir: Path) -> Optional[Path]:
    """!
    @brief Convert a single raw log into structured JSON.

    Friendly version: point this helper at one `.log` file and it writes a neatly formatted JSON document with
    each attempt parsed and ready for exploration.

    Technical detail: reads UTF-8 text, sanitises it, converts attempt sections into dictionaries, and persists
    the list to `output_dir/<stem>.json`. Returns `None` when no attempts were detected to avoid empty files.

    @param log_path Path to the raw log file.
    @param output_dir Destination directory for the generated JSON.
    @return Optional[Path] Path to the written JSON file or None if nothing was exported.
    """
    text = log_path.read_text(encoding="utf-8")
    text = sanitize_leftover_process_lines(text)
    records = parse_attempt_sections(text)
    if not records:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{log_path.stem}.json"
    payload = [record.as_dict() for record in records]
    # Persist a prettified JSON blob so humans can inspect the intermediate output easily.
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def jsonize_log_directory(raw_dir: Path, output_dir: Path) -> List[Path]:
    """!
    @brief Batch convert every log file in a directory into JSON outputs.

    Friendly version: aim it at a folder of logs and receive a list of freshly minted JSON files, with progress
    echoed for peace of mind.

    Technical detail: iterates the directory deterministically, delegates per-file conversion to
    jsonize_log_file, and collects only the paths actually written so callers can feed subsequent stages.

    @param raw_dir Directory containing `.log` files to convert.
    @param output_dir Destination directory for all generated JSON files.
    @return List[Path] Paths to JSON files created during the batch run.
    """
    written_paths: List[Path] = []
    for log_path in sorted(raw_dir.glob("*.log")):
        # print("processing:", log_path)
        output_path = jsonize_log_file(log_path, output_dir)
        if output_path:
            written_paths.append(output_path)
    return written_paths

# %% [markdown]
# ### A.4. Run JSONizer
# Use the flag below to safely regenerate JSON files. Keeping it `False` avoids unintentional overwrites while you adjust parsing rules.
# 

# %%
RUN_JSONIZE = True  # Flip to True to regenerate structured JSON from raw logs.

if RUN_JSONIZE:
    # Offer visibility into which raw logs will be processed before writing any files.
    # print("Found raw log files:", list(RAW_LOG_DIR.glob("*.log")))
    generated_paths = jsonize_log_directory(RAW_LOG_DIR, JSON_OUTPUT_DIR)
    # print(f"Wrote {len(generated_paths)} JSON files to {JSON_OUTPUT_DIR}")
else:
    # Friendly reminder that nothing will be written until you consciously enable the toggle.
    print("Skipping JSON export; enable RUN_JSONIZE when you are ready to write files.")

# %% [markdown]
# ## B. Classification Pipeline
# The remaining cells deal with keyword heuristics and reporting. They consume the JSON artefacts produced above but never modify the exporter.
# 

# %% [markdown]
# ### B.1. Keyword Grammar and Containers
# Define the keyword expression DSL plus the dataclasses that hold rule metadata and match results.
# 

# %%
# Keyword expression grammar and classification containers.
@dataclass(frozen=True)
class KeywordExpression:
    """Boolean expression tree that evaluates keyword logic against text."""
    operator: str
    operands: tuple["KeywordExpression", ...] = ()
    value: Optional[str] = None

    def evaluate(self, text: str) -> tuple[bool, List[str]]:
        operator = self.operator.lower()
        if operator == "term":
            if not self.value:
                return False, []
            matched = self.value in text
            return matched, ([self.value] if matched else [])
        if operator == "and":
            hits: List[str] = []
            for operand in self.operands:
                ok, operand_hits = operand.evaluate(text)
                if not ok:
                    return False, []
                hits.extend(operand_hits)
            return True, hits
        if operator == "or":
            hits: List[str] = []
            matched = False
            for operand in self.operands:
                ok, operand_hits = operand.evaluate(text)
                if ok:
                    matched = True
                    hits.extend(operand_hits)
            return matched, hits
        if operator == "not":
            if len(self.operands) != 1:
                raise ValueError("NOT expressions require exactly one operand")
            ok, _ = self.operands[0].evaluate(text)
            return (not ok), []
        raise ValueError(f"Unsupported keyword operator '{self.operator}'")


KeywordOperand = Union[str, KeywordExpression]
KeywordSpec: TypeAlias = Union[str, list["KeywordSpec"], dict[str, "KeywordSpec"]]

def _ensure_expression_operand(operand: KeywordOperand) -> KeywordExpression:
    """Normalise raw keyword operands into KeywordExpression nodes."""
    if isinstance(operand, KeywordExpression):
        return operand
    if isinstance(operand, str):
        return KeywordExpression(operator="term", value=operand.lower())
    raise TypeError(f"Unsupported operand type: {type(operand)!r}")


def kw_any(*operands: KeywordOperand) -> KeywordExpression:
    """Return a keyword expression that matches when any operand matches."""
    normalized: list[KeywordExpression] = []
    for operand in operands:
        expr = _ensure_expression_operand(operand)
        if expr.operator.lower() == "or":
            normalized.extend(expr.operands)
        else:
            normalized.append(expr)
    return KeywordExpression(operator="or", operands=tuple(normalized))


def kw_all(*operands: KeywordOperand) -> KeywordExpression:
    """Return a keyword expression that requires every operand to match."""
    normalized: list[KeywordExpression] = []
    for operand in operands:
        expr = _ensure_expression_operand(operand)
        if expr.operator.lower() == "and":
            normalized.extend(expr.operands)
        else:
            normalized.append(expr)
    return KeywordExpression(operator="and", operands=tuple(normalized))


def kw_not(operand: KeywordOperand) -> KeywordExpression:
    """Return a keyword expression that negates the supplied operand."""
    expr = _ensure_expression_operand(operand)
    return KeywordExpression(operator="not", operands=(expr,))


@dataclass
class Rule:
    """Heuristic rule used to bucket attempts into meta/extended/refined labels."""
    meta: str
    extended: str
    refined: str
    keywords: Optional[KeywordSpec] = None
    exception_labels: Optional[List[str]] = None
    priority: int = 100
    keyword_expression: Optional[KeywordExpression] = None


@dataclass
class Classification:
    """Result produced when a rule matches an attempt."""
    rule: Rule
    matched_keywords: List[str]
    matched_labels: List[str]

# %% [markdown]
# ### B.2. Rulebook
# All heuristic rules live here. The notebook now loads a single unified rule catalogue shared with the scripts.
# 
# %%

# Rulebook centralises keyword heuristics used by the classifier.
def build_rulebook(raw_rules: Optional[Iterable[dict[str, object]]] = None) -> List[Rule]:
    """Return a normalised set of classification rules."""

    source_rules = list(raw_rules or RAW_RULES)

    def _normalize_keyword_spec(spec: object) -> KeywordSpec:
        if isinstance(spec, str):
            return spec.lower()
        if isinstance(spec, list):
            return [_normalize_keyword_spec(item) for item in spec]
        if isinstance(spec, tuple):
            return [_normalize_keyword_spec(item) for item in spec]
        if isinstance(spec, dict):
            normalized: dict[str, KeywordSpec] = {}
            for key, value in spec.items():
                key_lower = key.lower()
                normalized[key_lower] = _normalize_keyword_spec(value)
            return normalized
        raise TypeError(f"Unsupported keyword spec type: {type(spec)!r}")

    def _normalize_exception_labels(labels: object | None) -> List[str]:
        if labels is None:
            return []
        if isinstance(labels, (list, tuple, set)):
            return [str(label).lower() for label in labels]
        return [str(labels).lower()]

    def _expression_from_spec(spec: KeywordSpec) -> KeywordExpression:
        if isinstance(spec, str):
            return KeywordExpression(operator="term", value=spec)
        if isinstance(spec, list):
            if not spec:
                raise ValueError("Keyword lists cannot be empty")
            return kw_any(*(_expression_from_spec(item) for item in spec))
        if isinstance(spec, dict):
            expressions: List[KeywordExpression] = []
            for operator, value in spec.items():
                op = operator.lower()
                if op in {"_and", "and"}:
                    operands = value if isinstance(value, list) else [value]
                    expressions.append(
                        kw_all(*(_expression_from_spec(item) for item in operands))
                    )
                elif op in {"_or", "or"}:
                    operands = value if isinstance(value, list) else [value]
                    expressions.append(
                        kw_any(*(_expression_from_spec(item) for item in operands))
                    )
                elif op in {"_not", "not"}:
                    operands = value if isinstance(value, list) else [value]
                    for operand in operands:
                        expressions.append(kw_not(_expression_from_spec(operand)))
                else:
                    raise ValueError(
                        f"Unsupported keyword operator '{operator}' in rule specification"
                    )
            if not expressions:
                raise ValueError("Keyword expression dictionary must contain at least one operator")
            if len(expressions) == 1:
                return expressions[0]
            return kw_all(*expressions)
        raise TypeError(f"Unsupported keyword spec type: {type(spec)!r}")

    normalized_rules: List[Rule] = []
    for raw_rule in source_rules:
        if isinstance(raw_rule, Rule):
            mapping = {
                "meta": raw_rule.meta,
                "extended": raw_rule.extended,
                "refined": raw_rule.refined,
                "keywords": raw_rule.keywords,
                "exception_labels": raw_rule.exception_labels,
                "priority": raw_rule.priority,
            }
        else:
            mapping = dict(raw_rule)

        keyword_spec_obj = mapping.get("keywords")
        if keyword_spec_obj is None:
            raise ValueError(f"Rule '{mapping.get('refined')}' must define a keyword specification")

        normalized_spec = _normalize_keyword_spec(keyword_spec_obj)
        keyword_expression = _expression_from_spec(normalized_spec)

        normalized_labels = _normalize_exception_labels(mapping.get("exception_labels"))

        priority_raw = mapping.get("priority", 100)
        try:
            priority_value = int(cast(Union[int, str], priority_raw))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Priority for rule '{mapping.get('refined')}' must be an integer") from exc

        normalized_rules.append(
            Rule(
                meta=str(mapping["meta"]),
                extended=str(mapping["extended"]),
                refined=str(mapping["refined"]),
                keywords=normalized_spec,
                exception_labels=normalized_labels if normalized_labels else None,
                priority=priority_value,
                keyword_expression=keyword_expression,
            )
        )

    return normalized_rules


RULEBOOK = build_rulebook()

# %% [markdown]
# ### B.3. Core Classification Logic
# Evaluate rules against attempts, build JSON-serialisable logs, and summarise category counts.
# 

# %%
def evaluate_rule(text: str, rule: Rule) -> Optional[Classification]:
    """Return the matching Classification if the rule triggers for the text."""
    if not rule.keyword_expression:
        return None
    matched, keyword_hits = rule.keyword_expression.evaluate(text)
    if not matched:
        return None
    # Deduplicate while preserving match order for readability
    seen = set()
    ordered_hits: List[str] = []
    for keyword in keyword_hits:
        if keyword not in seen:
            seen.add(keyword)
            ordered_hits.append(keyword)
    label_hits: List[str] = []
    if rule.exception_labels:
        label_hits = [label for label in rule.exception_labels if label in text]
        if not label_hits:
            return None
    return Classification(rule=rule, matched_keywords=ordered_hits, matched_labels=label_hits)


def classify_record(
    record: AttemptRecord,
    rules: Optional[Iterable[Rule]] = None,
) -> Optional[Classification]:
    """Classify a single AttemptRecord using the supplied or default rules."""
    ruleset = list(rules or RULEBOOK)
    # Snapshot rules so we can sort without mutating the preset.
    ruleset.sort(key=lambda candidate: candidate.priority)
    text = f"{record.message or ''}\n{record.traceback or ''}".lower()
    # Combine message and traceback into a lower-cased search corpus.
    for rule in ruleset:
        evaluation = evaluate_rule(text, rule)
        if evaluation:
            return evaluation
    return None


def build_classification_log(
    records: Iterable[AttemptRecord],
    rules: Optional[Iterable[Rule]] = None,
) -> List[dict[str, object]]:
    """Create a serialisable log describing rule hits for every attempt."""
    log: List[dict[str, object]] = []
    # Build a serialisable record for downstream exports and inspection.
    for record in records:
        classification = classify_record(record, rules)
        log.append(
            {
                "timestamp": record.timestamp,
                "trace": record.trace,
                "attempt": record.attempt,
                "attempt_total": record.attempt_total,
                "message": record.message,
                "traceback": record.traceback,
                "meta": classification.rule.meta if classification else None,
                "extended": classification.rule.extended if classification else None,
                "refined": classification.rule.refined if classification else None,
                "priority": classification.rule.priority if classification else None,
                "matched_keywords": classification.matched_keywords if classification else [],
                "matched_labels": classification.matched_labels if classification else [],
            }
        )
    return log


def summarise_by_category(
    classification_log: Iterable[dict[str, object]]
) -> dict[str, dict[str, object]]:
    """Produce nested counters grouped by meta/extended/refined labels."""
    summary: dict[str, dict[str, object]] = {}
    for entry in classification_log:
        # Aggregate hierarchical counts for coverage diagnostics.
        meta = entry.get("meta") or "Unclassified"
        extended = entry.get("extended") or "Unclassified"
        refined = entry.get("refined") or "Unclassified"
        meta_bucket = summary.setdefault(meta, {"count": 0, "extended": {}})
        meta_bucket["count"] += 1
        extended_bucket = meta_bucket["extended"].setdefault(
            extended, {"count": 0, "refined": {}},
        )
        extended_bucket["count"] += 1
        extended_bucket["refined"][refined] = (
            extended_bucket["refined"].get(refined, 0) + 1
        )
    return summary


def render_classification_overview(
    classification_log: Iterable[dict[str, object]],
    max_trace: int = 36,
) -> str:
    """Return a monospace table highlighting the dominant error categories."""
    rows: List[str] = []
    # Render a simple text table for quick notebook previews.
    header = (
        f"{'timestamp':<23} | {'trace':<{max_trace}} | {'meta':<28} | {'refined':<32} | keywords"
    )
    rows.append(header)
    rows.append("-" * len(header))
    for entry in classification_log:
        trace = (entry.get("trace") or "")[: max_trace - 1]
        meta = entry.get("meta") or "—"
        refined = entry.get("refined") or "—"
        keywords = ", ".join(entry.get("matched_keywords") or [])
        rows.append(
            f"{entry.get('timestamp'):<23} | {trace:<{max_trace}} | {meta:<28} | {refined:<32} | {keywords}"
        )
    return "\n".join(rows)

# %% [markdown]
# ### B.4. Tabular and Visual Helpers
# Utilities that convert logs to DataFrames, plot distributions, and surface rule coverage gaps.
# 

# %%
def classification_log_to_frame(
    classification_log: Iterable[dict[str, object]],
    *,
    level: str = "refined",
    include_unclassified: bool = True,
):
    """Render the classification log as a tally grouped by the requested level."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required for dataframe export") from exc

    if level not in {"meta", "extended", "refined"}:
        raise ValueError("level must be one of 'meta', 'extended', or 'refined'")

    normalized_rows: List[dict[str, object]] = []
    # Flatten the log so pandas can group by the requested level.
    for entry in classification_log:
        meta = entry.get("meta")
        extended = entry.get("extended")
        refined = entry.get("refined")
        if not include_unclassified and meta is None:
            continue
        normalized_rows.append(
            {
                "timestamp": entry.get("timestamp"),
                "trace": entry.get("trace"),
                "attempt": entry.get("attempt"),
                "attempt_total": entry.get("attempt_total"),
                "meta": meta or "Unclassified",
                "extended": extended or "Unclassified",
                "refined": refined or "Unclassified",
            }
        )
    frame = pd.DataFrame(normalized_rows)
    if frame.empty:
        return frame
    tally = frame.groupby(level, dropna=False).size().reset_index(name="count")
    tally = tally.sort_values("count", ascending=False).reset_index(drop=True)
    return tally


def plot_error_distribution(
    classification_log: Iterable[dict[str, object]],
    *,
    level: str = "refined",
    top_n: Optional[int] = None,
    ax=None,
):
    """Visualise the category distribution for quick notebook sanity checks."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting") from exc

    tally = classification_log_to_frame(classification_log, level=level)
    if tally.empty:
        raise ValueError("classification_log is empty; nothing to plot")

    display_tally = tally.head(top_n) if top_n else tally
    # Limit the display to the top categories when requested.
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, len(display_tally) * 0.4)))
    ax.barh(display_tally[level], display_tally["count"], color="#4C72B0")
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    ax.set_ylabel(level.capitalize())
    ax.set_title(f"Error distribution by {level}")
    for count, label in zip(display_tally["count"], range(len(display_tally))):
        ax.text(count + max(display_tally["count"]) * 0.01, label, str(count), va="center")
    plt.tight_layout()
    return ax, display_tally

# %%
def _format_keyword_spec(spec: Optional[KeywordSpec]) -> str:
    """Render a keyword specification dictionary as a compact JSON string."""
    if spec is None:
        return ""
    return json.dumps(spec, sort_keys=True)


def rulebook_as_frame(rules: Iterable[Rule]):
    """Return the active rules as a pandas DataFrame for quick inspection."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required to inspect the rulebook") from exc

    frame = pd.DataFrame(
        # One row per rule for simple filtering/sorting in notebooks.
        [
            {
                "priority": rule.priority,
                "meta": rule.meta,
                "extended": rule.extended,
                "refined": rule.refined,
                "keywords": _format_keyword_spec(rule.keywords),
                "exceptions": ", ".join(rule.exception_labels or []),
            }
            for rule in rules
        ]
    )
    if frame.empty:
        return frame
    return frame.sort_values("priority").reset_index(drop=True)


def classification_coverage(classification_log: Iterable[dict[str, object]]) -> dict[str, float | int]:
    """Return coverage statistics describing how many attempts were classified."""
    total = 0
    classified = 0
    for entry in classification_log:
        total += 1
        if entry.get("meta"):
            classified += 1
    if total == 0:
        return {"total": 0, "classified": 0, "unclassified": 0, "coverage": 0.0}
    return {
        "total": total,
        "classified": classified,
        "unclassified": total - classified,
        "coverage": classified / total,
    }


def unclassified_examples(
    classification_log: Iterable[dict[str, object]],
    *,
    limit: Optional[int] = 10,
    contains: Optional[str] = None,
) -> object:
    """Return a DataFrame with representative examples that still lack a label."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required to explore classification logs") from exc

    rows: List[dict[str, object]] = []
    needle = contains.lower() if contains else None
    # Optional substring filter narrows the unclassified sample set.
    for entry in classification_log:
        if entry.get("meta"):
            continue
        combined = "\n".join(filter(None, [entry.get("message"), entry.get("traceback")]))
        if needle and needle not in combined.lower():
            continue
        rows.append(
            {
                "timestamp": entry.get("timestamp"),
                "trace": entry.get("trace"),
                "message": entry.get("message"),
                "traceback": entry.get("traceback"),
            }
        )
    frame = pd.DataFrame(rows)
    if limit is not None and not frame.empty:
        return frame.head(limit)
    return frame


def compare_reports(reports: Iterable[dict[str, object]], *, level: str = "meta"):
    """Contrast multiple classification runs as a pivot table."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required to compare reports") from exc

    comparison_frames = []
    for report in reports:
        log_path = Path(report["log_path"])
        classification_log = json.loads(log_path.read_text(encoding="utf-8"))
        tally = classification_log_to_frame(classification_log, level=level)
        # Re-use tally helper so comparisons stay consistent across sections.
        if tally.empty:
            continue
        tally["source"] = log_path.stem.replace("_classified", "")
        comparison_frames.append(tally)
    if not comparison_frames:
        return pd.DataFrame()
    combined = pd.concat(comparison_frames, ignore_index=True)
    pivot = combined.pivot_table(
        index=level,
        columns="source",
        values="count",
        fill_value=0,
    )
    return pivot.sort_values(by=list(pivot.columns), ascending=False)

# %% [markdown]
# ### B.5. Classifier Entry Points
# Batch functions that read JSON logs, apply the rulebook, and persist artefacts under `data/classification/`.
# 

# %%
def classify_json_log(
    json_path: Path,
    classify_dir: Path = CLASSIFY_OUTPUT_DIR,
    rules: Optional[Iterable[Rule]] = None,
    max_trace: int = 48,
) -> dict[str, object]:
    """Run heuristic classification for a single JSON log and persist artifacts."""
    classify_dir.mkdir(parents=True, exist_ok=True)
    # Ensure output directory exists before writing artefacts.
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    records = [AttemptRecord(**item) for item in payload]
    # Restore dataclass instances for easier rule evaluation.
    classification_log = build_classification_log(records, rules)
    overview = render_classification_overview(classification_log, max_trace=max_trace)
    # Produce a human-readable table for quick inspection.
    summary = summarise_by_category(classification_log)
    log_path = classify_dir / f"{json_path.stem}_classified.json"
    summary_path = classify_dir / f"{json_path.stem}_summary.json"
    overview_path = classify_dir / f"{json_path.stem}_overview.txt"
    log_path.write_text(json.dumps(classification_log, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    overview_path.write_text(overview, encoding="utf-8")
    print(f"\n=== Classification overview for {json_path.name} ===")
    print(overview)
    return {
        "log_path": log_path,
        "summary_path": summary_path,
        "overview_path": overview_path,
        "summary": summary,
    }


def classify_all_json_logs(
    json_dir: Path = JSON_OUTPUT_DIR,
    classify_dir: Path = CLASSIFY_OUTPUT_DIR,
    rules: Optional[Iterable[Rule]] = None,
    max_trace: int = 48,
) -> List[dict[str, object]]:
    """Batch classifier entry point over every JSON file in ``json_dir``."""
    reports: List[dict[str, object]] = []
    for json_path in sorted(json_dir.glob("*.json")):
        # Deterministic ordering keeps diff noise low between runs.
        reports.append(
            classify_json_log(
                json_path=json_path,
                classify_dir=classify_dir,
                rules=rules,
                max_trace=max_trace,
            )
        )
    return reports

# %% [markdown]
# ### B.6. Run Classifier
# Toggle execution with the flag below to avoid accidental overwrites during rulebook experimentation.
# 

# %%
try:
    reports  # type: ignore[name-defined]
except NameError:
    reports: List[dict[str, object]] = []

RUN_CLASSIFICATION = True  # Set to True to regenerate classification artefacts.

if RUN_CLASSIFICATION:
    reports = classify_all_json_logs()
    print(f"Generated {len(reports)} classification reports in {CLASSIFY_OUTPUT_DIR}")
else:
    print("Skipping classification; enable RUN_CLASSIFICATION to refresh artefacts.")

# %% [markdown]
# ### B.7. Inspect Latest Classification
# Quickly visualise the meta-category distribution for the newest report.
# 

# %%
if reports:
    latest_report = reports[-1]
    latest_log = json.loads(Path(latest_report["log_path"]).read_text(encoding="utf-8"))
    ax, tally = plot_error_distribution(latest_log, level="meta")
    try:
        from IPython.display import display  # type: ignore
    except ImportError:
        print(tally)
    else:
        display(tally)
else:
    print("No classification reports available. Run the previous cell to generate them.")

# %% [markdown]
# ## Appendix. Manual Keyword Exploration Workflow
# 1. Run the JSONization section with `RUN_JSONIZE = True` to refresh structured data for the logs you care about.
# 2. Flip `RUN_CLASSIFICATION = True` and execute the classifier cell to regenerate artefacts. Inspect the printed overview to confirm expected behaviour.
# 3. Use `rulebook_as_frame(RULEBOOK)` to audit existing heuristics and their priorities. Identify gaps or overlapping keywords.
# 4. Load the latest log via `json.loads(Path(report["log_path"]).read_text())` and call `unclassified_examples(...)` to sample uncategorised attempts. Look for recurring phrases, exception names, or stack trace fragments.
# 5. Draft new `Rule` entries (start in the `minimal` preset while iterating) with targeted keywords or exception labels. Keep priorities tight so more specific rules win over generic fallbacks.
# 6. Score potential keywords manually: check that they appear in failing examples but not in successful ones, and verify they are resilient to casing or punctuation variance.
# 7. After tweaks, rerun the classifier cell and compare results using `classification_coverage(...)` for hit-rate deltas plus `compare_reports(...)` to spot category churn between runs.
# 8. Plot distributions with `plot_error_distribution(...)` at different levels (`meta`, `extended`, `refined`) to ensure new rules shift counts in expected directions.
# 9. When a rule looks noisy, narrow the expression (e.g., wrap keywords in `kw_all` with distinctive context terms) or add `kw_not` guards to avoid false positives.
# 10. Once coverage improves, rerun the JSONizer (if parsing changes) and classifier end-to-end, capture before/after tallies, and document the supporting log samples alongside any remaining assumptions.
# 


