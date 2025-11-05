# %% [markdown]
# # Autopilot Log Analysis Scratchpad
# This reorganised notebook splits raw log JSONization from heuristic classification so that tweaks to one stage do not destabilise the other.
# 

# %% [markdown]
# ## Notebook Goals
# - Convert embedded autopilot experiment logs into structured JSON artefacts.
# - Classify parsed attempts with keyword heuristics without coupling the JSON exporter.
# - Provide reusable utilities for inspecting coverage, comparing runs, and plotting distributions.
# 

# %% [markdown]
# ## Environment Setup
# Paths are anchored relative to the repository root. Toggle cells are provided so the notebook never writes to disk unless you explicitly opt in.
# 

# %% [markdown]
# ### Assumptions & Constraints
# - Parses logs located under `data/raw_logs/` and writes derived artefacts beneath `data/` unless you override the paths.
# - Requires `pandas`/`matplotlib` only when inspection helpers are executed; core JSONization stays dependency-light.
# - Dedupe logic assumes `[STDERR]` payloads are Python list literals as emitted by the remote runner.
# - Notebook expects Python 3.10+ and UTF-8 log files; mixed encodings may require extra preprocessing.
# 

# %%
from __future__ import annotations

import ast

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Union

BASE_DIR = Path("..")  # Notebook lives in scripts/, repo root sits one level up.
RAW_LOG_DIR = BASE_DIR / "data/raw_logs"
JSON_OUTPUT_DIR = BASE_DIR / "data/json"
CLASSIFY_OUTPUT_DIR = BASE_DIR / "data/classification"


# %% [markdown]
# ## JSONization Pipeline
# The following cells focus exclusively on parsing raw `.log` files into structured JSON payloads.  
# 

# %% [markdown]
# ### Patterns and Data Model
# Regex patterns locate individual attempt blocks and strip noisy bookkeeping messages. `AttemptRecord` captures the canonical schema for downstream processing.
# 

# %%
# Regular expressions carve raw logs into attempt-sized chunks.
ATTEMPT_PATTERN = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\s+\w+\s+(?P<trace>.+?): Attempt (?P<attempt>\d+) of (?P<total>\d+)",
    re.MULTILINE,
)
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
    r"\n[^\n]*User input acquired[^\n]*\n",
    re.IGNORECASE,
)


@dataclass
class AttemptRecord:
    """Normalized view of a single attempt extracted from the raw log."""
    timestamp: str
    trace: str
    attempt: int
    attempt_total: int
    message: Optional[str]
    traceback: Optional[str]

    def as_dict(self) -> dict[str, Optional[str] | int]:
        """Return a JSON-serialisable representation used by downstream steps."""
        return {
            "timestamp": self.timestamp,
            "attempt": self.attempt,
            "trace": self.trace,
            "attempt_total": self.attempt_total,
            "message": self.message,
            "traceback": self.traceback,
        }


# %% [markdown]
# ### Extraction Helpers
# These helpers clean log text, extract human-readable message bodies, and emit `AttemptRecord` rows for each attempt.
# 

# %%
def sanitize_leftover_process_lines(text: str) -> str:
    """Collapse noisy housekeeping lines that obscure the real failure."""
    process0 = CLEANUP_PROCESS_PATTERN.sub("\n<<cleanup-process>>\n", text)
    # Collapse housekeeping noise before further parsing steps.
    process1 = CLEANUP_FAILED_PATTERN.sub("<<cleanup-result-0>>\n", process0)
    process2 = SUCCESS_PATTERN.sub("", process1)
    return USER_INPUT_PATTERN.sub("", process2)


def normalize_message_line(line: str) -> str:
    """Standardise varying error/warning prefixes for readability."""
    severity_match = re.search(r"\b(warning|error)\b", line, re.IGNORECASE)
    # Capture severity tokens so downstream displays stay consistent.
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
) -> Optional[str]:
    """Remove STDOUT tracebacks already present in the traceback payload."""
    if not message or not traceback or "[STDERR]" not in message:
        return message
    
    print("We have message:", message)
    
    normalized_traceback = re.sub(r"\s+", "", traceback)
    print("We have normalized traceback:", normalized_traceback)

    # Normalise traceback whitespace for reliable comparison.
    marker = "[STDERR]"

    def _extract_list_literal(text: str) -> tuple[Optional[str], int]:
        # Walk the string to pull out the literal `[ ... ]` block safely.
        index = 0
        length = len(text)
        while index < length and text[index].isspace():
            index += 1
        if index >= length or text[index] != "[":
            return None, index
        start = index
        depth = 0
        in_string = False
        quote = ""
        escape = False
        for offset in range(start, length):
            # Manual scanner avoids false positives inside nested brackets or quotes.
            char = text[offset]
            if in_string:
                if escape:
                    escape = False
                    continue
                if char == "\\":
                    escape = True
                    continue
                if char == quote:
                    in_string = False
                continue
            if char in ("'", '"'):
                in_string = True
                quote = char
            elif char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    return text[start : offset + 1], offset + 1
        return None, index

    result_parts: List[str] = []
    position = 0
    changed = False
    while position < len(message):
        # Sweep message text to locate each `[STDERR]` block.
        marker_index = message.find(marker, position)
        if marker_index == -1:
            result_parts.append(message[position:])
            break
        result_parts.append(message[position:marker_index])
        tail = message[marker_index + len(marker):]
        literal, consumed = _extract_list_literal(tail)
        segment_text = tail[:consumed] if consumed else ""
        remove_segment = False
        if literal and "Traceback (most recent call last):" in literal:
            # Only consider STDERR blocks that actually contain tracebacks.
            try:
                entries = ast.literal_eval(literal)
            except (ValueError, SyntaxError):
                entries = None
            if isinstance(entries, list):
                candidate = "\n".join(str(part).strip() for part in entries)
                if re.sub(r"\s+", "", candidate) == normalized_traceback:
                    remove_segment = True
        if remove_segment:
            # Skip stderr content already represented in the traceback field.
            position = marker_index + len(marker) + consumed
            changed = True
            continue
        result_parts.append(marker)
        if segment_text:
            result_parts.append(segment_text)
        position = marker_index + len(marker) + consumed
    cleaned = "".join(result_parts)
    if changed:
        cleaned = cleaned.strip()
        return cleaned or None
    return message


def extract_message_and_traceback(section: str) -> tuple[Optional[str], Optional[str]]:
    """Pull the human-readable message and traceback from an attempt slice."""
    lines = section.splitlines()
    if not lines:
        return None, None
    message_lines: List[str] = []
    traceback_lines: List[str] = []
    capturing_message = False
    traceback_start: Optional[int] = None
    marker = "failed validation:"
    for offset, line in enumerate(lines[1:], start=1):
    # Inspect attempt section line-by-line to isolate message and traceback.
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
    message = drop_redundant_stderr_traceback(message, traceback)
    return message, traceback


def parse_attempt_sections(log_text: str) -> List[AttemptRecord]:
    """Return AttemptRecord rows for every attempt found in the raw log."""
    matches = list(ATTEMPT_PATTERN.finditer(log_text))
    records: List[AttemptRecord] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(log_text)
        section = log_text[start:end]
        message, traceback = extract_message_and_traceback(section)
        if not message and not traceback:
            continue
        records.append(
    # Persist each parsed attempt to the structured payload.
            AttemptRecord(
                timestamp=match.group("timestamp"),
                trace=match.group("trace").strip(),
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
# ### Batch JSON Export
# Helpers that persist JSON files per raw log. Run the cell below when you are ready to refresh `data/json/`.
# 

# %%
def jsonize_log_file(log_path: Path, output_dir: Path) -> Optional[Path]:
    """Parse a single raw log file and persist its structured JSON payload."""
    text = log_path.read_text(encoding="utf-8")
    text = sanitize_leftover_process_lines(text)
    records = parse_attempt_sections(text)
    if not records:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{log_path.stem}.json"
    payload = [record.as_dict() for record in records]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def jsonize_log_directory(raw_dir: Path, output_dir: Path) -> List[Path]:
    """Batch convert every ``*.log`` file in ``raw_dir`` into JSON outputs."""
    written_paths: List[Path] = []
    for log_path in sorted(raw_dir.glob("*.log")):
        output_path = jsonize_log_file(log_path, output_dir)
        if output_path:
            written_paths.append(output_path)
    return written_paths


# %% [markdown]
# ### Run JSONizer
# Use the flag below to safely regenerate JSON files. Keeping it `False` avoids unintentional overwrites while you adjust parsing rules.
# 

# %%
RUN_JSONIZE = True  # Flip to True to regenerate structured JSON from raw logs.

if RUN_JSONIZE:
    generated_paths = jsonize_log_directory(RAW_LOG_DIR, JSON_OUTPUT_DIR)
    print(f"Wrote {len(generated_paths)} JSON files to {JSON_OUTPUT_DIR}")
else:
    print("Skipping JSON export; enable RUN_JSONIZE when you are ready to write files.")


# %% [markdown]
# ## Classification Pipeline
# The remaining cells deal with keyword heuristics and reporting. They consume the JSON artefacts produced above but never modify the exporter.
# 

# %% [markdown]
# ### Keyword Grammar and Containers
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
    keywords: Optional[List[str]] = None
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
# ### Rulebook Presets
# All heuristic rules live here. Switch `CURRENT_RULE_PRESET` when you want to compare the minimal versus full catalogue.
# 

# %%
# Rulebook presets centralise keyword heuristics used by the classifier.
def build_rulebook(*, preset: str = "full") -> List[Rule]:
    """Return a set of classification rules assembled from the requested preset."""
    raw_rulesets: dict[str, List[Rule]] = {
        "empty": [],
        "minimal": [
            Rule(
                meta="Backend/Infrastructure Error",
                extended="Remote Execution Failure",
                refined="Backend connection lost",
                keywords=[
                    "connectionerror",
                    "remotedisconnected",
                    "timed out",
                    "oserror: [errno",
                ],
                exception_labels=["ConnectionError", "TimeoutError", "OSError"],
                priority=20,
            ),
            Rule(
                meta="Backend/Infrastructure Error",
                extended="HTTP Connection Failure",
                refined="HTTP retries exhausted",
                keywords=[
                    "api connection error",
                    "ollamaexception",
                    "failed to establish a new connection",
                ],
                priority=30,
            ),
            Rule(
                meta="Workflow Control Error",
                extended="Generator Aborted",
                refined="PySketchGenerator aborted",
                keywords=[
                    "generator aborted",
                    "run aborted",
                    "pysketchgenerator run aborted",
                ],
                priority=40,
            ),
        ],
        "full": [
            Rule(
                meta="Infrastructure Error",
                extended="CUDA Runtime Failure",
                refined="Remote CUDA runtime failure",
                keywords=["cuda error"],
            ),
            Rule(
                meta="Code Generation Error",
                extended="Generated Script Issues",
                refined="Generated script incomplete/invalid",
                keywords=[
                    "not complete",
                    "generated script is not",
                    "please ensure the generated",
                    "valid code block",
                ],
            ),
            Rule(
                meta="Python Runtime Error",
                extended="Indexing Error",
                refined="Axis or index out of bounds",
                keywords=["out of bounds", "axis ", "index "],
                exception_labels=["IndexError", "ValueError"],
            ),
            Rule(
                meta="TensorFlow Lite Error",
                extended="Tensor Type Mismatch",
                refined="Input tensor dtype mismatch",
                keywords=["set tensor", "expected type", "tensor"],
                exception_labels=["ValueError"],
            ),
            Rule(
                meta="TensorFlow Lite Error",
                extended="Tensor Shape Mismatch",
                refined="Input tensor shape mismatch",
                keywords=["resizeinputtensor", "shape", "dimensional"],
                exception_labels=["ValueError"],
            ),
            Rule(
                meta="TensorFlow Lite Error",
                extended="Tensor Arena Failure",
                refined="Arena allocation overflow",
                keywords=["tensor_arena", "allocatetensors failed", "failed to allocate"],
                exception_labels=["RuntimeError", "ValueError"],
            ),
            Rule(
                meta="Library Import Error",
                extended="Missing Import",
                refined="Module not found",
                keywords=["no module named"],
                exception_labels=["ModuleNotFoundError", "ImportError"],
            ),
            Rule(
                meta="Library Import Error",
                extended="Symbol Not Defined",
                refined="NameError library symbol",
                keywords=["is not defined"],
                exception_labels=["NameError"],
            ),
            Rule(
                meta="Library API Error",
                extended="Attribute Missing",
                refined="Library attribute unavailable",
                keywords=["has no attribute"],
                exception_labels=["AttributeError"],
            ),
            Rule(
                meta="Hardware Inference Error",
                extended="OpenCV Capture Failure",
                refined="Video device unavailable",
                keywords=["cap_v4l", "vidioc", "[ warn:0@", "opencv:"],
                exception_labels=["TypeError", "ValueError", "OSError"],
            ),
            Rule(
                meta="Hardware Inference Error",
                extended="OpenCV DNN Failure",
                refined="OpenCV DNN inference error",
                keywords=["opencv(", "tfconv", "dnn"],
                exception_labels=["cv2.error"],
            ),
            Rule(
                meta="Python Runtime Error",
                extended="Encoding Error",
                refined="Unicode decode failure",
                keywords=["unicodedecodeerror", "can't decode"],
                exception_labels=["UnicodeDecodeError"],
            ),
            Rule(
                meta="Python Runtime Error",
                extended="Type Handling",
                refined="TypeError general",
                keywords=["typeerror"],
                exception_labels=["TypeError"],
            ),
            Rule(
                meta="Python Runtime Error",
                extended="Value Consistency",
                refined="ValueError general",
                keywords=["valueerror"],
                exception_labels=["ValueError"],
            ),
            Rule(
                meta="Filesystem Error",
                extended="Missing Path",
                refined="Missing file or directory",
                keywords=["no such file or directory", "filenotfounderror"],
                exception_labels=["FileNotFoundError"],
            ),
            Rule(
                meta="Backend/Infrastructure Error",
                extended="Remote Execution Failure",
                refined="Backend connection lost",
                keywords=[
                    "connectionerror",
                    "remotedisconnected",
                    "timed out",
                    "oserror: [errno",
                ],
                exception_labels=["ConnectionError", "TimeoutError", "OSError"],
            ),
            # Rule(
            #     meta="Backend/Infrastructure Error",
            #     extended="Remote STDERR Output",
            #     refined="Remote stderr failure",
            #     keywords=["[stderr", "remote stderr", "❌ remote"],
            # ),
            Rule(
                meta="Backend/Infrastructure Error",
                extended="HTTP Connection Failure",
                refined="HTTP retries exhausted",
                keywords=[
                    "api connection error",
                    "ollamaexception",
                    "failed to establish a new connection",
                ],
            ),
            # Rule(
            #     meta="Backend/Infrastructure Error",
            #     extended="Remote Traceback Forwarded",
            #     refined="Remote traceback surfaced",
            #     keywords=[
            #         "python traceback detected in remote execution",
            #         "remote traceback detected",
            #         "[remote traceback]",
            #     ],
            # ),
            # Rule(
            #     meta="Backend/Infrastructure Error",
            #     extended="Cleanup Failure",
            #     refined="Remote cleanup failure",
            #     keywords=["failed to kill leftover processes", "failed to clean up"],
            # ),
            # Rule(
            #     meta="Workflow Control Error",
            #     extended="Generator Aborted",
            #     refined="PySketchGenerator aborted",
            #     keywords=[
            #         "generator aborted",
            #         "run aborted",
            #         "pysketchgenerator run aborted",
            #     ],
            # ),
        ],
    }
    if preset not in raw_rulesets:
        available = ", ".join(sorted(raw_rulesets.keys()))
        raise ValueError(f"Unknown preset '{preset}'. Available options: {available}")

    def _normalize_rules(rules: List[Rule]) -> List[Rule]:
        normalized: List[Rule] = []
        for rule in rules:
            normalized_keywords = [keyword.lower() for keyword in (rule.keywords or [])]
            normalized.append(
                Rule(
                    meta=rule.meta,
                    extended=rule.extended,
                    refined=rule.refined,
                    keywords=normalized_keywords,
                    exception_labels=[label.lower() for label in rule.exception_labels] if rule.exception_labels else None,
                    priority=rule.priority,
                    keyword_expression=_resolve_keyword_expression(rule, normalized_keywords),
                )
            )
        return normalized

    def _resolve_keyword_expression(rule: Rule, normalized_keywords: List[str]) -> KeywordExpression:
        if rule.keyword_expression:
            return _normalize_expression(rule.keyword_expression)
        if normalized_keywords:
            return kw_any(*normalized_keywords)
        raise ValueError(
            f"Rule '{rule.refined}' must define either 'keywords' or 'keyword_expression'."
        )

    def _normalize_expression(expression: KeywordExpression) -> KeywordExpression:
        operator = expression.operator.lower()
        if operator == "term":
            return KeywordExpression(operator="term", value=(expression.value or "").lower())
        return KeywordExpression(
            operator=operator,
            operands=tuple(_normalize_expression(child) for child in expression.operands),
        )

    return _normalize_rules(raw_rulesets[preset])


CURRENT_RULE_PRESET = "minimal"  # Toggle to "full" for the expanded rule set.
RULEBOOK = build_rulebook(preset=CURRENT_RULE_PRESET)


# %% [markdown]
# ### Core Classification Logic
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
# ### Tabular and Visual Helpers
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
                "keywords": ", ".join(rule.keywords or []),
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
# ### Classifier Entry Points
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
# ### Run Classifier
# Toggle execution with the flag below to avoid accidental overwrites during rulebook experimentation.
# 

# %%
try:
    reports  # type: ignore[name-defined]
except NameError:
    reports: List[dict[str, object]] = []

RUN_CLASSIFICATION = False  # Set to True to regenerate classification artefacts.

if RUN_CLASSIFICATION:
    reports = classify_all_json_logs()
    print(f"Generated {len(reports)} classification reports in {CLASSIFY_OUTPUT_DIR}")
else:
    print("Skipping classification; enable RUN_CLASSIFICATION to refresh artefacts.")


# %% [markdown]
# ### Inspect Latest Classification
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
# ## Manual Keyword Exploration Workflow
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


