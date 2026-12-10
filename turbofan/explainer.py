"""Plain-English maintenance notes for the FD001 advisor report."""

import argparse
import json
import logging
import os
import re
from pathlib import Path

from turbofan.advisor import ACTION_CONFIG

logger = logging.getLogger(__name__)

DEFAULT_REPORT_PATH = Path("results") / "advisor_report.json"
DEFAULT_PROMPT_PATH = Path("results") / "llm_prompt.md"
DEFAULT_REPLY_PATH = Path("results") / "llm_reply.json"
DEFAULT_MARKDOWN_PATH = Path("results") / "advisor_explanations.md"
DEFAULT_JSON_PATH = Path("results") / "advisor_explanations.json"
DEFAULT_MODEL = "gemini-4-neon"
ACTIONABLE = ("remove now", "schedule removal")
PLACEHOLDERS = (
    "engine_id",
    "action",
    "predicted_rul",
    "adjusted_rul",
    "margin",
    "driver_1",
    "driver_1_drift",
    "driver_2",
    "driver_2_drift",
    "driver_3",
    "driver_3_drift",
)
PLACEHOLDER_PATTERN = re.compile(r"\{([^{}]+)\}")
SENSOR_WRITTEN_PATTERN = re.compile(r"sensor[\s_\-]*\d+", re.IGNORECASE)


def template_explanation(engine) -> str:
    opening = (
        "Engine {engine_id} is marked {action}, with predicted remaining life "
        "{predicted_rul} cycles and adjusted remaining life {adjusted_rul} cycles "
        "after a safety margin of {margin} cycles."
    )
    pieces = []
    for index in range(1, min(len(engine["drivers"]), 3) + 1):
        pieces.append(f"{{driver_{index}}} at {{driver_{index}_drift}}")
    if not pieces:
        return opening
    return opening + " The drifts are " + ", ".join(pieces) + " standard deviations."
REPLY_SCHEMA = {
    "type": "OBJECT",
    "required": ["notes"],
    "properties": {
        "notes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": ["engine_id", "action", "explanation"],
                "properties": {
                    "engine_id": {"type": "INTEGER"},
                    "action": {"type": "STRING"},
                    "predicted_rul": {"type": "NUMBER"},
                    "adjusted_rul": {"type": "NUMBER"},
                    "drivers": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "required": ["sensor", "drift_std"],
                            "properties": {
                                "sensor": {"type": "STRING"},
                                "drift_std": {"type": "NUMBER"},
                            },
                        },
                    },
                    "explanation": {"type": "STRING"},
                },
            },
        }
    },
}


def load_report(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_engines(engines, include_all: bool) -> list[dict]:
    if include_all:
        return list(engines)
    return [engine for engine in engines if engine["action"] in ACTIONABLE]


def round_1(number) -> str:
    return f"{float(number):.1f}"


def sentence_count(text: str) -> int:
    protected = re.sub(
        r"\b(?:e\.g\.|i\.e\.)",
        lambda match: match.group(0).replace(".", "\0"),
        text,
        flags=re.IGNORECASE,
    )
    return len([piece for piece in re.split(r"[.!?]+", protected.strip()) if piece.strip()])


def placeholder_values(engine, safety_margin: float) -> dict[str, str]:
    values = {
        "engine_id": str(engine["engine_id"]),
        "action": str(engine["action"]),
        "predicted_rul": round_1(engine["predicted_rul"]),
        "adjusted_rul": round_1(engine["adjusted_rul"]),
        "margin": round_1(safety_margin),
    }
    for index, driver in enumerate(engine["drivers"][:3], start=1):
        values[f"driver_{index}"] = str(driver["sensor"])
        values[f"driver_{index}_drift"] = round_1(driver["drift_std"])
    return values


def fill_placeholders(text: str, engine, safety_margin: float) -> str:
    values = placeholder_values(engine, safety_margin)

    def replace(match):
        return values.get(match.group(1), match.group(0))

    return PLACEHOLDER_PATTERN.sub(replace, text)


def finish_explanation(text: str, source: str) -> str:
    who = "the LLM" if source == "llm" else "the template"
    return (
        text.rstrip()
        + " The action thresholds are example values, not real maintenance limits."
        + f" This note came from {who}."
    )


def validate_note(engine, note) -> str | None:
    """Return a rejection reason, or None when the raw explanation is safe to fill in."""
    if note.get("action") != engine["action"]:
        return f"action is {note.get('action')}, advisor says {engine['action']}"
    explanation = note.get("explanation")
    if not isinstance(explanation, str):
        return "note is missing an explanation"
    if not explanation.strip():
        return "explanation is empty"
    names = PLACEHOLDER_PATTERN.findall(explanation)
    unknown = [name for name in names if name not in PLACEHOLDERS]
    if unknown:
        return f"unknown placeholder {{{unknown[0]}}}"
    driver_count = len(engine["drivers"])
    for name in names:
        match = re.fullmatch(r"driver_([123])(?:_drift)?", name)
        if match and int(match.group(1)) > driver_count:
            return "uses a driver this engine does not have"
    without_placeholders = PLACEHOLDER_PATTERN.sub(" ", explanation)
    sensor = SENSOR_WRITTEN_PATTERN.search(without_placeholders)
    if sensor:
        return f"explanation names a sensor directly: {sensor.group(0)}"
    if re.search(r"sensor", without_placeholders, re.IGNORECASE):
        return "explanation contains the word sensor"
    if re.search(r"\d", without_placeholders):
        return "explanation contains a digit"
    if "{" in without_placeholders or "}" in without_placeholders:
        return "explanation has a leftover brace"
    if sentence_count(explanation) > 3:
        return "explanation has more than 3 sentences"
    return None


def publish(engine, explanation: str, source: str, safety_margin: float) -> dict:
    return {
        "engine_id": engine["engine_id"],
        "action": engine["action"],
        "predicted_rul": engine["predicted_rul"],
        "adjusted_rul": engine["adjusted_rul"],
        "drivers": engine["drivers"],
        "explanation": explanation,
        "source": source,
        "safety_margin": safety_margin,
    }


def template_note(engine, safety_margin: float) -> dict:
    filled = fill_placeholders(template_explanation(engine), engine, safety_margin)
    return publish(engine, finish_explanation(filled, "template"), "template", safety_margin)


def resolve_note(engine, candidate, safety_margin: float) -> dict:
    if not isinstance(candidate, dict):
        logger.warning("Rejected note for engine %s: note is not an object", engine["engine_id"])
        return template_note(engine, safety_margin)
    reason = validate_note(engine, candidate)
    if reason is None:
        filled = fill_placeholders(candidate["explanation"], engine, safety_margin)
        return publish(engine, finish_explanation(filled, "llm"), "llm", safety_margin)
    logger.warning("Rejected note for engine %s: %s", engine["engine_id"], reason)
    return template_note(engine, safety_margin)


def fleet_summary(engines) -> str:
    counts = {action: 0 for action in ("remove now", "schedule removal", "monitor")}
    for engine in engines:
        counts[engine["action"]] = counts.get(engine["action"], 0) + 1
    return (
        f"The fleet has {len(engines)} engines: {counts['remove now']} remove now, "
        f"{counts['schedule removal']} schedule removal, and {counts['monitor']} monitor."
    )


def render_markdown(summary: str, notes: list[dict]) -> str:
    lines = ["# Maintenance notes", "", summary, ""]
    for note in notes:
        drifts = ", ".join(
            f"{item['sensor']} at {round_1(item['drift_std'])}" for item in note["drivers"]
        )
        lines.extend(
            [
                f"## Engine {note['engine_id']}",
                "",
                f"- Action: {note['action']}",
                f"- Predicted RUL: {round_1(note['predicted_rul'])} cycles",
                f"- Adjusted RUL: {round_1(note['adjusted_rul'])} cycles",
                f"- Safety margin: {round_1(note['safety_margin'])} cycles",
                f"- Drivers: {drifts} standard deviations",
                f"- Source: {note['source']}",
                "",
                note["explanation"],
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_explanations(document: dict, markdown_path, json_path) -> dict:
    markdown_path = Path(markdown_path)
    json_path = Path(json_path)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(
        render_markdown(document["fleet_summary"], document["notes"]),
        encoding="utf-8",
    )
    return document


def strip_fences(text: str) -> str:
    blocks = fenced_blocks(text)
    if blocks:
        return blocks[0]
    return text.strip()


def fenced_blocks(text: str) -> list[str]:
    matches = re.finditer(
        r"```[ \t]*(?:json)?[ \t]*(?:\r?\n)?(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return [match.group(1).strip() for match in matches]


def reply_from_parsed(parsed) -> dict | None:
    if isinstance(parsed, list):
        return {"notes": parsed, "agent": None, "model": None}
    if isinstance(parsed, dict) and isinstance(parsed.get("notes"), list):
        return parsed
    return None


def parse_reply_text(text) -> tuple[dict | None, str | None]:
    if text is None or not str(text).strip():
        return None, "The reply was empty."
    raw = str(text).strip()
    try:
        reply = reply_from_parsed(json.loads(raw))
    except json.JSONDecodeError:
        reply = None
    if reply is not None:
        return reply, None
    for block in fenced_blocks(raw):
        try:
            reply = reply_from_parsed(json.loads(block))
        except json.JSONDecodeError:
            continue
        if reply is not None and len(reply["notes"]) > 0:
            return reply, None
    decoder = json.JSONDecoder()
    for index, character in enumerate(raw):
        if character != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(raw, index)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("notes"), list) and parsed["notes"]:
            return parsed, None
    return None, "The reply could not be parsed as JSON."


def notes_from_candidates(engines, candidates, safety_margin: float) -> list[dict]:
    selected_ids = {int(engine["engine_id"]) for engine in engines}
    by_id = {}
    for note in candidates:
        if not isinstance(note, dict) or "engine_id" not in note:
            logger.warning("Skipped a malformed note")
            continue
        try:
            engine_id = int(note["engine_id"])
        except (TypeError, ValueError):
            logger.warning("Skipped a malformed note")
            continue
        if engine_id not in selected_ids:
            logger.warning("Extra engine %s is not in this report", engine_id)
            continue
        if engine_id in by_id:
            logger.warning("Two notes have the same engine_id %s", engine_id)
            continue
        by_id[engine_id] = note
    notes = []
    for engine in engines:
        candidate = by_id.get(int(engine["engine_id"]))
        if candidate is None:
            logger.warning("Rejected note for engine %s: no note was provided", engine["engine_id"])
            notes.append(template_note(engine, safety_margin))
        else:
            notes.append(resolve_note(engine, candidate, safety_margin))
    return notes


def document_for(report, notes, mode: str, agent, model) -> dict:
    return {
        "fleet_summary": fleet_summary(report["engines"]),
        "mode": mode,
        "agent": agent,
        "model": model,
        "notes": notes,
    }


def explanations_from_text(report, text, include_all: bool, mode: str, agent=None, model=None) -> dict:
    selected = select_engines(report["engines"], include_all)
    margin = float(report["validation_rmse"])
    parsed, error = parse_reply_text(text)
    if error is not None:
        print(f"Could not parse the reply: {error} Using template notes for every engine.")
        notes = [template_note(engine, margin) for engine in selected]
        if mode == "import":
            agent = None
            model = None
    else:
        notes = notes_from_candidates(selected, parsed.get("notes", []), margin)
        if isinstance(parsed, dict):
            agent = parsed.get("agent", agent)
            model = parsed.get("model", model)
    return document_for(report, notes, mode, agent, model)


def run_template(report_path, markdown_path, json_path, include_all: bool = False) -> dict:
    report = load_report(report_path)
    selected = select_engines(report["engines"], include_all)
    margin = float(report["validation_rmse"])
    notes = []
    for engine in selected:
        candidate = {"action": engine["action"], "explanation": template_explanation(engine)}
        reason = validate_note(engine, candidate)
        if reason is not None:
            logger.warning("Rejected note for engine %s: %s", engine["engine_id"], reason)
        notes.append(template_note(engine, margin))
    return write_explanations(document_for(report, notes, "none", None, None), markdown_path, json_path)


def public_engine(engine, safety_margin: float) -> dict:
    return {
        "engine_id": engine["engine_id"],
        "action": engine["action"],
        "predicted_rul": round(float(engine["predicted_rul"]), 1),
        "adjusted_rul": round(float(engine["adjusted_rul"]), 1),
        "margin": round(float(safety_margin), 1),
        "drivers": [
            {
                "sensor": item["sensor"],
                "drift_std": round(float(item["drift_std"]), 1),
            }
            for item in engine["drivers"][:3]
        ],
    }


def build_prompt(report: dict, include_all: bool, for_api: bool = False) -> str:
    selected = select_engines(report["engines"], include_all)
    margin = float(report["validation_rmse"])
    engine_data = {
        "safety_margin": round(margin, 1),
        "example_thresholds": {
            name: round(float(limit), 1) for name, limit in ACTION_CONFIG.items()
        },
        "engines": [public_engine(engine, margin) for engine in selected],
    }
    example = {
        "agent": "name of the coding agent or chat app",
        "model": "name of the model",
        "notes": [
            {
                "engine_id": 0,
                "action": "remove now",
                "explanation": (
                    "Engine {engine_id} is marked {action}. "
                    "Predicted remaining life is {predicted_rul} cycles and adjusted "
                    "remaining life is {adjusted_rul} cycles after a safety margin of {margin} cycles. "
                    "The largest drifts are {driver_1} at {driver_1_drift}, {driver_2} at "
                    "{driver_2_drift}, and {driver_3} at {driver_3_drift} standard deviations."
                ),
            }
        ],
    }
    lines = [
        "# Maintenance note request",
        "",
        "Write a plain-English maintenance note for each engine.",
        "The explanation must use placeholders instead of numbers or sensor names.",
        "Allowed placeholders are {engine_id}, {action}, {predicted_rul}, {adjusted_rul}, {margin}, "
        "{driver_1}, {driver_1_drift}, {driver_2}, {driver_2_drift}, {driver_3}, and {driver_3_drift}.",
        "Do not type a digit. Do not type a sensor name in any spelling, such as sensor 11 or SENSOR11.",
        "Use at most 3 sentences. Do not write the thresholds sentence; the program adds it.",
        "The example below shows the JSON shape and a placeholder explanation. Do not copy its zeros.",
        "",
        "```json",
        json.dumps(example, indent=2),
        "```",
        "",
        "Engine data, with every value rounded to 1 decimal:",
        "",
        "```json",
        json.dumps(engine_data, indent=2),
        "```",
        "",
    ]
    if not for_api:
        lines[8:8] = ["Write the reply to results/llm_reply.json.", ""]
    return "\n".join(lines)


def export_prompt(report_path, prompt_path, include_all: bool = False) -> Path:
    report = load_report(report_path)
    prompt_path = Path(prompt_path)
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(build_prompt(report, include_all, for_api=False), encoding="utf-8")
    return prompt_path


def import_reply(report_path, reply_path, markdown_path, json_path, include_all: bool = False) -> dict:
    report = load_report(report_path)
    reply_path = Path(reply_path)
    try:
        text = reply_path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        print(f"Could not read {reply_path}. Using template notes for every engine.")
        selected = select_engines(report["engines"], include_all)
        margin = float(report["validation_rmse"])
        notes = [template_note(engine, margin) for engine in selected]
        document = document_for(report, notes, "import", None, None)
        return write_explanations(document, markdown_path, json_path)
    document = explanations_from_text(report, text, include_all, "import")
    return write_explanations(document, markdown_path, json_path)


def gemini_config():
    from google.genai import types

    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        response_mime_type="application/json",
        response_schema=REPLY_SCHEMA,
    )


def run_api(
    report_path,
    markdown_path,
    json_path,
    model: str = DEFAULT_MODEL,
    client=None,
    include_all: bool = False,
) -> dict:
    report = load_report(report_path)
    selected = select_engines(report["engines"], include_all)
    engine_word = "engine" if len(selected) == 1 else "engines"
    print(f"Sending {len(selected)} {engine_word} to {model}.")
    if client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY to use --mode api.")
        from google import genai

        client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(report, include_all, for_api=True),
        config=gemini_config(),
    )
    text = getattr(response, "text", None)
    document = explanations_from_text(report, text, include_all, "api", agent="Gemini", model=model)
    return write_explanations(document, markdown_path, json_path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Write plain-English notes for advisor actions.")
    parser.add_argument(
        "--mode",
        choices=("none", "export", "import", "api"),
        default="none",
        help="none writes templates. export and import are the recommended path. api calls Gemini.",
    )
    parser.add_argument("--all", action="store_true", help="Write a note for every engine.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model used by --mode api.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--reply", type=Path, default=DEFAULT_REPLY_PATH)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON_PATH)
    args = parser.parse_args(argv)
    if args.mode == "none":
        run_template(args.report, args.markdown, args.output, args.all)
    elif args.mode == "export":
        export_prompt(args.report, args.prompt, args.all)
    elif args.mode == "import":
        import_reply(args.report, args.reply, args.markdown, args.output, args.all)
    else:
        run_api(args.report, args.markdown, args.output, model=args.model, include_all=args.all)


if __name__ == "__main__":
    main()
