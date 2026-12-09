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
SENSOR_PATTERN = re.compile(r"sensor_\d+")
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
REPLY_SCHEMA = {
    "type": "OBJECT",
    "required": ["notes"],
    "properties": {
        "notes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": [
                    "engine_id",
                    "action",
                    "predicted_rul",
                    "adjusted_rul",
                    "drivers",
                    "explanation",
                ],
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


def show_number(number) -> str:
    text = f"{float(number):.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-") else "0"


def allowed_numbers(engine, safety_margin: float) -> list[float]:
    values = [
        engine["engine_id"],
        engine["predicted_rul"],
        engine["true_rul"],
        engine["error"],
        engine["adjusted_rul"],
        safety_margin,
        *ACTION_CONFIG.values(),
    ]
    values.extend(item["drift_std"] for item in engine["drivers"])
    return [float(value) for value in values]


def numbers_in_text(text: str) -> list[float]:
    stripped = SENSOR_PATTERN.sub(" ", text)
    return [float(match) for match in NUMBER_PATTERN.findall(stripped)]


def close_to_input(number: float, allowed: list[float]) -> bool:
    return any(abs(number - value) <= 0.1 for value in allowed)


def validate_note(engine, note, safety_margin: float) -> str | None:
    """Return a rejection reason, or None when the note keeps the advisor's values."""
    if note.get("action") != engine["action"]:
        return f"action is {note.get('action')}, advisor says {engine['action']}"
    if int(note.get("engine_id")) != int(engine["engine_id"]):
        return f"engine_id is {note.get('engine_id')}, advisor says {engine['engine_id']}"
    for field in ("predicted_rul", "adjusted_rul"):
        if not close_to_input(float(note[field]), [float(engine[field])]):
            return f"{field} {note[field]} does not match the advisor value {engine[field]}"

    allowed_sensors = {item["sensor"] for item in engine["drivers"]}
    named = set(SENSOR_PATTERN.findall(note.get("explanation", "")))
    named.update(item.get("sensor", "") for item in note.get("drivers", []))
    named.discard("")
    unknown = sorted(named - allowed_sensors)
    if unknown:
        return f"{unknown[0]} is not one of this engine's drivers"

    allowed = allowed_numbers(engine, safety_margin)
    for number in numbers_in_text(note.get("explanation", "")):
        if not close_to_input(number, allowed):
            return f"number {show_number(number)} does not match an input value"
    return None


def template_explanation(engine, safety_margin: float) -> str:
    drifts = ", ".join(
        f"{item['sensor']} at {show_number(item['drift_std'])}" for item in engine["drivers"]
    )
    return (
        f"Engine {engine['engine_id']} is marked {engine['action']}, with predicted "
        f"remaining life {show_number(engine['predicted_rul'])} cycles and adjusted "
        f"remaining life {show_number(engine['adjusted_rul'])} cycles after a safety "
        f"margin of {show_number(safety_margin)} cycles. "
        f"The sensor drifts are {drifts} standard deviations, and the action thresholds "
        f"are example values, not real maintenance limits. "
        f"This note came from the template."
    )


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
    return publish(engine, template_explanation(engine, safety_margin), "template", safety_margin)


def resolve_note(engine, candidate, safety_margin: float) -> dict:
    reason = validate_note(engine, candidate, safety_margin)
    if reason is None:
        explanation = candidate["explanation"]
        if "This note came from the LLM." not in explanation:
            explanation = explanation.rstrip() + " This note came from the LLM."
        return publish(engine, explanation, "llm", safety_margin)
    logger.warning("Rejected note for engine %s: %s", engine["engine_id"], reason)
    return template_note(engine, safety_margin)


def fleet_summary(engines) -> str:
    counts = {action: 0 for action in ("remove now", "schedule removal", "monitor")}
    for engine in engines:
        counts[engine["action"]] = counts.get(engine["action"], 0) + 1
    total = len(engines)
    return (
        f"The fleet has {total} engines: {counts['remove now']} remove now, "
        f"{counts['schedule removal']} schedule removal, and {counts['monitor']} monitor."
    )


def render_markdown(summary: str, notes: list[dict]) -> str:
    lines = ["# Maintenance notes", "", summary, ""]
    for note in notes:
        drifts = ", ".join(
            f"{item['sensor']} at {show_number(item['drift_std'])}" for item in note["drivers"]
        )
        lines.extend(
            [
                f"## Engine {note['engine_id']}",
                "",
                f"- Action: {note['action']}",
                f"- Predicted RUL: {show_number(note['predicted_rul'])} cycles",
                f"- Adjusted RUL: {show_number(note['adjusted_rul'])} cycles",
                f"- Safety margin: {show_number(note['safety_margin'])} cycles",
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


def notes_from_candidates(engines, candidates, safety_margin: float) -> list[dict]:
    by_id = {int(note["engine_id"]): note for note in candidates}
    notes = []
    for engine in engines:
        candidate = by_id.get(int(engine["engine_id"]))
        if candidate is None:
            logger.warning("Rejected note for engine %s: no note was provided", engine["engine_id"])
            notes.append(template_note(engine, safety_margin))
        else:
            notes.append(resolve_note(engine, candidate, safety_margin))
    return notes


def run_template(report_path, markdown_path, json_path, include_all: bool = False) -> dict:
    report = load_report(report_path)
    selected = select_engines(report["engines"], include_all)
    margin = float(report["validation_rmse"])
    notes = []
    for engine in selected:
        note = template_note(engine, margin)
        reason = validate_note(engine, note, margin)
        if reason is not None:
            logger.warning("Rejected note for engine %s: %s", engine["engine_id"], reason)
        notes.append(note)
    document = {
        "fleet_summary": fleet_summary(report["engines"]),
        "mode": "none",
        "agent": None,
        "model": None,
        "notes": notes,
    }
    return write_explanations(document, markdown_path, json_path)


def build_prompt(report: dict, include_all: bool) -> str:
    selected = select_engines(report["engines"], include_all)
    margin = float(report["validation_rmse"])
    engine_data = {
        "safety_margin": margin,
        "example_thresholds": ACTION_CONFIG,
        "engines": selected,
    }
    example = {
        "agent": "name of the coding agent or chat app",
        "model": "name of the model",
        "notes": [
            {
                "engine_id": 0,
                "action": "remove now",
                "predicted_rul": 0.0,
                "adjusted_rul": 0.0,
                "drivers": [{"sensor": "sensor_0", "drift_std": 0.0}],
                "explanation": (
                    "Three sentences or fewer. Repeat only the values from the engine data. "
                    "Say the thresholds are example values."
                ),
            }
        ],
    }
    return "\n".join(
        [
            "# Maintenance note request",
            "",
            "Write a plain-English maintenance note for each engine below.",
            "You must use only the given values. Do not invent a remaining-life number, an action, or a sensor.",
            "Each explanation is 3 sentences or fewer and says the thresholds are example values.",
            "The thresholds are example values, not real maintenance limits.",
            "Copy predicted_rul, adjusted_rul, action, and the drivers from that engine's data.",
            "The safety margin is the validation RMSE already subtracted to make adjusted_rul.",
            "",
            "Write the reply to results/llm_reply.json.",
            "The example below shows the JSON shape only. Do not copy its numbers.",
            "",
            "```json",
            json.dumps(example, indent=2),
            "```",
            "",
            "Engine data:",
            "",
            "```json",
            json.dumps(engine_data, indent=2),
            "```",
            "",
        ]
    )


def export_prompt(report_path, prompt_path, include_all: bool = False) -> Path:
    report = load_report(report_path)
    prompt_path = Path(prompt_path)
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(build_prompt(report, include_all), encoding="utf-8")
    return prompt_path


def import_reply(report_path, reply_path, markdown_path, json_path, include_all: bool = False) -> dict:
    report = load_report(report_path)
    reply = json.loads(Path(reply_path).read_text(encoding="utf-8"))
    notes_in = reply["notes"] if isinstance(reply, dict) else reply
    agent = reply.get("agent") if isinstance(reply, dict) else None
    model = reply.get("model") if isinstance(reply, dict) else None
    selected = select_engines(report["engines"], include_all)
    margin = float(report["validation_rmse"])
    document = {
        "fleet_summary": fleet_summary(report["engines"]),
        "mode": "import",
        "agent": agent,
        "model": model,
        "notes": notes_from_candidates(selected, notes_in, margin),
    }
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
        contents=build_prompt(report, include_all),
        config=gemini_config(),
    )
    reply = json.loads(response.text)
    margin = float(report["validation_rmse"])
    document = {
        "fleet_summary": fleet_summary(report["engines"]),
        "mode": "api",
        "agent": "Gemini",
        "model": model,
        "notes": notes_from_candidates(selected, reply["notes"], margin),
    }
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
