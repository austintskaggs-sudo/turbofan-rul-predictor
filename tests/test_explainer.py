import json
import logging

import pytest

from turbofan.explainer import (
    export_prompt,
    import_reply,
    resolve_note,
    run_api,
    run_template,
)


ENGINE = {
    "engine_id": 4,
    "predicted_rul": 18.0,
    "true_rul": 12.0,
    "error": 6.0,
    "adjusted_rul": 4.84,
    "action": "remove now",
    "drivers": [
        {"sensor": "sensor_11", "drift_std": 1.5},
        {"sensor": "sensor_4", "drift_std": -0.8},
        {"sensor": "sensor_15", "drift_std": 0.4},
    ],
}
MONITOR = {
    "engine_id": 9,
    "predicted_rul": 80.0,
    "true_rul": 70.0,
    "error": 10.0,
    "adjusted_rul": 66.84,
    "action": "monitor",
    "drivers": [
        {"sensor": "sensor_7", "drift_std": 0.2},
        {"sensor": "sensor_12", "drift_std": 0.1},
        {"sensor": "sensor_20", "drift_std": -0.3},
    ],
}
MARGIN = 13.16


def valid_explanation():
    return (
        "Engine 4 is marked remove now, with predicted remaining life 18.0 cycles "
        "and adjusted remaining life 4.84 cycles after a safety margin of 13.16 cycles. "
        "The sensor drifts are sensor_11 at 1.5, sensor_4 at -0.8, and sensor_15 at 0.4 "
        "standard deviations, and the action thresholds are example values, not real "
        "maintenance limits. This note came from the LLM."
    )


def valid_note():
    return {
        "engine_id": 4,
        "action": "remove now",
        "predicted_rul": 18.0,
        "adjusted_rul": 4.84,
        "drivers": ENGINE["drivers"],
        "explanation": valid_explanation(),
    }


def report():
    return {
        "validation_rmse": MARGIN,
        "engines": [ENGINE, MONITOR],
    }


def test_validator_rejects_a_wrong_number(caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["explanation"] = valid_explanation().replace("18.0", "999")

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert "999" in caplog.text


def test_validator_rejects_a_wrong_action(caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["action"] = "monitor"

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert result["action"] == "remove now"
    assert "monitor" in caplog.text


def test_validator_rejects_an_unknown_sensor(caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["explanation"] = valid_explanation().replace("sensor_11", "sensor_99")

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert "sensor_99" in caplog.text


def test_template_mode_covers_actionable_engines_only(tmp_path):
    report_path = tmp_path / "advisor_report.json"
    markdown_path = tmp_path / "advisor_explanations.md"
    json_path = tmp_path / "advisor_explanations.json"
    report_path.write_text(json.dumps(report()), encoding="utf-8")

    run_template(report_path, markdown_path, json_path, include_all=False)

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert [note["engine_id"] for note in saved["notes"]] == [4]
    note = saved["notes"][0]
    assert note["source"] == "template"
    assert note["action"] == "remove now"
    assert note["predicted_rul"] == 18.0
    assert note["adjusted_rul"] == 4.84
    assert "example values" in note["explanation"]
    assert "template" in note["explanation"]
    assert "sensor_11" in note["explanation"]
    assert "Engine 9" not in markdown
    assert "monitor" in saved["fleet_summary"]


def test_export_and_import_round_trip(tmp_path):
    report_path = tmp_path / "advisor_report.json"
    prompt_path = tmp_path / "llm_prompt.md"
    reply_path = tmp_path / "llm_reply.json"
    markdown_path = tmp_path / "advisor_explanations.md"
    json_path = tmp_path / "advisor_explanations.json"
    report_path.write_text(json.dumps(report()), encoding="utf-8")

    export_prompt(report_path, prompt_path, include_all=False)
    prompt = prompt_path.read_text(encoding="utf-8")
    assert "results/llm_reply.json" in prompt
    assert "18.0" in prompt
    assert "sensor_11" in prompt
    assert "use only the given values" in prompt
    assert '"explanation"' in prompt

    reply_path.write_text(json.dumps({"agent": "Grok Build", "model": "grok-4", "notes": [valid_note()]}), encoding="utf-8")
    import_reply(report_path, reply_path, markdown_path, json_path, include_all=False)

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["agent"] == "Grok Build"
    assert saved["model"] == "grok-4"
    note = saved["notes"][0]
    assert note["source"] == "llm"
    assert note["predicted_rul"] == 18.0
    assert note["adjusted_rul"] == 4.84
    assert note["action"] == "remove now"
    assert "LLM" in markdown_path.read_text(encoding="utf-8")


def test_api_mode_uses_a_mock_client_and_does_not_call_the_network(tmp_path, capsys):
    report_path = tmp_path / "advisor_report.json"
    markdown_path = tmp_path / "advisor_explanations.md"
    json_path = tmp_path / "advisor_explanations.json"
    report_path.write_text(json.dumps(report()), encoding="utf-8")

    class FakeClient:
        def __init__(self):
            self.calls = []
            self.models = self

        def generate_content(self, *, model, contents, config):
            self.calls.append({"model": model, "contents": contents, "config": config})
            return type("Response", (), {"text": json.dumps({"notes": [valid_note()]})})()

    client = FakeClient()
    run_api(
        report_path,
        markdown_path,
        json_path,
        model="gemini-4-neon",
        client=client,
        include_all=False,
    )

    assert "Sending 1 engine to gemini-4-neon." in capsys.readouterr().out
    assert client.calls[0]["model"] == "gemini-4-neon"
    assert client.calls[0]["config"].response_mime_type == "application/json"
    assert "LOW" in str(client.calls[0]["config"].thinking_config.thinking_level)
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"
    assert saved["model"] == "gemini-4-neon"
