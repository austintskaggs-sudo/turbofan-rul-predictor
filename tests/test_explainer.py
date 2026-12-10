import json
import logging

import pytest

from turbofan.explainer import (
    export_prompt,
    import_reply,
    resolve_note,
    run_api,
    run_template,
    strip_fences,
    template_note,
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
SCHEDULED = {
    "engine_id": 5,
    "predicted_rul": 40.0,
    "true_rul": 30.0,
    "error": 10.0,
    "adjusted_rul": 26.84,
    "action": "schedule removal",
    "drivers": [
        {"sensor": "sensor_2", "drift_std": 2.0},
        {"sensor": "sensor_3", "drift_std": 1.0},
        {"sensor": "sensor_8", "drift_std": -1.2},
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
        "Engine {engine_id} is marked {action}. "
        "Predicted remaining life is {predicted_rul} cycles and adjusted remaining life "
        "is {adjusted_rul} cycles after a safety margin of {margin} cycles. "
        "The largest drifts are {driver_1} at {driver_1_drift}, {driver_2} at "
        "{driver_2_drift}, and {driver_3} at {driver_3_drift} standard deviations."
    )


def valid_note(engine=ENGINE):
    return {
        "engine_id": engine["engine_id"],
        "action": engine["action"],
        "predicted_rul": engine["predicted_rul"],
        "adjusted_rul": engine["adjusted_rul"],
        "drivers": engine["drivers"],
        "explanation": valid_explanation(),
    }


def report(engines=None):
    return {
        "validation_rmse": MARGIN,
        "engines": engines if engines is not None else [ENGINE, MONITOR],
    }


def paths(tmp_path):
    return {
        "report": tmp_path / "advisor_report.json",
        "prompt": tmp_path / "llm_prompt.md",
        "reply": tmp_path / "llm_reply.json",
        "markdown": tmp_path / "advisor_explanations.md",
        "json": tmp_path / "advisor_explanations.json",
    }


def write_report(path, engines=None):
    path.write_text(json.dumps(report(engines)), encoding="utf-8")


def test_validator_rejects_a_digit(caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["explanation"] = "Engine {engine_id} is marked {action}. The life is 18 cycles."

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert "digit" in caplog.text


@pytest.mark.parametrize("written", ["sensor 20", "Sensor_20", "SENSOR20"])
def test_validator_rejects_sensor_name_variants(written, caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["explanation"] = f"Engine {{engine_id}} is marked {{action}}. Look at {written} next."

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert written in caplog.text


def test_validator_rejects_an_unknown_placeholder(caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["explanation"] = "Engine {engine_id} is marked {action}. See {not_a_field}."

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert "not_a_field" in caplog.text


def test_validator_rejects_more_than_three_sentences(caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["explanation"] = "One sentence. Two sentences. Three sentences. Four sentences."

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert "3 sentences" in caplog.text


def test_validator_rejects_a_wrong_action(caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["action"] = "monitor"

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert result["action"] == "remove now"
    assert "monitor" in caplog.text


def test_template_mode_covers_actionable_engines_only(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])

    run_template(files["report"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    markdown = files["markdown"].read_text(encoding="utf-8")
    assert [note["engine_id"] for note in saved["notes"]] == [4]
    note = saved["notes"][0]
    assert note["source"] == "template"
    assert note["action"] == "remove now"
    assert note["predicted_rul"] == 18.0
    assert note["adjusted_rul"] == 4.84
    assert "example values" in note["explanation"]
    assert "template" in note["explanation"]
    assert "sensor_11" in note["explanation"]
    assert "18.0" in note["explanation"]
    assert "Engine 9" not in markdown
    assert "monitor" in saved["fleet_summary"]


def test_export_and_import_round_trip(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])

    export_prompt(files["report"], files["prompt"], include_all=False)
    prompt = files["prompt"].read_text(encoding="utf-8")
    assert "results/llm_reply.json" in prompt
    assert "{predicted_rul}" in prompt
    assert "{driver_1}" in prompt
    assert "18.0" in prompt
    assert "4.8" in prompt
    assert "true_rul" not in prompt
    assert '"error"' not in prompt

    files["reply"].write_text(
        json.dumps({"agent": "Grok Build", "model": "grok-4", "notes": [valid_note()]}),
        encoding="utf-8",
    )
    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["agent"] == "Grok Build"
    assert saved["model"] == "grok-4"
    note = saved["notes"][0]
    assert note["source"] == "llm"
    assert note["predicted_rul"] == 18.0
    assert note["adjusted_rul"] == 4.84
    assert note["action"] == "remove now"
    assert "sensor_11" in note["explanation"]
    assert "example values" in note["explanation"]
    assert "LLM" in files["markdown"].read_text(encoding="utf-8")


def test_import_accepts_a_fenced_reply(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    body = json.dumps({"agent": "Claude Code", "model": "claude", "notes": [valid_note()]})
    files["reply"].write_text(f"```json\n{body}\n```\n", encoding="utf-8")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"
    assert saved["agent"] == "Claude Code"


def test_one_malformed_note_falls_back_and_the_other_is_kept(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    files = paths(tmp_path)
    write_report(files["report"], [ENGINE, SCHEDULED])
    broken = {"engine_id": 5, "action": "schedule removal"}
    files["reply"].write_text(
        json.dumps({"notes": [valid_note(), broken]}),
        encoding="utf-8",
    )

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    by_id = {note["engine_id"]: note for note in saved["notes"]}
    assert by_id[4]["source"] == "llm"
    assert by_id[5]["source"] == "template"
    assert "engine 5" in caplog.text


def test_unparseable_file_uses_templates_and_still_writes_output(tmp_path, capsys):
    files = paths(tmp_path)
    write_report(files["report"])
    files["reply"].write_text("this is not json", encoding="utf-8")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    assert "Could not parse the reply" in capsys.readouterr().out
    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "template"
    assert files["markdown"].exists()


def test_extra_engine_is_logged_and_ignored(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    files = paths(tmp_path)
    write_report(files["report"])
    extra = valid_note()
    extra["engine_id"] = 99
    files["reply"].write_text(
        json.dumps({"notes": [valid_note(), extra]}),
        encoding="utf-8",
    )

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert [note["engine_id"] for note in saved["notes"]] == [4]
    assert saved["notes"][0]["source"] == "llm"
    assert "Extra engine 99" in caplog.text


def test_api_mode_uses_a_mock_client_and_does_not_call_the_network(tmp_path, capsys):
    files = paths(tmp_path)
    write_report(files["report"])

    class FakeClient:
        def __init__(self):
            self.calls = []
            self.models = self

        def generate_content(self, *, model, contents, config):
            self.calls.append({"model": model, "contents": contents, "config": config})
            return type("Response", (), {"text": json.dumps({"notes": [valid_note()]})})()

    client = FakeClient()
    run_api(
        files["report"],
        files["markdown"],
        files["json"],
        model="gemini-4-neon",
        client=client,
        include_all=False,
    )

    output = capsys.readouterr().out
    assert "Sending 1 engine to gemini-4-neon." in output
    assert "results/llm_reply.json" not in client.calls[0]["contents"]
    assert client.calls[0]["config"].response_mime_type == "application/json"
    assert "LOW" in str(client.calls[0]["config"].thinking_config.thinking_level)
    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"
    assert saved["model"] == "gemini-4-neon"


def test_empty_api_response_uses_templates(tmp_path, capsys):
    files = paths(tmp_path)
    write_report(files["report"])

    class FakeClient:
        def __init__(self):
            self.models = self

        def generate_content(self, *, model, contents, config):
            return type("Response", (), {"text": ""})()

    run_api(
        files["report"],
        files["markdown"],
        files["json"],
        client=FakeClient(),
        include_all=False,
    )

    assert "empty" in capsys.readouterr().out.lower()
    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "template"
    assert files["markdown"].exists()


def test_validator_rejects_an_empty_explanation(caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["explanation"] = "   "

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert "explanation is empty" in caplog.text


@pytest.mark.parametrize(
    "written",
    ["sensor {engine_id}", "Sensor {predicted_rul}", "SENSOR_{margin}"],
)
def test_validator_rejects_the_word_sensor_outside_placeholders(written, caplog):
    caplog.set_level(logging.WARNING)
    note = valid_note()
    note["explanation"] = f"Engine {{engine_id}} is marked {{action}}. Look at {written}."

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "template"
    assert "sensor" in caplog.text.lower()


def test_import_reads_a_bom_file(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    payload = json.dumps({"notes": [valid_note()]}).encode("utf-8")
    files["reply"].write_bytes(b"\xef\xbb\xbf" + payload)

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"


def test_import_uses_templates_for_a_binary_file(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    files["reply"].write_bytes(b"\xff\xfe\x00\x80")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "template"
    assert files["markdown"].exists()


def test_import_uses_templates_when_the_reply_file_is_missing(tmp_path, capsys):
    files = paths(tmp_path)
    write_report(files["report"])

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    assert "Could not read" in capsys.readouterr().out
    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "template"
    assert files["markdown"].exists()


def test_strip_fences_finds_a_block_with_text_around_it():
    body = '{"notes": []}'
    assert strip_fences(f"See this reply:\n```json\n{body}\n```") == body
    assert strip_fences(f"```json\n{body}\n```\nThanks") == body


def test_strip_fences_accepts_a_space_after_the_backticks():
    body = '{"notes": []}'
    assert strip_fences(f"``` json\n{body}\n```") == body


def test_strip_fences_accepts_a_one_line_fence():
    body = '{"notes": []}'
    assert strip_fences(f"```json {body}```") == body
    assert json.loads(strip_fences(f"```json {body}```")) == {"notes": []}


def test_template_uses_only_drivers_that_exist():
    engine = {
        "engine_id": 4,
        "predicted_rul": 18.0,
        "adjusted_rul": 4.84,
        "action": "remove now",
        "drivers": [{"sensor": "sensor_11", "drift_std": 1.5}],
    }

    note = template_note(engine, MARGIN)

    assert "none" not in note["explanation"]
    assert "0.0" not in note["explanation"]
    assert "sensor_11" in note["explanation"]
    assert "1.5" in note["explanation"]


def test_validator_rejects_a_placeholder_for_a_missing_driver(caplog):
    caplog.set_level(logging.WARNING)
    engine = {
        "engine_id": 4,
        "predicted_rul": 18.0,
        "adjusted_rul": 4.84,
        "action": "remove now",
        "drivers": [{"sensor": "sensor_11", "drift_std": 1.5}],
    }
    note = {
        "engine_id": 4,
        "action": "remove now",
        "explanation": "Engine {engine_id} is marked {action}. The drift is {driver_2_drift}.",
    }

    result = resolve_note(engine, note, MARGIN)

    assert result["source"] == "template"
    assert "does not have" in caplog.text


def _reply_text(notes):
    return json.dumps({"agent": "Grok Build", "model": "grok-4", "notes": notes})


def test_import_keeps_json_that_is_followed_by_a_text_fence(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    files["reply"].write_text(_reply_text([valid_note()]) + "\n```text\nextra words\n```\n", encoding="utf-8")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"
    assert saved["agent"] == "Grok Build"


def test_import_skips_a_text_fence_before_the_json_fence(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    fenced = "```text\nnot json\n```\n```json\n" + _reply_text([valid_note()]) + "\n```\n"
    files["reply"].write_text(fenced, encoding="utf-8")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"


def test_import_keeps_unfenced_json_when_the_explanation_contains_backticks(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    note = valid_note()
    note["explanation"] = (
        "Engine {engine_id} is marked {action} ```now```. "
        "Predicted remaining life is {predicted_rul} cycles and adjusted remaining life "
        "is {adjusted_rul} cycles after a safety margin of {margin} cycles. "
        "The largest drifts are {driver_1} at {driver_1_drift}, {driver_2} at "
        "{driver_2_drift}, and {driver_3} at {driver_3_drift} standard deviations."
    )
    files["reply"].write_text(_reply_text([note]), encoding="utf-8")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"
    assert "```now```" in saved["notes"][0]["explanation"]


def test_import_uses_the_json_fence_that_has_notes_and_skips_an_empty_one(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    fenced = (
        "```json\n"
        + _reply_text([valid_note()])
        + "\n```\n```json\n"
        + json.dumps({"notes": []})
        + "\n```\n"
    )
    files["reply"].write_text(fenced, encoding="utf-8")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"
    assert saved["agent"] == "Grok Build"


def test_import_keeps_json_when_trailing_text_contains_a_placeholder(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    files["reply"].write_text(_reply_text([valid_note()]) + "\nSee {engine_id} later.\n", encoding="utf-8")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"
    assert saved["agent"] == "Grok Build"


def test_import_skips_a_brace_in_prose_before_the_json(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    files["reply"].write_text("Draft {not json}\n" + _reply_text([valid_note()]), encoding="utf-8")

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"


def test_import_keeps_json_when_a_later_fence_contains_placeholders(tmp_path):
    files = paths(tmp_path)
    write_report(files["report"])
    files["reply"].write_text(
        _reply_text([valid_note()]) + "\n```text\n{engine_id} and {driver_1}\n```\n",
        encoding="utf-8",
    )

    import_reply(files["report"], files["reply"], files["markdown"], files["json"], include_all=False)

    saved = json.loads(files["json"].read_text(encoding="utf-8"))
    assert saved["notes"][0]["source"] == "llm"
    assert saved["notes"][0]["action"] == "remove now"


def test_sentence_count_keeps_eg_and_ie_together():
    note = valid_note()
    note["explanation"] = "See e.g. the trend. See i.e. the result."

    result = resolve_note(ENGINE, note, MARGIN)

    assert result["source"] == "llm"
