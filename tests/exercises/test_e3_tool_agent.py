import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def noise(zone: str, speed_kmh: float, weighted: bool = True) -> float:
    """Cabin noise in dB(A) for a zone at a speed.

    Longer explanation that should not appear in the schema."""
    if zone not in ("front", "rear"):
        raise ValueError(f"bad zone {zone}")
    return 60.0 + speed_kmh / 10 - (2.0 if zone == "rear" else 0.0)


def test_schema():
    s = m.tool_schema(noise)
    assert s["name"] == "noise" and s["description"] == "Cabin noise in dB(A) for a zone at a speed."
    assert s["parameters"]["properties"] == {"zone": {"type": "string"}, "speed_kmh": {"type": "number"},
                                             "weighted": {"type": "boolean"}}
    assert s["parameters"]["required"] == ["zone", "speed_kmh"]


def test_registry_never_raises():
    reg = m.ToolRegistry()
    assert reg.register(noise) is noise
    assert reg.call("noise", {"zone": "rear", "speed_kmh": 120}) == 70.0
    assert reg.call("noise", {"zone": "roof", "speed_kmh": 1}).startswith("error:")
    assert reg.call("nope", {}) == "error: unknown tool nope"


class ScriptedModel:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, schemas):
        self.seen.append([dict(x) for x in messages])
        return self.replies.pop(0)


def test_agent_loop_runs_tools_and_recovers_from_errors():
    reg = m.ToolRegistry(); reg.register(noise)
    model = ScriptedModel([
        {"content": "", "tool_calls": [{"id": "1", "name": "noise", "arguments": {"zone": "roof", "speed_kmh": 100}}]},
        {"content": "", "tool_calls": [{"id": "2", "name": "noise", "arguments": {"zone": "front", "speed_kmh": 100}},
                                       {"id": "3", "name": "noise", "arguments": {"zone": "rear", "speed_kmh": 100}}]},
        {"content": "Rear is 2 dB quieter.", "tool_calls": []}])
    msgs = [{"role": "user", "content": "Compare front and rear at 100 km/h"}]
    assert m.run_agent(model, reg, msgs) == "Rear is 2 dB quieter."
    tool_msgs = [x for x in msgs if x["role"] == "tool"]
    assert [t["tool_call_id"] for t in tool_msgs] == ["1", "2", "3"]
    assert tool_msgs[0]["content"].startswith("error:") and tool_msgs[1]["content"] == "70.0"
    assert len(model.seen) == 3 and model.seen[1][-1]["role"] == "tool"


def test_step_limit():
    reg = m.ToolRegistry(); reg.register(noise)
    loop = {"content": "", "tool_calls": [{"id": "x", "name": "noise", "arguments": {"zone": "front", "speed_kmh": 1}}]}
    with pytest.raises(RuntimeError):
        m.run_agent(ScriptedModel([loop] * 10), reg, [], max_steps=3)
