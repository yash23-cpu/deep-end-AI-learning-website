assert extract_json('Thought: I need the weather.\n{"tool": "weather", "args": {"city": "Oslo"}} done') == {"tool": "weather", "args": {"city": "Oslo"}}
assert extract_json('Use {"a": "a } inside a string", "b": {"c": 1}} please') == {"a": "a } inside a string", "b": {"c": 1}}, "braces inside strings do not count"
assert extract_json('{not json} then {"ok": true}') == {"ok": True}, "skip a malformed object and keep looking"
assert extract_json("no object here") is None
schema = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "string", "enum": ["C", "F"]}}, "required": ["city"]}
assert validate_args({"city": "Oslo", "days": 3, "units": "C"}, schema) == []
e = validate_args({"days": "3", "units": "K", "zip": 1}, schema)
assert len(e) == 4 and any("city" in x for x in e) and any("days" in x for x in e) and any("units" in x for x in e) and any("zip" in x for x in e), e
assert validate_args({"city": "Oslo", "days": True}, schema) != [], "a boolean is not an integer"
assert validate_args({"city": "Oslo", "days": 2.5}, schema) != []
assert validate_args({"x": 1.5}, {"properties": {"x": {"type": "number"}}}) == []
assert safe_eval("2 + 3 * 4") == 14
assert safe_eval("(2 + 3) * 4") == 20
assert safe_eval("2 ^ 3 ^ 2") == 512, "exponentiation is right-associative"
assert safe_eval("-2 ^ 2") == -4, "unary minus binds looser than ^"
assert safe_eval("10 / 4 - .5") == 2.0
for bad in ["__import__('os')", "2 +", "(1 + 2", "1 / 0", "3 4", "abs(2)"]:
    try:
        safe_eval(bad)
        raise AssertionError("should reject " + bad)
    except ValueError:
        pass
calc = (lambda expression: safe_eval(expression), {"properties": {"expression": {"type": "string"}}, "required": ["expression"]})
script = iter([
    'I will compute. {"tool": "calculator", "args": {"expr": "17 * 23"}}',
    '{"tool": "calculator", "args": {"expression": "17 * 23"}}',
    '{"tool": "search", "args": {}}',
    'hmm',
    '{"final": "391"}',
])
seen = []
def policy(history):
    seen.append(history[-1]["content"])
    return next(script)
res = run_agent(policy, {"calculator": calc}, "What is 17 times 23?")
assert res["answer"] == "391" and res["steps"] == 5
obs = [h["content"] for h in res["history"] if h["role"] == "tool"]
assert obs[0].startswith("Error") and "expression" in obs[0], "invalid arguments are reported back, not executed"
assert obs[1] == "391.0" and obs[2].startswith("Error") and obs[3].startswith("Error"), obs
assert seen[0] == "What is 17 times 23?" and seen[2] == "391.0", "the policy sees each observation"
boom = (lambda expression: safe_eval(expression), {"properties": {"expression": {"type": "string"}}})
loop = run_agent(lambda h: '{"tool": "calculator", "args": {"expression": "1/0"}}', {"calculator": boom}, "x", max_steps=3)
assert loop["answer"] is None and loop["steps"] == 3, "tool exceptions become observations; the step budget ends the loop"
assert "division by zero" in loop["history"][2]["content"]
print("all good")
