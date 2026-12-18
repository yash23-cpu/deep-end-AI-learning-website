import json
import re


def extract_json(text):
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}


def validate_args(args, schema):
    errors = []
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            errors.append("missing required argument: " + name)
    for name, value in args.items():
        if name not in props:
            errors.append("unexpected argument: " + name)
            continue
        spec = props[name]
        t = spec.get("type")
        ok = isinstance(value, TYPES[t]) if t else True
        if t in ("number", "integer") and isinstance(value, bool):
            ok = False
        if not ok:
            errors.append(name + " should be " + t)
        elif "enum" in spec and value not in spec["enum"]:
            errors.append(name + " must be one of " + str(spec["enum"]))
    return errors


def safe_eval(expr):
    toks = re.findall(r"\d+\.?\d*|\.\d+|[-+*/^()]|\S", expr)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def atom():
        t = peek()
        if t is None:
            raise ValueError("unexpected end")
        if t == "(":
            take()
            v = add()
            if peek() != ")":
                raise ValueError("missing )")
            take()
            return v
        if t == "-":
            take()
            return -power()
        if re.fullmatch(r"\d+\.?\d*|\.\d+", t):
            take()
            return float(t)
        raise ValueError("bad token " + t)

    def power():
        b = atom()
        if peek() == "^":
            take()
            return b ** power()
        return b

    def mul():
        v = power()
        while peek() in ("*", "/"):
            if take() == "*":
                v *= power()
            else:
                d = power()
                if d == 0:
                    raise ValueError("division by zero")
                v /= d
        return v

    def add():
        v = mul()
        while peek() in ("+", "-"):
            v = v + mul() if take() == "+" else v - mul()
        return v

    v = add()
    if peek() is not None:
        raise ValueError("trailing input")
    return v


def run_agent(policy, tools, task, max_steps=8):
    history = [{"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        msg = policy(history)
        history.append({"role": "assistant", "content": msg})
        call = extract_json(msg)
        if call is None:
            history.append({"role": "tool", "content": "Error: reply with a JSON object"})
            continue
        if "final" in call:
            return {"answer": call["final"], "steps": step, "history": history}
        name = call.get("tool")
        if name not in tools:
            history.append({"role": "tool", "content": "Error: unknown tool " + str(name)})
            continue
        fn, schema = tools[name]
        errs = validate_args(call.get("args", {}), schema)
        if errs:
            history.append({"role": "tool", "content": "Error: " + "; ".join(errs)})
            continue
        try:
            out = fn(**call.get("args", {}))
            history.append({"role": "tool", "content": str(out)})
        except Exception as e:
            history.append({"role": "tool", "content": "Error: " + str(e)})
    return {"answer": None, "steps": max_steps, "history": history}
