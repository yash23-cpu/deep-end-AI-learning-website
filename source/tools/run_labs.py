# python3 tools/run_labs.py /tmp/courses.json [module_id ...]
import json, sys, io, contextlib, traceback, time, multiprocessing as mp
def run(code, tests):
    ns = {"__name__": "__main__", "__src__": code}
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, "<code>", "exec"), ns)
            exec(compile(tests, "<tests>", "exec"), ns)
        return True, ""
    except BaseException as e:
        return False, (type(e).__name__ + ": " + str(e))[:200]
def job(args):
    mid, lab = args
    t = time.time()
    ok, msg = run(lab["solution"], lab["tests"])
    sok, smsg = run(lab["starter"], lab["tests"])
    return mid, ok, msg, sok, time.time() - t
if __name__ == "__main__":
    cs = json.load(open(sys.argv[1])); only = set(sys.argv[2:])
    labs = [(m["id"], m["lab"]) for c in cs for m in c["modules"] if m.get("lab") and (not only or m["id"] in only)]
    bad = 0
    with mp.Pool(4) as p:
        for mid, ok, msg, sok, dt in p.imap(job, labs):
            flag = "PASS" if ok and not sok else "FAIL"
            if flag == "FAIL": bad += 1
            print(f"{flag} {mid:8s} sol={'ok' if ok else msg} starter_passes={sok} {dt:.1f}s")
    print(f"{len(labs)} labs, {bad} failing"); sys.exit(1 if bad else 0)
