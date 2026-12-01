"""Check a speedrun record folder against its track's rules.

    python3 check_submission.py <record> ...                 # files and fair-play rules, no torch, a second
    python3 check_submission.py --count <record>             # + full count of 3 real steps on cpu vs the fast count
    python3 check_submission.py --artifact <file> <record>   # + 16 MB limit and the score of the model in the file

A record lives in speedrun/tracks/<track>/records/<date>_<name>/. The track folder has track.json with the metric,
the constraint, the budget and the fair-play rules. The plain check (run by tools/check.py on every pull request):
1. README.md, submission.json, train.py and train.log are there, and each file is under 50 KB.
2. submission.json has name, github, date, device, the track's metric, the track's constraint and any extra
   fields the track lists in track.json under "fields" (for example flops on a track whose constraint is
   environment steps).
3. The constraint value is a number within the budget, "version" matches the track's version, and the record
   was counted with the track's counter.
4. The artifact size is within the track's limit.
5. Fair play: train.py has none of the forbidden patterns (torch.compile, custom kernels, checks for the meta
   device or the counter, outside weights, network) and calls what it must (the fast count, the track's scorer,
   the artifact loader).
6. The last `result` line of train.log matches submission.json, was scored on the whole validation set, and
   comes from a full count (--record) that agrees with the fast count within the track's tolerance.
   On a track with "eval_budget" in track.json, the result also has eval_flops (every op of the model at
   evaluation, counted by eval.py) within that cap and was scored on the public rollouts (eval_seed "public").
7. On a track with "eval_items" in track.json: per_item.json holds that many per-item scores whose mean is the
   metric, and the record beats the record before it by more than 2 standard errors of the paired difference
   (common/stats.py); a smaller gain is "tie, not a record".
--count and --artifact run the model; a maintainer also reruns a new record before it goes on the board.
"""
import importlib.util
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats  # noqa: E402

FILES = ("README.md", "submission.json", "train.py", "train.log")
FIELDS = ("name", "github", "date", "device")
MAX_BYTES = 50_000


def load_rules(record):
    track = os.path.dirname(os.path.dirname(os.path.abspath(record)))
    path = os.path.join(track, "track.json")
    return (json.load(open(path)) if os.path.exists(path) else None), track


def last_result(log_path):
    result = None
    for line in open(log_path, encoding="utf-8", errors="replace"):
        if line.startswith("result "):
            try:
                result = json.loads(line[len("result "):])
            except json.JSONDecodeError:
                pass
    return result


def check(record):
    """Return a list of problems with one record folder (empty if it passes). No torch needed."""
    record = os.path.abspath(record)
    rules, track = load_rules(record)
    where = os.path.relpath(record, os.path.dirname(os.path.dirname(track)))
    if rules is None:
        return [f"{where}: no track.json in the track folder"]
    errs = []
    for f in FILES:
        if not os.path.exists(os.path.join(record, f)):
            errs.append(f"{where}: {f} is missing")
    for f in sorted(os.listdir(record)):
        n = os.path.getsize(os.path.join(record, f))
        if n > MAX_BYTES:
            errs.append(f"{where}/{f} is {n / 1000:.0f} KB (limit 50 KB; trim the log)")
    sub_path = os.path.join(record, "submission.json")
    sub = {}
    if os.path.exists(sub_path):
        try:
            sub = json.load(open(sub_path))
        except json.JSONDecodeError as e:
            return errs + [f"{where}: submission.json is not valid JSON ({e})"]
        for k in FIELDS + (rules["metric"], rules["constraint"]) + tuple(rules.get("fields", ())):
            if k not in sub:
                errs.append(f"{where}: submission.json has no '{k}'")
        used = sub.get(rules["constraint"])
        if used is not None and not isinstance(used, (int, float)):
            errs.append(f"{where}: {rules['constraint']} is not a number")
        elif isinstance(used, (int, float)) and used > rules["budget"]:
            errs.append(f"{where}: {rules['constraint']} {used:g} is over the budget {rules['budget']:g}")
        if "counter" in rules and sub.get("counter") != rules["counter"]:
            errs.append(f"{where}: submission.json counter is {sub.get('counter')!r}, the track counts with "
                        f"{rules['counter']!r}; rerun with the current common/flops.py")
        if "size_field" in rules:
            size = sub.get(rules["size_field"])
            if not isinstance(size, (int, float)):
                errs.append(f"{where}: submission.json has no '{rules['size_field']}' (run train.py --record)")
            elif size > rules["size_limit"]:
                errs.append(f"{where}: {rules['size_field']} {size:,} is over the limit {rules['size_limit']:,}")
        if sub.get("version") != rules.get("version"):
            errs.append(f"{where}: scored under track version {sub.get('version')}, the track is {rules.get('version')}")
        if "eval_items" in rules:
            errs += record_rule(record, where, rules, sub)

    fair = rules.get("fair_play", {})
    train_py = os.path.join(record, "train.py")
    if os.path.exists(train_py):
        code = open(train_py, encoding="utf-8").read()
        for pattern, why in fair.get("forbidden_in_train_py", {}).items():
            if re.search(pattern, code):
                errs.append(f"{where}/train.py matches '{pattern}': {why}")
        for pattern, why in fair.get("required_in_train_py", {}).items():
            if not re.search(pattern, code):
                errs.append(f"{where}/train.py does not call '{pattern}': {why}")

    log = os.path.join(record, "train.log")
    if fair and os.path.exists(log):
        res = last_result(log)
        if res is None:
            errs.append(f"{where}/train.log has no 'result {{...}}' line")
        else:
            for k in fair.get("log_must_match", []):
                if k in sub and res.get(k) != sub[k]:
                    errs.append(f"{where}: train.log says {k} {res.get(k)}, submission.json says {sub[k]}")
            if res.get("device") == "meta":
                errs.append(f"{where}: the run was on the meta device; train on a real device")
            if "val_docs" in fair and res.get("val_docs", fair["val_docs"]) != fair["val_docs"]:
                errs.append(f"{where}: scored on {res.get('val_docs')} validation documents, "
                            f"not all {fair['val_docs']}")
            if "full_count_tolerance" in fair:
                full = res.get("full_count")
                if full is None:
                    errs.append(f"{where}: train.log has no full count; run train.py --record")
                elif isinstance(res.get("flops"), (int, float)):
                    gap = full / res["flops"] - 1
                    if abs(gap) > fair["full_count_tolerance"] and res["flops"] != full:
                        errs.append(f"{where}: full count {full:.4g} differs from the scored {res['flops']:.4g} "
                                    f"by {gap:+.1%}; past {fair['full_count_tolerance']:.0%} the full count is the score")
                    if max(full, res["flops"]) > rules["budget"] * (1 + fair["full_count_tolerance"]):
                        errs.append(f"{where}: counted {max(full, res['flops']):.4g}, over the budget")
            if "eval_budget" in rules:
                ef = res.get("eval_flops")
                if ef is None:
                    if os.path.basename(record) not in fair.get("eval_flops_exempt", {}):
                        errs.append(f"{where}: train.log has no eval_flops; score with the current eval.py")
                elif not isinstance(ef, (int, float)) or ef > rules["eval_budget"]:
                    errs.append(f"{where}: evaluation used {ef} FLOPs, over the cap {rules['eval_budget']:g}")
                if res.get("eval_seed", "public") != "public":
                    errs.append(f"{where}: scored on the private seed; submit the run on the public rollouts")
    return errs


def import_train(record):
    spec = importlib.util.spec_from_file_location("record_train", os.path.join(record, "train.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def count_check(record, steps=3):
    """Full count of `steps` real training steps on cpu against the fast count on meta. A track whose train.py
    has make_inputs() (world-model-tiny) uses its inputs; lm-tiny uses random tokens."""
    import torch
    rules, _ = load_rules(record)
    if rules["constraint"] != "flops":
        print(f"{rules['constraint']} is the budget on this track, not FLOPs: no count check")
        return []
    tol = rules.get("fair_play", {}).get("full_count_tolerance", 0.01)
    mod = import_train(record)
    flops = mod.flops
    if hasattr(mod, "make_inputs"):
        fast, rep = flops.fast_count_inputs(mod.build, mod.train_step, mod.make_inputs)
        inputs = mod.make_inputs()
    else:
        fast, rep = flops.fast_count(mod.build, mod.train_step, (mod.BATCH, mod.SEQ_LEN))
        x = torch.randint(0, mod.VOCAB, (mod.BATCH, mod.SEQ_LEN + 1))
        inputs = (x[:, :-1], x[:, 1:], torch.float32)
    torch.manual_seed(0)
    model, opts = mod.build()
    meter = flops.Meter()
    for _ in range(steps):
        with meter.step():
            mod.train_step(model, opts, *inputs)
    real = meter.steps[-1]
    gap = real / fast - 1
    print(f"fast count {fast:.6g}, full count of step {steps} on cpu {real:.6g} ({gap:+.2%}); "
          f"non-standard ops {sorted(rep['nonstandard']) or 'none'}")
    return [] if abs(gap) <= tol else [f"full count differs from the fast count by {gap:+.2%} (tolerance "
                                       f"{tol:.0%}): the full count is the budget"]


def artifact_check(record, path):
    """Size of the artifact and the score of the model loaded from it."""
    import numpy as np
    import torch
    rules, track = load_rules(record)
    errs = []
    size = os.path.getsize(path)
    if size > rules.get("size_limit", float("inf")):
        errs.append(f"artifact {size:,} bytes, over the limit {rules['size_limit']:,}")
    spec = importlib.util.spec_from_file_location("track_eval", os.path.join(track, "eval.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    mod = import_train(record)
    model = mod.build()[0]
    model.load_state_dict(ev.load_artifact(path)["state"])
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).float().eval()
    docs = ev.val_docs()
    val = np.fromfile(os.path.join(ev.DATA, "val.bin"), dtype=np.uint16)
    got = ev.bpb(ev.total_nats(model, val, mod.SEQ_LEN, device), ev.val_bytes(docs))
    want = json.load(open(os.path.join(record, "submission.json")))[rules["metric"]]
    print(f"artifact {size:,} bytes, {rules['metric']} from the file {got:.4f}, submitted {want}")
    if abs(got - want) > 0.002:
        errs.append(f"score from the artifact {got:.4f} differs from the submitted {want}")
    return errs


def per_item(record):
    p = os.path.join(record, "per_item.json")
    return json.load(open(p)) if os.path.exists(p) else None


def record_rule(record, where, rules, sub):
    """Per-item scores must match the metric, and the record must beat the current record by > 2 paired SE."""
    v, d, metric = per_item(record), rules["decimals"], rules["metric"]
    if v is None or len(v) != rules["eval_items"]:
        return [f"{where}: per_item.json needs {rules['eval_items']} per-item scores"]
    if not isinstance(sub.get(metric), (int, float)) or abs(sum(v) / len(v) - sub[metric]) > 10 ** -d:
        return [f"{where}: the mean of per_item.json is not {metric} {sub.get(metric)}"]
    best = None  # walk the earlier records in date order; each accepted one becomes the current record
    for r in sorted(os.listdir(os.path.dirname(record))):
        path = os.path.join(os.path.dirname(record), r)
        if path == record:
            break
        w = per_item(path)
        if w is not None and len(w) == len(v):
            if best is None or stats.record_test(w, best, rules["lower_is_better"])[2]:
                best = w
    if best is None:
        return []
    gain, needs, ok = stats.record_test(v, best, rules["lower_is_better"])
    return [] if ok else [f"{where}: tie, not a record: gain {gain:.{d}f}, needs more than {needs:.{d}f}"]


def main():
    args = sys.argv[1:]
    count = "--count" in args
    artifact = None
    if "--artifact" in args:
        i = args.index("--artifact")
        artifact = args[i + 1]
        del args[i:i + 2]
    records = [a for a in args if a != "--count"]
    errs = []
    for d in records:
        errs += check(d)
        if count:
            errs += count_check(d)
        if artifact:
            errs += artifact_check(d, artifact)
    for e in errs:
        print("FAIL  " + e)
    print(f"{len(records)} record(s), {len(errs)} problem(s)")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
