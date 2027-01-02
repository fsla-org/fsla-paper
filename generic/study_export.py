"""Replay the systems training and MQAR selections on CPU using the benchmark readers."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path


def training_key(pair):
    if pair["sweep"] == "length":
        axis = f"length-g{pair['terms']}-t{pair['tokens']}"
    elif pair["sweep"] == "state":
        routing = pair["candidate"].split("layer-")[1].split("-")[0]
        axis = f"state-{routing}-n{pair['slots']}"
    else:
        raise ValueError("unknown training sweep")
    return pair["phase"] + "-" + axis


PEAK = "application_peak_allocated_bytes"


def measured(row, name, src, field, *, unit=1):
    if not src or src["status"] == "missing":
        return
    if src["status"] == "invalid":
        raise ValueError(f"invalid {name} source: {src.get('reason')}")
    if src["status"] == "ok" and field == PEAK and src.get("memory_accounting") != "ok":
        row.setdefault("unavailable", {})[name] = "memory accounting " + src.get("memory_accounting", "missing")
    elif src["status"] == "ok":
        value = src[field]
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {name}")
        row["values"][name] = value / unit
        if src.get("sampling_limited"):
            row.setdefault("limited", []).append(name)
    else:
        row.setdefault("unavailable", {})[name] = src.get("reason") or src["status"]
    row["runs"].append(src["run"])


def training_rows(report):
    """Only the benchmark may declare a comparison eligible. Preserve independent observations."""
    if report["schema"] != "training-table/v1" or "members" not in report:
        raise ValueError("expected systems training report")
    for pair in report["comparisons"]:
        row = {"values": {"tokens": pair["tokens"], "slots": pair["slots"]}, "runs": []}
        for side in ("candidate", "reference"):
            member = report["members"][pair[side]]
            check = member["validation"]
            if check["status"] == "invalid":
                raise ValueError(check["reason"])
            for source, suffix, field, scale in (("timing", "ms", "gpu_ms", 1), ("memory", "mib", PEAK, 2**20)):
                src = member.get(source)
                name = side + "_" + suffix
                if src and src["status"] == "ok" and check["status"] != "passed":
                    if check["status"] == "failed":
                        row.setdefault("unavailable", {})[name] = check["reason"]
                        row["runs"].append(check["run"])
                    continue
                measured(row, name, src, field, unit=scale)
            if check["status"] == "passed":
                row.setdefault("validation", {})[side] = check["run"]
            if member.get("reason"):
                row.setdefault("reasons", {})[side] = member["reason"]
        if pair["speedup"] is not None:
            values = row["values"]
            if pair["reason"] or pair["speedup"] != values["reference_ms"] / values["candidate_ms"]:
                raise ValueError("inconsistent training comparison")
            values["speedup"] = pair["speedup"]
            if pair["uncertain"]:
                row["uncertain"] = ["speedup"]
            if row.get("limited"):
                row["limited"].append("speedup")
        elif (any(k.endswith("_ms") for k in row.get("unavailable", {}))
              or all(s + "_ms" in row["values"] for s in ("candidate", "reference"))):
            row.setdefault("unavailable", {})["speedup"] = pair["reason"] or "ineligible comparison"
        row["members"] = [pair["candidate"], pair["reference"]]
        yield training_key(pair), row


def recall_row(group, split, config):
    """Keep held-out counts, never the validation scores used to select the rate."""
    values = {"tokens": split["length"], "pairs": split["pairs"]}
    row = {"values": values, "runs": []}
    if config["status"] != "ok":
        return row
    seeds = {str(entry["seed"]): entry["result"] for entry in group["seeds"]}
    if len(seeds) != len(group["seeds"]) or seeds.keys() != config["winners"].keys():
        raise ValueError("different test seeds")
    for seed, result in seeds.items():
        if result["status"] != "ok":
            row.setdefault("reasons", {})[seed] = result.get("reason") or result["status"]
            continue
        winner = config["winners"][seed]
        if result["stage"] != "evaluate" or result["checkpoint"] != winner or result["split"] != split:
            raise ValueError("wrong held-out observation")
        row["runs"].append(result["attempt"])
        row.setdefault("seeds", {})[seed] = {
            "run": result["attempt"], "checkpoint": winner["attempt"], "counts": result["counts"],
            "steps": winner["step"], "epochs": len(winner["epochs"]),
        }
    if any(r["status"] != "ok" for r in seeds.values()):
        return row
    values["rate"] = config["rate"]
    for side in ("all", "same", "cross"):
        counts = [r["counts"][side] for r in seeds.values()]
        for field in ("correct", "total"):
            values[side + "_" + field] = sum(c[field] for c in counts)
        score = group["scores"][side]
        if any(c["total"] == 0 for c in counts):
            if score is not None:
                raise ValueError("accuracy supplied for an empty query slice")
            for suffix in ("pct", "sd_pp"):
                row.setdefault("unavailable", {})[side + "_" + suffix] = "empty query slice"
        else:
            values[side + "_pct"] = 100 * score["mean"]
            values[side + "_sd_pp"] = 100 * score["population_sd"]
    return row


def slot_counts(row, route):
    """Bench validates each head and pools means. Preserve its per-head percentiles."""
    pooled = route.get("product_support")
    if not pooled:
        raise ValueError("missing slot observations")
    row["products"] = route["support"]["products"]
    row["product_support"] = pooled
    row["values"]["write_slots"] = pooled["write"]["mean"]
    reads = pooled["read"].values()
    row["values"]["read_slots"] = (math.fsum(x["mean"] * x["samples"] for x in reads)
                                  / sum(x["samples"] for x in reads))


def learned_row(cost):
    """Report slot counts separately from the fraction of nonzero factor entries."""
    row = {"values": {}, "runs": []}
    route = cost["routing"]
    if route["status"] != "ok" or route["validation"]["status"] != "passed":
        row["reason"] = route.get("reason") or "no validated routing observation"
        return row
    row["runs"].append(route["attempt"])
    workload = route["workload"]
    row["checkpoint"] = route["checkpoint"]["attempt"]
    row["input_digest"] = workload["input_digest"]
    if route["support"] is not None:
        slot_counts(row, route)
        mixer = workload["mixer"]
        widths = mixer["routing"]["widths"]
        for mode in ("structural_fp64", "encoded"):
            for side in ("read", "write"):
                entries = [x for x in route["support"][mode] if x["side"] == side]
                samples = {}
                active = total = 0
                for entry in entries:
                    i = entry["level"]
                    size = entry["samples"] * widths[i]
                    if not 0 <= entry["active"] <= size or size <= 0:
                        raise ValueError("invalid factor support")
                    active += entry["active"]
                    total += size
                    index = (entry["writer"], entry["term"], i)
                    samples[index] = samples.get(index, 0) + entry["samples"]
                batch, length, _ = workload["shape"]
                terms = range(len(mixer["routing"]["read"])) if side == "read" else [None]
                if samples != {(w, t, i): batch * length for w in range(mixer["heads"])
                               for t in terms for i in range(len(widths))}:
                    raise ValueError("incomplete factor support")
                row["values"][mode + "_" + side + "_pct"] = 100 * active / total
    measured(row, "ms", cost["timing"], "gpu_ms")
    measured(row, "mib", cost["memory"], PEAK, unit=2**20)
    return row


def observations(repo, revision, pins, allowed):
    from fsla_bench.train import cost, evidence

    with tempfile.TemporaryDirectory() as tmp:
        record, output = Path(tmp) / "record.json", Path(tmp) / "output.json"
        for name, pin in pins.items():
            run = pin["run"]
            if (name not in allowed or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9.-]+", run)
                    or set(pin) - {"run", "error"}):
                raise ValueError(f"unknown observation or malformed pin: {name}")
            base = f"{revision}:records/fsla_bench/train/{name}/{run}"
            def read(suffix):
                return subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo),
                                                "cat-file", "blob", base + suffix])
            record.write_bytes(read(".json"))
            if not pin.get("error"):
                output.write_bytes(read("/output.json"))
            loader = cost.session if name.startswith(("learned_session.", "learned_memory.")) else evidence.read_record
            yield name, loader(name, run, record, None if pin.get("error") else output)


def export(raw, repo):
    from fsla_bench.measure.forward import unique_fields
    from fsla_bench.report import training
    from fsla_bench.train import evidence, studies

    spec = json.loads(raw, object_pairs_hook=unique_fields)
    rev, train, mqar = spec["results_commit"], spec["training"], spec["mqar"]
    if (set(spec) != {"schema", "results_commit", "training", "mqar"} or spec["schema"] != "paper-studies/v1"
            or set(train) != {"members", "bench", "candidate"} or set(mqar) != {"schema", "records"}
            or mqar["schema"] != "training-pins/v1"):
        raise ValueError("unknown study selection")
    pins = mqar["records"]
    if (pins or train["members"]) and (not repo or not re.fullmatch("[0-9a-f]{40}", rev or "")):
        raise ValueError("measurements require --results and a pinned results commit")
    rows = {}
    def add(key, row):
        if key in rows:
            raise ValueError(f"duplicate study row {key}")
        rows[key] = row

    if train["members"]:
        selection = dict(train, results_commit=rev, schema="training-selection/v1")
        report = training.export(json.dumps(selection), repo)
        for label, row in training_rows(report):
            add(label, row)
    else:
        for pair in training.manifest()["comparisons"]:
            add(training_key(pair), {"values": {k: pair[k] for k in ("tokens", "slots")}, "runs": []})

    graph = studies.graph()["studies"]
    allowed = set()
    for name in ("reference", "capacity"):
        study = graph[name]
        for slot in study["roster"].values():
            allowed.add("fit." + slot["run"])
            allowed.update("validate." + slot["run"] + "." + case for case in study["validation"])
        for prefix in ("evaluate", "routing", "learned_session", "learned_memory"):
            allowed.update(f"{prefix}.{name}.{case}" for case in study["cases"])
    records = dict(observations(repo, rev, pins, allowed))
    for name in ("reference", "capacity"):
        study = {k: v for k, v in graph[name].items() if k != "cases"}
        selection = evidence.select(study, records)
        report = evidence.report(study, selection, records, name)
        for group in report["groups"]:
            label = f"{name}-{group['config']}-{group['case']}"
            config = selection["configs"][group["config"]]
            add(label, recall_row(group, study["tests"][group["case"]], config))
            for entry in group["seeds"]:
                row = learned_row(entry["cost"]) if "cost" in entry else {"values": {}, "runs": []}
                add(f"learned-{label}-s{entry['seed']}", row)
    return {"schema": "paper-study-table/v1", "selection_sha256": hashlib.sha256(raw).hexdigest(), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = export(args.selection.read_bytes(), args.results)
    args.out.write_text(json.dumps(table, sort_keys=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
