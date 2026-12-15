"""Write numeric artifacts and examine correctness and trace evidence."""

import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path, data):
    serialized = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        staged = Path(handle.name)
        handle.write(serialized)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def save_case(directory, case, result):
    import numpy as np

    tokens = result["token_ids"]
    rows = np.asarray(result["logits"], dtype=np.float32)
    if rows.ndim != 2 or rows.shape[0] != len(tokens) or not np.isfinite(rows).all():
        raise ValueError(f"{case.id} produced invalid logits")
    filename = f"{case.id}.npy"
    if Path(filename).name != filename:
        raise ValueError(f"Invalid case ID: {case.id}")
    np.save(directory / filename, rows, allow_pickle=False)
    return {
        **case.identity(),
        "input_ids": result["input_ids"],
        "token_ids": tokens,
        "text": result["text"],
        "expected_contains_pass": (
            case.expected.lower() in result["text"].lower()
            if case.expected is not None
            else None
        ),
        "logits_file": filename,
    }


def _rows(directory, record):
    import numpy as np

    path = directory / record["logits_file"]
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"Invalid logits path: {path}")
    rows = np.load(path, allow_pickle=False, mmap_mode="r")
    if rows.ndim != 2 or rows.shape[0] != len(record["token_ids"]):
        raise ValueError(f"Unexpected logits shape in {path}")
    return rows


def compare_cases(current_dir, reference_dir):
    import numpy as np

    def read(directory):
        return json.loads((directory / "capture.json").read_text(encoding="utf-8"))

    current = read(current_dir)
    reference = read(reference_dir)
    if current["mode"] != "capture" or reference["mode"] != "reference":
        raise ValueError(
            "Compare expects an InfiniLM capture and a Transformers reference"
        )
    for key in ("model_identity", "assets_sha256"):
        if current[key] != reference[key]:
            raise ValueError(f"Capture and reference differ in {key}")
    ref_cases = {case["id"]: case for case in reference["cases"]}
    if {case["id"] for case in current["cases"]} != ref_cases.keys():
        raise ValueError("Capture and reference contain different case IDs")

    results = []
    for case in current["cases"]:
        ref = ref_cases[case["id"]]
        for key in ("modality", "prompt", "asset_sha256", "max_tokens"):
            if case[key] != ref[key]:
                raise ValueError(f"{case['id']} differs in {key}")
        same_prompt = case["input_ids"] == ref["input_ids"]
        native_rows, reference_rows = (
            _rows(current_dir, case),
            _rows(reference_dir, ref),
        )
        if native_rows.shape[1] != reference_rows.shape[1]:
            raise ValueError(f"Vocabulary dimensions differ for {case['id']}")

        tokens, ref_tokens = case["token_ids"], ref["token_ids"]
        comparisons = []
        prefix = 0
        same_history = same_prompt
        for index, (native, expected) in enumerate(zip_longest(tokens, ref_tokens)):
            row = {
                "position": index,
                "infinilm_token": native,
                "hf_token": expected,
                "match": native == expected,
                "same_history": same_history,
            }
            if same_history and native is not None and expected is not None:
                observed, target = native_rows[index], reference_rows[index]
                difference = observed.astype(np.float64) - target
                row["logits"] = {
                    "rmse": float(np.sqrt(np.mean(difference**2))),
                    "mae": float(np.mean(np.abs(difference))),
                    "max_abs": float(np.max(np.abs(difference))),
                    "hf_token_logit_delta": float(difference[expected]),
                    "argmax_match": bool(np.argmax(observed) == np.argmax(target)),
                }
            if index == prefix and row["match"]:
                prefix += 1
            same_history = same_history and row["match"]
            comparisons.append(row)
        results.append(
            {
                "id": case["id"],
                "modality": case["modality"],
                "max_tokens": case["max_tokens"],
                "prompt_ids_match": same_prompt,
                "infinilm_prompt_tokens": len(case["input_ids"]),
                "hf_prompt_tokens": len(ref["input_ids"]),
                "sequence_match": tokens == ref_tokens,
                "matching_prefix_tokens": prefix,
                "first_output_mismatch": prefix if tokens != ref_tokens else None,
                "first_token_match": bool(
                    tokens and ref_tokens and tokens[0] == ref_tokens[0]
                ),
                "infinilm_text": case["text"],
                "hf_text": ref["text"],
                "expected_contains_pass": case["expected_contains_pass"],
                "positions_compared": sum("logits" in row for row in comparisons),
                "positions": comparisons,
            }
        )
    return {
        "infinilm_environment": current["environment"],
        "hf_environment": reference["environment"],
        "infinilm_experiment": current.get("experiment"),
        "hf_experiment": reference.get("experiment"),
        "cases": results,
        "prompt_id_matches": sum(row["prompt_ids_match"] for row in results),
        "first_token_matches": sum(
            row["prompt_ids_match"] and row["first_token_match"] for row in results
        ),
        "sequence_matches": sum(
            row["prompt_ids_match"] and row["sequence_match"] for row in results
        ),
    }


def audit_trace(log, expected_device, tp):
    """Summarize provider calls, native phase coverage and host transfers."""
    aliases = {"nvidia": "cuda"}
    expected = aliases.get(expected_device, expected_device)

    def canonical(device):
        name = str(device).lower().split(":")[0]
        return aliases.get(name, name)

    providers, operations, transfers, scope_counts, collectives = (
        Counter() for _ in range(5)
    )
    implementations = Counter()
    ranks = {}
    workloads = {}
    active_case = None
    invalid = 0
    with log.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            for tag in (
                "INFINI_OPS_TRACE_CALLS",
                "INFINILM_BENCH_TRACE",
                "INFINILM_BENCH_CASE",
            ):
                marker = f"[{tag}] "
                if marker not in line:
                    continue
                try:
                    record = json.loads(line.split(marker, 1)[1])
                    if not isinstance(record, dict):
                        raise ValueError("Expected a trace event object")
                    if tag == "INFINILM_BENCH_CASE":
                        active_case = record["id"]
                        if active_case is not None:
                            workloads[active_case] = {
                                "operator_calls": Counter(),
                                "phase_devices": {},
                            }
                    elif tag == "INFINI_OPS_TRACE_CALLS":
                        backend = canonical(record["device_type"])
                        providers[backend] += 1
                        name = str(record["operator_name"])
                        operations[name] += 1
                        if active_case is not None:
                            workloads[active_case]["operator_calls"][name] += 1
                        implementations[
                            (backend, name, str(record.get("implementation")))
                        ] += 1
                    elif record["event"] == "trace_error":
                        invalid += 1
                    else:
                        phase, event = record["phase"], record["event"]
                        if event in ("begin", "end"):
                            scope_counts[(phase, event)] += 1
                            if event == "begin":
                                ranks.setdefault(phase, set()).add(record["device"])
                                if active_case is not None:
                                    devices = workloads[active_case]["phase_devices"]
                                    devices.setdefault(phase, set()).add(
                                        record["device"]
                                    )
                        elif event in ("h2d", "d2h"):
                            transfers[(phase, event, record["device"])] += record[
                                "bytes"
                            ]
                        else:
                            collectives[event] += 1
                except (KeyError, TypeError, ValueError):
                    invalid += 1
    phases = ("load_weights", "post_load", "prefill", "decode")
    expected_ranks = {**dict.fromkeys(phases, tp), "sampling": 1}
    missing_phases = [
        phase
        for phase, count in expected_ranks.items()
        if len(ranks.get(phase, set())) != count
        or scope_counts[(phase, "begin")] != scope_counts[(phase, "end")]
    ]
    missing_workload_phases = {
        case_id: missing
        for case_id, row in workloads.items()
        if (
            missing := [
                phase
                for phase in ("prefill", "decode", "sampling")
                if len(row["phase_devices"].get(phase, set())) != expected_ranks[phase]
            ]
        )
    }
    host_reads = [
        {"phase": phase, "device": device, "bytes": count}
        for (phase, direction, device), count in sorted(transfers.items())
        if direction == "d2h"
        and canonical(device) != "cpu"
        and phase in ("post_load", "prefill", "decode")
        and count
    ]
    if set(providers) - {expected} or any(
        canonical(d) != expected
        for phase in expected_ranks
        for d in ranks.get(phase, ())
    ):
        status = "unexpected_device"
    elif (
        not providers
        or invalid
        or missing_phases
        or missing_workload_phases
        or (tp > 1 and not collectives)
    ):
        status = "incomplete"
    else:
        status = (
            "host_readback_review_required"
            if host_reads
            else "device_evidence_available"
        )
    return {
        "status": status,
        "provider_calls": dict(providers),
        "operator_calls": dict(operations),
        "operator_dispatches": [
            {
                "provider": backend,
                "operator": name,
                "implementation": impl,
                "count": count,
            }
            for (backend, name, impl), count in sorted(implementations.items())
        ],
        "collective_calls": dict(collectives),
        "phase_devices": {key: sorted(value) for key, value in ranks.items()},
        "workloads": {
            case_id: {
                "operator_calls": dict(row["operator_calls"]),
                "phase_devices": {
                    phase: sorted(devices)
                    for phase, devices in row["phase_devices"].items()
                },
            }
            for case_id, row in workloads.items()
        },
        "missing_phases": missing_phases,
        "missing_workload_phases": missing_workload_phases,
        "malformed_records": invalid,
        "critical_phase_d2h": host_reads,
        "transfers": [
            {"phase": phase, "direction": direction, "device": device, "bytes": count}
            for (phase, direction, device), count in sorted(transfers.items())
        ],
    }
