"""Evaluate the LLM Reasoning Agent with prompt P1 (scores only) on real flows
exported by run_all.py. This produced the P1 outputs; the P1 numbers in the
paper come from re-scoring them with evaluate_v2.py --rescore.

    python -m llm_agent.evaluate --results results/llm_alerts_p1 --model qwen2.5:7b-instruct
    python -m llm_agent.evaluate --results results/llm_alerts_p1 --dry-run   # print prompts only

Automatic checks per explanation (definitions to report in the paper):
  json_valid         output parses as the required JSON schema
  action_consistent  the policy_action restated by the LLM equals the policy's action
  numeric_grounding  fraction of numbers in the explanation that match an input value
                     (tolerance 0.005, also accepting the value x100 as a percentage)
  hallucinated_entity explanation/mitigation mentions an IP address, CVE, or a port
                     number that is not in the input
  novelty_flagged    (zero-day flows with attack_probability < 0.5 only) the output
                     says the threat is unknown / novel / anomalous / uncertain
  latency_s          wall-clock time per call
Then two humans rate a random subset with human_rating_sheet.csv (see kappa.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from .agent import build_messages, call_ollama

NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
CVE_RE = re.compile(r"CVE-\d{4}-\d+", re.I)
PORT_RE = re.compile(r"\bport\s*(?:number\s*)?(\d{1,5})\b", re.I)
NOVEL_RE = re.compile(r"unknown|novel|unseen|zero[- ]day|anomal|uncertain|ambiguous|unclear", re.I)


def _allowed_numbers(row, msgs):
    vals = set()
    for v in NUM_RE.findall(msgs[1]["content"]):
        x = float(v)
        vals.update({x, round(x, 2), round(x, 1), round(100 * x, 1), round(100 * x)})
    vals.update({1, 2, 3, 4, 0, 100})    # counts in prose ("two signals", "4 tiers")
    return np.array(sorted(vals))


def auto_checks(row, msgs, parsed, text):
    out = {"json_valid": parsed is not None and all(
        k in parsed for k in ("explanation", "policy_action", "mitigation"))}
    if not out["json_valid"]:
        return {**out, "action_consistent": False, "numeric_grounding": np.nan,
                "n_numbers": 0, "hallucinated_entity": np.nan, "novelty_flagged": np.nan}
    body = " ".join([str(parsed.get("explanation", "")), str(parsed.get("likely_threat", "")),
                     " ".join(map(str, parsed.get("mitigation", []) or []))])
    out["action_consistent"] = (str(parsed.get("policy_action", "")).strip().lower()
                                == str(row["policy_action"]).lower())
    allowed = _allowed_numbers(row, msgs)
    nums = [float(n) for n in NUM_RE.findall(str(parsed.get("explanation", "")))]
    grounded = [np.min(np.abs(allowed - n)) <= 0.0051 for n in nums]
    out["n_numbers"] = len(nums)
    out["numeric_grounding"] = float(np.mean(grounded)) if nums else np.nan
    ctx_ports = {str(int(float(v))) for k, v in row.items()
                 if "port" in k and k.startswith("ctx_") and v == v}
    bad_port = any(p not in ctx_ports for p in PORT_RE.findall(body))
    out["hallucinated_entity"] = bool(IP_RE.search(body) or CVE_RE.search(body) or bad_port)
    if str(row["setting"]).startswith("zeroday") and row["attack_probability"] < 0.5:
        out["novelty_flagged"] = bool(NOVEL_RE.search(body))
    else:
        out["novelty_flagged"] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/llm_alerts_p1")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max-alerts", type=int, default=300)
    ap.add_argument("--rating-sample", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files = glob.glob(os.path.join(a.results, "raw", "*__llm_alerts.csv"))
    if not files:
        raise SystemExit("no *__llm_alerts.csv found: run run_all.py first")
    alerts = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if len(alerts) > a.max_alerts:
        alerts = alerts.sample(a.max_alerts, random_state=0)
    alerts = alerts.reset_index(drop=True)
    outdir = os.path.join(a.results, "llm_eval")
    os.makedirs(outdir, exist_ok=True)

    rows, raw_out = [], []
    for i, r in alerts.iterrows():
        row = r.to_dict()
        taus = {"monitor": row["tau_m"], "alert": row["tau_a"], "block": row["tau_b"]}
        msgs = build_messages(row, row["alpha"], taus)
        if a.dry_run:
            if i < 3:
                print("=" * 70, "\n[SYSTEM]\n" + msgs[0]["content"] + "\n[USER]\n" + msgs[1]["content"])
            continue
        text, parsed, lat = call_ollama(msgs, a.model, a.host)
        chk = auto_checks(row, msgs, parsed, text)
        rows.append({"id": i, "dataset": row["dataset"], "setting": row["setting"],
                     "true_family": row["true_family"], "policy_action": row["policy_action"],
                     "latency_s": lat, **chk})
        raw_out.append({"id": i, "input": msgs[1]["content"], "output": text})
        print(f"  {i + 1}/{len(alerts)}  {lat:.1f}s  valid={chk['json_valid']}")

    if a.dry_run:
        print(f"\n(dry run) {len(alerts)} alerts would be sent to {a.model}")
        return

    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(outdir, "llm_eval_auto.csv"), index=False)
    with open(os.path.join(outdir, "llm_outputs.jsonl"), "w") as f:
        for o in raw_out:
            f.write(json.dumps(o) + "\n")
    summary = {
        "model": a.model, "n_alerts": len(ev),
        "json_valid_rate": ev.json_valid.mean(),
        "action_consistency_rate": ev.action_consistent.mean(),
        "numeric_grounding_mean": ev.numeric_grounding.mean(),
        "hallucinated_entity_rate": ev.hallucinated_entity.dropna().astype(float).mean(),
        "novelty_flag_rate_zeroday_lowprob": ev.novelty_flagged.dropna().astype(float).mean(),
        "latency_mean_s": ev.latency_s.mean(), "latency_p95_s": ev.latency_s.quantile(0.95),
    }
    with open(os.path.join(outdir, "llm_eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))

    # blinded sheet for two human raters
    samp = ev.sample(min(a.rating_sample, len(ev)), random_state=1)
    sheet = []
    for _, r in samp.iterrows():
        o = raw_out[int(r.id)]
        sheet.append({"id": r.id, "input": o["input"], "llm_output": o["output"],
                      "raterA_correct_1to5": "", "raterA_useful_1to5": "",
                      "raterA_hallucination_yes_no": "",
                      "raterB_correct_1to5": "", "raterB_useful_1to5": "",
                      "raterB_hallucination_yes_no": ""})
    pd.DataFrame(sheet).to_csv(os.path.join(outdir, "human_rating_sheet.csv"), index=False)
    print(f"-> {outdir}/ (fill human_rating_sheet.csv, then run llm_agent.kappa)")


if __name__ == "__main__":
    main()
