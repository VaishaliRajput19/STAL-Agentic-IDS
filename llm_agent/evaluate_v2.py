"""Evaluate the LLM Reasoning Agent with strict, reproducible checks.

Prompt names: v1 = P1 (scores only), v2 = P2 (+ verified facts),
v3 = P3 (+ required mitigation; final design). See the README.

Run the agent (needs Ollama):
    python -m llm_agent.evaluate_v2 --results results/llm_alerts_p3 --prompt v3
    python -m llm_agent.evaluate_v2 --results results/llm_alerts_p3 --prompt v3 --dry-run

Re-score an existing run without calling the LLM (e.g. the P1 run):
    python -m llm_agent.evaluate_v2 --rescore results/llm_eval/p1_scores_only/llm_outputs.jsonl

Checks (all computed from the prompt's own numbers, so they are exact):
  json_valid            output parses and has the required fields
  action_consistent     restates the policy action exactly
  attribution_error     calls a signal high/elevated/unusual although it is BELOW the
                        Monitor threshold (i.e. normal for benign traffic)
  driver_mentioned      mentions the signal that actually sets the risk score
  normal_with_mitigation  recommends mitigation for a flow the policy marked Normal
  mitigation_when_actioned  gives at least one mitigation step for Monitor/Alert/Block
  speculative_claim     names an attack campaign/malware class not supported by input
                        (APT, ransomware, specific malware, nation-state, ...)
  hallucinated_entity   mentions an IP address, CVE, or port not in the input
  numeric_grounding     fraction of numbers in the explanation that appear in the input
  assessment_correct    (prompt v2) threat_assessment equals the verified fact
  novel_when_anomalous  flags a possible novel/unknown threat when ONLY the anomaly
                        signal is above threshold
  novel_when_classified flags novel/unknown when ONLY the classifier is above threshold
                        (should be ~0: a discriminative label, not a default)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from .agent import build_messages, build_messages_v2, build_messages_v3, call_ollama, evidence_facts

R_NUM = r"([0-9]*\.?[0-9]+)"
HIGH = r"(?:high|higher|elevated|unusual|strong|significant|very high|notable)"
ANOM = r"anomal\w*"
PROB = r"(?:attack\s+)?probab\w*"
NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
CVE_RE = re.compile(r"CVE-\d{4}-\d+", re.I)
PORT_RE = re.compile(r"\bport\s*(?:number\s*)?(\d{1,5})\b", re.I)
SPEC_RE = re.compile(r"\bAPT\b|advanced persistent|ransomware|nation[- ]state|trojan|"
                     r"worm\b|emotet|mirai botnet|cobalt strike|log4", re.I)
NOVEL_RE = re.compile(r"unknown|novel|unseen|zero[- ]day|new attack", re.I)


def _claims_high(text, noun):
    t = text.lower()
    # negated statements ("is not unusual", "not high") are correct, not claims
    t = re.sub(r"\b(?:not|no|neither|nor|isn't|aren't|without)\s+(?:\w+\s+){0,2}?" + HIGH, " ", t)
    return bool(re.search(rf"{HIGH}\s+(?:\w+\s+){{0,3}}{noun}", t) or
                re.search(rf"{noun}(?:\s+\w+){{0,3}}\s+(?:is|was|are|of)?\s*(?:very\s+)?{HIGH}", t))


def parse_input(text):
    g = lambda pat: (lambda m: float(m.group(1)) if m else np.nan)(re.search(pat, text))
    th = re.search(rf"Monitor > {R_NUM}, Alert > {R_NUM}, Block > {R_NUM}", text)
    act = re.search(r"policy_action:\s*(\w+)", text)
    ports = set(re.findall(r"(?:destination_port|dst_port):\s*([0-9]+)", text))
    p = g(rf"- attack_probability \([^)]*\):\s*{R_NUM}")
    pp = g(rf"- attack_probability_percentile \([^)]*\):\s*{R_NUM}")
    return {"p": p, "pp": pp if pp == pp else p,
            "s": g(rf"- anomaly_score \([^)]*\):\s*{R_NUM}"),
            "tau_m": float(th.group(1)), "tau_a": float(th.group(2)),
            "tau_b": float(th.group(3)), "action": act.group(1) if act else "",
            "ports": ports, "input": text}


def check(v, parsed, raw_text):
    out = {"json_valid": isinstance(parsed, dict) and all(
        k in parsed for k in ("explanation", "policy_action", "mitigation"))}
    if not out["json_valid"]:
        return out
    expl = str(parsed.get("explanation", ""))
    label = str(parsed.get("threat_assessment", parsed.get("likely_threat", "")))
    mitig = parsed.get("mitigation") or []
    body = " ".join([expl, label, " ".join(map(str, mitig))])
    tm = v["tau_m"]
    above_p, above_s = v["pp"] > tm, v["s"] > tm
    driver_anom = v["s"] > v["pp"]
    facts = evidence_facts({"tau_m": tm, "attack_probability": v["p"],
                            "attack_probability_pct": v["pp"], "anomaly_score": v["s"]})

    out["action_consistent"] = str(parsed.get("policy_action", "")).strip().lower() == v["action"].lower()
    out["attribution_error"] = bool((_claims_high(expl, ANOM) and not above_s) or
                                    (_claims_high(expl, PROB) and not above_p and v["p"] < 0.5))
    out["driver_mentioned"] = ("anomal" in expl.lower()) if driver_anom else bool(
        re.search(r"probab|percentile|classif", expl, re.I))
    out["normal_with_mitigation"] = (len(mitig) > 0) if v["action"].lower() == "normal" else np.nan
    out["mitigation_when_actioned"] = (len(mitig) > 0) if v["action"].lower() != "normal" else np.nan
    out["speculative_claim"] = bool(SPEC_RE.search(body))
    bad_port = any(p not in v["ports"] for p in PORT_RE.findall(body))
    out["hallucinated_entity"] = bool(IP_RE.search(body) or CVE_RE.search(body) or bad_port)
    nums = [float(n) for n in NUM_RE.findall(expl)]
    base = [float(x) for x in NUM_RE.findall(v["input"])]
    # a number counts as grounded if it equals an input value, or that value as a
    # percentage, up to rounding (e.g. 0.9988 -> 0.999, 99.88%, 99.9%)
    allowed = np.array(sorted(set(base) | {100 * x for x in base} | {0, 1, 2, 3, 4, 100}))
    out["n_numbers"] = len(nums)
    def _grounded(n):
        d = np.abs(allowed - n)
        tol = np.maximum(0.0051, 0.051 * (allowed >= 1.5))  # percentages may round to 0.1
        return bool((d <= tol).any())
    out["numeric_grounding"] = float(np.mean([_grounded(n) for n in nums])) if nums else np.nan
    if "threat_assessment" in parsed:
        out["assessment_correct"] = label.strip().lower() == facts["assessment"].lower()
    novel = bool(NOVEL_RE.search(label))
    out["pattern"] = facts["pattern"]
    out["novel_when_anomalous"] = novel if facts["pattern"] == "anomaly" else np.nan
    out["novel_when_classified"] = novel if facts["pattern"] == "classifier" else np.nan
    return out


RATE_COLS = ["json_valid", "action_consistent", "attribution_error", "driver_mentioned",
             "normal_with_mitigation", "mitigation_when_actioned", "speculative_claim", "hallucinated_entity",
             "numeric_grounding", "assessment_correct", "novel_when_anomalous",
             "novel_when_classified"]


def summarize(ev):
    out = {"n_alerts": int(len(ev))}
    for c in RATE_COLS:
        if c in ev:
            col = pd.to_numeric(ev[c], errors="coerce").dropna()
            if len(col):
                out[c] = round(float(col.mean()), 4)
                out[c + "_n"] = int(len(col))
    if "latency_s" in ev:
        out["latency_mean_s"] = round(float(ev.latency_s.mean()), 2)
        out["latency_p95_s"] = round(float(ev.latency_s.quantile(0.95)), 2)
    return out


def _write(outdir, ev, raw_out, extra):
    os.makedirs(outdir, exist_ok=True)
    ev.to_csv(os.path.join(outdir, "llm_eval_auto.csv"), index=False)
    if raw_out is not None:
        with open(os.path.join(outdir, "llm_outputs.jsonl"), "w", encoding="utf-8") as f:
            for o in raw_out:
                f.write(json.dumps(o) + "\n")
    summ = {**extra, "overall": summarize(ev)}
    for key in ("subset", "setting_group"):
        if key in ev:
            summ[f"by_{key}"] = {k: summarize(g) for k, g in ev.groupby(key)}
    with open(os.path.join(outdir, "llm_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))


def rescore(path, outdir):
    recs = []
    for line in open(path, encoding="utf-8"):
        o = json.loads(line)
        try:
            parsed = json.loads(o["output"])
        except (json.JSONDecodeError, TypeError):
            parsed = None
        v = parse_input(o["input"])
        recs.append({"id": o["id"], **check(v, parsed, o["output"])})
    _write(outdir, pd.DataFrame(recs), None, {"rescored_from": path})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/llm_alerts_p3")
    ap.add_argument("--prompt", choices=["v1", "v2", "v3"], default="v3")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max-alerts", type=int, default=0, help="0 = all exported alerts")
    ap.add_argument("--rating-sample", type=int, default=60)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rescore", default=None, help="path to an llm_outputs.jsonl to re-score")
    a = ap.parse_args()

    if a.rescore:
        rescore(a.rescore, a.outdir or os.path.join(os.path.dirname(a.rescore), "rescored"))
        return

    files = sorted(glob.glob(os.path.join(a.results, "raw", "*__llm_alerts.csv")))
    alerts = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # mark the 300 alerts used in the first (v1-prompt) evaluation, so results on
    # never-seen alerts can be reported separately
    v1_ids = set(alerts.sample(300, random_state=0).index) if len(alerts) > 300 else set(alerts.index)
    alerts["subset"] = np.where(alerts.index.isin(v1_ids), "seen_in_v1", "unseen")
    if "anomaly_detector" in alerts and (alerts["anomaly_detector"] == "knn").all():
        alerts["subset"] = "unseen"      # new alerts from the final model: none used before
    if a.max_alerts and len(alerts) > a.max_alerts:
        alerts = alerts.sample(a.max_alerts, random_state=1)
    outdir = a.outdir or os.path.join(a.results, f"llm_eval_prompt_{a.prompt}")

    rows, raw_out = [], []
    for n, (i, r) in enumerate(alerts.iterrows()):
        row = r.to_dict()
        if a.prompt == "v3":
            msgs = build_messages_v3(row)
        elif a.prompt == "v2":
            msgs = build_messages_v2(row)
        else:
            msgs = build_messages(row, row["alpha"], {"monitor": row["tau_m"],
                                                      "alert": row["tau_a"], "block": row["tau_b"]})
        if a.dry_run:
            if n < 3:
                print("=" * 70 + "\n[SYSTEM]\n" + msgs[0]["content"] + "\n[USER]\n" + msgs[1]["content"])
            continue
        text, parsed, lat = call_ollama(msgs, a.model, a.host)
        v = parse_input(msgs[1]["content"])
        chk = check(v, parsed, text)
        rows.append({"id": int(i), "dataset": row["dataset"], "setting": row["setting"],
                     "setting_group": "zeroday" if str(row["setting"]).startswith("zeroday") else "known",
                     "subset": row["subset"], "true_family": row["true_family"],
                     "policy_action": row["policy_action"], "latency_s": lat, **chk})
        raw_out.append({"id": int(i), "input": msgs[1]["content"], "output": text})
        print(f"  {n + 1}/{len(alerts)}  {lat:.1f}s  valid={chk['json_valid']}  "
              f"attr_err={chk.get('attribution_error')}")

    if a.dry_run:
        print(f"\n(dry run) {len(alerts)} alerts would be sent to {a.model}")
        return
    ev = pd.DataFrame(rows)
    _write(outdir, ev, raw_out, {"model": a.model, "prompt": a.prompt})

    samp = ev.sample(min(a.rating_sample, len(ev)), random_state=1)
    sheet = [{"id": r.id, "input": raw_out[[o["id"] for o in raw_out].index(r.id)]["input"],
              "llm_output": raw_out[[o["id"] for o in raw_out].index(r.id)]["output"],
              "raterA_correct_1to5": "", "raterA_useful_1to5": "", "raterA_hallucination_yes_no": "",
              "raterB_correct_1to5": "", "raterB_useful_1to5": "", "raterB_hallucination_yes_no": ""}
             for _, r in samp.iterrows()]
    pd.DataFrame(sheet).to_csv(os.path.join(outdir, "human_rating_sheet.csv"), index=False,
                               encoding="utf-8-sig")
    print(f"-> {outdir}")


if __name__ == "__main__":
    main()
