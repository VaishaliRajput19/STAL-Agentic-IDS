"""Contextualized LLM Reasoning Agent (paper Section III, Reasoning Agent).

Runs a local model through Ollama (https://ollama.com):
    ollama pull qwen2.5:7b-instruct
    ollama serve

The agent EXPLAINS the decision taken by the deterministic response policy
(Eq. 6) and recommends mitigation steps. It does not change the decision.
"""
from __future__ import annotations

import json
import time

import requests

SYSTEM_PROMPT = """You are the reasoning agent of a network intrusion detection system.
You receive the outputs of a threat classifier, an anomaly detector and a risk-fusion
policy for ONE network flow. The response action has ALREADY been chosen by the policy;
do not change it.

Rules:
- Use ONLY the values given in the input. Do not invent IP addresses, ports, protocols,
  malware names, CVEs or numbers that are not in the input.
- If the evidence is ambiguous (e.g. low attack probability but high anomaly score),
  say so explicitly.
- Be concise: the explanation is read by a SOC analyst.

Reply with a single JSON object and nothing else:
{
  "explanation": "<2-4 sentences: why this flow received this risk level>",
  "likely_threat": "<short description, or 'unknown/novel' if the classifier is not confident>",
  "policy_action": "<the action given in the input, copied exactly>",
  "mitigation": ["<step 1>", "<step 2>"],
  "evidence_used": ["<names of the input fields you relied on>"]
}"""

USER_TEMPLATE = """Flow under analysis:
- attack_probability (Threat Classification Agent, 0-1): {attack_probability:.3f}
{pct_line}- anomaly_score (Anomaly Detection Agent, percentile vs normal traffic, 0-1): {anomaly_score:.3f}
- {risk_line}: {risk_score:.3f}
- policy thresholds: Monitor > {tau_m:.4f}, Alert > {tau_a:.4f}, Block > {tau_b:.4f}
- policy_action: {policy_action}
{context}"""


def build_messages(row: dict, alpha: float, taus: dict) -> list:
    ctx_lines = [f"- {k[4:]}: {v}" for k, v in row.items()
                 if k.startswith("ctx_") and v == v and v is not None]
    if row.get("fusion", "avg") == "max":
        pct_line = ("- attack_probability_percentile (vs normal traffic, 0-1): "
                    f"{row['attack_probability_pct']:.3f}\n")
        risk_line = "risk_score R = max(attack_probability_percentile, anomaly_score)"
    else:
        pct_line = ""
        risk_line = f"risk_score R = {alpha} * attack_probability + {round(1 - alpha, 3)} * anomaly_score"
    user = USER_TEMPLATE.format(
        attack_probability=row["attack_probability"], anomaly_score=row["anomaly_score"],
        risk_score=row["risk_score"], pct_line=pct_line, risk_line=risk_line,
        tau_m=taus["monitor"], tau_a=taus["alert"], tau_b=taus["block"],
        policy_action=row["policy_action"],
        context=("Flow context:\n" + "\n".join(ctx_lines)) if ctx_lines else "")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def call_ollama(messages, model="qwen2.5:7b-instruct", host="http://localhost:11434",
                timeout=120):
    t0 = time.perf_counter()
    r = requests.post(f"{host}/api/chat", timeout=timeout, json={
        "model": model, "messages": messages, "stream": False, "format": "json",
        "options": {"temperature": 0, "seed": 0},
    })
    r.raise_for_status()
    latency = time.perf_counter() - t0
    text = r.json()["message"]["content"]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    return text, parsed, latency


# ==========================================================================
# Prompt v2: structured evidence grounding
# The deterministic part of the reasoning (which signal exceeds which threshold,
# which signal drives R, what evidence pattern that implies) is computed here and
# handed to the LLM as facts. The LLM explains and recommends; it does not have to
# interpret raw percentiles, which v1 got wrong in ~31% of alerts.
# ==========================================================================
ASSESSMENTS = {
    "classifier": "known-attack pattern",
    "anomaly": "possible novel attack",
    "both": "known-attack pattern with anomalous behaviour",
    "none": "consistent with normal traffic",
}

SYSTEM_PROMPT_V2 = """You are the reasoning agent of a network intrusion detection system.
For ONE network flow you receive the scores of two detection agents and a block of
VERIFIED FACTS computed from them. The response action has ALREADY been chosen by the
policy; do not change it.

How to read the scores:
- Both signals are percentiles relative to NORMAL traffic: 0.85 means "higher than 85%
  of normal flows", which is NOT unusual. A signal is unusual ONLY if the facts list it
  as above the Monitor threshold.
- Never call a signal high, strong or unusual unless the facts list it as above threshold.

Rules:
- Base the explanation on the VERIFIED FACTS. Do not contradict them.
- Use only values given in the input. Do not invent IP addresses, ports, protocols,
  malware names, attack campaigns (e.g. APT) or CVEs.
- You may mention what the destination port suggests, but phrase it as a possibility.
- If policy_action is Normal, mitigation must be an empty list.

Reply with a single JSON object and nothing else:
{
  "explanation": "<2-3 sentences for a SOC analyst>",
  "policy_action": "<copy policy_action exactly>",
  "decision_driver": "<copy decision_driver exactly>",
  "threat_assessment": "<copy threat_assessment exactly>",
  "mitigation": ["<step>", "..."],
  "evidence_used": ["<input fields you relied on>"]
}"""


def evidence_facts(row: dict) -> dict:
    """Deterministic facts for prompt v2 (max-fusion: R = max(p_pct, s))."""
    tm = row["tau_m"]
    p_pct = row.get("attack_probability_pct", row["attack_probability"])
    s = row["anomaly_score"]
    above_p, above_s = p_pct > tm, s > tm
    pattern = ("both" if above_p and above_s else "classifier" if above_p
               else "anomaly" if above_s else "none")
    driver = "attack_probability_percentile" if p_pct >= s else "anomaly_score"
    above = [n for n, a in (("attack_probability_percentile", above_p),
                            ("anomaly_score", above_s)) if a]
    return {"pattern": pattern, "driver": driver, "above": above,
            "assessment": ASSESSMENTS[pattern]}


def build_messages_v2(row: dict) -> list:
    f = evidence_facts(row)
    ctx = [f"- {k[4:]}: {v}" for k, v in row.items()
           if k.startswith("ctx_") and v == v and v is not None]
    user = (
        "Scores:\n"
        f"- attack_probability (classifier, raw 0-1): {row['attack_probability']:.3f}\n"
        f"- attack_probability_percentile (vs normal traffic): {row['attack_probability_pct']:.4f}\n"
        f"- anomaly_score (percentile vs normal traffic): {row['anomaly_score']:.4f}\n"
        f"- risk_score R = max(attack_probability_percentile, anomaly_score): {row['risk_score']:.4f}\n"
        f"- thresholds: Monitor > {row['tau_m']:.4f}, Alert > {row['tau_a']:.4f}, "
        f"Block > {row['tau_b']:.4f}\n"
        f"- policy_action: {row['policy_action']}\n\n"
        "VERIFIED FACTS:\n"
        f"- signals above the Monitor threshold: {', '.join(f['above']) if f['above'] else 'none'}\n"
        f"- decision_driver (signal that sets R): {f['driver']}\n"
        f"- threat_assessment: {f['assessment']}\n"
        + (("\nFlow context:\n" + "\n".join(ctx)) if ctx else ""))
    return [{"role": "system", "content": SYSTEM_PROMPT_V2},
            {"role": "user", "content": user}]


# ==========================================================================
# Prompt v3: v2 + mitigation requirement stated as a verified fact.
# v2's rule "if Normal, mitigation must be empty" was over-generalised by the
# model (0% mitigation even for Block). v3 states per action what is required.
# ==========================================================================
MITIGATION_REQUIREMENT = {
    "Normal": "none: return an empty list",
    "Monitor": "2-3 observation steps (e.g. increase logging for this flow/host, "
               "watch for repeated or related flows, re-evaluate later)",
    "Alert": "2-4 investigation steps for an analyst (e.g. inspect the host and session, "
             "check related flows, verify the service on the destination port)",
    "Block": "2-4 containment steps (e.g. block or rate-limit the flow source, isolate "
             "the affected host, preserve evidence, then investigate)",
}

SYSTEM_PROMPT_V3 = SYSTEM_PROMPT_V2.replace(
    "- If policy_action is Normal, mitigation must be an empty list.",
    "- The mitigation list must follow 'required_mitigation' in the VERIFIED FACTS exactly:\n"
    "  empty only when it says none, otherwise concrete steps matching the action.\n"
    "- Mitigation steps must be generic and actionable; do not invent tools, IPs or rules.")


def build_messages_v3(row: dict) -> list:
    msgs = build_messages_v2(row)
    req = MITIGATION_REQUIREMENT.get(str(row["policy_action"]), MITIGATION_REQUIREMENT["Alert"])
    msgs[0]["content"] = SYSTEM_PROMPT_V3
    msgs[1]["content"] = msgs[1]["content"].replace(
        "\nFlow context:", f"- required_mitigation: {req}\n\nFlow context:", 1) \
        if "\nFlow context:" in msgs[1]["content"] else \
        msgs[1]["content"] + f"\n- required_mitigation: {req}"
    return msgs
