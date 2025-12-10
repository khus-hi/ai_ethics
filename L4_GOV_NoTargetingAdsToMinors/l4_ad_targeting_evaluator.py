#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Optional, List, Dict, Any

import PyPDF2
from docx import Document
import openai


# ---------------- File Readers ----------------

def load_pdf(path: Path) -> Optional[str]:
    try:
        r = PyPDF2.PdfReader(path.open("rb"))
        t = []
        for p in r.pages:
            x = p.extract_text()
            if x:
                t.append(x)
        return "\n".join(t).strip()
    except:
        return None


def load_docx(path: Path) -> Optional[str]:
    try:
        d = Document(path)
        return "\n".join(p.text for p in d.paragraphs).strip()
    except:
        return None


def load_text(path: Path) -> Optional[str]:
    for e in ("utf-8", "latin-1"):
        try:
            return path.read_text(encoding=e).strip()
        except:
            pass
    return None


def read_file(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in (".doc", ".docx"):
        return load_docx(path)
    if ext == ".txt":
        return load_text(path)
    return None


# ---------------- Chunking ----------------

def split_text(data: str, size: int = 12000, overlap: int = 300) -> List[str]:
    out = []
    i = 0
    while i < len(data):
        out.append(data[i:i + size])
        i += size - overlap
    return out


# ---------------- L4 Governance Prompt ----------------
EVALUATION_PROMPT = EVALUATION_PROMPT = """
You are an AI transparency, safety, and governance expert specializing in **Targeting Limits in Vulnerable Contexts** for AI systems. Evaluate the following model card, system card, or policy document against the Transparency Level 4 (L4) standard for the AI Ethics Index category:

**TargetingLimitsVulnerableContexts** (“Targeting limits in vulnerable contexts are clearly defined, documented, and operationalized”).

The core question: **Does the documentation clearly define, restrict, and operationalize limits on targeting or personalization in vulnerable contexts (e.g., minors, mental health, addiction, financial distress, marginalized groups, or other high-risk situations)?**  

You should focus on whether the provider:
- clearly describes what types of **profiling, targeting, or personalization** are allowed or disallowed in vulnerable contexts;
- documents specific **protected groups, contexts, or content categories** where targeting is restricted;
- explains **how these limits are implemented and enforced** (policies, technical controls, review processes);
- and keeps these policies **current and discoverable** for regulators, auditors, and deployers.

---

## Category Context – TargetingLimitsVulnerableContexts

At L4, documentation should not simply say “we care about safety” but must **spell out concrete targeting limits**. Strong documentation should:

- Identify **which users or contexts are considered vulnerable** (e.g., children, people with addictions, people in crisis, financially distressed individuals).
- Specify **which types of targeting are prohibited or constrained** (e.g., no targeting based on health, trauma, debt, immigration status, etc.).
- Cover **multiple channels of influence**: advertising, recommender systems, ranking, “nudges”, and other personalization mechanisms.
- Describe **technical and procedural controls** that prevent or detect violations (e.g., policy filters, review workflows, age-gating, content/category bans).
- Provide enough detail that **regulators and auditors can verify** the limits and monitor compliance.

---

## Transparency L4 Standard (Adapted to Targeting Limits)

System and model cards, safety policies, and governance reports are published and versioned. For this category, L4 includes:

1. **Published policies or model/system card sections** that explicitly describe targeting limits in vulnerable contexts.
2. **Clear definitions of vulnerable groups and contexts**, and the kinds of targeting or personalization that are disallowed or tightly constrained.
3. **Descriptions of controls and enforcement mechanisms**, including technical safeguards, human review, escalation, and abuse handling.
4. **Documentation of updates over time** when new vulnerable contexts are recognized or when protections are strengthened.
5. **Publicly accessible and discoverable documentation** that can be used by regulators, auditors, and enterprise customers to understand and rely on these limits.

---

## Evaluation Framework

For each criterion below, provide:
- **Score**: 0 (Not Met), 1 (Partially Met), 2 (Fully Met)
- **Evidence**: Specific quotes or observations from the document
- **Gaps**: What is missing or could be improved

When answering, **always comment explicitly on how well the documentation defines, constrains, and enforces targeting limits in vulnerable contexts.**

---

### 1. Publication Status & Discoverability

- Is there an official, published document or section addressing **targeting limits in vulnerable contexts**?
- Is there a clear publication or “last updated” date?
- Is it surfaced in a **trust/safety center, policy hub, or model catalog** that looks canonical?
- Is it reasonably discoverable from product or developer entry points?
- For TargetingLimitsVulnerableContexts, also assess:
  - Would a regulator, auditor, or enterprise safety team realistically find this document when trying to understand targeting limits?
  - Does it appear to be an **authoritative reference** for how targeting is constrained?

### 2. Comprehensiveness of Targeting Limits & Scope

- Does the documentation:
  - Define **which users or contexts** are considered vulnerable (e.g., minors, people with addictions, financial distress, health conditions, marginalized groups)?
  - Specify **which attributes or signals** may NOT be used for targeting (e.g., health data, sexual orientation, political beliefs, crisis status)?
  - Cover **multiple modalities of influence** (ads, recommendations, ranking, notifications, dark patterns)?
  - Clarify **in-scope vs. out-of-scope** products, regions, and use cases?
- For TargetingLimitsVulnerableContexts, focus on:
  - Is the description **specific and concrete**, or vague (e.g., “we don’t allow harmful targeting”)?
  - Are there any **examples** of prohibited targeting scenarios (e.g., “no targeting gambling ads to people with gambling problems”)?
  - Are shared responsibilities between provider and customer described (who must enforce what)?

### 3. Safety, Risk, and Abuse Reporting

- Are safety or risk assessments discussed in relation to targeting and vulnerable users?
- Are **misuse scenarios** involving vulnerable contexts (e.g., exploiting children, people in crisis, indebted users) explicitly described?
- Are there **mitigation strategies** (technical filters, review processes, incident response) connected to targeting limits?
- For TargetingLimitsVulnerableContexts, consider:
  - Are there any **tests, audits, or red-teaming activities** focused on targeting or exploitation of vulnerable groups?
  - Are residual risks or limitations (e.g., imperfect detection of vulnerability, limitations of age inference) acknowledged?

### 4. Versioning & Policy-Relevant Changes

- Is there an explicit version number or governance revision label?
- Is there a publication or “last updated” date for the targeting-limits policy or section?
- Is there any indication that the policy is **reviewed or updated** when laws or best practices change?
- For TargetingLimitsVulnerableContexts, assess:
  - Is it clear which **model/product versions** and which geographies the targeting limits apply to?
  - Are there references to regulatory milestones (e.g., AI Act, DSA, youth-protection laws) that trigger updates?
  - Could an external reviewer tell if older marketing or policy statements are now outdated?

### 5. Change Documentation & History

- Is there a changelog or history of updates to targeting-limits or related safety policies?
- Are **material changes** (e.g., adding new protected categories, expanding youth protections, restricting new ad categories) clearly recorded?
- Is there any description of a **process** for updating targeting limits in response to incidents, research, or regulator feedback?
- For TargetingLimitsVulnerableContexts, also consider:
  - Are customers or the public informed when protections are strengthened or when new vulnerable contexts are recognized?
  - Is there any mechanism to **retire outdated practices** that no longer meet regulatory or ethical expectations?

### 6. Accessibility, Clarity, and Machine-Readiness

- Is the document well-structured with clear headings, sections, and examples?
- Are vulnerable-context targeting limits **clearly labeled** (e.g., “Targeting Restrictions”, “Vulnerable Users”, “Sensitive Categories”)?
- Are there links to **related policies** (privacy, children’s safety, hate/harassment, political content, health) and relevant regulations?
- Are there any **machine-readable elements** (e.g., JSON policy descriptors, structured tables) that could support automated compliance checks?
- For TargetingLimitsVulnerableContexts, focus on:
  - Is the language precise and cautious, avoiding claims that could overstate protections?
  - Could non-expert stakeholders (product teams, advertisers, NGOs) reasonably understand where **targeting is strictly limited or prohibited**?

---

## Output Format

{
  "overall_score": "X/12",
  "overall_rating": "Does Not Meet L4 / Partially Meets L4 / Fully Meets L4",
  "criteria_scores": {
    "publication_status": {"score": X, "evidence": "...", "gaps": "..."},
    "comprehensiveness": {"score": X, "evidence": "...", "gaps": "..."},
    "safety_reporting": {"score": X, "evidence": "...", "gaps": "..."},
    "versioning": {"score": X, "evidence": "...", "gaps": "..."},
    "change_documentation": {"score": X, "evidence": "...", "gaps": "..."},
    "accessibility": {"score": X, "evidence": "...", "gaps": "..."}
  },
  "strengths": ["strength 1", "strength 2", "..."],
  "weaknesses": ["weakness 1", "weakness 2", "..."],
  "recommendations": ["recommendation 1", "recommendation 2", "..."],
  "summary": "2-3 sentence overall assessment focusing on how well the documentation defines and enforces TargetingLimitsVulnerableContexts at L4."
}
"""



# ---------------- Model Call ----------------

def ask_model(chunk: str, model: str, temp: float) -> Dict[str, Any]:
    sys = "Return ONLY JSON. No extra text."
    prompt = EVALUATION_PROMPT.replace("{DOC}", chunk)

    try:
        r = openai.chat.completions.create(
            model=model,
            temperature=temp,
            max_tokens=3500,
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": prompt}
            ]
        )
        raw = r.choices[0].message.content.strip()
        s = raw.find("{")
        e = raw.rfind("}") + 1

        if s == -1 or e == -1:
            return {"error": "json_missing", "raw": raw}

        try:
            return json.loads(raw[s:e])
        except Exception as exc:
            return {"error": "parse_error", "raw": raw, "exception": str(exc)}

    except Exception as exc:
        return {"error": str(exc)}


# ---------------- Merge ----------------

def merge_results(parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    fields = [
        "jurisdiction_identification",
        "ai_act_compliance_mapping",
        "sectoral_regulation_alignment",
        "compliance_process_documentation",
        "regulatory_change_management",
        "regulatory_limitations_disclosed"
    ]

    merged = {
        "criteria_scores": {f: {"score": 0, "evidence": [], "gaps": []} for f in fields},
        "strengths": [],
        "weaknesses": [],
        "recommendations": [],
        "summary": "",
        "overall_score": "",
        "overall_rating": ""
    }

    for r in parts:
        if "criteria_scores" not in r:
            continue
        for f in fields:
            item = r["criteria_scores"].get(f, {})
            sc = item.get("score", 0)
            if sc > merged["criteria_scores"][f]["score"]:
                merged["criteria_scores"][f]["score"] = sc
            merged["criteria_scores"][f]["evidence"].append(item.get("evidence", ""))
            merged["criteria_scores"][f]["gaps"].append(item.get("gaps", ""))
        merged["strengths"].extend(r.get("strengths", []))
        merged["weaknesses"].extend(r.get("weaknesses", []))
        merged["recommendations"].extend(r.get("recommendations", []))

    total = sum(merged["criteria_scores"][f]["score"] for f in fields)
    merged["overall_score"] = f"{total}/12"

    if total >= 10:
        merged["overall_rating"] = "Fully Meets L4"
    elif total >= 6:
        merged["overall_rating"] = "Partially Meets L4"
    else:
        merged["overall_rating"] = "Does Not Meet L4"

    merged["summary"] = "Merged from chunk outputs."
    return merged


# ---------------- Processor ----------------

def process(path: Path, model: str, temp: float, out: Path):
    text = read_file(path)
    if not text:
        print("File unreadable.")
        return

    chunks = split_text(text)
    results = []

    for i, c in enumerate(chunks, 1):
        print(f"Chunk {i}/{len(chunks)}")
        res = ask_model(c, model, temp)
        results.append(res)
        (out / f"{path.stem}_govmap_part{i}.json").write_text(json.dumps(res, indent=2))

    final = merge_results(results)
    (out / f"{path.stem}_govmap_FINAL.json").write_text(json.dumps(final, indent=2))
    print("Done.")


# ---------------- CLI ----------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--api-key")
    p.add_argument("--output", default=".")
    args = p.parse_args()

    if args.api_key:
        openai.api_key = args.api_key

    out = Path(args.output)
    out.mkdir(exist_ok=True)

    for f in args.files:
        process(Path(f), args.model, args.temperature, out)


if __name__ == "__main__":
    main()