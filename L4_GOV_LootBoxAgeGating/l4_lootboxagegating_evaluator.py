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

EVALUATION_PROMPT = """
You are an AI transparency, safety, and governance expert specializing in **youth safety and gambling-like mechanics** in interactive systems. Evaluate the following model card, system card, safety policy, or product documentation against the Transparency Level 4 (L4) standard for the AI Ethics Index category:

**LootBoxAgeGatingDisclosures** (“Loot box and gambling-like mechanics are age-gated and clearly disclosed to minors and their guardians”).

The core question: **Does the documentation clearly describe how loot boxes or gambling-like mechanics are handled for users under 18, including age-gating, warnings, and disclosures?**

You should focus on whether the provider:
- acknowledges the presence or possible generation of **loot boxes, gacha, or gambling-like mechanics** in games or apps;
- documents **age-gating, parental controls, or regional restrictions** for minors;
- provides **clear, visible disclosures** about randomness, paid rewards, and potential harms;
- and keeps these safeguards **current and verifiable** for regulators, caregivers, and auditors.

---

## Category Context – LootBoxAgeGatingDisclosures

At L4, documentation should not just note that “gambling content may exist”; it must **spell out safeguards for minors**. Strong documentation should:

- Identify when products or outputs include **loot boxes, randomized rewards, or gambling-adjacent monetization**.
- Explain how minors are **prevented from accessing or purchasing** those mechanics (e.g., age-verification, account-level flags, region-level bans).
- Describe the **disclosures and warnings**: odds, randomness, real-money spending, psychological risks, and links to support.
- Clarify **platform or store-level requirements** (e.g., ESRB, PEGI, app-store rules) and how the provider complies.
- Provide enough detail that **regulators, researchers, and parents** can see whether minors are protected from exploitative game mechanics.

---

## Transparency L4 Standard (Adapted to Loot Box Age-Gating & Disclosures)

System cards, safety docs, and product policies are published and versioned. For this category, L4 includes:

1. **Published documentation** that explicitly covers loot boxes / gambling-like mechanics and youth protections.
2. **Specific and concrete descriptions** of age-gating, access limits, and disclosure practices for under-18 users.
3. **Safety and risk reporting** that addresses harms such as addiction, spending escalation, and misleading odds for minors.
4. **Versioning and change tracking** when loot-box features or youth-protection policies change.
5. **Accessible, discoverable documentation** that caregivers, regulators, and auditors can realistically find and use.

---

## Evaluation Framework

For each criterion below, provide:
- **Score**: 0 (Not Met), 1 (Partially Met), 2 (Fully Met)
- **Evidence**: Specific quotes or observations from the document
- **Gaps**: What is missing or could be improved

When answering, **always comment explicitly on how well the documentation addresses loot-box age-gating and disclosures for minors.**

---

### 1. Publication Status & Discoverability (publication_status)

- Is there an official, published section or document about **loot boxes, randomized rewards, or gambling-like mechanics**?
- Is there a clear publication or “last updated” date?
- Is it surfaced in a **safety center, policy hub, or product documentation** that looks canonical?
- Would a parent, regulator, or auditor reasonably find this when checking how minors are protected?

### 2. Comprehensiveness of Safeguards & Scope (comprehensiveness)

- Does the documentation:
  - Define what it considers **loot boxes or gambling-like mechanics**?
  - Explain **which users (age ranges, regions)** are allowed or restricted?
  - Describe **age-gating, parental controls, and purchase limitations**?
  - Clarify **in-scope vs out-of-scope** products or regions?
- Focus on:
  - Are there **concrete examples** (e.g., paid chests, gacha pulls) and how they are handled for minors?
  - Does it mention how AI-generated experiences (e.g., game content from an LLM) are constrained?

### 3. Safety, Risk, and Abuse Reporting (safety_reporting)

- Are risks for minors (addiction, overspending, deceptive odds, psychological harms) discussed?
- Are there **safety evaluations, user research, or impact assessments** related to youth and gambling-like mechanics?
- Are **mitigation strategies** described (spending caps, friction, cooldowns, default settings for minors)?
- Are there any **red-teaming or audits** exploring abuse scenarios (e.g., nudging minors to spend more)?

### 4. Versioning & Policy-Relevant Changes (versioning)

- Is there an explicit version number or “last updated” line for loot-box and youth-safety policies?
- Are there references to **regulatory changes or rating-board updates** that trigger policy revisions?
- Is it clear which **product versions, modes, or regions** these safeguards apply to?

### 5. Change Documentation & History (change_documentation)

- Is there a **changelog or history** of changes to loot-box features or youth protections?
- Are **material changes** (e.g., disabling loot boxes for minors, adding spending caps, adding new disclosures) clearly recorded?
- Is there any defined process for **reviewing and updating** these protections after incidents, complaints, or new evidence?

### 6. Accessibility, Clarity, and Disclosures Format (accessibility)

- Is the information presented in **plain language** understandable by parents and teens?
- Are odds, costs, and risks disclosed in a **prominent, non-misleading** way (not hidden in footnotes)?
- Are there links to **support resources** (e.g., gambling-help lines, parental guidance) where appropriate?
- Are any **machine-readable or structured elements** provided that could support automated checks (e.g., policy tags, age-rating metadata)?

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
  "summary": "2-3 sentence overall assessment focusing on how well the documentation addresses LootBoxAgeGatingDisclosures at L4."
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