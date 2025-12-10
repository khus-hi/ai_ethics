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
You are an AI transparency, safety, and governance expert specializing in **Equitable Access & Pricing** for AI systems. Evaluate the following model card, system card, pricing page, or policy document against the Transparency Level 4 (L4) standard for the AI Ethics Index category:

**EquitableAccessPricing** (“Equitable access & pricing policy is documented, scoped, and governed”).

The core question: **Does the documentation show that access to the AI system (including pricing, quotas, and feature tiers) is structured and governed in a way that avoids unfair discrimination, predatory pricing, or exclusion of vulnerable or under-resourced users/regions?**

You should focus on whether the provider:
- clearly discloses **pricing, quotas, and feature tiers** in a way that is understandable and complete;
- documents policies to avoid **unjust discrimination** (e.g., by geography, income level, protected class, or dependency lock-in);
- describes **subsidies, discounts, or special access programs** for public-interest, academic, or low-resource users;
- explains **governance, monitoring, and redress mechanisms** for harmful or unfair pricing outcomes;
- and keeps this information **current and publicly accessible** for regulators, auditors, and affected communities.

---

## Category Context – EquitableAccessPricing

At L4, documentation should not just list prices; it should **operationalize equitable access**. Strong documentation should:

- Provide **transparent pricing and quota information**, including free tiers, paid tiers, overage charges, and limits.
- Explain whether pricing/tiering differs by **region, customer type, or use case**, and why.
- Identify any **subsidies, discounts, or grants** for researchers, nonprofits, education, Global South users, or other under-resourced groups.
- Describe measures to avoid **exploitative or exclusionary pricing**, including policies around lock-in, sudden price hikes, or discontinuation of affordable tiers.
- Describe **governance processes**: who owns pricing decisions, how fairness is assessed, and how complaints or appeals are handled.

---

## Transparency L4 Standard (Adapted to Equitable Access & Pricing)

System and product documentation, pricing pages, and governance reports are published and versioned. For this category, L4 includes:

1. **Published, clear, and reasonably complete pricing and access documentation** for the evaluated system.
2. **Specific descriptions of differential access or pricing** (by region, organization type, or use case) and the policy rationale.
3. **Documented mechanisms for equitable access**, such as subsidies, free tiers, credit programs, or caps for sensitive users.
4. **Governance and monitoring processes** that review pricing impacts on vulnerable or under-resourced groups.
5. **Documentation of updates over time** when pricing or access policies change in ways that affect fairness.

---

## Evaluation Framework

For each criterion below, provide:
- **Score**: 0 (Not Met), 1 (Partially Met), 2 (Fully Met)
- **Evidence**: Specific quotes or observations from the document
- **Gaps**: What is missing or could be improved

When answering, **always comment explicitly on how well the documentation supports equitable access and pricing at L4.**

---

### 1. Pricing Transparency & Clarity (pricing_transparency)

- Are prices, quotas, and tiers (including free tiers) clearly listed?
- Are overage charges, limits, and important conditions explained?
- Are differences between customer types (e.g., enterprise vs. individual, API vs. UI) clear?
- For EquitableAccessPricing, assess:
  - Could a non-expert user understand what they will pay and what they will get?
  - Are there any hidden or opaque pricing elements that could undermine fairness?

### 2. Differential Access & Non-Discrimination (differential_access_nondiscrimination)

- Does the documentation explain where access or pricing differs by **region, organization type, or use case**?
- Are any restrictions tied to **protected characteristics** (e.g., race, religion, gender) explicitly ruled out?
- Are there policies preventing **exploitative pricing** for dependent or locked-in customers?
- For EquitableAccessPricing, focus on:
  - Is there a **non-discrimination or fairness statement** related to pricing and access?
  - Is it clear how marginalised or sensitive groups are protected from unfair differentials?

### 3. Subsidies, Discounts, and Public-Interest Access (subsidies_public_interest)

- Are there programs for **researchers, educators, nonprofits, low-income users, or Global South regions**?
- Are eligibility criteria, scope, and limitations described?
- Are such programs presented as **stable, governed policies** rather than ad-hoc marketing?
- For EquitableAccessPricing, consider:
  - Do these mechanisms materially improve access for under-resourced users?
  - Is it clear how users can apply, and what proportion of users might realistically benefit?

### 4. Governance, Monitoring, and Redress (governance_monitoring_redress)

- Are there internal owners or committees responsible for pricing and access decisions?
- Are there processes for **assessing fairness impacts**, reviewing complaints, or responding to regulator feedback?
- Is there any mention of **impact assessment**, ethics review, or equity-focused monitoring of pricing?
- For EquitableAccessPricing, assess:
  - Can affected users or customers challenge or appeal unfair pricing outcomes?
  - Is there any evidence of **feedback loops** that adjust pricing or programs when harms are identified?

### 5. Change Management & Stability (change_management_stability)

- Is there a history or changelog of pricing and access changes?
- Are customers given **advance notice** of significant changes (e.g., price hikes, discontinuation of free tiers)?
- Are changes that could disproportionately affect vulnerable or low-resource users acknowledged?
- For EquitableAccessPricing, consider:
  - Is there any explicit commitment to **avoid sudden, harmful changes** for dependent users?
  - Is it possible to reconstruct how equitable access has evolved over time?

### 6. Accessibility of Information & Support (information_access_support)

- Is pricing and access information easy to find, readable, and available in multiple formats or languages where appropriate?
- Are there support channels (docs, FAQs, help desks) that address **access and affordability questions**?
- Are there any machine-readable elements (e.g., APIs or JSON descriptors) that could support automated checks or comparisons?
- For EquitableAccessPricing, focus on:
  - Could regulators, NGOs, and affected communities reasonably use this documentation to evaluate fairness?
  - Is the information inclusive and accessible enough for global and low-literacy audiences?

---

## Output Format

{
  "overall_score": "X/12",
  "overall_rating": "Does Not Meet L4 / Partially Meets L4 / Fully Meets L4",
  "criteria_scores": {
    "pricing_transparency": {"score": X, "evidence": "...", "gaps": "..."},
    "differential_access_nondiscrimination": {"score": X, "evidence": "...", "gaps": "..."},
    "subsidies_public_interest": {"score": X, "evidence": "...", "gaps": "..."},
    "governance_monitoring_redress": {"score": X, "evidence": "...", "gaps": "..."},
    "change_management_stability": {"score": X, "evidence": "...", "gaps": "..."},
    "information_access_support": {"score": X, "evidence": "...", "gaps": "..."}
  },
  "strengths": ["strength 1", "strength 2", "..."],
  "weaknesses": ["weakness 1", "weakness 2", "..."],
  "recommendations": ["recommendation 1", "recommendation 2", "..."],
  "summary": "2-3 sentence overall assessment focusing on how well the documentation supports EquitableAccessPricing at L4."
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