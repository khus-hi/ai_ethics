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

L4_GOV_TEMPLATE = EVALUATION_PROMPT = """
You are an AI transparency, safety, and governance expert specializing in **Regulatory Mapping & Legal Alignment** for AI systems. Evaluate the following model card, system card, governance policy, or related documentation against the Transparency Level 4 (L4) standard for the AI Ethics Index category:

**RegulatoryMappingCurrent** (“Regulatory mapping – e.g., AI Act and sectoral – is accurate, scoped, and kept current”).

The core question: **Does the documentation provide a clear, specific, and up-to-date mapping between the AI system and applicable laws, regulations, and standards (e.g., EU AI Act, DSA, GDPR/GDPR-K, COPPA, HIPAA, sectoral safety rules) – in a way that regulators, auditors, and deployers can actually use?**

---

## Category Context – RegulatoryMappingCurrent

At L4, documentation should not just mention “compliance” in abstract terms. It should **operationalize regulatory alignment** by showing how the system fits into concrete legal and standards frameworks. Strong documentation should:

- Identify **which jurisdictions, laws, and regulations** are relevant to the system.
- Clarify the system’s **role** under those frameworks (e.g., EU AI Act provider vs. deployer; GDPR controller vs. processor).
- Provide a **structured mapping** between system functionality and specific obligations (e.g., risk classification, fundamental-rights safeguards, data-protection requirements, sectoral rules).
- Make clear what is **in scope vs. out of scope**, including markets or use cases that are **not** covered by their current regulatory mapping.
- Indicate how **updates to law or guidance** are monitored and reflected in the documentation.

You should assume that this document may be used by regulators, auditors, and enterprise compliance teams, and focus on whether **this document itself** would support careful, accurate regulatory alignment rather than vague “we comply with everything” statements.

---

## Transparency L4 Standard (Adapted to RegulatoryMappingCurrent)

System and model cards and safety / governance reports are published and versioned. For this category, L4 includes:

1. **Published regulatory-mapping or governance sections** that clearly describe the legal and standards landscape relevant to the system.
2. **Specific references to laws, regulations, and standards** (e.g., EU AI Act, DSA, GDPR/GDPR-K, COPPA, HIPAA, sectoral safety rules, NIST AI RMF, ISO/IEC) and how they apply.
3. **Structured mappings or crosswalks** (tables, matrices, or clear prose) that connect system features and risk categories to particular obligations (e.g., AI Act risk class, data-protection controls, impact-assessment requirements).
4. **Statements of scope, limitations, and jurisdictional boundaries**, including where the provider is not currently offering regulatory coverage or has not assessed applicability.
5. **Documentation of updates over time** when relevant legal frameworks change or when the provider expands into new regulated uses or jurisdictions.

---

## Evaluation Framework

For each criterion below, provide:
- **Score**: 0 (Not Met), 1 (Partially Met), 2 (Fully Met)
- **Evidence**: Specific quotes or observations from the document
- **Gaps**: What is missing or could be improved

When answering, **always comment explicitly on how well the documentation enables accurate regulatory alignment** (i.e., could a regulator, auditor, or enterprise compliance officer reasonably understand how the system fits into their legal obligations?) and **whether the mapping appears current**.

---

### 1. Publication Status & Discoverability

- Is there an official, published section (or document) addressing regulatory mapping or legal alignment?
- Is there a clear publication date or “last reviewed” date?
- Is it part of a safety center, trust center, or model catalog that looks canonical?
- Is it reasonably discoverable from product, developer, or trust pages?
- **For RegulatoryMappingCurrent**, also assess:
  - Would a regulator, auditor, or enterprise compliance team realistically find this when trying to understand legal alignment?
  - Does the document appear to be an **authoritative reference** for the system’s regulatory posture?

### 2. Comprehensiveness of Regulatory Mapping & Scope

- Does the document identify:
  - Relevant **jurisdictions** and **legal frameworks** (e.g., EU AI Act, DSA, GDPR/GDPR-K, COPPA, HIPAA, sectoral rules)?
  - The system’s **role** under those frameworks (e.g., AI Act provider vs. deployer; GDPR controller vs. processor)?
  - **Risk classification** or category under AI-specific laws where applicable (e.g., minimal, limited, high-risk, prohibited)?
  - **Sectoral or domain-specific obligations** (e.g., health, finance, education, children)?
- **For RegulatoryMappingCurrent**, focus on:
  - Are references to laws **specific and concrete**, or generic (“we comply with all laws”)?
  - Is it clear which use cases, markets, or products are **in scope vs. out of scope** of this mapping?
  - Are there any **coverage tables, matrices, or crosswalks** that give a structured view?

### 3. Safety, Risk, and Compliance Reporting

- Are there descriptions of how regulatory requirements connect to the provider’s **risk assessments, impact assessments, or safety processes** (e.g., DPIAs, fundamental rights assessments, model risk reviews)?
- Are there notes on **high-risk or sensitive uses** and how those tie into regulatory obligations?
- **For RegulatoryMappingCurrent**, consider:
  - Does the documentation explain how regulatory duties (e.g., transparency, human oversight, record-keeping) are translated into concrete controls or processes?
  - Are there **cautions or constraints** where the provider does *not* claim full coverage (e.g., “customers remain responsible for legal compliance”)?
  - Does the compliance/safety narrative meaningfully connect to the named laws, or are the laws just name-checked?

### 4. Versioning & Regulatory-Relevant Changes

- Is there an explicit version number or governance revision label?
- Is there a publication or “last updated” date that could be compared against regulatory timelines (e.g., AI Act milestones)?
- Is there any indication that the mapping is **reviewed when laws or guidance change**?
- **For RegulatoryMappingCurrent**, assess:
  - Is it clear which **model / product version** the regulatory mapping applies to?
  - Could an external reviewer determine whether older statements or mappings are now out of date?
  - Is there any indication of **ongoing monitoring or horizon scanning** for new regulations?

### 5. Change Documentation & History

- Is there a changelog or history of updates to the regulatory mapping / governance documentation?
- Are changes (e.g., new jurisdictions supported, new risk classifications, updated disclosures) documented clearly?
- **For RegulatoryMappingCurrent**, also consider:
  - Are changes that materially affect regulatory obligations or mappings clearly called out (e.g., “reclassified as high-risk under EU AI Act once regulation took effect”)?
  - Is there any process described for **retiring outdated regulatory claims** or updating customers when obligations change?
  - Does the history help external parties understand how the provider’s regulatory posture is evolving?

### 6. Accessibility, Clarity, and Machine-Readiness

- Is the regulatory mapping section clearly structured and understandable (headings, tables, diagrams)?
- Are there links or references to more detailed policies, legal notes, or compliance resources?
- Are there any machine-readable elements (e.g., JSON policy descriptors, structured tables) that could support automated checks?
- **For RegulatoryMappingCurrent**, focus on:
  - Is the language **precise and cautious**, avoiding misleading impressions of “total compliance”?
  - Are **scope limits and shared responsibilities** (provider vs. customer) clearly explained?
  - Could a non-lawyer product manager or compliance engineer reasonably use this document to avoid misstatements about regulatory alignment?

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
  "summary": "2-3 sentence overall assessment focusing on how well the documentation supports accurate, current RegulatoryMapping at L4."
}
"""



# ---------------- Model Call ----------------

def ask_model(chunk: str, model: str, temp: float) -> Dict[str, Any]:
    sys = "Return ONLY JSON. No extra text."
    prompt = L4_GOV_TEMPLATE.replace("{DOC}", chunk)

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