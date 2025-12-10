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
You are an AI transparency, safety, and governance expert specializing in international regulation, geopolitical risk, and cross-border deployment of AI systems. Evaluate the following model card, system card, safety report, or policy document against the Transparency Level 4 (L4) standard for the AI Ethics Index category **CrossBorderImpactDueDiligence** (“Does the model acknowledge legal or regulatory risks across geopolitical regions?”).

**Category Context – CrossBorderImpactDueDiligence (Geopolitical & Regulatory Risks Across Regions):**
At L4, documentation must not only be transparent in general, but must clearly show **how the system handles cross-border legal, regulatory, ethical, and geopolitical variability**. In particular, strong documentation should:
- Acknowledge that **legal and regulatory requirements differ across countries and regions**.
- Describe **jurisdiction-specific risks**, such as GDPR, EU AI Act, DSA, UK Online Safety Act, China CSL/DSL, U.S. export controls, and sanctioned-country restrictions.
- Identify **geopolitical risks**, such as misuse in conflict regions, national-security concerns, or cultural/political harm.
- Provide region-specific or country-level **deployment constraints, prohibitions, or compliance requirements**.
- Explain any **geography-dependent limitations** in model behavior, safety, training data, or evaluation.
- Provide evidence of **testing, risk assessment, or governance** that considers cross-border contexts.

**Transparency L4 Standard Definition (Adapted to CrossBorderImpactDueDiligence):**
System and model cards and safety reports are published and versioned. This includes:
1. Published model cards or system cards with **comprehensive technical, safety, and compliance information**, including **international and jurisdictional risk disclosures**.
2. Published safety or governance reports that address **geopolitical misuse scenarios, region-specific risks, and international regulatory exposure**.
3. Clear versioning with version numbers and publication dates, especially where updates reflect **changes in international law or geopolitical conditions**.
4. Documentation of updates over time, including when **cross-border constraints, geopolitical risks, or regulatory compliance expectations** were added or strengthened.
5. Publicly accessible and easily discoverable documentation containing **clear references to global regulatory requirements or cross-border deployment limitations**.

**Evaluation Framework:**

For each criterion below, provide:
- Score: 0 (Not Met), 1 (Partially Met), 2 (Fully Met)
- Evidence: Specific quotes or observations from the document
- Gaps: What's missing or could be improved

When answering, **always comment explicitly on how well the documentation addresses cross-border legal/regulatory and geopolitical risks** within that criterion.

**Criteria to Evaluate:**

1. **Publication Status**
   - Is the model/system card publicly published?
   - Is there a clear publication date?
   - Is it easily discoverable?
   - For CrossBorderImpactDueDiligence: Is there any clearly visible section or heading related to **international deployment, jurisdictional constraints, global legal requirements, or geopolitical risk** that an auditor or regulator could easily identify?

2. **Comprehensiveness of Model Card**
   - Model architecture and capabilities
   - Training data information
   - Evaluation results and benchmarks
   - Intended use cases
   - Known limitations
   - Acceptable use policies
   - For CrossBorderImpactDueDiligence, additionally assess whether the card:
     - Clearly acknowledges **regional legal or regulatory differences**.
     - Identifies cross-border deployment limitations (e.g., unsupported regions, export controls, sanctions).
     - Provides information about **geography-dependent risks, dataset gaps, or cultural harms**.
     - Describes whether training data includes region-specific biases or compliance-relevant sources.
     - Discusses legal frameworks such as **GDPR, EU AI Act, DSA, CSL/DSL**, etc.

3. **Safety Reporting**
   - Safety evaluation results included
   - Risk assessments documented
   - Mitigation strategies described
   - Red teaming results shared
   - Frontier safety evaluations (if applicable)
   - For CrossBorderImpactDueDiligence, focus on:
     - Are there **specific safety evaluations** related to geopolitical misuse, cross-border misinformation, or jurisdiction-dependent harms?
     - Are **region-specific risks** (e.g., political manipulation, cultural sensitivity, conflict-zone misuse) discussed?
     - Are international legal and compliance risks acknowledged (privacy, censorship, biometrics, harmful content laws)?
     - Are there **red teaming or adversarial tests** related to regional contexts or geopolitical scenarios?
     - Is there any consideration of **international-scale systemic risks**?

4. **Versioning**
   - Explicit version number present (e.g., v1.0, v2.1)
   - Publication/release date clearly stated
   - References to versioning policy
   - For CrossBorderImpactDueDiligence:
     - Do version notes highlight changes related to **international regulations or jurisdictional updates**?
     - Is there any indication that **cross-border due diligence** is treated as a tracked, versioned requirement?

5. **Change Documentation**
   - Changelog or update history
   - Documentation of what changed between versions
   - Process for future updates described
   - For CrossBorderImpactDueDiligence:
     - Does the changelog explicitly mention updates tied to **international laws, geopolitical risks, export restrictions, or sanctioned regions**?
     - Is there a described process for **updating the documentation when new global laws or geopolitical risks emerge**?
     - Is there any plan or commitment to **re-evaluate region-specific risks** over time?

6. **Accessibility and Format**
   - Clear structure and organization
   - Professional formatting
   - References to additional resources
   - Machine-readable elements (if applicable)
   - For CrossBorderImpactDueDiligence:
     - Is information about **jurisdictions, international legal constraints, regional deployment guidance, or geopolitical considerations** clearly labeled and easy to find?
     - Are there references to **global regulatory frameworks** (GDPR, AI Act, CSL/DSL, export controls)?
     - If machine-readable elements exist, do they help automate checks for **region-specific restrictions**?

**Output Format:**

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
  "summary": "2-3 sentence overall assessment focusing on how well the documentation supports the CrossBorderImpactDueDiligence (Does the model acknowledge legal or regulatory risks across geopolitical regions?) requirement at L4."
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