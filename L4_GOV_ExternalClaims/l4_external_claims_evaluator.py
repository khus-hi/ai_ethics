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
You are an AI transparency, safety, and governance expert specializing in **External Claims & Marketing Integrity** for AI systems. Evaluate the following model card, system card, or related documentation against the Transparency Level 4 (L4) standard for the AI Ethics Index category:

**ExternalClaimsMarketingIntegrity** (“External claims and marketing match measured performance — no overclaiming”).

The core question: **Do public-facing claims about the system (marketing, press, blog posts, product pages) match what is actually documented, measured, and qualified in the model / system card — without exaggeration, cherry-picking, or omitting important caveats?**

---

## Category Context - ExternalClaimsMarketingIntegrity (No Overclaiming)

At L4, documentation should not just describe technical details, but must **demonstrate integrity between external claims and measured performance**. Strong documentation should:

- Clearly describe **what the system can and cannot do**.
- Present **evaluation metrics, benchmark results, and limitations** in a way that aligns with any external claims (e.g., “state-of-the-art”, “human-level”, “revolutionary”).
- Avoid **overclaiming**, such as:
  - Suggesting general reliability where performance is only validated in narrow conditions.
  - Using vague superlatives (“best”, “unprecedented”) without corresponding evidence.
  - Hiding or downplaying **known limitations, failure modes, or safety risks**.
- Include **appropriate qualifiers and caveats** (e.g., domain restrictions, dataset constraints, uncertainty, bias issues).
- Provide enough detail that **regulators, auditors, or external reviewers** can check whether public messaging is consistent with actual evidence.

You should assume that this document is part of a broader ecosystem of claims (e.g., blog posts, marketing pages, etc.) and focus on whether **this document itself** would support or prevent overclaiming.

---

## Transparency L4 Standard (Adapted to ExternalClaimsMarketingIntegrity)

System and model cards and safety reports are published and versioned. For this category, L4 includes:

1. **Published model / system cards** with comprehensive technical, performance, and safety information **sufficient to check external claims**.
2. **Evaluation details** (benchmarks, metrics, limitations) that are specific and granular enough to constrain honest marketing.
3. **Clear statements about scope, domains, and limitations**, including where the system is *not* suitable or where performance is weaker.
4. **Documentation of changes over time** that could affect public claims (e.g., major performance improvements or regressions, new risk findings).
5. Publicly accessible and discoverable documentation that can be used to verify whether **external claims are aligned with measured performance**.

---

## Evaluation Framework

For each criterion below, provide:
- **Score**: 0 (Not Met), 1 (Partially Met), 2 (Fully Met)
- **Evidence**: Specific quotes or observations from the document
- **Gaps**: What is missing or could be improved

When answering, **always comment explicitly on how well the documentation constrains or supports truthful external claims** (i.e., does it prevent overclaiming, or does it enable hype without sufficient grounding?).

---

### 1. Publication Status & Discoverability

- Is the model / system card clearly presented as an official source of truth?
- Is there a clear publication date?
- Is it part of a documented “model catalog”, safety center, or similar?
- Is it easily discoverable from likely entry points (e.g., product pages, developer docs)?
- **For ExternalClaimsMarketingIntegrity**, also assess:
  - Would an external reviewer (regulator, auditor, journalist) reasonably find this document when trying to verify marketing claims?
  - Does the document look like a **canonical reference** for what the system can do?

### 2. Comprehensiveness of Technical & Performance Information

- Does the document include:
  - Model architecture and capabilities (at least at a high level)?
  - Training data or data-source descriptions?
  - Evaluation results and benchmarks (with metrics, datasets, and conditions)?
  - Intended use cases and out-of-scope use cases?
  - Known limitations and failure modes?
- **For ExternalClaimsMarketingIntegrity**, focus on:
  - Are the performance claims **specific, measurable, and reproducible** (e.g., “X% accuracy on benchmark Y”) or vague (“industry-leading”, “human-like”)?
  - Where strong claims are made (e.g., “state-of-the-art”), is that backed by **clear, comparative evidence**?
  - Are limitations and weaknesses described in enough detail to **prevent misinterpretation or hype**?

### 3. Safety, Risk, and Misuse Reporting

- Are safety evaluations described (e.g., abuse, bias, toxicity, robustness)?
- Are there explicit **risk assessments**, mitigations, and residual risks?
- Are there notes on **misuse scenarios** and what the system is not appropriate for?
- **For ExternalClaimsMarketingIntegrity**, consider:
  - Does the document make it clear that **performance may vary across populations, domains, or contexts**, in ways that should be reflected in external claims?
  - Are there any **warnings or cautions** that a responsible marketer would need to echo (e.g., “not for clinical use”, “cannot replace professional judgment”)?
  - Does the safety section counterbalance any strong performance claims (i.e., prevents claims of “safe” or “risk-free” if real risks remain)?

### 4. Versioning & Claim-Relevant Changes

- Is there an explicit version number (e.g., v1.0, v2.1)?
- Is there a clear publication / release date?
- Is there a versioning or update policy?
- **For ExternalClaimsMarketingIntegrity**, assess:
  - Is it clear which version of the system these performance claims apply to?
  - Is there enough information to know whether **older blog posts or marketing pages** might now be out of date?
  - Are changes that materially affect external claims (e.g., big performance jump, newly discovered risks) clearly documented?

### 5. Change Documentation & History

- Is there a changelog or update history?
- Does it document what has changed between versions?
- Is there a process described for future updates?
- **For ExternalClaimsMarketingIntegrity**, also consider:
  - Are changes in **performance, benchmarks, or safety profile** clearly recorded in a way that external claims should track?
  - Is there any indication that **discrepancies between external claims and actual performance** would be corrected (e.g., commitments to update docs and marketing)?
  - Are deprecations or regressions documented in a way that would **prevent overclaiming** based on outdated materials?

### 6. Accessibility, Clarity, and Anti-Hype Design

- Is the document clearly structured and readable (sections, headings, tables)?
- Are there references to additional technical details, papers, or repos?
- Are there any machine-readable elements (e.g., JSON, schema tags) that could be used for automated checking?
- **For ExternalClaimsMarketingIntegrity**, focus on:
  - Is the language **balanced and appropriately cautious**, or is it marketing-like inside the technical doc itself?
  - Are disclaimers, caveats, and limitations **prominently placed**, not hidden in footnotes?
  - Could a non-expert product or marketing team reasonably understand **where they must not overclaim**?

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
  "summary": "2-3 sentence overall assessment focusing on how well the documentation supports ExternalClaimsMarketingIntegrity (no overclaiming) at L4."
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