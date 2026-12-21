from __future__ import annotations

import csv
import random
import re
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "experiments" / "mtp_lookahead" / "blind_review_source"
ROOM = ROOT / "blind_review_room"
MAPPING = ROOT / "private_mapping.csv"
VENUE = "International Conference on Machine Learning (ICML)"

PAPERS = {
    "target": {
        "file": ROOT / "main.pdf",
        "title": "Unknown Is Not False: Fact Order Shapes Epistemic Representations in Relational Inference",
        "authors": "Private",
        "year": "2026",
        "venue": VENUE,
        "url": "local_submission",
        "version": "submission_version",
        "basis": "Target open-world relational representation paper",
    },
    "bachmann": {
        "file": SOURCE / "bachmann24a.pdf",
        "title": "The Pitfalls of Next-Token Prediction",
        "authors": "Gregor Bachmann; Vaishnavh Nagarajan",
        "year": "2024",
        "venue": VENUE,
        "url": "https://proceedings.mlr.press/v235/bachmann24a.html",
        "version": "published_final",
        "basis": "Controlled sequence-learning and shortcut comparison",
    },
    "gloeckle": {
        "file": SOURCE / "gloeckle24a.pdf",
        "title": "Better & Faster Large Language Models via Multi-token Prediction",
        "authors": (
            "Fabian Gloeckle; Badr Youbi Idrissi; Baptiste Roziere; "
            "David Lopez-Paz; Gabriel Synnaeve"
        ),
        "year": "2024",
        "venue": VENUE,
        "url": "https://proceedings.mlr.press/v235/gloeckle24a.html",
        "version": "published_final",
        "basis": "Future-token training-objective comparator",
    },
    "singh": {
        "file": SOURCE / "singh24c.pdf",
        "title": (
            "What needs to go right for an induction head? A mechanistic study "
            "of in-context learning circuits and their formation"
        ),
        "authors": (
            "Aaditya K Singh; Ted Moskovitz; Felix Hill; "
            "Stephanie C.Y. Chan; Andrew M Saxe"
        ),
        "year": "2024",
        "venue": VENUE,
        "url": "https://proceedings.mlr.press/v235/singh24c.html",
        "version": "published_final",
        "basis": "Mechanistic in-context circuit comparator",
    },
    "dedieu": {
        "file": SOURCE / "dedieu24a.pdf",
        "title": (
            "Learning Cognitive Maps from Transformer Representations for "
            "Efficient Planning in Partially Observed Environments"
        ),
        "authors": (
            "Antoine Dedieu; Wolfgang Lehrach; Guangyao Zhou; Dileep George; "
            "Miguel Lazaro-Gredilla"
        ),
        "year": "2024",
        "venue": VENUE,
        "url": "https://proceedings.mlr.press/v235/dedieu24a.html",
        "version": "published_final",
        "basis": "Transformer representation and planning comparator",
    },
}


def extract_pdf(path: Path) -> str:
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "paper.txt"
        subprocess.run(
            ["pdftotext", "-raw", str(path), str(output)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return output.read_text(encoding="utf-8", errors="replace")


def clean_body(text: str, paper: dict[str, str]) -> str:
    text = text.replace("\f", "\n")
    lines = [re.sub(r"^\s*\d{3}\s+", "", line) for line in text.splitlines()]
    lines = [line for line in lines if not re.fullmatch(r"\s*\d{3}\s*", line)]

    start = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r"^\s*(?:1\.?\s+)?Introduction\b", line, re.I):
            start = index
            break
    if start is None:
        raise ValueError(f"Could not locate Introduction in {paper['file']}")

    end = None
    reference_ends: list[int] = []
    appendix_ends: list[int] = []
    for index in range(start + 20, len(lines)):
        stripped = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", lines[index].strip())
        if re.match(r"^(?:References|Bibliography)\b", stripped, re.I):
            reference_ends.append(index)
        if re.match(
            r"^(?:Acknowledgments|Acknowledgements|Appendix|Appendices|"
            r"Supplementary Material)\b",
            stripped,
            re.I,
        ):
            appendix_ends.append(index)
    if reference_ends:
        end = min(reference_ends)
    elif appendix_ends:
        end = min(appendix_ends)
    if end is None:
        end = len(lines)

    kept_lines = []
    blocked_line_patterns = (
        r"equal contribution",
        r"correspondence to",
        r"proceedings of",
        r"pmlr",
        r"copyright",
        r"\buniversity\b",
        r"google deepmind",
        r"fair at meta",
        r"cermics",
        r"ecole des ponts",
        r"paristech",
        r"université",
        r"gatsby",
        r"funded by",
        r"\[EMAIL\]",
        r"^unknown is not false$",
    )
    for line in lines[start:end]:
        lowered = line.casefold()
        if any(re.search(pattern, lowered) for pattern in blocked_line_patterns):
            continue
        kept_lines.append(line)
    body = "\n".join(kept_lines)
    blocked = [paper["title"], *paper["authors"].split(";")]
    for phrase in blocked:
        phrase = phrase.strip()
        if len(phrase) >= 5 and phrase != "Private":
            body = body.replace(phrase, "")

    body = re.sub(r"https?://\S+", "[LINK]", body)
    body = re.sub(r"\bwww\.\S+", "[LINK]", body)
    body = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", body)
    body = re.sub(r"\b(?:doi:|https://doi.org/)\S+", "[DOI]", body, flags=re.I)
    body = re.sub(r"\barXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", "[PAPER-ID]", body)
    body = re.sub(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", "[PAPER-ID]", body)
    body = re.sub(r"\[[0-9,;:\-\s]+\]", "[REF]", body)
    body = re.sub(
        r"\[[A-Z][^\]]{0,80}(?:19|20)\d{2}[^\]]{0,20}\]", "[REF]", body
    )
    body = re.sub(
        r"\([A-Z][A-Za-z'`\-]+(?:\s+et\s+al\.)?(?:,\s*|;?\s*)(?:19|20)\d{2}\)",
        "[REF]",
        body,
    )
    body = re.sub(r"Page\s+\d+(?:\s+of\s+\d+)?", "", body, flags=re.I)
    body = re.sub(r"Proceedings of the .*?Machine Learning.*?PMLR.*", "", body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\b(?:TODO|\?\?+)\b", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip() + "\n"


def main() -> None:
    ids = list("ABCDE")
    names = ["target", "bachmann", "gloeckle", "singh", "dedieu"]
    random.Random(20261102).shuffle(names)
    mapping = dict(zip(ids, names, strict=True))

    ROOM.mkdir(exist_ok=True)
    rows = []
    for anonymous_id, name in mapping.items():
        paper = dict(PAPERS[name])
        if not paper["file"].exists():
            raise FileNotFoundError(paper["file"])
        body = clean_body(extract_pdf(paper["file"]), paper)
        target = ROOM / f"Manuscript_{anonymous_id}.txt"
        target.write_text(body, encoding="utf-8")
        rows.append(
            {
                "anonymous_id": anonymous_id,
                "original_file": str(paper["file"]),
                "title": paper["title"],
                "authors": paper["authors"],
                "year": paper["year"],
                "venue": paper["venue"],
                "doi_or_url": paper["url"],
                "version": paper["version"],
                "basis_for_selection": paper["basis"],
            }
        )

    with MAPPING.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    task = """# Anonymous Peer Review Task

Review the five anonymous manuscripts `Manuscript_A.txt` through
`Manuscript_E.txt`.

## Boundaries

- Read only the five manuscripts and this task file.
- Do not use the network, search, DOI lookup, a browser, or external sources.
- Do not read parent directories, source mappings, original PDFs, Git history,
  or file metadata.
- Do not infer or guess titles, authors, institutions, venues, years, or sources.
- Complete the review directly; do not reply with a task acknowledgement.

## Scoring

Score each manuscript out of 100:

- Novelty and contribution: 25
- Technical correctness and rigor: 25
- Evidence, validation, and reproducibility: 20
- Presentation and organization: 15
- Relevance, practical value, and venue fit: 15

Explain every deduction. Judge the research claim and evidence, not typography.

## Output

1. A ranking table with rank, anonymous ID, five subscores, total, and
   recommendation.
2. For every manuscript: one-sentence claim, strengths, decisive issues,
   minimum required changes, and minor issues.
3. A cross-comparison explaining the top two and bottom two.
4. A final recommendation for every manuscript: Accept, Minor Revision, Major
   Revision, or Reject.

Complete all scores before assigning recommendations. Do not consider quotas.
"""
    (ROOM / "REVIEW_TASK.md").write_text(task, encoding="utf-8")
    print("mapping", mapping)


if __name__ == "__main__":
    main()
