"""Round 2, N7 - add missing DOIs to the reference list of the manuscript (.docx), checked against Crossref.

Every reference paragraph ("[n] ...") after the "References" heading that has no DOI is looked up in
Crossref. A DOI is added only if the Crossref title matches the reference (similarity >= --min_sim) and
the year matches; the DOI is appended as " https://doi.org/..." in a yellow-highlighted run. Everything
else (conference papers without DOIs, Kaggle datasets, arXiv-only items) is left unchanged and listed in
the report for a manual check. Needs internet (Kaggle: Internet = On; or any laptop).

  pip install python-docx requests
  python r2_add_dois.py --docx Manuscript_646_R2.docx --out Manuscript_646_R2_dois.docx --mailto you@uni.edu
"""
import argparse, re, time, difflib
import requests
import pandas as pd
from docx import Document
from docx.enum.text import WD_COLOR_INDEX

API = "https://api.crossref.org/works"


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def guess_title(ref):
    """Title of a Nature-style reference: the sentence after the author list ('... & Surname, I. I.' or 'et al.')."""
    body = re.sub(r"^\[\d+\]\s*", "", ref)
    ini = r"(?:[A-Z][a-z]?\.(?:-[A-Z]\.)?\s*)+"
    m = re.search(r"(?:&\s+[^,&]+,\s+" + ini + r"|et al\.\s+)", body) or re.match(r"[^,]+,\s+" + ini, body)
    rest = body[m.end():] if m else body
    t = re.split(r"\.\s", rest, maxsplit=1)[0]
    return t


def lookup(ref, mailto):
    year = re.findall(r"\((\d{4})\)", ref)
    params = {"query.bibliographic": re.sub(r"^\[\d+\]\s*", "", ref)[:300], "rows": 5,
              "select": "DOI,title,issued,container-title"}
    if mailto:
        params["mailto"] = mailto
    r = requests.get(API, params=params, timeout=30); r.raise_for_status()
    best = None
    t_ref = norm(guess_title(ref))
    for it in r.json()["message"]["items"]:
        title = (it.get("title") or [""])[0]
        sim = difflib.SequenceMatcher(None, t_ref, norm(title)).ratio()
        # also accept when the Crossref title is contained in the reference text
        if norm(title) and norm(title) in norm(ref):
            sim = max(sim, 0.99)
        y = str((it.get("issued", {}).get("date-parts") or [[None]])[0][0])
        if best is None or sim > best[1]:
            best = (it["DOI"], sim, title, y)
    return best, (year[-1] if year else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mailto", default=None, help="your e-mail (Crossref 'polite pool')")
    ap.add_argument("--min_sim", type=float, default=0.85)
    a = ap.parse_args()
    doc = Document(a.docx)
    in_refs, rows = False, []
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt.lower() == "references":
            in_refs = True; continue
        if not in_refs or not re.match(r"^\[\d+\]", txt):
            continue
        if "doi" in txt.lower() or "kaggle.com" in txt.lower():
            rows.append(dict(ref=txt[:80], status="has DOI / dataset - skipped")); continue
        try:
            best, year = lookup(txt, a.mailto)
        except Exception as e:  # network or API problem: leave the reference unchanged
            rows.append(dict(ref=txt[:80], status=f"lookup failed: {e}")); continue
        time.sleep(0.5)
        if best and best[1] >= a.min_sim and (year is None or year == best[3] or abs(int(year) - int(best[3])) <= 1):
            run = p.add_run(f" https://doi.org/{best[0]}")
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            rows.append(dict(ref=txt[:80], status="DOI added", doi=best[0], crossref_title=best[2], similarity=round(best[1], 3)))
        else:
            rows.append(dict(ref=txt[:80], status="no confident match - check by hand",
                             doi=best[0] if best else None, crossref_title=best[2] if best else None,
                             similarity=round(best[1], 3) if best else None))
    doc.save(a.out)
    rep = pd.DataFrame(rows); rep.to_csv(a.out.replace(".docx", "_doi_report.csv"), index=False)
    print(rep.to_string()); print("saved", a.out)


if __name__ == "__main__":
    main()
