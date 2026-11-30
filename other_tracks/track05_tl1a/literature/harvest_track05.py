#!/usr/bin/env python3
"""Harvest open TL1A / TNFSF15 literature, preprints, HuggingFace metadata, and public binder sequences.

Only retrieved records are written. Failed endpoints are logged and skipped.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path("/root/autodl-tmp/changjiang/other_tracks/track05_tl1a/literature")
PAPERS = ROOT / "papers"
RAW = ROOT / "raw"
STRUCT = ROOT / "structures"
HF_DIR = ROOT / "hf_datasets"
for p in (PAPERS, RAW, STRUCT, HF_DIR, RAW / "xml", RAW / "txt"):
    p.mkdir(parents=True, exist_ok=True)

UA = "changjiang-track05-tl1a-literature/1.0 (academic harvest; contact: local research)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA, "Accept": "application/json"})

LOG_PATH = RAW / "harvest.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def get(url: str, params=None, timeout=60, headers=None, allow_json=True, max_tries=4):
    last = None
    for i in range(max_tries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout, headers=headers)
            if r.status_code in (429, 502, 503, 504):
                time.sleep(2.0 * (i + 1))
                last = f"HTTP {r.status_code}"
                continue
            r.raise_for_status()
            if allow_json:
                return r
            return r
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET failed {url} :: {last}")


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Europe PMC
# ---------------------------------------------------------------------------

EPM_QUERIES = [
    (
        "tl1a_title",
        '(TITLE:"TL1A" OR TITLE:TNFSF15 OR TITLE:"TNF-like ligand 1A" OR TITLE:"TNF superfamily member 15")',
        400,
    ),
    (
        "tl1a_structure",
        '(TL1A OR TNFSF15 OR VEGI) AND (crystal OR "X-ray" OR "cryo-EM" OR cryoEM OR epitope OR glycosylation OR "DE loop" OR "DE-loop" OR "EF loop" OR homotrimeric OR homotrimer OR monomer) AND (structure OR receptor OR antibody OR nanobody OR DR3 OR DcR3)',
        300,
    ),
    (
        "tl1a_receptors",
        '(TL1A OR TNFSF15) AND (TNFRSF25 OR "death receptor 3" OR TNFRSF6B OR "decoy receptor 3" OR DcR3) AND (complex OR interface OR affinity OR crystal OR structure OR bind*)',
        250,
    ),
    (
        "clinical_binders",
        'tulisokibart OR PRA023 OR "MK-7240" OR duvakitug OR "TEV-48574" OR afimkibart OR "PF-06480605" OR "RVT-3101" OR RG6631 OR (C03V AND (TL1A OR nanobody OR VHH OR TNFSF15)) OR ("1D10" AND (TL1A OR TNFSF15))',
        400,
    ),
    (
        "vhh_tl1a",
        '(TL1A OR TNFSF15) AND (nanobody OR VHH OR "single-domain" OR "single domain antibody")',
        150,
    ),
    (
        "preprint_tl1a",
        'SRC:PPR AND (TL1A OR TNFSF15 OR tulisokibart OR duvakitug OR afimkibart OR PRA023 OR "PF-06480605" OR "RVT-3101" OR "TEV-48574" OR "MK-7240")',
        250,
    ),
    (
        "design_methods_2023_2026",
        '(BindCraft OR AlphaProteo OR BoltzGen OR RFdiffusion OR PXDesign OR ProteinBase OR Adaptyv) AND (binder OR minibinder OR "protein design" OR nanobody OR "de novo") AND FIRST_PDATE:[2023-01-01 TO 2026-12-31]',
        300,
    ),
    (
        "tnf_family_minibinder",
        '(minibinder OR "de novo binder" OR "de novo designed" OR "designed binder") AND (TNFSF15 OR TL1A OR TNFSF11 OR RANKL OR CD40LG OR CD40L OR FASLG OR "Fas ligand" OR "TNF superfamily" OR TNFA OR "TNF-alpha" OR TNFalpha)',
        200,
    ),
]


def _epmc_record(rec: dict, tag: str) -> dict:
    urls = []
    ftu = (rec.get("fullTextUrlList") or {}).get("fullTextUrl") or []
    if isinstance(ftu, dict):
        ftu = [ftu]
    for u in ftu:
        urls.append(
            {
                "url": u.get("url"),
                "documentStyle": u.get("documentStyle"),
                "availability": u.get("availability"),
                "availabilityCode": u.get("availabilityCode"),
                "site": u.get("site"),
            }
        )
    return {
        "id": rec.get("id"),
        "source": rec.get("source"),
        "pmid": rec.get("pmid"),
        "pmcid": rec.get("pmcid"),
        "doi": rec.get("doi"),
        "title": rec.get("title"),
        "authorString": rec.get("authorString"),
        "journalTitle": rec.get("journalTitle") or rec.get("bookOrReportDetails", {}).get("publisher"),
        "pubYear": rec.get("pubYear"),
        "pubType": rec.get("pubType"),
        "isOpenAccess": rec.get("isOpenAccess"),
        "citedByCount": rec.get("citedByCount"),
        "abstractText": rec.get("abstractText"),
        "license": rec.get("license"),
        "firstPublicationDate": rec.get("firstPublicationDate"),
        "fullTextUrls": urls,
        "query_tags": [tag],
    }


def epmc_search() -> list[dict]:
    out_path = RAW / "europepmc_records.json"
    if out_path.exists() and os.environ.get("HARVEST_FORCE") != "1":
        log(f"reuse {out_path}")
        return json.loads(out_path.read_text())
    merged: dict[str, dict] = {}
    for tag, query, limit in EPM_QUERIES:
        cursor = "*"
        got = 0
        hit_count = None
        while got < limit:
            page_size = min(100, limit - got)
            try:
                r = get(
                    "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params={
                        "query": query,
                        "format": "json",
                        "resultType": "core",
                        "pageSize": page_size,
                        "cursorMark": cursor,
                    },
                    timeout=90,
                )
                data = r.json()
            except Exception as e:
                log(f"EPM query failed {tag}: {e}")
                break
            hit_count = data.get("hitCount")
            results = (data.get("resultList") or {}).get("result") or []
            if not results:
                break
            for rec in results:
                item = _epmc_record(rec, tag)
                key = item.get("doi") or item.get("pmcid") or item.get("pmid") or f"{item.get('source')}:{item.get('id')}"
                if key in merged:
                    if tag not in merged[key]["query_tags"]:
                        merged[key]["query_tags"].append(tag)
                else:
                    merged[key] = item
                got += 1
                if got >= limit:
                    break
            cursor = data.get("nextCursorMark")
            if not cursor:
                break
            time.sleep(0.35)
        log(f"EPM {tag}: retrieved {got} / hitCount={hit_count}")
    records = list(merged.values())
    save_json(out_path, records)
    log(f"EuropePMC unique records: {len(records)}")
    return records


# ---------------------------------------------------------------------------
# Scoring and download
# ---------------------------------------------------------------------------

CLINICAL = [
    "tulisokibart",
    "pra023",
    "mk-7240",
    "duvakitug",
    "tev-48574",
    "afimkibart",
    "pf-06480605",
    "rvt-3101",
    "rg6631",
]
DESIGN = [
    "bindcraft",
    "alphaproteo",
    "boltzgen",
    "rfdiffusion",
    "pxdesign",
    "proteinbase",
    "adaptyv",
    "mosaic",
]


def score_record(rec: dict) -> int:
    title = (rec.get("title") or "").lower()
    abstract = (rec.get("abstractText") or "").lower()
    blob = title + "\n" + abstract
    s = 0
    tl1a_title = any(k in title for k in ["tl1a", "tnfsf15", "vegi", "tnf-like ligand", "tnf superfamily member 15"])
    tl1a = tl1a_title or any(k in blob for k in ["tl1a", "tnfsf15", "vegi"])
    if tl1a_title:
        s += 8
    elif tl1a:
        s += 4
    if any(n in title for n in CLINICAL):
        s += 8
    elif any(n in blob for n in CLINICAL):
        s += 5
    if "c03v" in blob and tl1a:
        s += 6
    if re.search(r"\b1d10\b", blob) and tl1a:
        s += 4
    struct_terms = [
        "crystal",
        "x-ray",
        "cryo-em",
        "epitope",
        "glycosyl",
        "de loop",
        "de-loop",
        "ef loop",
        "ef-loop",
        "homotrimer",
        "homotrimeric",
        "monomer",
        "nanobody",
        "vhh",
    ]
    if tl1a and any(k in blob for k in struct_terms):
        s += 4
    if tl1a and any(k in blob for k in ["dr3", "tnfrsf25", "dcr3", "tnfrsf6b", "decoy receptor 3", "death receptor 3"]):
        s += 3
    if any(n in title for n in DESIGN):
        s += 8
    elif any(n in blob for n in DESIGN):
        s += 3
    if any(k in blob for k in ["minibinder", "de novo binder", "de novo designed", "designed binder"]):
        s += 3
    if tl1a and any(k in blob for k in ["o95150"]):
        s += 4
    # Prefer mechanism / structure over purely epidemiological mentions.
    if tl1a and any(k in title for k in ["structure", "crystal", "epitope", "antibody", "nanobody", "receptor", "complex"]):
        s += 3
    return s


def safe_id(rec: dict) -> str:
    raw = rec.get("pmcid") or (rec.get("doi") or "") or (rec.get("pmid") or "") or rec.get("id") or "unknown"
    raw = str(raw)
    raw = raw.replace("/", "_").replace(":", "_")
    raw = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    return raw[:180]


def oa_pdf_url(rec: dict) -> str | None:
    for u in rec.get("fullTextUrls") or []:
        code = (u.get("availabilityCode") or "").upper()
        avail = (u.get("availability") or "").lower()
        style = (u.get("documentStyle") or "").lower()
        url = u.get("url") or ""
        if not url:
            continue
        openish = code in {"OA", "F"} or "open" in avail or "free" in avail
        if openish and ("pdf" in style or url.lower().endswith(".pdf") or "/pdf" in url.lower()):
            return url
    return None


def download_bytes(url: str, dest: Path, timeout=90, max_bytes=45_000_000, headers=None) -> bool:
    if dest.exists() and dest.stat().st_size > 200:
        return True
    req_headers = {"Accept": "*/*"}
    if headers:
        req_headers.update(headers)
    try:
        with SESSION.get(url, timeout=timeout, stream=True, headers=req_headers) as r:
            if r.status_code != 200:
                log(f"download HTTP {r.status_code} {url}")
                return False
            total = 0
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        log(f"download too large, skip {url}")
                        tmp.unlink(missing_ok=True)
                        return False
                    fh.write(chunk)
            # reject html error pages saved as xml/pdf
            head = tmp.read_bytes()[:200].lower()
            if dest.suffix == ".pdf" and not head.startswith(b"%pdf"):
                log(f"not a pdf, skip {url}")
                tmp.unlink(missing_ok=True)
                return False
            if dest.suffix == ".xml" and b"<html" in head and b"<article" not in head and b"<pmc" not in head:
                log(f"html not xml, skip {url}")
                tmp.unlink(missing_ok=True)
                return False
            tmp.replace(dest)
            return True
    except Exception as e:
        log(f"download error {url}: {e}")
        dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)
        return False


def epmc_xml(pmcid: str, dest: Path) -> bool:
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    return download_bytes(url, dest, timeout=90, headers={"Accept": "application/xml"})


def pmc_efetch_xml(pmcid: str, dest: Path) -> bool:
    num = str(pmcid).replace("PMC", "").replace("pmc", "")
    if not num.isdigit():
        return False
    if dest.exists() and dest.stat().st_size > 200:
        return True
    try:
        r = SESSION.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pmc", "id": num, "rettype": "xml", "retmode": "xml"},
            timeout=90,
            headers={"Accept": "application/xml, text/xml, */*"},
        )
        if r.status_code != 200 or len(r.content) < 500:
            log(f"pmc efetch HTTP {r.status_code} size={len(r.content)} {pmcid}")
            return False
        head = r.content[:300].lower()
        if b"<article" not in head and b"<!doctype article" not in head and b"<pmc-articleset" not in head:
            log(f"pmc efetch not article xml {pmcid}")
            return False
        dest.write_bytes(r.content)
        return True
    except Exception as e:
        log(f"pmc efetch error {pmcid}: {e}")
        return False


KEYWORD_RE = re.compile(
    r"tl1a|tnfsf15|trimer|monomer|de-?loop|ef-?loop|aa['′]?-?loop|glycosyl|asn\s*133|asn\s*229|"
    r"tulisokibart|pra023|mk-7240|duvakitug|tev-48574|afimkibart|pf-06480605|rvt-3101|rg6631|"
    r"c03v|nanobody|vhh|epitope|hydrophob|aggregat|hotspot|dr3|dcr3|tnfrsf25|tnfrsf6b|"
    r"bindcraft|alphaproteo|boltzgen|rfdiffusion|pxdesign|proteinbase|adaptyv|minibinder|"
    r"o95150|acid|ph\b|thermal",
    re.I,
)


def xml_to_text(xml_path: Path) -> str:
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return xml_path.read_text(encoding="utf-8", errors="ignore")[:400000]
    root = tree.getroot()
    chunks = []
    for el in root.iter():
        tag = el.tag.split("}")[-1].lower()
        if tag in {"abstract", "body"}:
            chunks.append(re.sub(r"\s+", " ", "".join(el.itertext())).strip())
    if not chunks:
        chunks.append(re.sub(r"\s+", " ", "".join(root.itertext()))[:250000])
    return "\n".join(chunks)


def snippets_from_text(text: str, limit=60) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    hits = []
    for sent in parts:
        if len(sent) < 40:
            continue
        if KEYWORD_RE.search(sent):
            hits.append(sent[:700])
        if len(hits) >= limit:
            break
    return hits


def download_papers(records: list[dict]) -> list[dict]:
    ranked = []
    for rec in records:
        rec["relevance_score"] = score_record(rec)
        ranked.append(rec)
    ranked.sort(key=lambda r: (-r["relevance_score"], -(r.get("citedByCount") or 0)))
    save_json(RAW / "europepmc_scored.json", ranked)

    downloaded = 0
    cap = 180
    snippet_rows = []
    for rec in ranked:
        sid = safe_id(rec)
        rec["paper_id"] = sid
        score = rec["relevance_score"]
        want = score >= 9
        # Always keep very specific structural / drug / design titles even at slightly lower score.
        title_l = (rec.get("title") or "").lower()
        if any(n in title_l for n in CLINICAL + DESIGN + ["tl1a", "tnfsf15", "crystal structure"]):
            if score >= 8:
                want = True
        if not want or downloaded >= cap:
            rec["fulltext_status"] = "not_downloaded"
            rec["fulltext_file"] = ""
            continue
        oa = rec.get("isOpenAccess") == "Y"
        pmcid = rec.get("pmcid")
        got = False
        if oa and pmcid:
            xml_dest = PAPERS / f"{sid}.xml"
            txt_path = RAW / "txt" / f"{sid}.txt"
            ok = xml_dest.exists() and xml_dest.stat().st_size > 200
            if not ok:
                ok = epmc_xml(pmcid, xml_dest)
            if not ok:
                time.sleep(0.35)
                ok = pmc_efetch_xml(pmcid, xml_dest)
            if ok:
                rec["fulltext_status"] = "xml"
                rec["fulltext_file"] = str(xml_dest.relative_to(ROOT))
                if txt_path.exists() and txt_path.stat().st_size > 100:
                    text = txt_path.read_text(encoding="utf-8", errors="ignore")
                else:
                    text = xml_to_text(xml_dest)
                    txt_path.write_text(text, encoding="utf-8")
                for snip in snippets_from_text(text):
                    snippet_rows.append({"paper_id": sid, "doi": rec.get("doi"), "pmcid": pmcid, "sentence": snip})
                got = True
                downloaded += 1
                if downloaded <= 3 or downloaded % 20 == 0:
                    log(f"xml ok {downloaded}: {pmcid} {(rec.get('title') or '')[:80]}")
                time.sleep(0.2)
        if not got:
            rec["fulltext_status"] = "no_open_fulltext"
            rec["fulltext_file"] = ""
    # write snippets
    with (RAW / "snippets.jsonl").open("w", encoding="utf-8") as fh:
        for row in snippet_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(f"downloaded full texts: {downloaded}; snippets: {len(snippet_rows)}")
    return ranked


# ---------------------------------------------------------------------------
# arXiv + bioRxiv/medRxiv confirmation
# ---------------------------------------------------------------------------

def arxiv_search() -> list[dict]:
    out_path = RAW / "arxiv_records.json"
    queries = [
        'all:"TL1A" OR all:TNFSF15 OR all:"TNF-like ligand 1A"',
        'all:BindCraft OR all:AlphaProteo OR all:BoltzGen OR all:PXDesign OR all:RFdiffusion',
        'all:minibinder AND (all:TNF OR all:nanobody OR all:TL1A)',
        'all:Adaptyv OR all:ProteinBase',
    ]
    ns = {"a": "http://www.w3.org/2005/Atom"}
    rows = []
    seen = set()
    for q in queries:
        start = 0
        while start < 80:
            try:
                r = get(
                    "https://export.arxiv.org/api/query",
                    params={"search_query": q, "start": start, "max_results": 40},
                    timeout=60,
                    allow_json=False,
                )
            except Exception as e:
                log(f"arxiv failed: {e}")
                break
            try:
                root = ET.fromstring(r.text)
            except ET.ParseError as e:
                log(f"arxiv parse error: {e}")
                break
            entries = root.findall("a:entry", ns)
            if not entries:
                break
            for ent in entries:
                title = "".join(ent.findtext("a:title", default="", namespaces=ns).split())
                summary = "".join(ent.findtext("a:summary", default="", namespaces=ns).split())
                aid = ent.findtext("a:id", default="", namespaces=ns)
                published = ent.findtext("a:published", default="", namespaces=ns)
                authors = [a.findtext("a:name", default="", namespaces=ns) for a in ent.findall("a:author", ns)]
                pdf = ""
                for link in ent.findall("a:link", ns):
                    if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                        pdf = link.attrib.get("href", "")
                key = aid
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "arxiv_id": aid,
                        "title": title,
                        "summary": summary,
                        "published": published,
                        "authors": authors,
                        "pdf": pdf,
                        "query": q,
                    }
                )
            start += 40
            time.sleep(3.0)  # arXiv asks for ~3s between requests
        log(f"arxiv query done, cumulative {len(rows)}")
    save_json(out_path, rows)
    # download relevant pdfs
    n = 0
    for rec in rows:
        blob = (rec["title"] + " " + rec["summary"]).lower()
        relevant = any(
            k in blob
            for k in [
                "tl1a",
                "tnfsf15",
                "bindcraft",
                "alphaproteo",
                "boltzgen",
                "rfdiffusion",
                "pxdesign",
                "proteinbase",
                "adaptyv",
                "minibinder",
                "tnf",
            ]
        )
        if not relevant or not rec.get("pdf") or n >= 30:
            rec["fulltext_file"] = ""
            continue
        sid = "arxiv_" + rec["arxiv_id"].rstrip("/").split("/")[-1]
        dest = PAPERS / f"{sid}.pdf"
        if download_bytes(rec["pdf"], dest):
            rec["fulltext_file"] = str(dest.relative_to(ROOT))
            n += 1
            # pdftotext later in batch
        time.sleep(1.0)
    save_json(out_path, rows)
    log(f"arxiv records {len(rows)}, pdfs {n}")
    return rows


def biorxiv_details_for_dois(records: list[dict]) -> list[dict]:
    """Confirm bioRxiv/medRxiv DOIs via the official content API and pull PDFs when open."""
    dois = []
    for rec in records:
        doi = (rec.get("doi") or "").lower()
        if doi.startswith("10.1101/"):
            dois.append((doi, rec))
    log(f"preprint DOIs to confirm: {len(dois)}")
    confirmed = []
    n_pdf = 0
    for doi, rec in dois:
        if rec.get("relevance_score", 0) < 8 and rec.get("fulltext_status") == "not_downloaded":
            continue
        # already have xml
        if rec.get("fulltext_status") == "xml":
            continue
        server_hits = []
        for server in ("biorxiv", "medrxiv"):
            url = f"https://api.biorxiv.org/details/{server}/{doi}"
            try:
                r = get(url, timeout=45)
                data = r.json()
            except Exception as e:
                log(f"{server} details failed {doi}: {e}")
                continue
            coll = data.get("collection") or []
            if coll and "error" not in (coll[0] if isinstance(coll[0], dict) else {}):
                # API returns a message dict on failure sometimes
                if isinstance(coll[0], dict) and coll[0].get("title"):
                    server_hits.append((server, coll))
            time.sleep(0.4)
        if not server_hits:
            continue
        server, coll = server_hits[0]
        latest = max(coll, key=lambda c: int(c.get("version") or 0))
        version = latest.get("version") or "1"
        pdf_url = f"https://www.{server}.org/content/{doi}v{version}.full.pdf"
        entry = {
            "doi": doi,
            "server": server,
            "version": version,
            "title": latest.get("title"),
            "authors": latest.get("authors"),
            "abstract": latest.get("abstract"),
            "date": latest.get("date"),
            "category": latest.get("category"),
            "pdf_url": pdf_url,
            "paper_id": rec.get("paper_id"),
        }
        if rec.get("fulltext_status") in {None, "", "not_downloaded", "no_open_fulltext"} and n_pdf < 40:
            sid = rec.get("paper_id") or safe_id(rec)
            dest = PAPERS / f"{sid}.pdf"
            if download_bytes(pdf_url, dest):
                entry["fulltext_file"] = str(dest.relative_to(ROOT))
                rec["fulltext_status"] = "pdf"
                rec["fulltext_file"] = entry["fulltext_file"]
                n_pdf += 1
            else:
                entry["fulltext_file"] = ""
        confirmed.append(entry)
    save_json(RAW / "biorxiv_medrxiv_details.json", confirmed)
    log(f"biorxiv/medrxiv confirmed {len(confirmed)}, pdfs {n_pdf}")
    return confirmed


def pdftotext_batch() -> None:
    import shutil

    if not shutil.which("pdftotext"):
        log("pdftotext not installed; skip text extraction from PDFs")
        return
    import subprocess

    n = 0
    extra_snips = []
    for pdf in PAPERS.glob("*.pdf"):
        txt = RAW / "txt" / (pdf.stem + ".txt")
        if txt.exists() and txt.stat().st_size > 100:
            continue
        try:
            subprocess.run(
                ["pdftotext", "-layout", "-q", str(pdf), str(txt)],
                check=False,
                timeout=120,
            )
        except Exception as e:
            log(f"pdftotext {pdf.name}: {e}")
            continue
        if txt.exists() and txt.stat().st_size > 100:
            n += 1
            text = txt.read_text(encoding="utf-8", errors="ignore")
            for snip in snippets_from_text(text, limit=40):
                extra_snips.append({"paper_id": pdf.stem, "doi": "", "pmcid": "", "sentence": snip, "source": "pdf"})
    if extra_snips:
        with (RAW / "snippets.jsonl").open("a", encoding="utf-8") as fh:
            for row in extra_snips:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(f"pdftotext extracted {n} files, extra snippets {len(extra_snips)}")


# ---------------------------------------------------------------------------
# PubMed E-utilities (protein + pubmed id check)
# ---------------------------------------------------------------------------

def ncbi_esearch(db: str, term: str, retmax: int = 50) -> dict:
    r = get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": db, "term": term, "retmode": "json", "retmax": retmax},
        timeout=45,
    )
    time.sleep(0.4)
    return r.json()


def ncbi_protein_harvest() -> list[dict]:
    terms = [
        "tulisokibart",
        "PRA023 AND (antibody OR immunoglobulin OR heavy OR light OR Fab)",
        "MK-7240 AND (antibody OR immunoglobulin OR TNFSF15 OR TL1A)",
        "duvakitug",
        "TEV-48574",
        "afimkibart",
        "PF-06480605 AND (antibody OR immunoglobulin OR TL1A OR TNFSF15)",
        "RVT-3101 AND (antibody OR immunoglobulin OR TL1A OR TNFSF15)",
        "RG6631 AND (antibody OR TL1A OR TNFSF15 OR immunoglobulin)",
        "C03V AND (nanobody OR VHH OR TL1A OR TNFSF15)",
        "1D10 AND (TL1A OR TNFSF15) AND (antibody OR nanobody OR immunoglobulin)",
        "TNFSF15 AND (nanobody OR VHH OR scFv OR Fab)",
        "TL1A AND (nanobody OR VHH) AND (100:200[SLEN])",
        '"de novo" AND (TNFSF15 OR TL1A OR TNFSF11 OR CD40LG OR FASLG) AND binder',
    ]
    search_dump = {}
    ids = {}
    for term in terms:
        try:
            data = ncbi_esearch("protein", term, retmax=40)
        except Exception as e:
            log(f"protein esearch failed {term}: {e}")
            search_dump[term] = {"error": str(e)}
            continue
        idlist = ((data.get("esearchresult") or {}).get("idlist")) or []
        count = (data.get("esearchresult") or {}).get("count")
        search_dump[term] = {"count": count, "ids": idlist}
        for i in idlist:
            ids.setdefault(i, []).append(term)
        log(f"protein '{term}': count={count} fetched_ids={len(idlist)}")
    save_json(RAW / "ncbi_protein_esearch.json", search_dump)

    # esummary in batches
    all_ids = list(ids)
    summaries = {}
    for i in range(0, len(all_ids), 80):
        batch = all_ids[i : i + 80]
        if not batch:
            continue
        try:
            r = get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                params={"db": "protein", "id": ",".join(batch), "retmode": "json"},
                timeout=60,
            )
            data = r.json().get("result") or {}
        except Exception as e:
            log(f"esummary failed: {e}")
            continue
        for pid in batch:
            if pid in data:
                summaries[pid] = {
                    "uid": pid,
                    "title": data[pid].get("title"),
                    "slen": data[pid].get("slen"),
                    "organism": (data[pid].get("organism") or {}).get("scientificname")
                    if isinstance(data[pid].get("organism"), dict)
                    else data[pid].get("organism"),
                    "extra": data[pid].get("extra"),
                    "accessionversion": data[pid].get("accessionversion"),
                    "queries": ids[pid],
                }
        time.sleep(0.4)
    save_json(RAW / "ncbi_protein_summaries.json", summaries)

    # fetch fasta for plausible lengths
    candidates = []
    for pid, meta in summaries.items():
        try:
            slen = int(meta.get("slen") or 0)
        except ValueError:
            slen = 0
        title = (meta.get("title") or "").lower()
        if slen < 60 or slen > 800:
            continue
        interesting = any(
            k in title
            for k in [
                "tl1a",
                "tnfsf15",
                "tulisokibart",
                "pra023",
                "duvakitug",
                "tev-48574",
                "afimkibart",
                "pf-06480605",
                "rvt-3101",
                "nanobody",
                "vhh",
                "immunoglobulin",
                "heavy chain",
                "light chain",
                "antibody",
                "variable",
                "binder",
                "minibinder",
                "scfv",
                "fab",
            ]
        )
        if not interesting:
            continue
        try:
            r = get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "protein", "id": pid, "rettype": "fasta", "retmode": "text"},
                timeout=45,
                allow_json=False,
            )
            fasta = r.text.strip()
        except Exception as e:
            log(f"efetch {pid} failed: {e}")
            continue
        lines = fasta.splitlines()
        header = lines[0] if lines else ""
        seq = "".join(lines[1:]).replace(" ", "").upper()
        seq = re.sub(r"[^A-Z]", "", seq)
        candidates.append(
            {
                "uid": pid,
                "accession": meta.get("accessionversion"),
                "title": meta.get("title"),
                "slen": slen,
                "organism": meta.get("organism"),
                "queries": meta.get("queries"),
                "header": header,
                "sequence": seq,
            }
        )
        time.sleep(0.35)
    save_json(RAW / "ncbi_protein_candidates.json", candidates)
    log(f"ncbi protein candidates: {len(candidates)}")

    # pubmed id snapshot for the key clinical / structure queries
    pubmed_terms = [
        "TL1A[Title] AND (structure OR crystal OR epitope OR trimer)",
        "tulisokibart OR PRA023 OR MK-7240",
        "duvakitug OR TEV-48574",
        "afimkibart OR PF-06480605 OR RVT-3101",
        "BindCraft OR AlphaProteo OR BoltzGen",
    ]
    pubmed_dump = {}
    for term in pubmed_terms:
        try:
            data = ncbi_esearch("pubmed", term, retmax=100)
            er = data.get("esearchresult") or {}
            pubmed_dump[term] = {"count": er.get("count"), "ids": er.get("idlist")}
            log(f"pubmed '{term}': count={er.get('count')}")
        except Exception as e:
            pubmed_dump[term] = {"error": str(e)}
            log(f"pubmed failed {term}: {e}")
    save_json(RAW / "ncbi_pubmed_esearch.json", pubmed_dump)
    return candidates


# ---------------------------------------------------------------------------
# UniProt
# ---------------------------------------------------------------------------

def uniprot_fetch() -> dict:
    queries = {
        "TNFSF15": "gene_exact:TNFSF15 AND organism_id:9606 AND reviewed:true",
        "TNFRSF25": "gene_exact:TNFRSF25 AND organism_id:9606 AND reviewed:true",
        "TNFRSF6B": "gene_exact:TNFRSF6B AND organism_id:9606 AND reviewed:true",
        "TNF": "gene_exact:TNF AND organism_id:9606 AND reviewed:true",
        "CD40LG": "gene_exact:CD40LG AND organism_id:9606 AND reviewed:true",
        "TNFSF11": "gene_exact:TNFSF11 AND organism_id:9606 AND reviewed:true",
        "FASLG": "gene_exact:FASLG AND organism_id:9606 AND reviewed:true",
    }
    found = {}
    for name, q in queries.items():
        try:
            r = get(
                "https://rest.uniprot.org/uniprotkb/search",
                params={"query": q, "format": "json", "size": 5},
                timeout=60,
            )
            data = r.json()
        except Exception as e:
            log(f"uniprot search {name} failed: {e}")
            continue
        results = data.get("results") or []
        if not results:
            log(f"uniprot {name}: no hit")
            continue
        acc = results[0]["primaryAccession"]
        try:
            full = get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=60).json()
        except Exception as e:
            log(f"uniprot entry {acc} failed: {e}")
            continue
        seq = (full.get("sequence") or {}).get("value") or ""
        features = []
        for f in full.get("features") or []:
            loc = f.get("location") or {}
            start = (loc.get("start") or {}).get("value")
            end = (loc.get("end") or {}).get("value")
            features.append(
                {
                    "type": f.get("type"),
                    "description": (f.get("description") or ""),
                    "start": start,
                    "end": end,
                    "ligand": (f.get("ligand") or {}).get("name") if isinstance(f.get("ligand"), dict) else None,
                }
            )
        genes = []
        for g in full.get("genes") or []:
            if g.get("geneName"):
                genes.append(g["geneName"].get("value"))
        protein_name = (
            ((full.get("proteinDescription") or {}).get("recommendedName") or {}).get("fullName") or {}
        ).get("value")
        found[name] = {
            "accession": acc,
            "protein_name": protein_name,
            "genes": genes,
            "length": (full.get("sequence") or {}).get("length"),
            "sequence": seq,
            "features": features,
            "entry_url": f"https://www.uniprot.org/uniprotkb/{acc}/entry",
        }
        save_json(RAW / f"uniprot_{acc}.json", full)
        log(f"uniprot {name} -> {acc} len={len(seq)} {protein_name}")
        time.sleep(0.3)
    save_json(RAW / "uniprot_curated.json", found)
    return found


def ecd_spans(features: list[dict]) -> list[tuple[int, int, str]]:
    spans = []
    for f in features:
        desc = (f.get("description") or "").lower()
        ftype = f.get("type") or ""
        start, end = f.get("start"), f.get("end")
        if not start or not end:
            continue
        if ftype == "Topological domain" and "extracellular" in desc:
            spans.append((int(start), int(end), desc))
        elif ftype == "Domain" and "extracellular" in desc:
            spans.append((int(start), int(end), desc))
        elif ftype == "Region" and desc.strip() in {"extracellular", "extracellular region"}:
            spans.append((int(start), int(end), desc))
    # unique
    uniq = []
    seen = set()
    for s in spans:
        if (s[0], s[1]) in seen:
            continue
        seen.add((s[0], s[1]))
        uniq.append(s)
    return uniq


# ---------------------------------------------------------------------------
# RCSB
# ---------------------------------------------------------------------------

def rcsb_search(query: dict) -> list[str]:
    r = SESSION.post(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        json=query,
        timeout=60,
        headers={"User-Agent": UA, "Content-Type": "application/json"},
    )
    if r.status_code == 204:
        return []
    r.raise_for_status()
    data = r.json()
    ids = []
    for hit in data.get("result_set") or []:
        ids.append(hit.get("identifier"))
    return [i for i in ids if i]


def rcsb_harvest(uniprot: dict) -> dict:
    searches = {}
    accessions = [v["accession"] for v in uniprot.values() if v.get("accession")]
    # TL1A plus TNF-family ligands, to find complexes and designed binders
    for acc in accessions:
        q = {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                    "operator": "exact_match",
                    "value": acc,
                },
            },
            "return_type": "entry",
            "request_options": {"paginate": {"start": 0, "rows": 200}, "results_content_type": ["experimental"]},
        }
        try:
            ids = rcsb_search(q)
        except Exception as e:
            log(f"RCSB uniprot {acc} failed: {e}")
            ids = []
        searches[f"uniprot:{acc}"] = ids
        log(f"RCSB uniprot {acc}: {len(ids)} entries {ids[:20]}")
        time.sleep(0.3)
    full_text_terms = [
        "TNFSF15",
        "TL1A cytokine",
        "tulisokibart",
        "PRA023",
        "TEV-48574",
        "PF-06480605",
        "RVT-3101",
        "minibinder TNF",
        "de novo binder TNF",
    ]
    for term in full_text_terms:
        q = {
            "query": {"type": "terminal", "service": "full_text", "parameters": {"value": term}},
            "return_type": "entry",
            "request_options": {"paginate": {"start": 0, "rows": 40}},
        }
        try:
            ids = rcsb_search(q)
        except Exception as e:
            log(f"RCSB fulltext '{term}' failed: {e}")
            ids = []
        searches[f"fulltext:{term}"] = ids
        log(f"RCSB fulltext '{term}': {len(ids)}")
        time.sleep(0.3)
    save_json(RAW / "rcsb_search.json", searches)

    # Entries to expand: anything linked to TL1A accession, plus full-text TL1A terms.
    tl1a_acc = (uniprot.get("TNFSF15") or {}).get("accession")
    pdb_ids = set(searches.get(f"uniprot:{tl1a_acc}", []))
    for term in ("TNFSF15", "TL1A cytokine", "tulisokibart", "PRA023", "TEV-48574", "PF-06480605", "RVT-3101"):
        pdb_ids.update(searches.get(f"fulltext:{term}", []))
    # TNF-family entries are numerous; only pull those whose full-text search suggests a designed binder.
    for term in ("minibinder TNF", "de novo binder TNF"):
        pdb_ids.update(searches.get(f"fulltext:{term}", []))

    entities = {}
    for pdb in sorted(pdb_ids):
        try:
            entry = get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}", timeout=45).json()
        except Exception as e:
            log(f"RCSB entry {pdb} failed: {e}")
            continue
        polymer_ids = ((entry.get("rcsb_entry_container_identifiers") or {}).get("polymer_entity_ids")) or []
        citation = entry.get("rcsb_primary_citation") or {}
        ent_rows = []
        for eid in polymer_ids:
            try:
                ent = get(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/{eid}", timeout=45).json()
            except Exception as e:
                log(f"entity {pdb}_{eid} failed: {e}")
                continue
            poly = ent.get("entity_poly") or {}
            seq = poly.get("pdbx_seq_one_letter_code_can") or poly.get("pdbx_seq_one_letter_code") or ""
            seq = re.sub(r"\s+", "", seq)
            seq = re.sub(r"\([A-Z0-9]+\)", "X", seq)
            ident = ent.get("rcsb_polymer_entity_container_identifiers") or {}
            desc = (ent.get("rcsb_polymer_entity") or {}).get("pdbx_description")
            ent_rows.append(
                {
                    "entity_id": eid,
                    "description": desc,
                    "sequence": seq,
                    "length": len(seq),
                    "auth_asym_ids": ident.get("auth_asym_ids"),
                    "uniprot_ids": ident.get("uniprot_ids"),
                    "reference_sequence_identifiers": ident.get("reference_sequence_identifiers"),
                    "type": poly.get("type"),
                }
            )
            time.sleep(0.15)
        entities[pdb] = {
            "title": (entry.get("struct") or {}).get("title"),
            "citation": {
                "title": citation.get("title"),
                "journal": citation.get("journal_abbrev") or citation.get("journal_volume"),
                "year": citation.get("year"),
                "doi": citation.get("pdbx_database_id_DOI"),
                "pmid": citation.get("pdbx_database_id_PubMed"),
            },
            "experimental_method": (entry.get("rcsb_entry_info") or {}).get("experimental_method"),
            "resolution": (entry.get("rcsb_entry_info") or {}).get("resolution_combined"),
            "polymer_composition": (entry.get("rcsb_entry_info") or {}).get("polymer_composition"),
            "entities": ent_rows,
        }
        # download mmcif for TL1A-containing entries only
        if tl1a_acc and any((e.get("uniprot_ids") or []) and tl1a_acc in (e.get("uniprot_ids") or []) for e in ent_rows):
            cif = STRUCT / f"{pdb}.cif"
            download_bytes(f"https://files.rcsb.org/download/{pdb}.cif", cif, timeout=90, max_bytes=80_000_000)
        elif any("tnfsf15" in (e.get("description") or "").lower() or "tl1a" in (e.get("description") or "").lower() for e in ent_rows):
            cif = STRUCT / f"{pdb}.cif"
            download_bytes(f"https://files.rcsb.org/download/{pdb}.cif", cif, timeout=90, max_bytes=80_000_000)
        log(f"RCSB expanded {pdb}: {len(ent_rows)} entities | {(entry.get('struct') or {}).get('title')}")
        time.sleep(0.2)
    save_json(RAW / "rcsb_entries.json", entities)
    return {"searches": searches, "entries": entities, "tl1a_acc": tl1a_acc}


# ---------------------------------------------------------------------------
# HuggingFace + GitHub
# ---------------------------------------------------------------------------

HF_SEARCHES = [
    "TL1A",
    "TNFSF15",
    "nanobody",
    "vhh",
    "sabdab",
    "minibinder",
    "bindcraft",
    "boltzgen",
    "alphaproteo",
    "pxdesign",
    "proteinbase",
    "adaptyv",
    "O95150",
    "ablang",
    "antiberta",
    "iglm",
]


def hf_harvest() -> dict:
    catalog = {"datasets": {}, "models": {}}
    for q in HF_SEARCHES:
        for kind, base in (("datasets", "https://huggingface.co/api/datasets"), ("models", "https://huggingface.co/api/models")):
            try:
                r = get(base, params={"search": q, "limit": 30}, timeout=45)
                rows = r.json()
            except Exception as e:
                log(f"HF {kind} '{q}' failed: {e}")
                rows = [{"error": str(e)}]
            if not isinstance(rows, list):
                rows = [{"raw_type": str(type(rows)), "text": str(rows)[:500]}]
            slim = []
            for row in rows[:30]:
                if not isinstance(row, dict):
                    continue
                slim.append(
                    {
                        "id": row.get("id") or row.get("modelId"),
                        "author": row.get("author"),
                        "downloads": row.get("downloads"),
                        "likes": row.get("likes"),
                        "lastModified": row.get("lastModified"),
                        "pipeline_tag": row.get("pipeline_tag"),
                        "tags": (row.get("tags") or [])[:25],
                        "private": row.get("private"),
                    }
                )
            catalog[kind].setdefault(q, slim)
            log(f"HF {kind} '{q}': {len(slim)}")
            time.sleep(0.25)
    save_json(RAW / "hf_search.json", catalog)

    # Download small metadata files from repos whose id/name matches a focused keyword.
    focus_tokens = (
        "tl1a",
        "tnfsf15",
        "nanobody",
        "vhh",
        "sabdab",
        "minibinder",
        "bindcraft",
        "boltzgen",
        "alphaproteo",
        "pxdesign",
        "proteinbase",
        "adaptyv",
        "oas",
        "ablang",
        "antiberta",
    )
    repo_ids = []
    for q, rows in catalog["datasets"].items():
        for row in rows:
            rid = row.get("id")
            if not rid:
                continue
            low = rid.lower()
            if any(t in low for t in focus_tokens) or any(t in q.lower() for t in ("tl1a", "tnfsf15", "vhh", "nanobody", "bindcraft", "minibinder", "sabdab")):
                repo_ids.append(rid)
    # unique preserve order
    seen = set()
    repo_ids = [r for r in repo_ids if not (r in seen or seen.add(r))]
    repo_ids = repo_ids[:40]
    downloaded_files = []
    for rid in repo_ids:
        try:
            r = get(f"https://huggingface.co/api/datasets/{rid}", timeout=45)
            info = r.json()
        except Exception as e:
            log(f"HF dataset info {rid} failed: {e}")
            continue
        card = (info.get("cardData") or {})
        siblings = info.get("siblings") or []
        meta = {
            "id": rid,
            "description": (info.get("description") or "")[:2000],
            "cardData": card if isinstance(card, dict) else {},
            "downloads": info.get("downloads"),
            "likes": info.get("likes"),
            "tags": info.get("tags"),
            "files": [
                {"rfilename": s.get("rfilename"), "size": s.get("size")}
                for s in siblings
                if isinstance(s, dict)
            ],
        }
        save_json(HF_DIR / (rid.replace("/", "__") + ".meta.json"), meta)
        # README
        readme_url = f"https://huggingface.co/datasets/{rid}/resolve/main/README.md"
        readme_dest = HF_DIR / (rid.replace("/", "__") + ".README.md")
        try:
            download_bytes(readme_url, readme_dest, timeout=45, max_bytes=2_000_000)
        except Exception:
            pass
        n_files = 0
        for s in siblings:
            if not isinstance(s, dict):
                continue
            name = s.get("rfilename") or ""
            size = s.get("size")
            low = name.lower()
            if any(low.endswith(ext) for ext in (".safetensors", ".bin", ".pt", ".ckpt", ".gguf", ".onnx", ".msgpack", ".parquet")):
                continue
            if not any(low.endswith(ext) for ext in (".csv", ".tsv", ".txt", ".fasta", ".fa", ".json", ".pdb", ".cif", ".md", ".yaml", ".yml")):
                continue
            if size is None or size > 20_000_000:
                continue
            # skip bulky generic readmes already saved; allow data files
            if low.endswith(".md") and "readme" in low:
                continue
            dest = HF_DIR / rid.replace("/", "__") / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{rid}/resolve/main/{quote(name)}"
            if download_bytes(url, dest, timeout=90, max_bytes=20_000_000):
                downloaded_files.append({"repo": rid, "file": name, "size": size, "path": str(dest.relative_to(ROOT))})
                n_files += 1
            if n_files >= 12:
                break
            time.sleep(0.2)
        log(f"HF repo {rid}: listed {len(siblings)} files, downloaded {n_files}")
        time.sleep(0.3)
    save_json(RAW / "hf_downloaded_files.json", downloaded_files)
    return catalog


def github_search() -> dict:
    queries = [
        "TL1A TNFSF15",
        "TL1A binder",
        "TNFSF15 structure",
        "bindcraft",
        "boltzgen",
        "alphaproteo",
        "pxdesign protein",
        "proteinbase adaptyv",
        "nanobody VHH dataset",
        "sabdab nanobody",
        "minibinder TNF",
    ]
    out = {}
    for q in queries:
        try:
            r = get(
                "https://api.github.com/search/repositories",
                params={"q": q, "per_page": 10, "sort": "stars"},
                timeout=45,
                headers={"Accept": "application/vnd.github+json"},
            )
            data = r.json()
        except Exception as e:
            log(f"github '{q}' failed: {e}")
            out[q] = {"error": str(e)}
            time.sleep(3)
            continue
        items = []
        for it in (data.get("items") or [])[:10]:
            items.append(
                {
                    "full_name": it.get("full_name"),
                    "html_url": it.get("html_url"),
                    "description": it.get("description"),
                    "stargazers_count": it.get("stargazers_count"),
                    "updated_at": it.get("updated_at"),
                    "license": (it.get("license") or {}).get("spdx_id") if isinstance(it.get("license"), dict) else None,
                }
            )
        out[q] = {"total_count": data.get("total_count"), "items": items}
        log(f"github '{q}': total={data.get('total_count')} shown={len(items)}")
        time.sleep(6.5)
    save_json(RAW / "github_search.json", out)
    return out


# ---------------------------------------------------------------------------
# Thera-SAbDab / SAbDab probe
# ---------------------------------------------------------------------------

SABDAB_URLS = [
    "https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/search/?search_type=antigen&antigen=TNFSF15",
    "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/search/?search_type=antigen&antigen=TNFSF15",
    "https://opig.stats.ox.ac.uk/webapps/newsabdab/therasabdab/search/",
]


def sabdab_probe() -> dict:
    results = {}
    for url in SABDAB_URLS:
        try:
            r = get(url, timeout=45, allow_json=False, headers={"Accept": "text/html"})
            text = r.text
            results[url] = {
                "status": r.status_code,
                "length": len(text),
                "snippet": re.sub(r"\s+", " ", text)[:1500],
                "mentions_tl1a": bool(re.search(r"TL1A|TNFSF15|tulisokibart|duvakitug|afimkibart", text, re.I)),
            }
            (RAW / ("sabdab_" + hashlib.md5(url.encode()).hexdigest()[:8] + ".html")).write_text(text, encoding="utf-8", errors="ignore")
            log(f"SAbDab probe {r.status_code} len={len(text)} {url}")
        except Exception as e:
            results[url] = {"error": str(e)}
            log(f"SAbDab probe failed {url}: {e}")
        time.sleep(0.5)
    save_json(RAW / "sabdab_probe.json", results)
    return results


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def write_papers_index(records: list[dict], arxiv_rows: list[dict]) -> None:
    import csv

    path = ROOT / "papers_index.tsv"
    fields = [
        "paper_id",
        "year",
        "journal",
        "title",
        "authors",
        "doi",
        "pmid",
        "pmcid",
        "source",
        "is_open_access",
        "cited_by",
        "relevance_score",
        "query_tags",
        "fulltext_status",
        "fulltext_file",
        "landing_url",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for rec in records:
            doi = rec.get("doi") or ""
            landing = f"https://doi.org/{doi}" if doi else ""
            if not landing and rec.get("pmid"):
                landing = f"https://pubmed.ncbi.nlm.nih.gov/{rec['pmid']}/"
            authors = rec.get("authorString") or ""
            if len(authors) > 400:
                authors = authors[:400] + "…"
            w.writerow(
                {
                    "paper_id": rec.get("paper_id") or safe_id(rec),
                    "year": rec.get("pubYear") or "",
                    "journal": rec.get("journalTitle") or "",
                    "title": (rec.get("title") or "").replace("\t", " ").replace("\n", " "),
                    "authors": authors.replace("\t", " ").replace("\n", " "),
                    "doi": doi,
                    "pmid": rec.get("pmid") or "",
                    "pmcid": rec.get("pmcid") or "",
                    "source": rec.get("source") or "",
                    "is_open_access": rec.get("isOpenAccess") or "",
                    "cited_by": rec.get("citedByCount") if rec.get("citedByCount") is not None else "",
                    "relevance_score": rec.get("relevance_score") if rec.get("relevance_score") is not None else "",
                    "query_tags": ",".join(rec.get("query_tags") or []),
                    "fulltext_status": rec.get("fulltext_status") or "",
                    "fulltext_file": rec.get("fulltext_file") or "",
                    "landing_url": landing,
                }
            )
        for rec in arxiv_rows:
            aid = rec.get("arxiv_id") or ""
            w.writerow(
                {
                    "paper_id": "arxiv_" + aid.rstrip("/").split("/")[-1],
                    "year": (rec.get("published") or "")[:4],
                    "journal": "arXiv",
                    "title": (rec.get("title") or "").replace("\t", " "),
                    "authors": "; ".join(rec.get("authors") or []),
                    "doi": "",
                    "pmid": "",
                    "pmcid": "",
                    "source": "arXiv",
                    "is_open_access": "Y",
                    "cited_by": "",
                    "relevance_score": "",
                    "query_tags": "arxiv",
                    "fulltext_status": "pdf" if rec.get("fulltext_file") else "metadata_only",
                    "fulltext_file": rec.get("fulltext_file") or "",
                    "landing_url": aid,
                }
            )
    log(f"wrote {path}")


def main() -> None:
    log("harvest start")
    try:
        records = epmc_search()
        records = download_papers(records)
    except Exception:
        log("literature stage failed:\n" + traceback.format_exc())
        records = []
    try:
        arxiv_rows = arxiv_search()
    except Exception:
        log("arxiv stage failed:\n" + traceback.format_exc())
        arxiv_rows = []
    try:
        biorxiv_details_for_dois(records)
    except Exception:
        log("biorxiv stage failed:\n" + traceback.format_exc())
    try:
        pdftotext_batch()
    except Exception:
        log("pdftotext stage failed:\n" + traceback.format_exc())
    try:
        write_papers_index(records, arxiv_rows)
        save_json(RAW / "europepmc_final_index_records.json", records)
    except Exception:
        log("index stage failed:\n" + traceback.format_exc())
    try:
        ncbi_protein_harvest()
    except Exception:
        log("ncbi stage failed:\n" + traceback.format_exc())
    try:
        uni = uniprot_fetch()
    except Exception:
        log("uniprot stage failed:\n" + traceback.format_exc())
        uni = {}
    try:
        rcsb_harvest(uni)
    except Exception:
        log("rcsb stage failed:\n" + traceback.format_exc())
    try:
        hf_harvest()
    except Exception:
        log("hf stage failed:\n" + traceback.format_exc())
    try:
        github_search()
    except Exception:
        log("github stage failed:\n" + traceback.format_exc())
    try:
        sabdab_probe()
    except Exception:
        log("sabdab stage failed:\n" + traceback.format_exc())
    log("harvest done")


if __name__ == "__main__":
    main()
