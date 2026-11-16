"""Ambil abstrak berbahasa Indonesia dan Inggris dari artikel jurnal di SINTA.

Daftar artikel diambil dari halaman profil jurnal, abstrak dibaca dari PDF
artikel karena halaman OJS hanya memuat satu bahasa.
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import pymupdf
import requests
from bs4 import BeautifulSoup

JOURNAL_URL = "https://sinta.kemdiktisaintek.go.id/journals/profile/8054"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

ABSTRAK_MARK = re.compile(r"(?i)(?<![a-z])abstrak\s*[–—\-:.]?\s*")
ABSTRACT_MARK = re.compile(r"(?i)(?<![a-z])abstract\s*[–—\-:.]?\s*")
SECTION_HEADING = r"(?-i:\bPENDAHULUAN\b|\bINTRODUCTION\b)"
BINDO_END = re.compile(
    r"(?i)\bkata\s*kunci\s*[:：]|\bkeywords?\s*[:：]|\babstract\b|" + SECTION_HEADING
)
BING_END = re.compile(r"(?i)\bkeywords?\s*[:：]|" + SECTION_HEADING)
INDONESIAN_WORDS = {
    "yang", "dan", "dengan", "untuk", "penelitian", "ini", "pada", "dari",
    "adalah", "dalam", "tidak", "dapat", "serta", "oleh", "sebagai",
    "merupakan", "terhadap", "berdasarkan", "sedangkan", "yaitu", "melalui",
    "secara", "antara", "tersebut", "akan", "juga", "telah", "karena",
}


def fetch(url, tries=3, timeout=90):
    for attempt in range(tries):
        try:
            response = SESSION.get(url, timeout=timeout)
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
            continue
        if response.status_code == 200:
            return response
        if response.status_code in (403, 429, 500, 502, 503, 504) and attempt < tries - 1:
            time.sleep(3 * (attempt + 1))
            continue
        response.raise_for_status()
    raise RuntimeError(f"gagal mengambil {url}")


def normalize_url(url):
    # Sebagian tautan di daftar SINTA tidak memuat /index.php dan berujung 404.
    head, sep, tail = url.partition("//")
    host, slash, path = tail.partition("/")
    if not path.startswith("index.php/"):
        path = "index.php/" + path
    return f"{head}{sep}{host}{slash}{path}"


def collect_articles(max_pages):
    articles = []
    seen = set()
    for page in range(1, max_pages + 1):
        html = fetch(f"{JOURNAL_URL}?page={page}").text
        soup = BeautifulSoup(html, "html.parser")
        items = soup.select("div.ar-list-item")
        if not items:
            break
        added = 0
        for item in items:
            link = item.select_one("div.ar-title a")
            if link is None:
                continue
            url = normalize_url(link.get("href", "").strip())
            match = re.search(r"/article/view/(\d+)(?:/(\d+))?", url)
            if not match or match.group(1) in seen:
                continue
            seen.add(match.group(1))
            added += 1
            year = item.select_one(".ar-year")
            cited = item.select_one(".ar-cited")
            pub = item.select_one(".ar-pub")
            articles.append({
                "judul": link.get_text(" ", strip=True),
                "url": url,
                "article_id": match.group(1),
                "galley_id": match.group(2),
                "tahun": year.get_text(strip=True) if year else "",
                "doi": re.sub(r"(?i)^doi:\s*", "", cited.get_text(" ", strip=True)) if cited else "",
                "terbitan": pub.get_text(" ", strip=True) if pub else "",
            })
        print(f"halaman={page} | artikel_terkumpul={len(articles)}")
        if not added:
            break

    unique = []
    seen_doi = set()
    for article in articles:
        doi = article["doi"]
        if doi and doi in seen_doi:
            continue
        if doi:
            seen_doi.add(doi)
        unique.append(article)
    if len(unique) != len(articles):
        print(f"duplikat_doi_dibuang={len(articles) - len(unique)}")
    return unique


def clean_text(text):
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\s*\n\s*(?=[a-z])", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[.;:–—−\-\s]+", "", text)
    return re.sub(r"[ ;:–—−-]+$", "", text)


def cut_at_end(flat, start, end_pattern):
    end = end_pattern.search(flat, start)
    if end:
        return clean_text(flat[start:end.start()]), True
    return clean_text(flat[start:start + 2000]), False


def pick_abstract(flat, mark, end_pattern, want_indonesian, allow_fallback=True):
    fallback = ""
    fallback_complete = True
    for match in mark.finditer(flat):
        # Kata "Abstrak" juga muncul di judul artikel, ditandai oleh blok
        # penulis dan email yang menyusul tepat setelahnya.
        if "@" in flat[match.end():match.end() + 250]:
            continue
        text, complete = cut_at_end(flat, match.end(), end_pattern)
        if len(text) < 50:
            continue
        if looks_indonesian(text) == want_indonesian:
            return text, complete
        if not fallback:
            fallback, fallback_complete = text, complete
    if allow_fallback:
        return fallback, fallback_complete
    return "", True


def extract_from_pdf(pdf_bytes):
    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages = min(2, document.page_count)
    raw = "\n".join(document[i].get_text() for i in range(pages))
    document.close()
    flat = clean_text(raw)

    bindo, ok_bindo = pick_abstract(flat, ABSTRAK_MARK, BINDO_END, True)
    if not bindo:
        # Sebagian artikel memberi label "Abstract" pada teks Indonesia.
        bindo, ok_bindo = pick_abstract(
            flat, ABSTRACT_MARK, BINDO_END, True, allow_fallback=False
        )
    bing, ok_bing = pick_abstract(flat, ABSTRACT_MARK, BING_END, False)

    notes = []
    if bindo and not ok_bindo:
        notes.append("end_marker_missing:bindo")
    if bing and not ok_bing:
        notes.append("end_marker_missing:bing")
    return bindo, bing, " ".join(notes)


def looks_indonesian(text):
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if not words:
        return False
    hits = sum(1 for word in words if word in INDONESIAN_WORDS)
    return hits / len(words) > 0.08


def abstract_from_page(html):
    soup = BeautifulSoup(html, "html.parser")
    section = soup.select_one("section.item.abstract")
    if section is None:
        return ""
    text = section.get_text(" ", strip=True)
    text = re.sub(r"(?i)^(abstract|abstrak)\s*[–—\-:.]?\s*", "", text)
    return clean_text(text)


def article_base(article):
    return article["url"].split("/article/view/")[0] + "/article/view/" + article["article_id"]


def galley_id_from_page(html, article_id):
    soup = BeautifulSoup(html, "html.parser")
    for link in soup.select("a.obj_galley_link"):
        match = re.search(r"/article/view/%s/(\d+)" % article_id, link.get("href", ""))
        if match:
            return match.group(1)
    return None


def download_abstracts(base, article_id, gid, record):
    if not gid:
        return
    pdf_url = base.replace("/article/view/", "/article/download/") + f"/{gid}"
    try:
        bindo, bing, note = extract_from_pdf(fetch(pdf_url).content)
    except Exception as exc:
        record["catatan"] = (record["catatan"] + f" pdf: {exc}").strip()
        return
    # Percobaan kedua tidak boleh menghapus hasil yang sudah didapat.
    record["bindo"] = bindo or record["bindo"]
    record["bing"] = bing or record["bing"]
    if note:
        record["catatan"] = (record["catatan"] + " " + note).strip()


def process_article(article):
    record = dict(article)
    record.update({"bing": "", "bindo": "", "status": "ok", "catatan": ""})

    base = article_base(article)
    page_html = ""
    gid = article["galley_id"]
    if not gid:
        try:
            page_html = fetch(base).text
            gid = galley_id_from_page(page_html, article["article_id"])
        except Exception as exc:
            record["catatan"] = f"halaman: {exc}"

    download_abstracts(base, article["article_id"], gid, record)

    if not record["bindo"] or not record["bing"]:
        if not page_html:
            try:
                page_html = fetch(base).text
            except Exception as exc:
                record["catatan"] = (record["catatan"] + f" halaman: {exc}").strip()

        page_gid = galley_id_from_page(page_html, article["article_id"]) if page_html else None
        if page_gid and page_gid != gid:
            # Galley pada daftar SINTA kadang tidak sesuai dengan halaman artikel.
            download_abstracts(base, article["article_id"], page_gid, record)

        page_abstract = abstract_from_page(page_html) if page_html else ""
        if page_abstract:
            if not record["bindo"] and not record["bing"]:
                key = "bindo" if looks_indonesian(page_abstract) else "bing"
                record[key] = page_abstract
            elif not record["bindo"] and looks_indonesian(page_abstract):
                record["bindo"] = page_abstract
            elif not record["bing"] and not looks_indonesian(page_abstract):
                record["bing"] = page_abstract

    if record["bing"] and looks_indonesian(record["bing"]):
        # Sebagian artikel menaruh teks Indonesia di kolom "Abstract".
        if not record["bindo"] or "end_marker_missing:bindo" in record["catatan"]:
            record["bindo"] = record["bing"]
        record["bing"] = ""

    if not record["bindo"] and not record["bing"]:
        record["status"] = "gagal"
    elif not record["bindo"] or not record["bing"]:
        record["status"] = "sebagian"
    return record


STATUS_RANK = {"ok": 0, "sebagian": 1, "gagal": 2}


def load_cache(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            previous = done.get(record["article_id"])
            if previous and STATUS_RANK[previous["status"]] <= STATUS_RANK[record["status"]]:
                continue
            done[record["article_id"]] = record
    return done


COLUMNS = [
    "paper_id", "judul", "tahun", "doi", "url", "status",
    "source_en", "target_id", "catatan",
]


def write_outputs(records, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / "abstracts.csv.tmp"
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for record in records:
            writer.writerow([
                record["article_id"],
                record["judul"],
                record["tahun"],
                record["doi"],
                record["url"],
                record["status"],
                record["bing"],
                record["bindo"],
                record["catatan"],
            ])
    tmp_path.replace(out_dir / "abstracts.csv")


def main():
    parser = argparse.ArgumentParser(description="Scrape abstrak jurnal SINTA")
    parser.add_argument("--max-pages", type=int, default=200, help="batas halaman daftar artikel")
    parser.add_argument("--limit", type=int, default=0, help="batasi jumlah artikel yang diproses")
    parser.add_argument("--delay", type=float, default=0.5, help="jeda antar permintaan (detik)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "raw",
    )
    parser.add_argument(
        "--retry-partial",
        action="store_true",
        help="proses ulang artikel yang baru mendapat satu bahasa",
    )
    args = parser.parse_args()

    cache_path = args.out / "articles.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_cache(cache_path)

    articles = collect_articles(args.max_pages)
    print(f"total_artikel={len(articles)} | sudah_ada_di_cache={len(done)}")

    pending = [a for a in articles if a["article_id"] not in done]
    if args.retry_partial:
        pending = [
            a for a in articles
            if a["article_id"] not in done or done[a["article_id"]]["status"] != "ok"
        ]
    if args.limit:
        pending = pending[:args.limit]

    with cache_path.open("a", encoding="utf-8") as cache:
        for index, article in enumerate(pending, start=1):
            record = process_article(article)
            cache.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache.flush()
            done[record["article_id"]] = record
            print(f"{index}/{len(pending)} | {record['status']} | {record['doi'] or record['article_id']}")
            time.sleep(args.delay)

    # Tulis semua isi cache, bukan hanya artikel yang terlihat di run ini.
    records = [done[key] for key in sorted(done)]
    write_outputs(records, args.out)
    counts = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    print(f"selesai | baris={len(records)} | status={counts}")
    print(f"output={args.out / 'abstracts.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
