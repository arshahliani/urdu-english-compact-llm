#!/usr/bin/env python
"""Render report/technical_report.md to HTML and PDF (headless Edge/Chrome, no LaTeX needed).

    python scripts/render_report.py            # -> report/technical_report.{html,pdf}
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

REPORT = Path(__file__).resolve().parents[1] / "report"
CSS = """
@page { size: A4; margin: 15mm 16mm 15mm 16mm; }
body { font-family: "Segoe UI", "Noto Naskh Arabic", Arial, sans-serif; font-size: 9.6pt; line-height: 1.38;
       color: #191919; }
h1 { font-size: 15pt; margin: 0 0 4px; line-height: 1.2; }
.authors { color: #666; font-size: 8.8pt; margin: 0 0 8px; }
h2 { font-size: 11.5pt; margin: 12px 0 4px; border-bottom: 1px solid #e6e6e6; padding-bottom: 2px; }
h3 { font-size: 10.2pt; margin: 9px 0 3px; }
p { margin: 4px 0; text-align: justify; }
ul { margin: 3px 0; padding-left: 18px; } li { margin: 2px 0; }
table { border-collapse: collapse; margin: 6px auto; font-size: 8.6pt; }
th, td { padding: 2px 8px; border-bottom: 1px solid #e6e6e6; } th { border-bottom: 1.5px solid #999; }
img { display: block; margin: 6px auto; max-width: 88%; max-height: 62mm; }
.cap { text-align: center; color: #666; font-size: 8.4pt; margin: 0 0 8px; }
code { font-size: 8.6pt; background: #f4f4f4; padding: 0 2px; }
"""


def find_browser() -> str:
    for c in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              shutil.which("chromium") or "", shutil.which("google-chrome") or "", shutil.which("msedge") or ""):
        if c and Path(c).exists():
            return c
    sys.exit("no Edge/Chrome found for PDF printing")


def main() -> None:
    md = (REPORT / "technical_report.md").read_text(encoding="utf-8")
    md = re.sub(r"\A---\n.*?\n---\n", "", md, flags=re.S)          # YAML front matter
    title = re.search(r"^# (.+)$", md, re.M).group(1)
    body = markdown.markdown(md, extensions=["tables", "attr_list"])
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    out_html = REPORT / "technical_report.html"
    out_html.write_text(html, encoding="utf-8")
    out_pdf = REPORT / "technical_report.pdf"
    profile = tempfile.mkdtemp(prefix="report-pdf-")      # separate instance even if the browser is open
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={profile}", "--virtual-time-budget=5000",
                    f"--print-to-pdf={out_pdf}", out_html.resolve().as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.rmtree(profile, ignore_errors=True)
    if not out_pdf.exists():
        sys.exit("PDF was not written")
    print(out_pdf)


if __name__ == "__main__":
    main()
