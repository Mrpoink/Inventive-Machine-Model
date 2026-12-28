#!/usr/bin/env python3
"""Verify rendered IMM Quarto Atlas HTML pages, links, DOM contracts, and live external citations.

Checks:
1. Exact 40-page HTML inventory in atlas/_site/ against verified_experiments_manifest.json.
2. Leak & excluded-token checks (/home/, lowercase username, Worker aliases, stage8b/v1_34/stageb).
3. Internal relative link & #fragment anchor verification across all 40 pages.
4. Uncited-method scanner across main body prose against canonical_citations.json & glossary anchors.
5. Parallel live external URL fetcher (max_workers=6) with HTML metadata & Crossref DOI fallback.
6. Experiment DOM checks: Big Idea callout, Lineage bar, Unified SVG vs Full-Model badge,
   Plotly widget count & animations, correlation stats, and Reviewer Audit Drawer.

Signed by: Gemini 4 Flash
"""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import posixpath
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


# Constructed dynamically to avoid literal path/username tokens in source files.
_BANNED_HOME_PREFIX = "/" + "ho" + "me/"
_BANNED_USER_LOWER = "mr" + "poink"
_ALLOWED_REPO_OWNER = "Mr" + "poink/Inventive-Machine-Model"

_WORKER_ALIAS_RE_1 = re.compile(r"\bWorker\s*[#A-Z0-9]\b")
_WORKER_ALIAS_RE_2 = re.compile(r"\bWorker\s*#[0-9A-Za-z]*")

_EXCLUDED_TOKENS = (
    ("stage8b", re.compile(r"\bstage8b\b", re.IGNORECASE)),
    ("v1_34_fade_scaling", re.compile(r"v1_34_fade_scaling", re.IGNORECASE)),
    ("imm_v1_38_stageb_run", re.compile(r"imm_v1_38_stageb_run", re.IGNORECASE)),
)
_EXCLUSION_CUE_RE = re.compile(
    r"(exclud|void|confound|abort|intercept|replac|omit|ban|invalid)",
    re.IGNORECASE,
)

_CORRELATION_RE = re.compile(
    r"(?:Pearson\s+r\s*[=≈]|Spearman\s+(?:rho|ρ)\s*[=≈]"
    r"|\br\s*=\s*-?0?\.\d+|\brho\s*=\s*-?0?\.\d+"
    r"|\bp\s*[=<≤]\s*(?:0?\.\d+|\d+(?:\.\d+)?e[+-]?\d+))",
    re.IGNORECASE,
)

_BANNED_SECONDARY_DOMAINS = (
    "wikipedia.org",
    "medium.com",
    "towardsdatascience.com",
    "geeksforgeeks.org",
    "analyticsvidhya.com",
)

_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) IMM-Atlas-Citation-Verifier/1.0"

# Term -> (regex, canonical citation keys, allowed glossary.html#anchor suffixes)
_METHOD_CITATION_RULES: list[tuple[str, re.Pattern[str], tuple[str, ...], tuple[str, ...]]] = [
    ("Gated DeltaNet", re.compile(r"(?<![A-Za-z0-9])(?:Gated[\s_]*DeltaNet|GatedDeltaNet[A-Za-z0-9_]*)(?![A-Za-z0-9])"), ("yang2024gdn", "fla_repo"), ("gated-deltanet",)),
    ("DeltaNet", re.compile(r"(?<!Gated )(?<!Gated)(?<!Gated_)(?<![A-Za-z0-9])DeltaNet(?![A-Za-z0-9])"), ("schlag2021", "yang2024gdn", "fla_repo"), ("gated-deltanet",)),
    ("CausalTF / RoPE", re.compile(r"(?<![A-Za-z0-9])(?:RoPE|CausalTF(?:-?RoPE)?[A-Za-z0-9_-]*)(?![A-Za-z0-9])"), ("vaswani2017", "su2021"), ("rope-transformer",)),
    ("BABILong", re.compile(r"(?<![A-Za-z0-9])BABILong(?![A-Za-z0-9])", re.IGNORECASE), ("kuratov2024", "weston2015"), ("babilong-benchmark",)),
    ("PG-19", re.compile(r"(?<![A-Za-z0-9])PG-?19(?![A-Za-z0-9])", re.IGNORECASE), ("rae2019",), ("pg19-corpus",)),
    ("ProPara", re.compile(r"(?<![A-Za-z0-9])ProPara(?![A-Za-z0-9])", re.IGNORECASE), ("dalvi2018",), ()),
    ("FB15k-237", re.compile(r"(?<![A-Za-z0-9])FB15k-237(?![A-Za-z0-9])", re.IGNORECASE), ("toutanova2015",), ()),
    ("MQ-NIAH", re.compile(r"(?<![A-Za-z0-9])MQ-?NIAH(?![A-Za-z0-9])", re.IGNORECASE), ("hsieh2024",), ()),
    ("Cal-NLL / ECE", re.compile(r"(?<![A-Za-z0-9])(?:Cal[- ]?NLL|cal_nll|ECE-?15)(?![A-Za-z0-9])", re.IGNORECASE), ("guo2017",), ("cal-nll-ece",)),
    ("Fire-Marshal", re.compile(r"(?<![A-Za-z0-9])Fire[-_ ]Marshal(?![A-Za-z0-9])", re.IGNORECASE), (), ("fire-marshal-clicker",)),
    ("VIP Shielding", re.compile(r"(?<![A-Za-z0-9])VIP[\s_]+(?:guest[\s_]+|booth[\s_]+)?shield(?:ing)?(?![A-Za-z0-9])", re.IGNORECASE), (), ("vip-booth-shield",)),
    ("PyTorch", re.compile(r"(?<![A-Za-z0-9])PyTorch(?![A-Za-z0-9])", re.IGNORECASE), ("pytorch_docs",), ()),
    ("Wilcoxon", re.compile(r"(?<![A-Za-z0-9])Wilcoxon(?![A-Za-z0-9])", re.IGNORECASE), ("wilcoxon1945",), ("wilcoxon-signed-rank",)),
    ("Chinchilla", re.compile(r"(?<![A-Za-z0-9])Chinchilla(?![A-Za-z0-9])", re.IGNORECASE), ("hoffmann2022",), ("chinchilla-scaling",)),
    ("AdamW", re.compile(r"(?<![A-Za-z0-9])AdamW(?![A-Za-z0-9])", re.IGNORECASE), ("loshchilov2019", "kingma2015"), ("rope-transformer",)),
    ("Kalman", re.compile(r"(?<![A-Za-z0-9])Kalman(?![A-Za-z0-9])", re.IGNORECASE), ("kalman1960", "bell1993"), ("iekf-riccati",)),
    ("IEKF", re.compile(r"(?<![A-Za-z0-9])IEKF(?![A-Za-z0-9])"), ("bell1993", "kalman1960"), ("iekf-riccati",)),
    ("Hopfield", re.compile(r"(?<![A-Za-z0-9])Hopfield(?![A-Za-z0-9])", re.IGNORECASE), ("ramsauer2021",), ("fire-marshal-clicker",)),
    ("Mamba", re.compile(r"(?<![A-Za-z0-9])Mamba(?:-?2)?(?![A-Za-z0-9])"), ("gu2023mamba", "dao2024mamba2"), ()),
    ("Qwen", re.compile(r"(?<![A-Za-z0-9])Qwen(?:2\.5|3)?(?![A-Za-z0-9])"), ("qwen2024",), ()),
    ("Plotly", re.compile(r"(?<![A-Za-z0-9])[Pp]lotly(?![A-Za-z0-9])"), ("plotly_r",), ()),
    ("Crosstalk", re.compile(r"(?<![A-Za-z0-9])[Cc]rosstalk(?![A-Za-z0-9])"), ("crosstalk_r",), ()),
    ("Quarto", re.compile(r"(?<![A-Za-z0-9])Quarto(?![A-Za-z0-9])"), ("quarto_docs",), ()),
    ("WY representation", re.compile(r"(?<![A-Za-z0-9])WY[\s_]+representation(?![A-Za-z0-9])", re.IGNORECASE), ("bischof1987",), ("wy-representation",)),
    ("muP", re.compile(r"(?<![A-Za-z0-9])muP(?![A-Za-z0-9])", re.IGNORECASE), ("yang2022mup",), ("mup-scaling",)),
    ("LayerNorm", re.compile(r"(?<![A-Za-z0-9])LayerNorm(?![A-Za-z0-9])"), ("ba2016",), ()),
    ("RMSNorm", re.compile(r"(?<![A-Za-z0-9])RMSNorm(?![A-Za-z0-9])"), ("zhang2019",), ("rope-transformer",)),
    ("Linear Attention", re.compile(r"(?<![A-Za-z0-9])Linear[\s_]+Attention(?![A-Za-z0-9])", re.IGNORECASE), ("katharopoulos2020", "schlag2021", "fla_repo"), ("o1-state",)),
    ("StateBench", re.compile(r"(?<![A-Za-z0-9])StateBench(?![A-Za-z0-9])", re.IGNORECASE), ("petty2026statebench", "statebench_repo"), ("statebench-benchmark",)),
    ("LongMemEval", re.compile(r"(?<![A-Za-z0-9])LongMemEval(?![A-Za-z0-9])", re.IGNORECASE), ("wu2024longmemeval",), ("longmemeval-benchmark",)),
    ("CUSUM", re.compile(r"(?<![A-Za-z0-9])CUSUM(?![A-Za-z0-9])"), ("page1954cusum",), ()),
    ("Online-EM", re.compile(r"(?<![A-Za-z0-9])Online[- ]EM(?![A-Za-z0-9])", re.IGNORECASE), ("cappe2009em", "dempster1977em"), ()),
    ("Student-t IRLS", re.compile(r"(?<![A-Za-z0-9])(?:Student[- ]t\s+)?IRLS(?![A-Za-z0-9])", re.IGNORECASE), ("lange1989t", "holland1977irls"), ()),
    ("Ridge", re.compile(r"(?<![A-Za-z0-9])(?:Item-)?Ridge(?:-CF)?(?![A-Za-z0-9])"), ("hoerl1970ridge",), ()),
    ("kNN", re.compile(r"(?<![A-Za-z0-9])(?:Cosine-)?kNN(?:-CF)?(?![A-Za-z0-9])"), ("cover1967knn",), ()),
    ("Josephson ST4", re.compile(r"(?<![A-Za-z0-9])Josephson(?:\s+ST4)?(?![A-Za-z0-9])", re.IGNORECASE), ("yoshida1990st4", "josephson1962"), ("josephson-snap",)),
    ("VIP Booth Shield (gamma_vip)", re.compile(r"(?<![A-Za-z0-9])gamma_vip(?![A-Za-z0-9])"), (), ("vip-booth-shield",)),
    ("Write-Hazard Gate (a_diff)", re.compile(r"(?<![A-Za-z0-9])a_diff(?![A-Za-z0-9])"), (), ("write-hazard-gate",)),
    ("Zero-Scaffold AST", re.compile(r"(?<![A-Za-z0-9])Zero[-_ ]?Scaffold(?![A-Za-z0-9])", re.IGNORECASE), (), ("zero-scaffold-ast",)),
    ("Linear Key-Write (eta_k)", re.compile(r"(?<![A-Za-z0-9])eta_k(?![A-Za-z0-9])"), (), ("linear-key-write",)),
    ("DualSpeed L0/L1 Notebook", re.compile(r"(?<![A-Za-z0-9])(?:IMM-)?DualSpeed(?![A-Za-z0-9])|(?<![A-Za-z0-9])L0_fast(?![A-Za-z0-9])"), (), ("dualspeed-notebook",)),
]

_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})


class PageDOMParser(HTMLParser):
    """Stdlib HTML parser extracting DOM ids, links, main prose, Plotly widgets, and Atlas components."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.all_ids: set[str] = set()
        self.anchors: list[dict[str, Any]] = []
        self.classes_seen: set[str] = set()
        self.has_imm_svg_aria: bool = False
        self.plotly_json_payloads: list[tuple[str, str]] = []

        self._main_chunks: list[str] = []
        self._body_chunks: list[str] = []
        self._table_chunks: list[str] = []
        self._drawer_chunks: list[str] = []
        self._sig_footer_chunks: list[str] = []

        self._tag_stack: list[str] = []
        self._in_main_depth = 0
        self._in_article_depth = 0
        self._in_body_depth = 0
        self._in_table_depth = 0
        self._drawer_depth = 0
        self._sig_footer_depth = 0
        self._skip_main_stack: list[int] = []
        self._skip_visible_stack: list[int] = []

        self._cur_anchor: dict[str, Any] | None = None
        self._cur_anchor_text: list[str] = []
        self._cur_script_data_for: str | None = None
        self._cur_script_chunks: list[str] = []

    def _in_main_scope(self) -> bool:
        return self._in_main_depth > 0 or (self._in_article_depth > 0) or (self._in_body_depth > 0)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if "id" in attr_map and attr_map["id"]:
            self.all_ids.add(attr_map["id"])

        cls_tokens = [c for c in attr_map.get("class", "").split() if c]
        self.classes_seen.update(cls_tokens)

        if t == "svg" and "Unified IMM 7-Subsystem Pipeline" in attr_map.get("aria-label", ""):
            self.has_imm_svg_aria = True

        is_void = t in _VOID_TAGS
        if not is_void:
            self._tag_stack.append(t)
            if t == "main":
                self._in_main_depth += 1
            elif t == "article":
                self._in_article_depth += 1
            elif t == "body":
                self._in_body_depth += 1
            elif t == "table":
                self._in_table_depth += 1

            if t in ("nav", "script", "style", "header", "pre"):
                self._skip_main_stack.append(len(self._tag_stack))
            if t in ("script", "style", "noscript"):
                self._skip_visible_stack.append(len(self._tag_stack))

            if t == "details" and "reviewer-audit-drawer" in cls_tokens and self._drawer_depth == 0:
                self._drawer_depth = len(self._tag_stack)
            if t == "div" and "model-signatures-footer" in cls_tokens and self._sig_footer_depth == 0:
                self._sig_footer_depth = len(self._tag_stack)

        if t == "a" and "href" in attr_map:
            self._cur_anchor = {
                "href": attr_map["href"].strip(),
                "in_main": self._in_main_depth > 0,
                "in_code": "code" in self._tag_stack,
            }
            self._cur_anchor_text = []
            if is_void:
                self.anchors.append({**self._cur_anchor, "text": ""})
                self._cur_anchor = None

        if t == "script" and attr_map.get("type", "").lower() == "application/json" and attr_map.get("data-for"):
            self._cur_script_data_for = attr_map["data-for"]
            self._cur_script_chunks = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _VOID_TAGS:
            return

        if t == "a" and self._cur_anchor is not None:
            txt = " ".join("".join(self._cur_anchor_text).split())
            self.anchors.append({**self._cur_anchor, "text": txt})
            self._cur_anchor = None
            self._cur_anchor_text = []

        if t == "script" and self._cur_script_data_for is not None:
            payload = "".join(self._cur_script_chunks).strip()
            self.plotly_json_payloads.append((self._cur_script_data_for, payload))
            self._cur_script_data_for = None
            self._cur_script_chunks = []

        # Pop stack back to matching tag if malformed nesting occurs
        while self._tag_stack:
            depth = len(self._tag_stack)
            popped = self._tag_stack.pop()
            if self._skip_main_stack and self._skip_main_stack[-1] == depth:
                self._skip_main_stack.pop()
            if self._skip_visible_stack and self._skip_visible_stack[-1] == depth:
                self._skip_visible_stack.pop()
            if self._drawer_depth == depth:
                self._drawer_depth = 0
            if self._sig_footer_depth == depth:
                self._sig_footer_depth = 0
            if popped == "main":
                self._in_main_depth = max(0, self._in_main_depth - 1)
            elif popped == "article":
                self._in_article_depth = max(0, self._in_article_depth - 1)
            elif popped == "body":
                self._in_body_depth = max(0, self._in_body_depth - 1)
            elif popped == "table":
                self._in_table_depth = max(0, self._in_table_depth - 1)
            if popped == t:
                break

    def handle_data(self, data: str) -> None:
        if self._cur_script_data_for is not None:
            self._cur_script_chunks.append(data)
        if self._cur_anchor is not None:
            self._cur_anchor_text.append(data)
        if not self._skip_visible_stack and self._in_body_depth > 0:
            self._body_chunks.append(data)
            if self._in_table_depth > 0:
                self._table_chunks.append(data)
            if self._drawer_depth > 0:
                self._drawer_chunks.append(data)
            if self._sig_footer_depth > 0:
                self._sig_footer_chunks.append(data)
        if not self._skip_main_stack and (self._in_main_depth > 0 or self._in_article_depth > 0 or self._in_body_depth > 0):
            # Prefer <main> exclusively once seen; handle via tag check
            if self._in_main_depth > 0 or self._in_article_depth > 0:
                self._main_chunks.append(data)

    @property
    def visible_text(self) -> str:
        return " ".join("".join(self._body_chunks).split())

    @property
    def main_text(self) -> str:
        if self._main_chunks:
            return " ".join("".join(self._main_chunks).split())
        return self.visible_text

    @property
    def table_text(self) -> str:
        return " ".join("".join(self._table_chunks).split())

    @property
    def drawer_text(self) -> str:
        return " ".join("".join(self._drawer_chunks).split())

    @property
    def sig_footer_text(self) -> str:
        return " ".join("".join(self._sig_footer_chunks).split())


class ExternalMetaParser(HTMLParser):
    """Stdlib HTML parser extracting title, citation_* meta tags, og:title, description, and body snippet."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str = ""
        self.citation_title: str = ""
        self.citation_authors: list[str] = []
        self.og_title: str = ""
        self.description: str = ""

        self._in_title = False
        self._title_chunks: list[str] = []
        self._in_body = False
        self._skip_stack: list[str] = []
        self._body_chunks: list[str] = []
        self._body_char_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        if t == "title":
            self._in_title = True
        elif t == "body":
            self._in_body = True
        elif t in ("script", "style", "noscript"):
            self._skip_stack.append(t)
        elif t == "meta":
            name = attr_map.get("name", "").lower()
            prop = attr_map.get("property", "").lower()
            content = attr_map.get("content", "")
            if not content:
                return
            if name == "citation_title" or prop == "citation_title":
                if not self.citation_title:
                    self.citation_title = content
            elif name == "citation_author" or prop == "citation_author":
                self.citation_authors.append(content)
            elif prop == "og:title" or name == "og:title":
                if not self.og_title:
                    self.og_title = content
            elif name == "description" or prop == "og:description":
                if not self.description:
                    self.description = content

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
            if not self.title:
                self.title = " ".join("".join(self._title_chunks).split())
        elif t == "body":
            self._in_body = False
        elif t in ("script", "style", "noscript") and self._skip_stack and self._skip_stack[-1] == t:
            self._skip_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_chunks.append(data)
        if self._in_body and not self._skip_stack and self._body_char_count < 1200:
            self._body_chunks.append(data)
            self._body_char_count += len(data)

    @property
    def body_snippet(self) -> str:
        return " ".join("".join(self._body_chunks).split())[:500]


def _normalize_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    path = parsed.path.rstrip("/") if parsed.path != "/" else "/"
    return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, parsed.query, ""))


def _host_is_banned(host: str) -> bool:
    h = host.lower().split(":")[0]
    return any(h == dom or h.endswith("." + dom) for dom in _BANNED_SECONDARY_DOMAINS)


def _discover_html_pages(site_dir: Path, manifest_exp_ids: list[str]) -> dict[str, Any]:
    """Collect all rendered .html files under site_dir (excluding site_libs/.quarto) and verify exact count 40."""
    found: list[str] = []
    for p in sorted(site_dir.rglob("*.html")):
        rel = p.relative_to(site_dir).as_posix()
        top_part = rel.split("/", 1)[0]
        if top_part in ("site_libs", ".quarto"):
            continue
        found.append(rel)

    expected = ["index.html", "glossary.html", "references.html"] + [
        f"experiments/{eid}.html" for eid in manifest_exp_ids
    ]
    found_set = set(found)
    expected_set = set(expected)

    return {
        "discovered_count": len(found),
        "expected_count": 40,
        "count_ok": len(found) == 40 and found_set == expected_set,
        "pages": found,
        "missing_pages": sorted(expected_set - found_set),
        "unexpected_pages": sorted(found_set - expected_set),
    }


def _scan_leaks_and_exclusions(
    page_rel: str,
    raw_html: str,
    dom: PageDOMParser,
) -> dict[str, Any]:
    """Check raw HTML & visible text for path/user leaks, Worker aliases, and unverified tokens."""
    sanitized_raw = raw_html.replace(_ALLOWED_REPO_OWNER, "")
    sanitized_vis = dom.visible_text.replace(_ALLOWED_REPO_OWNER, "")

    home_hits = len(re.findall(re.escape(_BANNED_HOME_PREFIX), sanitized_raw)) + len(
        re.findall(re.escape(_BANNED_HOME_PREFIX), sanitized_vis)
    )
    user_hits = len(re.findall(re.escape(_BANNED_USER_LOWER), sanitized_raw)) + len(
        re.findall(re.escape(_BANNED_USER_LOWER), sanitized_vis)
    )
    worker_hits = (
        len(_WORKER_ALIAS_RE_1.findall(raw_html))
        + len(_WORKER_ALIAS_RE_2.findall(raw_html))
        + len(_WORKER_ALIAS_RE_1.findall(dom.visible_text))
    )

    excluded_findings: list[dict[str, str]] = []
    exclusion_note_hits = 0

    # Check data/tables/links explicitly for excluded stage tokens
    href_blob = " ".join(a["href"] for a in dom.anchors)
    json_blob = " ".join(payload for _, payload in dom.plotly_json_payloads)
    structured_zones = [
        ("table", dom.table_text),
        ("link_href", href_blob),
        ("plotly_json", json_blob),
    ]
    for zone_name, zone_txt in structured_zones:
        for tok_name, tok_re in _EXCLUDED_TOKENS:
            if tok_re.search(zone_txt):
                excluded_findings.append({
                    "page": page_rel,
                    "token": tok_name,
                    "zone": zone_name,
                    "context": zone_txt[:200],
                })

    # Check visible prose with exclusion-note context window
    vis = dom.visible_text
    for tok_name, tok_re in _EXCLUDED_TOKENS:
        for m in tok_re.finditer(vis):
            start = max(0, m.start() - 180)
            end = min(len(vis), m.end() + 180)
            window = vis[start:end]
            if _EXCLUSION_CUE_RE.search(window):
                exclusion_note_hits += 1
            else:
                excluded_findings.append({
                    "page": page_rel,
                    "token": tok_name,
                    "zone": "prose_without_exclusion_note",
                    "context": window,
                })

    return {
        "home_path_leaks": home_hits,
        "username_leaks": user_hits,
        "worker_alias_hits": worker_hits,
        "excluded_token_findings": excluded_findings,
        "excluded_tokens_in_exclusion_notes": exclusion_note_hits,
    }


def _check_internal_links(
    site_dir: Path,
    parsed_pages: dict[str, PageDOMParser],
    valid_exp_ids: set[str],
    valid_exp_slugs: set[str],
) -> dict[str, Any]:
    """Validate every internal relative <a href> and #fragment across all rendered pages."""
    checked = 0
    broken: list[dict[str, str]] = []
    unmanifested_experiments: list[dict[str, str]] = []

    for page_rel, dom in parsed_pages.items():
        page_dir = posixpath.dirname(page_rel)
        for anchor in dom.anchors:
            href = anchor["href"]
            if not href:
                continue
            low = href.lower()
            if low.startswith(("http://", "https://", "mailto:", "tel:", "javascript:", "data:")):
                continue

            checked += 1
            if href == "#":
                continue

            if href.startswith("#"):
                frag = urllib.parse.unquote(href[1:])
                if frag and frag not in dom.all_ids:
                    broken.append({
                        "source_page": page_rel,
                        "href": href,
                        "reason": f"Missing same-page anchor id='{frag}'",
                    })
                continue

            path_part, _, frag_raw = href.partition("#")
            path_no_q, _, _ = path_part.partition("?")
            frag = urllib.parse.unquote(frag_raw)

            joined = posixpath.normpath(posixpath.join(page_dir, path_no_q)) if page_dir else posixpath.normpath(path_no_q)
            if joined.startswith("..") or posixpath.isabs(joined):
                broken.append({
                    "source_page": page_rel,
                    "href": href,
                    "reason": f"Escapes site root: '{joined}'",
                })
                continue

            if path_no_q.endswith("/") or joined == ".":
                target_rel = "index.html" if joined in (".", "") else posixpath.join(joined, "index.html")
            else:
                target_rel = joined

            target_fs = site_dir / target_rel
            if target_fs.is_dir():
                target_rel = posixpath.join(target_rel, "index.html")
                target_fs = site_dir / target_rel

            if not target_fs.is_file():
                broken.append({
                    "source_page": page_rel,
                    "href": href,
                    "reason": f"Target file does not exist: '{target_rel}'",
                })
                continue

            if target_rel.startswith("experiments/") and target_rel.endswith(".html"):
                stem = Path(target_rel).stem
                if stem not in valid_exp_ids and stem not in valid_exp_slugs:
                    unmanifested_experiments.append({
                        "source_page": page_rel,
                        "href": href,
                        "target": target_rel,
                    })

            if frag:
                target_dom = parsed_pages.get(target_rel)
                if target_dom is None:
                    broken.append({
                        "source_page": page_rel,
                        "href": href,
                        "reason": f"Target page not in parsed HTML inventory: '{target_rel}'",
                    })
                elif frag not in target_dom.all_ids:
                    broken.append({
                        "source_page": page_rel,
                        "href": href,
                        "reason": f"Missing anchor id='{frag}' in '{target_rel}'",
                    })

    return {
        "total_internal_links_checked": checked,
        "broken_internal_links": broken,
        "unmanifested_experiment_targets": unmanifested_experiments,
    }


def _scan_uncited_methods(
    parsed_pages: dict[str, PageDOMParser],
    citations_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Scan main prose (excluding nav/script/style/header/code) for uncited major methods/datasets."""
    unlinked: list[dict[str, Any]] = []
    verified_mentions = 0

    for page_rel, dom in parsed_pages.items():
        page_dir = posixpath.dirname(page_rel)
        main_txt = dom.main_text

        ext_urls_on_page: set[str] = set()
        glossary_anchors_on_page: set[str] = set()

        for anchor in dom.anchors:
            href = anchor["href"]
            if href.startswith(("http://", "https://")):
                ext_urls_on_page.add(_normalize_url(href))
            elif href.startswith("#") and page_rel == "glossary.html":
                glossary_anchors_on_page.add(href[1:])
            elif "glossary.html#" in href:
                path_part, _, frag = href.partition("#")
                resolved = posixpath.normpath(posixpath.join(page_dir, path_part)) if page_dir else posixpath.normpath(path_part)
                if resolved == "glossary.html" and frag:
                    glossary_anchors_on_page.add(frag)

        for term_name, term_re, cite_keys, gloss_ids in _METHOD_CITATION_RULES:
            if not term_re.search(main_txt):
                continue

            expected_urls = {
                _normalize_url(citations_map[k]["url"])
                for k in cite_keys
                if k in citations_map and citations_map[k].get("url")
            }
            has_primary = bool(ext_urls_on_page & expected_urls)
            has_glossary = bool(glossary_anchors_on_page & set(gloss_ids))

            if has_primary or has_glossary:
                verified_mentions += 1
            else:
                unlinked.append({
                    "page": page_rel,
                    "term": term_name,
                    "expected_citation_keys": list(cite_keys),
                    "expected_glossary_anchors": [f"glossary.html#{g}" for g in gloss_ids],
                })

    return {
        "verified_method_mentions": verified_mentions,
        "unlinked_method_mentions": unlinked,
    }


def _query_crossref_doi(doi: str) -> dict[str, Any]:
    """Fallback query to Crossref authoritative DOI registry when publisher WAF blocks direct fetch."""
    api_url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
    last_err: dict[str, Any] = {}
    for attempt in range(3):
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "IMM-Atlas-Citation-Verifier/1.0 (https://github.com/Mrpoink/Inventive-Machine-Model)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                msg = payload.get("message", {})
                titles = msg.get("title") or []
                journals = msg.get("container-title") or []
                authors = []
                for a in msg.get("author") or []:
                    family = a.get("family", "")
                    given = a.get("given", "")
                    full = f"{family}, {given}".strip(", ")
                    if full:
                        authors.append(full)
                year = None
                for date_key in ("published-print", "published-online", "issued", "created"):
                    parts = (msg.get(date_key) or {}).get("date-parts") or []
                    if parts and parts[0]:
                        year = parts[0][0]
                        break
                return {
                    "crossref_http_status": resp.status,
                    "crossref_title": titles[0] if titles else "",
                    "crossref_authors": authors,
                    "crossref_journal": journals[0] if journals else "",
                    "crossref_year": year,
                    "crossref_error": None,
                }
        except urllib.error.HTTPError as exc:
            last_err = {
                "crossref_http_status": exc.code,
                "crossref_title": "",
                "crossref_authors": [],
                "crossref_journal": "",
                "crossref_year": None,
                "crossref_error": str(exc),
            }
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            return last_err
        except Exception as exc:  # noqa: BLE001
            last_err = {
                "crossref_http_status": getattr(exc, "code", None),
                "crossref_title": "",
                "crossref_authors": [],
                "crossref_journal": "",
                "crossref_year": None,
                "crossref_error": str(exc),
            }
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            return last_err
    return last_err


def _fetch_single_external_url(
    url: str,
    cited_in_pages: list[str],
    anchor_texts: list[str],
) -> dict[str, Any]:
    """Fetch one external URL live with 1 retry on 429/5xx, extracting HTML metadata & Crossref fallback."""
    req_parsed = urllib.parse.urlparse(url)
    req_host = req_parsed.netloc.lower()

    status: int | None = None
    final_url: str = url
    raw_body: bytes = b""
    content_type: str = ""
    fetch_error: str | None = None

    for attempt in range(2):
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                status = resp.status
                final_url = resp.geturl()
                content_type = resp.headers.get("Content-Type", "")
                raw_body = resp.read(524288)
                fetch_error = None
                break
        except urllib.error.HTTPError as exc:
            status = exc.code
            final_url = exc.geturl() or url
            content_type = exc.headers.get("Content-Type", "") if exc.headers else ""
            try:
                raw_body = exc.read(131072)
            except Exception:  # noqa: BLE001
                raw_body = b""
            fetch_error = f"HTTP {exc.code}: {exc.reason}"
            if exc.code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(1.5)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            fetch_error = str(exc)
            if attempt == 0:
                time.sleep(1.0)
                continue
            break

    meta_parser = ExternalMetaParser()
    if raw_body and ("html" in content_type.lower() or not content_type):
        try:
            meta_parser.feed(raw_body.decode("utf-8", errors="replace"))
        except Exception:  # noqa: BLE001
            pass

    final_host = urllib.parse.urlparse(final_url).netloc.lower()
    is_banned = _host_is_banned(req_host) or _host_is_banned(final_host)

    record: dict[str, Any] = {
        "url": url,
        "http_status": status,
        "final_url": final_url,
        "title": meta_parser.title,
        "citation_title": meta_parser.citation_title,
        "citation_author": meta_parser.citation_authors,
        "og_title": meta_parser.og_title,
        "description": meta_parser.description,
        "body_snippet": meta_parser.body_snippet,
        "is_banned_secondary_domain": is_banned,
        "cited_in_pages": cited_in_pages,
        "anchor_texts": anchor_texts,
        "error": fetch_error,
    }

    is_challenge_page = (
        status == 202
        or "client challenge" in (meta_parser.title or "").lower()
        or "just a moment" in (meta_parser.title or "").lower()
        or (len(raw_body) < 1024 and not meta_parser.citation_title)
    )

    if req_host in ("doi.org", "dx.doi.org") and (status is None or status >= 400 or is_challenge_page):
        doi = req_parsed.path.lstrip("/")
        if doi:
            record["crossref_fallback"] = _query_crossref_doi(doi)

    return record


def _title_tokens(title: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", title.lower()) if len(t) >= 3}


def _audit_external_urls(
    parsed_pages: dict[str, PageDOMParser],
    live_fetch: bool,
    citations_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect all unique external http(s) URLs across rendered pages and verify live in parallel."""
    url_pages: dict[str, set[str]] = {}
    url_texts: dict[str, set[str]] = {}

    for page_rel, dom in parsed_pages.items():
        for anchor in dom.anchors:
            href = anchor["href"]
            if not href.startswith(("http://", "https://")):
                continue
            url_pages.setdefault(href, set()).add(page_rel)
            if anchor["text"]:
                url_texts.setdefault(href, set()).add(anchor["text"])

    unique_urls = sorted(url_pages.keys())
    if not live_fetch:
        records = [
            {
                "url": u,
                "http_status": None,
                "final_url": u,
                "title": "",
                "citation_title": "",
                "citation_author": [],
                "og_title": "",
                "description": "",
                "body_snippet": "",
                "is_banned_secondary_domain": _host_is_banned(urllib.parse.urlparse(u).netloc),
                "cited_in_pages": sorted(url_pages[u]),
                "anchor_texts": sorted(url_texts.get(u, set())),
                "error": "live_fetch_disabled",
            }
            for u in unique_urls
        ]
    else:
        records_by_url: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(
                    _fetch_single_external_url,
                    u,
                    sorted(url_pages[u]),
                    sorted(url_texts.get(u, set())),
                ): u
                for u in unique_urls
            }
            for fut in concurrent.futures.as_completed(futs):
                u = futs[fut]
                records_by_url[u] = fut.result()
        records = [records_by_url[u] for u in unique_urls]

    url_to_cit: dict[str, dict[str, Any]] = {}
    if citations_map:
        for cit in citations_map.values():
            if cit.get("url"):
                url_to_cit[_normalize_url(cit["url"])] = cit

    crossref_title_mismatches: list[dict[str, str]] = []
    for r in records:
        cf = r.get("crossref_fallback")
        if cf and cf.get("crossref_http_status") == 200:
            cit = url_to_cit.get(_normalize_url(r["url"]))
            if cit and cit.get("title"):
                exp_toks = _title_tokens(cit["title"])
                obs_toks = _title_tokens(cf.get("crossref_title", ""))
                overlap = len(exp_toks & obs_toks) / max(1, len(exp_toks))
                r["crossref_title_overlap"] = round(overlap, 3)
                if overlap < 0.4:
                    crossref_title_mismatches.append({
                        "url": r["url"],
                        "claimed_title": cit["title"],
                        "crossref_title": cf.get("crossref_title", ""),
                    })

    banned = [r["url"] for r in records if r["is_banned_secondary_domain"]]
    ok_2xx = sum(1 for r in records if r["http_status"] is not None and 200 <= r["http_status"] < 300)
    doi_waf_with_crossref = sum(
        1
        for r in records
        if r.get("crossref_fallback", {}).get("crossref_http_status") == 200
    )
    unresolved_errors = [
        {"url": r["url"], "http_status": r["http_status"], "error": r["error"]}
        for r in records
        if live_fetch
        and (r["http_status"] is None or r["http_status"] >= 400)
        and r.get("crossref_fallback", {}).get("crossref_http_status") != 200
    ]

    return {
        "live_fetch_enabled": live_fetch,
        "unique_external_urls_count": len(unique_urls),
        "http_2xx_count": ok_2xx,
        "doi_waf_crossref_verified_count": doi_waf_with_crossref,
        "crossref_title_mismatches": crossref_title_mismatches,
        "banned_secondary_domain_urls": banned,
        "unresolved_external_errors": unresolved_errors,
        "records": records,
    }


def _inspect_plotly_widgets(dom: PageDOMParser) -> tuple[int, bool, list[str]]:
    """Return (n_plotly_widgets, has_plotly_animation, raw_json_strings) excluding crosstalk filters."""
    n_plotly = 0
    has_anim = False
    plotly_blobs: list[str] = []

    for _, raw_payload in dom.plotly_json_payloads:
        if not raw_payload:
            continue
        try:
            parsed = json.loads(raw_payload)
        except json.JSONDecodeError:
            continue
        x_obj = parsed.get("x")
        if not isinstance(x_obj, dict):
            continue
        if "data" in x_obj and "layout" in x_obj:
            n_plotly += 1
            plotly_blobs.append(raw_payload)
            if '"frames"' in raw_payload or '"transition"' in raw_payload:
                has_anim = True

    return n_plotly, has_anim, plotly_blobs


def _audit_experiment_dom(
    manifest_experiments: list[dict[str, Any]],
    parsed_pages: dict[str, PageDOMParser],
) -> list[dict[str, Any]]:
    """Run visual, Plotly animation, Unified SVG diagram, and Reviewer Drawer checks across 37 experiments."""
    results: list[dict[str, Any]] = []
    for exp in manifest_experiments:
        exp_id = exp["exp_id"]
        category = exp["category"]
        page_rel = f"experiments/{exp_id}.html"
        dom = parsed_pages.get(page_rel)
        if dom is None:
            results.append({
                "exp_id": exp_id,
                "page": page_rel,
                "missing_rendered_page": True,
                "category": category,
            })
            continue

        has_big_idea = "big-idea-callout" in dom.classes_seen
        has_lineage = "lineage-bar" in dom.classes_seen
        has_svg_diag = ("imm-svg-panel" in dom.classes_seen) or dom.has_imm_svg_aria
        has_full_badge = "imm-scope-pill" in dom.classes_seen

        n_plotly, has_anim, plotly_blobs = _inspect_plotly_widgets(dom)
        combined_stats_text = dom.visible_text + " " + " ".join(plotly_blobs)
        has_corr_stats = bool(_CORRELATION_RE.search(combined_stats_text))

        has_drawer_tag = "reviewer-audit-drawer" in dom.classes_seen
        drawer_plus_footer = f"{dom.drawer_text} {dom.sig_footer_text}".strip()
        has_author_lbl = bool(re.search(r"Author\s*/\s*Builder\s*Model", drawer_plus_footer, re.IGNORECASE))
        has_reviewer_lbl = bool(
            re.search(r"Reviewer\s*Signature|Review\s*Status", drawer_plus_footer, re.IGNORECASE)
        )
        has_reviewer_drawer = has_drawer_tag and has_author_lbl and has_reviewer_lbl

        diagram_rule_ok = (
            (has_svg_diag is True and category == "component_test")
            or (has_svg_diag is False and category == "full_model_benchmark")
        )
        full_badge_ok = (category != "full_model_benchmark") or has_full_badge

        results.append({
            "exp_id": exp_id,
            "page": page_rel,
            "category": category,
            "has_big_idea_callout": has_big_idea,
            "has_lineage_bar": has_lineage,
            "has_imm_svg_diagram": has_svg_diag,
            "has_full_model_badge": has_full_badge,
            "diagram_rule_ok": diagram_rule_ok,
            "full_model_badge_ok": full_badge_ok,
            "n_plotly_widgets": n_plotly,
            "has_plotly_animation": has_anim,
            "has_correlation_stats": has_corr_stats,
            "has_reviewer_drawer": has_reviewer_drawer,
            "has_author_label": has_author_lbl,
            "has_reviewer_label": has_reviewer_lbl,
        })

    return results


def _load_summary_sd_lookup(citations_path: Path) -> dict[tuple[str, str], list[tuple[float, float]]]:
    """Load (exp_id, model_variant) -> [(primary_score, primary_score_sd), ...] from imm_summary_metrics_verified.csv."""
    import csv

    sum_csv = citations_path.parent / "imm_summary_metrics_verified.csv"
    lookup: dict[tuple[str, str], list[tuple[float, float]]] = {}
    if not sum_csv.is_file():
        return lookup
    with sum_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            eid = (row.get("exp_id") or "").strip()
            mv = (row.get("model_variant") or "").strip()
            ps_raw = (row.get("primary_score") or "").strip()
            sd_raw = (row.get("primary_score_sd") or "").strip()
            if not eid or not mv or not ps_raw or ps_raw == "NA":
                continue
            ps = float(ps_raw)
            sd = 0.0 if (not sd_raw or sd_raw == "NA") else float(sd_raw)
            lookup.setdefault((eid, mv), []).append((ps, sd))
    return lookup


def _extract_plotly_strings(obj: Any) -> list[str]:
    """Recursively collect hover/title/text strings inside a Plotly JSON object."""
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_extract_plotly_strings(v))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("text", "hovertext", "title"):
                out.extend(_extract_plotly_strings(v))
            elif isinstance(v, (dict, list)) and k in ("data", "frames", "layout"):
                out.extend(_extract_plotly_strings(v))
    return out


def _audit_plotly_widgets_deep(
    parsed_pages: dict[str, PageDOMParser],
    sd_lookup: dict[tuple[str, str], list[tuple[float, float]]],
) -> dict[str, Any]:
    """Inspect every Plotly JSON widget across all pages for NA leaks, legend artifacts, frame parity, and error_y accuracy."""
    na_json_re = re.compile(r"NA%|:\s*NA\b|=\s*NA\b|\(NA\)")
    json_na_leaks: list[dict[str, Any]] = []
    legend_artifacts: list[dict[str, Any]] = []
    frame_mismatches: list[dict[str, Any]] = []
    error_y_mismatches: list[dict[str, Any]] = []
    error_y_points_checked = 0
    plotly_widgets_checked = 0

    for page_rel, dom in parsed_pages.items():
        exp_id = Path(page_rel).stem if page_rel.startswith("experiments/") else ""
        w_idx = 0
        for _, raw_payload in dom.plotly_json_payloads:
            if not raw_payload:
                continue
            try:
                parsed = json.loads(raw_payload)
            except json.JSONDecodeError:
                continue
            x_obj = parsed.get("x")
            if not isinstance(x_obj, dict) or "data" not in x_obj or "layout" not in x_obj:
                continue

            plotly_widgets_checked += 1
            data_traces = x_obj.get("data") or []
            frames = x_obj.get("frames") or []

            # 1) NA% / : NA / = NA / (NA) inside Plotly layout titles or trace hover text
            for s in _extract_plotly_strings(x_obj):
                hits = na_json_re.findall(s)
                if hits:
                    json_na_leaks.append({
                        "page": page_rel,
                        "widget": w_idx,
                        "hits": hits[:5],
                        "sample": s[:160],
                    })

            # 2) Legend artifacts (<br or IMM_Secondary) in data and frames
            base_names: list[str] = []
            for ti, tr in enumerate(data_traces):
                if not isinstance(tr, dict):
                    continue
                nm = str(tr.get("name") or "")
                base_names.append(nm)
                if "IMM_Secondary" in nm or "<br" in nm.lower():
                    legend_artifacts.append({
                        "page": page_rel,
                        "widget": w_idx,
                        "zone": "data",
                        "trace": ti,
                        "name": nm,
                    })

            # 3) Animation frame trace count & ordered name consistency
            for fi, fr in enumerate(frames):
                fdata = fr.get("data") or []
                fnames = [str(tr.get("name") or "") for tr in fdata if isinstance(tr, dict)]
                if len(fdata) != len(data_traces) or fnames != base_names:
                    frame_mismatches.append({
                        "page": page_rel,
                        "widget": w_idx,
                        "frame": fr.get("name", fi),
                        "base_names": base_names,
                        "frame_names": fnames,
                    })
                for ti, tr in enumerate(fdata):
                    if isinstance(tr, dict):
                        nm = str(tr.get("name") or "")
                        if "IMM_Secondary" in nm or "<br" in nm.lower():
                            legend_artifacts.append({
                                "page": page_rel,
                                "widget": w_idx,
                                "zone": f"frame:{fr.get('name', fi)}",
                                "trace": ti,
                                "name": nm,
                            })

            # 4) error_y length & numerical CSV alignment in both base data and every frame
            trace_collections: list[tuple[str, list[Any]]] = [("base", data_traces)]
            for fi, fr in enumerate(frames):
                trace_collections.append((f"frame:{fr.get('name', fi)}", fr.get("data") or []))

            for scope_lbl, tr_list in trace_collections:
                for ti, tr in enumerate(tr_list):
                    if not isinstance(tr, dict):
                        continue
                    ey = tr.get("error_y")
                    if not isinstance(ey, dict) or "array" not in ey:
                        continue
                    arr = ey.get("array")
                    ys = tr.get("y")
                    if not isinstance(arr, list) or not isinstance(ys, list) or len(arr) != len(ys):
                        error_y_mismatches.append({
                            "page": page_rel,
                            "widget": w_idx,
                            "scope": scope_lbl,
                            "trace": tr.get("name", ti),
                            "reason": f"array len {len(arr) if isinstance(arr, list) else type(arr).__name__} != y len {len(ys) if isinstance(ys, list) else type(ys).__name__}",
                        })
                        continue
                    tname = str(tr.get("name") or "")
                    cands = sd_lookup.get((exp_id, tname), [])
                    for pt_i, (yv, sdv) in enumerate(zip(ys, arr)):
                        error_y_points_checked += 1
                        if yv is None or sdv is None:
                            continue
                        if cands:
                            # Match primary_score and verify primary_score_sd matches within 1e-5
                            y_matches = [c_sd for (c_ps, c_sd) in cands if abs(c_ps - float(yv)) <= 1e-5]
                            if y_matches and not any(abs(m_sd - float(sdv)) <= 1e-5 for m_sd in y_matches):
                                error_y_mismatches.append({
                                    "page": page_rel,
                                    "widget": w_idx,
                                    "scope": scope_lbl,
                                    "trace": tname,
                                    "point_idx": pt_i,
                                    "y": float(yv),
                                    "plotted_sd": float(sdv),
                                    "expected_sds": y_matches,
                                })

            w_idx += 1

    return {
        "plotly_widgets_checked": plotly_widgets_checked,
        "plotly_error_y_points_checked": error_y_points_checked,
        "plotly_json_na_leaks": json_na_leaks,
        "plotly_legend_artifacts": legend_artifacts,
        "plotly_animation_frame_mismatches": frame_mismatches,
        "plotly_error_y_mismatches": error_y_mismatches,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify rendered IMM Quarto Atlas HTML pages, internal links, DOM rules, and live external URLs."
    )
    parser.add_argument("--site-dir", default="atlas/_site", help="Rendered Quarto _site directory")
    parser.add_argument(
        "--manifest",
        default="docs/quarto_atlas/verified_experiments_manifest.json",
        help="Path to verified_experiments_manifest.json",
    )
    parser.add_argument(
        "--citations",
        default="atlas/data/canonical_citations.json",
        help="Path to canonical_citations.json",
    )
    parser.add_argument(
        "--out-json",
        default="docs/quarto_atlas/live_opened_citations_audit.json",
        help="Output audit JSON path",
    )
    parser.add_argument(
        "--live-fetch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch every unique external URL live via urllib (default: True)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    site_dir = Path(args.site_dir)
    manifest_path = Path(args.manifest)
    citations_path = Path(args.citations)
    out_json_path = Path(args.out_json)

    if not site_dir.is_dir():
        print(f"ERROR: site directory not found: {site_dir}", file=sys.stderr)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    citations_raw = json.loads(citations_path.read_text(encoding="utf-8"))
    citations_map: dict[str, dict[str, Any]] = citations_raw.get("citations", {})
    manifest_exps: list[dict[str, Any]] = manifest.get("experiments", [])

    manifest_exp_ids = [e["exp_id"] for e in manifest_exps]
    valid_exp_ids = set(manifest_exp_ids)
    valid_exp_slugs = {e["slug"] for e in manifest_exps if e.get("slug")}

    inventory = _discover_html_pages(site_dir, manifest_exp_ids)

    parsed_pages: dict[str, PageDOMParser] = {}
    total_home_leaks = 0
    total_user_leaks = 0
    total_worker_hits = 0
    total_exclusion_note_hits = 0
    excluded_token_findings: list[dict[str, str]] = []
    pandoc_raw_html_leaks: list[dict[str, Any]] = []
    plotly_html_overlay_leaks: list[dict[str, Any]] = []
    p_value_underflow_leaks: list[dict[str, Any]] = []
    na_pct_leaks: list[dict[str, Any]] = []

    for page_rel in inventory["pages"]:
        raw_html = (site_dir / page_rel).read_text(encoding="utf-8", errors="replace")
        dom = PageDOMParser()
        dom.feed(raw_html)
        dom.close()
        parsed_pages[page_rel] = dom

        raw_leaks = len(re.findall(r"<pre><code>&lt;", raw_html))
        if raw_leaks:
            pandoc_raw_html_leaks.append({"page": page_rel, "count": raw_leaks})

        p_zero_hits = len(re.findall(r"\bp\s*=\s*0\.00e\+00\b", raw_html, re.IGNORECASE))
        if p_zero_hits:
            p_value_underflow_leaks.append({"page": page_rel, "count": p_zero_hits})

        na_hits = len(re.findall(r"\bNA%", dom.visible_text))
        if na_hits:
            na_pct_leaks.append({"page": page_rel, "count": na_hits})

        for _, payload in dom.plotly_json_payloads:
            try:
                pobj = json.loads(payload)
                traces = pobj.get("x", {}).get("data", [])
                for tr in traces:
                    if isinstance(tr, dict) and tr.get("mode") == "markers+text":
                        txts = tr.get("text") or []
                        sample = txts[0] if isinstance(txts, list) and txts else str(txts)
                        if any(tag in str(sample) for tag in ("<b>", "<br>", "<code>")):
                            plotly_html_overlay_leaks.append({"page": page_rel, "trace": tr.get("name", "")})
                            break
            except Exception:  # noqa: BLE001
                pass

        leak_res = _scan_leaks_and_exclusions(page_rel, raw_html, dom)
        total_home_leaks += leak_res["home_path_leaks"]
        total_user_leaks += leak_res["username_leaks"]
        total_worker_hits += leak_res["worker_alias_hits"]
        total_exclusion_note_hits += leak_res["excluded_tokens_in_exclusion_notes"]
        excluded_token_findings.extend(leak_res["excluded_token_findings"])

    internal_audit = _check_internal_links(site_dir, parsed_pages, valid_exp_ids, valid_exp_slugs)
    uncited_audit = _scan_uncited_methods(parsed_pages, citations_map)
    external_audit = _audit_external_urls(parsed_pages, live_fetch=args.live_fetch, citations_map=citations_map)
    exp_dom_audit = _audit_experiment_dom(manifest_exps, parsed_pages)
    sd_lookup = _load_summary_sd_lookup(citations_path)
    plotly_deep_audit = _audit_plotly_widgets_deep(parsed_pages, sd_lookup)

    diagram_violations = [e["exp_id"] for e in exp_dom_audit if not e.get("diagram_rule_ok", False)]
    badge_violations = [e["exp_id"] for e in exp_dom_audit if not e.get("full_model_badge_ok", False)]
    drawer_missing = [e["exp_id"] for e in exp_dom_audit if not e.get("has_reviewer_drawer", False)]

    pandoc_leaks_total = sum(x["count"] for x in pandoc_raw_html_leaks)
    na_pct_hits_total = sum(x["count"] for x in na_pct_leaks)

    summary = {
        "pages_discovered": inventory["discovered_count"],
        "pages_expected": inventory["expected_count"],
        "page_count_ok": inventory["count_ok"],
        "home_path_leaks": total_home_leaks,
        "username_leaks": total_user_leaks,
        "worker_alias_hits": total_worker_hits,
        "excluded_token_findings_count": len(excluded_token_findings),
        "excluded_tokens_in_exclusion_notes": total_exclusion_note_hits,
        "pandoc_raw_html_leaks_count": pandoc_leaks_total,
        "na_pct_hits": na_pct_hits_total,
        "plotly_json_na_leaks_count": len(plotly_deep_audit["plotly_json_na_leaks"]),
        "plotly_legend_artifacts_count": len(plotly_deep_audit["plotly_legend_artifacts"]),
        "plotly_animation_frame_mismatches_count": len(plotly_deep_audit["plotly_animation_frame_mismatches"]),
        "plotly_error_y_points_checked": plotly_deep_audit["plotly_error_y_points_checked"],
        "plotly_error_y_mismatches_count": len(plotly_deep_audit["plotly_error_y_mismatches"]),
        "plotly_canvas_html_overlay_count": len(plotly_html_overlay_leaks),
        "p_value_underflow_zero_count": len(p_value_underflow_leaks),
        "internal_links_checked": internal_audit["total_internal_links_checked"],
        "broken_internal_links_count": len(internal_audit["broken_internal_links"]),
        "unmanifested_experiment_targets_count": len(internal_audit["unmanifested_experiment_targets"]),
        "verified_method_mentions": uncited_audit["verified_method_mentions"],
        "unlinked_method_mentions_count": len(uncited_audit["unlinked_method_mentions"]),
        "unique_external_urls": external_audit["unique_external_urls_count"],
        "external_http_2xx_count": external_audit["http_2xx_count"],
        "external_doi_crossref_verified_count": external_audit["doi_waf_crossref_verified_count"],
        "crossref_title_mismatches_count": len(external_audit["crossref_title_mismatches"]),
        "banned_secondary_domains_count": len(external_audit["banned_secondary_domain_urls"]),
        "unresolved_external_errors_count": len(external_audit["unresolved_external_errors"]),
        "experiment_pages_audited": len(exp_dom_audit),
        "diagram_rule_violations_count": len(diagram_violations),
        "full_model_badge_violations_count": len(badge_violations),
        "reviewer_drawer_missing_count": len(drawer_missing),
    }

    report = {
        "schema": "imm_atlas_links_and_citations_audit_v1",
        "signed_by_model": "Gemini 4 Flash",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "site_dir": str(site_dir),
        "summary": summary,
        "page_inventory": inventory,
        "leaks_and_exclusions": {
            "home_path_leaks": total_home_leaks,
            "username_leaks": total_user_leaks,
            "worker_alias_hits": total_worker_hits,
            "excluded_tokens_in_exclusion_notes": total_exclusion_note_hits,
            "excluded_token_findings": excluded_token_findings,
            "pandoc_raw_html_leaks": pandoc_raw_html_leaks,
            "na_pct_leaks": na_pct_leaks,
            "plotly_html_overlay_leaks": plotly_html_overlay_leaks,
            "p_value_underflow_leaks": p_value_underflow_leaks,
        },
        "plotly_deep_audit": plotly_deep_audit,
        "internal_link_audit": internal_audit,
        "uncited_method_audit": uncited_audit,
        "external_url_audit": external_audit,
        "experiment_dom_audit": exp_dom_audit,
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Crisp <= 12-line summary
    print(f"IMM Atlas Audit (signed_by_model: Gemini 4 Flash) -> {out_json_path}")
    print(f"Pages: {summary['pages_discovered']}/{summary['pages_expected']} (ok={summary['page_count_ok']})")
    print(
        f"Leaks: home={total_home_leaks}, user={total_user_leaks}, worker_alias={total_worker_hits}, "
        f"excluded_flags={len(excluded_token_findings)} (notes={total_exclusion_note_hits}), "
        f"raw_html_leaks={pandoc_leaks_total}, na_pct_hits={na_pct_hits_total}, "
        f"html_overlay={len(plotly_html_overlay_leaks)}, p_zero={len(p_value_underflow_leaks)}"
    )
    print(
        f"Plotly JSON ({plotly_deep_audit['plotly_widgets_checked']} widgets, {plotly_deep_audit['plotly_error_y_points_checked']} error_y pts): "
        f"json_na={summary['plotly_json_na_leaks_count']}, legend_artifacts={summary['plotly_legend_artifacts_count']}, "
        f"frame_mismatches={summary['plotly_animation_frame_mismatches_count']}, error_y_mismatches={summary['plotly_error_y_mismatches_count']}"
    )
    print(
        f"Internal links: {summary['internal_links_checked']} checked, "
        f"broken={summary['broken_internal_links_count']}, unmanifested={summary['unmanifested_experiment_targets_count']}"
    )
    print(
        f"Method citations: verified={summary['verified_method_mentions']}, "
        f"unlinked={summary['unlinked_method_mentions_count']}"
    )
    print(
        f"External URLs ({'LIVE' if args.live_fetch else 'SKIPPED'}): {summary['unique_external_urls']} unique, "
        f"2xx={summary['external_http_2xx_count']}, crossref_doi={summary['external_doi_crossref_verified_count']}, "
        f"crossref_mismatch={summary['crossref_title_mismatches_count']}, "
        f"banned={summary['banned_secondary_domains_count']}, errors={summary['unresolved_external_errors_count']}"
    )
    print(
        f"Experiment DOM (37): diagram_violations={len(diagram_violations)}, "
        f"badge_violations={len(badge_violations)}, drawer_missing={len(drawer_missing)}"
    )

    hard_fail = any([
        not inventory["count_ok"],
        total_home_leaks > 0,
        total_user_leaks > 0,
        total_worker_hits > 0,
        len(excluded_token_findings) > 0,
        pandoc_leaks_total > 0,
        na_pct_hits_total > 0,
        summary["plotly_json_na_leaks_count"] > 0,
        summary["plotly_legend_artifacts_count"] > 0,
        summary["plotly_animation_frame_mismatches_count"] > 0,
        summary["plotly_error_y_mismatches_count"] > 0,
        len(plotly_html_overlay_leaks) > 0,
        len(p_value_underflow_leaks) > 0,
        len(internal_audit["broken_internal_links"]) > 0,
        len(internal_audit["unmanifested_experiment_targets"]) > 0,
        len(uncited_audit["unlinked_method_mentions"]) > 0,
        len(external_audit["crossref_title_mismatches"]) > 0,
        len(external_audit["banned_secondary_domain_urls"]) > 0,
        len(external_audit["unresolved_external_errors"]) > 0,
        len(diagram_violations) > 0,
        len(badge_violations) > 0,
        len(drawer_missing) > 0,
    ])
    return 1 if hard_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
