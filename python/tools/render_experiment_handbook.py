#!/usr/bin/env python3
"""Regenerate the motion/emit handbook HTML from a ledger JSON.

Hand-written math stays in python/tools/handbook/math_sections.html.
Experiment tables are rendered from the ledger. This script does not
rescore anything.

Lookup order when --ledger is omitted:
  1. $IMM_EXPERIMENT_LEDGER
  2. The Project-store ledger (docs/experiment-ledger.json)
  3. python/tools/handbook/fallback_ledger.json

The store ledger wins when it normalizes to at least one module.
A ledger may use this script's schema (schema = "imm-handbook-v1")
or a close cousin: modules / methods / experiments, verdict|status,
works|what_works, does_not|fails, code paths, doc links.

Examples:
  python python/tools/render_experiment_handbook.py \\
      --out docs/motion-and-emit-math.html

  python python/tools/render_experiment_handbook.py \\
      --ledger /path/to/experiment-ledger.json \\
      --out docs/motion-and-emit-math.html \\
      --out /path/to/Downloads/motion-and-emit-math.html
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

SCHEMA = "imm-handbook-v1"
STORE_LEDGER = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/"
    "cursor_agent_stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/"
    "files/docs/experiment-ledger.json"
)

FAIL_WORDS = ("FAIL", "FALSIF", "LEAK", "BROKEN", "HARMFUL")
PARTIAL_WORDS = ("PARTIAL", "VOID", "ABSENT", "PENDING", "MIXED", "STICK", "SPLIT")
PASS_WORDS = (
    "PASS",
    "SURVIVE",
    "VERIFIED",
    "HOLDS",
    "CLEAN",
    "PUBLIC_BEAT",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def badge_class(verdict: str) -> str:
    upper = verdict.upper()
    fail = any(word in upper for word in FAIL_WORDS)
    partial = any(word in upper for word in PARTIAL_WORDS) or "INVALIDAT" in upper
    ok = any(word in upper for word in PASS_WORDS)
    if sum((fail, partial, ok)) > 1:
        return "partial"
    if fail:
        return "fail"
    if ok:
        return "pass"
    return "partial"


def esc(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def as_list(value: object) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        rows = []
        for key, item in value.items():
            if isinstance(item, dict):
                row = dict(item)
                row.setdefault("id", str(key))
                row.setdefault("name", row.get("title") or str(key))
                rows.append(row)
            else:
                rows.append({"name": str(key), "numbers": item})
        return rows
    return [value]


def numbers_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            if isinstance(item, (dict, list, bool)) or item is None:
                item = json.dumps(item, ensure_ascii=False)
            parts.append(f"{key}={item}")
        return "; ".join(parts)
    if isinstance(value, list):
        return "; ".join(numbers_text(item) for item in value if numbers_text(item))
    return str(value)


def safe_href(raw: object) -> str:
    href = str(raw or "").strip()
    if not href or href.startswith(("#", "javascript:", "data:")):
        return ""
    if href.startswith(("http://", "https://", "./", "../")):
        return href
    if re.fullmatch(r"[A-Za-z0-9_./#?=&%~+-]+", href):
        return href
    return ""


def norm_code(value: object) -> list[dict]:
    rows = []
    for item in as_list(value):
        if isinstance(item, str):
            rows.append({"path": item, "lines": "", "symbol": "", "note": ""})
            continue
        if not isinstance(item, dict):
            continue
        path = item.get("path") or item.get("file") or item.get("repo") or ""
        lines = item.get("lines") or item.get("line") or item.get("span") or ""
        symbol = item.get("symbol") or item.get("entry") or ""
        note = str(item.get("note") or "")
        ref = str(item.get("ref") or item.get("branch") or "")
        on_main = item.get("on_main", True)
        if ref and on_main is False:
            branch_note = f"branch {ref}; not on main"
            note = f"{note} {branch_note}".strip() if note else branch_note
        elif ref and not note:
            note = ref
        if path or symbol:
            rows.append(
                {
                    "path": str(path),
                    "lines": str(lines),
                    "symbol": str(symbol),
                    "note": str(note),
                }
            )
    return rows


def norm_docs(value: object) -> list[dict]:
    rows = []
    for item in as_list(value):
        if isinstance(item, str):
            href = safe_href(item)
            label = item
            if href:
                rows.append({"label": label, "href": href})
            continue
        if not isinstance(item, dict):
            continue
        href = safe_href(item.get("href") or item.get("path") or item.get("url") or "")
        label = item.get("label") or item.get("title") or item.get("name") or href
        if label:
            rows.append({"label": str(label), "href": href})
    return rows


def first_text(row: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def arm_rows(raw: dict) -> list[dict]:
    rows = []
    for arm in as_list(raw.get("arms")):
        if isinstance(arm, str):
            rows.append({"name": arm, "verdict": "", "note": ""})
            continue
        if not isinstance(arm, dict):
            continue
        rows.append(
            {
                "name": str(arm.get("name") or arm.get("id") or "arm"),
                "verdict": str(arm.get("verdict") or arm.get("status") or ""),
                "note": str(arm.get("note") or ""),
            }
        )
    return rows


def arm_phrase(arm: dict) -> str:
    label = arm["name"]
    if arm["verdict"]:
        label = f"{label} {arm['verdict']}"
    if arm["note"]:
        label = f"{label} ({arm['note']})"
    return label


def store_doc_links(raw: dict) -> list[dict]:
    links = []
    seen = set()
    for item in as_list(raw.get("store_docs")):
        if not isinstance(item, str):
            continue
        path = item.strip()
        if not path.startswith("docs/") or not path.endswith(".md"):
            continue
        name = Path(path).name
        if name in seen:
            continue
        seen.add(name)
        links.append({"label": name, "href": name})
    pr = raw.get("pr")
    if isinstance(pr, str) and pr.startswith(("http://", "https://")):
        links.append({"label": "PR", "href": pr})
    repo_file = raw.get("repo_file")
    if isinstance(repo_file, str) and repo_file.strip():
        links.append({"label": repo_file.strip(), "href": ""})
    return links


def norm_entry(raw: object, prefix: str = "") -> dict:
    if isinstance(raw, str):
        raw = {"name": raw}
    if not isinstance(raw, dict):
        raw = {"name": str(raw)}
    name = first_text(raw, ("name", "method", "title", "id")) or "untitled"
    if prefix and not name.startswith(prefix):
        name = f"{prefix} — {name}"
    verdict = first_text(raw, ("verdict", "status", "result", "label", "standing"))
    works = first_text(raw, ("works", "what_works", "survives", "buys", "holds"))
    does_not = first_text(raw, ("does_not", "what_fails", "fails", "doesnt", "does_not_work"))
    summary = first_text(raw, ("summary",))
    note = first_text(raw, ("note",))
    arms = arm_rows(raw)
    held = [arm_phrase(arm) for arm in arms if badge_class(arm["verdict"]) == "pass"]
    missed = [arm_phrase(arm) for arm in arms if badge_class(arm["verdict"]) != "pass"]
    kind = badge_class(verdict)
    prose = summary or note
    if not works and not does_not and prose:
        if kind == "fail":
            does_not = prose
            if held:
                works = "Still holds: " + "; ".join(held)
        elif kind == "pass":
            works = prose
            if missed:
                does_not = "Misses: " + "; ".join(missed)
        else:
            works = prose
            if missed:
                does_not = "Misses: " + "; ".join(missed)
    elif not does_not and missed and kind != "pass":
        does_not = "Misses: " + "; ".join(missed)
    elif not works and prose and kind != "fail":
        works = prose
    docs = norm_docs(raw.get("docs") or raw.get("sources") or raw.get("verdicts"))
    docs.extend(store_doc_links(raw))
    pr = raw.get("pr")
    if isinstance(pr, str) and pr.startswith(("http://", "https://")):
        if not any(link["href"] == pr for link in docs):
            docs.append({"label": "PR", "href": pr})
    return {
        "name": name,
        "verdict": verdict,
        "verify": first_text(raw, ("verify",)),
        "works": works,
        "does_not": does_not,
        "numbers": numbers_text(raw.get("numbers") or raw.get("key_numbers")),
        "later": first_text(raw, ("later", "later_reading", "correction", "standing_note")),
        "arms": arms,
        "code": norm_code(raw.get("code") or raw.get("code_paths") or raw.get("paths")),
        "docs": docs,
    }


def entries_of(module: dict) -> list[dict]:
    rows: list[dict] = []
    for method in as_list(module.get("methods")):
        if not isinstance(method, dict):
            rows.append(norm_entry(method))
            continue
        nested = method.get("experiments") or method.get("entries")
        if nested:
            parent_keys = (
                "verdict",
                "status",
                "result",
                "standing",
                "works",
                "what_works",
                "does_not",
                "fails",
                "numbers",
                "key_numbers",
                "summary",
                "note",
            )
            if any(method.get(key) not in (None, "", [], {}) for key in parent_keys):
                parent = dict(method)
                parent.pop("experiments", None)
                parent.pop("entries", None)
                rows.append(norm_entry(parent))
            prefix = first_text(method, ("name", "title", "id"))
            for item in as_list(nested):
                rows.append(norm_entry(item, prefix=prefix))
        else:
            rows.append(norm_entry(method))
    for item in as_list(module.get("entries") or module.get("experiments") or module.get("items")):
        rows.append(norm_entry(item))
    return rows


def norm_module(raw: object, index: int) -> dict:
    if isinstance(raw, str):
        raw = {"title": raw}
    if not isinstance(raw, dict):
        raw = {"title": str(raw)}
    title = first_text(raw, ("title", "name", "id")) or f"Module {index + 1}"
    slug = first_text(raw, ("id", "slug")) or re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    blurb = first_text(raw, ("blurb", "summary", "intro", "description"))
    return {
        "id": slug or f"module-{index + 1}",
        "title": title,
        "blurb": blurb,
        "entries": entries_of(raw),
    }


def load_modules(data: object) -> list[dict]:
    if isinstance(data, list):
        raw_modules = data
    elif isinstance(data, dict):
        raw_modules = None
        for key in ("modules", "groups", "sections"):
            if key in data:
                raw_modules = as_list(data[key])
                break
        if raw_modules is None:
            raw_modules = []
    else:
        raw_modules = []
    modules = [norm_module(module, i) for i, module in enumerate(raw_modules)]
    if isinstance(data, dict) and data.get("repo_results"):
        modules.append(
            norm_module(
                {
                    "id": "repo-results",
                    "title": "Older repo RESULTS notes",
                    "summary": (
                        "Result files already in the repository. A label here is that "
                        "file's own scope. The campaign modules above are the standing record."
                    ),
                    "entries": data["repo_results"],
                },
                len(modules),
            )
        )
    return modules


def usable(modules: list[dict]) -> bool:
    return any(module["entries"] for module in modules)


def resolve_ledger(explicit: str | None) -> tuple[Path, str]:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"ledger not found: {path}")
        return path, "cli"
    env = os.environ.get("IMM_EXPERIMENT_LEDGER", "").strip()
    if env:
        path = Path(env)
        if path.is_file():
            return path, "env"
        print(f"warning: IMM_EXPERIMENT_LEDGER missing, skipping {path}", file=sys.stderr)
    if STORE_LEDGER.is_file():
        return STORE_LEDGER, "store"
    fallback = Path(__file__).resolve().parent / "handbook" / "fallback_ledger.json"
    if not fallback.is_file():
        raise SystemExit(f"no ledger found; expected {fallback}")
    return fallback, "fallback"


def load_ledger(path: Path) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        data = {"modules": data}
    modules = load_modules(data)
    if not usable(modules):
        raise SystemExit(f"ledger has no experiment rows: {path}")
    return data, modules


def render_code(rows: list[dict]) -> str:
    if not rows:
        return '<span class="muted">—</span>'
    bits = []
    for row in rows:
        parts = []
        if row["path"]:
            parts.append(f"<code>{esc(row['path'])}</code>")
        if row["symbol"]:
            parts.append(f"<code>{esc(row['symbol'])}</code>")
        if row["lines"]:
            parts.append(f"lines {esc(row['lines'])}")
        line = " ".join(parts) if parts else "—"
        if row["note"]:
            line += f'<span class="note">{esc(row["note"])}</span>'
        bits.append(f"<div class='codechip'>{line}</div>")
    return "".join(bits)


def render_docs(rows: list[dict]) -> str:
    if not rows:
        return '<span class="muted">—</span>'
    bits = []
    for row in rows:
        label = esc(row["label"])
        if row["href"]:
            bits.append(f'<a href="{esc(row["href"])}">{label}</a>')
        else:
            bits.append(label)
    return "<br>".join(bits)


def render_arms(arms: list[dict]) -> str:
    if not arms:
        return ""
    chips = []
    for arm in arms:
        label = arm["name"]
        verdict = arm["verdict"] or "—"
        chips.append(
            f'<span class="badge {badge_class(verdict)}">{esc(label)} {esc(verdict)}</span>'
        )
    return f'<div class="arms">{"".join(chips)}</div>'


def render_entry(entry: dict) -> str:
    later = ""
    if entry["later"]:
        later = f'<p class="later"><strong>Later.</strong> {esc(entry["later"])}</p>'
    numbers = ""
    if entry.get("verify"):
        numbers += f'<div class="nums">recompute {esc(entry["verify"])}</div>'
    if entry["numbers"]:
        numbers += f'<div class="nums">{esc(entry["numbers"])}</div>'
    verdict = entry["verdict"] or "—"
    return (
        "<tr>"
        f'<td><strong>{esc(entry["name"])}</strong>{later}</td>'
        f'<td><span class="badge {badge_class(verdict)}">{esc(verdict)}</span>{render_arms(entry.get("arms") or [])}{numbers}</td>'
        f'<td>{esc(entry["works"]) or "—"}</td>'
        f'<td>{esc(entry["does_not"]) or "—"}</td>'
        f'<td>{render_code(entry["code"])}</td>'
        f'<td>{render_docs(entry["docs"])}</td>'
        "</tr>"
    )


def render_module(module: dict) -> str:
    anchor = f'mod-{module["id"]}'
    blurb = f'<p>{esc(module["blurb"])}</p>' if module["blurb"] else ""
    rows = "".join(render_entry(entry) for entry in module["entries"])
    if not rows:
        rows = '<tr><td colspan="6">No rows in this module.</td></tr>'
    return f"""
<section class="module" id="{esc(anchor)}">
  <h2>{esc(module["title"])}</h2>
  {blurb}
  <div class="tablewrap">
  <table>
    <thead>
      <tr>
        <th>Method</th>
        <th>Verdict</th>
        <th>What works</th>
        <th>What does not</th>
        <th>Code</th>
        <th>Write-up</th>
      </tr>
    </thead>
    <tbody>
      {rows}
    </tbody>
  </table>
  </div>
</section>
"""


def toc_math(math_html: str) -> str:
    items = []
    for match in re.finditer(r'<h2 id="([^"]+)">([^<]+)</h2>', math_html):
        items.append(f'<li><a href="#{esc(match.group(1))}">{esc(match.group(2))}</a></li>')
    return "\n".join(items)


def toc_modules(modules: list[dict]) -> str:
    items = []
    for module in modules:
        items.append(
            f'<li><a href="#mod-{esc(module["id"])}">{esc(module["title"])}</a></li>'
        )
    return "\n".join(items)


SHELL = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Motion, emit, and what the experiments showed</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}]}});"></script>
  <style>
    :root {{
      --bg: #f6f3ee;
      --ink: #1c1915;
      --muted: #5c564c;
      --line: #d9d2c5;
      --card: #fffdf8;
      --accent: #0b5f4b;
      --pass: #e5f2ea;
      --pass-ink: #0d5c32;
      --fail: #f8e4e0;
      --fail-ink: #8d2218;
      --partial: #f3ead2;
      --partial-ink: #6d4e12;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font: 17px/1.55 "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
      color: var(--ink);
      background:
        radial-gradient(ellipse at 8% 0%, #e7efe8 0%, transparent 46%),
        radial-gradient(ellipse at 92% 8%, #efe6d6 0%, transparent 42%),
        var(--bg);
    }}
    .layout {{
      display: grid;
      grid-template-columns: 16rem minmax(0, 1fr);
      gap: 1.5rem;
      max-width: 76rem;
      margin: 0 auto;
      padding: 1.5rem 1.1rem 4rem;
    }}
    nav.toc {{
      position: sticky;
      top: 0.8rem;
      align-self: start;
      max-height: calc(100vh - 1.6rem);
      overflow: auto;
      background: var(--card);
      border: 1px solid var(--line);
      padding: 0.8rem 0.9rem;
      font-size: 0.86rem;
      line-height: 1.35;
    }}
    nav.toc strong {{ display: block; margin: 0.45rem 0 0.2rem; color: var(--accent); }}
    nav.toc ol {{ margin: 0; padding-left: 1.1rem; }}
    nav.toc a {{ color: var(--ink); text-decoration: none; }}
    nav.toc a:hover {{ text-decoration: underline; }}
    main {{ min-width: 0; }}
    h1 {{ font-size: 2rem; line-height: 1.15; margin: 0 0 0.35rem; }}
    h2 {{ font-size: 1.35rem; margin: 2rem 0 0.55rem; color: var(--accent); }}
    h3 {{ font-size: 1.05rem; margin: 1.3rem 0 0.35rem; }}
    p, li {{ color: var(--ink); }}
    .lede {{ color: var(--muted); margin-top: 0; }}
    .box, .module {{
      background: var(--card);
      border: 1px solid var(--line);
      padding: 0.9rem 1rem 0.2rem;
      margin: 1rem 0 1.2rem;
    }}
    .module {{ padding-bottom: 0.6rem; }}
    .box h2 {{ margin-top: 0; }}
    .tablewrap {{ overflow-x: auto; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 0.6rem 0 1rem;
      font-size: 0.92rem;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      text-align: left;
      padding: 0.45rem 0.4rem;
      vertical-align: top;
    }}
    th {{ color: var(--muted); font-weight: 600; }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.82em;
    }}
    .codepath, .note, .nums, .later, footer {{
      color: var(--muted);
      font-size: 0.92rem;
    }}
    .codechip {{ margin: 0 0 0.35rem; }}
    .codechip .note {{ display: block; }}
    .later {{ margin: 0.35rem 0 0; }}
    .badge {{
      display: inline-block;
      padding: 0.05rem 0.4rem;
      border-radius: 999px;
      font: 600 0.78rem/1.4 ui-sans-serif, system-ui, sans-serif;
      letter-spacing: 0.01em;
      white-space: nowrap;
    }}
    .badge.pass {{ background: var(--pass); color: var(--pass-ink); }}
    .badge.fail {{ background: var(--fail); color: var(--fail-ink); }}
    .badge.partial {{ background: var(--partial); color: var(--partial-ink); }}
    .arms {{ margin-top: 0.35rem; }}
    .arms .badge {{ margin: 0 0.2rem 0.2rem 0; white-space: normal; }}
    .katex-display {{ margin: 0.8rem 0; overflow-x: auto; }}
    footer {{ margin-top: 2rem; }}
    @media (max-width: 860px) {{
      .layout {{ grid-template-columns: 1fr; }}
      nav.toc {{ position: static; max-height: none; }}
    }}
  </style>
</head>
<body>
<div class="layout">
  <nav class="toc" aria-label="Contents">
    <strong>Math</strong>
    <ol>
      {toc_math}
    </ol>
    <strong>Experiments</strong>
    <ol>
      {toc_modules}
    </ol>
  </nav>
  <main>
    <h1>Motion, emit, and what the experiments showed</h1>
    <p class="lede">A reading copy for a masters student and for Brandon. Budget that the gates used: $C=256$ cabinets, $S=16$ slots, $d=64$. Math is hand-written. The tables are generated from the experiment ledger.</p>
    <p class="lede">Source for this copy: {source_note}</p>

    {math}

    <h2 id="experiments">Experiments by module</h2>
    <p>Verdict links are the write-ups that sit next to this file in the Project store (<code>docs/</code>). The git copy of this page does not vendor those write-ups. The code path is the pointer that lives in the repository. Line numbers are the function as of the branch named in the note. A line with no note is on the handbook branch.</p>
    {modules}

    <footer>
      <p>Regenerate after the ledger changes. From the Inventive-Machine-Model repo:</p>
      <p><code>python python/tools/render_experiment_handbook.py --ledger /path/to/experiment-ledger.json --out docs/motion-and-emit-math.html</code></p>
      <p>With no <code>--ledger</code>, the script uses <code>$IMM_EXPERIMENT_LEDGER</code>, then the Project-store ledger, then <code>python/tools/handbook/fallback_ledger.json</code>. Math stays in <code>python/tools/handbook/math_sections.html</code>. Copy the written HTML back to the Project store and to <code>~/Downloads/motion-and-emit-math.html</code> when those copies should match.</p>
    </footer>
  </main>
</div>
</body>
</html>
"""


def render_page(data: dict, modules: list[dict], math_html: str, source: Path, kind: str) -> str:
    note = ""
    for key in ("source", "honesty"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            note = value.strip()
            break
    source_note = f"{kind}: {source}"
    if note:
        source_note = f"{source_note}. {note}"
    page = SHELL.format(
        toc_math=toc_math(math_html),
        toc_modules=toc_modules(modules),
        source_note=esc(source_note),
        math=math_html,
        modules="".join(render_module(module) for module in modules),
    )
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", help="Path to experiment-ledger.json")
    parser.add_argument(
        "--math",
        default=str(Path(__file__).resolve().parent / "handbook" / "math_sections.html"),
        help="Hand-written math fragment",
    )
    parser.add_argument(
        "--out",
        action="append",
        required=True,
        help="Output HTML path. Repeat to write several copies.",
    )
    args = parser.parse_args()
    ledger_path, kind = resolve_ledger(args.ledger)
    data, modules = load_ledger(ledger_path)
    math_path = Path(args.math)
    if not math_path.is_file():
        raise SystemExit(f"math fragment not found: {math_path}")
    math_html = math_path.read_text(encoding="utf-8")
    if 'id="token-position"' not in math_html:
        raise SystemExit("math fragment is missing the token-position section")
    page = render_page(data, modules, math_html, ledger_path, kind)
    for raw in args.out:
        dest = Path(raw)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(page, encoding="utf-8")
        print(f"wrote {dest} ({len(modules)} modules, source={kind}:{ledger_path})")


if __name__ == "__main__":
    main()
