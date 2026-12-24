from pathlib import Path
from urllib.parse import quote
import base64
import html
import re

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.dependencies import authenticate_token

router = APIRouter(prefix="/api/curriculum", tags=["curriculum"])
# Most curriculum files are public; the token is only consulted for staff-only material.
_optional_bearer = HTTPBearer(auto_error=False)

import os

# In local dev: parents[4] = ml-dl-visualization root
# In Docker container (/app/app/api/...): parents list is too short
# Use env var override or try to resolve gracefully
_CURRICULUM_ENV = os.environ.get("CURRICULUM_DIR")
if _CURRICULUM_ENV:
    CURRICULUM_DIR = Path(_CURRICULUM_ENV)
else:
    try:
        CURRICULUM_DIR = Path(__file__).resolve().parents[4] / "curriculum"
    except IndexError:
        CURRICULUM_DIR = Path("/app/curriculum")  # fallback in container

# Primary format, fallback format
FILE_MAP = {
    "lecture": {
        "formats": [("lecture.pdf", "application/pdf"), ("lecture.md", "text/markdown")],
        "label": "講義",
    },
    "slides": {
        "formats": [("slides.pdf", "application/pdf"), ("slides.md", "text/markdown")],
        "label": "投影片",
    },
    "notebook": {
        "formats": [("notebook.ipynb", "application/x-ipynb+json")],
        "label": "Notebook",
    },
    "assignment": {
        "formats": [("assignment.pdf", "application/pdf"), ("assignment.md", "text/markdown")],
        "label": "作業",
    },
    "genai-terms": {
        "formats": [("genai-terms.md", "text/markdown")],
        "label": "名詞解說",
    },
    "rubric": {
        "formats": [("rubric.md", "text/markdown")],
        "label": "評量規準",
    },
    "teacher-guide": {
        "formats": [("teacher-guide.md", "text/markdown")],
        "label": "教師手冊",
        "staff_only": True,
    },
}


_IMG_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
             ".gif": "image/gif", ".webp": "image/webp", ".svg": "image/svg+xml"}


def _embed_asset(week_id: int, src: str) -> str | None:
    """Return a data: URI for a week-relative image, or None if unavailable.

    The HTML is downloaded as an attachment and opened from disk, where
    root-relative /api/... URLs cannot resolve, so figures must be inlined.
    """
    try:
        week_dir = (CURRICULUM_DIR / f"week-{week_id:02d}").resolve()
        path = (week_dir / src).resolve()
    except (OSError, ValueError):
        return None
    mime = _IMG_MIME.get(path.suffix.lower())
    if mime is None or not path.is_relative_to(week_dir) or not path.is_file():
        return None
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _inline(text: str, week_id: int | None = None) -> str:
    """Apply inline markdown (bold, inline code, images) to a text fragment."""
    def _img(m: "re.Match[str]") -> str:
        alt, src = m.group(1), m.group(2)
        if week_id is not None and not re.match(r'^(https?:|/|data:)', src):
            src = _embed_asset(week_id, src) or f"/api/curriculum/week/{week_id}/assets/{src}"
        return f'<img src="{src}" alt="{alt}" class="md-img" />'
    text = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', _img, text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'`(.+?)`', r'<code class="inline">\1</code>', text)
    return text


def _parse_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip('|').split('|')]


def _is_separator_row(line: str) -> bool:
    s = line.strip()
    if not (s.startswith('|') and s.endswith('|')):
        return False
    cells = _parse_row(line)
    return len(cells) >= 1 and all(re.match(r'^:?-+:?$', c) for c in cells)


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return len(s) > 1 and s.startswith('|') and s.endswith('|')


_PASSTHROUGH_RE = re.compile(r'```(svg|html)\n(.*?)\n```', re.DOTALL)


def _md_to_html(md_path: Path, title: str, week_id: int | None = None) -> str:
    """Convert markdown to a styled printable HTML page."""
    content = md_path.read_text(encoding="utf-8")

    # Extract raw SVG/HTML passthrough blocks before escaping, stash them,
    # and restore after rendering. Markers use NUL characters so they survive
    # html.escape untouched and cannot collide with user content.
    passthroughs: list[str] = []

    def _stash(m: "re.Match[str]") -> str:
        passthroughs.append(m.group(2))
        return f"\x00PASS{len(passthroughs) - 1}\x00"

    content = _PASSTHROUGH_RE.sub(_stash, content)
    escaped = html.escape(content)
    lines = escaped.split("\n")
    html_lines: list[str] = []
    in_code = False
    in_table = False
    pending_header: list[str] | None = None

    def flush_pending_header() -> None:
        nonlocal pending_header
        if pending_header is not None:
            html_lines.append(f"<p>| {' | '.join(pending_header)} |</p>")
            pending_header = None

    def close_table() -> None:
        nonlocal in_table
        if in_table:
            html_lines.append("</tbody></table>")
            in_table = False

    for line in lines:
        # Code fence toggling
        if line.startswith("```"):
            close_table()
            flush_pending_header()
            if in_code:
                html_lines.append("</code></pre>")
                in_code = False
            else:
                html_lines.append("<pre><code>")
                in_code = True
            continue
        if in_code:
            html_lines.append(line)
            continue

        # Table state machine
        if pending_header is not None:
            if _is_separator_row(line):
                html_lines.append('<table class="md-table">')
                header_cells = "".join(f"<th>{_inline(c, week_id)}</th>" for c in pending_header)
                html_lines.append(f"<thead><tr>{header_cells}</tr></thead><tbody>")
                in_table = True
                pending_header = None
                continue
            if line.strip() == "":
                continue  # tolerate blank line between header and separator
            flush_pending_header()  # was not a real table; fall through

        if in_table:
            if _is_table_row(line):
                cells = _parse_row(line)
                row = "".join(f"<td>{_inline(c, week_id)}</td>" for c in cells)
                html_lines.append(f"<tr>{row}</tr>")
                continue
            if line.strip() == "":
                continue  # tolerate blank lines inside a table
            close_table()  # non-table line ends the table; fall through

        if _is_table_row(line):
            pending_header = _parse_row(line)
            continue

        if line.strip() in ("---", "***", "___"):
            html_lines.append('<hr class="md-hr"/>')
        elif line.startswith("### "):
            html_lines.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("## "):
            html_lines.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("# "):
            html_lines.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("- "):
            html_lines.append(f"<li>{_inline(line[2:], week_id)}</li>")
        elif line.strip() == "":
            html_lines.append("<br/>")
        else:
            html_lines.append(f"<p>{_inline(line, week_id)}</p>")

    close_table()
    flush_pending_header()
    if in_code:
        html_lines.append("</code></pre>")

    body = "\n".join(html_lines)

    # Restore SVG/HTML passthroughs (markers survive escape as literal NULs)
    for i, raw in enumerate(passthroughs):
        body = body.replace(f"\x00PASS{i}\x00", raw)
    return f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  body {{ font-family: "Microsoft JhengHei", "Noto Sans TC", sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; line-height: 1.8; color: #333; }}
  h1 {{ color: #1e40af; border-bottom: 2px solid #3b82f6; padding-bottom: 8px; }}
  h2 {{ color: #1e3a5f; margin-top: 24px; }}
  h3 {{ color: #374151; }}
  pre {{ background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; overflow-x: auto; }}
  code {{ font-family: "Consolas", monospace; font-size: 14px; }}
  code.inline {{ background: #f3f4f6; padding: 2px 6px; border-radius: 4px; font-size: 13px; }}
  li {{ margin-left: 20px; }}
  hr.md-hr {{ border: 0; border-top: 1px solid #d1d5db; margin: 24px 0; }}
  img.md-img, figure.md-figure svg {{ max-width: 100%; height: auto; display: block; margin: 16px auto; }}
  figure.md-figure {{ margin: 20px 0; text-align: center; }}
  figure.md-figure figcaption {{ font-size: 13px; color: #6b7280; margin-top: 6px; }}
  table.md-table {{ border-collapse: collapse; width: 100%; margin: 16px 0; font-size: 14px; }}
  table.md-table th, table.md-table td {{ border: 1px solid #d1d5db; padding: 8px 12px; text-align: left; vertical-align: top; }}
  table.md-table thead {{ background: #eff6ff; }}
  table.md-table thead th {{ color: #1e3a5f; font-weight: 600; }}
  table.md-table tbody tr:nth-child(even) {{ background: #fafafa; }}
  mjx-container {{ overflow-x: auto; overflow-y: hidden; }}
  @media print {{
    body {{ margin: 20px; }}
    pre {{ white-space: pre-wrap; overflow-wrap: anywhere; }}
    figure.md-figure, img.md-img, pre {{ break-inside: avoid; }}
  }}
</style>
<script>
  window.MathJax = {{
    tex: {{
      inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
      displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
      processEscapes: true
    }},
    options: {{ skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }}
  }};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js" async></script>
</head>
<body>{body}</body>
</html>"""


@router.get("/week/{week_id}/assets/{subpath:path}")
async def get_curriculum_asset(week_id: int, subpath: str):
    """Serve per-week static assets (figures, images) with path-traversal protection."""
    if week_id < 1 or week_id > 18:
        raise HTTPException(404, "Invalid week")
    try:
        week_dir = (CURRICULUM_DIR / f"week-{week_id:02d}").resolve()
        asset_path = (week_dir / subpath).resolve()
    except (OSError, ValueError):
        raise HTTPException(400, "Invalid asset path")
    if not asset_path.is_relative_to(week_dir):
        raise HTTPException(400, "Invalid asset path")
    # Only figures are assets. Without this, week files (including the staff-only
    # teacher guide) could be fetched here, bypassing the download route's checks.
    if asset_path.suffix.lower() not in _IMG_MIME:
        raise HTTPException(404, "Asset not found")
    if not asset_path.is_file():
        raise HTTPException(404, "Asset not found")
    return FileResponse(asset_path)


def _html_download(html_content: str, ascii_name: str, label_name: str) -> HTMLResponse:
    return HTMLResponse(
        content=html_content,
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_name}"; '
                f"filename*=UTF-8''{quote(label_name)}"
            )
        },
    )


def _require_staff(credentials: HTTPAuthorizationCredentials | None) -> dict:
    """Teacher-only material: resolve the bearer token and insist on teacher/admin."""
    if credentials is None:
        raise HTTPException(401, "需要教師或管理員登入")
    user = authenticate_token(credentials.credentials)
    if user["role"] not in ("admin", "teacher"):
        raise HTTPException(403, "需要教師或管理員權限")
    return user


# Assessment toolkit (curriculum/assessment). Teacher-facing: templates carry answer keys.
ASSESSMENT_MAP = {
    "concept-quiz-template": ("concept-quiz-template.md", "概念理解測驗模板"),
    "satisfaction-survey": ("satisfaction-survey.md", "平台使用滿意度問卷"),
    "project-rubric": ("project-rubric.md", "期末專題評分表"),
}


@router.get("/assessment")
async def list_assessment_tools(
    credentials: HTTPAuthorizationCredentials | None = Depends(_optional_bearer),
):
    _require_staff(credentials)
    return {"tools": [
        {"key": key, "label": label, "url": f"/api/curriculum/assessment/{key}",
         "exists": (CURRICULUM_DIR / "assessment" / filename).is_file()}
        for key, (filename, label) in ASSESSMENT_MAP.items()
    ]}


@router.get("/assessment/{tool}")
async def download_assessment_tool(
    tool: str,
    credentials: HTTPAuthorizationCredentials | None = Depends(_optional_bearer),
):
    _require_staff(credentials)
    if tool not in ASSESSMENT_MAP:
        raise HTTPException(404, "Unknown assessment tool")
    filename, label = ASSESSMENT_MAP[tool]
    path = CURRICULUM_DIR / "assessment" / filename
    if not path.is_file():
        raise HTTPException(404, "Assessment tool not found")
    return _html_download(_md_to_html(path, label), f"{tool}.html", f"{label}.html")


@router.get("/week/{week_id}/{file_type}")
async def download_curriculum_file(
    week_id: int,
    file_type: str,
    credentials: HTTPAuthorizationCredentials | None = Depends(_optional_bearer),
):
    if week_id < 1 or week_id > 18:
        raise HTTPException(404, "Invalid week")
    if file_type not in FILE_MAP:
        raise HTTPException(404, f"Unknown file type: {file_type}")

    entry = FILE_MAP[file_type]
    if entry.get("staff_only"):
        _require_staff(credentials)
    week_dir = CURRICULUM_DIR / f"week-{week_id:02d}"

    # Try each format in priority order
    for filename, media_type in entry["formats"]:
        file_path = week_dir / filename
        if file_path.exists():
            if media_type == "text/markdown":
                # Convert markdown to styled HTML for better printability
                title = f"第 {week_id} 週 - {entry['label']}"
                return _html_download(
                    _md_to_html(file_path, title, week_id=week_id),
                    f"week-{week_id:02d}-{file_type}.html",
                    f"week-{week_id:02d}-{entry['label']}.html",
                )
            return FileResponse(
                path=file_path,
                media_type=media_type,
                filename=f"week-{week_id:02d}-{filename}",
            )

    raise HTTPException(404, f"File not found for week {week_id} {file_type}")


@router.get("/week/{week_id}")
async def list_curriculum_files(week_id: int):
    if week_id < 1 or week_id > 18:
        raise HTTPException(404, "Invalid week")

    week_dir = CURRICULUM_DIR / f"week-{week_id:02d}"
    available = {}
    for key, entry in FILE_MAP.items():
        found = False
        actual_format = None
        size = 0
        for filename, media_type in entry["formats"]:
            path = week_dir / filename
            if path.exists():
                found = True
                actual_format = media_type
                size = path.stat().st_size
                break
        available[key] = {
            "exists": found,
            "size": size,
            "format": actual_format,
            "label": entry["label"],
            "url": f"/api/curriculum/week/{week_id}/{key}",
        }
    return {"week": week_id, "files": available}
