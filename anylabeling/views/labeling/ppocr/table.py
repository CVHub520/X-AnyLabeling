"""Shared OTSL parsing and HTML rendering for previews and export."""

from html import escape as html_escape, unescape as html_unescape
import re

_TABLE_TOKEN_PATTERN = re.compile(
    r"<(fcel|ecel|lcel|ucel|xcel|nl)>",
    flags=re.IGNORECASE,
)
_TABLE_STYLE_TAG_PATTERN = re.compile(
    r"</?(?:b|strong|i|em|s|strike|del)>",
    flags=re.IGNORECASE,
)


def _decode_table_cell_payload(payload: str) -> tuple[str, bool, bool, bool]:
    text_payload = payload or ""
    lowered = text_payload.casefold()
    bold = "<b>" in lowered or "<strong>" in lowered
    italic = "<i>" in lowered or "<em>" in lowered
    strike = "<s>" in lowered or "<strike>" in lowered or "<del>" in lowered
    plain = _TABLE_STYLE_TAG_PATTERN.sub("", text_payload).strip()
    return html_unescape(plain), bold, italic, strike


def parse_table_tokens(
    content: str,
) -> (
    tuple[
        int,
        int,
        dict[tuple[int, int], tuple[str, bool, bool, bool]],
        dict[tuple[int, int], tuple[int, int]],
    ]
    | None
):
    matches = list(_TABLE_TOKEN_PATTERN.finditer(content or ""))
    if not matches:
        return None

    rows: list[list[tuple[str, str]]] = []
    current_row: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        token = match.group(1).casefold()
        payload_start = match.end()
        payload_end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(content)
        )
        payload = (content[payload_start:payload_end] or "").strip()
        if token == "nl":
            rows.append(current_row)
            current_row = []
            continue
        current_row.append((token, payload))
    if current_row:
        rows.append(current_row)
    while rows and not rows[-1]:
        rows.pop()
    if not rows:
        return (0, 0, {}, {})

    row_count = len(rows)
    col_count = max((len(row) for row in rows), default=0)
    for row in rows:
        if len(row) < col_count:
            row.extend([("ecel", "")] * (col_count - len(row)))

    owner: dict[tuple[int, int], tuple[int, int]] = {}
    states: dict[tuple[int, int], tuple[str, bool, bool, bool]] = {}

    for row_index, row in enumerate(rows):
        for col_index, (token, payload) in enumerate(row):
            cell = (row_index, col_index)
            if token in {"fcel", "ecel"}:
                owner[cell] = cell
                states[cell] = _decode_table_cell_payload(payload)
                continue
            if token == "lcel":
                owner[cell] = owner.get((row_index, col_index - 1), cell)
                continue
            if token == "ucel":
                owner[cell] = owner.get((row_index - 1, col_index), cell)
                continue
            if token == "xcel":
                left_anchor = owner.get((row_index, col_index - 1))
                up_anchor = owner.get((row_index - 1, col_index))
                owner[cell] = up_anchor or left_anchor or cell
                continue
            owner[cell] = cell

    for row_index in range(row_count):
        for col_index in range(col_count):
            cell = (row_index, col_index)
            owner.setdefault(cell, cell)
            states.setdefault(cell, ("", False, False, False))

    grouped_cells: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for cell, anchor in owner.items():
        grouped_cells.setdefault(anchor, []).append(cell)

    spans: dict[tuple[int, int], tuple[int, int]] = {}
    for cells in grouped_cells.values():
        if len(cells) <= 1:
            continue
        top = min(cell[0] for cell in cells)
        left = min(cell[1] for cell in cells)
        bottom = max(cell[0] for cell in cells)
        right = max(cell[1] for cell in cells)
        expected = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
        }
        cell_set = set(cells)
        if expected != cell_set:
            continue
        top_left = (top, left)
        spans[top_left] = (bottom - top + 1, right - left + 1)
        if not states.get(top_left, ("", False, False, False))[0]:
            for cell in sorted(cell_set):
                if states.get(cell, ("", False, False, False))[0]:
                    states[top_left] = states[cell]
                    break
        for cell in cell_set:
            if cell != top_left:
                states.pop(cell, None)

    return (row_count, col_count, states, spans)


def render_table_html(parsed, theme=None, render_cell=None) -> str:
    row_count, col_count, states, spans = parsed
    if row_count <= 0 or col_count <= 0:
        return ""

    covered_cells: set[tuple[int, int]] = set()
    row_html_chunks: list[str] = []
    for row_index in range(row_count):
        cell_chunks: list[str] = []
        for col_index in range(col_count):
            cell = (row_index, col_index)
            if cell in covered_cells:
                continue
            row_span, col_span = spans.get(cell, (1, 1))
            if row_span > 1 or col_span > 1:
                for span_row in range(row_index, row_index + row_span):
                    for span_col in range(col_index, col_index + col_span):
                        if (span_row, span_col) != cell:
                            covered_cells.add((span_row, span_col))
            text, bold, italic, strike = states.get(
                cell,
                ("", False, False, False),
            )
            text_html = render_cell(text) if render_cell else ""
            if not text_html:
                text_html = html_escape(text).replace("\n", "<br/>")
            if not text_html:
                text_html = "&nbsp;"
            if strike:
                text_html = f"<s>{text_html}</s>"
            if italic:
                text_html = f"<em>{text_html}</em>"
            if bold:
                text_html = f"<strong>{text_html}</strong>"
            attrs: list[str] = []
            if row_span > 1:
                attrs.append(f' rowspan="{row_span}"')
            if col_span > 1:
                attrs.append(f' colspan="{col_span}"')
            if theme is None:
                cell_chunks.append(f"<td{''.join(attrs)}>{text_html}</td>")
                continue
            cell_chunks.append(
                f"<td{''.join(attrs)} style=\""
                f"border: 1px solid {theme['border']};"
                "padding: 6px 10px;"
                "vertical-align: middle;"
                "text-align: left;"
                f"color: {theme['text']};"
                "font-size: 13px;"
                "line-height: 1.45;"
                f'">{text_html}</td>'
            )
        row_html_chunks.append("<tr>" + "".join(cell_chunks) + "</tr>")
    if not row_html_chunks:
        return ""
    if theme is None:
        return "<table>" + "".join(row_html_chunks) + "</table>"
    return (
        '<table cellspacing="0" cellpadding="0" style="'
        "border-collapse: collapse;"
        "width: 100%;"
        "table-layout: fixed;"
        "background: transparent;"
        f"color: {theme['text']};"
        '">' + "".join(row_html_chunks) + "</table>"
    )
