# MiniCPM-OCR 1.0 in Document Parser

## Overview

Parse page images and PDFs into editable blocks with [MiniCPM-OCR 1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0). PP-DocLayoutV3 locates regions and estimates their reading order. MiniCPM-OCR reads each region as text, a formula, a table, a chart or a seal. Illustrations retain their positions on the page.

![Bilingual page with a formula and a merged table alongside the parsed blocks](.data/document.jpg)

## Installation

1. Follow the Server setup guide ([English](https://github.com/CVHub520/X-AnyLabeling-Server/blob/main/docs/source/en/get_started.md) | [简体中文](https://github.com/CVHub520/X-AnyLabeling-Server/blob/main/docs/source/zh_cn/get_started.md)). From the Server directory, run `uv pip install -e '.[minicpm_ocr]'`.
2. Uncomment `ppocr_layoutstructv3_minicpm_ocr_1_0` under `enabled_models` in `configs/models.yaml`. If you installed only the MiniCPM extra, comment out the default `yolo11n` entry.
3. Check the devices in `configs/auto_labeling/ppocr_layoutstructv3_minicpm_ocr_1_0.yaml`. Both models run locally by default. To send regions to a self-hosted OpenAI-compatible service, set `params.content.backend` to `openai`, configure `api_url` and `served_model` under `params.content` and set `MINICPM_OCR_API_KEY` if required.
4. Start `x-anylabeling-server` and connect the desktop client to the Server.

## Parse and review

Open **Document Parser**, select **MiniCPM-OCR 1.0 (Layout)** and import an image or PDF. Use the source pane to check small print, reading order and region boundaries. The parser processes PDF pages individually.

![Newspaper title, date and article blocks](.data/layout.jpg)

Select a table to check merged cells and fractions. Edit a cell to change its text or LaTeX source. Check small superscripts and degree signs against the original, especially on low-resolution scans.

![Table editor with merged headings and typeset fractions](.data/table-editor.jpg)

Select a formula, edit the LaTeX and check the preview before saving. The following two screenshots show **manual edits** to the example, including an added term in the formula.

![Formula editor with source and live preview](.data/edit-formula.jpg)

![Saved text, formula and table changes reopened in dark mode](.data/dark.jpg)

Use the page controls to compare each page with its results. The second page of this example contains a pie chart with a separate legend.

![Second PDF page and the extracted department percentages](.data/pdf-second.jpg)

## Export

- Download JSON to retain page coordinates, reading order and editable table tokens.
- Download the ZIP for Markdown and layout previews. Tables use HTML with row and column spans. To display formulas, use a viewer that supports HTML and math rendering inside table cells, such as KaTeX auto-render. Plain Markdown viewers may show the LaTeX source.
- For a single crop or a list of receipt fields, use [MiniCPM-OCR 1.0 in Remote-Server](../../optical_character_recognition/minicpm_ocr_1_0/README.md).
