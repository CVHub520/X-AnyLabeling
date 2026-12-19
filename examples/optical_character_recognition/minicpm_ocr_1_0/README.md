# MiniCPM-OCR 1.0

## Overview

[MiniCPM-OCR 1.0](https://github.com/OpenBMB/MiniCPM-OCR/blob/main/docs/minicpm_ocr_1dot0_en.md) is a 1.3B vision-language model for document recognition. In **Auto Labeling**, choose one task for the entire image. For pages with multiple regions or a PDF, use [Document Parser](../../document_parsing/minicpm_ocr_1_0/README.md).

## Installation

1. Set up X-AnyLabeling-Server ([English](https://github.com/CVHub520/X-AnyLabeling-Server/blob/main/docs/source/en/get_started.md) | [简体中文](https://github.com/CVHub520/X-AnyLabeling-Server/blob/main/docs/source/zh_cn/get_started.md)). In the Server environment, run `uv pip install -e '.[minicpm_ocr]'`.
2. Uncomment `minicpm_ocr_1_0` under `enabled_models` in `configs/models.yaml`. If you installed only the MiniCPM extra, comment out the default `yolo11n` entry.
3. Check `configs/auto_labeling/minicpm_ocr_1_0.yaml`. The default backend uses local Transformers. For a self-hosted OpenAI-compatible service, set `params.backend` to `openai`, configure `params.api_url` (including `/v1`) and `params.served_model`, and supply `MINICPM_OCR_API_KEY` if required.
4. Start `x-anylabeling-server`. Open an image and choose **Auto Labeling → Remote-Server → MiniCPM-OCR 1.0**.

## Usage

Choose a task and click **Run**. For key information extraction, enter the fields and click **Send**. The result appears in **Image Description**. Click a preview to edit its source, or expand the description to inspect a wide table. Save your annotations to keep the result in the image description.

| Task | Input | Result |
| --- | --- | --- |
| Text Recognition | Printed or handwritten text | Plain text with line breaks |
| Table Recognition | A single table | HTML table with merged cells |
| Formula Recognition | A mathematical expression | LaTeX |
| Chart to Table | A chart with labels and legend | HTML table of categories and values |
| Seal Recognition | A stamp or seal | Plain text |
| Key Information Extraction | A document and field names | JSON object stored as text |

### Text Recognition

![Recognized text from letters on a wooden board](.data/ocr.jpg)

### Table Recognition

![Trigonometric table with merged cells and fractions](.data/table.jpg)

![Expanded description with editable HTML and rendered table](.data/table-preview.jpg)

### Formula Recognition

![Chalk formula and typeset result](.data/formula.jpg)

### Chart to Table

![Pie chart converted into a table of six department percentages](.data/chart.jpg)

### Seal Recognition

![Text extracted from a corporate seal](.data/seal.jpg)

### Key Information Extraction

Enter field names such as `store_name, date, total, invoice_number`. The Server accepts commas, full-width commas or line breaks, removes duplicates and preserves the requested order. A missing item should return `###`. Check the values against the source before using them. Empty field lists, mismatched keys, malformed JSON and truncated responses raise errors.

![Receipt and four requested fields in Image Description](.data/kie.jpg)

```json
{
  "store_name": "The Harbor Grill",
  "date": "5/18/24",
  "total": "156.25",
  "invoice_number": "###"
}
```
