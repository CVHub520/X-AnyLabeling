import unittest

from anylabeling.views.labeling.ppocr.render import (
    PPOCRBlockData,
    _format_block_markdown,
)


class TestTableExport(unittest.TestCase):
    def test_merged_cells_and_escaped_payload(self):
        content = "<fcel>A &amp; B<lcel><nl><fcel>1<fcel>2<nl>"
        block = PPOCRBlockData(1, "1", "1", "table", "Table", content, [], "")
        text, _ = _format_block_markdown(block, 100)
        self.assertEqual(
            text,
            '<table><tr><td colspan="2">A &amp; B</td></tr>'
            "<tr><td>1</td><td>2</td></tr></table>",
        )
        self.assertEqual(block.content, content)

    def test_copy_and_markdown_agree_after_formula_edit(self):
        from pathlib import Path
        from anylabeling.views.labeling.ppocr.render import get_block_copy_text

        for content in (r"\[x^0\]", r"\(x^0\)", "$$x^0$$", "x^0"):
            block = PPOCRBlockData(
                1, "1", "1", "formula", "Formula", content, [], ""
            )
            text, _ = _format_block_markdown(block, 100)
            self.assertEqual(text, "$$\nx^0\n$$")
            self.assertEqual(get_block_copy_text(block, Path(".")), text)
            self.assertEqual(block.content, content)

    def test_chart_copy_preserves_merged_cells_and_math(self):
        from pathlib import Path
        from anylabeling.views.labeling.ppocr.render import get_block_copy_text

        block = PPOCRBlockData(
            1,
            "1",
            "1",
            "chart",
            "Chart",
            r"<fcel>\(x^0\)<lcel><nl><ucel><xcel><nl>",
            [],
            "",
        )
        text = get_block_copy_text(block, Path("."))
        self.assertIn(r'<td rowspan="2" colspan="2">\(x^0\)</td>', text)
        self.assertNotIn("<xcel>", text)
