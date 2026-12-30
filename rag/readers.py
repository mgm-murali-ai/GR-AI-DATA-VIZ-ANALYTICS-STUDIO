"""Get plain text out of HTML and PowerPoint files."""
import io
import re
from html.parser import HTMLParser


class _Text(HTMLParser):
    HIDDEN = {"script", "style", "noscript", "template"}
    BREAKS = {"address", "article", "br", "caption", "div", "dd", "dt", "footer", "h1", "h2", "h3",
              "h4", "h5", "h6", "header", "li", "main", "nav", "ol", "p", "pre", "section",
              "table", "title", "tr", "ul"}

    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.HIDDEN:
            self.hidden += 1
        elif tag in self.BREAKS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.HIDDEN:
            self.hidden = max(0, self.hidden - 1)
        elif tag in self.BREAKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(re.sub(r"\s+", " ", data))


def html_text(data):
    parser = _Text()
    parser.feed(data.decode("utf-8-sig", errors="replace"))
    parser.close()
    lines = (" ".join(line.split()).strip("|").strip() for line in "".join(parser.parts).split("\n"))
    return "\n".join(line for line in lines if line)


def _shape_text(shape):
    if hasattr(shape, "shapes"):                    # a group of shapes
        return [line for inner in shape.shapes for line in _shape_text(inner)]
    if getattr(shape, "has_table", False) and shape.has_table:
        return [" | ".join(cell.text for cell in row.cells) for row in shape.table.rows]
    if shape.has_text_frame and shape.text_frame.text.strip():
        return [shape.text_frame.text]
    return []


def pptx_text(data):
    from pptx import Presentation
    slides = []
    for slide in Presentation(io.BytesIO(data)).slides:
        lines = [line for shape in slide.shapes for line in _shape_text(shape)]
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame
            if notes is not None and notes.text.strip():
                lines.append(notes.text)
        slides.append("\n".join(lines))
    return "\n\n".join(text for text in slides if text.strip())
