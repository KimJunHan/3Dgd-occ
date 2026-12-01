#!/usr/bin/env python
"""Dump the text of a Word .docx file (paragraphs + tables) to stdout.

Usage:
    python tools/read_docx.py paper/KSAE2026_ProtoGS_Occ_ko.docx
    python tools/read_docx.py reference/kci.docx > kci.txt

Requires python-docx (already installed in the ProtoOcc conda env).
"""
import sys

import docx
from docx.document import Document as _Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph


def iter_block_items(parent):
    """Yield paragraphs and tables in document order."""
    body = parent.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def main(path):
    doc = docx.Document(path)
    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            if block.text.strip():
                print(block.text)
        else:  # Table -> markdown-ish
            for row in block.rows:
                print(" | ".join(cell.text.strip() for cell in row.cells))
            print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
