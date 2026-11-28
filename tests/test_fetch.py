import os

import fitz
import pytest

from fetch import OCR_BIN, needs_ocr, ocr_pdf


def test_needs_ocr():
    assert needs_ocr("  \n ")
    assert needs_ocr("1\n2\n3")
    assert not needs_ocr("The Department supports a maximum contaminant level of four parts per trillion. " * 3)


@pytest.mark.skipif(not os.path.exists(OCR_BIN), reason="compile tools/ocr.swift first")
def test_ocr_reads_a_scanned_pdf():
    src = fitz.open()
    page = src.new_page()
    page.insert_text((72, 100), "New York City Department of Environmental Protection", fontsize=16)
    page.insert_text((72, 130), "comments on the PFAS drinking water rule", fontsize=16)
    pix = page.get_pixmap(dpi=150)
    scan = fitz.open()
    scan.new_page(width=page.rect.width, height=page.rect.height).insert_image(page.rect, stream=pix.tobytes("png"))
    data = scan.tobytes()
    assert fitz.open(stream=data, filetype="pdf")[0].get_text().strip() == ""
    text = ocr_pdf(data)
    assert "Environmental Protection" in text and "PFAS" in text
