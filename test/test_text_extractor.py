import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy
import pymupdf
from PIL import Image

import TextExtractor
from TextExtractor import PdfTextExtractor

DEMO_PDF = Path(__file__).resolve().parent.parent / 'statics' / 'books' / 'on_liberty_ch_1.pdf'
TESSERACT_ROWS = {'level': [5, 5], 'page_num': [1, 1], 'block_num': [1, 2], 'par_num': [1, 1], 'line_num': [1, 1],
                  'word_num': [1, 1], 'left': [10, 40], 'top': [20, 60], 'width': [30, 50], 'height': [12, 14],
                  'conf': [96, 88], 'text': ['ON', 'LIBERTY.']}
RENDERED_PAGE = Image.new('RGB', (40, 30), (200, 120, 40))


def first_page_as_pdf_bytes(pdf_path: Path) -> bytes:
    with pymupdf.open(pdf_path) as book, pymupdf.open() as first_page:
        first_page.insert_pdf(book, from_page=0, to_page=0)
        return first_page.write()


class PdfTextExtractorInputTest(unittest.TestCase):
    def test_an_input_that_is_neither_a_path_nor_bytes_is_refused(self):
        with self.assertRaises(TypeError):
            PdfTextExtractor().extract(12)

    def test_a_missing_file_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            list(PdfTextExtractor().extract('missing.pdf'))

    def test_a_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'book.pdf').mkdir()
            with self.assertRaises(IsADirectoryError):
                list(PdfTextExtractor().extract(str(Path(folder, 'book.pdf'))))

    def test_a_file_that_is_not_a_pdf_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'book.txt').write_text('text')
            with self.assertRaises(ValueError):
                list(PdfTextExtractor().extract(str(Path(folder, 'book.txt'))))


@patch.object(TextExtractor.pytesseract, 'image_to_data', return_value=TESSERACT_ROWS)
@patch.object(TextExtractor, 'convert_from_path', return_value=[RENDERED_PAGE])
class PdfTextExtractorReadingTest(unittest.TestCase):
    def test_pages_are_rendered_at_300_dpi(self, render_pages, read_words):
        list(PdfTextExtractor().extract(str(DEMO_PDF)))
        render_pages.assert_called_once_with(DEMO_PDF, dpi=300)

    def test_tesseract_reads_a_black_and_white_image(self, render_pages, read_words):
        list(PdfTextExtractor().extract(str(DEMO_PDF)))
        image = read_words.call_args.args[0]
        self.assertTrue(set(numpy.unique(image).tolist()) <= {0, 255})

    def test_each_page_becomes_the_words_tesseract_reports(self, render_pages, read_words):
        words = next(PdfTextExtractor().extract(str(DEMO_PDF)))
        self.assertEqual([(word.text_content, word.block_number, word.left_position, word.box_height, word.confidence_score)
                          for word in words],
                         [('ON', 1, 10, 12, 96), ('LIBERTY.', 2, 40, 14, 88)])


@unittest.skipUnless(shutil.which('tesseract') and shutil.which('pdftoppm'), 'needs the tesseract and poppler binaries')
class DemoPageOcrTest(unittest.TestCase):
    def test_the_first_page_of_the_demo_input_reads_its_headings(self):
        words = next(PdfTextExtractor().extract(first_page_as_pdf_bytes(DEMO_PDF)))
        texts = {word.text_content.strip('.,;:').upper() for word in words}
        self.assertTrue({'LIBERTY', 'CHAPTER'} <= texts, sorted(texts))
