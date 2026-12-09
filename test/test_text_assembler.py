import unittest
from typing import List
from unittest.mock import patch

import TextAssembler
from LabelTransformer import Label
from TextAssembler import Book

from test.labeled_books import labeled_book


class SeparatePagesAnalyzer:
    def is_the_same_paragraph(self, end_of_page: str, beginning_of_next_page: str) -> bool:
        return False

    def split_text_to_paragraphs(self, text: str) -> List[str]:
        return [text]

    def is_annotation_belong_to_the_text(self, text: str, annotation: str) -> bool:
        return annotation.split()[0] in text.split()


class JoinedPagesAnalyzer(SeparatePagesAnalyzer):
    def is_the_same_paragraph(self, end_of_page: str, beginning_of_next_page: str) -> bool:
        return True


CASES = [
    {'id': 'title_chapter_epigraph_and_paragraphs', 'analyzer': SeparatePagesAnalyzer,
     'pages': [[(Label.TITLE, ['On Liberty']), (Label.CHAPTER_TITLE, ['Chapter One']), (Label.EPIGRAPH, ['A motto']),
                (Label.CHAPTER_TEXT, ['First paragraph.', 'Second paragraph.'])]],
     'expected': {'title': 'On Liberty', 'chapters': [
         {'title': 'Chapter One', 'epigraph': 'A motto', 'paragraphs': ['First paragraph.', 'Second paragraph.'],
          'annotations': [[], []]}]}},
    {'id': 'a_book_without_a_title_block', 'analyzer': SeparatePagesAnalyzer,
     'pages': [[(Label.CHAPTER_TITLE, ['Chapter One']), (Label.CHAPTER_TEXT, ['Text.'])]],
     'expected': {'title': 'Untitled book', 'chapters': [
         {'title': 'Chapter One', 'epigraph': '', 'paragraphs': ['Text.'], 'annotations': [[]]}]}},
    {'id': 'each_page_with_a_chapter_title_starts_a_chapter', 'analyzer': SeparatePagesAnalyzer,
     'pages': [[(Label.CHAPTER_TITLE, ['Chapter One']), (Label.CHAPTER_TEXT, ['Alpha.'])],
               [(Label.CHAPTER_TITLE, ['Chapter Two']), (Label.CHAPTER_TEXT, ['Beta.'])]],
     'expected': {'title': 'Untitled book', 'chapters': [
         {'title': 'Chapter One', 'epigraph': '', 'paragraphs': ['Alpha.'], 'annotations': [[]]},
         {'title': 'Chapter Two', 'epigraph': '', 'paragraphs': ['Beta.'], 'annotations': [[]]}]}},
    {'id': 'a_chapter_title_without_letters_starts_no_chapter', 'analyzer': SeparatePagesAnalyzer,
     'pages': [[(Label.CHAPTER_TITLE, ['Chapter One']), (Label.CHAPTER_TEXT, ['Alpha.'])],
               [(Label.CHAPTER_TITLE, ['12']), (Label.CHAPTER_TEXT, ['Beta.'])]],
     'expected': {'title': 'Untitled book', 'chapters': [
         {'title': 'Chapter One', 'epigraph': '', 'paragraphs': ['Alpha.', 'Beta.'], 'annotations': [[], []]}]}},
    {'id': 'a_paragraph_that_goes_on_after_a_page_break_is_joined', 'analyzer': JoinedPagesAnalyzer,
     'pages': [[(Label.CHAPTER_TITLE, ['Chapter One']), (Label.CHAPTER_TEXT, ['Freedom of'])],
               [(Label.CHAPTER_TEXT, ['thought matters.'])]],
     'expected': {'title': 'Untitled book', 'chapters': [
         {'title': 'Chapter One', 'epigraph': '', 'paragraphs': ['Freedom of\nthought matters.'], 'annotations': [[]]}]}},
    {'id': 'a_later_page_keeps_all_its_paragraphs', 'analyzer': SeparatePagesAnalyzer,
     'pages': [[(Label.CHAPTER_TITLE, ['Chapter One']), (Label.CHAPTER_TEXT, ['Alpha.'])],
               [(Label.CHAPTER_TEXT, ['Beta.', 'Gamma.', 'Delta.'])]],
     'expected': {'title': 'Untitled book', 'chapters': [
         {'title': 'Chapter One', 'epigraph': '', 'paragraphs': ['Alpha.', 'Beta.', 'Gamma.', 'Delta.'],
          'annotations': [[], [], [], []]}]}},
    {'id': 'annotations_go_to_the_paragraph_they_belong_to', 'analyzer': SeparatePagesAnalyzer,
     'pages': [[(Label.CHAPTER_TITLE, ['Chapter One']), (Label.CHAPTER_TEXT, ['Alpha 1', 'Beta 2']),
                (Label.ANNOTATION, ['1 note on alpha', '2 note on beta'])]],
     'expected': {'title': 'Untitled book', 'chapters': [
         {'title': 'Chapter One', 'epigraph': '', 'paragraphs': ['Alpha 1', 'Beta 2'],
          'annotations': [['1 note on alpha'], ['2 note on beta']]}]}},
]


def book_summary(book: Book) -> dict:
    return {'title': book.title, 'chapters': [
        {'title': chapter.title, 'epigraph': chapter.epigraph.text,
         'paragraphs': [paragraph.text for paragraph in chapter.paragraphs],
         'annotations': [[str(annotation) for annotation in paragraph.annotations] for paragraph in chapter.paragraphs]}
        for chapter in book.chapters]}


class TextAssemblerContractTest(unittest.TestCase):
    def test_cases(self):
        for case in CASES:
            with self.subTest(case=case['id']), patch.object(TextAssembler, 'TextAnalyzer', case['analyzer']):
                book = TextAssembler.TextAssembler().assemble_the_book(labeled_book(case['pages']))
                self.assertEqual(book_summary(book), case['expected'])
