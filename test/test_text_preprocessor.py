import unittest

from TextPreprocessor import TextPreprocessor

from test.words import featured_word


class TextPreprocessorTest(unittest.TestCase):
    def setUp(self):
        self.page = TextPreprocessor().preprocess_page([
            featured_word('ON', block_number=1, left=100, top=50, width=40, height=20),
            featured_word('LIBERTY.', block_number=1, left=150, top=52, width=90, height=24),
            featured_word('   ', block_number=1),
            featured_word('The', block_number=2, paragraph_number=1, left=60, top=200, width=30, height=10),
            featured_word('subject', block_number=2, paragraph_number=1, line_number=2, left=60, top=215, width=50, height=12),
            featured_word('Next', block_number=2, paragraph_number=2, left=60, top=240, width=30, height=14),
        ])

    def test_words_are_grouped_by_their_tesseract_block(self):
        self.assertEqual([block.text for block in self.page], ['ON LIBERTY.', 'The subject\nNext'])

    def test_empty_words_are_dropped(self):
        self.assertEqual(self.page[0].words_count, 2)

    def test_a_block_covers_the_boxes_of_its_words(self):
        heading = self.page[0]
        self.assertEqual((heading.left_position, heading.top_position, heading.right_position, heading.bottom_position),
                         (100, 50, 240, 76))

    def test_the_font_size_is_the_rounded_mean_word_height(self):
        self.assertEqual(self.page[0].font_size, 22)

    def test_paragraphs_follow_the_tesseract_paragraph_numbers(self):
        body = self.page[1]
        self.assertEqual((body.paragraphs, body.paragraphs_count, body.words_count), (['The subject', 'Next'], 2, 3))
