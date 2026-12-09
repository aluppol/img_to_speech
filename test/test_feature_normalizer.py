import tempfile
import unittest
from pathlib import Path

from FeatureNormalizer import BooksFeatureNormalizersManager
from TextPreprocessor import FeaturedBlock, FeaturedBook, FeaturedPage

from test.words import featured_word

NORMALIZED_FEATURES = ('left_position', 'top_position', 'right_position', 'bottom_position', 'width', 'height',
                       'font_size', 'level', 'words_count', 'lines_count', 'paragraphs_count')


def block_of_words(left: int, top: int, width: int, height: int, words: int) -> FeaturedBlock:
    return FeaturedBlock([featured_word('word', left=left, top=top, width=width, height=height) for _ in range(words)])


class FeatureNormalizerTest(unittest.TestCase):
    def setUp(self):
        self.book = FeaturedBook([FeaturedPage([block_of_words(0, 0, 100, 10, 1), block_of_words(50, 300, 200, 30, 5)])])
        self.folder = tempfile.TemporaryDirectory()
        self.manager = BooksFeatureNormalizersManager(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def normalized_blocks(self) -> FeaturedPage:
        return self.manager.initiate_and_save_normalizer('book', self.book).normalize(self.book)[0]

    def test_positions_are_scaled_to_the_extent_of_the_text_on_the_page(self):
        first, second = self.normalized_blocks()
        self.assertEqual((first.left_position, second.left_position, second.right_position), (0, 0.2, 1))

    def test_sizes_and_counts_are_scaled_between_the_extremes_of_the_book(self):
        first, second = self.normalized_blocks()
        self.assertEqual((first.font_size, second.font_size, first.words_count, second.words_count), (0, 1, 0, 1))

    def test_a_feature_equal_in_every_block_becomes_zero(self):
        first, second = self.normalized_blocks()
        self.assertEqual((first.level, second.level), (0, 0))

    def test_every_normalized_feature_lies_between_zero_and_one(self):
        for block in self.normalized_blocks():
            for feature in NORMALIZED_FEATURES:
                with self.subTest(feature=feature):
                    self.assertTrue(0 <= getattr(block, feature) <= 1)

    def test_a_fitted_normalizer_is_saved_under_the_book_title_and_loads_again(self):
        fitted = self.manager.load_or_init_normalizer('on_liberty_ch_1', self.book)
        reloaded = BooksFeatureNormalizersManager(self.folder.name).load_normalizer_for_book('on_liberty_ch_1')
        self.assertTrue(Path(self.folder.name, 'on_liberty_ch_1.pkl').is_file())
        self.assertEqual(vars(reloaded), vars(fitted))

    def test_loading_an_unknown_title_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            self.manager.load_normalizer_for_book('unknown')
