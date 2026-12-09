from typing import List

from TextExtractor import PdfTextExtractor
from TextPreprocessor import TextPreprocessor, FeaturedBook
from TextClassifier import LabeledFeaturedBlock, TextClassifier, LabeledFeaturedBook, LabeledFeaturedPage
from TextAssembler import TextAssembler
from TextVocalizer import TextToSpeech, TextToSpeechPipeline
from FeatureNormalizer import BooksFeatureNormalizersManager
from utils import get_file_name_from_path


class PdfToWavConverter:
    def __init__(self):
        self.__text_classifier = TextClassifier.load_trained()
        self.__text_extractor = PdfTextExtractor()
        self.__text_preprocessor = TextPreprocessor()
        self.__text_assembler = TextAssembler()
        self.__books_feature_normalizers_manager = BooksFeatureNormalizersManager()

    def convert_pdf_to_wav(self, pdf_path: str, wav_output_dir_path: str):
        featured_words_pages = [featured_words_page for featured_words_page in self.__text_extractor.extract(pdf_path)]
        featured_book = FeaturedBook([self.__text_preprocessor.preprocess_page(featured_words_page) for featured_words_page in featured_words_pages])
        feature_normalizer = self.__books_feature_normalizers_manager.load_or_init_normalizer(get_file_name_from_path(pdf_path), featured_book)
        normalized_featured_book = feature_normalizer.normalize(featured_book)
        classified_book = self.__text_classifier.classify_featured_book(normalized_featured_book)
        book = self.__text_assembler.assemble_the_book(classified_book)
        print(book)
