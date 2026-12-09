import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import BertConfig, BertModel, BertTokenizer

import TextClassifier
from LabelTransformer import Label
from TextPreprocessor import FeaturedPage

from test.words import featured_block

TINY_VOCABULARY = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'on', 'liberty', 'chapter', 'the', 'subject']
CONTRACT_FEATURES = ['left_position', 'top_position', 'right_position', 'bottom_position', 'height', 'width',
                     'font_size', 'level', 'paragraphs_count', 'lines_count', 'words_count']


def save_tiny_bert(folder: Path) -> None:
    folder.mkdir(parents=True)
    vocabulary = folder / 'vocab.txt'
    vocabulary.write_text('\n'.join(TINY_VOCABULARY) + '\n')
    BertTokenizer.from_pretrained(str(folder)).save_pretrained(str(folder))
    config = BertConfig(vocab_size=len(TINY_VOCABULARY), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=64)
    BertModel(config).save_pretrained(str(folder))


class FeatureContractTest(unittest.TestCase):
    def test_the_features_keep_the_order_the_model_was_trained_with(self):
        block = featured_block(['On liberty'])
        for position, feature in enumerate(CONTRACT_FEATURES, start=1):
            setattr(block, feature, position)
        self.assertEqual(TextClassifier.TextClassifier.extract_features_from_featured_block(block), list(range(1, 12)))

    def test_the_text_of_each_block_is_given_in_page_order(self):
        page = FeaturedPage([featured_block(['On liberty']), featured_block(['The subject', 'of this essay'])])
        self.assertEqual(TextClassifier.TextClassifier.extract_text_from_featured_page(page),
                         ['On liberty', 'The subject\nof this essay'])


class ClassifierWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.tiny_bert = Path(cls.folder.name, 'tiny-bert')
        save_tiny_bert(cls.tiny_bert)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def new_folder(self, name: str) -> Path:
        return Path(self.folder.name, f'{self._testMethodName}-{name}')

    def test_loading_refuses_a_folder_without_trained_weights_before_any_download(self):
        empty = self.new_folder('empty')
        empty.mkdir()
        with patch.object(TextClassifier.BertTokenizer, 'from_pretrained', side_effect=AssertionError('download')), \
                patch.object(TextClassifier.TextClassifierModel, 'from_pretrained', side_effect=AssertionError('download')), \
                self.assertRaises(FileNotFoundError) as refusal:
            TextClassifier.TextClassifier.load_trained(str(empty))
        self.assertIn(str(empty), str(refusal.exception))
        self.assertIn('aluppol/img_to_speech-book_text_classifier', str(refusal.exception))

    def test_a_new_classifier_starts_from_the_pretrained_bert_and_says_so(self):
        with self.assertLogs('TextClassifier', level='WARNING'):
            created = TextClassifier.TextClassifier.create_untrained(str(self.new_folder('new')), str(self.tiny_bert))
        pretrained = BertModel.from_pretrained(str(self.tiny_bert))
        self.assertTrue(torch.equal(created.model.bert.embeddings.word_embeddings.weight,
                                    pretrained.embeddings.word_embeddings.weight))

    def test_a_saved_classifier_loads_with_the_weights_it_was_saved_with(self):
        model_dir = self.new_folder('saved')
        created = TextClassifier.TextClassifier.create_untrained(str(model_dir), str(self.tiny_bert))
        created.save_model()
        loaded = TextClassifier.TextClassifier.load_trained(str(model_dir))
        for name, parameter in created.model.state_dict().items():
            with self.subTest(parameter=name):
                self.assertTrue(torch.equal(loaded.model.state_dict()[name], parameter))

    def test_a_loaded_classifier_gives_one_label_per_block(self):
        model_dir = self.new_folder('labels')
        TextClassifier.TextClassifier.create_untrained(str(model_dir), str(self.tiny_bert)).save_model()
        labels = TextClassifier.TextClassifier.load_trained(str(model_dir)).predict(['on liberty', 'the subject'],
                                                                                    [[0.5] * 11, [0.1] * 11])
        self.assertEqual(len(labels), 2)
        self.assertTrue(all(0 <= label <= len(Label) for label in labels))
