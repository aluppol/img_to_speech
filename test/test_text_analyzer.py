import tempfile
import unittest
from pathlib import Path
from typing import Dict
from unittest.mock import patch

import torch

import TextAnalyzer

YES_OR_NO_ANSWERS = [('yes', True), ('Yes.', True), ('  YES, they do', True),
                     ('no', False), ('No.', False), ('', False), ('maybe', False)]


class CharacterTokenizer:
    def __call__(self, text: str, return_tensors: str) -> Dict[str, torch.Tensor]:
        return {'input_ids': torch.tensor([[ord(character) for character in text]])}

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool) -> str:
        return ''.join(chr(int(token_id)) for token_id in token_ids)

    def save_pretrained(self, folder: str) -> None:
        Path(folder, 'tokenizer_config.json').write_text('{}')


class PromptEchoingModel:
    def __init__(self, answer: str):
        self.answer = answer

    def generate(self, input_ids: torch.Tensor, **generation_options) -> torch.Tensor:
        answer_ids = torch.tensor([[ord(character) for character in self.answer]], dtype=input_ids.dtype)
        return torch.cat([input_ids, answer_ids], dim=1)

    def save_pretrained(self, folder: str) -> None:
        Path(folder, 'config.json').write_text('{}')


def analyzer_answering(answer: str) -> TextAnalyzer.TextAnalyzer:
    with patch.object(TextAnalyzer.AutoTokenizer, 'from_pretrained', return_value=CharacterTokenizer()), \
            patch.object(TextAnalyzer.AutoModelForCausalLM, 'from_pretrained', return_value=PromptEchoingModel(answer)):
        return TextAnalyzer.TextAnalyzer(model_dir='local-model-dir')


class YesOrNoQuestionsTest(unittest.TestCase):
    def test_the_page_break_check_follows_the_answer_of_the_model(self):
        for answer, expected in YES_OR_NO_ANSWERS:
            with self.subTest(answer=answer):
                self.assertIs(analyzer_answering(answer).is_the_same_paragraph('ends here', 'and goes on'), expected)

    def test_the_annotation_check_follows_the_answer_of_the_model(self):
        for answer, expected in YES_OR_NO_ANSWERS:
            with self.subTest(answer=answer):
                self.assertIs(analyzer_answering(answer).is_annotation_belong_to_the_text('A paragraph 1', '1 A note'), expected)


class ParagraphSplittingTest(unittest.TestCase):
    def test_only_the_paragraphs_of_the_answer_are_returned(self):
        analyzer = analyzer_answering('First note.\n\nSecond note.')
        self.assertEqual(analyzer.split_text_to_paragraphs('First note. Second note.'), ['First note.', 'Second note.'])


class ModelLoadingTest(unittest.TestCase):
    def test_a_missing_local_model_is_loaded_by_name_and_saved_locally(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(TextAnalyzer.AutoTokenizer, 'from_pretrained',
                             side_effect=[OSError('no local model'), CharacterTokenizer()]) as load_tokenizer, \
                patch.object(TextAnalyzer.AutoModelForCausalLM, 'from_pretrained', return_value=PromptEchoingModel('yes')), \
                self.assertLogs('TextAnalyzer', level='WARNING'):
            model_dir = Path(folder, 'analyzer')
            TextAnalyzer.TextAnalyzer(model_dir=str(model_dir), model_name='an/example-model')
            self.assertEqual(load_tokenizer.call_args.args, ('an/example-model',))
            self.assertTrue(Path(model_dir, 'config.json').is_file())
