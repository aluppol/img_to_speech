import unittest
import json

from src.TextAssembler import TextAssembler
from src.LabelTransformer import LabelTransformer
from src.TextClassifier import ClassifiedText


class TestTextAssembler(unittest.TestCase):
    def test_integration_1(self):
        with open('statics/model_training_data/roadto/10-ch1.json', 'r') as file:
            training_data = json.load(file)
        lt = LabelTransformer()
        classified_text = [ClassifiedText(lt.to_int(td['label']), td['text']) for td in training_data]
        text_assembler = TextAssembler()
        chapters_generator = text_assembler.process_classified_text(classified_text)
        for _ in chapters_generator:
            pass

        text_assembler.save_chapter()
        self.assertEqual(text_assembler.chapter.title, "1TH EABAN DON ED ROAD")
        self.assertTrue(text_assembler.chapter.text.startswith('A programme whose basic thesis is'))
        
    def test_integration_2(self):
        lt = LabelTransformer()
        text_assembler = TextAssembler()

        with open('statics/model_training_data/roadto/12-ch7.json', 'r') as file:
            training_data = json.load(file)
        classified_text = [ClassifiedText(lt.to_int(td['label']), td['text']) for td in training_data]
        chapters_generator = text_assembler.process_classified_text(classified_text)
        for _ in chapters_generator:
            pass
        
        with open('statics/model_training_data/roadto/13-ch7.json', 'r') as file:
            training_data = json.load(file)
        classified_text = [ClassifiedText(lt.to_int(td['label']), td['text']) for td in training_data]
        chapters_generator = text_assembler.process_classified_text(classified_text)
        for _ in chapters_generator:
            pass

        text_assembler.save_chapter()

        self.assertTrue(text_assembler.chapter.text.startswith('The control of the production of wealth'))
        
        