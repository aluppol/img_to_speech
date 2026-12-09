import importlib
import unittest

SOURCE_MODULES = ['FeatureNormalizer', 'LabelTransformer', 'PdfToWavConverter', 'TextAnalyzer', 'TextAssembler',
                  'TextClassifier', 'TextClassifierTrainer', 'TextExtractor', 'TextPreprocessor', 'TextVocalizer',
                  'TrainingDataGenerator', 'utils', 'app']


class ModulesImportTest(unittest.TestCase):
    def test_every_module_imports_with_the_pinned_packages(self):
        for name in SOURCE_MODULES:
            with self.subTest(module=name):
                importlib.import_module(name)
