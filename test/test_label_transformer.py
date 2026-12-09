import unittest

from LabelTransformer import Label, LabelTransformer

TRAINED_LABEL_ORDER = ['HEADER', 'FOOTER', 'ANNOTATION', 'TITLE', 'CHAPTER_TITLE', 'CHAPTER_TEXT', 'OTHER',
                       'ANNOTATION_REFERENCE', 'EPIGRAPH', 'AUTHOR']


class LabelTransformerTest(unittest.TestCase):
    def setUp(self):
        self.transformer = LabelTransformer()

    def test_labels_keep_the_positions_the_trained_model_uses(self):
        self.assertEqual([(label.name, label.value) for label in Label],
                         [(name, position) for position, name in enumerate(TRAINED_LABEL_ORDER, start=1)])

    def test_a_label_and_its_name_give_the_same_number(self):
        for label in Label:
            with self.subTest(label=label.name):
                self.assertEqual(self.transformer.to_int(label), self.transformer.to_int(label.name))

    def test_a_number_turns_back_into_its_label(self):
        for label in Label:
            with self.subTest(label=label.name):
                self.assertIs(self.transformer.to_str(self.transformer.to_int(label)), label)

    def test_an_unknown_name_is_refused(self):
        with self.assertRaises(ValueError):
            self.transformer.to_int('FOOTNOTE')

    def test_an_unknown_number_is_refused(self):
        with self.assertRaises(ValueError):
            self.transformer.to_str(0)

    def test_other_types_are_refused(self):
        with self.assertRaises(ValueError):
            self.transformer.to_int(3.5)
