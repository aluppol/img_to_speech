import tempfile
import unittest
from pathlib import Path

from utils import count_files_in_dir, get_file_name_from_path


class UtilsTest(unittest.TestCase):
    def test_the_file_name_is_the_stem_of_the_path(self):
        self.assertEqual(get_file_name_from_path('statics/books/on_liberty_ch_1.pdf'), 'on_liberty_ch_1')

    def test_files_are_counted_and_folders_are_not(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('first.json', 'second.json'):
                Path(folder, name).write_text('[]')
            Path(folder, 'nested').mkdir()
            self.assertEqual(count_files_in_dir(folder), 2)

    def test_counting_a_missing_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                count_files_in_dir(str(Path(folder, 'missing')))
