import tempfile
import unittest
from pathlib import Path

import numpy
import torch
from scipy.io import wavfile

from TextVocalizer import TextToSpeechPipeline


class WavWritingTest(unittest.TestCase):
    def test_a_waveform_is_written_as_a_wav_at_the_sampling_rate_it_is_given(self):
        waveform = torch.linspace(-0.5, 0.5, 1600).unsqueeze(0)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'speech.wav'))
            TextToSpeechPipeline().save_waveform_as_audio(waveform, 16000, path)
            rate, samples = wavfile.read(path)
        self.assertEqual((rate, samples.shape, samples.dtype.name), (16000, (1600,), 'float32'))
        self.assertTrue(numpy.allclose(samples, waveform.squeeze(0).numpy()))
