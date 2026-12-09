# Img-to-Speech: Convert Books into Audiobooks

**Img-to-Speech** is a project designed to streamline the conversion of books into audiobooks by combining advanced text extraction, classification, and text-to-speech technologies.

Today the pipeline turns the PDF of a scanned book into structured text, chapter by chapter, and prints it. The speech stage is written but not yet called, so no audio is produced (see [Known limitations](#known-limitations)).

---

## Features

1. **PDF Text Extraction** (`src/TextExtractor.py`, `src/TextPreprocessor.py`, `src/FeatureNormalizer.py`):
   - Renders each page to an image at 300 dpi with `pdf2image` (which uses poppler), applies a fixed binary threshold with OpenCV and reads the words with Tesseract OCR (`pytesseract`), with each word's position, size and confidence.
   - Groups the words into Tesseract's text blocks and measures each block, for example its position and size, the average height of its words and the number of its words and paragraphs.
   - Scales these numbers to the range 0–1 with a normaliser fitted on the book itself (kept in `statics/feature_normalizers/`).

2. **Text Classification**:
   - Employs a custom BERT-based classification model to organize extracted text into meaningful categories:
     - **HEADER**
     - **FOOTER**
     - **ANNOTATION**
     - **TITLE**
     - **CHAPTER_TITLE**
     - **CHAPTER_TEXT**
     - **OTHER**
     - **ANNOTATION_REFERENCE**
     - **EPIGRAPH**
     - **AUTHOR**
   - The classification model is hosted on [Hugging Face Hub](https://huggingface.co/aluppol/img_to_speech-book_text_classifier).
   - The labelled book pages it was trained on are no longer part of this repository.
   - Each text block is classified from its text (a BERT embedding, `bert-base-uncased`) together with its 11 layout numbers (`src/TextClassifier.py`; the labels are in `src/LabelTransformer.py`).
   - The program loads the trained weights from the local folder `src/models/img_to_speech-book_text_classifier_model`, which is not part of the repository (it is in `.gitignore`). It does not download them: the files of the published model have to be placed in that folder, and without them the program stops with an error that names the folder. Loading builds BERT from its configuration, so `bert-base-uncased`'s `config.json` (570 bytes) is fetched from Hugging Face when it is not in the local cache.
   - Training tools, not part of the run: `src/TrainingDataGenerator.py` cuts single pages out of a book PDF with PyMuPDF and saves their blocks with the trained classifier's proposed labels as JSON; `src/TextClassifierTrainer.py` fine-tunes the classifier (BERT included) on such pages and saves it to the local folder. The trainer continues from the saved classifier when there is one; otherwise it starts from the pretrained `bert-base-uncased` weights and logs a warning.

3. **Text Structuring** (`src/TextAssembler.py`, `src/TextAnalyzer.py`):
   - Assembles classified text into structured chapters for audiobook generation: neighbouring blocks with the same label are merged, a new chapter starts at each page with a chapter title, and each chapter gets its title, epigraph, paragraphs and annotations.
   - A local Llama 2 chat model (`meta-llama/Llama-2-7b-chat-hf`, a gated model: Meta has to grant access on Hugging Face) is asked whether a paragraph continues across a page break, how to split annotation text into paragraphs, and which paragraph an annotation belongs to.
   - The run ends by printing the assembled book as text.

4. **Text-to-Speech (TTS)** (`src/TextVocalizer.py`):
   - A text-to-speech class is written: it wraps the VITS model `facebook/mms-tts-eng`, which produces 16,000 Hz audio, and a second class writes a waveform to a WAV file with SciPy at the sampling rate it is given.
   - It is not called yet: `src/PdfToWavConverter.py` imports it but does not use it, so no audio is produced today.
   - The TTS model will also be hosted on Hugging Face Hub upon development.

---

## Future Plans

- Implementing and training a TTS model.
- Ensuring seamless integration between text structuring and audio generation.
- Supporting additional formats and languages.

---

## Demo input

`statics/books/on_liberty_ch_1.pdf`, the input of the run in `src/app.py`, is Chapter I, "Introductory" (24 scanned pages), of *On Liberty* by John Stuart Mill (1806–1873), first published in 1859; this printing is New York: Henry Holt and Company, dated "[1905?]" in Cornell University Library's catalogue record. The pages were cut, unchanged, from the scan of Cornell's copy on the Internet Archive: https://archive.org/details/cu31924073630745.

Licence: public domain. The scan's own notice reads: "There are no known copyright restrictions in the United States on the use of the text."

---

## Known limitations

As of 9 December 2026:

- No audio is produced: the speech class is written and not called.
- The classifier's weights are not downloaded by the code. They have to be placed in `src/models/img_to_speech-book_text_classifier_model`; without them the program stops with an error that names that folder.
- The Llama 2 stage is tested with a stub model only; no run with the real weights backs it (the model is gated, and CI downloads no model).
- The pinned torch 2.13.0 has no wheel for macOS on Intel (x86_64), so these requirements do not install there.

---

## Installation and Usage

### Dependencies

- Python 3.11 (the version in `.python-version`)
- Tesseract OCR for text recognition
- `pymupdf` for cutting single pages when generating training data
- `transformers` for BERT-based classification
- `torch` for deep learning workflows
- `poppler` for pdf processing
- Access to the gated `meta-llama/Llama-2-7b-chat-hf` model on Hugging Face, for text structuring
- Additional dependencies listed in `requirements.txt`.

### Steps to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/aluppol/img_to_speech.git
   cd img_to_speech
   ```

2. Install dependencies (the CPU build of torch first, as CI does; plain `pip install -r requirements.txt` on Linux pulls the CUDA build instead):
   ```bash
   pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

3. Install tesseract (for text from image extraction) and poppler (for rendering PDF pages):
   ```bash
   sudo apt-get install tesseract-ocr poppler-utils
   ```

4. Run the pipeline on the demo input, from the repository root (it prints the assembled text):
   ```bash
   python src/app.py
   ```

5. Run the tests, from the repository root (they download no model; the OCR test needs tesseract and poppler and is skipped without them):
   ```bash
   python -m unittest discover -s test -t . -v
   ```

### What was verified (9 December 2026)

- CI (`.github/workflows/ci.yml`, Ubuntu 24.04, Python 3.11) installs the CPU build of `torch==2.13.0` and then `requirements.txt` (`pip check` finds no broken requirement), and runs the test suite with Hugging Face downloads switched off. It checks that every module imports, and it includes an OCR of the first page of the demo input with Tesseract; a classifier built on a tiny BERT configuration, saved and loaded again with the same weights; the refusal to run without trained weights; the Llama 2 checks with a stub model answering yes or no; the assembler's chapters, page joins, annotations and the paragraphs of later pages (before this change the second paragraph of every page after the first was dropped); and a waveform written to a WAV file and read back at the given sampling rate.
- Not run: the published classifier weights, Llama 2 and the speech model (CI downloads no model), and so the full `python src/app.py`.
- Recorded on 16 September 2026 and not repeated today: with torch 2.13.0 and transformers 5.10.1, the same loading change (BERT built from its configuration) let the published weights load and label a test page, and writing the speech model's output with SciPy at the model's sampling rate gave a correct 16 kHz file.
- On an Intel Mac the pins do not install: there is no macOS x86_64 wheel for torch 2.13.0.

## Licensing

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**:

- **Personal use**: Allowed for everyone.
- **Commercial use**: Prohibited unless explicitly approved by the author.

You may copy, distribute, remix, transform, and build upon this work non-commercially, as long as you credit the author. Commercial use is not permitted without prior approval.

For more details, refer to the [CC BY-NC 4.0 License](https://creativecommons.org/licenses/by-nc/4.0/).

## Contributing

Contributions are welcome! Please submit a pull request or open an issue to suggest improvements.

## Contact

For questions or commercial inquiries, please contact:  
albert.y.luppol@gmail.com

## Author

This project is maintained by Albert Luppol.

Feel free to reach out with any questions, suggestions, or contributions.

Copyright (c) 2024 Albert Luppol


Useful dev commands:
```bash
pdftk statics/books/on_liberty_ch_1.pdf cat 9 output statics/books/on_liberty_ch_1_9.pdf
```
