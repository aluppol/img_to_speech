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
   - The program loads the trained weights from the local folder `src/models/img_to_speech-book_text_classifier_model`, which is not part of the repository (it is in `.gitignore`). It does not download them: the files of the published model have to be placed in that folder.
   - Training tools, not part of the run: `src/TrainingDataGenerator.py` cuts single pages out of a book PDF with PyMuPDF and saves their blocks with the classifier's proposed labels as JSON; `src/TextClassifierTrainer.py` fine-tunes the classifier (BERT included) on such pages and saves it to the local folder.

3. **Text Structuring** (`src/TextAssembler.py`, `src/TextAnalyzer.py`):
   - Assembles classified text into structured chapters for audiobook generation: neighbouring blocks with the same label are merged, a new chapter starts at each page with a chapter title, and each chapter gets its title, epigraph, paragraphs and annotations.
   - A local Llama 2 chat model (`meta-llama/Llama-2-7b-chat-hf`, a gated model: Meta has to grant access on Hugging Face) is asked whether a paragraph continues across a page break, how to split annotation text into paragraphs, and which paragraph an annotation belongs to.
   - The run ends by printing the assembled book as text.

4. **Text-to-Speech (TTS)** (`src/TextVocalizer.py`):
   - A text-to-speech class is written: it wraps the VITS model `facebook/mms-tts-eng` and can save a waveform as a WAV file.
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
- The classifier's weights are not downloaded by the code. They have to be placed in `src/models/img_to_speech-book_text_classifier_model`; if that folder is missing, the program builds a new classifier with an untrained output layer and runs with it, so its labels do not come from any training on book pages.
- The Llama 2 checks give the same answer for any input: the check whether a paragraph continues across a page break always comes out as yes, and so does the check whether an annotation belongs to a paragraph, so every annotation of a page goes to its first paragraph. The call that splits annotation text into paragraphs also returns parts of its own prompt.
- `requirements.txt` cannot be installed today, and the two test modules in `test/` test code that is no longer in `src/` (see "What was verified" below).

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

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Install sox (only the speech class, which is not called yet, would use it):
   ```bash
   sudo apt-get install sox libsox-dev libsox-fmt-all
   sudo apt-get install libsndfile1
   ```

4. Install tesseract (for text from image extraction) and poppler (for rendering PDF pages):
   ```bash
   sudo apt-get install tesseract-ocr poppler-utils
   ```

5. Run the pipeline on the demo input, from the repository root (it prints the assembled text):
   ```bash
   python src/app.py
   ```

### What was verified (9 December 2026)

- `pip install -r requirements.txt` fails on Linux x86_64 with Python 3.11: pip reports `ResolutionImpossible`, because `torch==2.13.0` conflicts with `torchaudio==2.2.2` (which requires `torch==2.2.2`), and `transformers==5.5.0`, `tokenizers==0.21.0` and `huggingface-hub==0.27.0` cannot be installed together.
- On an Intel Mac there is no `torch==2.13.0` at all (the newest macOS x86_64 build is 2.2.2).
- So the full run (`python src/app.py`) has not been run on any platform, and the steps above have not been checked end to end.
- The two test modules in `test/` cannot run: they use a module (`src/Text_Extractor_Outdated.py`) and names (`ClassifiedText`, `process_classified_text`, `save_chapter`) that are no longer in `src/`.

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
