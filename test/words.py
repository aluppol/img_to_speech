from typing import Sequence

from TextExtractor import FeaturedWord
from TextPreprocessor import FeaturedBlock


def featured_word(text: str, block_number: int = 1, paragraph_number: int = 1, line_number: int = 1,
                  left: int = 10, top: int = 10, width: int = 20, height: int = 12) -> FeaturedWord:
    return FeaturedWord(level=5, page_number=1, block_number=block_number, paragraph_number=paragraph_number,
                        line_number=line_number, word_number=1, left_position=left, top_position=top,
                        box_width=width, box_height=height, confidence_score=95, text_content=text)


def featured_block(paragraphs: Sequence[str], block_number: int = 1) -> FeaturedBlock:
    words = [featured_word(word, block_number, paragraph_number)
             for paragraph_number, paragraph in enumerate(paragraphs, start=1)
             for word in paragraph.split()]
    return FeaturedBlock(words)
