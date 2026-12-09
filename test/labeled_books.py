from typing import List, Sequence, Tuple

from LabelTransformer import Label, label_transformer
from TextClassifier import LabeledFeaturedBook, LabeledFeaturedPage
from TextPreprocessor import FeaturedPage

from test.words import featured_block

BlockSpec = Tuple[Label, Sequence[str]]


def labeled_page(*blocks: BlockSpec) -> LabeledFeaturedPage:
    featured_page = FeaturedPage([featured_block(paragraphs, number) for number, (_, paragraphs) in enumerate(blocks, start=1)])
    labels = [label_transformer.to_int(label) for label, _ in blocks]
    return LabeledFeaturedPage(featured_page, labels)


def labeled_book(pages: List[List[BlockSpec]]) -> LabeledFeaturedBook:
    return LabeledFeaturedBook([labeled_page(*page) for page in pages])
