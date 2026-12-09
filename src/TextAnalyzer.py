import logging
from typing import List
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

YES_OR_NO_ANSWER_TOKENS = 8
PARAGRAPHS_ANSWER_TOKENS = 1000

logger = logging.getLogger(__name__)


class TextAnalyzer:
    def __init__(self, model_dir='src/models/img_to_speech-book_text_analyzer_model', model_name='meta-llama/Llama-2-7b-chat-hf'):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForCausalLM.from_pretrained(model_dir)
            logger.info('Model loaded from %s', model_dir)
        except Exception as e:
            logger.warning('Failed to load the model from %s (%s); initializing it from %s', model_dir, e, model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name)

            path_to_model_dir = Path(model_dir)
            if not path_to_model_dir.exists():
                Path(model_dir).mkdir(parents=True, exist_ok=True)

            self.tokenizer.save_pretrained(model_dir)
            self.model.save_pretrained(model_dir)
            

    def is_the_same_paragraph(self, end_of_page: str, beginning_of_next_page: str) -> bool:
        end_of_page = end_of_page[-1000:]
        beginning_of_next_page = beginning_of_next_page[:1000]
        prompt = f'''Does sentences in the triple brackets belong to the same paragraph? \n
            """ {end_of_page}"""\n"""{beginning_of_next_page}"""\n
            Answer with "yes" or "no" only.'''
        return self.__is_yes(self.__answer(prompt, YES_OR_NO_ANSWER_TOKENS))

    def split_text_to_paragraphs(self, text: str) -> List[str]:
        prompt = f'''Split text provided in the triple brackets into paragraphs: \n
            """ {text}"""\n
            Provide answer in the next form:
            ""
            Paragraph 1\n\nParagraph 2\n\nParagraph3\n\n...
            ""
            \n\n\nNo matter what not include anything else other then exactly the same text that was provided splitted into described format'''
        return self.__answer(prompt, PARAGRAPHS_ANSWER_TOKENS).split("\n\n")

    def is_annotation_belong_to_the_text(self, text: str, annotation: str) -> bool:
        prompt = f'''Does annotation provided in the triple brackets belong to the text provided in double brackets? \n
            """ {annotation}"""\n""{text}""\n
            Answer with "yes" or "no" only.'''
        return self.__is_yes(self.__answer(prompt, YES_OR_NO_ANSWER_TOKENS))

    def __answer(self, prompt: str, max_new_tokens: int) -> str:
        inputs = self.tokenizer(prompt, return_tensors='pt')
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        answer_token_ids = outputs[0][inputs['input_ids'].shape[1]:]
        return self.tokenizer.decode(answer_token_ids, skip_special_tokens=True)

    @staticmethod
    def __is_yes(answer: str) -> bool:
        return answer.strip().lower().startswith('yes')
