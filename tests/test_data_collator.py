import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from data_collator import SelfDistillationDataCollator


class PromptPaddingTest(unittest.TestCase):
    def test_batched_prompts_end_at_the_same_token_as_individual_prompts(self):
        backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "assistant": 2}, unk_token="[UNK]"))
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="[PAD]",
            unk_token="[UNK]",
            chat_template="{{ messages[0]['content'] }} assistant",
        )
        examples = [
            {"problem": "2 + 2", "solution": "4"},
            {"problem": "1 + 2 + 3", "solution": "1 + 2 + 3 = 6"},
        ]

        for reason_first in (False, True):
            collate = SelfDistillationDataCollator(tokenizer, reason_first=reason_first)
            batch = collate(examples)
            single = collate(examples[:1])
            teacher = (
                ("teacher_reasoning_prompts", "teacher_reasoning_attention_mask")
                if reason_first
                else ("teacher_prompts", "teacher_prompt_attention_mask")
            )
            for prompt, mask in (("student_prompts", "student_prompt_attention_mask"), teacher):
                with self.subTest(reason_first=reason_first, prompt=prompt):
                    expected = single[prompt][0]
                    padding = batch[prompt].shape[1] - len(expected)
                    self.assertGreater(padding, 0)
                    self.assertTrue(torch.equal(batch[prompt][0, padding:], expected))
                    self.assertEqual(batch[mask][0].tolist(), [0] * padding + [1] * len(expected))
