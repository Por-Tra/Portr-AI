"""
████████████   ██ ██████              ██                            ████      ██
██        ██ ████     ████            ███                          ██ ███     ██
██        ██████        ███ ██████████████████ ████████           ███  ███    ██
███████████████         ███ ██        ███      ██                ██     ███   ██
██          ███         ███ ██        ███      ██     █████████ ████████████  ██
██           █████   █████  ██        ████     ██              ███        ███ ██
██             █████████    ██         ███████ ██             ███          ██ ██

auteur : @ChatGPT(LLM)

File name : test_sft_inference.py

"""

import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import torch
import main
from inference.generate import generate_from_prompt


class SFTInferenceTests(unittest.TestCase):
    def test_sft_and_base_share_the_filter_and_keep_their_own_decoding_settings(self):
        for sft in (False, True):
            with patch("builtins.input",side_effect=["question",":quit"]), \
                 patch.object(main,"generate_from_prompt",return_value=([1],"reponse")) as generate, \
                 contextlib.redirect_stdout(io.StringIO()):
                main._interactive_reprompt_loop(Mock(),Mock(),torch.device("cpu"),sft)
            expected = main.SFT_INFER_TEMPERATURE if sft else main.INFER_TEMPERATURE
            self.assertEqual(generate.call_args.kwargs["temperature"],expected)
            self.assertEqual(generate.call_args.kwargs["use_sft_template"],sft)
            self.assertEqual(generate.call_args.kwargs["no_repeat_ngram_size"], main.INFER_NO_REPEAT_NGRAM_SIZE)

    def test_base_decoding_blocks_period_variants_and_repeated_four_grams(self):
        tokenizer = Mock(end_of_word="")
        vocabulary = {"a": 0, ".": 1, "_.": 2, "_suite": 3, "<EOS>": 4}
        tokenizer.get_token_to_id.return_value = vocabulary
        tokenizer.get_id_to_token.return_value = {idx: token for token, idx in vocabulary.items()}
        tokenizer.encode.return_value = [vocabulary["."]]
        model = main.GPT(5, 8, embedding_dim=8, num_blocks=1, num_heads=2)
        favored = torch.tensor([[0.0, 5.0, 4.0, 3.0, 2.0]])
        with patch.object(model.output_head, "forward", return_value=favored):
            for temperature in (0.0, 0.9):
                ids, _ = generate_from_prompt(
                    model, tokenizer, ".", max_new_tokens=18, temperature=temperature, top_k=1,
                    use_sft_template=False, no_repeat_ngram_size=4,
                )
                self.assertEqual(ids[:4], [1, 1, 1, 3])
                generated = ids[1:]
                ngrams = list(zip(generated, generated[1:], generated[2:], generated[3:]))
                self.assertEqual(len(ngrams), len(set(ngrams)))

    def test_sft_menu_starts_with_the_users_question(self):
        with patch.object(main,"_assert_no_incomplete_preparation"), \
             patch.object(main.Tokenizer,"load",return_value=Mock()), \
             patch.object(main,"_sft_model_path",return_value=Path("sft_model.pt")), \
             patch.object(main,"_load_model_for_inference_from_artifact",return_value=Mock()), \
             patch.object(main,"_run_inference") as canned, \
             patch.object(main,"_interactive_reprompt_loop") as interactive:
            main._inference_action(torch.device("cpu"),sft=True)
        canned.assert_not_called()
        self.assertTrue(interactive.call_args.kwargs["use_sft_template"])
