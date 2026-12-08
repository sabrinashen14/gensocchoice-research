import os
import unittest
from unittest.mock import patch

from PROSE.utils.llm_tools import GPT, LLMConfigurationError
from PROSE.utils.logprobs_tools import get_visible_content_logprobs


class LocalVLLMCompatibilityTests(unittest.TestCase):
    def test_external_endpoint_is_rejected_before_request(self):
        with patch.dict(
            os.environ,
            {"GSS_LLM_BASE_URL": "https://api.openai.com/v1"},
            clear=False,
        ):
            with self.assertRaises(LLMConfigurationError):
                _ = GPT(model="unused").client

    def test_gpt_oss_logprobs_are_limited_to_final_channel(self):
        completion = {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {"token": "<|channel|>"},
                            {"token": "analysis"},
                            {"token": "<|message|>"},
                            {"token": "reasoning text"},
                            {"token": "<|end|>"},
                            {"token": "<|start|>"},
                            {"token": "assistant"},
                            {"token": "<|channel|>"},
                            {"token": "final"},
                            {"token": "<|message|>"},
                            {"token": "6", "top_logprobs": []},
                            {"token": "<|return|>"},
                        ]
                    }
                }
            ]
        }

        visible = get_visible_content_logprobs(completion)

        self.assertEqual([entry["token"] for entry in visible], ["6"])

    def test_gpt_oss_final_channel_without_return_token_is_supported(self):
        completion = {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {"token": "<|channel|>"},
                            {"token": "analysis"},
                            {"token": "<|message|>"},
                            {"token": "reasoning text"},
                            {"token": "<|end|>"},
                            {"token": "<|start|>"},
                            {"token": "assistant"},
                            {"token": "<|channel|>"},
                            {"token": "final"},
                            {"token": "<|message|>"},
                            {"token": "2", "top_logprobs": []},
                        ]
                    }
                }
            ]
        }

        visible = get_visible_content_logprobs(completion)

        self.assertEqual([entry["token"] for entry in visible], ["2"])


if __name__ == "__main__":
    unittest.main()
