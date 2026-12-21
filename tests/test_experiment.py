import json
import unittest

from src.evaluate import claim_flags, exact_mcnemar, parse_fenced_answer, scores, wilson
from src.infer import LocalQwen, parse_answer, prompt_messages, session_batches
from src.matched_urls import match_root_urls
from src.publication_review import sweep_confidence


class InferenceContractTests(unittest.TestCase):
    def test_separating_long_urls_keeps_prediction_order(self):
        model = LocalQwen.__new__(LocalQwen)
        calls = []

        def predict(batch):
            texts = [messages[-1]["content"][0]["text"] for messages in batch]
            calls.append(texts)
            return texts

        model.predict_padded = predict
        texts = ["first", "x" * 1000, "third", "fourth", "fifth"]
        messages = [[{"content": [{"type": "text", "text": text}]}] for text in texts]
        self.assertEqual(model.predict_many(messages), texts)
        self.assertEqual(calls, [["first", "third", "fourth", "fifth"], ["x" * 1000]])

    def test_batches_preserve_input_condition_and_skip_checkpoints(self):
        jobs = [({"id": str(i)}, condition) for i in range(3) for condition in ("url", "image")]
        previous = {("1", "url"), ("0", "image")}
        batches = session_batches(jobs, ("url", "image"), 2, previous, 3)
        self.assertEqual(
            [[(row["id"], condition) for row, condition in batch] for batch in batches],
            [[("0", "url")], [("1", "image")], [("2", "url")]],
        )

    def test_only_selected_modalities_reach_prompt(self):
        sample = {"id": "private-id", "label": "private-label", "url": "https://example.org/"}
        image = object()
        for condition, types in (("url", ["text"]), ("image", ["image"]),
                                 ("both", ["text", "image"]), ("criteria", ["text", "image"])):
            with self.subTest(condition=condition):
                messages = prompt_messages(sample, condition, "base", "rules", image)
                self.assertEqual([v["type"] for v in messages[1]["content"]], types)
                self.assertNotIn("private-id", repr(messages))
                self.assertNotIn("private-label", repr(messages))
                self.assertEqual("example.org" in repr(messages), condition != "image")
                self.assertEqual("rules" in messages[0]["content"], condition == "criteria")

    def test_strict_json(self):
        payload = {"prediction": "uncertain", "confidence": 0, "evidence": [], "uncertainties": []}
        self.assertEqual(parse_answer(json.dumps(payload)), payload)
        self.assertIsNone(parse_answer("```json\n" + json.dumps(payload) + "\n```"))
        self.assertIsNone(parse_answer(json.dumps({**payload, "confidence": True})))
        self.assertIsNone(parse_answer(json.dumps({**payload, "evidence": "text"})))

    def test_binary_answers_require_a_binary_label(self):
        labels = ("legitimate", "phishing")
        payload = {"prediction": "uncertain", "confidence": 0, "evidence": [], "uncertainties": []}
        self.assertIsNone(parse_answer(json.dumps(payload), labels))
        payload["prediction"] = "phishing"
        self.assertEqual(parse_answer(json.dumps(payload), labels), payload)

    def test_fence_removal_only_accepts_a_standalone_json_object(self):
        payload = {"prediction": "phishing", "confidence": 85, "evidence": [], "uncertainties": []}
        wrapped = "```json\n" + json.dumps(payload) + "\n```"
        self.assertEqual(parse_fenced_answer(wrapped), payload)
        self.assertIsNone(parse_fenced_answer("Answer:\n" + wrapped))
        self.assertIsNone(parse_fenced_answer(wrapped + "\n" + wrapped))

    def test_root_matching_balances_length_and_excludes_query_and_non_root(self):
        rows = [{"id": id_, "label": label, "url": url} for id_, label, url in (
            ("a", "legitimate", "https://aaaa.example"),
            ("b", "legitimate", "https://bbbbb.example"),
            ("c", "phishing", "https://cccc.example"),
            ("d", "phishing", "https://dddd.example/"),
            ("e", "phishing", "https://eee.example/x"),
            ("f", "phishing", "https://ff.example?x"),
        )]
        self.assertEqual({r["id"] for r in match_root_urls(rows, 7, False)}, {"a", "b", "c", "d"})
        self.assertEqual({r["id"] for r in match_root_urls(rows, 7, True)}, {"a", "c"})

    def test_flag_is_only_extracted_from_evidence(self):
        self.assertEqual(claim_flags({"evidence": [], "uncertainties": ["口コミがわからない"]}, "image"), [])
        self.assertEqual(claim_flags({"evidence": ["SSL証明書が有効"]}, "url"), ["certificate"])


class MetricsTests(unittest.TestCase):
    def test_confidence_sweep_counts_only_accepted_legitimate_labels_as_false_negatives(self):
        truth = {"held": "phishing", "wrong": "phishing", "detected": "phishing",
                 "invalid": "phishing", "regular": "legitimate"}
        predictions = {"held": ("legitimate", 89), "wrong": ("legitimate", 90),
                       "detected": ("phishing", 95), "invalid": ("format_error", None),
                       "regular": ("legitimate", 95)}
        rows = sweep_confidence(truth, predictions)
        self.assertEqual(rows[0]["false_negative"], 2)
        self.assertEqual(rows[90]["false_negative"], 1)
        self.assertEqual(rows[90]["review"], 2)
        self.assertEqual(rows[90]["true_positive"], 1)

    def test_exact_mcnemar_counts_only_discordant_pairs(self):
        first = {0, 1, 2, 3, 4, 5}
        second = {0, 1, 6, 7}
        self.assertEqual(exact_mcnemar(first, second), {"first_only": 4, "second_only": 2, "p_value": .6875})
        self.assertEqual(exact_mcnemar(first, first)["p_value"], 1.0)

    def test_errors_are_in_full_denominator(self):
        matrix = {
            "legitimate": {"legitimate": 3, "phishing": 1, "uncertain": 1, "format_error": 0},
            "phishing": {"legitimate": 1, "phishing": 2, "uncertain": 1, "format_error": 1},
        }
        full, decided = scores(matrix, False), scores(matrix, True)
        self.assertEqual(full["n"], 10)
        self.assertEqual(full["accuracy"], .5)
        self.assertEqual(full["recall"], .4)
        self.assertEqual(full["fnr"], .2)
        self.assertEqual(full["not_detected"], .6)
        self.assertEqual(decided["n"], 7)
        self.assertAlmostEqual(decided["accuracy"], 5 / 7)
        self.assertIsNone(wilson(0, 0))


if __name__ == "__main__":
    unittest.main()
