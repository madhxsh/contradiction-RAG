import tempfile
import unittest
from datetime import date
from pathlib import Path

from crag import (
    ContradictionRAG,
    Passage,
    load_corpus,
    numeric_conflict,
    negation_conflict,
    tokenize,
    course_fee_requires_explicit_match,
    course_fee_answer,
    courses_without_fee_answer,
)


class CoreRagTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            Passage(
                0, "policy_old", "Old Policy", "archive",
                date(2024, 1, 1), 0.5,
                "Refund requests are available within 14 days.",
            ),
            Passage(
                1, "policy_new", "New Policy", "official",
                date(2025, 1, 1), 0.9,
                "Refund requests are available within 30 days.",
            ),
        ]

    def test_numeric_conflict_detected(self):
        conflict = numeric_conflict(
            tokenize(self.passages[0].text),
            tokenize(self.passages[1].text),
        )

        self.assertIsNotNone(conflict)
        self.assertEqual(conflict[0], "numeric")
        self.assertIn("14", conflict[2])
        self.assertIn("30", conflict[2])

    def test_negation_conflict_detected(self):
        conflict = negation_conflict(
            tokenize("AcmeCloud is SOC 2 certified."),
            tokenize("AcmeCloud is not SOC 2 certified."),
        )

        self.assertIsNotNone(conflict)
        self.assertEqual(conflict[0], "negation")

    def test_newer_reliable_source_resolves_dispute(self):
        rag = ContradictionRAG(self.passages)
        result = rag.ask("How many days are refund requests available?")

        self.assertEqual(len(result.disputes), 1)
        dispute = result.disputes[0]
        self.assertTrue(dispute.resolved)
        self.assertEqual(dispute.top.doc_id, "policy_new")
        self.assertIn("30", dispute.top.text)

    def test_no_relevant_passage_returns_none_confidence(self):
        rag = ContradictionRAG(self.passages)
        rag.min_score = 0.99

        result = rag.ask("What is the capital of Mars?")

        self.assertEqual(result.confidence, "none")
        self.assertFalse(result.hits)
        self.assertIn("No relevant passages found.", rag.render(result))

    def test_render_shows_preferred_source_and_conflict(self):
        rag = ContradictionRAG(self.passages)
        result = rag.ask("How many days are refund requests available?")
        rendered = rag.render(result)

        self.assertIn("policy_new", rendered)
        self.assertIn("policy_old", rendered)
        self.assertIn("CONFLICT", rendered)

    def test_cse_fee_question_does_not_infer_btech_fee(self):
        passages = [
            Passage(
                0, "fees", "Course Fees", "college",
                date(2025, 1, 1), 0.5,
                "B.Tech Fees ranges from Rs 30,000 to Rs 125,000 per semester.",
            ),
            Passage(
                1, "fees", "Course Fees", "college",
                date(2025, 1, 1), 0.5,
                "B.Tech Fees ranges from Rs 40,000 to Rs 70,000 per semester.",
            ),
        ]
        rag = ContradictionRAG(
            passages,
            generator=lambda _prompt: "B.E. CSE costs Rs 40,000 to Rs 70,000.",
        )

        result = rag.ask("Give me the fees structure of B.E CSE")

        self.assertIn("No passage explicitly names B.E. CSE", result.llm_answer)
        self.assertNotIn("B.E. CSE costs", result.llm_answer)
        missing = course_fee_requires_explicit_match(
            "Give me the fees structure of B.E CSE",
            [(passages[0], 1.0)],
        )
        self.assertIsNotNone(missing)

    def test_bca_fee_answer_uses_only_named_course_passage(self):
        page = Passage(
            0, "fees", "Course Fees", "college",
            date(2025, 1, 1), 0.5,
            "BCA Fees ranges from Rs. 28,000 to Rs. 55,000 per semester "
            "MBA Fees ranges from Rs. 35,000 to Rs. 65,000 per semester",
        )
        rag = ContradictionRAG(
            [page],
            generator=lambda _prompt: "This unrelated answer mentions MCA.",
        )

        result = rag.ask("What is the BCA course fee for 2025-2026?")

        self.assertIn("Rs. 28,000", result.llm_answer)
        self.assertIn("Rs. 55,000", result.llm_answer)
        self.assertNotIn("MCA", result.llm_answer)
        self.assertNotIn("unrelated answer", result.llm_answer)
        answer = course_fee_answer(
            "What is the BCA course fee for 2025-2026?",
            [(page, 1.0)],
        )
        self.assertIsNotNone(answer)

    def test_mtech_answer_excludes_part_time_variant(self):
        page = Passage(
            0, "fees", "Course Fees", "college",
            date(2025, 1, 1), 0.5,
            "M.TECH Rs 50,000 per semester "
            "B.TECH/M.TECH(PT) Fees ranges from Rs 28,000 to Rs 35,000 per semester",
        )

        answer = course_fee_answer(
            "What is the M.Tech fee per semester?",
            [(page, 1.0)],
        )

        self.assertIsNotNone(answer)
        self.assertIn("Rs 50,000", answer)
        self.assertNotIn("28,000", answer)
        self.assertNotIn("35,000", answer)

    def test_consistent_mtech_sources_are_not_reported_as_different(self):
        page = Passage(
            0, "fees", "Course Fees", "college",
            date(2025, 1, 1), 0.5,
            "M.TECH Rs 50,000 per semester",
        )
        other_page = Passage(
            1, "fees", "Course Fees", "college",
            date(2025, 1, 1), 0.5,
            "M.Tech Rs. 50,000 per semester",
        )

        answer = course_fee_answer(
            "What is the M.Tech fee per semester?",
            [(page, 1.0), (other_page, 0.9)],
        )

        self.assertIsNotNone(answer)
        self.assertIn("Multiple passages report the same fee.", answer)

    def test_courses_without_fee_extract_explicit_list(self):
        page = Passage(
            0, "fees", "Course Fees", "college",
            date(2025, 1, 1), 0.5,
            "Courses with no fee shown in the image: "
            "Law-UG, LLM, B.Sc - Nursing, M.Sc - Nursing, "
            "B.Pharm, D.Pharm, Pharm.D, M.Pharm, MPT.",
        )

        answer = courses_without_fee_answer(
            "What courses have no fee shown?",
            [(page, 1.0)],
        )

        self.assertIsNotNone(answer)
        self.assertIn("Law-UG", answer)
        self.assertIn("MPT", answer)
        self.assertNotIn("There is no clear disagreement", answer)

    def test_json_corpus_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.json"
            corpus.write_text(
                '[{"id":"rule","text":"Deletion is restricted for 20 days.",'
                '"date":"2025-02-01","source":"official","reliability":0.8}]',
                encoding="utf-8",
            )

            passages = load_corpus(corpus)

        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0].doc_id, "rule")
        self.assertEqual(passages[0].reliability, 0.8)
        self.assertEqual(passages[0].date, date(2025, 2, 1))


if __name__ == "__main__":
    unittest.main()
