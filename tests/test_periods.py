"""Period parsing for questions and filing labels, and the check that compares them."""

import unittest
from datetime import date

from rag.periods import Period, TextPeriod, period_mismatch, question_period, text_period

THREE_MONTHS = Period("duration", 3, date(2026, 9, 30))
NINE_MONTHS = Period("duration", 9, date(2026, 9, 30))
QUARTER_END = Period("instant", None, date(2026, 9, 30))
YEAR_END = Period("instant", None, date(2025, 12, 31))


class QuestionPeriodTests(unittest.TestCase):
    def test_question_periods(self):
        cases = {
            "for the three months ended September 30, 2026": THREE_MONTHS,
            "for the nine months ended September 30, 2026": NINE_MONTHS,
            "for the fiscal year to date (January 1, 2026 through September 30, 2026)": NINE_MONTHS,
            "from June 30, 2026 to September 30, 2026": THREE_MONTHS,
            "for the quarter ended September 30, 2026": THREE_MONTHS,
            "for the third quarter of 2026": THREE_MONTHS,
            "for the year ended December 31, 2025": Period("duration", 12, date(2025, 12, 31)),
            "as of September 30, 2026": QUARTER_END,
            "at December 31, 2025": YEAR_END,
        }
        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(question_period(f"What was Acme’s net income {phrase}?"), expected)

    def test_no_explicit_period(self):
        self.assertIsNone(question_period("What was Acme’s net income last quarter?"))
        self.assertIsNone(question_period("What was Acme’s net income in 2026?"))


class TextPeriodTests(unittest.TestCase):
    def test_labels(self):
        cases = {
            "Three months ended September 30, 2026": TextPeriod("duration", 3, 2026, 9, 30, None),
            "Nine Months Ended September 2026": TextPeriod("duration", 9, 2026, 9, None, None),
            "Third Quarter 2026": TextPeriod("duration", 3, 2026, None, None, 3),
            "Nine Months 2026": TextPeriod("duration", 9, 2026, None, None, None),
            "Q3 2026": TextPeriod("duration", 3, 2026, None, None, 3),
            "2026 Quarters Second": TextPeriod("duration", 3, 2026, None, None, 2),
            "Year ended December 31, 2025": TextPeriod("duration", 12, 2025, 12, 31, None),
            "From December 31, 2025 to Sept 30, 2026": TextPeriod("duration", 9, 2026, 9, 30, None),
            "As of Sep. 30, 2026": TextPeriod("instant", None, 2026, 9, 30, None),
            "As of December 2025": TextPeriod("instant", None, 2025, 12, None, None),
            "Wealth 2026": TextPeriod(None, None, 2026, None, None, None),
        }
        for label, expected in cases.items():
            with self.subTest(label=label):
                self.assertEqual(text_period(label), expected)

    def test_unclear_labels(self):
        for label in ["Table dates Jun. 30, 2026 and Sep. 30, 2026", "Total as of",
                      "As of September 30, 2026 and December 31, 2025", "Nine months ended Sep 30,", ""]:
            with self.subTest(label=label):
                self.assertIsNone(text_period(label))


class PeriodMismatchTests(unittest.TestCase):
    def check(self, question, label):
        return period_mismatch(question, text_period(label), label)

    def test_matching_labels(self):
        for question, label in [
            (THREE_MONTHS, "Three months ended September 30, 2026"),
            (THREE_MONTHS, "Three Months Ended September 2026"),
            (THREE_MONTHS, "Third Quarter 2026"),  # Citigroup: only a year, compared on length and year
            (THREE_MONTHS, "Q3 2026"),
            (NINE_MONTHS, "Nine Months 2026"),
            (NINE_MONTHS, "From December 31, 2025 to September 30, 2026"),
            (QUARTER_END, "As of September 30, 2026"),
            (QUARTER_END, "As of September 2026"),
            (QUARTER_END, "Q3 2026"),  # period-end balance in a quarter column
            (YEAR_END, "As of Dec. 31, 2025"),
        ]:
            with self.subTest(question=question, label=label):
                self.assertIsNone(self.check(question, label))

    def test_mismatching_labels(self):
        for question, label, reason in [
            (THREE_MONTHS, "Nine months ended September 30, 2026", "3 months, text shows 9 months"),
            (NINE_MONTHS, "Three months ended September 30, 2026", "9 months, text shows 3 months"),
            (NINE_MONTHS, "Third Quarter 2026", "9 months, text shows 3 months"),
            (THREE_MONTHS, "Three months ended September 30, 2025", "text shows 2025"),
            (THREE_MONTHS, "Three months ended June 30, 2026", "text shows June"),
            (THREE_MONTHS, "Q2 2026", "text shows Q2"),
            (THREE_MONTHS, "As of September 30, 2026", "no period length"),
            (THREE_MONTHS, "Wealth 2026", "no period length"),
            (QUARTER_END, "As of December 31, 2025", "text shows 2025"),
            (QUARTER_END, "Nine months ended September 30, 2026", "text shows 9 months"),
            (QUARTER_END, "2026 $ in millions", "only a year"),
            (YEAR_END, "Q3 2025", "text shows Q3"),
            (THREE_MONTHS, "Table dates Jun. 30, 2026 and Sep. 30, 2026", "no clear period"),
        ]:
            with self.subTest(question=question, label=label):
                self.assertIn(reason, self.check(question, label))


if __name__ == "__main__":
    unittest.main()
