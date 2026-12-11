import csv
import unittest

from normalize import normalize_text
from normalize_extended import normalize_extended
from run_experiment import ROOT, contains_target
from run_extended import DATASET, match


class ExperimentTest(unittest.TestCase):
    def test_normalization_on_development_examples(self):
        with (ROOT / "data/sentences.csv").open(newline="", encoding="utf-8") as file:
            for example in csv.DictReader(file):
                if example["split"] == "dev":
                    with self.subTest(id=example["id"]):
                        self.assertTrue(contains_target(normalize_text(example["text"]), example["expected"]))

    def test_template_groups_are_disjoint(self):
        with (ROOT / "data/sentences.csv").open(newline="", encoding="utf-8") as file:
            examples = list(csv.DictReader(file))
        dev = {example["group"] for example in examples if example["split"] == "dev"}
        test = {example["group"] for example in examples if example["split"] == "test"}
        self.assertTrue(dev and test)
        self.assertTrue(dev.isdisjoint(test))

    def test_matcher_keeps_inflections_and_word_boundaries(self):
        self.assertTrue(contains_target("Открыто до ЧЕТВЁРТОГО мая.", "до четвертого мая"))
        self.assertFalse(contains_target("Открыто до четыре мая.", "до четвертого мая"))
        self.assertFalse(contains_target("Открыто до четырнадцатого мая.", "до четвертого мая"))
        self.assertFalse(contains_target("Открыто до 4 мая.", "до четвертого мая"))

    def test_unsupported_numbers_remain_unchanged(self):
        text = "Работаем с версией 2.0 и ждем счета до 1,5 рубля."
        self.assertEqual(normalize_text(text), text)

    def test_extended_development_examples_and_group_split(self):
        with DATASET.open(newline="", encoding="utf-8") as file:
            examples = list(csv.DictReader(file))
        dev = [row for row in examples if row["split"] == "dev"]
        test = [row for row in examples if row["split"] == "test"]
        self.assertEqual((len(dev), len(test)), (16, 48))
        self.assertTrue({row["group"] for row in dev}.isdisjoint(row["group"] for row in test))
        for row in dev:
            with self.subTest(id=row["id"]):
                self.assertTrue(match(normalize_extended(row["text"]), row["expected"]))

    def test_extended_metric_accepts_alternative_range_reading(self):
        expected = "от пяти до девяти баллов|пять девять баллов"
        self.assertTrue(match("Оценка составила пять-девять баллов.", expected))
        self.assertFalse(match("Оценка составила пять-десять баллов.", expected))
