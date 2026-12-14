import re

from num2words import num2words

from normalize import MONTHS, normalize_text


MONTH = "|".join(MONTHS)
NUMBER = r"[1-9][0-9]{0,2}"
UNITS = {"рублей": "рублей", "баллов": "баллов", "билетов": "билетов",
         "документов": "документов", "документа": "документов"}
SINCE_DATE = re.compile(rf"\b(с|со)\s+([1-9][0-9]?)\s+({MONTH})\b", re.IGNORECASE)
YEAR = re.compile(r"(?<![\w,./+-])([12][0-9]{3})\s+года\b", re.IGNORECASE)
WITH_QUANTITY = re.compile(
    rf"\b(с|со)\s+({NUMBER})\s+(участниками|студентами|документами|билетами|рублями)\b",
    re.IGNORECASE,
)
RANGE = re.compile(
    rf"(?<![\w,./+-])(?:\bот\s+({NUMBER})\s+до\s+({NUMBER})|"
    rf"({NUMBER})\s*[-–—]\s*({NUMBER}))\s+({'|'.join(UNITS)})\b",
    re.IGNORECASE,
)


def normalize_extended(text):
    def since_date(match):
        before, day, month = match.groups()
        if int(day) > 31:
            return match[0]
        words = num2words(int(day), lang="ru", to="ordinal", gender="n", case="g")
        return f"{before} {words} {month}"

    def year_words(match):
        year = num2words(int(match[1]), lang="ru", to="ordinal", case="g")
        return f"{year} года"

    def with_quantity(match):
        before, number, noun = match.groups()
        words = num2words(int(number), lang="ru", case="i")
        return f"{before} {words} {noun}"

    def range_words(match):
        first, last, dash_first, dash_last, unit = match.groups()
        lower = num2words(int(first or dash_first), lang="ru", case="g")
        upper = num2words(int(last or dash_last), lang="ru", case="g")
        leader = "От" if match.start() == 0 else "от"
        return f"{leader} {lower} до {upper} {UNITS[unit.lower()]}"

    text = SINCE_DATE.sub(since_date, text)
    text = YEAR.sub(year_words, text)
    text = WITH_QUANTITY.sub(with_quantity, text)
    text = RANGE.sub(range_words, text)
    return normalize_text(text)
