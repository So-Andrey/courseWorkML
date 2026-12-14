import re

from num2words import num2words


GENITIVE = {"без", "более", "для", "до", "из", "менее", "около", "от", "после", "свыше"}
DATIVE = {"к"}
MONTHS = (
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря"
).split()
MASCULINE_NOUNS = (
    "участник(?:а|у|ам|ов)?|студент(?:а|у|ам|ов)?|рубл(?:ь|я|ю|ям|ей)|"
    "документ(?:а|у|ам|ов)?|билет(?:а|у|ам|ов)?"
)
CONTEXT = "|".join(sorted(GENITIVE | DATIVE))
DATE = re.compile(
    rf"(?<![\w,./+-])(?:(?P<before>{CONTEXT})\s+)?"
    rf"(?P<day>[1-9][0-9]?)\s+(?P<month>{'|'.join(MONTHS)})\b",
    re.IGNORECASE,
)
QUANTITY = re.compile(
    rf"(?<![\w,./+-])(?P<before>{CONTEXT})\s+"
    rf"(?P<number>[1-9][0-9]{{0,2}})\s+(?P<noun>{MASCULINE_NOUNS})\b",
    re.IGNORECASE,
)


def number_case(before):
    word = (before or "").lower()
    if word in GENITIVE:
        return "g"
    if word in DATIVE:
        return "d"
    return "n"


def normalize_text(text):
    def date_words(match):
        day = int(match["day"])
        if day > 31:
            return match[0]
        before = match["before"]
        words = num2words(day, lang="ru", to="ordinal", gender="n", case=number_case(before))
        if before:
            return f"{before} {words} {match['month']}"
        if match.start() == 0:
            words = words.capitalize()
        return f"{words} {match['month']}"

    def quantity_words(match):
        words = num2words(int(match["number"]), lang="ru", case=number_case(match["before"]))
        return f"{match['before']} {words} {match['noun']}"

    return QUANTITY.sub(quantity_words, DATE.sub(date_words, text))
