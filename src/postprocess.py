import re


TRAILING_PUNCTUATION = " ,.!?;:\n\r\t"
NUMBER = r"\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)*"
SCALE = (
    r"(?:тысяч(?:а|и)?|тыщ(?:а|и)?|тыс|млн|миллион(?:а|ов)?|лям(?:а|ов)?|"
    r"т\.?\s*р|тр|[кkт])(?![а-яa-z])\.?"
)
CURRENCY = r"(?:₽|[$€]|руб(?:лей|ля|ль)?|р)(?![а-яa-z])\.?"
PRICE = rf"{NUMBER}(?:\s*{SCALE})?(?:\s*{CURRENCY})?"
PRICE_PATTERN = re.compile(PRICE, re.IGNORECASE)
RANGE_PATTERN = re.compile(rf"{NUMBER}\s*[-–—]\s*({PRICE})", re.IGNORECASE)
PREFIX_PATTERN = re.compile(
    r"(?:здравствуйте|приветствую|добрый|доброе|доброго|есть|за|до|около|\+\s*-|[±~])\s*[,.:!]?\s*",
    re.IGNORECASE,
)
SUFFIX_PATTERN = re.compile(
    r"(?:[,.:;!]|(?:готов\w*|забер\w*|отда\w*|могу|можно|будет|есть|"
    r"договор\w*|куп\w*|обсуждаемо|рассмотр\w*|пишите)\b)",
    re.IGNORECASE,
)


def clean_prediction(answer: str, messages: list[dict]) -> str:
    price = answer.strip().rstrip(TRAILING_PUNCTUATION)
    if not price or price == "NONE":
        return "NONE"

    price_range = RANGE_PATTERN.fullmatch(price)
    if price_range:
        price = price_range.group(1).strip().rstrip(TRAILING_PUNCTUATION)

    matches = list(PRICE_PATTERN.finditer(price))
    if len(matches) == 1:
        match = matches[0]
        candidate = match.group()
        prefix = price[:match.start()].strip()
        suffix = price[match.end():].strip()
        valid_prefix = (
            not prefix or PREFIX_PATTERN.fullmatch(prefix) or prefix.endswith((",", ":"))
        )
        valid_suffix = (
            not suffix or SUFFIX_PATTERN.match(suffix) or candidate.endswith(".")
        )
        if valid_prefix and valid_suffix:
            price = candidate.strip().rstrip(TRAILING_PUNCTUATION)

    if price and any(price in message["text"] for message in messages if not message["side"]):
        return price
    return "NONE"
