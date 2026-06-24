"""
News sentiment engine. Scores headlines for bullish/bearish sentiment per
currency, using a domain-specific financial lexicon rather than generic
sentiment analysis — "beats expectations" is bullish for a currency, but a
generic sentiment model has no idea that's even finance-relevant, let alone
which direction it points.

This is intentionally a transparent, auditable lexicon-based scorer rather
than an opaque black-box model: every sentiment score traces back to which
words matched, which matters for the EXPLAINABLE_AI requirement just as much
as the technical signal engine does.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
import re

BULLISH_TERMS = {
    "beats expectations": 2.0, "beat expectations": 2.0, "exceeds forecast": 2.0,
    "stronger than expected": 1.8, "better than expected": 1.8, "surges": 1.5,
    "rally": 1.3, "rallies": 1.3, "hawkish": 1.5, "rate hike": 1.3, "raises rates": 1.5,
    "tightening": 1.0, "strong jobs": 1.5, "robust growth": 1.5, "upgrade": 1.0,
    "outperform": 1.0, "bullish": 1.5, "expansion": 0.8, "record high": 1.2,
    "above forecast": 1.5, "accelerat": 1.0,  # matches accelerates/accelerating
}

BEARISH_TERMS = {
    "misses expectations": 2.0, "miss expectations": 2.0, "below forecast": 1.8,
    "weaker than expected": 1.8, "worse than expected": 1.8, "plunges": 1.5,
    "slump": 1.3, "slumps": 1.3, "dovish": 1.5, "rate cut": 1.3, "cuts rates": 1.5,
    "easing": 1.0, "weak jobs": 1.5, "sluggish growth": 1.5, "downgrade": 1.0,
    "underperform": 1.0, "bearish": 1.5, "contraction": 1.0, "recession": 2.0,
    "record low": 1.2, "below expectations": 1.8, "decelerat": 1.0,
    "layoffs": 1.3, "unemployment rises": 1.5,
}

# Negation handling: a small set of negation words that flip the polarity of
# the NEXT matched term within a short window. Crude but transparent —
# avoids the much harder problem of full NLP negation scope detection while
# still catching the most common "not as strong as expected" pattern.
NEGATION_WORDS = {"not", "no", "without", "fails to", "failed to"}


@dataclass
class HeadlineScore:
    headline: str
    bullish_score: float
    bearish_score: float
    matched_terms: list = field(default_factory=list)


@dataclass
class CurrencySentiment:
    currency: str
    timestamp: datetime
    bullish_score: float
    bearish_score: float
    net_sentiment: float  # bullish - bearish
    headline_count: int
    headlines_considered: list  # titles only, not full article text


def _check_negation_nearby(text: str, term_start_idx: int, window_chars: int = 20) -> bool:
    """
    Looks for a negation word in the few words immediately preceding the
    matched term. Uses WORD-BOUNDARY matching, not substring matching —
    naive substring search on "no" would false-positive on words like
    "non-farm" (which contains "no"), silently flipping NFP headlines
    ("beats expectations") to bearish. Word boundaries (\\b) prevent that.
    """
    preceding = text[max(0, term_start_idx - window_chars):term_start_idx].lower()
    for neg in NEGATION_WORDS:
        pattern = r"\b" + re.escape(neg) + r"\b"
        if re.search(pattern, preceding):
            return True
    return False


def score_headline(headline: str) -> HeadlineScore:
    """
    Scans the headline (case-insensitive) for lexicon matches. A negation
    word shortly before a matched term flips its contribution to the
    opposite polarity, scaled down (0.5x) since flipped-negation phrasing is
    usually a weaker signal than a direct statement.
    """
    text_lower = headline.lower()
    bullish_total = 0.0
    bearish_total = 0.0
    matched = []

    for term, weight in BULLISH_TERMS.items():
        for match in re.finditer(re.escape(term), text_lower):
            negated = _check_negation_nearby(text_lower, match.start())
            if negated:
                bearish_total += weight * 0.5
                matched.append(f"NOT {term} (flipped bearish)")
            else:
                bullish_total += weight
                matched.append(term)

    for term, weight in BEARISH_TERMS.items():
        for match in re.finditer(re.escape(term), text_lower):
            negated = _check_negation_nearby(text_lower, match.start())
            if negated:
                bullish_total += weight * 0.5
                matched.append(f"NOT {term} (flipped bullish)")
            else:
                bearish_total += weight
                matched.append(term)

    return HeadlineScore(
        headline=headline, bullish_score=round(bullish_total, 2),
        bearish_score=round(bearish_total, 2), matched_terms=matched,
    )


def aggregate_currency_sentiment(
    currency: str, headlines: list, timestamp: Optional[datetime] = None,
) -> CurrencySentiment:
    """
    headlines: list of headline strings already filtered to be relevant to
    `currency` (filtering by currency relevance is the caller's job — e.g.
    matching currency code or country name in the headline/source tag).
    """
    timestamp = timestamp or datetime.now(timezone.utc)

    if not headlines:
        return CurrencySentiment(
            currency=currency, timestamp=timestamp, bullish_score=0.0,
            bearish_score=0.0, net_sentiment=0.0, headline_count=0, headlines_considered=[],
        )

    scores = [score_headline(h) for h in headlines]
    total_bullish = sum(s.bullish_score for s in scores)
    total_bearish = sum(s.bearish_score for s in scores)

    # normalize by headline count so currencies with more news coverage
    # don't automatically score as "more sentiment" purely from volume
    n = len(headlines)
    avg_bullish = total_bullish / n
    avg_bearish = total_bearish / n

    return CurrencySentiment(
        currency=currency,
        timestamp=timestamp,
        bullish_score=round(avg_bullish, 3),
        bearish_score=round(avg_bearish, 3),
        net_sentiment=round(avg_bullish - avg_bearish, 3),
        headline_count=n,
        headlines_considered=headlines,
    )


def classify_headline_currency_relevance(headline: str, currency_keywords: dict) -> list:
    """
    Given a headline and a mapping like
    {"USD": ["federal reserve", "fed ", "u.s. ", "united states", "dollar"],
     "EUR": ["ecb", "eurozone", "euro area", "european central bank"], ...},
    returns the list of currencies this headline is relevant to. A headline
    can be relevant to multiple currencies (e.g. a USD/JPY rate decision).
    """
    text_lower = headline.lower()
    relevant = []
    for currency, keywords in currency_keywords.items():
        if any(kw in text_lower for kw in keywords):
            relevant.append(currency)
    return relevant


DEFAULT_CURRENCY_KEYWORDS = {
    "USD": ["federal reserve", "fed ", "fomc", "u.s.", "united states", "dollar", "non-farm", "nfp"],
    "EUR": ["ecb", "eurozone", "euro area", "european central bank", "euro "],
    "GBP": ["boe", "bank of england", "uk ", "britain", "sterling", "pound"],
    "JPY": ["boj", "bank of japan", "japan", "yen"],
    "AUD": ["rba", "reserve bank of australia", "australia", "aussie"],
    "CAD": ["boc", "bank of canada", "canada", "loonie"],
    "CHF": ["snb", "swiss national bank", "switzerland", "franc"],
    "NZD": ["rbnz", "reserve bank of new zealand", "new zealand", "kiwi"],
}
