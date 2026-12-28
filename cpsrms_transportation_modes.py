"""
Extract transportation modes mentioned in CPSRMS incident narratives.

Counts distinct traveler/vehicle types involved in the incident event.
The victim's primary mode is identified first (bike, moped, scooter, etc.);
generic words like "bike lane" or "rear of the bike" do not add a second
bike when the victim was on a moped. Post-incident transport is not counted.
"""

from __future__ import annotations

import re

_EXCLUDE = re.compile(
    r"\b(?:"
    r"ambulance|helicopter|helicopters|airlift(?:ed)?|medevac|"
    r"hospital(?:ized|ization)?|ems\b|paramedic|life\s+flight"
    r")\b",
    re.IGNORECASE,
)

_HYPOTHETICAL_VEHICLE = re.compile(
    r"\b(?:would|could|almost)\s+have\s+been\s+hit\s+by\s+(?:a\s+)?(?:car|vehicle|bus|truck|suv|van)\b",
    re.IGNORECASE,
)

_MOTOR_VEHICLE = re.compile(
    r"\b(?:"
    r"cars\b|car\b(?!go|ry|bon|riage|pet|pool|sick|seat|door|wheel|fer|rier|bine|load)|"
    r"suv|suvs|truck|trucks|van|vans|bus|buses|pickup|pickups|"
    r"minivan|minivans|sedan|sedans|motorist|motorists|taxi|taxicab|cab|"
    r"automobile|automobiles|auto\b(?!matic)|motor\s+vehicle|motor\s+vehicles"
    r")\b",
    re.IGNORECASE,
)

_VEHICLE_GENERIC = re.compile(
    r"(?:"
    r"(?:struck|hit|collid(?:e|ed|ing)|crash(?:ed|ing)?|versus|vs\.?|into|by|with)\s+(?:a\s+)?vehicles?|"
    r"vehicles?\s+(?:struck|hit|collid(?:e|ed|ing)|crash(?:ed|ing)?)"
    r")",
    re.IGNORECASE,
)

_PEDESTRIAN_COLLISION = re.compile(
    r"\b(?:"
    r"(?:struck|hit|collid(?:e|ed|ing)|crash(?:ed|ing)?(?:\s+into)?)\s+(?:a\s+)?pedestrians?|"
    r"pedestrians?\s+(?:struck|hit|collid(?:e|ed|ing))"
    r")\b",
    re.IGNORECASE,
)

_ATV = re.compile(
    r"\b(?:atv|atvs|all[\s-]terrain\s+vehicle|all[\s-]terrain\s+vehicles)\b",
    re.IGNORECASE,
)

_MOTORCYCLE = re.compile(
    r"\b(?:motorcycle|motorcycles|motorbike|motorbikes)\b",
    re.IGNORECASE,
)

_MOPED = re.compile(
    r"\bmoped|mopeds\b",
    re.IGNORECASE,
)

_TRAIN = re.compile(
    r"\b(?:train|trains|light\s+rail|commuter\s+rail)\b",
    re.IGNORECASE,
)

_SCOOTER = re.compile(
    r"\b(?:electric\s+scooter|electric\s+scooters|motorized\s+scooter|motorized\s+scooters|"
    r"rental\s+scooter|rental\s+scooters)\b",
    re.IGNORECASE,
)

_NO_OTHER_VEHICLE = re.compile(
    r"\b(?:"
    r"fixed\s+object|hard\s+surface|versus\s+ground|vs\.?\s+ground|"
    r"ejected\s+to\s+ground|struck\s+(?:a\s+)?(?:curb|pole|tree|guardrail|barrier|wall|fence)"
    r")\b",
    re.IGNORECASE,
)

# Victim was clearly operating a moped (not just "bike lane" or "rear of the bike").
_VICTIM_MOPED = re.compile(
    r"\b(?:"
    r"(?:driving|riding|operating|on|traveling\s+(?:on|in)?)\s+(?:a\s+)?mopeds?|"
    r"mopeds?\s+(?:driver|rider|operator)|"
    r"(?:person|man|woman|victim|decedent|rider|\d+\s*yom)\s+(?:on|driving)\s+(?:a\s+)?mopeds?|"
    r"moped\s+rider"
    r")\b",
    re.IGNORECASE,
)

_VICTIM_BIKE = re.compile(
    r"\b(?:"
    r"(?:driving|riding|operating|on)\s+(?:a\s+|an\s+|his\s+|her\s+|the\s+)?(?:"
    r"e[\s-]?bikes?|electric\s+(?:bicycles?|bikes?)|motorized\s+bicycles?|motorized\s+bikes?|"
    r"bicycles?|\bbikes?\b"
    r")|"
    r"(?:driver|operator|rider)\s+of\s+(?:an?\s+)?(?:"
    r"e[\s-]?bikes?|electric\s+(?:bicycles?|bikes?)|motorized\s+bicycles?|bicycles?"
    r")|"
    r"bicyclists?|cyclists?"
    r")\b",
    re.IGNORECASE,
)

_VICTIM_SCOOTER = re.compile(
    r"\b(?:"
    r"(?:driving|riding|operating|on)\s+(?:a\s+)?(?:electric\s+scooter|motorized\s+scooter)|"
    r"(?:electric\s+scooter|motorized\s+scooter)\s+(?:rider|driver)"
    r")\b",
    re.IGNORECASE,
)

_VICTIM_MOTORCYCLE = re.compile(
    r"\b(?:"
    r"(?:driving|riding|operating|on)\s+(?:a\s+)?(?:motorcycles?|motorbikes?)"
    r")\b",
    re.IGNORECASE,
)


def _scrub_bike_compounds(text: str) -> str:
    """Avoid motor-vehicle false positives from 'motorized bicycle' etc."""
    text = re.sub(
        r"\bmotor(?:ized)?\s+(?:bicycles?|bikes?)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\belectric\s+(?:bicycles?|bikes?)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _scrub_bike_infrastructure(text: str) -> str:
    """Remove bike-lane / generic 'the bike' references that aren't a second mode."""
    text = re.sub(
        r"\bmoped[\s-]like\s+bikes?\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:bike|bicycle)\s+lanes?\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\brear\s+of\s+the\s+bike\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _detect_victim_mode(text: str) -> str | None:
    """Primary mode operated by the victim (at most one)."""
    if _VICTIM_BIKE.search(text):
        return "bike"
    if _VICTIM_MOPED.search(text):
        return "moped"
    if _VICTIM_SCOOTER.search(text):
        return "scooter"
    if _VICTIM_MOTORCYCLE.search(text):
        return "motorcycle"
    if re.search(
        r"\b(?:e[\s-]?bikes?|electric\s+(?:bicycles?|bikes?)|bicycles?|\bbikes?\b)\b",
        text,
        re.IGNORECASE,
    ):
        return "bike"
    return None


def _has_other_motor_vehicle(text: str) -> bool:
    if not (_MOTOR_VEHICLE.search(text) or _VEHICLE_GENERIC.search(text)):
        return False
    if _NO_OTHER_VEHICLE.search(text) and not re.search(
        r"\b(?:struck|hit|collid(?:e|ed|ing)|crash(?:ed|ing)?)\s+(?:by\s+)?(?:a\s+)?(?:car|bus|truck|suv|van|vehicle|taxi|cab)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    return True


def extract_transportation_modes(narrative: str | None) -> list[str]:
    text = str(narrative or "").strip()
    if not text:
        return ["bike"]

    scrubbed = _scrub_bike_compounds(_EXCLUDE.sub(" ", text))
    scrubbed = _HYPOTHETICAL_VEHICLE.sub(" ", scrubbed)

    victim = _detect_victim_mode(scrubbed) or "bike"
    modes: set[str] = {victim}

    # When victim mode is known, scrub infrastructure/generic bike before other-mode scan.
    other_text = _scrub_bike_infrastructure(scrubbed)
    if victim == "moped":
        other_text = _MOPED.sub(" ", other_text)
        other_text = re.sub(r"\b(?:the\s+)?bike\b", " ", other_text, flags=re.IGNORECASE)
    elif victim == "bike":
        # Same vehicle may be called e-bike and electric scooter in one narrative.
        other_text = _SCOOTER.sub(" ", other_text)

    if _has_other_motor_vehicle(other_text):
        modes.add("motor_vehicle")
    if _PEDESTRIAN_COLLISION.search(other_text):
        modes.add("pedestrian")
    if _ATV.search(other_text):
        modes.add("atv")

    # Secondary modes only when clearly a separate vehicle (not the victim).
    if victim != "motorcycle" and _MOTORCYCLE.search(other_text):
        modes.add("motorcycle")
    if victim != "moped" and _MOPED.search(other_text):
        if victim != "bike" or re.search(
            r"\b(?:moped|bike|bicycle).{0,30}(?:and|versus|vs\.?).{0,30}(?:moped|bike|bicycle)|"
            r"(?:two|both|another|second)\s+(?:mopeds?|bikes?|bicycles?)",
            scrubbed,
            re.IGNORECASE,
        ):
            modes.add("moped")
    if victim != "scooter" and _SCOOTER.search(other_text):
        modes.add("scooter")
    if _TRAIN.search(other_text):
        modes.add("train")

    return sorted(modes)


def count_transportation_modes(narrative: str | None) -> int:
    return len(extract_transportation_modes(narrative))
