"""
Classify CPSRMS incident narratives into contributing-factor flags.

Each narrative is evaluated independently. Flags are not mutually exclusive.
"""

from __future__ import annotations

import re

_COMPONENT = (
    r"pedal|peddle|petal|petals|brake|wheel|tire|tires|frame|fork|handlebar|stem|"
    r"motor|chain|seat|fender|bolt|battery|batteries|charger|throttle|gear|gears|"
    r"fold|lithium|deflector|deflectors|wire|wires|cable|disk brake|rotor|spoke|spokes"
)
_FAILURE = (
    r"broke|broken|snap(?:ped)?|collapse(?:d)?|crack(?:ed|s|ing)?|detach(?:ed)?|"
    r"loosen(?:ed)?|separat(?:ed|ion)?|came off|fell off|falling off|sheared|"
    r"strip(?:ped)?|bust(?:ed)?|fail(?:ed|ure|s|ing)?|malfunction(?:ed|ing)?|"
    r"defect(?:ive)?|did not work|didn't work|stopped working|quit working|"
    r"not work(?:ing)?|blow(?:out|n)|lock(?:ed)? up|seized|split(?:ting)?|"
    r"unattached|unsafe|hazard|kinked|surging|surge|intermittent surging|"
    r"uncommanded acceleration|took off|rear(?:ed)? up|flared up|overheat(?:ed|ing)?"
)
_FIRE = (
    r"fire|flames?|smoke|smoking|smolder(?:ing)?|spark(?:ed|s|ing)?|"
    r"burn(?:t|ing)?|combust(?:ion|ed|ing)?|explod(?:e|ed|ing)?|"
    r"overheat(?:ed|ing)?|flared up"
)
_BIKE_CTX = (
    r"riding|rode|rider|operator|traveling|bicyclist|cyclist|e-?bike|electric bike|"
    r"bicycle|\bbike\b|motorized bike|motorized bicycle|pedestrian"
)
_VEHICLE = (
    r"car|vehicle|truck|suv|van|bus|auto|motor vehicle|traffic|motorist|pickup|"
    r"sedan|driver"
)


def _search(text: str, pattern: str) -> bool:
    return bool(re.search(pattern, text, re.IGNORECASE | re.DOTALL))


def _text_for_fire_detection(text: str) -> str:
    """Drop negated fire/smoke statements (e.g. 'no fire or smoke')."""
    return re.sub(
        r"\b(?:no|without|not)\s+(?:fire|smoke|smoking|flames?)\b(?:\s+or\s+(?:fire|smoke|smoking|flames?))?",
        " ",
        text,
        flags=re.IGNORECASE,
    )


def _text_for_terrain_detection(text: str) -> str:
    """Drop bike model descriptors and product-category text that are not riding terrain."""
    text = re.sub(r"\b(?:electric\s+)?mountain\s+bikes?\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\btrail\s+bikes?\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(?:excl\.?|excluding)\s*mountain\s+or\s+all-?terrain\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _text_for_component_failure(text: str) -> str:
    """Avoid treating rider falls and motor-vehicle wording as part failures."""
    out = text
    out = re.sub(
        r"\b(?:fell|fall|fallen|falling)\s+off\s+(?:the\s+)?(?:motor(?:ized)?\s+)?(?:bike|bicycle|e-?bike|electric\s+bike)\b",
        " ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"\bmotor(?:ized)?\s+(?:bike|bicycle|pedal\s+bike)\b", " bike ", out, flags=re.IGNORECASE)
    out = re.sub(r"\bmotor\s+vehicle\b", " vehicle ", out, flags=re.IGNORECASE)
    return out


_PATH_TRAIL_SURFACE_ISSUE = (
    r"dirty|mud|muddy|wet|slippery|rough|uneven|hazardous|debris|gravel|sand|"
    r"out of service|closed|deteriorat|overgrown|unsafe|poor condition|not maintained|"
    r"obstruct|flooded|icy|snowy|eroded|washed out|damaged"
)


def _path_trail_hazard(text: str) -> bool:
    terrain_text = _text_for_terrain_detection(text)
    if _search(
        terrain_text,
        rf"\b(?:trail|path|track)\b.{{0,50}}\b(?:{_PATH_TRAIL_SURFACE_ISSUE})\b",
    ):
        return True
    if _search(
        terrain_text,
        rf"\b(?:{_PATH_TRAIL_SURFACE_ISSUE})\b.{{0,50}}\b(?:trail|path|track)\b",
    ):
        return True
    return False


def _steep_terrain_hazard(text: str) -> bool:
    terrain_text = _text_for_terrain_detection(text)
    return _search(
        terrain_text,
        r"\b(?:steep|downhill|uphill)\b.{0,40}\b(?:hill|grade|slope|descent)\b|"
        r"\b(?:hill|grade|slope|descent)\b.{0,40}\b(?:steep|downhill|uphill)\b",
    )


def _equipment_reasons(text: str) -> list[str]:
    reasons: list[str] = []

    if _search(text, r"\b(?:defect(?:ive)?|malfunction(?:ed|ing)?|recall)\b"):
        reasons.append("defect_or_malfunction")

    if _search(_text_for_fire_detection(text), rf"\b(?:{_FIRE})\b") and _search(
        text, r"\b(?:battery|batteries|lithium|charg(?:e|ing|er)|e-?bike|electric bike|bicycle|\bbike\b)\b"
    ):
        reasons.append("fire_battery_charger")

    if _search(text, r"\bcharg(?:e|ing|er)\b") and _search(
        _text_for_fire_detection(text), rf"\b(?:{_FIRE}|temperature|°f|degrees)\b"
    ):
        reasons.append("charging_hazard")

    if _search(
        text,
        r"\b(?:white powder|ash[\s-]like|corrosi(?:on|ve)?|leak(?:age|ing|ed)?)\b.{0,50}\b(?:battery|batteries|terminal|seam)\b|"
        r"\b(?:battery|batteries|terminal|seam)\b.{0,50}\b(?:white powder|ash[\s-]like|corrosi(?:on|ve)?|leak(?:age|ing|ed)?)\b",
    ):
        reasons.append("battery_corrosion_or_leak")

    if _search(text, r"\bissue with the gears?\b|\bgears?\b.{0,30}\b(?:issue|problem|not work|failed)\b"):
        reasons.append("gears_or_speed_failure")

    if _search(text, r"\b(?:tire|tires|tube|tubes|wheel)\b.{0,40}\b(?:ruptur(?:ed|e)|burst|blowout|deflat(?:ed|e)|entangled)\b"):
        reasons.append("tire_tube_failure")

    if _search(text, r"\b(?:ruptur(?:ed|e)|burst|blowout|deflat(?:ed|e)|entangled)\b.{0,40}\b(?:tire|tires|tube|tubes|wheel)\b"):
        reasons.append("tire_tube_failure")

    if _search(text, r"\bquality issue\b.{0,40}\b(?:tire|tires|tube|tubes)\b"):
        reasons.append("product_quality_issue")

    if _search(text, r"\b(?:uncommanded acceleration|took off|surging|surge)\b"):
        reasons.append("motor_throttle_surge")

    if _search(text, r"\b(?:gears?|speed)\b.{0,40}\b(?:did not work|didn't work|none of|not work|failed|worked)\b"):
        reasons.append("gears_or_speed_failure")

    if _search(text, r"\bnone of the gears worked\b|\bgears? did not work\b"):
        reasons.append("gears_failed")

    if _search(text, r"\b(?:set the speed|throttle|cruise control)\b.{0,60}\b(?:took off|full speed|accelerat)\b"):
        reasons.append("speed_control_failure")

    if _search(text, r"\b(?:brakes?|braking)\b.{0,40}\b(?:fail|not engage|not stop|would not|didn't|did not)\b"):
        reasons.append("brake_failure")

    if _search(text, r"\bincident comments?:\s*brakes?\s+fail"):
        reasons.append("structured_brake_failure")

    if _search(text, r"\bthrown\b.{0,30}\b(?:off|sideways)\b.{0,20}\b(?:bike|bicycle)\b"):
        reasons.append("thrown_from_bike")

    if _search(text, r"\b(?:wheel|front wheel|rear wheel)\b.{0,30}\b(?:lock(?:ed)?|seized|released)\b"):
        reasons.append("wheel_lock_or_release")

    if _search(text, r"\bwheel seized\b|\bseized up\b"):
        reasons.append("wheel_seized")

    component_text = _text_for_component_failure(text)
    if _search(component_text, rf"\b(?:{_COMPONENT})\b") and _search(component_text, rf"\b(?:{_FAILURE})\b"):
        reasons.append("component_failure")

    if _search(component_text, rf"\b(?:{_FAILURE})\b.{{0,80}}\b(?:{_COMPONENT})\b"):
        reasons.append("failure_near_component")

    if _search(component_text, rf"\b(?:{_COMPONENT})\b.{{0,80}}\b(?:{_FAILURE})\b"):
        reasons.append("component_near_failure")

    if _search(text, r"\b(?:crack(?:s|ed)?|split(?:ting)?)\b.{0,35}\b(?:tire|tires|sidewalls?|frame|fork)\b"):
        reasons.append("structural_crack")

    if _search(text, r"\b(?:tire|tires|sidewalls?)\b.{0,35}\b(?:crack(?:s|ed)?|split(?:ting)?|failing)\b"):
        reasons.append("tire_damage")

    if _search(text, r"\b(?:grinding|vibration|shaking|wobble|wobbling)\b"):
        reasons.append("mechanical_noise_vibration")

    if _search(text, r"\bsuddenly\b.{0,50}\b(?:engaged|propel|accelerat|took off|torque|reared)\b"):
        reasons.append("sudden_motor_engagement")

    if _search(text, r"\bnot (?:attached|installed|properly installed)\b"):
        reasons.append("missing_part")

    if _search(text, r"\bpedal|peddle|petal|pedel\b") and _search(
        text, r"\b(?:strip(?:ped)?|bust(?:ed)?|broken|off|unattached|loose|sheared|bare)\b"
    ):
        reasons.append("pedal_problem")

    if _search(text, r"\b(?:jiggling|wiggle).{0,30}\b(?:wire|cable)\b"):
        reasons.append("wiring_issue")

    if _search(text, r"\bwhen engaged\b.{0,80}\b(?:full speed|accelerat)\b"):
        reasons.append("cruise_control_failure")

    if _search(text, r"\b(?:prone to|safety review|safety issue|likely going to kill)\b"):
        reasons.append("product_safety_concern")

    if _search(text, r"\b(?:back |rear )?tire\b") and _search(text, r"\b(?:short distance|passenger load|300 lbs)\b"):
        reasons.append("tire_under_load_failure")

    if _search(text, r"\b(?:throttle\b.{0,40}\b(?:grabbed|cut|finger)|grabbed the throttle)\b"):
        reasons.append("throttle_injury")

    if _search(text, r"\blo(?:se|st) power\b|\bloses power\b|\blooses power\b"):
        reasons.append("power_loss")

    if _search(text, r"\b(?:screw|rod|fender)\b.{0,40}\b(?:came loose|loose|through the spokes)\b"):
        reasons.append("hardware_loosening")

    if _search(text, r"\b(?:missing|without)\b.{0,35}\b(?:deflectors?|peg|pegs|brake)\b"):
        reasons.append("missing_safety_equipment")

    if _search(text, r"\bthread(?:ing)?\b.{0,20}\b(?:pedal|peddle|petal|paddle)\b"):
        reasons.append("pedal_thread_issue")

    if _search(text, r"\b(?:pedal|peddle|petal|paddle|pedel)\b.{0,25}\b(?:thread|stay on|won't stay|dont stay|off)\b"):
        reasons.append("pedal_attachment_issue")

    if _search(text, r"\bbrake\b.{0,40}\b(?:right handle|wrong|flipped|flip)\b"):
        reasons.append("brake_design_issue")

    if _search(text, r"\bcruise control\b.{0,60}\b(?:full speed|accelerat)\b"):
        reasons.append("cruise_control_failure")

    if _search(text, r"\b(?:back |rear )?tire\b.{0,50}\b(?:short distance|failed|flat|blow|went)\b"):
        reasons.append("tire_under_load_failure")

    if _search(text, r"\blooses? power\b|\blost power\b"):
        reasons.append("power_loss")

    if _search(text, r"\bincident (?:comments?|note):\s*brakes?\s+fail"):
        reasons.append("structured_brake_failure")

    if _search(text, r"\bwheels?\b.{0,40}\b(?:not going smooth|stopped? immediately|seized)\b"):
        reasons.append("wheel_malfunction")

    return reasons


def _human_reasons(text: str) -> list[str]:
    reasons: list[str] = []

    if _search(
        text,
        rf"\b(?:struck by|stuck by|hit by|struck|hit)\b.{{0,40}}\b(?:{_VEHICLE}|electric bike|e-?bike|motorized bike|bicycle)\b",
    ):
        reasons.append("struck_by_vehicle_or_bike")

    if _search(
        text,
        rf"\b(?:{_VEHICLE}|electric bike|e-?bike|motorized bike|bicycle)\b.{{0,40}}\b(?:struck|hit|collid|rear-ended|clip)\b",
    ):
        reasons.append("vehicle_or_bike_struck_someone")

    if _search(text, r"\b(?:crashed into|ran into|collided with|collision with|slammed into|clip(?:ped)? by)\b"):
        reasons.append("collision_with_object_or_vehicle")

    if _search(text, r"\b(?:passed|passing)\b.{0,40}\b(?:vehicle|car|truck)\b.{0,60}\b(?:slammed|struck|hit|collid)\b"):
        reasons.append("passing_vehicle_collision")

    if _search(
        text,
        r"\b(?:fixed object collision|collision with fixed object|"
        r"(?:(?:motorized |electric )?bicycl(?:e|ist)|motorized bike|e-?bike)[\s-]+fixed object collision)\b",
    ):
        reasons.append("fixed_object_collision")

    if _search(text, r"\b(?:rear-ended|bike vs\.?\s*(?:vehicle|car)|vehicle accident)\b"):
        reasons.append("vehicle_collision")

    if _search(text, r"\b(?:lost control|wrong side|veered|swerv(?:ed|ing)?|eject(?:ed)?|over the handlebars)\b"):
        reasons.append("rider_lost_control")

    if _search(text, r"\b(?:unhelmet(?:ed)?|non-helmeted|no helmet|not wearing\b.{0,15}\bhelmet)\b"):
        reasons.append("helmet_not_used")

    if _search(text, r"\b(?:alcohol|etoh|intox|drunk|drinking)\b"):
        reasons.append("intoxication")

    if _search(text, r"\b(?:distract(?:ed|ion)?|texting|cell phone)\b"):
        reasons.append("distraction")

    if _search(text, r"\b(?:struck|hit)\b.{0,20}\bcurb\b|\bcurb\b.{0,20}\b(?:struck|hit)\b"):
        reasons.append("curb_strike")

    if _search(text, r"\bleft the roadway\b|\bseparated from the bicycle\b"):
        reasons.append("left_roadway")

    if _search(text, r"\bstruck\b.{0,25}\b(?:fence|barrier|wall|window|post|pole|tree|column|pickup|car|truck|suv|van|vehicle)\b"):
        reasons.append("struck_fixed_object_or_vehicle")

    if _search(text, r"\b(?:crashed|crash)\b.{0,30}\b(?:wall|window|car|truck|vehicle|pickup)\b"):
        reasons.append("crash_into_object")

    if _search(
        text,
        rf"\b(?:{_BIKE_CTX})\b.{{0,60}}\b(?:collision|collid(?:ed|ing)?|crash|accident)\b",
    ):
        reasons.append("riding_collision")

    if _search(
        text,
        rf"\b(?:collision|collid(?:ed|ing)?|crash|accident)\b.{{0,60}}\b(?:{_BIKE_CTX})\b",
    ):
        reasons.append("collision_while_biking")

    if _search(text, r"\b(?:collision|collid(?:ed|ing)?|crash)\b") and not _search(
        text, r"\bcharg(?:e|ing|er)\b.{0,80}\b(?:no property|no injury|not injured)\b"
    ):
        if not (_search(text, r"\bcharg(?:e|ing|er)\b") and not _search(text, rf"\b(?:{_BIKE_CTX})\b")):
            reasons.append("general_collision")

    if _search(text, r"\bstruck\b.{0,30}\b(?:bicyclist|cyclist|yof|yom)\b"):
        reasons.append("vehicle_struck_cyclist")

    if _search(text, r"\bclip(?:ped)?\b.{0,20}\b(?:vehicle|car)\b"):
        reasons.append("clipped_vehicle")

    if _search(text, r"\b(?:crashed|crash)\b.{0,30}\b(?:pedestrian|car|vehicle|suv|rear of)\b"):
        reasons.append("crash_with_person_or_vehicle")

    if _search(text, r"\brode into the path of\b"):
        reasons.append("rode_into_traffic")

    if _search(text, r"\b(?:crashing|crashed)\b.{0,25}\binto\b.{0,25}\b(?:car|vehicle|suv|pickup|truck)\b"):
        reasons.append("crashed_into_vehicle")

    if _search(text, r"\baccused of hitting\b.{0,30}\b(?:bicyclist|motorized bicyclist)\b"):
        reasons.append("driver_hit_cyclist")

    if _search(
        text,
        rf"\b(?:injur(?:ed|y|ies)|hurt|hospitalized|bleeding|fracture|road rash|stitches)\b.{{0,80}}\b(?:riding|rode|while riding|using the item|testing)\b",
    ):
        reasons.append("injury_while_riding")

    if _search(
        text,
        rf"\b(?:riding|rode|while riding|testing)\b.{{0,80}}\b(?:injur(?:ed|y|ies)|hurt|hospitalized|bleeding|fracture|road rash|stitches|breaking his back)\b",
    ):
        reasons.append("riding_with_injury")

    if _search(text, r"\b(?:fell|fall|fallen|thrown)\b") and _search(text, rf"\b(?:{_BIKE_CTX})\b"):
        if not _equipment_reasons(text):
            reasons.append("fall_while_biking")

    if _search(text, r"\b(?:assaulted|attacked)\b"):
        reasons.append("assault")

    if _search(text, r"\b(?:stitches|injur|hurt|hospitalized|fracture)\b") and _search(
        text, r"\b(?:from it|from the bike|from this|from the e-?bike)\b"
    ):
        reasons.append("vague_prior_injury")

    if _search(text, r"\bfeeling dizzy\b|\bdizzy\b"):
        reasons.append("rider_medical")

    return reasons


def _environment_reasons(text: str) -> list[str]:
    reasons: list[str] = []
    text = re.sub(
        r"Incident Location:\s*[^.]+\.",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    # ICD / death-certificate crash taxonomy — mechanism, not environmental cause.
    text = re.sub(
        r"(?:motorized |electric )?bicycl(?:e|ist|e)[\s-]+fixed object collision|"
        r"fixed object collision|collision with fixed object(?:\s*\([^)]+\))?|"
        r"\bcod:\s*[^.]+\.",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    if _search(
        text,
        r"\b(?:pothole|debris|gravel|sand|mud|oil|slick|wet|rain|rainy|storm|fog|foggy|wind|windy|"
        r"ice|icy|snow|snowy|slippery|slipped)\b",
    ):
        reasons.append("weather_or_surface")

    if _search(
        text,
        r"\b(?:dark|darkness|poor visibility|low visibility|dusk|dawn)\b",
    ):
        reasons.append("visibility")
    elif _search(text, r"\b(?:night|nighttime|at night|middle of the night)\b") and _search(
        text,
        r"\b(?:dark|visibility|could(?:n't| not) see|hard to see|unable to see|unlit)\b|"
        r"\b(?:road|street|path|intersection)\b.{0,25}\b(?:dark|unlit|no light)\b",
    ):
        reasons.append("visibility")

    # Avoid equipment false positives (e.g. "hole in the brake line", "cracks in tire sidewalls").
    if _search(
        text,
        r"\b(?:uneven|rough|dip|hazardous|speed bump|pothole)\b|"
        r"\bhole in (?:the )?(?:road|street|pavement|ground|surface|asphalt)\b|"
        r"\b(?:cracked?|cracks)\b.{0,30}\b(?:road|pavement|street|sidewalk|surface|asphalt)\b|"
        r"\b(?:road|pavement|street|sidewalk|surface|asphalt)\b.{0,30}\b(?:cracked?|cracks)\b",
    ):
        reasons.append("road_hazard")

    if _search(
        text,
        r"\b(?:road|street|pavement|roadway|surface|path)\b.{0,25}\b(?:uneven|rough|cracked|bump|dip|hole|condition|dark)\b",
    ):
        reasons.append("poor_road_condition")

    if _path_trail_hazard(text):
        reasons.append("path_trail_hazard")

    if _steep_terrain_hazard(text):
        reasons.append("steep_terrain")

    if _search(text, r"\bhit a (?:speed )?bump\b|\bwent airborne\b"):
        reasons.append("speed_bump_or_airborne")

    return reasons


MOPED_ONLY_PATTERN = re.compile(r"\bmopeds?\b", re.IGNORECASE)
SCOOTER_VEHICLE_PATTERN = re.compile(
    r"\b(?:motorized scooters?|motor\s+scooter|revel|"
    r"lime\s+scooter|bird\s+scooter|spin\s+scooter|moped\s+scooter)\b",
    re.IGNORECASE,
)
SCOOTER_PATTERN = re.compile(r"\bscooters?\b", re.IGNORECASE)
# CPSC death narratives often use "motorized bicycle" for e-bikes, not mopeds.
MOTORIZED_BICYCLE_EBIKE_PATTERN = re.compile(
    r"\b(?:motorized bicycl(?:e|ist)|motorized bikes?|motor bicycl(?:e|ist)|motor bikes?|"
    r"electric or motorized bicycl(?:e|ist))\b",
    re.IGNORECASE,
)
EBIKE_PATTERN = re.compile(
    r"\be[\s-]?bikes?\b|\be[\s-]?bicycles?\b|\belectric bikes?\b|\belectric bicycles?\b|"
    r"\belectronic bikes?\b|\belectronic bicycles?\b|\belectrical bikes?\b|\belectrical bicycles?\b|"
    r"\bebicycle\b|\belectric mountain bikes?\b",
    re.IGNORECASE,
)
EXTENDED_EBIKE_PATTERN = re.compile(
    r"\belectric.{0,50}?\bbikes?\b|\belectric.{0,50}?\bbicycles?\b|"
    r"\b(?:bikes?|bicycles?).{0,50}?\b(?:electric|\d+\s*volt)\b|"
    r"\bbattery[\s-]?(?:powered|assisted|operated)\s+(?:bikes?|bicycles?)\b|"
    r"\bpower[\s-]?(?:assisted|assist)[\s-]+(?:bikes?|bicycles?|two-wheeler)\b|"
    r"\bmotor[\s-]?(?:assisted|assist)[\s-]+(?:bikes?|bicycles?)\b|"
    r"\b(?:powered|power)[\s-]+assisted\s+bicycles?\b|"
    r"\bpedal[\s-]?assist(?:ed)?[\s-]?(?:electric\s+)?(?:bikes?|bicycles?|two-wheeler)\b|"
    r"\bbattery[\s-]?powered\s+bicycles?\b|"
    r"\b(?:bicycles?|bikes?)\s+with\s+(?:a\s+)?(?:mini\s+)?motors?\b|"
    r"\bmotor[\s-]?(?:driven|operated)\s+bicycles?\b|"
    r"\b(?:motorized|motorised)\s+bikes?\b|"
    r"\brad\s+power\s+bikes?\b",
    re.IGNORECASE,
)
NON_ELECTRIC_POWERED_BIKE_PATTERN = re.compile(
    r"\b(?:gas[\s-]?powered|gasoline[\s-]?powered|dirt)\s+(?:bikes?|bicycles?)\b",
    re.IGNORECASE,
)
BIKE_BATTERY_PATTERN = re.compile(
    r"\bbike\b.{0,120}\bbatter(?:y|ies)\b|\bbatter(?:y|ies)\b.{0,120}\bbike\b",
    re.IGNORECASE,
)
PRODUCT_CODE_3215_PATTERN = re.compile(r"\(3215\)|\b3215\b", re.IGNORECASE)
PRODUCT_POWER_ASSISTED_PATTERN = re.compile(
    r"Power-assisted Cycles|Mopeds or Power-assisted",
    re.IGNORECASE,
)
# Colloquial CPSC/NEISS term for product code 3215 — one vehicle, not moped + bicycle.
MOPED_BIKE_COMPOUND_PATTERN = re.compile(
    r"\bmoped[\s-]?(?:like\s+)?(?:bikes?|bicycles?)\b|"
    r"\b(?:motor\s+)?scooters?/moped\s+bike\b",
    re.IGNORECASE,
)
BICYCLE_PATTERN = re.compile(r"\b(?:bicycles?|bicyclists?|cyclists?)\b", re.IGNORECASE)
BIKE_WORD_PATTERN = re.compile(r"\bbikes?\b", re.IGNORECASE)
PRODUCT_EBIKE_PATTERN = re.compile(
    r"\be[\s-]?bikes?\b|\be[\s-]?bicycles?\b|\belectric bikes?\b|\belectric bicycles?\b|"
    r"\belectronic bikes?\b|\belectrical bikes?\b|\belectrical bicycles?\b|"
    r"\bmotorized bicycl(?:e|ist)\b|\bmotorized bikes?\b|\bmotor bicycl(?:e|ist)\b|\bmotor bikes?\b",
    re.IGNORECASE,
)
BOTH_VEHICLES_PATTERN = re.compile(
    r"(?:moped|scooter).{0,60}\b(?:and|&)\b.{0,60}\b(?:bicycl|bike)\b|"
    r"\b(?:bicycl|bike).{0,60}\b(?:and|&)\b.{0,60}\b(?:moped|scooter)\b",
    re.IGNORECASE,
)
VICTIM_ON_BICYCLE_PATTERN = re.compile(
    r"\b(?:his|her|their)\s+bike was\b|"
    r"\b(?:his|her|their)\s+bicycl(?:e|ist)\b|"
    r"\bon (?:a |his |her )?bicycl(?:e|ist)\b|"
    r"\bbike was rear-ended\b",
    re.IGNORECASE,
)
VICTIM_ON_MOPED_PATTERN = re.compile(
    r"\b(?:riding|driving|on) (?:a )?moped\b|"
    r"\bmoped rider\b|"
    r"\b\d+[\s-]?y(?:ear[- ]old )?(?:o[mf])?.{0,50}(?:riding|driving) (?:a )?moped\b",
    re.IGNORECASE,
)
PRODUCT_BICYCLE_PATTERN = re.compile(r"^\s*bicycles?\s*$", re.IGNORECASE)
PRODUCT_MOPED_PATTERN = re.compile(r"^\s*moped\s*$", re.IGNORECASE)
PRODUCT_MOPED_BIKE_PATTERN = re.compile(
    r"^\s*moped[\s-]?(?:like\s+)?(?:bike|bicycle)\s*$",
    re.IGNORECASE,
)


def _text_without_bike_lane(text: str) -> str:
    return re.sub(r"\bbike\s+lane\b", " ", text, flags=re.IGNORECASE)


def _has_ebike_signal(*, narrative: str = "", product: str = "", product_codes: str = "") -> bool:
    """True when narrative or product indicates an electric / power-assisted bicycle."""
    narr = narrative.strip()
    prod = product.strip()
    codes = product_codes.strip()
    combined = f"{narr} {prod}".strip() if prod else narr
    if not combined and not codes:
        return False
    if NON_ELECTRIC_POWERED_BIKE_PATTERN.search(combined) and not re.search(
        r"\belectric\b|\be[\s-]?bike\b|\bpower[\s-]?assist",
        combined,
        re.IGNORECASE,
    ):
        return False
    return bool(
        EBIKE_PATTERN.search(combined)
        or EXTENDED_EBIKE_PATTERN.search(combined)
        or PRODUCT_EBIKE_PATTERN.search(combined)
        or MOTORIZED_BICYCLE_EBIKE_PATTERN.search(combined)
        or MOPED_BIKE_COMPOUND_PATTERN.search(combined)
        or BIKE_BATTERY_PATTERN.search(combined)
        or PRODUCT_MOPED_BIKE_PATTERN.match(prod)
        or PRODUCT_CODE_3215_PATTERN.search(prod)
        or PRODUCT_CODE_3215_PATTERN.search(codes)
        or PRODUCT_POWER_ASSISTED_PATTERN.search(prod)
    )


def _text_for_moped_detection(text: str) -> str:
    """Drop text that mentions moped/scooter only as part of a bike compound label."""
    text = re.sub(
        r"Mopeds or Power-assisted Cycles\s*\(\d+\)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return MOPED_BIKE_COMPOUND_PATTERN.sub(" ", text)


def _narrative_vehicle_signals(narrative: str) -> tuple[bool, bool, bool]:
    """Return (moped_signal, scooter_signal, bicycle_signal) from narrative alone."""
    narr = _text_for_moped_detection(narrative)
    moped = bool(MOPED_ONLY_PATTERN.search(narr))
    scooter = bool(SCOOTER_VEHICLE_PATTERN.search(narr) or SCOOTER_PATTERN.search(narr))
    bike = bool(
        BICYCLE_PATTERN.search(narr)
        or BIKE_WORD_PATTERN.search(_text_without_bike_lane(narr))
    )
    return moped, scooter, bike


def _product_has_scooter(product: str) -> bool:
    return bool(re.search(r"\bscooters?\b", product, re.IGNORECASE))


def _has_scooter_signal(narrative: str, product: str) -> bool:
    _, scooter_in_narr, _ = _narrative_vehicle_signals(narrative)
    return scooter_in_narr or _product_has_scooter(product)


def _has_moped_only_signal(narrative: str, product: str) -> bool:
    moped_in_narr, scooter_in_narr, _ = _narrative_vehicle_signals(narrative)
    if scooter_in_narr:
        return False
    if moped_in_narr:
        return True
    return bool(PRODUCT_MOPED_PATTERN.match(product.strip()))


def _disambiguate_victim_vehicle(narrative: str, product: str) -> str | None:
    """When narrative mentions multiple vehicle types, classify the victim's vehicle."""
    narr = narrative.strip()
    prod = product.strip()
    if not narr and not prod:
        return None

    moped_in_narr, scooter_in_narr, bike_in_narr = _narrative_vehicle_signals(narr)
    multi_vehicle = bool(
        BOTH_VEHICLES_PATTERN.search(narr) or (moped_in_narr and bike_in_narr)
    )

    if multi_vehicle:
        if _has_ebike_signal(narrative=narr, product=prod):
            return "ebike"
        if VICTIM_ON_BICYCLE_PATTERN.search(narr):
            return "bike"
        if VICTIM_ON_MOPED_PATTERN.search(narr):
            return "ebike"
        if PRODUCT_BICYCLE_PATTERN.match(prod):
            return "bike"
        if PRODUCT_MOPED_PATTERN.match(prod):
            return "ebike"

    if PRODUCT_BICYCLE_PATTERN.match(prod) and not _has_scooter_signal(narr, prod):
        return "bike"

    return None


def classify_vehicle_type(
    text: str = "",
    *,
    narrative: str = "",
    product: str = "",
    product_codes: str = "",
) -> dict[str, int | str]:
    """Classify the victim's vehicle type from narrative + product description."""
    narr = (narrative or text).strip()
    prod = product.strip()
    combined = f"{narr} {prod}".strip() if prod else narr
    if not combined and not product_codes.strip():
        return {"vehicle_type_narr": "unclear", "is_moped_scooter": 0}

    # E-bike signals first; product category "Mopeds or Power-assisted Cycles (3215)"
    # and CPSC "motorized bicycle" labels are not moped/scooter on their own.
    if _has_ebike_signal(narrative=narr, product=prod, product_codes=product_codes):
        return {"vehicle_type_narr": "ebike", "is_moped_scooter": 0}

    victim_type = _disambiguate_victim_vehicle(narr, prod)
    if victim_type:
        return {
            "vehicle_type_narr": victim_type,
            "is_moped_scooter": int(victim_type == "moped_scooter"),
        }

    if _has_scooter_signal(narr, prod):
        return {"vehicle_type_narr": "moped_scooter", "is_moped_scooter": 1}

    if _has_moped_only_signal(narr, prod):
        return {"vehicle_type_narr": "ebike", "is_moped_scooter": 0}

    if BICYCLE_PATTERN.search(combined):
        return {"vehicle_type_narr": "bike", "is_moped_scooter": 0}

    if BIKE_WORD_PATTERN.search(_text_without_bike_lane(combined)):
        return {"vehicle_type_narr": "bike", "is_moped_scooter": 0}

    return {"vehicle_type_narr": "unclear", "is_moped_scooter": 0}


def classify_narrative(
    text: str,
    *,
    narrative: str = "",
    product: str = "",
    product_codes: str = "",
) -> dict[str, int | str]:
    narr = (narrative or text).strip()
    prod = product.strip()
    combined = f"{narr} {prod}".strip() if prod else narr
    if not combined and not product_codes.strip():
        return {
            "equipment_related": 0,
            "human_related": 0,
            "environment_related": 0,
            "vehicle_type_narr": "unclear",
            "is_moped_scooter": 0,
            "classification_notes": "empty",
        }

    equip_reasons = _equipment_reasons(combined)
    human_reasons = _human_reasons(combined)
    env_reasons = _environment_reasons(narr if narr else combined)
    vehicle = classify_vehicle_type(
        narrative=narr, product=prod, product_codes=product_codes
    )

    notes: list[str] = []
    if equip_reasons:
        notes.append("equipment:" + ",".join(equip_reasons))
    if human_reasons:
        notes.append("human:" + ",".join(human_reasons))
    if env_reasons:
        notes.append("environment:" + ",".join(env_reasons))

    return {
        "equipment_related": int(bool(equip_reasons)),
        "human_related": int(bool(human_reasons)),
        "environment_related": int(bool(env_reasons)),
        "vehicle_type_narr": vehicle["vehicle_type_narr"],
        "is_moped_scooter": int(vehicle["is_moped_scooter"]),
        "classification_notes": "; ".join(notes) if notes else "none",
    }


def is_equipment_related(text: str) -> bool:
    return bool(_equipment_reasons(text))


def is_human_related(text: str) -> bool:
    return bool(_human_reasons(text))


def is_environment_related(text: str) -> bool:
    return bool(_environment_reasons(text))


_INCIDENT_SIGNAL = re.compile(
    r"\b(?:"
    r"injur(?:ed|y|ies)?|hurt|hospital|hospitalized|emergency(?:\s+room)?|\ber\b|"
    r"crash(?:ed|es|ing)?|collision|collid(?:ed|ing)?|fell|fallen|thrown|eject(?:ed)?|"
    r"fire|smoke|smolder(?:ing)?|burn(?:t|ing)?|explod(?:e|ed|ing)?|"
    r"damag(?:ed|ing)|destroyed|"
    r"struck|hit by|rear-ended|died|death|decedent|killed|"
    r"fracture|bleeding|stitches|lacerat|concussion|"
    r"ruptur|blowout|blow(?:n)? off|blew off|deflat|flat tire|"
    r"fail(?:ed|ure|s|ing)?|malfunction|defect(?:ive)?|broke(?:n)?|faded|"
    r"overheat(?:ed|ing)?|spark(?:ed|s|ing)?|"
    r"almost(?:\s+causing)?|nearly(?:\s+lost)?|doubt if i would have been able|"
    r"discovered.{0,60}(?:crack|fire|smoke|leak|powder|hole|blow)|"
    r"noticed.{0,60}(?:crack|fire|smoke|leak|powder|ash|hole)|"
    r"(?:power|motor).{0,30}(?:cut off|quit|stopped|lost)|cut off.{0,30}(?:power|speed)|"
    r"lost control|end(?:ed)? up.{0,40}(?:er|emergency|hospital|face down)|"
    r"incident (?:narrative|note|description):|pedal fell off|fell off the rim|"
    r"came off|went only a short distance before|emergency room"
    r")\b",
    re.IGNORECASE | re.DOTALL,
)


_PERSONAL_EVENT_SIGNAL = re.compile(
    r"\b(?:"
    r"i rode|while riding|when i was riding|my (?:brakes?|tire|tires|bike|battery|tube)|"
    r"happened (?:to me|while)|occurred while|during (?:a )?ride|"
    r"(?:tire|pedal|wheel|brake|tube).{0,40}(?:fell off|came off|blew|blow|ruptured|failed|faded)|"
    r"was able to stop|able to stop the bike"
    r")\b",
    re.IGNORECASE,
)


_PRODUCT_PROBLEM_SIGNAL = re.compile(
    r"\b(?:"
    r"defect|malfunction|fail(?:ed|ure|s|ing)?|broke(?:n)?|not work|didn't work|stopped working|"
    r"surging|surge|missing|kinked|would not|did not|not fully release|not aligned|"
    r"unsafe|hazard|quality issue|design flaw|useless|inoperable"
    r")\b",
    re.IGNORECASE,
)


def is_complaint_only(narrative: str) -> bool:
    """True only when nothing happened to the reporter — no personal incident event."""
    text = str(narrative or "").strip()
    if not text:
        return True

    if re.search(r"\bbecame aware on social media\b", text, re.IGNORECASE):
        return True

    # Something happened to this person → keep as incident.
    if _INCIDENT_SIGNAL.search(text) or _PERSONAL_EVENT_SIGNAL.search(text):
        return False

    if _PRODUCT_PROBLEM_SIGNAL.search(text):
        return False

    if re.match(r"^Prod:\s", text, re.IGNORECASE):
        if re.search(
            r"Incident (?:Narrative|Note|Description):\s*\S",
            text,
            re.IGNORECASE,
        ):
            return False
        return True

    # No personal event — general complaints, hazard letters, advocacy only.
    if re.search(
        r"\b(?:"
        r"became aware on social media|concerned about the dangers|"
        r"likely going to kill people|"
        r"fires possibly caused\b.*\bno injury reported|"
        r"does not believe\b.{0,80}\bsafety review|"
        r"posing (?:a )?(?:fall|injury|laceration) hazard|"
        r"requests for info before purchase|should not have bought"
        r")\b",
        text,
        re.IGNORECASE | re.DOTALL,
    ):
        return True

    if re.search(r"^Issue:\s", text, re.IGNORECASE) and not re.search(
        r"Incident (?:Narrative|Note|Description):",
        text,
        re.IGNORECASE,
    ):
        return True

    if re.search(
        r"\b(?:controller flops|brake line was run)\b",
        text,
        re.IGNORECASE,
    ):
        return True

    return False


def classify_incident_factors(text: str) -> dict[str, int]:
    result = classify_narrative(text)
    return {
        "equipment_related": int(result["equipment_related"]),
        "human_related": int(result["human_related"]),
        "environment_related": int(result["environment_related"]),
    }
