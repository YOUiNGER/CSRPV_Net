"""Scene groups used during full-scene inference."""

DEVELOPMENT = ("A", "B", "C")
FROZEN = ("D",)
SPLITS = {
    "development": DEVELOPMENT,
    "frozen": FROZEN,
    "all": DEVELOPMENT + FROZEN,
}
ROLES = {
    **dict.fromkeys(DEVELOPMENT, "Development and diagnostics"),
    **dict.fromkeys(FROZEN, "Frozen evaluation"),
}
