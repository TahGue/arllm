"""Arabic character constants used across the rule engine.

Constants are built with ``chr(0x....)`` on purpose: many of these characters are
combining or invisible, and code points stay readable and survive editors and formatters.
"""

from __future__ import annotations

TATWEEL = chr(0x0640)

# Harakat and related marks (U+064B–U+0652) plus dagger alif.
FATHATAN = chr(0x064B)
DAMMATAN = chr(0x064C)
KASRATAN = chr(0x064D)
FATHA = chr(0x064E)
DAMMA = chr(0x064F)
KASRA = chr(0x0650)
SHADDA = chr(0x0651)
SUKUN = chr(0x0652)
DAGGER_ALIF = chr(0x0670)  # superscript alef

HARAKAT = frozenset({FATHATAN, DAMMATAN, KASRATAN, FATHA, DAMMA, KASRA, SHADDA, SUKUN, DAGGER_ALIF})

# Combining hamza marks; NFC composes them with alef/waw/ya where possible.
HAMZA_ABOVE = chr(0x0654)
HAMZA_BELOW = chr(0x0655)

# Letters
ALEF = chr(0x0627)  # ا
ALEF_MADDA = chr(0x0622)  # آ
ALEF_HAMZA_ABOVE = chr(0x0623)  # أ
ALEF_HAMZA_BELOW = chr(0x0625)  # إ
ALEF_WASLA = chr(0x0671)  # ٱ
ALEF_MAQSURA = chr(0x0649)  # ى
YA = chr(0x064A)  # ي
KAF = chr(0x0643)  # ك
TA_MARBUTA = chr(0x0629)  # ة
HA = chr(0x0647)  # ه

ALEF_VARIANTS = frozenset({ALEF_MADDA, ALEF_HAMZA_ABOVE, ALEF_HAMZA_BELOW, ALEF_WASLA})

# Quranic annotation marks (small high/low signs, pause marks, end of ayah, etc.).
QURANIC_MARKS = frozenset(chr(c) for c in range(0x06D6, 0x06EE))
SMALL_WAW = chr(0x06E5)
SMALL_YA = chr(0x06E6)

# Look-alike letters from Persian/Urdu keyboards found in web text.
LOOKALIKES = {
    chr(0x06CC): YA,  # Farsi yeh
    chr(0x06A9): KAF,  # keheh
}

# Invisible formatting characters to drop.
INVISIBLES = frozenset(
    {
        chr(0x200B),  # zero width space
        chr(0x200C),  # zero width non-joiner
        chr(0x200D),  # zero width joiner
        chr(0x200E),  # left-to-right mark
        chr(0x200F),  # right-to-left mark
        chr(0x061C),  # Arabic letter mark
        chr(0xFEFF),  # byte order mark
    }
)


def is_presentation_form(ch: str) -> bool:
    """Arabic presentation forms A/B (legacy shaped glyphs)."""
    c = ord(ch)
    return (0xFB50 <= c <= 0xFDFF) or (0xFE70 <= c <= 0xFEFC)
