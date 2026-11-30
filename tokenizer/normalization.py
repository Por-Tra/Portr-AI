"""

████████████   ██ ██████              ██                            ████      ██
██        ██ ████     ████            ███                          ██ ███     ██
██        ██████        ███ ██████████████████ ████████           ███  ███    ██
███████████████         ███ ██        ███      ██                ██     ███   ██
██          ███         ███ ██        ███      ██     █████████ ████████████  ██
██           █████   █████  ██        ████     ██              ███        ███ ██
██             █████████    ██         ███████ ██             ███          ██ ██

auteur : @Lucas Contreras Hodapp

File name : normalization.py

description du script:
    Ce fichier contient des fonctions pour normaliser le texte en français, en supprimant les caractères indésirables
      et en appliquant la normalisation Unicode.

"""


from unicodedata import normalize

import regex


LEGACY_NORMALIZATION = "legacy_underscore_v1"
FRENCH_NORMALIZATION = "french_scripts_v1"
NORMALIZATIONS = (LEGACY_NORMALIZATION, FRENCH_NORMALIZATION)

# Garder seulement le lation, le grec, le commun et l'héritage pour le français.
_FRENCH_SCRIPTS = r"\p{scx=Latin}\p{scx=Greek}\p{scx=Common}\p{scx=Inherited}"
_DISCARDED_TEXT = regex.compile(rf"(?:[^{_FRENCH_SCRIPTS}]\p{{M}}*|[\p{{Cf}}\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd])+")
_INLINE_FORMATTING = regex.compile(r"[\p{Bidi_Control}\u00ad\u200c\u200d\ufeff]+")


def normalize_text(text, policy):
    """ Normalise le texte selon la politique spécifiée.

    Args:
        text (str): Le texte à normaliser.
        policy (str): La politique de normalisation à utiliser.

    Returns:
        str: Le texte normalisé.
    """
    if policy == LEGACY_NORMALIZATION: return text
    
    text = _INLINE_FORMATTING.sub("", text)
    return _DISCARDED_TEXT.sub(" ", normalize("NFC", text)).strip()
