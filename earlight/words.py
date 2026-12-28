"""Repairing what the OCR misread in a decorative font.

"LOAD CAME" is a common reading of "LOAD GAME" in spiky lettering. Both are English,
so a spell checker sees nothing wrong. Games reuse the same few dozen menu phrases,
though, so a line that is one lookalike letter away from one of them is that phrase.
"""
from __future__ import annotations

from functools import lru_cache

PHRASES = """
new game|start game|continue|continue game|load game|save game|quit game|exit game|options|settings|
load|save|quit|exit|back|return|resume|resume game|restart|retry|credits|help|play|pause|paused|
main menu|quit to desktop|quit to menu|return to title|title screen|controls|gameplay|graphics|video|
audio|sound|music|language|display|keyboard|controller|gamepad|mouse|brightness|resolution|fullscreen|
vsync|difficulty|easy|normal|hard|very hard|nightmare|multiplayer|single player|singleplayer|online|
offline|local|host game|join game|start 1p game|start 2p game|start lan game|start net game|
level editor|map editor|high scores|high score|leaderboards|achievements|tutorial|campaign|campaigns|
story mode|arcade|versus|practice|training|inventory|equipment|items|skills|magic|status|map|quests|
journal|party|shop|buy|sell|equip|use|drop|yes|no|ok|cancel|apply|accept|confirm|default|defaults|
sound volume|music volume|master volume|change keys|read this!|game over|you win|you died|victory|
defeat|press start|press any key|press enter|loading|level|score|lives|health|ammo|armor|armour|mana|
stamina|gold|coins|time|empty slot|level select|select level|add-ons|extras|gallery|subtitles|
nueva partida|continuar|cargar partida|guardar partida|opciones|ajustes|salir|volver|créditos|ayuda|
jugar|pausa|idioma|sonido|música|pantalla completa|dificultad|fácil|difícil|sí|cancelar|aceptar
"""

# "NEWCAME": the space goes missing in tight lettering, so it is not counted.
KNOWN = {p.strip() for p in PHRASES.replace("\n", "").split("|") if p.strip()}

# Letters that look alike in display lettering. A swap inside a group is a cheap mistake.
GROUPS = ["cgeo0qdu", "prfb", "il1jt!|", "nhmuw", "aeo4", "s5z2", "b8", "vyu", "kxhr", "gq9", "mw", "eo"]


@lru_cache(4096)
def _swap(a: str, b: str) -> float:
    if a == b:
        return 0
    return .3 if any(a in g and b in g for g in GROUPS) else 1


def _cost(a: str, b: str) -> float:
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        row = [float(i)]
        for j, cb in enumerate(b, 1):
            row.append(min(prev[j] + .9, row[j - 1] + .9, prev[j - 1] + _swap(ca, cb)))
        prev = row
    return prev[-1]


def _tight(s: str) -> str:
    return s.translate(str.maketrans("", "", " .,'-_:"))


@lru_cache(8192)
def correct(text: str) -> str:
    low = " ".join(text.lower().split())
    if low in KNOWN or not 4 <= len(low) <= 20 or any(ord(c) > 0x2FF for c in low):
        return text
    best, cost = None, 99.0
    for p in KNOWN:
        if abs(len(p) - len(low)) <= 2 and len(p) >= 4:
            c = _cost(_tight(low), _tight(p))
            if c < cost:
                best, cost = p, c
    # A short word is a neighbour of too many others ("Boots" is not "Sound").
    if best is None or cost > (.13 * len(best) if len(best) >= 7 else .31 if len(best) >= 6 else 0):
        return text
    return best.upper() if text.isupper() else best.capitalize() if len(best.split()) == 1 else best.title()


def known_phrase(text: str) -> bool:
    return " ".join(text.lower().split()) in KNOWN
