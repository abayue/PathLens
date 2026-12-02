from pathlib import Path

from matplotlib import font_manager


LATIN = CJK = Path(font_manager.findfont(
    font_manager.FontProperties(family=['Times New Roman', 'Liberation Serif', 'STIXGeneral'])))
FONT_FAMILY = font_manager.FontProperties(fname=LATIN).get_name()
