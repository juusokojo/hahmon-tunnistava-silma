"""Käynnistys: python -m naama [samat valinnat kuin python -m silma]

Sama sovellus kuin silmällä (tunnistus, käytös, kalibrointi, näppäimet),
mutta näkymässä on pää ja kaksi silmää.
"""

from silma.__main__ import main

from .renderer import FaceRenderer

if __name__ == "__main__":
    main(make_scene=FaceRenderer, title="naama", description="Kasvoja seuraava naama kahdella silmällä")
