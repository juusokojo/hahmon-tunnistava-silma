# hahmon-tunnistava-silma

Hahmon tunnistukseen perustuvan 3D-tulostettavan lelun valmistaminen: pallon
muotoinen silmämuna, jonka musta pupilli seuraa silmän yläpuolella olevan
kameran avulla ihmisen kasvoja, ja luomet räpsähtelevät luonnollisesti.

![Simulaattori demotilassa](docs/demo.jpg)

## Pika-aloitus

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

python -m silma --demo      # synteettinen kohde, ei kameraa
python -m silma             # listaa kamerat ja kysyy, mitä käytetään
python -m silma --window    # ikkunassa koko ruudun sijaan
python -m silma --size 500  # kevyempi laskenta, jos silmä nykii
python -m silma --camera 1  # kamera 1 suoraan, ilman valikkoa
python -m silma --no-person # vain kasvot, ei hahmontunnistusta
python -m silma --video tiedosto.mp4 --headless --record tulos.mp4
pytest
```

Kameravalikko muistaa edellisen valinnan (Enter valitsee sen). macOS ei
kerro, mikä kameranimi vastaa mitäkin numeroa, joten nimet näytetään
erikseen vihjeenä; oikea kamera näkyy varmimmin simulaattori-ikkunasta.

Silmä avautuu koko ruudun kokoisena, ja kamerakuva näkyy pienenä
vasemmassa yläkulmassa. Näppäimet:

| Näppäin | Toiminto |
|---|---|
| `q` / `Esc` | lopeta |
| `f` | koko ruutu ↔ ikkuna |
| `h` | piilota/näytä kamerakuva ja tekstit (pelkkä silmä) |
| `b` | räpäytä |
| `c` / `x` | kalibroi / poista kalibrointi |
| `a/d/w/s`, `r` | kierrä katselukulmaa, palauta |

Tallennus (`--record`) ja `--headless` käyttävät kiinteän kokoista
näkymää, jossa kamerakuva ja silmä ovat vierekkäin.

**Kalibrointi (`c`)**: ruudulla piirretty silmä näyttää katsovan sinua vain,
kun pupilli on keskellä (Mona Lisa -ilmiö). Istu normaalisti, katso silmää
ja paina `c`. Kalibrointi tallentaa sijaintisi (sivu- ja pystysuunnassa),
ei kulmaa, joten silmä katsoo sinua myös kauempaa: kulma loivenee
etäisyyden kasvaessa. Etäisyys arvioidaan silmiesi välisestä etäisyydestä
kamerakuvassa. Oletusgeometria vastaa MacBookia (kamera ~10 cm silmän
yläpuolella). Oikeassa 3D-lelussa Mona Lisa -ilmiötä ei ole.

## Naama: kaksi silmää

```sh
python -m naama             # samat valinnat ja näppäimet kuin silmällä
```

![Naama: suoraan, sivulle, lähellä (silmät kääntyvät sisäänpäin), luomet puoliksi](docs/naama.jpg)

Naamassa on täsmälleen sama silmä kahdesti, ellipsoidin muotoisessa päässä.
Silmät räpäyttävät ja hyppäävät yhtä aikaa, mutta kumpikin kääntyy omasta
paikastaan kohti katsojaa: lähellä olevaa katsoessaan silmät kääntyvät
hieman sisäänpäin, kaukana ne ovat lähes yhdensuuntaiset. Tunnistus,
käytös, kalibrointi ja koko ruudun näkymä ovat yhteisiä silmän kanssa.

## Rakenne

| Moduuli | Tehtävä |
|---|---|
| `silma/face_tracker.py` | Kasvojen tunnistus (YuNet), katsooko henkilö kameraan, kuvapiste → 3D-piste → silmän kulmat |
| `silma/person_detector.py` | Ihmishahmojen tunnistus (NanoDet-Plus) |
| `silma/tracking.py` | Kohteen valinta: kameraan katsovat kasvot → muut kasvot → hahmot |
| `silma/camera_select.py` | Kameran valinta komentorivillä |
| `silma/behavior.py` | Käyttäytyminen: sakkadit, hidas seuranta, mikrosakkadit, ympärille vilkuilu, räpäytykset |
| `silma/renderer.py` | 3D-simulaattori (numpy-säteenseuranta, ei GPU-riippuvuuksia) |
| `silma/servos.py` | Tila → servokulmat (PCA9685), **ei vielä testattu raudalla** |
| `silma/config.py` | Kaikki säädettävät parametrit ja koordinaatisto |
| `silma/display.py` | Koko ruudun näkymä ja ikkuna |
| `naama/renderer.py` | Pää ja kaksi silmää, silmien kääntyminen kohti katsojaa |

Ohjainlogiikka (`behavior.py`) tuottaa saman `EyeState`-tilan sekä
simulaattorille että servoille, joten simulaattorissa viritetty
käyttäytyminen siirtyy sellaisenaan lelulle.

### Kohteen valinta

Silmä valitsee kohteen tässä järjestyksessä:

1. **Kameraan katsovat kasvot** (vihreä laatikko). Katsominen päätellään
   nenän paikasta silmien välissä.
2. **Kasvot sivulta** (keltainen), esim. ohi kävelevä, joka ei katso.
3. **Ihmishahmo** (oranssi), kun kasvoja ei löydy lainkaan, esim. kaukana
   tai selin oleva. Silmä katsoo hahmon pään kohtaan.

Silmä pysyy valitsemassaan henkilössä, eikä pompi ihmisten välillä, mutta
selvästi lähemmäs tuleva henkilö vie huomion. Hahmontunnistus ajetaan vain,
kun kasvoja ei näy, koska se on raskaampi.

### Kasvojentunnistus

Valittu **OpenCV:n YuNet** (`mallit/`, ks. [mallit/README.md](mallit/README.md)):

- ainoa riippuvuus on OpenCV; malli on 230 kt ja toimii Raspberry Pi:llä
- antaa silmien sijainnit, joten silmä katsoo henkilöä *silmiin* eikä
  kasvolaatikon keskelle, ja silmien välistä arvioidaan etäisyys
- vaihtoehto MediaPipe (tarkemmat maamerkit, raskaampi, ARM-tuki vaihtelee)
  – ei tarvita tähän tehtävään

Koska kamera on silmän yläpuolella, lähellä oleva henkilö näkyy kamerasta eri
kulmassa kuin silmästä. `face_to_target` korjaa tämän parallaksin
etäisyysarvion avulla (`CameraConfig.offset_m`).

### Käyttäytyminen

- **Sakkadit**: yli 3° kohteen siirto tehdään nopeana hyppynä
  (kesto ≈ 20 ms + 2,5 ms/aste, minimum-jerk-profiili), pienet siirrot
  seurataan hitaasti.
- **Räpäytykset**: välit log-normaalijakaumasta (~17/min), välillä
  tuplaräpäytys; suuri katseen siirto laukaisee usein räpäytyksen.
  Sulkeutuminen 75 ms, auki 160 ms.
- Yläluomi seuraa katseen pystysuuntaa.
- Kun kasvot katoavat, silmä katsoo hetken viimeiseen kohtaan ja alkaa
  sitten vilkuilla ympärille.

## 3D-mallin työkalut

Tarpeita on kaksi erilaista, ja niihin kannattaa käyttää eri työkaluja:

1. **Testisimulaattori (tehty)** – `silma/renderer.py`. Koska kaikki pinnat
   ovat palloja, kuva lasketaan suoraan numpylla. Ei asennettavaa, toimii
   myös ilman näyttöä (videotallenne). Malli vastaa mekanismia: silmämuna
   kahdella akselilla + kaksi pallonkuorimaista luomea vaaka-akselilla.
2. **Tulostettavat osat (seuraava vaihe)** – parametrinen CAD:
   - *OpenSCAD* tai *CadQuery* (Python): koodina, versionhallittava, samat
     mitat kuin `config.py`:ssä → suositus
   - *FreeCAD* / *Fusion 360*: graafinen, hyvä mekanismin
     kokoonpanoon ja servojen vipuvarsiin
   - *Blender* vain, jos halutaan fotorealistinen esitys; ohjaukseen ja
     tulostukseen tarpeeton

![Näkymät eri kulmista](docs/nakymat.jpg)
