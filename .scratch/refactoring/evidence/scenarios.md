# Gli scenari sulla catena delle build

Ogni scenario dei banchi dei materiali, dei decal, del terreno e della trasparenza è stato disegnato con 33 build, dalla prima unione del refactoring a `53dae73b`, e ogni immagine è stata confrontata con quella della build precedente. Quarto frame, 480×270, valori lineari, `--pipeline-sync`. Eseguito il 24 dicembre 2026 su M5 Max.

| Configurazione | Scenari con immagine | Unioni che cambiano almeno un pixel |
|---|---|---|
| ReSTIR DI, DDGI, SSR, denoiser custom, ray tracing | 356 | 23, 20, 28, 82, lighting-2 |
| luci senza ReSTIR, ombre CSM, SSR, denoiser custom, senza ray tracing né GI | 359 | 21, 20, lighting-2 |

Con ray tracing e DDGI:

| Unione | Scenari | Pixel | Motivo |
|---|---|---|---|
| 23 | 308 | da 2 a 129.600 | il bilancio dei probe DDGI: cambiamento dichiarato dal ticket |
| 20, dentro il lotto 1 | 8, con il pannello in movimento | circa 18.500 | la sfera più larga sposta l'ultima cifra di DDGI: al massimo 2,2·10⁻⁶ al quarto frame e 1,1·10⁻⁵ al primo. Senza DDGI l'immagine è identica |
| 28 | `subsurface-thin-point` | 9.398 | energia dei materiali sottili: cambiamento dichiarato |
| 82, dentro il lotto 6 | `sheen-grid-point` | 681 | regressione, corretta da `lighting-2`: l'immagine torna identica byte per byte |
| lighting-2 | 10 scene con normali di decal e di terreno, più `sheen-grid-point` | da 39 a 681 | il termine di diffusione multipla non entra più nei pixel rivolti altrove: cambiamento dichiarato |

Con le ombre CSM:

| Unione | Scenari | Pixel | Motivo |
|---|---|---|---|
| 21 | 125 | da 13 a 56.777 | la storia del sole accetta i campioni sullo stesso piano: cambiamento dichiarato |
| 20, dentro il lotto 1 | `cost-glass-pane/volume=1` | 9 | al massimo 1,7·10⁻⁴. La bisezione si ferma su questo ticket; il meccanismo non è stato isolato |
| lighting-2 | 6 scene con normali di decal | da 39 a 47 | come sopra |

Ogni altro confronto fra build consecutive dà zero pixel di differenza.

**Che cosa non dimostra.** Un solo frame, il quarto: le storie lunghe, i cambi di scena e le finestre ridimensionate hanno prove proprie. Il percorso Forward non ha la cattura lineare e non è coperto.
