# Copertura della review

Perimetro: ogni file di `src/` e `shaders/` alla revisione `81d38a9ce6b9`. Dettaglio per file in [copertura.tsv](copertura.tsv).

| Lettura | File | Significato |
|---|---:|---|
| S | 598 | letto per intero da chi ha steso il rapporto |
| P | 11 | letta la parte logica; il resto è dati numerici o elenchi |
| A | 1 | solo analisi automatica: `pipelines.mtl4-json`, generato |
| **Totale** | **610** | nessun file escluso, nessuno contato due volte |

| Area | File | Che cosa copre |
|---|---:|---|
| [L01](review/L01.md) | 39 | `src/app`, `src/imgui`, `main`, catture e overlay |
| [L02](review/L02.md) | 36 | opzioni, configurazione, report, diagnostica |
| [L03](review/L03.md) | 41 | ECS, scena, caricamento, `SceneStore`, `gpu_types.h` |
| [L04](review/L04.md) | 55 | grafo, esecutore, barriere, ottimizzatore |
| [L05](review/L05.md) | 47 | memoria, thread, contesto, pipeline, archivio |
| [L06](review/L06.md) | 36 | visibilità, meshlet, Hi-Z, forward |
| [L07](review/L07.md) | 60 | BSDF, layer, texture, tabelle, sottosuperficie |
| [L08](review/L08.md) | 66 | ombre, RT, luci, DI, GI |
| [L09](review/L09.md) | 68 | riflessi, AO, denoising, storie, post, MetalFX |
| [L10](review/L10.md) | 68 | atmosfera, nebbia, nuvole, trasparenza |
| [L11](review/L11.md) | 50 | particelle e decal |
| [L12](review/L12.md) | 44 | `src/testbench` |

[L13](review/L13.md) (metodi formali) e [L14](review/L14.md) (uso da parte dello sviluppatore) attraversano le stesse parti e non aggiungono file.

## Analisi automatica

Quality CLI, Lizard, PMD, clang-include-cleaner, Clang-Tidy e Static Analyzer hanno coperto tutto `src/`. Gli shader sono coperti da Lizard, PMD e dal controllo statico della CLI, non dalle metriche Clang. Nei 101 file con recupero del parser le metriche sono per difetto.

## Letti solo in parte

| Parte | Quanto | Conseguenza |
|---|---|---|
| `tests/` | 25 file interi, 8 in parte, gli altri solo con ricerche e conteggi | il giudizio sulla suite è un'estrapolazione |
| `tools/` e `bench/` | inventario, riferimenti, punti d'ingresso | nessun giudizio sulla correttezza interna |
| `CMakeLists.txt`, `cmake/` | sezioni che riguardano i rilievi | – |
| `docs/` | contratti, consegne F15 e F16, piani citati | usati come ipotesi, mai come prova |
| `legacy/vulkan` | non analizzato | storico, escluso dal mandato del progetto |

## Che cosa la review non può dire

- Nessun processo GPU è stato avviato: immagini, tempi, validazione e comportamento del driver restano da verificare.
- Una lettura completa non dimostra l'assenza di altri difetti.
- La semantica Metal citata proviene da documenti e prove del progetto, non da nuovi esperimenti.
