# Baseline quantitativa

Revisione `phase/f17` a `81d38a9ce6b9`. Tutto è statico o provato su CPU: nessun tempo GPU. I numeri si riproducono con i comandi in fondo.

## Dimensione e ruolo del codice

| Categoria | File | Righe di codice | Funzioni C++ | Decisioni | Complessità cognitiva |
|---|---:|---:|---:|---:|---:|
| Prodotto (`src` + `shaders`) | 429 | 63.999 | 3.257 | 14.421 | 18.438 |
| Verifica compilata nel prodotto | 80 | 8.187 | 395 | 1.901 | 2.600 |
| Diagnostica | 38 | 3.999 | 229 | 721 | 1.071 |
| Banchi di prova | 44 | 11.036 | 558 | 2.064 | 3.293 |
| Ottimizzatore del grafo | 6 | 944 | 36 | 224 | 429 |
| Tabelle generate | 5 | 9.107 | – | – | – |

Le colonne sulle funzioni escludono MSL. Lizard conta negli shader 805 funzioni, 4.728 decisioni e 12.504 righe. Fuori dal motore: 186 file C++ di test (81.937 righe), 375 file Python in `tools/` (108.944 righe senza vuote e commenti; con gli script shell 430 file e 158.931 righe fisiche, l'83% di F15 e F16), 81 file in `bench/` (24.648). `legacy/vulkan` è storico e non entra in nessun conteggio.

## Distribuzione (4.475 funzioni C++)

| Metrica | Mediana | p90 | p99 | Massimo |
|---|---:|---:|---:|---:|
| Complessità ciclomatica | 2 | 11 | 53 | 1.274 |
| Complessità cognitiva | 1 | 11 | 81 | 1.858 |
| Annidamento | 1 | 2 | 4 | 15 |
| Fan-out | 1 | 12 | 52 | 355 |
| Fan-in | 0 | 2 | 5 | 28 |
| Collaboratori | 0 | 4 | 21 | 91 |
| Istruzioni | – | – | 130 | 1.961 |

La media non descrive il problema: è concentrato. L'1% delle funzioni (45) porta il 33% della complessità cognitiva, il 5% (224) il 60%, una sola il 7%. 1.961 funzioni hanno complessità cognitiva zero; 83 superano 50.

| Funzione | Ciclomatica | Nota |
|---|---:|---|
| `parseLaunchOptions` | 1.274 | ripetizione: 230 dei 270 rami scrivono un campo |
| `SceneStore::Impl::verify` | 331 | elenco di controlli, non algoritmo |
| `Engine::frame` | 304 | fan-out 355 |
| `shadeSurface` (MSL) | 281 | 560 righe, 19 parametri |
| `TransparencyValidation`, parser e setup | 266 e 217 | codice di prova |
| `Engine::Engine` | 122 | costruzione guidata dalle opzioni |

Profondità di chiamata massima 15. Funzioni con almeno 6 parametri: 133; con almeno 10: 16.

## Accoppiamento e superficie

- 291 header in `src`, circa 2.100 metodi pubblici (due conteggi sintattici: 2.117 e 2.143), 3.715 campi pubblici, 1.092 funzioni libere.
- Interfacce più larghe: `SceneStore` 85-91 metodi secondo il metodo di conteggio, `TransparencyValidation` 75, `VisibilityRenderer` e `MeshRenderer` 68.
- `Engine`: 97 metodi, 191 campi (190 contati a mano), accoppiamento 205.
- Inclusioni: 1.990 archi, zero cicli. Fan-in p50/p90/p99 = 1/6/43; `gpu_types.h` 152 secondo la CLI (157 inclusioni dirette in `src` e `shaders`, 219 con test e bench), `core/types.h` 127.
- Nessun file di `scene`, `renderer`, `rendergraph` e `pipeline` raggiunge un header Metal.
- clang-include-cleaner: 90 inclusioni inutilizzate in 64 unità su 195.

## Duplicazione

- C++: 95 gruppi e 237 posizioni a 100 token; 209 e 507 a 60 token.
- MSL (PMD, 70 token): i cloni maggiori stanno nei fragment di trasparenza (fino a 1.074 token e nove occorrenze), in `visibility_resolve.metal` (985), `reflection_probes.metal`, `meshlet.metal` e `denoise.metal`.
- Duplicazione semantica, non vista dagli strumenti: composizione dei lobi in 5 punti, copertura alpha in circa 8, record del materiale in 3 e 4, predicato di illuminazione in 3.
- Test: `stripNonCode` definita in 38 file, `readFile` in 31-36 secondo la firma cercata.

## Stato

- 18 segnalazioni di stato mutabile condiviso; le reali da rimuovere sono i globali di `forward_variants.cpp`, `mesh_renderer.cpp` e `transparency_validation.cpp`.
- 107 invarianti censiti; quelli falsi oggi sono in testa al [registro](06-invarianti.md).
- 22 variabili d'ambiente `PHOSPHOR_*` cambiano comportamento o tracce fuori dalle 332 opzioni.

## Test

- 2.248 casi doctest; 242 test CTest nell'albero locale, 71 dei quali assenti in CI senza errore.
- 209 casi in 50 file sono esposti alla grafia del sorgente (stima euristica).
- `src/platform/metal`, `src/app` e `src/imgui` (31.220 righe) non sono collegati ai test unitari.

## Copertura e affidabilità degli strumenti

| Strumento | Esito | Attendibilità verificata |
|---|---|---|
| Quality CLI `inspect` | 595 file, 591 segnalazioni | recupero del parser in 101 file (macro): 291 funzioni parziali, metriche per difetto |
| `prove` | 4 obblighi su 4, controlli negativi validi | riguarda modelli ed espressioni, non l'intero codice |
| `states` | storia a 4 stati, 2 bit | modello scritto a mano: un verde non riguarda `HistoryRegistry` |
| `shaders` | superato, 19 avvisi | gli avvisi su storia e dipendenze sono veri |
| `review --formal` main → F17 | **incompleto** (uscita 2), parte formale superata | 5 nuovi file F17 con recupero del parser |
| Clang-Tidy e Static Analyzer | 195 unità su 195, zero errori | nessuna segnalazione riesaminata è un difetto reale |
| Lizard | 4.479 funzioni, 19.394 decisioni | concorda con la CLI entro lo 0,4% |
| PMD CPD | 68 gruppi fuori dalle tabelle | MSL analizzato come C++ |
| Z3 e modelli eseguibili | file in `proofs/` | ogni file dichiara dominio e controllo |

Falsi positivi per regola: `cpp.forwarding-wrapper` (190) è quasi tutto confine pimpl e non va «corretto»; `cpp.possible-write-only` (91) è misto: accanto a campi davvero morti segnala campi letti tramite puntatore, lambda o ABI GPU. Nessun conteggio di queste regole è un obiettivo del piano.

Semgrep e Clang Query non sono serviti: le ricerche strutturali sono state coperte da Tree-sitter, Clang-Tidy e lettura diretta.

## Riprodurre

```sh
./phosphor quality inspect --head phase/f17 --json
./phosphor quality architecture --head phase/f17
./phosphor quality duplication --head phase/f17 --min-tokens 100
./phosphor quality shaders --head phase/f17
./phosphor quality prove --head phase/f17
./phosphor quality review --base origin/main --head phase/f17 --formal
```

Categorie, percentili e concentrazione: `python3 proofs/00-baseline.py <inspect.json> <radice dei sorgenti>`. La classificazione è per percorso e nome del file ed è scritta all'inizio dello script.
