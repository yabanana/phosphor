# Sintesi

Review di `phase/f17` a `81d38a9ce6b9`: tutto il codice di motore, shader e banchi, 167 rilievi, 107 invarianti. Solo analisi statica, modelli e prove su CPU. **Nessun rilievo e nessun guadagno è confermato sul dispositivo.**

## Giudizio

Phosphor ha fondamenta buone e un problema concentrato. La parte portabile non dipende da Metal, le inclusioni non hanno cicli, il grafo ordina correttamente quasi tutti i casi enumerati, l'ordinamento OIT e il campionamento sono provati. Nessuna riscrittura è giustificata.

Il debito sta in tre punti:

1. **Prove che non vedono il difetto.** Molti gate catturano frame che ricompilano il grafo; 71 dei 242 test registrati in locale possono mancare in CI senza errore; un autotest mai eseguito termina con 0.
2. **Codice rimasto dopo la decisione.** Ottimizzatore del grafo, codifica divisa, due vie MetalFX alternative e pipeline gemelle sono fuori dal percorso predefinito o servono a un caso solo.
3. **Regole ripetute.** Composizione dei materiali in 5 punti, copertura alpha in circa 8, tre storie temporali che scartano campioni validi per cause estranee.

La complessità è concentrata: l'1% delle funzioni porta il 33% della complessità cognitiva ([baseline](02-baseline.md)).

## Criticità principali

| Difetto | Effetto | Ticket |
|---|---|---|
| Accessor glTF letti senza controlli (S1) | dati sbagliati o letture fuori limite, anche con file validi | [11](tickets/11-gltf-accessor-validation.md) |
| PNG a 16 bit caricati come 8 bit (S1) | texture errata | [12](tickets/12-gltf-textures-and-errors.md) |
| Nome di layer non risolto (S1) | lettura GPU fuori dai limiti | [14](tickets/14-layer-name-resolution.md) |
| Luce posteriore dei materiali sottili solo nei frame ricompilati (S1) | sparisce a grafo in cache | [10](tickets/10-thin-gi-back-flag.md) |
| Risorse più grandi di una pagina in heap che non le contengono | memoria riservata in eccesso | [16](tickets/16-dedicated-heap-placement.md) |
| Il movimento azzera le storie temporali | rumore nelle scene in moto | [45](tickets/45-motion-is-not-an-epoch.md), [45a](tickets/45a-local-motion.md) |
| Pesi temporali errati in sole, DI, GI e riflessi | distorsione o ritardo | [21](tickets/21-sun-history-threshold.md) [23](tickets/23-ddgi-ray-support.md) [24](tickets/24-reservoir-age.md) [25](tickets/25-specular-history.md) |
| La simulazione avanza prima di avere un drawable | codice di recupero e casi scoperti | ordine conservato (D06); [32](tickets/32-scripted-camera-cut.md) corregge il taglio di camera |

Inventario completo: [03-problemi.md](03-problemi.md).

## Complessità rimovibile

Righe contate, non stimate. Quasi tutto dipende da una tua decisione.

| Parte | Righe di prodotto | Decisione |
|---|---:|---|
| MetalFX denoised, solo diagnostica | 1.686 | D08 |
| Pipeline gemelle dell'overflow | 889 | D10, D22 |
| Codice senza lettori | circa 500 | nessuna |
| **Totale** | **circa 3.100** | |

Ottimizzatore del grafo, MetalFX isolated e codifica divisa (2.445 righe) restano per tua decisione. Il resto è nel secondo giro. F15 e F16 occupano l'83% di `tools/`: 26 script sono candidati al ritiro (D24). Le righe non sono l'obiettivo: contano perché ogni modo in più va compilato, provato e spiegato.

## Opportunità

| Opportunità | Valore | Tipo di evidenza | Ticket |
|---|---|---|---|
| Storie e record allocati solo per modi e viste attive | DI, GI e sole a 1080p: da 7,9 a 3,9 GB | calcolato dalle dimensioni | [95](tickets/95-memory-by-mode-and-view.md) |
| Heap della dimensione giusta | stessa scena DI e GI: da 10.135 a 6.284 MiB riservati | simulato | [16](tickets/16-dedicated-heap-placement.md) |
| Buffer delle nuvole scritto e mai letto | 74,6 MB a 1080p | calcolato | [57](tickets/57-volume-unread-state.md) |
| Texture dell'overflow solo quando serve | 38 byte per pixel | calcolato, l'aliasing può ridurlo | [60a](tickets/60a-overflow-only-textures.md) |
| Meno reset temporali | meno rumore a parità di raggi | da misurare | [45](tickets/45-motion-is-not-an-epoch.md) |

I primi due valori non si sommano: agiscono sulle stesse risorse. Nessun tempo di frame è promesso.

## Sequenza

Base: `main` (F16), con F17 in pausa fino alla fine del nucleo.

1. **Prove**: CI che fallisce se mancano i test, oracolo del grafo, base di confronto con il genitore.
2. **Difetti che non cambiano le immagini di riferimento**, esito degli autotest, ordine di distruzione.
3. **Memoria per modo.**
4. **Correzioni d'immagine**, una alla volta.
5. **Ripresa di F17** sulla nuova base. Il secondo giro si decide sui risultati.

Il nucleo è di 25 ticket su 106 ([08-piano.md](08-piano.md)). Cinque sono declinati; gli altri non sono impegni.

## Decisioni

Prese il 2026-12-22: **D01** da `main` con F17 in pausa, **D15** un autotest mai eseguito dà FAIL. Rifiutate **D06**, **D07**, **D09** e **D12**. Il nucleo non ha altre scelte aperte: manca solo l'autorizzazione a implementare. Dettagli in [decisions.md](decisions.md).

## Limiti

- I difetti letti nel sorgente vanno confermati dal test rosso del loro ticket.
- 11 file su 610 sono stati letti in parte e 1 solo con strumenti ([04](04-copertura.md)).
- La profondità di campo di F17, in corso, è esclusa.
- Non è dimostrato tutto: l'elenco è in fondo al [registro](06-invarianti.md).
