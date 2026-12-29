# Contraddittorio B: S1 e S2 delle corsie L08–L14

Base: sorgente alla revisione 81d38a9ce6b9. Nessun S1 in queste corsie; 16 S2 esaminati. Tutti i fatti di base reggono: nessun rilievo è confutato. Due hanno severità errata, sette vanno corretti nel testo o nel ticket.

"Rieseguito" significa che ho ricompilato la prova contro il sorgente reale, o rilanciato il modello Python, e ho ottenuto l'esito dichiarato.

| Rilievo | Verdetto | Prova |
|---|---|---|
| L08-01 | confermato con correzioni (ticket 45) | `gi_passes.cpp:97-112`, `ddgi.metal:71`, `gi_common.h:53`, `shadow_passes.cpp:367-412`; reset dichiarato in F10-CONTRACT:107-111 e F12-CONTRACT:124-127,170 |
| L08-02 | confermato con correzioni (condizione) | `shadow_math.h:104-115`, `shadows.metal:689-706`; rieseguito: pavimento a 12 m, 6,2% accettato contro 100% senza jitter |
| L08-03 | confermato con correzioni (certezza) | `shadow_receiver_own.h:29,31,33` contro `shadows.metal:412-416` e `rt_intersections.metal:47-51` |
| L08-04 | confermato con correzioni (citazione, GI) | `restir_common.h:441,445,467`, `light_sampling.h:68-69`; rieseguito: M da 327 a 72 e 40, periodo 17 |
| L08-05 | confermato con correzioni (gate) | `gi_common.h:33-38`, `probe_grid.cpp:86-94`; rieseguito: calotta scoperta di 10,14° con 64 raggi, 5,07° con 256 |
| L09-01 | confermato | `denoise.metal:202-210`, `denoise_settings.cpp:96-103`; rieseguito, anche con la regola `ceil` del ticket 25: 13/7, 8,3% e 52 frame come dichiarato |
| L09-02 | confermato | `reflection_passes.cpp:307` contro `:311-312`, `denoise_passes.cpp:147-159`; rieseguito: 38.760 violazioni con 2-4 viste, 0 con epoca per vista |
| L09-03 | confermato | `subsurface_accumulate.metal:7-8` promette il rifiuto per materiale, `:80` verifica solo conteggio e profondità |
| L09-04 | confermato | `denoise_passes.cpp:142-144`, `engine.cpp:2073-2078` |
| L10-01 | confermato | `atmosphere_common.h:27,62-64`, chiamanti `fog.metal:72-73,87-88`, `clouds.metal:64-65`; modello float32 rieseguito: zero al 100% sotto −0,25 m |
| L10-02 | **severità errata**: S3 | `atmosphere_passes.cpp:93-99,168-180,254-261`; politica dichiarata |
| L11-01 | confermato (latente) | `emitter_table.cpp:155-159`; rieseguito: 90.016 nascite in un passo contro 16-17 attese |
| L12-01 | confermato con correzioni (portata) | `engine.cpp:1616-1645,1784-1844`, `atmosphere_passes.cpp:296` |
| L13-01 | confermato con correzioni (caso reale trovato) | `barrier_plan.cpp:276-308`; enumerazione rieseguita: 20, 364 e 5.280 grafi con violazione |
| L14-01 | confermato (latente) | `engine.cpp:1418-1419` contro `:1724`; rieseguito: indici [6,774) con 6 caricati |
| L14-02 | **severità errata**: S3 | `gltf_loader.cpp:265`, `scene_extract.cpp:53-55` |

## Correzioni

### L08-01 · il ticket 45 limita il ritardo solo se la causa dura
- **Che cosa non va.** Il test `rf.45.soft_cap_bounds_the_lag` promette un residuo di 0,100 dopo 8 frame con tetto 4. Vale se la causa morbida resta attiva per tutti gli 8 frame. Un cambio di un solo frame (luce spenta, oggetto teletrasportato) abbassa il tetto una volta; poi il conteggio risale a 5, 6, 7.
- **Prova.** Stessa media mobile, storia di 32 campioni: residuo 0,273 dopo 8 frame, 0,158 dopo 16, 0,085 dopo 32. Per DDGI l'isteresi torna al valore pieno (0,95) dal frame dopo: circa 14 frame per dimezzare l'errore e 58 per scendere al 5%.
- **Da cambiare.** Nel ticket 45: finestra morbida di più frame, oppure un numero di campioni ridotto che resta nel record; un test e un caso di RF45-2 con cambio istantaneo.
- **Da aggiungere al rilievo.** `ddgi.metal:71` azzera tutto lo stato del probe, offset compreso. Con moto continuo un probe che ha bisogno di spostarsi non completa mai la fuga.

### L08-02 · la condizione non è «ombre RT»
La tabella di `03-problemi.md` dice «opzione: ombre RT». Lo stesso passo temporale serve anche le CSM. La condizione vera è **ombre attive con jitter temporale**, che esiste solo con l'upscaler temporale pronto (`post_processor.cpp:332-336`). Senza jitter e a camera ferma il controllo accetta il 100%. La regola del ticket 21 (distanza dal piano) è corretta.

### L08-03 · certezza dichiarata in due modi, prova non conservata
`L08.md` e il ticket 22 dicono «provato su CPU», `03-problemi.md` dice «letto nel sorgente», e in `proofs/` non c'è il file. Va salvata la prova oppure abbassata la certezza. Il difetto è comunque evidente dal confronto dei tre file.

Ho cercato altre occorrenze nei campionamenti vicini: `rt_intersections.metal:99-111,162-174` trasforma già le uv dei vertici, `gi_common.h:141-148` e `reflection_probes.metal:26-30` applicano la trasformazione. Il ticket 22 non ne perde nessuna fra queste.

### L08-04 · una citazione sbagliata e GI non modellata
- **Citazione.** `L08.md` e la sezione Evidence del ticket 24 citano F11-CONTRACT:203 come ammissione della periodicità dell'età. Quella riga parla delle maschere STBN. Va tolta.
- **GI.** La prova riguarda solo DI. Senza età, il limite scritto nel ticket con C = 32 e un campione nuovo per frame è (32/33)^k: può restare il 29% della massa dopo 40 frame e il 4,6% dopo 100. Oggi il taglio è netto a 32.
- **Perché conta.** Il reservoir GI conserva la radianza secondaria (`restir_gi.metal:116-123`). Nel frame di reset quella radianza non contiene l'indiretto, perché `giIrradiance` restituisce 0 (`gi_common.h:53`, chiamata senza `currentAtlas` a `:182`). Senza età, i campioni registrati prima che DDGI converga pesano più a lungo.
- **Da cambiare.** Il passo 2 del ticket 24 richiede un modello GI proprio e un gate sulla convergenza dopo un reset. Il passo 1 (DI) può procedere da solo.
- **Entità.** L'errore relativo sale da circa 0,58 a 0,67 per un paio di frame ogni 17: S2 è il limite superiore.

### L08-05 · il gate RF23-1 può non vedere il difetto
- Una «piccola sorgente luminosa» emissiva dà zero prima e dopo la correzione: `ddgi.metal:57-59` sottrae l'emissione del primo segmento. Serve una superficie **illuminata e non emissiva**, o un'apertura sul cielo, dentro la calotta.
- Le due calotte valgono circa l'1,6% della sfera con 64 raggi. L'errore è grande solo per sorgenti concentrate sull'asse Z: va scritto nel rilievo.
- Il bilancio di spostamento del ticket 23 si azzera a ogni frame con moto finché il ticket 45 non arriva al passo 3 (D04 = B). Fino ad allora la garanzia «il probe si riattiva» vale solo a scena ferma: va dichiarato nel ticket 23.

### L10-02 · S3, non S2
Il comportamento è una politica dichiarata (`docs/research/2026-10-07-f14-temporal-controls.md:32-39`) e `03-problemi.md` lo riconosce. Non c'è un risultato sbagliato né un contratto rotto: ci sono rumore e una storia pagata senza beneficio. Il ticket 46, che è un esperimento, è adeguato. Quel documento va aggiornato: per le nuvole il reset descritto non avviene più.

### L12-01 · raggiungibile, ma con effetto limitato
- Non serve perdere il drawable. Con `--temporal-script --temporal-views 2` il taglio raggiunge solo la vista disegnata in quel frame. I salti dello script (circa 2,24 m e 3,74 m, ricalcolati a mano) stanno sotto l'euristica di 4 m che potrebbe recuperarli.
- Sono opzioni di prova, e le matrici precedenti restano corrette per vista: la riproiezione rimane valida. La severità è al confine con S3.
- Va corretta la condizione in `03-problemi.md`. Il ticket 32 copre entrambi i casi.

### L13-01 · un grafo del motore ricade nel caso
`L13.md` non stabilisce se il motore costruisca un grafo scoperto. Lo costruisce con `--debug-meshlets` e culling a due fasi:
1. «Meshlet check history» legge `Hi-Z history` allo stadio Blit (`mesh_renderer.cpp:539-545`): è il primo accesso.
2. La fase A la legge allo stadio Object (`:571`).
3. «Hi-Z final» la riscrive a Dispatch (`:640`).

La barriera fra frame nomina solo Blit. La lettura a Object è ordinata per caso: la barriera Dispatch → Object|Mesh di `graphFrame_` (`:570`) copre anche il Dispatch del frame precedente. Quindi nessun guasto oggi, ma la correttezza dipende da un'altra risorsa. Dedotto dal sorgente, senza dump del grafo.

**Da cambiare.** Aggiungere questo caso ai grafi reali del ticket 05. L'opzione B di D03 lo chiude; resta da misurare la semantica «encoder corrente e successivi» (passo 1 del ticket 40).

### L14-01 · dettaglio del ticket 31
La prova carica un piano (2 triangoli, 6 indici), non «un triangolo». La latenza è confermata: ogni `uploadMesh` sta in `gltf_loader.cpp` o nelle funzioni di preparazione dei banchi, e `update(dt, ecs)` non riceve `GpuScene`. L'unico banco che ne conserva il puntatore (`transparency_validation.cpp:1914`) lo usa solo per i materiali.

### L14-02 · S3, come dice il suo ticket
`03-problemi.md` e `L14.md` scrivono S2, il ticket 90 scrive S3. Il caricatore dichiara autorevole la matrice e l'unica lettura divergente trovata è la posizione della luce. Non ho trovato un chiamante di oggi con risultato errato. Allineare a S3.

## Difetti mancati

Nessun S1 o S2 nuovo dimostrato. Un difetto minore della stessa famiglia di L09-02 e L12-01:

- **Il reset dell'orologio raggiunge una sola vista** (S3, opzione `--temporal-views` ≥ 2). `engine.cpp:2049` mette `clockReset()` in `sf.reset`, vero per un frame. Il segnale speculare delle altre viste non riceve il reset: la sua chiave rigida non comprende l'orologio (`reflection_passes.cpp:305`). Riceve al più un cambio morbido, che oggi è a sua volta consumato da una vista sola. Il ticket 25 attenua il caso; per chiuderlo serve un'epoca di reset osservata per vista, come nel ticket 32. Dedotto dal sorgente.

## Limiti

- **Rieseguiti su CPU:** `L08-age-pulse`, `L08-probe-rays`, `L08-shadow-history`, `L09-history-length` (anche con `ceil`), `L09-soft-change-views`, `L09-sss-pack`, `L10-planet-precision`, `L11-emission`, `L11-emission-phase`, `L11-pool-barrier`, `L13-graph-exhaustive`, `L14-runtime-mesh`.
- `L14-runtime-mesh` è stato collegato lasciando irrisolti i simboli che la prova non usa; l'esito coincide con quello dichiarato.
- `L09-soft-change-views` e `L10-planet-precision` sono modelli trascritti: provano la regola, non il codice compilato.
- **Solo lettura:** L08-01, L08-03, L09-03, L09-04, L10-02, L12-01, L14-02 e il caso Hi-Z di L13-01.
- I residui di L08-01 e L08-04 (GI) sono calcoli su una media mobile o sulla formula del ticket, non sul kernel.
- Nessuna GPU: l'effetto visivo non è misurato per alcun rilievo.
- La ricerca dei limiti dichiarati in F15_HANDOFF, F16_HANDOFF e ROADMAP è stata fatta per parole chiave, non con una lettura integrale. La ricerca di difetti mancati si è limitata ai file aperti per questi 16 rilievi.
