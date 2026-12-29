# Contraddittorio A · rilievi S1 e S2 di L01-L07

Revisione letta: `81d38a9ce6b9`. 25 rilievi: **0 confutati**, 14 confermati, 11 confermati con correzioni (di cui 2 con severità da abbassare). Le correzioni più importanti: il ticket 19 rompe un caso che oggi funziona, e la tabella di `03-problemi.md` chiama «malformati» file glTF validi.

Legenda delle prove: *rieseguito* = sonda lanciata in questa sessione; *letto* = verificato nel sorgente seguendo i chiamanti.

| Rilievo | Verdetto | Evidenza |
|---|---|---|
| L01-01 S1 | confermato | `reflection_passes.cpp:277-282` azzera, `:384` imposta solo in `add`; `engine.cpp:2173` richiama solo se cambia la chiave. Le versioni di grafo lette (GI, DI, ombre, denoiser) non crescono a ogni frame. Script rieseguito |
| L01-02 S2 | confermato | `frame_capture.cpp:16-26`, `engine.cpp:1897, 2824`; dopo la cattura si copia un solo texel |
| L01-03 S2 | severità errata: S3 | lavoro di fase dichiarato in corso (`launch_options.h:747, 756` rinvia a 07b). Resta reale la cattura etichettata male: `engine.cpp:2758` ricade su `f16CaptureSource`, che restituisce il colore |
| L01-04 S2 | confermato | `engine.cpp:1715` precede `:1784`; con passo fisso il tempo dipende dai drawable persi |
| L02-01 S2 | confermato | `launch_options.cpp:1076-1091, 1241-1264`; `engine.cpp:1060-1064` |
| L02-02 S2 | confermato | `engine.cpp:1236, 1257, 2283` |
| L02-03 S2 | confermato | `engine.cpp:1137-1139, 1266-1273`: controllo prima dello svuotamento, `exitCode_` invariato |
| L03-01 S2 | confermato con correzioni | `scene_store.cpp:1392, 1455`; sonda rieseguita (matrice errata, `verify=ok`); la raggiungibilità nella tabella è sbagliata |
| L03-02 S1 | confermato con correzioni | rieseguito sotto ASan: 4 casi in errore; tre sono file **validi** |
| L03-03 S1 | confermato | `gltf_loader.cpp:593` ignora `image.bits`; `texture_manager.cpp` legge 1 byte per canale |
| L03-04 S2 | confermato | rieseguito: `normalTex` = bianco; `lastError=''` senza scene |
| L03-07 S2 | confermato | `ecs.h:59` solo `assert`; `ecs.cpp:12-14` riciclo LIFO; sonda rieseguita; nessun chiamante attuale trovato |
| L04-01 S2 | confermato con correzioni | `barrier_plan.cpp:300-307`; enumerazione rieseguita; la spiegazione della copertura è falsa per la GI |
| L04-02 S2 | confermato | `render_graph.cpp:610` passa vite per posizione; un solo gruppo fuso nel motore |
| L04-03 S2 | confermato | `tbdr_passes.cpp:159-160`, `barrier_plan.cpp:175` |
| L04-04 S2 | confermato | rieseguito: `dispatch->none` e `dispatch->fragment` con `ok=1` |
| L05-01 S2 | confermato con correzioni | rieseguito, stessi numeri; un contratto del ticket è falso |
| L06-02 S2 | confermato | `visibility_renderer.h:253`, `visibility_renderer.cpp:439, 444`; modello rieseguito |
| L06-03 S2 | confermato con correzioni | `meshlet.metal:64`; vale solo per il percorso mesh |
| L07-01 S1 | confermato | `material_description_io.cpp:581-588` → `material_extension_pack.cpp:127` → `layer_resolve.h:125, 147`, `material_shading.h:690`: nessun limite |
| L07-02 S2 | confermato con correzioni | `material_shading.h:1228` prima di `:1240` e `:1254`; formula e valori rieseguiti; sonda non riproducibile come scritta |
| L07-03 S2 | confermato con correzioni | tabella rieseguita (1,364 e 0,462); stessa sonda |
| L07-04 S2 | severità errata: S3 | bozza; metà del caso è già un limite dichiarato |
| L07-05 S2 | confermato con correzioni | `restir_common.h:332`; la combinazione è dichiarata non composta |
| L07-06 S2 | confermato con correzioni | `material_shading.h:557-562, 573-582, 825, 997-1001`; il secondo punto è più stretto |

## Dettaglio delle correzioni

### L01-03 · severità
- Il parser F17 è stato integrato prima del consumatore, e i commenti di `launch_options.h` lo dicono. È sviluppo in corso, non un contratto rotto di una funzione consegnata.
- La parte che resta è la cattura: un'immagine HDR salvata come `post-bloom`. Il ticket 43 la risolve bene con la funzione totale sugli id.
- **Da cambiare:** S3 in `03-problemi.md`, con la sola cattura come difetto. La priorità P1 del ticket può restare.

### L03-01 · quando si manifesta
- La tabella dice «dati di scena». In `src/` nessun codice rimuove `HierarchyComponent` o `MotionComponent` da un'entità viva: lo fanno solo i test.
- **Da cambiare:** «latente, API ECS». La severità S2 regge con la definizione del report. Il ticket 13 è corretto.

### L03-02 · file validi, non malformati
- La tabella dice «glTF malformato». La scheda L03 dice il contrario, e ha ragione: le UV intere normalizzate e l'accessor senza `bufferView` sono ammessi da glTF 2.0. Solo il ciclo di nodi è un file non valido.
- La differenza conta: con «malformato» il rilievo sembra robustezza verso input ostili, mentre un esportatore comune basta a produrlo.
- **Da cambiare:** «glTF valido con UV intere o accessor senza bufferView; nodi ciclici se malformato».
- Il ticket 11 rifiuta gli accessor sparse, che sono validi. Il messaggio c'è, ma il limite va aggiunto al rapporto di supporto, non solo al log.

### L04-01 · la copertura della GI ha un'altra causa
- La scheda e il ticket 40 dicono che il lato `previous` è coperto dalla barriera di `next`, «perché lo stesso passo usa entrambi». Per la GI non è così.
- «DDGI radiance trace» (`gi_passes.cpp:133`) legge solo `previous` e viene **prima** di «DDGI irradiance and moments atlases», che scrive `next`. La barriera di `next` arriva quindi troppo tardi per il primo lettore.
- Oggi il trace è protetto da altre risorse: per esempio legge `stateRef`, import persistente e scritto, la cui barriera attende Dispatch prima di Dispatch.
- Conseguenza: la protezione è più fragile di quanto scritto. dipende da letture che non c'entrano con l'atlante. Se sparissero, l'hazard diventerebbe reale. Questo rafforza il ticket 40.
- **Da cambiare:** l'evidenza in L04-01 e nel ticket 40. Verificare che l'oracolo del ticket 05 contenga questo caso (non l'ho riletto): lettura di `previous` in un passo precedente alla scrittura di `next`.
- Le 933 transizioni scoperte su 2.567 confrontano coppie di grafi casuali **senza relazione**. Provano che la regola manca, non quanto spesso capiti nel motore. Va detto accanto al numero.

### L05-01 · il ticket 16 afferma un contratto falso
- Il ticket scrive che una risorsa oltre la pagina è già oggi sempre autonoma, «because its placement always failed». Fallisce sempre nell'heap creato **per lei**, non in uno vuoto più grande lasciato da un'altra.
- Controesempio eseguito con l'allocatore reale: un buffer da 158 MiB (`GPUShadowHistory` a 1080p) entra nell'heap vuoto da 190 MiB lasciato da `GPUDISurface`.
- Dopo la correzione quella risorsa diventa autonoma: cambia oggetto e aggiunge una voce di residenza. Non è un errore, ma il ticket lo esclude.
- `trimEmptyHeaps` recupera gli heap vuoti al cambio di bench e sotto pressione di memoria (`engine.cpp:1479, 1536`). Lo spreco dura fino a quel momento: la scheda non lo dice.
- **Da cambiare:** il contratto del ticket e la frase «the resource objects do not change». L'intervento B resta il più semplice.

### L06-03 · il ticket 19 rompe il percorso predefinito
- Il troncamento sta solo nei kernel meshlet. Il percorso `indexed`, predefinito (`launch_options.h:521`), disegna con `indexCount` (`gpu_scene.metal:203`) e mostra la mesh **intera** nel passaggio principale (dedotto dal sorgente, non osservato).
- `uploadMesh` costruisce sempre i meshlet, anche per `indexed` (`gpu_scene.cpp:65`). Il rifiuto proposto scatterebbe quindi anche lì: un file oggi disegnato correttamente non si caricherebbe più.
- Il ticket dichiara solo che «an asset that was drawn with holes is now refused». La regressione non è elencata.
- **Da cambiare nel ticket:** rifiutare solo quando il percorso mesh o visibility è attivo, per esempio con un limite passato insieme a `MeshletBuildOptions`; oppure dichiarare la perdita e farla decidere al proprietario. Aggiungere un test: 65.537 meshlet con `indexed` → accettato.
- **Da cambiare nel report:** «percorso mesh, mesh oltre 65.536 meshlet».

### L07-02 e L07-03 · la sonda non si compila con il comando indicato
- `L07-run.sh` si ferma con `clang++` di Xcode su questa macchina: `L07-metal-shim.h` definisce `thread` come macro vuota prima che `L07-energy.cpp` includa `<functional>`, e libc++ dichiara una classe con quel nome.
- Con `-include functional -include thread -include mutex -include vector -include cstdio` compila e riproduce i valori: 1,2516, 1,0666, 1,2568, 1,3640, 0,4623.
- La sonda usa le funzioni BSDF reali, ma la composizione di ambiente è trascritta. Ho confrontato la trascrizione con `material_shading.h:1185-1322`: corrisponde per base bianca non metallica, senza `--specular-ms`.
- **Da cambiare:** gli include nello script. Il ticket 06 trasforma la sonda in test e deve includere gli header standard prima dello shim.
- Il ticket 28 possiede i file dei chiamanti di `bsdfTransmissionEnvWeight` e di `bsdfThinGlassTransmitted` nel resolve. Copre anche la DI: il ticket 06, da cui dipende, sposta quel blocco di `restir_common.h` in `di_lobe.h`.

### L07-04 · severità
- Il caso volumetrico è già dichiarato: `volume.approximation` contiene `no_scattering` e il subsurface volumetrico `not_composed_with_other_diffuse_lobes` (`material_support.cpp`).
- Resta il caso sottile: peso `t·s` dentro la quota `1-t`, quindi nullo a t = 1. È una bozza Khronos, già segnata come approssimata.
- **Da cambiare:** S3, distinguendo i due casi. L'intervento A del ticket 29 è giusto: il difetto vero è `isExtensionRendered` che risponde sì.
- Dedotto: il ticket 28 applica `1-t` al lobo sottile anche nella luce diretta. A t = 1 lo scatter sottile sparisce pure da lì: il 28 deve dichiararlo.

### L07-05 · limite dichiarato, ma superato
- `material_support.cpp:112` dichiara `thin_composed_with_clearcoat_only`: ior, specular, film e sheen sul lobo sottile risultano già non composti. La scheda non lo cita qui; L07-08 segnala solo che il testo è vecchio per il resolve.
- Il difetto resta, perché il resolve ora li compone (`material_shading.h:1120`) e la DI no: i due percorsi divergono.
- **Da cambiare:** citare la dichiarazione. **Ordine dei ticket:** il 29 toglie quell'identificatore. Il passo 2 ha già «Stop if: ticket 28 is not merged», ma `blocked_by` è vuoto e la motivazione cita solo thin con trasmissione. Aggiungere 28 a `blocked_by` e la divergenza della DI alla motivazione.

### L07-06 · portata del secondo punto
- La seconda rotazione avviene solo se il materiale dello **stack** ha una trasformazione sul proprio slot normale, che lo stack non usa. Primo e terzo punto si manifestano invece con una trasformazione usata davvero.
- **Da cambiare:** scrivere la condizione. Il ticket 28a corregge tutti e tre i punti.

## Difetti mancati

Nessun nuovo S1 o S2 trovato. Tre osservazioni:
- **Pista esclusa · indici non multipli di 3.** `gltf_loader.cpp` non li controlla e `meshlet_builder.cpp:53` ha solo un `assert`. Una sonda ASan con `NDEBUG` su `MeshletBuilder::build` (13, 14, 3001 e 3002 indici) è pulita: il resto viene ignorato. Con RT, `acceleration_structures.cpp:282` rifiuta la geometria. Il file è comunque non valido. Il ticket 11 può aggiungere il controllo.
- **S4 · `mesh_renderer.cpp:663`.** Con `--debug-view hiz` la CPU riscrive a ogni frame l'unico buffer condiviso `hizViewParams_`, che la GPU può ancora leggere per i frame in volo. Con dimensioni costanti il contenuto è identico; a un ridimensionamento un frame può leggere valori nuovi. Solo diagnostica.
- **Classe di L01-01.** Ho cercato altri dati per frame decisi in `add`. In `reflection_passes.cpp:429` e `:451` i parametri dei campioni sono ricaricati alla dichiarazione, ma con gli stessi valori di `prepare`: solo caricamenti doppi. Il ticket 10 ne toglie due e non questi.

## Limiti

- Nessuna esecuzione GPU: L01-01, L06-02 e L07-01 restano da osservare sul dispositivo.
- Rieseguiti: `L01-gi-back-flag`, `L03-probe-gltf`, `L03-probe-matrix`, `L03-probe-ecs` (binari già compilati dalla revisione, sorgenti identici alle prove), `L04-hazard-enumeration` (solo 4000 grafi, 5 passi, una coda), `L04-contracts`, `L05-dedicated-heap`, `L05-heap-sequence`, `L06-bounds`, `L07-energy`, `L07-reciprocity`, `L07-coat-transmission`.
- Non rieseguiti: le sonde del parser (L02), la patch L04 e `L07-vndf`.
- La ricerca della classe di L01-01 è testuale e copre le funzioni `add*` di `src/platform/metal`.
- I ticket 05, 06 e 07 non sono stati riletti; degli altri ho letto le parti su contratti, soluzione e passi, non sempre fino in fondo. La ricerca di difetti mancati è stata mirata, non esaustiva.
