# Registro degli invarianti

107 proprietà. La prima lettera dell'identificatore è l'area che l'ha ricavata ([review](review/)). Le classi non si sommano: una prova sul modello non è una prova sul motore.

| Classe | Quante | Significato |
|---|---:|---|
| Falsa oggi | 34 | esiste un controesempio, spesso eseguito |
| Provata | 26 | Z3, argomento matematico o enumerazione completa del dominio dichiarato |
| Empirica | 26 | test, campionamento o misura statica |
| Dedotta | 21 | lettura del codice, senza prova eseguibile |

## False oggi

| Id | Proprietà | Dove | Stato della prova | Ticket |
|---|---|---|---|---|
| L01-I2 | Il grafo eseguito dipende solo da valori nella chiave | `engine.cpp:2147-2187` | **violato** per `guideValid` (L01-05) | [70](tickets/70-graph-key.md) |
| L01-I3 | I dati per frame non dipendono dalla ricompilazione | nessun punto | **violato** (L01-01), script con controllo negativo | [10](tickets/10-thin-gi-back-flag.md) |
| L01-I7 | Una cattura conserva i pixel del suo frame fino alla scrittura | nessun punto per il PNG | **violato** (L01-02) | [33](tickets/33-requested-outputs-exist.md) |
| L02-I1 | L'esito dipende solo dall'ultimo valore di ogni opzione | nessun punto | **violato** da cinque coppie (L02-01); con l'intervento A provato sul modello fino a 5 token | [15](tickets/15-option-implications.md) |
| L02-I3 | `tileResolve` e `adaptiveShading` si escludono e implicano `visibility` | esclusione dopo il ciclo; implicazione nel ciclo | esclusione valida; implicazione **violata** (L02-01) | [15](tickets/15-option-implications.md) |
| L02-I4 | Ogni rifiuto ha un testo non vuoto | nessun punto | **violato** una volta (L02-08) | [15](tickets/15-option-implications.md) |
| L02-I5 | Autotest richiesto ⇒ almeno un controllo eseguito, altrimenti FAIL | solo RT, `engine.cpp:1230-1232` | **violato** per GPU-scene, meshlet e visibility (L02-02) | [42](tickets/42-self-check-verdict.md) |
| L02-I6 | Uscita 0 ⇒ ogni file richiesto è completo | `writePng`, `writeHarvest` | **violato** (L02-03) | [33](tickets/33-requested-outputs-exist.md) |
| L02-I7 | `rendering.path` nomina il percorso eseguito | `engine.cpp:1060-1064` | **violato** (L02-01) | [15](tickets/15-option-implications.md) |
| L03-I2 | Dopo sync, la matrice GPU di una radice = `worldMatrix` | `setInstance` 1389 | **violato** (L03-01); con la correzione A vale nel modello finito | [13](tickets/13-world-matrix-ownership.md) |
| L03-I9 | `parent` indica la stessa entità per tutta la vita del figlio | nessun controllo | **violabile** (L03-07) | [30](tickets/30-ecs-contracts.md) |
| L04-I3 | Vite sovrapposte per render group ⇒ byte disgiunti | non imposto | falso (L04-02); vero con la patch | [40](tickets/40-graph-frame-barrier.md) |
| L04-I4 | Ogni coppia in conflitto nello stesso frame è ordinata | `buildBarrierPlan`, `buildQueueSyncs` | vero salvo L04-02 e L04-03 | [40](tickets/40-graph-frame-barrier.md) |
| L04-I5 | Ogni coppia in conflitto fra frame consecutivi è ordinata, anche al cambio di grafo | parziale | falso (L04-01); vero con la patch | [40](tickets/40-graph-frame-barrier.md) |
| L04-I7 | Gli stadi dichiarati sono possibili per il tipo di passo | non imposto | falso (L04-04) | [41](tickets/41-graph-declaration-contracts.md) |
| L05-I2 | Ogni heap creato da `place` contiene la richiesta che lo ha causato | `gpu_memory.cpp:86, 116` | **violato** (L05-01) | [16](tickets/16-dedicated-heap-placement.md) |
| L05-I6 | Ogni voce non finale ha un job che la completerà | `pipeline_cache.cpp` | **violato** (L05-02, L05-03) | [17](tickets/17-pipeline-reload-and-job-failure.md) |
| L06-I5 | Nessun vertice visibile è scartato dal frustum | `cull_math.h:136` | **falso in float32**, vedi L06-04 | [20](tickets/20-frustum-float32-margin.md) |
| L06-I7 | Una storia è letta solo dalla vista che l'ha scritta | per vista per Hi-Z e pose | **falso per la walk**, vedi L06-02 | [18](tickets/18-subsurface-history.md) |
| L07-I1 | Ogni indice di layer nel record GPU è minore del numero di materiali | non garantito per i nomi non risolti | falso (L07-01) | [14](tickets/14-layer-name-resolution.md) |
| L07-I6 | Resolve e DI danno la stessa BSDF per lo stesso materiale | nessun controllo generale trovato | falso (L07-02, L07-03, L07-05) | [28](tickets/28-lobe-energy.md) |
| L07-I7 | Stack con un layer a peso 1 = materiale diretto | commento `shaders/material_shading.h:497-499` | falso con trasformazioni UV (L07-06) | [28a](tickets/28a-layer-uv-rotation.md) |
| L08-I3 | L'accettazione temporale a scena ferma non dipende dalla distanza | assente | **falso oggi** (L08-02) | [21](tickets/21-sun-history-threshold.md) |
| L08-I4 | Il supporto dei raggi DDGI è l'intera sfera | `gi_common.h:33-38` | **falso oggi** (L08-05) | [23](tickets/23-ddgi-ray-support.md) |
| L08-I5 | Mappa − termine proprio = strati davanti al ricevitore | `shadows.metal:559` | **falso** con transform per slot (L08-03) | [22](tickets/22-receiver-own-uv-transform.md) |
| L09-I1 | Il peso della storia corrisponde alla lunghezza salvata | `denoise.metal:202-210` | **violato**, L09-01 | [25](tickets/25-specular-history.md) |
| L09-I2 | Vista stazionaria implica nessun cambio non osservato dall'ultima scrittura di quella vista | `reflection_passes.cpp:307-315` | **violato** con più viste, L09-02 | [25](tickets/25-specular-history.md) |
| L09-I3 | La walk riusa solo storia di stesso materiale e stessa vista | `subsurface_accumulate.metal:71-88` | **violato**, L09-03 e L06-02 | [18](tickets/18-subsurface-history.md) |
| L10-I7 | La trasmittanza solare è positiva per ogni punto di scena non occluso dal pianeta | nessun punto | **violato** sotto y ≈ -0,25 (L10-01) | [26](tickets/26-volume-below-ground.md) |
| L11-I7 | A ritmo costante `r`, le nascite dopo il tempo `t` sono `floor(r t)` | `emitter_table.cpp:156-158` | Vero solo a ritmo costante (L11-01) | [27](tickets/27-emission-phase.md) |
| L12-I1 | Ogni taglio scriptato azzera la storia del primo frame presentato dopo il taglio | `engine.cpp:1842` | violato con drawable assente o con più viste (dal sorgente) | [32](tickets/32-scripted-camera-cut.md) |
| L13-I1 | Due accessi in conflitto allo stesso byte sono ordinati, anche fra frame | `barrier_plan.cpp` | refutato per import persistenti, coppie e transitori nello stesso render encoder (L04-02); provato sul dominio per gli altri transitori | [40](tickets/40-graph-frame-barrier.md) |
| L14-I1 | Ogni bucket disegnato cade nella geometria caricata su GPU | Solo dall'ordine in `switchTestBench` | Violabile: controesempio CPU in `L14-runtime-mesh.cpp` | [31](tickets/31-runtime-geometry-guard.md) |
| L14-I2 | `worldMatrix` corrisponde alla TRS | Nessun punto; il loader glTF lo viola di proposito | Falso in generale | [90](tickets/90-transform-local-matrix.md) |

## Provate nel dominio dichiarato

| Id | Proprietà | Dove | Stato della prova |
|---|---|---|---|
| L04-I1 | L'ordine è topologico per ogni dipendenza viva | `compileOrder` | enumerato: 0 violazioni, 12.000 grafi |
| L04-I2 | Vite sovrapposte per posizione ⇒ byte disgiunti | `planAliasing` | enumerato: 0 violazioni |
| L06-I1 | Candidati ≤ Σ capacità × meshlet; limite ≤ capacità ⇒ nessun overflow | `meshlet_cull_reference.cpp:115`, `mesh_renderer.cpp:285` | Z3, passo induttivo; ipotesi: bucket e istanze coerenti |
| L06-I2 | L'impronta Hi-Z copre ogni pixel del rettangolo con meno di 4 texel per asse, fino a 8192 px | `meshlet_cull_math.h:236-245` | Z3 su bitvector |
| L06-I3 | L'ID di visibilità è iniettivo e mai zero sotto il limite | `visibility_math.h:12-15` | Z3 |
| L06-I4 | La scala della sfera maggiora la norma spettrale | `cull_math.h:103-115` | teorema di Gershgorin sui reali; float32 non dimostrato |
| L07-I2 | Con strati sopra il materiale, ambiente bianco → risposta ≤ 1 | ordine delle operazioni | formula corretta provata con Z3 su reali in [0,1]; quella attuale ha un controesempio (`L07-coat-transmission.py`) |
| L08-I1 | `HISTORY_VALID` ⇒ vista, luce ed epoca del record = correnti | `shadow_passes.cpp:392-426` | provato, enumerazione limitata |
| L10-I1 | Le righe OIT restano ordinate dal vicino al lontano, le vuote in fondo | `oitInsert`, `oit_rows.h:81` | provato (Z3, un passo, quindi ogni numero di frammenti) |
| L10-I2 | Il prodotto delle trasmittanze delle righe è quello dei frammenti | `oitMergeRows`, `:68` | provato (Z3, reali; l'arrotondamento a half è escluso) |
| L10-I3 | Ogni inserimento è esatto rispetto alle righe memorizzate; si perde solo l'ordine dentro una riga già fusa | `oitInsert` | provato (Z3) |
| L10-I4 | L'invio tutto da dietro o tutto da davanti è esatto per ogni numero di frammenti | `oitInsert` + ordinamento | provato (Z3); l'ordinamento per istanza non garantisce questa premessa fra triangoli |
| L10-I5 | Il segno di overflow equivale a «quattro righe già occupate» | `oit_rows.h:99-101` | provato (Z3) |
| L11-I1 | `survivors <= alive' <= capacity` | `particle_spawn` | Provato con Z3 per `survivors <= capacity <= 2^20` (`proofs/L11-order.py`) |
| L11-I2 | Ogni nascita valida scrive in `[survivors, alive')` | `particle_spawn` | Provato con Z3, stesso dominio |
| L11-I3 | La ricerca su `spawnFirst` trova l'emettitore che possiede la nascita | `particles.metal:128-132` | Esaustivo: tabelle fino a 5 emettitori con 0–3 nascite, 9558 casi; controllo con confronto stretto: 3756 errori |
| L11-I4 | Per `keyMin <= key <= keyMax`, `slice < 1024` | `particle_order_math.h:72-85` | Provato con Z3 su 32 bit; senza i limiti fallisce |
| L11-I5 | `slice` è monotona nella chiave | come sopra | Provato con Z3 |
| L11-I10 | Filtrare la maschera prima del ciclo equivale a filtrare le righe nel ciclo | `decalSlotMask`, `decalApply` | Esaustivo sul modello (L11-02) |
| L12-I4 | Righe OIT ordinate; pixel marcato implica quattro righe occupate, con z > 0 | `oit_rows.h:81-103` | provato sul modello |
| L13-I2 | Un intervallo del ring non si sovrappone a quelli dei frame in volo | `linear_ring.cpp:46` | 366.950 allocazioni, 0 violazioni; controllo negativo valido |
| L13-I3 | Blocchi TLSF disgiunti, allineati, struttura coerente | `tlsf_allocator.cpp` | 1.553.082 transizioni su 60.000 configurazioni (esplorazione non chiusa) e 160.000 operazioni casuali, 0 violazioni |
| L13-I4 | Dopo un frame acquisito la GPU coincide con lo specchio | `engine.cpp:1791`, `scene_store.cpp:2239-2243` | provato sul modello, 2 stati minimi; candidato senza bit refutato |
| L13-I6 | Ogni oggetto pipeline ha un proprietario ed è rilasciato una volta | `pipeline_registry.cpp` | provato fino a 9 eventi |
| L13-I8 | Half: andata e ritorno esatti sui valori normali | `lobe_guide_pack.h:88-110` | provato su 2³² ingressi e 2¹⁶ parole |
| L13-I9 | Vite, intervalli e parola di stato del denoise | casi `lifetime`, `ranges`, `denoise` della CLI | provati sull'espressione sorgente, con controlli validi |

## Empiriche

| Id | Proprietà | Dove | Stato della prova |
|---|---|---|---|
| L01-I4 | Una sync non inviata è seguita da un upload completo | `engine.cpp:1786-1800` | dedotto; test su device esistente non rieseguito |
| L03-I1 | Dopo sync, specchio = funzione dell'ECS (salvo delta trattenuti) | `verify` 2255 | testato (churn, fuzz); in parte autoreferenziale per i trattenuti |
| L03-I3 | Uno slot valido ha una sola entità viva della stessa incarnazione | `reconcile` 1597 | testato |
| L03-I5 | Bucket ordinati, regioni disgiunte | `verify` da 2435 | testato |
| L03-I6 | Ogni gruppo di estensione è posseduto o libero, una sola volta | `verifyPools` 2857 | testato |
| L03-I7 | Un frame non arrivato alla GPU è seguito da una copia intera | `engine.cpp:1791` | testato con controllo negativo |
| L03-I8 | L'insieme trattenuto si applica solo sotto un'unione coperta | `releaseHeld` 1849 | testato (fuzz); nessuna prova formale |
| L05-I1 | I blocchi TLSF coprono l'heap senza sovrapposizioni; due blocchi liberi non sono adiacenti; bitmap coerenti | `tlsf_allocator.cpp`, `validate()` | test casuali esistenti |
| L05-I3 | `head - tail <= capacity` e nessuna porzione attraversa la fine del ring | `linear_ring.cpp` | test esistenti |
| L05-I5 | Ogni indice di un job parallelo è eseguito una sola volta | `worker_pool.cpp:53` | dedotto, più test |
| L05-I7 | Un reload è servito solo se ogni voce ha un nuovo oggetto finale | `pipeline_registry.cpp:281-310` | dedotto, più test |
| L05-I10 | Lo scaler riceve il rilascio aggiuntivo solo se il ciclo interno è l'unico altro proprietario | `metalfx_lifetime.cpp` | empirico su 40.9 e 41.1 (documentazione del progetto, non ripetuto) |
| L06-I6 | Nessun vertice della sfera è più vicino della profondità usata dal test Hi-Z | `meshlet_cull_math.h:253` | empirico, 0 violazioni fino a 100 km |
| L07-I3 | f(V,L) = f(L,V) per base, anisotropo, film, sheen | `bsdf.h` | empirico, 200 000 coppie, scarto ≤ 4e-6 |
| L07-I4 | Il coat non è reciproco: usa F(V·Nc) come glTF (0,0997 contro 0,1482) | `bsdfCoatFresnel` | empirico; limite della specifica, non difetto |
| L07-I5 | La pdf VNDF integra a 1 sulla sfera | `bsdfAnisoVndfPdf` | empirico, 1,0000-1,0035 su sei casi |
| L08-I2 | M unito ≤ M destinazione + tetto; le proposte nulle contano | `restir_common.h:468-471` | dedotto, con test |
| L08-I6 | Una BLAS è liberata solo dopo l'ultimo frame che la legge | `rt_scene.cpp:181-186` | dedotto, con test |
| L09-I6 | Una storia sempre ferma è una media esatta fino al limite | `denoise.metal:204-208` | testato sul gemello CPU |
| L11-I6 | L'ordine è una permutazione stabile di `[0, alive)` | `particle_order.metal` | Dedotto; verificato in esecuzione dal riferimento |
| L11-I8 | Il primo accesso a un pool attende le letture mesh del frame precedente | fusione delle barriere | Osservato sul compilatore reale, implicito (L11-09) |
| L11-I9 | La maschera contiene ogni tile coperto dal box | `decal_math.h:130-192` | Testabile, non provato: 400 box per distanza a 1080p, nessun tile perso fino a 10 km dall'origine; a 100 km 86 tile persi su 105 232 (`proofs/L11-decal-rect.cpp`) |
| L12-I5 | `runParticleRig` equivale a `runParticleRigWith` senza opzioni | `particle_validation.cpp:693`, `:724` | coperto da test (non eseguito qui) |
| L13-I7 | `cullScaleBound` non è mai minore dell'allungamento massimo | `cull_math.h:103-115` | argomento di Gershgorin sui reali; empirico in float fra 2⁻⁴⁰ e 2³⁹. Sotto 2⁻⁷⁴ il limite è 0, a 2⁶⁴ è infinito |
| L14-I4 | Una modifica attraverso accesso mutabile raggiunge lo store al sync successivo | `scene/ecs.h`, `SceneStore::sync` | Coperto dai test esistenti, non rieseguiti qui |
| L14-I5 | `scene`, `renderer`, `rendergraph`, `pipeline` non raggiungono header Metal | Build portabile | Verificato sul grafo delle inclusioni |

## Dedotte dal sorgente

| Id | Proprietà | Dove | Stato della prova |
|---|---|---|---|
| L01-I1 | Uno slot si riusa solo dopo il completamento del suo frame | `metal_context.cpp:283-292` | dedotto dal sorgente |
| L01-I5 | La storia si pubblica solo dopo un submit | `engine.cpp:2296-2304` | dedotto dal sorgente |
| L01-I6 | Le pipeline nuove diventano visibili solo a inizio frame | `engine.cpp:1605` | non verificato qui dentro `PipelineCache` |
| L02-I2 | `post ⇒ visibility ⇒ geometryPath = Mesh` | `launch_options.cpp:1401-1426` | dedotto; confermato dalla sonda |
| L03-I4 | A ogni livello un nodo è accodato al più una volta, quindi la coda non supera gli slot | `transforms.metal`, `gpu_queue.h` | argomento: un nodo ha un solo antenato a distanza data; non modellato |
| L04-I6 | Un passo esegue lavoro in ogni stadio dichiarato | solo convenzione | ipotesi A1 del modello, non verificata |
| L05-I4 | Una risorsa è distrutta solo se `completedFrame >= afterFrame` e senza viste vive | `gpu_memory.cpp:408-424` | dedotto dal sorgente |
| L05-I8 | Descrittori diversi hanno stringa canonica diversa | `pipeline_key.cpp` | vale oggi; fragile (L05-13) |
| L05-I9 | Unione dichiarata pronta implica pipeline servite finali | `union_owner_readiness.h` | non provato: due elenchi (L05-05) |
| L07-I8 | La permutazione servita contiene i lobi richiesti, salvo la base contata | `feature_serve.h` | dedotto dal sorgente |
| L08-I7 | Un import letto e scambiato fra frame è ordinato solo se il pass tocca anche un import scritto | `barrier_plan.cpp:276-309` | dedotto; vero oggi, **implicito**: va dichiarato |
| L09-I4 | Riuso implica stessa vista, estensione, generazione ed epoca | `HistoryRegistry::begin` | dedotto |
| L09-I5 | Un frame senza drawable non consuma reset né cambi morbidi | `engine.cpp:1784-1800` | dedotto; tentativo di confutazione fallito |
| L09-I7 | MetalFX nativo non viene mai dichiarato senza qualifica | `metalfx_denoise.cpp:346-349` | dedotto |
| L10-I6 | Se le coppie superano i comandi dell'ICB, nessun comando disegna | `transparentOrderShort` | dedotto dal sorgente; testabile con `ocount` |
| L10-I8 | Lo storico si riusa solo nello stesso dominio di scena, vista e pipeline | `HistoryRegistry::begin` | imposto; per la nebbia è più stretto del necessario (L10-02) |
| L11-I11 | Un orfano muore al primo passo con dt > 0 | `particle_math.h:232-238` | Dedotto dal sorgente |
| L12-I2 | Un nome di scenario è accettato dalle opzioni se e solo se la fabbrica crea il banco corrispondente | `launch_options.cpp:717`, `testbench.cpp:66-74` | mantenuto a mano, non provato |
| L12-I3 | Ogni caricamento parte da un banco nuovo | `engine.cpp:1377-1413` | dedotto dal sorgente |
| L13-I5 | Una storia si riusa solo con stessa chiave e dopo una scrittura | `history_registry.cpp:16-34` | dedotto; irrilevanza della linea temporale provata |
| L14-I3 | La chiave del grafo contiene la versione di ogni modulo che dichiara risorse | Convenzione in `engine.cpp:2147-2172` | Letto, nessuna omissione trovata; non provato |

## Stato minimo: risultati

| Oggetto | Esito | Prova |
|---|---|---|
| Upload della scena dopo un frame perso | 2 stati, minimi: senza il bit un modello perde un delta. Il bit sparisce solo se si acquisisce prima di simulare ([44](tickets/44-acquire-before-simulate.md)) | `proofs/L13-scene-upload.json`, `L13-scene-upload-no-request.json` |
| Modello di storia della CLI | 4 stati, 2 bit, minimi | `./phosphor quality states` |
| `HistoryRegistry`: linea temporale | nessun esito la distingue nell'uso del prodotto ([58](tickets/58-history-timeline-and-ring.md)) | `proofs/L13-history-timeline.py` |
| `LinearRing::slotUsed_` | nessun esito lo distingue | `proofs/L13-allocators.cpp` |
| `stagedDone`, `bornPending` | derivabili dagli altri campi ([17](tickets/17-pipeline-reload-and-job-failure.md)) | `proofs/L13-pipeline-registry.cpp` |
| `marked` in `oitInsert` | derivabile dalle righe occupate, per z > 0 ([88](tickets/88-linked-test-oracles.md)) | `proofs/L12-oit-mark.py` |

Ridurre lo stato logico non autorizza da solo a cambiare la memoria: il profilo degli accessi in volo decide quante copie fisiche servono.

## Non dimostrato

- L'algebra completa dei reservoir ReSTIR e l'assenza di distorsione nei casi di riuso spaziale.
- L'ipotesi che ogni pass esegua lavoro negli stadi che dichiara (L04-I6): le prove sulle barriere dipendono da questa.
- La semantica reale delle barriere di coda Metal 4 nella variante proposta da D03: serve la prova sul dispositivo.
- Ogni proprietà in virgola mobile sotto matematica veloce: i calcoli di prova usano contratti più rigidi del compilatore MSL.
- La minimalità di `RtProxyTransitionCheck`, dei pacchetti di visibilità e delle code.
