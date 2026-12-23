# Prove sul dispositivo già eseguite

Le schede dei singoli ticket, con revisioni e prove mancanti, stanno in [evidence](../evidence/README.md).

M5 Max, macOS 27.3, 22 dicembre 2026. «Prima» è la build senza il ticket. Le immagini di ogni fusione stanno in [manifest.json](manifest.json).

| Ticket | Prova | Prima | Dopo |
|---|---|---|---|
| 10 | errore del GI posteriore su lastre sottili | 99–100% | 5–7% (massimo 6,8%) |
| 18 | due viste contro una, errore relativo a frame 47 (rumore fra due semi: 0,078) | 0,325 | 0,053 |
| 18 | `f15_walk_clip_check` (una vista: non distingue le due build) | MET | MET, controllo negativo fallito come atteso |
| 21 | errore della penombra in movimento, Sponza 960×540 | 0,258 | 0,217 |
| 21 | `f10_quality` | — | superato |
| 23 | luce indiretta al centro della parete, sorgente lungo Z (errore statistico 1%) | −28% | entro +7% |
| 23 | 300 controlli GI | — | 300 PASS; con `--debug-gi-corrupt probe` FAIL |
| 24 | errore ReSTIR DI a frame 17 e 34 | 2,66 e 2,42 | 0,96 e 0,93 |
| 24 | 300 controlli di illuminazione | — | 300 PASS; con luce corrotta 300 FAIL |
| 24a | GI ReSTIR Cornell, 3 semi, frame 33–199: errore mediano per pixel relativo | 0,162, con picchi di 0,27 ogni 33 frame | 0,144, senza picchi |
| 24a | stessa prova: sfarfallio massimo dopo il frame 33 | 0,43 | 0,15 |
| 24a | 300 controlli GI con validazione API e shader | — | 300 PASS; con `--debug-gi-corrupt pdf` 300 FAIL |
| 25 | storia speculare della seconda vista dopo un salto | non si azzera | si azzera |
| 28 | energia media di vetro con rivestimento, sheen, entrambi (atteso 1) | 1,045 · 1,095 · 1,136 | 1,000 · 1,000 · 1,000 |
| 28a | mappe di direzione ruotate, strato contro materiale singolo, 5,76 Mpx: pixel diversi (rivestimento · anisotropia) | 1.569.923 · 1.588.408 | 2 · 1, di un livello su 255 |
| 32 | viste che vedono il taglio di camera a 120, 240, 360, 480 | una su due; a 240 entrambe | entrambe |
| 42 | controllo richiesto e mai eseguito | uscita 0 | uscita 1, `SELF-CHECK … FAIL` |
| 45 | frame su 32 in cui le storie AO e DI si azzerano, orologio dell'atmosfera in moto, scena ferma | 32 | 1 (il primo) |
| 40, passo 1 | barriera unica per frame, 8 casi × 20 ripetizioni, con e senza validazione | senza barriera 13–20 sbagliate su 20 | 0 su 20 |
| 60 | pixel diversi, con e senza overflow forzato, 5,76 Mpx | — | 0 e 0; con overflow forzato i passaggi tornano, senza spariscono |
| 60 | tempo GPU per frame, Sponza 1080p con luci complete, 4 coppie alternate (mediana; min–max) | 12,27 ms (12,26–12,31) | 12,12 ms (12,11–12,14) |
| 74e | perdite segnalate da `leaks --atExit` in tre esecuzioni (controllo non eseguito) | 0 | 0 |
| 20, 12 | `--debug-gpu-scene` e `--debug-meshlets` su 60 frame | — | PASS; con dati corrotti FAIL |
| 33 | `--report` in una cartella inesistente | — | uscita 1; cartella esistente: uscita 0 |
| tutti | `--debug-split-encoding`, `--debug-async-compute`, `--debug-graph-transients`, `--resize-every 20` con validazione API e shader | — | uscita 0 |
| 27, 86 | `f16_particle_check` (6 banchi), `f16_particle_collision_check` (4), `f16_particle_image_check` (3) | — | 13 su 13 passano; i 4 controlli falliscono come previsto |
| 86 | pool 600 frame e rimbalzo 256 frame, contro la build precedente | — | identici; con seme alterato l'immagine cambia |
| 97 | 14 banchi di `f16_decal_attach_check`, 189 immagini contro la build precedente | 14 passano | 14 passano, 189 identiche; il controllo fallisce |
| 88 | nuvole (4 casi) e overflow della trasparenza (8 casi) | — | 12 su 12 identici |
| 73a | BLEND e vetro con sole spento, CSM e RT, diretto e indicizzato | — | 12 su 12 identici; il controllo `visibility` cambia l'immagine |
| 84 | denoiser su lobi ed endpoint, con e senza `--lighting-denoise-energy` | — | 4 su 4 identici con `--pipeline-sync`. Senza, due casi cambiano: dipende dal frame in cui finisce la compilazione, il confronto non vale |
| 56 | DDGI con riflessioni, `--debug-lighting` acceso contro spento | 0 px | 0 px. La prova non distingue: su questa scena anche la build precedente dà 0; il difetto resta dedotto dal codice |
| 63 | storia del sole, griglia base con CSM e RT | — | identici; con storia alterata cambiano 25.374 px. Le scene di vetro non provano nulla: con CSM e con RT danno la stessa immagine, e le due di volume erano state rifiutate per opzioni non valide |
| 59 | riflessioni spente, sonde, SSR e RT × AO spenta, GTAO e RTAO × sonda assente, da file e catturata, più due casi a 8 campioni | — | 32 su 32 identici, 11 immagini distinte |
| 60a | overflow forzato con ReSTIR e CSM | uscita 1 | uscita 1, identici |
| 95a | scena `moving-sun`: ombre spente, CSM e RT, con e senza nebbia (7 casi), più 8 casi Cornell senza sole | — | 15 su 15 identici; ombre spente, CSM, RT e nebbia danno immagini diverse fra loro |
| 72 | 21 segnali di `--capture-linear-signal`, PNG, esportazione del riferimento (10 file) | — | tutti identici |
| 72 | righe e codice di uscita di 11 autocontrolli, 5 dei quali corrotti | — | uguali, a parte i millisecondi delle righe `RT`. Quattro corrotti e quello mai eseguito escono con 1. `light-x` esce con 0 prima e dopo: quella corruzione non viene vista |

## Prove recuperate il 23 dicembre 2026

Ogni controllo modifica una sola riga della build e6f50c8d e la confronta con la build intatta. La stessa scena ripetuta due volte dà sempre 0 pixel di differenza.

| Ticket | Che cosa rompe il controllo | Effetto visto |
|---|---|---|
| 12 | bianco al posto della normale mancante | 567.363 px |
| 20 | sfera di metà raggio nel culling | 54.842 px |
| 31 | residenza chiusa prima della scena | uscita 1 |
| 41 | dimensione dimezzata delle texture transitorie | uscita 1, «its placement has 12009472» |
| 48 | 65 decal invece di 64 | 1 avviso |
| 49 | spessore ignorato | 226.770 px |
| 58 | storia mai valida | 320.380 px |
| 59 | precomposizione tolta con SSR | 323.077 px |
| 60 | materiali con maschera trattati come opachi | 214.820 px |
| 60a | chiavi azzerate, con `--debug-lighting 1` | 31 righe `FAIL`, immagine uguale |
| 60a | ricevitori indicizzati non scritti | 427.445 px |
| 84 | soglia di profondità del denoiser raddoppiata | 9.486 px |
| 88 | luce delle nuvole tolta | 1.546.584 px |
| 90 | luce spostata di 0,5 | 4.850.186 px |
| 90a | toro spostato di 0,01 m | 388.353 px |
| 92 | passo di simulazione doppio | 129.110 px |
| 95 | uno scambio di storia perso | 95.318 px |
| 95a | una cascata in meno | 6.155 px |

Due controlli scritti nei ticket non potevano fallire. `CULL_ROUNDING = 1` (20) ingrandisce la sfera: nel culling non cambia l'immagine. Sposta però il volume delle sonde di una scena animata con DDGI, e lì non è ancora stato provato. Le chiavi azzerate (60a) non cambiano l'immagine: in un frame in overflow tutta la scena passa dal percorso indicizzato.

| Ticket | Prima contro dopo | Esito |
|---|---|---|
| 12 | scacchi, 5 catture HDR a 1080p | 0 px; trasmissione 0 contro 1: 412.315 px |
| 20 | otto banchi sul percorso mesh | 0 px |
| 32 | camera con stacco, MetalFX temporale: una vista; due viste | 0 px; 934.647 e 999.597 px nei frame dopo lo stacco, come atteso |
| 49 | `transmission-attenuation` con validazione API | 0 px |
| 53 | denoiser: `metalfx` prima, `custom` dopo, camera ferma e mossa | 0 px; denoiser spento 511.542 px |
| 53 | stanza di vetro, upscaler nativo e temporale | 0 px; maschera reattiva spenta 155.897 px |
| 53 | `tools/archive_check.sh` su e6f50c8d | tutti gli scenari eseguiti passano, quello di un altro sistema operativo è saltato |
| 57 | cielo, nebbia, nuvole | 0 px; 74.649.600 byte in meno a 1080p, come nel ticket |
| 58 | `--resize-every 4` con validazione API | 0 px |
| 60 | `--upscaler temporal` e `--tile-resolve` con validazione API | 0 px |
| 63 | sole in moto a 1080p, CSM e RT | 0 px; 66.355.200 byte in meno, come nel ticket |
| 70 | frame che ricompilano il grafo, 13 casi | uguali; con `--resize-every 10` se ne aggiungono 3 |
| 71 | valori del report, 16 casi, tempi esclusi | uguali salvo la memoria vista dal sistema e un'istanza in meno scartata nel banco 8 (306.311 contro 306.312). È compatibile con il margine del ticket 20, non isolato |
| 31 | giro degli otto banchi con validazione API, 200 frame, su fea36bd3 | uscita 0, nessun messaggio |
| 92 | un drawable perso ogni 7 frame | uscita 0, 60 frame misurati |

## Limiti

- **28.** Senza ray tracing la soglia (1,005) è rispettata da `lighting-2`: la fornace di RF28-2 passa da 1,92 a 1,0003, il peggiore degli altri casi da 1,83 a 1,0049. Era un doppio conteggio sulle silhouette, presente già prima del refactoring. Con RT il massimo resta 1,10, con 8.046 pixel sopra soglia; la media per sfera sta fra 0,953 e 1,0008. Serve la decisione 28-RT.
- **21.** Il riferimento è un solo campione rumoroso per pixel. Favorisce la build di prima, che resta comunque peggiore.
- **23.** Il riferimento Mitsuba è a 64 campioni; quello a 256 è stato interrotto.
- **24a.** La soglia del ticket sull'RMSE grezzo non regge alla lettera (30 frame peggiori oltre la differenza fra i semi, il peggiore di 0,37). Lo stesso criterio boccia anche due build identiche: circa 14 frame su 199. L'RMSE è dominato da pochi pixel molto luminosi, che ora durano finché non sono diluiti e non fino al limite d'età. Il riferimento Mitsuba è a 64 campioni. Serve la decisione 24a.
- **28a.** La soglia era 0 pixel; ne restavano 2 e 1, di un livello. `lighting-2` usa una sola formula e li porta a 0.
- **82.** La soglia era 0 pixel; ne cambiavano fino a 964 in `sheen-grid-point`, per arrotondamento. `lighting-2` li porta a 0. I tempi (RF82-2) non sono stati misurati.
- **56a.** Senza la direzione nella chiave la cache quasi triplicava l'errore delle scene chiuse (Cornell 1,43 → 4,30) e nessuna prova era stata registrata. `lighting-2` lo riporta sotto quello della build precedente: scarto massimo −0,030, contro +2,83 con 56a. Resta da misurare il costo in scene grandi.
