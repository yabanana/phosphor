# Prove sul dispositivo già eseguite

M5 Max, macOS 27.3, 22 dicembre 2026. «Prima» è la build senza il ticket. Le immagini di ogni fusione stanno in [manifest.json](manifest.json).

| Ticket | Prova | Prima | Dopo |
|---|---|---|---|
| 10 | errore del GI posteriore su lastre sottili | 99–100% | 5–6% |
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
| 32 | viste che vedono il taglio di camera a 120, 240, 360, 480 | una su due | entrambe |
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
| 63 | storia del sole, griglia base con CSM e RT | — | identici; con storia alterata cambiano 25.374 px. Con vetro, CSM e RT: identici |
| 59 | riflessioni spente, sonde, SSR e RT × AO spenta, GTAO e RTAO × sonda assente, da file e catturata, più due casi a 8 campioni | — | 32 su 32 identici, 11 immagini distinte |
| 60a | overflow forzato con ReSTIR e CSM | uscita 1 | uscita 1, identici |
| 95a | scena `moving-sun`: ombre spente, CSM e RT, con e senza nebbia (7 casi), più 8 casi Cornell senza sole | — | 15 su 15 identici; ombre spente, CSM, RT e nebbia danno immagini diverse fra loro |
| 72 | 21 segnali di `--capture-linear-signal`, PNG, esportazione del riferimento (10 file) | — | tutti identici |
| 72 | righe e codice di uscita di 11 autocontrolli, 4 dei quali corrotti | — | uguali, a parte i millisecondi delle righe `RT`; i corrotti e quello mai eseguito escono con 1 |

## Limiti

- **28.** La soglia del ticket sul valore massimo (1,005) non è rispettata: 8 pixel isolati sulle silhouette arrivano a 1,92. Sono identici prima e dopo, quindi non dipendono dal ticket. È un difetto aperto. Con RT il massimo è 1,10 per il rumore di campionamento; la media è 1,001.
- **21.** Il riferimento è un solo campione rumoroso per pixel. Favorisce la build di prima, che resta comunque peggiore.
- **23.** Il riferimento Mitsuba è a 64 campioni; quello a 256 è stato interrotto.
- **24a.** La soglia del ticket sull'RMSE grezzo non regge alla lettera (frames rmse worse beyond spread 30 worst 0.37, rispetto alla differenza fra i semi): l'RMSE è dominato da pochi pixel molto luminosi, che ora durano finché non sono diluiti e non fino al limite d'età. Il riferimento Mitsuba è a 64 campioni.
- **28a.** La soglia era 0 pixel; ne restano 2 e 1, di un livello. Senza rotazione le coppie sono identiche, prima e dopo: lo scarto è arrotondamento del percorso ruotato.
