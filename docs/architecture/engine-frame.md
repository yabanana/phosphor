# Engine e costo complessivo del frame

Ultima verifica della [serie di interventi](simplification.md). La base della serie è `35b0462f`, il codice finale è `cabb7055`. L'integrazione richiesta esclude la CI. L'accettazione indipendente e il collaudo Metal restano aperti.

## Cosa cambia per il chiamante

[Engine](../../src/app/engine.cpp) decide ancora quando sincronizzare, acquisire, preparare e inviare. Le dipendenze esplicite rimosse in quest'ultimo intervento sono `AsyncComputeProbe`, `CheckFrame`, `FrameObservation` e `matclass::Manifest`. È entrato [RenderView](../../src/renderer/render_view.h). La vista raccoglie i valori comuni a illuminazione, catture e controlli. Ha sia la proiezione con jitter nelle costanti raster sia quella senza jitter per lo storico. Le fasi del movimento non viaggiano più nelle copie della vista.

- [SceneRenderer](../../src/platform/metal/scene_renderer.cpp) usa le stesse fasi caricate sulla GPU per la tabella delle trasformazioni CPU. [SceneStore](../../src/renderer/scene_store.cpp) visita le radici animate e i figli effettivi per profondità. Ombre, emettitori e sonde leggono quella tabella. Prima potevano esserci tre ricostruzioni e tre vettori. Una tabella occupa 64 byte per slot. Una scena statica riusa la tabella finché i dati rilevanti restano invariati. Il cambio scena la svuota anche a parità di capacità.
- [RtProxyGeometry](../../src/renderer/rt_proxy.cpp) risponde a una domanda esistenziale durante il frame. La prima istanza protetta che usa una mesh semplificata richiede la promozione. Si evita la costruzione, l'ordinamento e la deduplicazione della lista. La lista completa serve al caricamento con manifest. Resta il secondo controllo di sicurezza prima dell'upload, anche in caso di reinvio.
- [CaptureSet](../../src/app/capture_set.cpp) decide se produrre il manifest alla prima scena non vuota, registra un solo tentativo anche se la scrittura fallisce e segnala l'assenza a fine esecuzione. Il controllo degli shader ricaricati viene eseguito anche dopo un errore di cattura. [SelfChecks](../../src/app/self_checks.cpp) sceglie i campioni RT e della guida allo stesso indice presentato.
- [GraphDebugPasses](../../src/platform/metal/graph_debug_passes.cpp) condivide il ciclo di lettura tra i controlli di aliasing e di calcolo asincrono. Le due verifiche hanno verdetti distinti. Lo slot precedente si ricava dagli invii effettivi di MetalContext. Il dato vale perché entrambi i controlli, se attivati, partecipano a tutti gli invii dal frame zero. Le acquisizioni fallite non avanzano l'indice. I contatori di scena hanno drenaggi intermedi e mantengono il proprio registro.

## Otto parametri

| Misura | Inizio serie | Base `47af5c0b` | Primo verde `543f5fdc` | Finale |
| --- | ---: | ---: | ---: | ---: |
| Decisioni complessive | 14888 | 14822 | 14812 | 14799 |
| Cognitiva complessiva | 19306 | 19185 | 19168 | 19171 |
| Istruzioni complessive | 42845 | 42662 | 42657 | 42570 |
| Funzioni | 4182 | 4172 | 4176 | 4157 |
| Relazioni di include | 1948 | 1984 | 1982 | 1986 |
| Engine, campi / metodi / accoppiamento | 105 / 81 / 177 | 88 / 66 / 152 | 88 / 66 / 152 | 86 / 66 / 149 |
| frame, ciclomatica / cognitiva | 226 / 269 | 105 / 121 | 103 / 117 | 95 / 110 |
| frame, annidamento / fan-out / collaboratori | 4 / 288 / 72 | 3 / 195 / 54 | 3 / 195 / 55 | 3 / 181 / 50 |
| frame, istruzioni | 487 | 303 | 297 | 265 |
| Stessi 38 file di produzione, decisioni / cognitiva / istruzioni | 3610 / 4815 / 11161 | 3467 / 4621 / 10777 | 3457 / 4604 / 10772 | 3444 / 4607 / 10685 |

1. **Riduzione utile.** Rispetto alla base dell'ultimo intervento scendono di 23 le decisioni, di 14 la cognitiva e di 92 le istruzioni. Il beneficio è concentrato. Escludendo per ciascuna metrica i due file con maggior risparmio, il resto aumenta rispettivamente di 8, 20 e 15. Il primo verde aveva una cognitiva inferiore di 3 punti al risultato finale.
2. **Duplicazione.** Una tabella di trasformazioni, un criterio di protezione dei materiali e una regola per gli slot diagnostici. Un solo costruttore delle tabelle di argomenti con etichetta sostituisce le copie equivalenti. Restano distinti i casi con contratti d'errore diversi.
3. **Stato minimo.** Gli invii mancati non occupano slot. Un cambio della matrice locale di un figlio invalida la tabella anche se la radice è ferma. Una radice animata e una radice statica possono produrre zero delta ma richiedere matrici diverse. Nessuna prova di minimalità globale.
4. **Leggibilità.** Il chiamante ha 38 istruzioni in meno, ma resta lungo. La review indipendente deve poter ricostruire il caso di riuso dello slot dopo una perdita e un cambio scena.
5. **Architettura e API.** Diminuiscono i tipi citati da Engine. Aumentano di due gli include complessivi rispetto alla base, senza cicli. La cognitiva di GraphDebugPasses cresce di 20 punti nel suo file e cala di 11 in quello asincrono. La concentrazione dei controlli ha un costo locale. Su arm64 Engine passa da 8296 a 8288 byte e SceneRenderer da 1504 a 1536, esclusi i buffer dinamici.
6. **Verificabilità.** La prova [delle trasformazioni](../../tests/test_scene_store.cpp) confronta i byte con la visita indipendente in ampiezza, anche con una catena di profondità sette, rimozioni, espansione e moto. [La verifica RT](../../tests/test_rt_proxy.cpp) esplora 4608 combinazioni e [quella degli slot](../../tests/test_graph_debug_reference.cpp) confronta 8191 sequenze di acquisizioni e perdite con il vecchio registro, più il confine a 32 bit.
7. **Evidenze.** Le due build protette e i 2545 test CPU coprono il codice della candidata. Le prove registrate Metal usano la vista di produzione. Rimangono quattro avvisi statici sulla differenza dall'ultima base, fra cui il doppio accesso al conteggio delle mesh nel percorso diagnostico, due somiglianze negli encoder e un controllo testuale. Nessun dato di prestazione su GPU.
8. **Efficienza del lavoro.** Riutilizzati i confronti precedenti e la cache locale delle dipendenze. Un controllo testuale sull'ordine delle ombre ha rilevato la firma cambiata. Il simulatore ha evidenziato la dipendenza superflua fra MetalContext e le tabelle degli shader, ora isolate. Il saldo della serie è di 202 righe di produzione in meno e 1067 righe di test in più.

Per ripetere le misure usare `./phosphor quality architecture --head SHA` sulle quattro revisioni e `./phosphor quality review --base 47af5c0b --head HEAD --formal`. Per i test CPU abilitare lo sweep con `PHOSPHOR_DECAL_SWEEP_SEEDS=8`. La prima verifica su dispositivo riguarda scene con emettitori e sonde mobili, promozione RT durante una perdita, controlli asincroni e dei transienti simultanei, catture ed equivalenza visiva.
