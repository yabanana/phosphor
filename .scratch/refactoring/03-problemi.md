# Problemi verificati

167 rilievi: 4 S1, 33 S2, 93 S3, 37 S4. Ogni riga rimanda all'analisi completa (evidenza, garanzia, alternativa, controesempio) e al ticket che la risolve. «Nessun intervento» significa che il costo della modifica supera il beneficio dimostrato: il motivo è nel rapporto. Alcuni S2 descrivono lo stesso difetto visto da due aree: L04-01 e L13-01, L08-01 e L09-04.

**Severità.** S1: esito sbagliato o accesso non valido raggiungibile oggi. S2: difetto con condizione più stretta, latente, o contratto rotto. S3: complessità, duplicazione, costo. S4: residuo.
**Certezza.** *Eseguito*: riprodotto facendo girare codice reale su CPU. *Provato su modello*: Z3 o enumerazione. *Letto nel sorgente*: deduzione statica, da confermare con il test rosso del ticket. Nessun rilievo è confermato sul dispositivo.

## S1

| Rilievo | Problema | Quando si manifesta | Certezza | Ticket |
|---|---|---|---|---|
| [L01-01](review/L01.md) | Il termine GI posteriore dei materiali sottili vale solo nei frame che ricompilano il grafo | opzione: GI, riflessioni e materiale sottile | letto nel sorgente | [07](tickets/07-refactor-identity-baseline.md) [10](tickets/10-thin-gi-back-flag.md) |
| [L03-02](review/L03.md) | Gli accessor glTF sono letti senza controlli di tipo e di limiti | glTF validi (UV intere, accessor senza `bufferView`) o malformati | eseguito | [11](tickets/11-gltf-accessor-validation.md) |
| [L03-03](review/L03.md) | PNG a 16 bit caricati come se fossero a 8 bit | glTF con PNG a 16 bit | eseguito | [12](tickets/12-gltf-textures-and-errors.md) |
| [L07-01](review/L07.md) | Un nome di layer non risolto diventa una lettura GPU fuori dai limiti | `--material-overrides` | letto nel sorgente | [14](tickets/14-layer-name-resolution.md) |

## S2

| Rilievo | Problema | Quando si manifesta | Certezza | Ticket |
|---|---|---|---|---|
| [L01-02](review/L01.md) | La cattura PNG interattiva si perde se la finestra viene ridimensionata | uso interattivo | letto nel sorgente | [33](tickets/33-requested-outputs-exist.md) |
| [L01-04](review/L01.md) | La simulazione avanza prima di sapere se il frame esiste | drawable assente | letto nel sorgente | [44](tickets/44-acquire-before-simulate.md) [44a](tickets/44a-remove-frame-recovery.md) |
| [L02-01](review/L02.md) | L'esito dipende dall'ordine delle opzioni e il report può nominare un percorso non eseguito | ordine delle opzioni | eseguito | [15](tickets/15-option-implications.md) |
| [L02-02](review/L02.md) | Autotest e controlli negativi accettati ma mai eseguiti | opzioni di autotest | eseguito | [42](tickets/42-self-check-verdict.md) |
| [L02-03](review/L02.md) | Un report non scritto o troncato termina con uscita 0 | errore di scrittura | eseguito | [33](tickets/33-requested-outputs-exist.md) |
| [L03-01](review/L03.md) | Matrice mondo persa quando un'entità con matrice identità smette di essere figlia o radice con moto | latente, solo API ECS | eseguito | [13](tickets/13-world-matrix-ownership.md) |
| [L03-04](review/L03.md) | Errori di caricamento: ripieghi sbagliati, causa assente, scena già modificata | glTF incompleto | eseguito | [12](tickets/12-gltf-textures-and-errors.md) |
| [L03-07](review/L03.md) | Contratti ECS affidati al chiamante | latente | eseguito | [30](tickets/30-ecs-contracts.md) |
| [L04-01](review/L04.md) | Gli hazard fra frame sono dedotti per risorsa e dal solo grafo corrente | latente | provato su modello | [05](tickets/05-graph-hazard-oracle.md) [40](tickets/40-graph-frame-barrier.md) |
| [L04-02](review/L04.md) | Due transitori possono condividere byte dentro lo stesso render encoder | latente | provato su modello | [05](tickets/05-graph-hazard-oracle.md) [40](tickets/40-graph-frame-barrier.md) |
| [L04-03](review/L04.md) | La fusione accetta due passi che scrivono la stessa risorsa da shader | latente | provato su modello | [05](tickets/05-graph-hazard-oracle.md) [40](tickets/40-graph-frame-barrier.md) |
| [L04-04](review/L04.md) | Stadi assenti o impossibili sono accettati in silenzio | latente | eseguito | [41](tickets/41-graph-declaration-contracts.md) |
| [L05-01](review/L05.md) | Le risorse private più grandi di una pagina creano un heap che non le può contenere | opzione: DI, ombre o GI a 1080p | provato su modello | [16](tickets/16-dedicated-heap-placement.md) |
| [L06-02](review/L06.md) | La storia della walk di sottosuperficie è una sola per tutte le viste | opzione: più viste con walk RT | provato su modello | [18](tickets/18-subsurface-history.md) |
| [L06-03](review/L06.md) | Oltre 65.536 meshlet una mesh perde geometria in silenzio | percorso meshlet, mesh oltre 65.536 meshlet | letto nel sorgente | [19](tickets/19-meshlet-count-limit.md) |
| [L07-02](review/L07.md) | Coat e sheen non attenuano la luce trasmessa | materiale con coat o sheen e trasmissione | provato su modello | [06](tickets/06-bsdf-energy-harness.md) [28](tickets/28-lobe-energy.md) |
| [L07-03](review/L07.md) | Trasmissione e subsurface sottile: regole diverse e guadagno di energia | materiale con trasmissione e subsurface sottile | provato su modello | [06](tickets/06-bsdf-energy-harness.md) [28](tickets/28-lobe-energy.md) |
| [L07-05](review/L07.md) | Il lobo sottile posteriore della DI ignora ior, specular, film e sheen | opzione DI con materiale sottile | provato su modello | [06](tickets/06-bsdf-energy-harness.md) [28](tickets/28-lobe-energy.md) |
| [L07-06](review/L07.md) | Gli stack di layer applicano le trasformazioni UV in modo incoerente | layer con trasformazione UV | letto nel sorgente | [28a](tickets/28a-layer-uv-rotation.md) |
| [L08-01](review/L08.md) | Qualunque movimento azzera tutte le storie di sole, DDGI e GI | opzione, con scena in moto | letto nel sorgente | [45](tickets/45-motion-is-not-an-epoch.md) [45a](tickets/45a-local-motion.md) |
| [L08-02](review/L08.md) | Soglia assoluta di 2 cm: storia solare rifiutata a media distanza | ombre CSM o RT con jitter temporale | provato su modello | [21](tickets/21-sun-history-threshold.md) |
| [L08-03](review/L08.md) | Trasmittanza propria del ricevitore: ignora `KHR_texture_transform` per slot | opzione, con texture trasformate | letto nel sorgente | [22](tickets/22-receiver-own-uv-transform.md) |
| [L08-04](review/L08.md) | La storia ReSTIR scade su tutta l'immagine nello stesso frame | opzione: ReSTIR | provato su modello | [24](tickets/24-reservoir-age.md) [24a](tickets/24a-gi-reservoir-age.md) |
| [L08-05](review/L08.md) | I raggi DDGI non coprono mai i poli ±Z; i probe in spazi stretti restano spenti | opzione: DDGI | provato su modello | [23](tickets/23-ddgi-ray-support.md) |
| [L09-01](review/L09.md) | La lunghezza della storia speculare non è il suo peso: dopo il movimento la convergenza rallenta | opzione, dopo un movimento | eseguito | [25](tickets/25-specular-history.md) |
| [L09-02](review/L09.md) | Il cambio morbido è consumato da una sola vista | opzione: più viste | provato su modello | [25](tickets/25-specular-history.md) |
| [L09-03](review/L09.md) | La walk di sottosuperficie dichiara il rifiuto per materiale ma non lo esegue | opzione: walk RT | letto nel sorgente | [18](tickets/18-subsurface-history.md) |
| [L09-04](review/L09.md) | AO, DI e GI perdono la storia a ogni cambio, anche se il segnale non ne dipende | opzione, con scena in moto | letto nel sorgente | [45](tickets/45-motion-is-not-an-epoch.md) [45a](tickets/45a-local-motion.md) |
| [L10-01](review/L10.md) | Sotto y ≈ -0,25 m atmosfera e sole della nebbia diventano neri | camera o punti sotto il suolo | letto nel sorgente | [26](tickets/26-volume-below-ground.md) |
| [L11-01](review/L11.md) | Cambiare `rate` riscrive il passato dell'emettitore | API o interfaccia, cambio di `rate` | eseguito | [27](tickets/27-emission-phase.md) |
| [L12-01](review/L12.md) | Un taglio di camera scriptato si perde con più viste temporali o senza drawable | script di camera con più viste, o drawable assente | letto nel sorgente | [32](tickets/32-scripted-camera-cut.md) |
| [L13-01](review/L13.md) | Le barriere fra frame coprono solo il primo accesso di un import persistente | latente; coperto per caso anche in `--debug-meshlets` | provato su modello | [05](tickets/05-graph-hazard-oracle.md) [40](tickets/40-graph-frame-barrier.md) |
| [L14-01](review/L14.md) | Una mesh aggiunta dopo il caricamento viene disegnata oltre i buffer GPU | latente, API di scena | eseguito | [31](tickets/31-runtime-geometry-guard.md) |

## S3 e S4 per area

### Engine e orchestrazione · [L01](review/L01.md)

- **L01-03** S3 · Una cattura F17 senza produttore salva il colore HDR sotto un altro nome · [43](tickets/43-explicit-contradictions.md)
- **L01-05** S3 · La chiave del grafo è completa solo per convenzione · [70](tickets/70-graph-key.md)
- **L01-06** S4 · Una cattura lineare o un export azzera le statistiche per passo · [71](tickets/71-benchmark-recorder.md)
- **L01-07** S3 · L'inizio della misura è scritto tre volte e diverge · [71](tickets/71-benchmark-recorder.md)
- **L01-08** S3 · Misura, self-check e catture vivono dentro `Engine` · [71](tickets/71-benchmark-recorder.md) [72](tickets/72-self-checks-and-captures.md) [74](tickets/74-frame-renderer-split.md) [74a](tickets/74a-view-history.md)
- **L01-09** S3 · I test bloccano il testo di `Engine`, non il comportamento · [72](tickets/72-self-checks-and-captures.md)
- **L01-10** S3 · Attivazione della trasparenza F16 distribuita in `Engine` · [73](tickets/73-transparency-coordinator.md)
- **L01-11** S3 · Ambiente dichiarato deciso in più punti · [74](tickets/74-frame-renderer-split.md)
- **L01-12** S4 · Errori di scrittura che non cambiano il codice di uscita · [33](tickets/33-requested-outputs-exist.md)
- **L01-13** S4 · Residui minori · [74](tickets/74-frame-renderer-split.md) [74e](tickets/74e-destruction-order.md)

### Opzioni, configurazione, report · [L02](review/L02.md)

- **L02-04** S3 · Scelte esplicite annullate in silenzio · [43](tickets/43-explicit-contradictions.md)
- **L02-05** S3 · Un'opzione è descritta in più elenchi scritti a mano · [04](tickets/04-launch-options-parity-oracle.md) [76](tickets/76-option-table.md)
- **L02-06** S3 · Predicati e lettori numerici duplicati · [76](tickets/76-option-table.md)
- **L02-07** S3 · JSON composto a mano e valori non finiti mascherati · [47](tickets/47-json-non-finite.md) [47a](tickets/47a-report-readers-null.md)
- **L02-08** S4 · Testi d'errore vuoti, sovrascritti o incompleti · [15](tickets/15-option-implications.md)
- **L02-09** S3 · `LaunchOptions` attraversa i confini fra moduli · [77](tickets/77-options-out-of-core.md)
- **L02-10** S3 · Opzioni F17 accettate senza un consumatore · [43](tickets/43-explicit-contradictions.md)
- **L02-11** S4 · Codice morto · [55](tickets/55-scene-and-core-dead-code.md)
- **L02-12** S4 · Modello SoC dentro `phosphor_core` · [55](tickets/55-scene-and-core-dead-code.md)

### ECS, scena, caricamento · [L03](review/L03.md)

- **L03-05** S3 · Il record del materiale è composto in più punti, già divergenti · [78](tickets/78-material-record-composition.md)
- **L03-06** S3 · La politica di trattenuta F16 vive dentro lo specchio della scena · [79](tickets/79-hold-policy-module.md)
- **L03-08** S3 · Contatori incrementali derivabili · [79](tickets/79-hold-policy-module.md)
- **L03-09** S3 · `gpu_types.h` raccoglie l'ABI di tutti i sottosistemi · nessun intervento
- **L03-10** S3 · Luci: posizione e direzione da fonti diverse, gerarchia ignorata in silenzio · [90](tickets/90-transform-local-matrix.md)
- **L03-11** S4 · Codice e commenti superati · [55](tickets/55-scene-and-core-dead-code.md)
- **L03-12** S4 · Blocchi ripetuti nello store e nei buffer · [79](tickets/79-hold-policy-module.md)

### Render graph · [L04](review/L04.md)

- **L04-05** S3 · L'argomento di solidità di `BarrierPolicy::Minimal` è falso · [50](tickets/50-remove-graph-optimiser.md)
- **L04-06** S3 · L'ottimizzatore non si guadagna il posto nel prodotto e i suoi piani sono scaduti · [50](tickets/50-remove-graph-optimiser.md)
- **L04-07** S3 · Una scrittura senza lettura elimina il produttore precedente · [41](tickets/41-graph-declaration-contracts.md)
- **L04-08** S3 · `GraphKey`: 37 campi inizializzati per posizione · [70](tickets/70-graph-key.md)
- **L04-09** S3 · Il controllo di capienza dei placement è attivo solo con una variabile d'ambiente · [41](tickets/41-graph-declaration-contracts.md)
- **L04-10** S4 · Regole ripetute e stato inutilizzato · [50](tickets/50-remove-graph-optimiser.md)

### Memoria, thread, pipeline · [L05](review/L05.md)

- **L05-02** S3 · Un hot reload fallito lascia orfane le pipeline che stavano ancora compilando · [17](tickets/17-pipeline-reload-and-job-failure.md)
- **L05-03** S3 · Un'eccezione in un job di compilazione perde il completamento · [17](tickets/17-pipeline-reload-and-job-failure.md)
- **L05-04** S3 · L'isolamento di MetalFX in un processo figlio non si ripaga più · [52](tickets/52-remove-metalfx-isolated.md)
- **L05-05** S3 · La prontezza dell'unione riscrive l'elenco di pipeline dei proprietari · [61](tickets/61-owner-readiness-single-source.md)
- **L05-06** S3 · Il reloader osserva solo una parte degli ingressi e duplica le regole di build · [62](tickets/62-shader-dependencies-and-watch.md)
- **L05-07** S3 · WorkerPool e codifica divisa servono solo a un flag di debug · [51](tickets/51-remove-split-encoding.md)
- **L05-08** S3 · Regole di compilazione affidate a confronti sui nomi delle funzioni · nessun intervento
- **L05-09** S4 · Un gancio di test vive nello stato del registro di produzione · nessun intervento
- **L05-10** S4 · `requestBoth` perde il marcatore del colore dei vertici · [34](tickets/34-memory-and-pipeline-guards.md)
- **L05-11** S4 · `UploadRing::allocate` promette di non fallire · [34](tickets/34-memory-and-pipeline-guards.md)
- **L05-12** S4 · Alla chiusura vengono eseguite anche le compilazioni in coda · nessun intervento
- **L05-13** S4 · `RGBA32Uint` non ha un nome nella chiave di pipeline · [34](tickets/34-memory-and-pipeline-guards.md)
- **L05-14** S4 · Difetti minori di pulizia · [16](tickets/16-dedicated-heap-placement.md) [17](tickets/17-pipeline-reload-and-job-failure.md)

### Geometria e visibilità · [L06](review/L06.md)

- **L06-01** S3 · Il ramo di overflow è deciso dalla GPU ogni frame, ma la CPU può escluderlo prima · [60](tickets/60-geometry-conditional-work.md) [60a](tickets/60a-overflow-only-textures.md) [60b](tickets/60b-overflow-skip-as-parameter.md)
- **L06-04** S4 · Il frustum test non è conservativo in float32 · [20](tickets/20-frustum-float32-margin.md)
- **L06-05** S3 · Memoria di autodiagnosi allocata anche in prodotto · [60](tickets/60-geometry-conditional-work.md)
- **L06-06** S3 · I pass alpha ripetono tutto il culling anche senza materiali mascherati · [60](tickets/60-geometry-conditional-work.md)
- **L06-07** S3 · Varianti MSL copiate al posto di corpi condivisi · [65](tickets/65-geometry-residue.md)
- **L06-08** S3 · Il percorso mesh forward resta un terzo prodotto da mantenere · [65](tickets/65-geometry-residue.md) [65a](tickets/65a-mesh-forward-retirement.md)
- **L06-09** S3 · Moduli larghi con ordine di chiamata implicito · [85](tickets/85-renderer-frame-inputs.md) [85a](tickets/85a-subsurface-module.md)
- **L06-10** S4 · Il present senza post ignora lo sfondo dichiarato · [94](tickets/94-post-stage-contract.md)
- **L06-11** S4 · Residui e commenti che contraddicono il codice · [65](tickets/65-geometry-residue.md)

### Materiali · [L07](review/L07.md)

- **L07-04** S3 · KHR_materials_scatter perde il proprio lobo · [29](tickets/29-support-report-and-scatter.md)
- **L07-07** S3 · Lo storico della diffusione non distingue materiale e normale · [18](tickets/18-subsurface-history.md)
- **L07-08** S3 · Il rapporto di supporto descrive uno stato superato · [29](tickets/29-support-report-and-scatter.md)
- **L07-09** S3 · La composizione dei lobi è scritta in almeno cinque posti · [82](tickets/82-lobe-composition.md)
- **L07-10** S4 · Codice e stato senza consumatori · [56](tickets/56-lighting-dead-code.md) [56a](tickets/56a-lighting-residue.md)
- **L07-11** S3 · Modifiche agli shader non rilevate da build e ricaricamento · [62](tickets/62-shader-dependencies-and-watch.md)
- **L07-12** S4 · Valori glTF non validi mantenuti dopo l'avviso · [14](tickets/14-layer-name-resolution.md)

### Illuminazione, ombre, ray tracing · [L08](review/L08.md)

- **L08-06** S3 · Con `--shadows off` gira l'intera catena solare CSM · [95a](tickets/95a-sun-chain-when-shadows-are-off.md)
- **L08-07** S3 · Memoria per pixel allocata senza guardare la modalità · [95](tickets/95-memory-by-mode-and-view.md)
- **L08-08** S3 · Identità della storia salvata per pixel ma già garantita dall'epoca · [56a](tickets/56a-lighting-residue.md) [63](tickets/63-per-pixel-history-identity.md)
- **L08-09** S3 · La cache statica delle ombre non evita la geometria · [95b](tickets/95b-static-shadow-cache-decision.md)
- **L08-10** S3 · Lavoro CPU proporzionale alla scena a ogni frame · nessun intervento
- **L08-11** S3 · Gemelli CPU usati solo dai test · [56](tickets/56-lighting-dead-code.md)
- **L08-12** S3 · Cache di radianza: chiave direzionale inutile e ricerche sempre vuote in DDGI · [56](tickets/56-lighting-dead-code.md) [56a](tickets/56a-lighting-residue.md)
- **L08-13** S3 · La regola di copertura alpha è copiata circa 8 volte · [81](tickets/81-alpha-coverage-rule.md)
- **L08-14** S4 · Registro RT con stato e API senza uso · [56](tickets/56-lighting-dead-code.md) [56a](tickets/56a-lighting-residue.md)

### Riflessi, occlusione, storie, denoising · [L09](review/L09.md)

- **L09-05** S3 · Passi e upload che nessuno legge · [10](tickets/10-thin-gi-back-flag.md) [59](tickets/59-reflection-unread-passes.md)
- **L09-06** S3 · Il denoiser MetalFX nativo non è raggiungibile in produzione · [53](tickets/53-relocate-metalfx-denoised.md) [53b](tickets/53b-metalfx-denoised-tools.md)
- **L09-07** S3 · Catena F17: struttura pronta, nessun chiamante e due luoghi per l'esposizione · [94](tickets/94-post-stage-contract.md)
- **L09-08** S3 · Il denoiser provato dai test non è quello eseguito · [84](tickets/84-denoiser-shared-math.md)
- **L09-09** S3 · Tabelle argomenti moltiplicate senza bisogno · nessun intervento
- **L09-10** S4 · Residui minori · [59](tickets/59-reflection-unread-passes.md)

### Atmosfera, nebbia, trasparenza · [L10](review/L10.md)

- **L10-02** S3 · Con l'orologio in moto lo storico della nebbia viene azzerato a ogni frame · [46](tickets/46-fog-history.md)
- **L10-03** S3 · Sei fragment lit quasi identici · [83](tickets/83-lit-transparency-fragments.md)
- **L10-04** S3 · Quadratura celeste su CPU a ogni frame · [96b](tickets/96b-celestial-radiance-table.md)
- **L10-05** S3 · Lo stato «cloudFresh» è scritto e mai letto · [57](tickets/57-volume-unread-state.md)
- **L10-06** S3 · Contatori diagnostici sempre attivi e serializzanti · [57](tickets/57-volume-unread-state.md)
- **L10-07** S3 · Il disegno indicizzato rifà filtri utili solo a un'opzione di debug · nessun intervento
- **L10-08** S3 · TransparencyPasses è un oggetto con troppe responsabilità · [73a](tickets/73a-transparency-pipeline-selection.md)
- **L10-09** S3 · Controlli negativi dentro il percorso di prodotto · nessun intervento
- **L10-10** S3 · I test fissano il testo dei sorgenti · [83](tickets/83-lit-transparency-fragments.md)
- **L10-11** S3 · Tabella alias identità per le luci della nebbia · [57](tickets/57-volume-unread-state.md)
- **L10-12** S4 · Codice morto e parametri senza effetto · [57](tickets/57-volume-unread-state.md) [83](tickets/83-lit-transparency-fragments.md)
- **L10-13** S4 · Identità per cella ripetuta negli storici · nessun intervento
- **L10-14** S4 · Chiavi di impostazioni immutabili ricostruite a ogni frame · [57](tickets/57-volume-unread-state.md)
- **L10-15** S4 · Il rapporto sottostima il caso esatto dell'OIT · nessun intervento

### Particelle e decal · [L11](review/L11.md)

- **L11-02** S3 · Il filtro per istanza dei decal scorre tutte le righe su ogni pixel · [97](tickets/97-decal-row-filter.md)
- **L11-03** S3 · Il costo delle particelle non torna a zero dopo l'ultimo emettitore · nessun intervento
- **L11-04** S3 · L'ipotesi scartata della chiave di storia è ancora nel prodotto · [54](tickets/54-decal-dead-layers.md)
- **L11-05** S3 · Controlli negativi e aiuti di test dentro header e shader di prodotto · [54](tickets/54-decal-dead-layers.md)
- **L11-06** S3 · Kernel copiati e tenuti allineati da test testuali · [86](tickets/86-particle-kernels.md)
- **L11-07** S3 · Strato di regole dei siti decal rimasto vuoto · [54](tickets/54-decal-dead-layers.md)
- **L11-08** S3 · Un decal fuori campo può escludere per sempre uno visibile, senza avviso · [48](tickets/48-refusals-are-reported.md)
- **L11-09** S3 · La sincronizzazione dei due pool è corretta solo grazie alla fusione delle barriere · [40](tickets/40-graph-frame-barrier.md)
- **L11-10** S3 · Una decisione sugli emettitori ripetuta in quattro scansioni e quattro versioni · nessun intervento
- **L11-11** S4 · Stati e campi senza lettore · [54](tickets/54-decal-dead-layers.md)
- **L11-12** S4 · Tre inverse affini con tre guardie diverse · [54](tickets/54-decal-dead-layers.md)

### Banchi, test, strumenti · [L12](review/L12.md)

- **L12-02** S3 · 209 test fissano la grafia del sorgente e bloccano refactoring corretti · [02](tickets/02-source-text-test-support.md)
- **L12-03** S3 · In CI circa il 29% dei test registrati in locale sparisce senza errore · [01](tickets/01-ci-test-visibility.md)
- **L12-04** S3 · `TransparencyValidation` è un sottosistema dentro un banco · [03](tickets/03-scenario-contract-freeze.md) [75b](tickets/75b-transparency-bench-specification.md)
- **L12-05** S3 · Gli agganci di ticket allargano la classe base e il ciclo del motore · nessun intervento
- **L12-06** S3 · `core` e `renderer` dipendono dai banchi di prova; la scelta dello scenario è ripetuta · [03](tickets/03-scenario-contract-freeze.md) [75](tickets/75-scenario-catalogue.md) [75b](tickets/75b-transparency-bench-specification.md)
- **L12-07** S3 · Alcuni oracoli verificano soltanto la propria copia · [88](tickets/88-linked-test-oracles.md)
- **L12-08** S4 · `marked` in `oitInsert` è ridondante nel dominio documentato · [88](tickets/88-linked-test-oracles.md)
- **L12-09** S3 · Copie di supporto nei test e nei banchi · [02](tickets/02-source-text-test-support.md)
- **L12-10** S3 · Strumenti di fase senza stato dichiarato · [98](tickets/98-phase-tool-register.md)
- **L12-11** S4 · Residui nei banchi · [75](tickets/75-scenario-catalogue.md)
- **L12-12** S3 · Lettori PFM con regole diverse · [02a](tickets/02a-one-pfm-module.md)

### Metodi formali · [L13](review/L13.md)

- **L13-02** S3 · `HistoryRegistry` conserva una linea temporale che nessuno usa · [58](tickets/58-history-timeline-and-ring.md)
- **L13-03** S4 · Due booleani del registro delle pipeline sono derivabili · [17](tickets/17-pipeline-reload-and-job-failure.md)
- **L13-04** S4 · `slotUsed_` in `LinearRing` non cambia mai un esito · [58](tickets/58-history-timeline-and-ring.md)
- **L13-05** S4 · Le guardie contro NaN scritte come confronto negato non sono garantite in MSL · nessun intervento
- **L13-06** S4 · Una distanza di attenuazione sotto 61 µm diventa «nessuna attenuazione» · [49](tickets/49-numeric-contracts.md)
- **L13-07** S4 · L'emissione impacchettata può superare quella sommata · nessun intervento
- **L13-08** S4 · Un doppio rilascio in TLSF può liberare il blocco di un altro · nessun intervento

### Uso da parte dello sviluppatore · [L14](review/L14.md)

- **L14-02** S3 · `TransformComponent` ha due verità e la regola cambia con l'origine dell'entità · [90](tickets/90-transform-local-matrix.md) [90a](tickets/90a-migrate-transform-trs.md) [90b](tickets/90b-remove-transform-trs.md)
- **L14-03** S3 · Gli errori di costruzione della scena non dicono nulla · [48](tickets/48-refusals-are-reported.md) [91](tickets/91-scene-construction-api.md)
- **L14-04** S3 · `GpuScene` documenta un'interfaccia che non esiste più · [55](tickets/55-scene-and-core-dead-code.md)
- **L14-05** S3 · Il motore si costruisce solo da una riga di comando · [77](tickets/77-options-out-of-core.md)
- **L14-06** S3 · `TestBench` è insieme API di scena, banco di prova e canale di osservazione · [91](tickets/91-scene-construction-api.md)
- **L14-07** S3 · Ogni modulo di pass è collegato a mano in molti punti di `Engine` · [70](tickets/70-graph-key.md)
- **L14-08** S3 · Una feature di materiale richiede coerenza in molti punti e una raccolta su GPU · [93](tickets/93-extension-and-diagnosis-guide.md)
- **L14-09** S3 · Il contratto di `PostStage` vive in undici commenti (in sviluppo) · [94](tickets/94-post-stage-contract.md)
- **L14-10** S3 · I documenti pubblici non coprono API, stato F15-F16 e diagnosi · [93](tickets/93-extension-and-diagnosis-guide.md)
- **L14-11** S3 · Il ramo di hosting ha la forma giusta, ma eredita i limiti delle opzioni e del bench · [92](tickets/92-engine-step.md)
- **L14-12** S4 · `SceneStore` espone comandi di guasto nella stessa interfaccia del prodotto · nessun intervento

## Ipotesi esaminate e scartate

- **Un drawable mancante consuma i reset delle storie.** No: lo stato si aggiorna dopo l'acquisizione ([L09](review/L09.md)).
- **L'ordinamento OIT perde frammenti.** No: inserimento, trasmittanza e fusione sono provati per ogni numero di frammenti ([L10](review/L10.md)).
- **`HistoryRegistry` non è minimo.** Il nucleo lo è; è superflua solo la linea temporale ([L13](review/L13.md)).
- **Le 190 segnalazioni di funzioni passanti sono debito.** Quasi tutte sono il confine fra interfaccia e Metal.
- **Le segnalazioni di Clang-Tidy e dell'analizzatore.** Nessuna, riesaminata, è un difetto reale.
