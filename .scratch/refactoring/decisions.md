# Decisioni

Una scheda per scelta. «Default» è ciò che vale finché manca la decisione del proprietario. Le schede con «Esito» sono decise dal proprietario e prevalgono su raccomandazione, default e testo dei ticket; le altre sono aperte. Nessuna scheda autorizza a implementare. I motivi tecnici completi stanno nei rilievi citati (`review/`).

## D01 — Quando eseguire il piano rispetto a F17

- **Contesto.** `phase/f17` è in sviluppo. I ticket F17 toccano `engine.cpp` e i suoi gate chiedono catture identiche a quelle congelate sul merge di F16, schema del report 14 e l'opzione `--debug-split-encoding`. Le correzioni d'immagine di R1 cambiano le catture di proposito.
- **Opzioni.** A: tutto dopo F17. B: subito prove, correzioni che non cambiano immagini e rimozioni che lasciano validi i gate F17; correzioni d'immagine e struttura dopo la chiusura dei gate F17. C: come B, ma le correzioni d'immagine entrano prima e la base di F17 si ricongela con l'elenco delle catture cambiate.
- **Raccomandazione.** **B.** Con C una regressione di F17 si confonderebbe con una correzione voluta. C conviene solo se F17 deve essere giudicata sulle immagini corrette.
- **Default.** Nulla parte senza autorizzazione.
- **Esito (2026-12-22).** **Refactoring da `main` (F16, `635f0134`); F17 in pausa** a `81d38a9ce6b9` fino alla fine del nucleo e del blocco di semplificazione ([11](11-riduzione.md)). Non è una delle opzioni A–C: nessun ticket del nucleo aspetta più i gate di F17, quindi anche le correzioni d'immagine entrano in sequenza. Alla ripresa F17 si aggiorna da `main`, rifà la base di confronto e riallinea i propri ticket. L'inizio del secondo giro si decide alla fine del nucleo.

## D02 — Geometria dopo il caricamento

- **Contesto.** Una mesh aggiunta dopo il caricamento viene disegnata oltre i buffer GPU (L14-01).
- **Opzioni.** A: geometria immutabile, errore esplicito. B: `commitGeometry()` che ricarica tutti i consumatori.
- **Raccomandazione.** **A** ora, **B** quando un editor ne ha bisogno. A costa un confronto e toglie un contratto falso.
- **Default.** Si applica A.

## D03 — Barriere fra frame consecutivi

- **Contesto.** Gli hazard fra frame sono dedotti risorsa per risorsa e lasciano casi scoperti (L04-01, L13-01).
- **Opzioni.** A: aggiungere i lettori mancanti. B: una barriera di inizio frame per coda.
- **Raccomandazione.** **B.** Elimina il calcolo per import e l'ipotesi che ogni import dichiari la propria identità fisica. Va confermata sul dispositivo la semantica «encoder corrente e successivi».
- **Default.** Il codice attuale resta; nei grafi esaminati non è stato dimostrato un guasto.
- **Esito (2026-12-22).** **B, se la misura la regge.** Prima la barriera si prova sulla GPU: con una sola ripetizione sbagliata, o un costo oltre il rumore, ci si ferma e si torna dal proprietario.

## D04 — Il movimento è un cambio di epoca?

- **Contesto.** Un oggetto in moto azzera a ogni frame le storie di sole, DI, GI e AO (L08-01, L09-04).
- **Opzioni.** A: ridurre le cause di reset non pertinenti. B: reset solo per scena, struttura, materiali e tagli; per il resto rifiuto locale.
- **Raccomandazione.** **A subito** (ticket 45), **poi B** (45a) dopo 21, 23 e 25. B cambia i contratti F10 e F12 e richiede un riferimento dinamico (07a) e una riduzione dei campioni che duri più frame: con un solo frame resta un residuo.
- **Default.** Si applica solo A, che non cambia il contratto dichiarato.
- **Esito (2026-12-22).** **A, poi B.** B (45a) si integra solo se l'errore cala contro un riferimento con oggetti in moto (07a).

## D05 — Storia della nebbia

- **Contesto.** Con l'orologio in moto la storia si azzera a ogni frame (L10-02).
- **Opzioni.** A: segnale di sole discontinuità, come per le nuvole. B: eliminare la storia e spendere il costo in campioni.
- **Raccomandazione.** **Esperimento**: vince la variante con errore minore a pari costo.
- **Default.** Comportamento attuale, dichiarato nei documenti.

## D06 — Acquisire il drawable prima di simulare

- **Contesto.** La simulazione avanza prima di sapere se il frame esisterà; ne nasce una famiglia di codice di recupero (L01-04, L12-01, L13).
- **Opzioni.** A: tenere l'ordine e correggere i singoli recuperi. B: acquisire, poi avanzare.
- **Raccomandazione.** **B.** Rende superflui il bit di copia intera, `dropUnsubmittedSync` e `rewindStep`. Input e tempo dei frame saltati si conservano fino al primo frame presentato, con un massimo. Con finestra nascosta la simulazione si ferma: è un cambio di contratto. Se si rifiuta, 44 e 44a decadono e restano 32 e i recuperi attuali.
- **Default.** Ordine attuale, con il taglio di camera reso persistente.
- **Esito (2026-12-22).** **Rifiutata: resta l'ordine attuale.** 44 e 44a sono declinati; 32 rende persistente il taglio di camera. Il resto di L01-04 è accettato.

## D07 — MetalFX in processo isolato

- **Contesto.** `--metalfx-mode isolated` usa 762 righe e il suo costo è già stato rifiutato (L05-04).
- **Opzioni.** A: conservarlo come diagnosi. B: rimuoverlo.
- **Raccomandazione.** **B.** La gestione del ciclo di vita in processo resta, con un criterio esplicito di rimozione.
- **Default.** Resta com'è.
- **Esito (2026-12-22).** **Resta MetalFX isolated.** 52 è declinato.

## D08 — Denoiser MetalFX nativo

**Esito (2026-12-22).** **B**: si toglie, opzione compresa.

- **Contesto.** È raggiungibile solo in diagnostica (L09-06).
- **Opzioni.** A: spostare fixture e diagnostica fuori dal prodotto. B: togliere anche l'opzione.
- **Raccomandazione.** **B** se la qualifica HDR non è pianificata, altrimenti **A**.
- **Default.** Resta com'è.

## D09 — Codifica divisa fra thread

- **Contesto.** `WorkerPool` e la codifica divisa servono a una sola opzione di debug (L05-07).
- **Opzioni.** A: conservare. B: rimuovere.
- **Raccomandazione.** **B.** Il motore codifica un frame con un solo command buffer; il codice si recupera da Git se una misura lo richiede.
- **Default.** Resta com'è.
- **Esito (2026-12-22).** **Resta la codifica divisa.** 51 è declinato.

## D10 — Pipeline gemelle per l'overflow

**Esito (2026-12-22).** **A, poi C**: il ramo si dichiara solo quando può servire, poi la maschera passa come parametro e le gemelle spariscono.

- **Contesto.** Le pipeline gemelle (889 righe, più 1.219 di test) esistono per una sola istruzione, che dipende da un valore messo in una costante di pipeline (L06-01).
- **Opzioni.** A: dichiarare il ramo solo quando il limite può essere superato. B: eliminare gemelle e garanzia. C: passare la maschera in un campo oggi libero di `GPUTemporalParams`; il pass resta, le gemelle no.
- **Raccomandazione.** **A subito, poi C.** C conserva la garanzia di non troncare la lista e toglie quasi tutto il codice dedicato. È emersa dal contraddittorio: gli shader modificati compilano, l'identità dell'immagine va provata sul dispositivo. Richiede D22 B.
- **Default.** Si applica A.

## D11 — Terzo percorso forward a mesh

**Esito (2026-12-22).** **B**: si ritira, dopo aver verificato chi lo usa nelle prove.

- **Contesto.** Il forward a mesh convive con quello indicizzato e con il percorso a visibilità (L06-08).
- **Opzioni.** A: conservarlo. B: ritirarlo dopo aver verificato chi lo usa nelle prove.
- **Raccomandazione.** **B**, previa verifica dei gate F6 che lo usano come riferimento.
- **Default.** Resta com'è.

## D12 — Ottimizzatore del render graph

- **Contesto.** Default spento, piani scaduti dal 2026-10-07, nessun margine sui grafi del prodotto (L04-06). I guadagni misurati sugli scenari sintetici restano nel registro OPT; rimuovendolo si perde la ricerca già pronta per OPT-4.15.
- **Opzioni.** A: spostarlo negli strumenti. B: rimuoverlo, con i risultati nel registro OPT.
- **Raccomandazione.** **B.** Gli scenari restano solo se servono come grafi di prova.
- **Default.** Resta com'è.
- **Esito (2026-12-22).** **Resta l'ottimizzatore.** 50 è declinato. 40 e 47a vanno riscritti prima di usarli, perché ne presuppongono la rimozione.

## D13 — Cache statica delle ombre

**Esito (2026-12-22).** **Misura, poi B** se non c’è un vantaggio ripetibile. Misurata: la cache è più lenta di 0,45–0,65 ms in tutte e quattro le scene ([opt-log](../../docs/opt-log.md)). **Si toglie**, ticket 95c.

- **Contesto.** Invia la geometria due volte (L08-09).
- **Opzioni.** A: saltare il pass statico quando è vuoto. B: rimuoverla.
- **Raccomandazione.** **Misura**, poi B salvo vantaggio ripetibile.
- **Default.** Resta opzionale.

## D14 — Opzioni in contraddizione

- **Contesto.** Alcune scelte esplicite sono annullate in silenzio (L02-04).
- **Opzioni.** A: rifiutare solo le contraddizioni fra valori espliciti. B: rifiutare anche ogni opzione inerte.
- **Raccomandazione.** **A**, dopo il censimento delle righe di comando esistenti.
- **Default.** Resta l'accettazione attuale.
- **Esito (2026-12-22).** **A.** Si rifiutano solo le contraddizioni fra valori scritti esplicitamente (ticket 43).

## D15 — Autotest richiesto e mai eseguito

- **Contesto.** Oggi esce con 0 (L02-02).
- **Opzioni.** A: zero controlli eseguiti significa FAIL. B: rifiutare nel parser.
- **Raccomandazione.** **A.**
- **Default.** Resta l'uscita attuale.
- **Esito (2026-12-22).** **A: zero controlli eseguiti significa FAIL.** 42 è confermato.

## D16 — Valori non finiti nel report

- **Contesto.** NaN e infinito diventano 0,0 (L02-07).
- **Opzioni.** A: `null`. B: errore di scrittura.
- **Raccomandazione.** **A**, dopo aver controllato i lettori.
- **Default.** Resta la conversione attuale.
- **Esito (2026-12-22).** **A.** `null`, dopo aver controllato i lettori del report.

## D17 — `KHR_materials_scatter`

- **Contesto.** Il lobo si perde ma risulta reso (L07-04).
- **Opzioni.** A: dichiararlo non reso. B: implementarlo nella quota trasmessa.
- **Raccomandazione.** **A** ora; B è una funzione nuova.
- **Default.** Si applica A.

## D18 — `TransformComponent` con la sola matrice

**Esito (2026-12-22).** **B**: resta la sola matrice locale; posizione, rotazione e scala restano come costruttore.

- **Contesto.** TRS e matrice possono divergere (L14-02, L03-10).
- **Opzioni.** A: funzioni di costruzione. B: solo la matrice locale.
- **Raccomandazione.** **B.** La matrice conserva taglio e riflessione; la TRS appartiene all'animazione del chiamante.
- **Default.** Si applica A. La rimozione della TRS da banchi e test (circa 600 punti) parte solo quando si ridisegna l'API della scena.

## D19 — Incorporare il motore

- **Contesto.** Il ramo `rea/host-embedding` parte da una base molto vecchia (L14-11).
- **Opzioni.** A: fondere il ramo. B: ricavare `Engine::step()` sul codice corrente e rimandare la C ABI.
- **Raccomandazione.** **B.** `step()` serve anche a separare ciclo e frame. Libreria condivisa e C ABI sono una funzione nuova: appartengono a F39–F41, non a questo piano.
- **Default.** Nessun lavoro sull'host.

## D20 — Limite di 64 decal

- **Contesto.** Un decal fuori campo può escluderne uno visibile (L11-08).
- **Opzioni.** A: avviso alla prima eccedenza. B: scarto per vista prima della selezione.
- **Raccomandazione.** **A.** B introduce comparse durante il movimento.
- **Default.** Si applica A.

## D21 — Campionamento VNDF per il lobo isotropo

- **Contesto.** Il contratto F13 prescrive la NDF; la simulazione CPU mostra varianza minore (L07).
- **Opzioni.** A: NDF. B: VNDF.
- **Raccomandazione.** **Esperimento**: B solo se l'errore cala e il tempo del passo non peggiora oltre il rumore.
- **Default.** NDF.

## D22 — Identità del testo AIR come gate

**Esito (2026-12-22).** **B**: garanzia = immagine identica al pixel, non testo compilato identico.

- **Contesto.** Il vincolo sui byte compilati impedisce di unire gli shader copiati (L08-13, L10-03, L11-06).
- **Opzioni.** A: conservarlo ovunque. B: sostituirlo con immagine identica e, dove serve, confronto dell'AIR come diagnosi.
- **Raccomandazione.** **B.** Il testo compilato non è un esito osservabile; l'immagine sì.
- **Default.** Le copie restano.

## D23 — Dove applicare l'esposizione in F17

- **Contesto.** La catena la applica prima, il tone map la applica dopo (L09-07).
- **Opzioni.** A: due percorsi. B: sempre prima, con catena vuota come caso normale.
- **Raccomandazione.** **B**, se l'identità con la catena spenta regge entro l'errore dichiarato.
- **Default.** Decide la fase F17.

## D24 — Strumenti di fase storici

- **Contesto.** f15 e f16 sono 306 file su 430 e l'83% delle righe in `tools/` (L12-10).
- **Opzioni.** A: registro permanente con stato e proprietario. B: un elenco scritto una volta e rimozione dei soli ritirati. 26 script sono già individuati.
- **Raccomandazione.** **B.** Un registro permanente sarebbe un altro file da tenere allineato.
- **Default.** Restano tutti.
- **Esito (2026-12-22).** **B: escono i 21 script** elencati in [prep/pulizia.md](prep/pulizia.md); 5 restano.

## D25 — Rilascio delle modifiche trattenute

- **Contesto.** Oggi un delta può uscire da solo o con l'insieme (L03-06).
- **Opzioni.** A: estrarre la politica senza cambiarla. B: un solo rilascio, tutto o niente.
- **Raccomandazione.** **A.** B allunga l'attesa di alcuni delta e va deciso su un prototipo.
- **Default.** Si applica A.
