# Preparazione del frame in Engine

> Analisi storica di `44d7ac3a`. Per la candidata attuale leggi la [review dei quattro interventi](simplification.md).

Terza review, a partire da `f46a669a`. Segue le analisi di [Engine](engine.md) e dei [renderer](renderers.md). Il chiamante è `Engine::step`. Quando manca il drawable, `frame` restituisce un risultato vuoto e il chiamante lascia fermi i contatori di presentazione. Su un frame inviato riceve il tempo di attesa e di compilazione del grafo. Rimangono osservabili anche immagini, guida temporale, metadati delle catture, errori e report.

## Responsabilità

| Operazione | Proprietario e motivo | Obbligo rimasto in Engine |
|---|---|---|
| Dimensione interna e risoluzione dinamica | [RenderResolution](../../src/renderer/render_resolution.h) possiede la scala corrente, le soglie del budget GPU, la precedenza dello script e il limite Hi-Z. | Alla prenotazione chiede l’estensione senza avanzare lo stato. Dopo l’acquisizione passa drawable, numero di presentazioni e accesso differito al tempo GPU. |
| Cielo della fixture e modalità del resolve | [SceneLighting](../../src/testbench/scene_lighting.cpp) traduce il catalogo e le opzioni fisse una volta dopo il parsing. Distingue il resolve locale da quello con composizione esterna. | Acquisisce il valore aggiornato dall’atmosfera e indica quando sono disponibili il composito e l’irradianza posteriore. |
| Illuminazione diretta | [DirectLightingPasses](../../src/platform/metal/direct_lighting_passes.cpp) conosce la validità della guida e il percorso subsurface attivo. Applica anche il controllo diagnostico che disabilita il contributo. | Coordina ombre e DI, osserva l’attivazione della guida e attribuisce le allocazioni al frame corretto. |
| Revisione delle luci | [SurfaceEpochs](../../src/renderer/surface_epochs.cpp) confronta una sola volta luci, ambiente e revisione della luce campionata. Restituisce la revisione della luce e conserva quella dell’intero segnale. | Chiama l’aggiornamento dopo DI e consegna alla GI il risultato della stessa chiamata. |
| Storia GI | [GiPasses](../../src/platform/metal/gi_passes.cpp) mantiene geometria, materiali, validità degli atlanti e continuità del cielo. | Passa ambiente e revisione senza installare prima uno stato nel renderer. |
| Riflessi | [ReflectionPasses](../../src/platform/metal/reflection_passes.cpp) riceve insieme revisione del segnale, colore del cielo e stato subsurface. La texture del guadagno resta un dato del grafo. | Legge la disponibilità nel momento d’uso. Una cattura può attendere le pipeline dopo la scelta dello sfondo. |
| Piano del frame | [Engine::prepareGraph](../../src/app/engine.cpp) raccoglie le versioni dopo la preparazione, decide il riuso e registra il costo. La dichiarazione e la compilazione leggono le dimensioni dalla chiave. | Conserva l’ordine dei pass e l’elenco esplicito dei produttori che possono invalidare il piano. I singoli pass restano responsabili delle proprie versioni. |

### Ordine da preservare

1. Pubblicare le pipeline disponibili, avanzare la scena e sincronizzare l’ECS. Il cielo dinamico viene aggiornato qui. Se l’acquisizione fallisce, conservare il recupero dei delta, delle particelle e dei tagli di camera. La risoluzione dinamica e le revisioni di superficie non avanzano.
2. Con il drawable disponibile, leggere le dimensioni, aggiornare la scala e preparare vista e dati GPU. La disponibilità dei riflessi per lo sfondo va controllata prima dell’eventuale esportazione del manifest, perché la pipeline della sonda può segnalare un errore.
3. Preparare le particelle illuminate con lo stesso ambiente del resto del frame. L’eventuale attesa richiesta dalla cattura lineare precede la preparazione dell’illuminazione. Conservare la seconda lettura della disponibilità dei riflessi dopo questa attesa. Una pipeline appena pubblicata può servire la composizione anche se lo sfondo era già stato scelto.
4. Preparare ombre, DI, revisioni, GI, riflessi, atmosfera e resolve. Completare binding, catture, vetro e trasparenza prima della chiave. La chiave rileva la disponibilità al momento della dichiarazione. La verifica del dispositivo deve coprire anche le pipeline asincrone.
5. Compilare solo a chiave diversa o esecutore invalido. Eseguire, inviare e pubblicare lo storico nello stesso ordine della base.

## Semplificazioni e controesempi

**Luci.** Con GI attiva i due vecchi confronti partivano da sequenze vuote. Per ogni frame acquisito ricevevano le stesse luci nello stesso ordine, lo stesso ambiente e la stessa revisione DI. Nessun caricamento di scena azzerava uno solo dei due confronti. Per induzione su questi aggiornamenti le revisioni coincidono. La candidata evita una seconda scansione, la costruzione del secondo vettore temporaneo e la conservazione del secondo vettore precedente. Se venisse introdotta una frequenza di aggiornamento autonoma per la GI, la premessa andrebbe riesaminata. Il solo movimento di un oggetto può cambiare il segnale di superficie lasciando ferma la revisione luminosa. Sostituire quest’ultima con la revisione composita sarebbe errato.

**Ambiente.** Uno scenario materiale poteva raggiungere il catalogo da quattro punti nello stesso frame. Ora il cielo fisso deriva dalle opzioni immutabili del processo. La precedenza è atmosfera, corpus, materiale, fixture analitica, nero. Un materiale con cielo nero può comunque richiedere il bit 16. L’export di `specular-environment` senza atmosfera conserva la differenza già descritta nella prima review. Per cambiare questo contratto serve una correzione separata. Il ricaricamento a caldo di opzioni o catalogo richiederebbe di ricostruire la configurazione.

**Risoluzione.** La scala parte da 1 senza post e dalla scala selezionata con post. Il parser abilita il post per le opzioni dinamiche e rifiuta il supersampling insieme a una risoluzione variabile. Lo script prevale sulla regolazione automatica per tutta l’esecuzione. Campionare il tempo GPU mentre è attivo aggiornava una scala mai utilizzata. Restano i confronti stretti con l’80% e il 110% del budget, la cadenza di 30 presentazioni, il passo di 1/16, l’arrotondamento per eccesso e il minimo di 32 pixel. Un’estensione oltre 8192 salta la prenotazione e viene rifiutata preparando il frame.

**Grafo.** L’estensione allocata è il massimo per asse fra drawable e rendering. L’uguaglianza delle due coppie implica l’uguaglianza dell’allocazione. Vale anche il confronto inverso fra chiave vecchia e nuova perché entrambe conservano le due coppie. Mantenere la sola allocazione perderebbe il passaggio da 1280×720 a 640×360 interni sullo stesso drawable. Il flag di resize segue il drawable. La riga diagnostica include anche variazioni della sola allocazione dopo il primo grafo. Restano i due campi di lavoro letti dalle decal prima della nuova acquisizione. Il controllo sulle dodici versioni opzionali ha una sola definizione, con dodici letture distinte. La riduzione testuale non equivale a dodici controlli runtime eliminati.

## Confronto sugli otto assi

| Asse | Risultato | Limite o controllo successivo |
|---|---|---|
| Riduzione utile | 26 decisioni e 39 punti cognitivi in meno sul totale statico. Una scansione in meno quando la GI è attiva. | Crescono di 5 le istruzioni stimate e di 90 le righe di prodotto. Nessuna conclusione sugli FPS. |
| Duplicazione | Un solo confronto delle luci, un solo ambiente per frame, una regola per le versioni opzionali. | Le revisioni geometriche di GI e superfici osservano insiemi diversi di modifiche. Restano separate. |
| Stato minimo | Eliminati il secondo storico delle luci, ambiente GI, cielo dei riflessi, due flag persistenti di subsurface e due dimensioni derivate nella chiave. | Si conservano cielo fisso e maschere del resolve calcolati all’avvio. Il risparmio è dimostrato per il contratto dato, senza rivendicare un minimo assoluto. |
| Leggibilità | Le fasi di illuminazione e scelta del grafo hanno ingressi e risultati espliciti. | Il ciclo comprende ancora controlli di camera, deformazione RT di prova e raccolta dei campioni. |
| Architettura e API | Quattro setter eliminati. I produttori ricevono i dati nella chiamata che li usa. L’API pubblica di Engine è invariata. | L’accoppiamento stimato della classe sale da 172 a 176. L’esposizione del tipo `ShadowPasses::Frame` e la conoscenza dei moduli restano costi reali. |
| Verificabilità | I [test di preparazione](../../tests/test_frame_preparation.cpp) usano il parser, il catalogo e le regole del prodotto. I [test di scena](../../tests/test_scene_store.cpp) distinguono le revisioni con ECS reale. | I controlli delle particelle conservano due verifiche testuali sull’ordine. La suite del denoiser ha rilevato una variazione del nome locale, ripristinato senza indebolire la verifica. |
| Evidenze | 512 combinazioni del resolve, 10 difetti isolati rilevati, confronti differenziali di dimensioni e chiave. | Mancano i giudizi indipendenti e la parità sul dispositivo. |
| Efficienza del lavoro | Le regole di scala e illuminazione sono verificabili senza lanciare il renderer. | Il numero di dipendenze di include cresce di 7. Restano da misurare i tempi di sviluppo e di esecuzione. |

### Misure statiche

Confronti con `./phosphor quality diff --base f46a669a --head ce2fc75e` e `./phosphor quality review --base f46a669a --head HEAD --formal`. Le firme cambiate sono state controllate su entrambi i lati. I totali comprendono gli helper, compresi `prepareLighting` e `prepareGraph`, con complessità ciclomatica rispettivamente 11 e 14.

| Misura | Base | Primo verde | Risultato |
|---|---:|---:|---:|
| Ciclomatica di frame | 205 | 172 | 145 |
| Cognitiva di frame | 251 | 199 | 172 |
| Fan-out di frame | 277 | 254 | 234 |
| Collaboratori di frame | 67 | 69 | 65 |
| Istruzioni di frame | 489 | 444 | 433 |
| Decisioni totali | 14.901 | 14.891 | 14.875 |
| Cognitiva totale | 19.303 | 19.277 | 19.264 |
| Istruzioni totali | 42.894 | 42.888 | 42.899 |

Il confronto locale sulle espressioni C++ estratte dalla base e dalla candidata copre 53.690 acquisizioni con relative prenotazioni. Un secondo confronto usa le chiavi e i rami di ricompilazione con moduli simulati, 4.096 combinazioni di presenza e 40 passaggi ciascuna. Si confrontano compilazioni, flag e messaggi di resize. Tre varianti errate divergono rispettivamente per versione GI, resize della sola allocazione e riuso a esecutore invalido. Queste prove non esercitano l’encoding Metal.

**Prima prova mancante.** Eseguire sul dispositivo la stessa sequenza sulla base e sulla candidata con GI, cambio banco, due viste, cattura lineare e pipeline asincrone. Affiancare casi con script di risoluzione, overflow, atmosfera e drawable perso. Confrontare immagini, revisioni, reset, frame di compilazione del grafo, flag e log di resize. Per la regolazione dinamica fissare gli stessi tempi GPU in ingresso prima di attribuire una divergenza alla logica di scala. Obiettivo di review indipendente 9/10 per ogni asse.
