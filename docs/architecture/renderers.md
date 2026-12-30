# Chi prepara e chi usa i dati dei renderer

> Analisi storica di `f46a669a`. Per la candidata attuale leggi la [review dei quattro interventi](simplification.md).

Seconda review di [Engine](engine.md), base `121a6351`. Il percorso analizzato va da [Engine::frame](../../src/app/engine.cpp) ai draw forward e al fallback indicizzato della visibilità. Include la preparazione della diffusione e del cammino casuale sotto la superficie. L’ordine dei pass, gli shader e i layout GPU restano quelli della base.

## Decisione

Il motore sceglie i moduli e coordina le fasi. Ogni produttore espone i dati del frame corrente. Prima dell’esecuzione del grafo [ForwardFrameInputs::bind](../../src/renderer/forward_frame_inputs.h) li controlla e chiede ai due renderer di aggiornare le proprie tabelle. Le texture transitorie di illuminazione diventano disponibili durante l’encoding e accompagnano esclusivamente il draw che le usa.

Il difetto architetturale iniziale era osservabile cambiando l’ordine di due operazioni. La preparazione della scena ripristinava il gate aperto. Il renderer mesh doveva sovrascriverlo. Se si perdeva la seconda scrittura, il percorso indicizzato opaco poteva disegnare anche senza overflow. L’ordine attuale della base era corretto. Rimangono dipendenze reali, ad esempio le mesh leggono i buffer appena preparati e la visibilità legge la capacità delle mesh.

| Classe | Responsabilità che conserva | Cosa ha ceduto o ricevuto | Cosa resta da valutare |
|---|---|---|---|
| [Engine](../../src/app/engine.cpp) | Sceglie vista, slot, dimensioni, moduli attivi, ordine di preparazione, compilazione, esecuzione e submission. | Una chiamata collega i produttori. Spariscono tre assegnazioni di indirizzi, il calcolo della proiezione per la diffusione e due setter della visibilità. | Compone ancora i bit di illuminazione, comunica la maschera di overflow e prepara il cammino casuale dopo le strutture di accelerazione RT. Prima di spostare una di queste regole bisogna conservare il momento in cui diventa nota. |
| [SceneRenderer](../../src/platform/metal/scene_renderer.cpp) | Possiede geometria, staging, costanti, tabelle forward, comandi indicizzati e fallback. | Completa DFG, sheen ed estensioni dopo lo staging. Il record GPU contiene anche i colori dei vertici. Lega il gate direttamente nella tabella di Draw build. Riceve le texture con il draw. | Il parametro `FrameConstants&` entra ed esce da `prepareFrame`. Il chiamante deve usare la versione completata solo dopo la chiamata. Il contatore di comandi serve ancora altri moduli. |
| [MeshRenderer](../../src/platform/metal/mesh_renderer.cpp) | Calcola candidati, capacità, overflow, Hi-Z e rasterizzazione in due fasi. | Espone il gate dello slot corrente. Aggiorna entrambe le tabelle temporali con un solo valore verificato. Spariscono la scrittura nel renderer della scena e il metodo vuoto `bindFrame`. | La fase A dipende ancora dalla scena per il fallback per classe di culling. Eliminare quella lettura perderebbe la via indicizzata. |
| [VisibilityRenderer](../../src/platform/metal/visibility_renderer.cpp) | Possiede le pose della vista, le costanti temporali, il resolve e i dati per la diffusione. | Riceve un solo valore `Frame` per dimensioni, slot, piano vicino, texture predefinite e sfondo. Deriva la proiezione dalle matrici già ricevute. Espone le due risorse temporali senza modificare scena o mesh. | La selezione delle varianti e l’allocazione dei readback sono ancora in `prepareFrame`. Le fasi di precompilazione e di esecuzione vanno confrontate prima di accorparle. |
| [DirectLightingPasses](../../src/platform/metal/direct_lighting_passes.cpp) | Possiede i parametri DI, il buffer della guida e la scelta delle pipeline servite. | Espone la coppia della guida e usa il record della scena già caricato. La guida assente usa i parametri DI anche nello slot 11. | Il riferimento alla visibilità resta mutabile per `importPoseHistory`, che crea o riusa una risorsa del grafo. Per restringerlo servirebbe chiarire chi dichiara quella risorsa per primo. |
| [ForwardFrameInputs](../../src/renderer/forward_frame_inputs.h) | Verifica e collega cinque indirizzi temporanei, con lo stesso codice sui renderer Metal e sulle tabelle di prova. | Nessun campo in Engine, nessuna allocazione GPU, nessun registro globale. Il costruttore privato impedisce al chiamante di consegnare un gruppo costruito a metà. | Una coppia valida ma di un frame precedente è indistinguibile dai soli indirizzi. L’ordine fra preparazione e collegamento resta un contratto di Engine. |

Cinque riferimenti diventano `const`. Mesh legge Scene, Visibility legge Scene e Mesh, DirectLighting legge Scene e Mesh. Il compilatore esclude le chiamate ai metodi di configurazione mutabili tramite questi riferimenti. Restano consentiti gli effetti dichiarati dai metodi `const`, fra cui encoding e conteggio dei comandi. I puntatori agli oggetti Metal mantengono le loro regole di durata.

## Contratto verificabile

| Quando | Dato e destinazione | Caso che distingue i percorsi |
|---|---|---|
| Dopo lo staging | DFG, sheen e indirizzo delle estensioni nelle costanti. Il record caricato aggiunge il flusso opzionale di colori. | Una riallocazione delle estensioni deve produrre il nuovo indirizzo anche per il test alpha. |
| Dopo la preparazione | Gate dello slot in `SB_DRAW_GATE` per il primo dispatch. Senza mesh si usa la parola costante 1. | Mesh attive senza overflow e mesh in overflow hanno lo stesso indirizzo di gate ma valori diversi scritti dalla GPU. |
| Nello stesso collegamento | Pose precedenti e dati temporali negli slot 7 e 8 della scena. Stesso indirizzo temporale nello slot 16 di entrambe le fasi mesh. | Scambiare la vista lasciando lo stesso slot deve cambiare il riferimento alle pose. |
| Con illuminazione diretta | Guida nello slot 11 e parametri nello slot 12. Il buffer allocato resta utilizzabile anche se la guida logica è temporaneamente inattiva. | Senza buffer, entrambi gli slot ricevono l’indirizzo dei parametri. L’assenza del produttore lascia gli slot inutilizzati. |
| Durante il fallback illuminato | Parametri nello slot 9 e tabella di quattro identificativi nello slot 10. Ordine sole, luce diretta, GI anteriore e GI posteriore. | Con GI posteriore dedicata, il quarto identificativo deve differire dal terzo. Ogni draw conserva la sua copia di 32 byte nel ring. |
| Secondo dispatch trasparente | Gate aperto, ICB, argomenti e contatori separati. | Anche a overflow opaco assente deve disegnare. Il successivo frame mesh deve sovrascrivere il gate aperto. |

Il controllo precede le scritture **del gruppo**. Gli upload dei produttori sono già avvenuti. I moduli sono scelti alla costruzione del motore. Un cambio a caldo dei moduli richiederebbe una verifica degli slot rimasti inutilizzati. Le texture lette dal grafo continuano a essere dichiarate prima dell’encoding. Il nuovo collegamento non sostituisce le barriere.

### Stato e semplificazioni

- L’indirizzo del gate opaco vive direttamente nella tabella di Draw build. Sparisce la copia persistente `drawGate_`.
- Sfondo, piano vicino e due tangenti sono dati della preparazione. Il piano vicino arriva dalla camera. Le due tangenti si ricavano solo con diffusione attiva, mantenendo la moltiplicazione della matrice senza jitter per l’inversa della vista.
- Prima della prima preparazione, le richieste di pipeline includono anche la variante senza diffusione. `params_` nasce a zero, la larghezza logica di Engine è sempre positiva e il cambio banco conserva questa informazione. Ciò rende superfluo il flag `subsurfaceAllowed_`. Un percorso con larghezza zero invaliderebbe la premessa.
- `subsurfaceKey()` determina sia la chiave del grafo sia la specializzazione richiesta. In assenza di accumulo si scarta lo storico della sola vista attiva.
- L’alternativa di passare tutti gli indirizzi a `SceneRenderer::prepareFrame` richiederebbe dati prodotti più tardi. Lasciare cinque setter su un oggetto condiviso manterrebbe il problema dell’ordine. Le texture del draw hanno invece una durata diversa e restano separate.

## Otto assi di review

| Asse | Evidenza | Valutazione e limite |
|---|---|---|
| Riduzione utile | La preparazione della visibilità passa da dieci a cinque parametri. Scompare un’inversione della vista nei frame senza diffusione. | Migliora il percorso del chiamante. Il totale cresce di 14 decisioni e 2 punti cognitivi. La nuova validazione ha un costo esplicito. |
| Duplicazione | Un solo calcolo della chiave subsurface. L’indirizzo delle estensioni viene completato dalla scena e riusato. | I dati di binding hanno un punto di collegamento. Restano le dichiarazioni dei pass e i controlli indipendenti sugli shader. |
| Stato minimo | Scompaiono il gate memorizzato, lo sfondo persistente, tre scalari di proiezione e il flag della prima preparazione. | Le due tabelle mesh e le copie in volo restano necessarie. Il risultato è una riduzione locale. |
| Leggibilità | Campi nominati per aree attive e allocate. Il percorso della diffusione mostra separatamente assenza, diffusione, cammino e accumulo. | La lettura indipendente deve ancora verificare il caso DI senza guida e il secondo ICB. |
| Architettura e API | Cinque riferimenti `const`, cinque setter incrociati e due setter di visibilità rimossi. | L’accoppiamento statico di Engine resta 172. Il vantaggio verificato è la riduzione delle operazioni mutabili consentite. |
| Verificabilità | I [test portabili](../../tests/test_forward_frame_inputs.cpp) esercitano l’operazione di produzione con 256 combinazioni e una sequenza su due frame. | I controlli testuali residui in [test_visibility_feature_union](../../tests/test_visibility_feature_union.cpp) coprono il collegamento al backend. |
| Evidenze | Otto mutazioni isolate rilevate. Confronti CPU sui record e sulla preparazione subsurface. Build host protetta e suite portabile. | La validazione Metal e il confronto delle immagini richiedono il coordinatore. |
| Efficienza del lavoro | Per cambiare la regola di accoppiamento bastano il test portabile e la ricompilazione dei consumatori. | Sono aumentate di cinque le dipendenze di include stimate. Nessuna misura di velocità del renderer. |

Le valutazioni sono riscontri dell’autore. Restano da assegnare i giudizi indipendenti di comportamento e progetto con obiettivo 9/10 su ogni asse.

## Misure e prove

Confronto tramite `./phosphor quality diff --base 121a6351 --head HEAD`. Il primo verde è `a7ee1f19`. La CLI riporta una firma cambiata come rimozione e aggiunta. Per la visibilità va considerata anche la nuova funzione privata.

| Misura | Base | Primo verde | Risultato |
|---|---:|---:|---:|
| Engine::frame, ciclomatica / cognitiva | 206 / 252 | 206 / 252 | 205 / 251 |
| Engine::frame, fan-out | 279 | 280 | 277 |
| SceneRenderer::prepareFrame, ciclomatica / cognitiva | 36 / 44 | 36 / 44 | 36 / 44 |
| MeshRenderer::prepareFrame, ciclomatica / cognitiva | 58 / 97 | 58 / 97 | 58 / 97 |
| VisibilityRenderer::prepareFrame, ciclomatica / cognitiva | 92 / 126 | 92 / 126 | 80 / 96 |
| VisibilityRenderer::prepareSubsurface, ciclomatica / cognitiva | — | — | 12 / 17 |
| DirectLightingPasses::Impl::prepare, ciclomatica / cognitiva | 67 / 69 | 66 / 68 | 66 / 68 |
| Decisioni totali | 14.887 | 14.905 | 14.901 |
| Cognitiva totale | 19.301 | 19.320 | 19.303 |
| Istruzioni totali | 42.878 | 42.899 | 42.894 |

Le prove locali riusano le espressioni C++ estratte da base e candidata con produttori simulati. Su 4.096 frame, quattro viste, dimensioni dispari, luci e modalità variabili coincidono byte degli upload, richieste delle texture e decisioni dello storico. Altri 256 casi confrontano le costanti lato chiamante e lato GPU, gli identificativi e gli slot di illuminazione. Sono campioni con risorse simulate. I test negativi distinguono una matrice diversa, un indirizzo precedente allo staging e una GI posteriore errata.

**Prima prova mancante.** Sulla stessa scena confrontare base e candidata con API e shader validation. Forzare l’overflow con due viste, poi ripetere senza overflow e con ICB trasparente. Confrontare immagini, ordine dei pass, contatori di comandi e indirizzi effettivi nei rispettivi slot. Verificare anche la prima attivazione della guida e la riallocazione delle pose. Gli indirizzi assoluti possono differire tra processi. Va confrontata l’identità della risorsa associata a ciascun ruolo.
