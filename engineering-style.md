# Come scriviamo codice in Phosphor

**Scrivi la soluzione più semplice di cui sai dimostrare la correttezza.** Scegli il minimo stato sufficiente al contratto. Includi il lavoro dei chiamanti, del backend, degli shader e delle prove. Preferisci il codice che un collega può leggere in ordine e verificare in isolamento.

## Prima la proprietà

Per ogni distinzione che sopravvive al refactoring indica due ingressi o due storie che produrrebbero un risultato diverso. Per ogni controllo che elimini indica la prova che conserva la garanzia o l’invariante che rende impossibile il caso. Conta anche lo stato e le decisioni trasferite ai chiamanti. Evita soglie di righe come misura di correttezza.

1. Definisci dominio, precondizioni, esiti ed effetti visibili, compresi rifiuto e tentativo successivo. Scrivi l’invariante in una frase precisa o una formula.
2. Prova prima una funzione pura dei dati già disponibili. Per ogni dato persistente cerca due storie raggiungibili che, senza quel dato, porterebbero alla stessa rappresentazione pur richiedendo esiti diversi. Considera anche gli eventi futuri.
3. Dimostra la sufficienza della soluzione e contesta la necessità di ogni distinzione. Per dichiarare un minimo assoluto nel dominio scelto abbina alla costruzione un limite inferiore. Se manca, dichiara quale semplificazione hai verificato.
4. Scegli la [prova più piccola che discrimina](runbooks/dimostrazioni.md). Per una guardia ovvia può bastare un argomento locale e il caso limite. Per un ciclo dimostra anche il progresso. Per semplificare una formula rispetta la semantica dei tipi reali.

Una cache, una ridondanza per tollerare un guasto o una copia in volo richiedono una ragione concreta. Spiega durata, invalidazione e costo evitato. Tieni distinto lo stato logico dai byte imposti dall’ABI e dal parallelismo. A parità di garanzie preferisci meno obblighi per i chiamanti e meno stato da sincronizzare. Poi riduci rami, dipendenze e codice.

## Scrivi la chiamata e l’effetto

Prima del corpo mostra come una scena, il renderer o uno strumento invoca l’operazione. Indica l’esito osservabile, il caso che lo cambia e cosa resta valido se fallisce a metà. Se l’API già lo permette, usala. Verifica quale vincolo ha motivato il codice vicino e se vale ancora.

Leggi la chiamata da sola. Il nome distingue una richiesta di compilazione da una pipeline pronta? Due indici scambiati compilano? Il costo di una scansione, un’allocazione, un trasferimento o un’attesa è visibile? Un parametro ignorato può ingannare anche se costa zero.

## Scegli i dati prima dell’algoritmo

Cerca due storie che sembrano uguali alla rappresentazione proposta. Un ID riutilizzato può indicare un oggetto nuovo. Due camere possono usare lo stesso slot. Una risorsa inviata può essere ancora in uso. Conserva quanto basta per distinguere gli esiti e rendi difficili gli stati vietati.

Per ogni copia chiedi chi la aggiorna, quando è valida e quanto costa ricalcolarla. Uno snapshot immutabile per vista o per fase del frame può essere indispensabile. Prendere i dati prima di `SceneStore::sync` e riutilizzarli dopo richiede una prova che la sincronizzazione non li abbia cambiati. Evita invece più scansioni degli stessi dati immutati.

## Metti la decisione dove esistono i fatti

Un solo proprietario per la regola e le sue invalidazioni. Tieni il calcolo portabile quando può rispondere senza dispositivo. Lascia al backend le operazioni Metal. Il chiamante indica l’intento e riceve uno stato utile. Se deve ripetere una sequenza fragile per scegliere, preparare e usare la stessa risorsa, cerca un’operazione che garantisca quella sequenza.

Prova a cancellare il nuovo livello. Quale decisione tornerebbe ai chiamanti? Se scompare soltanto un inoltro, semplifica. Mantieni indipendenti regole che cambiano per ragioni diverse e riferimenti di verifica che devono poter contraddire l’implementazione. Copiare l’algoritmo del prodotto nel suo oracolo nasconde gli stessi difetti.

## Fai leggere in ordine

- Dai nomi di dominio a stati, unità e passaggi. Separa sulla pagina guardia, effetti e aggiornamenti. Usa parentesi graffe quando più effetti vicini rendono ambiguo il ramo. Evita catene di assegnazioni, ternari annidati e modifiche estranee di formattazione.
- Tieni vicini i passaggi che si spiegano insieme. Estrai una funzione quando il nome basta a capirne la promessa. Passare lo stesso contenitore di stato attraverso dieci funzioni brevi può aumentare il costo di lettura.
- Spiega una convenzione sorprendente, il motivo di un limite o un controesempio. Metti cronologia delle review e tentativi nel ticket. Mantieni gli ID e i marcatori richiesti da strumenti e brief. Correggi i commenti superati insieme alla regola.
- Prima di aggiungere un’opzione, un tipo pubblico o una variante, identifica un chiamante concreto, il valore di default e il punto di validazione. Considera costo di compilazione, combinazioni, report e fallback.

## Al primo verde

Usa [il confronto della CLI](runbooks/qualita.md#percorso-breve). Scegli una funzione modificata e il chiamante principale. Rileggili senza i commenti dei ticket. Riesci a dire quale stato osservano, quali effetti producono e in quale ordine? Se un parametro sembra superfluo controlla anche le varianti, i riferimenti e il costo imposto ai test. Un allarme statico è un indizio da verificare.

Prova a togliere il passaggio più costoso ancora presente. Confronta la stessa modifica vista dal chiamante e ripeti la prova che potrebbe smentirla. Fermati quando il taglio successivo perde una garanzia, sposta il costo o rende il percorso più difficile da seguire. Un vantaggio prestazionale richiede [misure confrontabili](runbooks/misure.md#prestazioni).
