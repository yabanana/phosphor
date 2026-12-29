# Contratti e stato minimo

Dai al collega che leggerà il codice i dati per rispondere a due domande. Perché la soluzione basta per tutti i casi dichiarati? Che cosa si perderebbe togliendo ancora un’informazione?

## Dalla chiamata all’invariante

Per `ready --design` descrivi l’osservatore, i chiamanti e il costo aggregato. Per ogni distinzione persistente mostra due storie raggiungibili, la stessa continuazione e due esiti diversi. Se il dominio è finito lega al contratto `state_model` e spiega la corrispondenza dei simboli con il prodotto. La CLI confronta i modelli delle due revisioni e richiede la minimalità della candidata. Il revisore verifica che il dominio non ometta errori, riuso, rollover o eventi in volo.

Per una regola semplice basta una frase nel punto che la rende comprensibile. Per una scelta critica usa il ticket o l’handoff esistente. Mantieni insieme questi elementi.

- **Contratto.** Chi osserva, quali ingressi ammette, chi garantisce le precondizioni, quali uscite ed effetti si distinguono. Includi rifiuti, errori, ordine, retry e limiti di costo se fanno parte della promessa.
- **Rappresentazione.** Parti senza stato persistente. Elimina i dati derivabili. Per ogni distinzione rimasta indica le due storie e il seguito che produrrebbe esiti diversi se venisse persa. Se un dato è una cache, specifica fonte, intervallo di validità e motivo del costo.
- **Sufficienza.** Verifica il caso iniziale e ogni transizione ammessa, comprese quelle che rifiutano un comando. Mostra come l’invariante implica l’esito. Per provare la terminazione di un ciclo esibisci un numero naturale che diminuisce strettamente a ogni iterazione o un altro ordine ben fondato. Per concorrenza esplicita quali ordinamenti sono garantiti e quali interleaving restano ammessi.
- **Necessità.** Se due storie raggiungibili hanno uscite future identiche per ogni seguito ammesso, possono condividere lo stato logico. Per dimostrare un minimo di N stati mostra una soluzione con N stati e N storie a coppie distinguibili. Per ogni coppia basta un seguito che le separi. L’impossibilità di togliere un campo alla volta da una rappresentazione può ancora lasciare aperta una codifica diversa.
- **Smentita.** Prova una variante plausibilmente sbagliata. Riproduci la differenza dal chiamante. Spiega quale premessa limiterebbe la conclusione se cambiasse il dominio.

## Scegli la prova

Prima di cambiare o ritirare una proprietà, un modello, un controllo negativo o il layout condiviso, confronta domini e osservabili. Congela un caso che la vecchia garanzia rifiutava. Mostra dove fallisce ancora o perché è diventato irraggiungibile. Registra la sostituzione in [`ready --replacement`](controlli.md) e sottoponila a entrambi i giudizi. La CLI in esecuzione applica i propri verificatori ai sorgenti selezionati.

| Caso | Metodo |
|---|---|
| Funzione pura o modifica meccanica | Argomento diretto, casi di confine e controllo dei chiamanti |
| Intervalli, maschere, layout, identità algebriche | Ricerca simbolica del controesempio con Z3 nel tipo effettivo |
| Sequenze su uno stato finito piccolo | Raggiungibilità, minimizzazione ed equivalenza osservabile con `states` |
| Sequenze di lunghezza arbitraria su dati grandi | Inizializzazione e passo induttivo. Per due rappresentazioni collega gli stati con una relazione preservata da ogni evento |
| Dominio costoso, stati esterni, pipeline GPU | Proprietà generate, mutazioni, riferimento indipendente e [prove su dispositivo](collaudo.md). Riporta i limiti del campione |

Esaurire le sequenze fino a N passi certifica al più quell’orizzonte, salvo una prova di completezza. Se una dimostrazione è sproporzionata scegli l’argomento locale più semplice e limita l’affermazione al perimetro dimostrato.

## Contratti Z3

```sh
./phosphor quality prove
./phosphor quality prove --case lifetime --head HEAD --smt2 --json
./phosphor quality prove --contract tools/quality/models/half-scale.json
./phosphor quality review --base HEAD --formal
```

Il comando usa la libreria Python `z3-solver` fissata nelle dipendenze della CLI. Per ogni contratto controlla prima `requires`, poi `requires ∧ ¬ensures` e infine `requires ∧ ¬mutant`. Il risultato atteso è rispettivamente `sat`, `unsat`, `sat`. Il JSON conserva anche il testimone per il controllo negativo. Con `--smt2` include la query di confutazione rieseguibile. Ogni query ha un timeout configurabile con `--timeout-ms`.

- **PASS, uscita 0.** Sul dominio dichiarato il solver esclude un controesempio e trova un caso che distingue il controllo negativo.
- **FAIL, uscita 1.** Leggi `counterexample` nel JSON. Verifica dove il chiamante ammette quei valori. Se lo impedisce già, documenta il vincolo e aggiungi la prova del filtro.
- **INCOMPLETE, uscita 2.** Ipotesi incompatibili, sintassi fuori dal frammento, sorgente mancante, controllo negativo sopravvissuto, timeout o `unknown`. Mantieni aperta la garanzia. Se coesistono un errore e prove incomplete, l’errore prevale e ogni esito resta nel rapporto.

### Cosa viene provato

| Caso | Garanzia e confine |
|---|---|
| `lifetime` | `Lifetime::used` e `overlaps` nel [grafo](../src/rendergraph/render_graph.h). Ogni coppia di estremi u32, compresi intervalli inutilizzati. Due durate che condividono un solo pass si sovrappongono |
| `ranges` | [`rangesIntersect`](../src/rendergraph/aliasing.h) su intervalli di byte semiaperti, dimensioni positive e somme rappresentabili in u64. Gli estremi di riferimento usano 65 bit. Verificare a parte che il chiamante escluda lunghezza zero e overflow |
| `denoise` | [Word condivisa](../src/renderer/denoise_history_layout.h). Estrazione su ogni word u32 e decodifica dopo la codifica su tutti i campi nei rispettivi intervalli. Il rapporto distingue i due layout. La compatibilità fra layout richiede una verifica separata |

Le prove rileggono le espressioni dalla revisione richiesta. L’[estrattore](../tools/quality/source_proofs.py) e il [traduttore](../tools/quality/unsigned_expr.py) accettano una sola espressione di ritorno, firme note e un sottoinsieme di operazioni su booleani e interi unsigned. Il confine è il testo analizzato prima del preprocessore. Verifica macro, include effettivi, tipi dell’SDK, valori lato chiamante e corrispondenza col binario. Le prove usano il verificatore del checkout corrente anche quando `--head` indica un altro commit.

### Nuovi contratti

Per un modello autonomo passa a `--contract` un JSON come [l’esempio in binary32](../tools/quality/models/half-scale.json). Dichiara `name`, `variables` e tre formule booleane SMT-LIB senza quantificatori, una per `requires`, `ensures` e `mutant`. Puoi usare `bool`, `int`, `real`, `u32`, `u64`, `f16`, `f32` e `f64`. Usa file locali fidati. Il modello non esegue codice della revisione.

```json
{
  "name": "Unsigned increment is strictly increasing before wraparound",
  "variables": {"x": "u32"},
  "requires": "(bvult x #xffffffff)",
  "ensures": "(bvugt (bvadd x #x00000001) x)",
  "mutant": "(bvugt (bvadd x #x00000000) x)"
}
```

Sostituendo `requires` con `true` emerge `x = 4294967295`. L’addizione unsigned torna a zero. Per un intervallo reale giustifica il modello matematico, per un intero con segno prova prima l’assenza di overflow indefinito. In SMT i vettori di bit hanno larghezza fissa e i confronti signed e unsigned sono distinti.

Per un’ottimizzazione floating point fissa precisione, arrotondamento, NaN, infiniti, zeri con segno, subnormali, FMA e opzioni di compilazione. In binary32 l’esempio dimostra l’identità fra moltiplicare per 0,5 e dividere per 2 sui finiti in RNE. Il controllo sbagliato pretende di ricostruire sempre il valore raddoppiando la metà. Un subnormale può perdere un bit. Verifica a parte la semantica del backend Metal, specialmente con fast math.

Per una regola riusata collega il contratto al sorgente in `source_proofs.py`, registra i file in `SOURCES` e il costruttore in `CASES`. Aggiungi alla CLI il nome selezionabile, il test sulla versione valida, un mutante che dimostri la regressione e il caso fuori frammento. Per un cambiamento d’ABI confronta anche le versioni già in uso.

## Macchine a stati

```sh
./phosphor quality states --json
./phosphor quality states --model tools/quality/models/history.json --candidate tools/quality/models/shared-history.json
```

Il primo comando esamina il [modello di due viste](../tools/quality/models/history.json). Ogni frame completato osserva `reuse` o `reset` e rende disponibile lo storico per quella vista. Ogni invalidazione cancella una sola vista. Le quattro storie iniziale, A, B, AB sono raggiungibili. Ogni coppia differisce per almeno una vista. Chiedere il frame di quella vista distingue gli esiti. Sono quindi necessari e sufficienti quattro stati, due bit logici per questa sola proprietà.

Il secondo comando è un controllo negativo e deve uscire con 1. Dopo `frame-A`, `frame-B` la [candidata a bit unico](../tools/quality/models/shared-history.json) risponde `reuse` dove occorre `reset`. Questo esempio astrae risoluzione, posa, contenuto, latenza e sincronizzazione. I due bit non dimensionano le texture.

Per riprodurre la distinzione nel [registro](../src/renderer/history_registry.cpp) prepara entrambe le viste con `begin` a parità di scena e dimensioni, poi invalida entrambe. Esegui `begin` e `write` su A. Il successivo `begin` su B deve richiedere un reset e quello su A deve permettere il riuso. A freddo il solo cambio di dimensioni su B potrebbe provocare il reset e nascondere l’errore. Per estendere il minimo al prodotto verifica che i prefissi e i suffissi del certificato siano tutti realizzabili.

Per un altro contratto specifica `initial`, la lista `inputs` e `states`. Ogni stato associa ogni ingresso a una coppia `[stato_successivo, uscita_osservabile]` di stringhe. Includi rifiuto ed effetti nell’uscita. Per stati vietati elenca `forbidden`. Per richiedere minimalità imposta `require_minimal` a `true`. Il verificatore accetta fino a 64 stati, 32 ingressi e 128 caratteri per etichetta.

La CLI calcola prefissi minimi dagli stati iniziali e suffissi discriminanti fra classi osservabili. Con due macchine esplora il prodotto raggiungibile fino a una differenza o all’esaurimento delle coppie. Il JSON conserva `prefixes`, `classes`, `witnesses` e la traccia dell’eventuale divergenza. Una tabella incompleta resta da completare. Per un protocollo non deterministico documenta concorrenza e scelte dell’ambiente prima di applicare questo modello.

## Riesame

`./phosphor quality run self-test --execute` include controlli generativi Hypothesis su aritmetica unsigned e sequenze di viste. Usa i valori ridotti trovati dal generatore per creare regressioni mirate. Per il confronto col prodotto completa le prove dal chiamante e le [verifiche di parità](qualita.md#confronti-e-controlli-negativi). Registra solo ciò che è stato verificato, con ipotesi e limite nella [memoria esistente](memoria.md).
