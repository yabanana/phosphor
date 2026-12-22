# Strategia di parità

Che cosa deve restare uguale, come si dimostra e chi lo esegue. Vale per tutti i ticket; ogni ticket aggiunge solo i propri casi.

## Livelli

| Livello | Che cosa prova | Strumento | Limite |
|---|---|---|---|
| P1 Comportamento CPU | stessi risultati per gli stessi ingressi | test esistenti, oracolo di caratterizzazione ([04](tickets/04-launch-options-parity-oracle.md)), fuzz di `SceneStore` | non vede Metal |
| P2 Proprietà formali | l'invariante vale nel dominio dichiarato | Z3, `prove`, `states`, enumeratore del grafo ([05](tickets/05-graph-hazard-oracle.md)) | vale per il modello |
| P3 Struttura del frame | stessi pass, accessi, ordine e barriere | dump del grafo e contatori del report ([07](tickets/07-refactor-identity-baseline.md)) | non prova i pixel |
| P4 Codice shader | stesse istruzioni o differenza spiegata | AIR come diagnosi ([D22](decisions.md)) | testo diverso può dare la stessa immagine |
| P5 Immagine | pixel uguali, o errore contro un riferimento | confronto di immagini lineari e RGBA | solo dispositivo |
| P6 Tempo e memoria | nessuna regressione | clock saturi, macchina scarica, A/B alternati | solo dispositivo |

P1–P4 sono eseguibili da chi scrive. P5 e P6 spettano al coordinatore, con un solo processo GPU per volta. Un livello non sostituisce il successivo.

## Che cosa si pretende per natura della modifica

| Natura | Parità richiesta |
|---|---|
| Correzione | rosso sul codice attuale, verde dopo; fuori dal caso corretto i pixel non cambiano |
| Refactoring | P1 e P3 identici, P5 a zero pixel |
| Cambio di contratto | la differenza voluta è scritta prima, con soglia e riferimento; il resto è identico |
| Ottimizzazione | come il refactoring, più P6 con controllo negativo; se il guadagno non supera il rumore non si adotta |

Zero pixel si pretende solo fra esecuzioni confrontabili: stesso tipo di build, stesso stato della validazione, stesse opzioni. Le differenze note di 1 e 9 pixel fra build o validazioni diverse sono documentate in `CLAUDE.md`.

## Catena delle basi

Il piano cambia immagini di proposito, quindi una base unica invecchia. Valgono tre regole.

1. **Si confronta con la revisione genitore**, non con la prima base. Il ticket [07](tickets/07-refactor-identity-baseline.md) fornisce l'elenco dei casi e il comando.
2. **Chi cambia immagini o grafo ricongela**: registra la revisione genitore, le catture cambiate e il motivo. Ogni cattura non elencata deve restare a zero pixel.
3. **Il confronto rifiuta una base** il cui commit non è il genitore dichiarato, o se fra i due `src` e `shaders` sono diversi: così un ticket che ha saltato il proprio anello viene scoperto.

Alla chiusura si controlla la catena: ogni anello deve spiegare solo le differenze che ha dichiarato.

F17 è in pausa ([D01](decisions.md)): le correzioni d'immagine non aspettano i suoi gate. Alla ripresa F17 rifà la propria base sulla revisione finale del nucleo.

## Frame in cache

Le prove esistenti privilegiano frame che ricompilano il grafo, e questo ha nascosto L01-01. La base include quindi, per ogni scena, il **primo frame** e un frame in cui la chiave non cambia. Una differenza fra i due a scena ferma va spiegata. Un gate che cattura solo frame ricompilati non vale per i difetti di questa classe.

## Segnali temporali

Una storia è uno stato: una sola immagine non basta. Per ogni ticket che la tocca servono:

1. scena ferma, oltre la lunghezza massima della storia;
2. movimento e ritorno alla quiete, con misura dei frame necessari a rientrare nell'errore;
3. cambio istantaneo di un solo frame (luce spenta, oggetto spostato), taglio di camera e cambio di scena;
4. due viste alternate;
5. drawable mancante.

L'errore si misura contro un riferimento a molti campioni, non contro la versione precedente. La media temporale non deve nascondere una scia: si confronta anche il frame peggiore.

## Materiali

- **Energia**: in ambiente bianco la risposta di ogni combinazione di lobi è al massimo 1 più l'errore di quadratura dichiarato ([06](tickets/06-bsdf-energy-harness.md)).
- **Reciprocità**: dove il modello la prevede; il coat glTF è escluso per specifica.
- **Accordo fra percorsi**: risoluzione, luce diretta, riflessi e trasparenza danno la stessa BSDF per lo stesso materiale.

## Controlli negativi

Ogni gate deve poter fallire e avere una soglia numerica. «Differenza accettata dal coordinatore» non è una soglia. Prima di accettare un verde si esegue la mutazione indicata nel ticket: togliere un campo della chiave, un lettore, un controllo di intervallo. Un oracolo che confronta la propria copia non conta ([88](tickets/88-linked-test-oracles.md)).

I controlli negativi della trasparenza restano nelle pipeline di prodotto: spostati altrove proverebbero un codice diverso da quello eseguito.

L'assenza di codice rimosso si controlla con una ricerca al momento del ticket, non con un test permanente.

## Come si confrontano le metriche

`./phosphor quality diff --base <revisione>` fra base, primo verde e risultato finale, chiamanti inclusi. Una metrica migliorata spostando codice in una macro, in una tabella o in un altro file non è un miglioramento. Se il compito richiede più conoscenza di prima, il ticket non è accettato.
