# Contraddittorio E · secondo passaggio

Revisione letta: `81d38a9ce6b9`. Letti per intero i 20 ticket indicati, 01-sintesi, 08, 09 e decisions. Solo lettura e riconteggi: nessuna compilazione, nessun test, nessuna GPU. I percorsi `F17:` sono relativi a `.scratch/f17/tickets/` del ramo `phase/f17`.

**Esito.** Le obiezioni di C sono recepite. Restano 12 problemi. I primi tre hanno la stessa causa: nel gruppo «Prima della chiusura di F17» la regola di D01 guarda solo le catture, ma F17 ha gate anche su opzioni, schema del report e testo del motore.

## Problemi

| # | Gravità | Ticket | Problema e prova | Correzione minima |
|---|---|---|---|---|
| 1 | S1 | 51, 08 | 51 toglie `--debug-split-encoding` prima della chiusura di F17, ma il gate CHN-8d2 passa quell'opzione a `visual_check.sh` (`F17:94-regression-battery-at-the-tip.md:273-297`): opzione sconosciuta, gate rosso. | Spostare 51 dopo la chiusura di F17, oppure far togliere CHN-8d2 a F17 con una sua decisione. |
| 2 | S1 | 44a, 50, 52, 08 | I tre ticket alzano lo schema prima della chiusura di F17. F17 pretende il valore esatto 14: `F17:90b-tip-check-runner.md:349`, `F17:09f-chain-runner-keys.md:203`, `F17:94-…:416`. La regola comune di 08 («una volta per integrazione») non lo evita. | In 08: fino alla chiusura di F17 il numero resta 14; si alza una sola volta dopo. Allineare i tre ticket. |
| 3 | S2 | 74e, 08 | 74e cancella `post_.reset();`. Il ticket F17 07b, non ancora integrato, usa quella riga come ancora e il suo test pretende `postChain_.reset();` prima di `post_.reset();` (`F17:07b-chain-insertion-and-identity.md:111, 391, 506`). | 74e dopo 07b: aggiungere `postChain_` alle asserzioni e a `owns` il test di 07b. |
| 4 | S2 | 07 | La forma «pair» non ha `--fixed-timestep` né `--no-ui`. Senza il primo il passo è il tempo reale (`src/app/engine.cpp:707`); la UI è accesa per default (`src/core/launch_options.h:433`) e disegna i tempi (`engine.cpp:2410`). Il frame 31 può cambiare fra due esecuzioni e RF07-1 blocca il passo 3. | Aggiungere le due opzioni alla forma, come fa `tools/visual_check.sh:48`, e `--pipeline-sync`, oggi citata solo fra i rischi. |
| 5 | S2 | 51 | «Two scripts run the option» è incompleto. Quattro brief della batteria indicano la riga 4 come prova della codifica divisa: `tools/f16_battery/02.json:24`, `03.json:33`, `20a.json:41`, `20b.json:39`. Tolta l'opzione dalla riga 4, quei gate restano coperti sulla carta da un'esecuzione che non c'è più. La ricerca finale esclude i `.json`. | Aggiungere i quattro file a `owns`, ritirare quei gate e includere `*.json` nella ricerca. |
| 6 | S2 | 95 | Lo scambio crea nuove coppie previous/next prima di 40. Il pianificatore salta il lato in sola lettura (`src/rendergraph/barrier_plan.cpp:300`). Oggi la barriera su next sembra coprirle, perché tutti gli accessi letti sono a Dispatch: è dedotto, non provato. RF95-1 a 0 pixel non esclude una corsa; il ticket chiede solo di guardare il dump. | Dipendenza da 05 e un caso con le coppie DI e GI in `findHazards`, che accetta già `SwappedPair`; mutante: next letto prima a un altro stadio. |
| 7 | S2 | 44 | Il passo 1 dice che il motore si comporta come prima «because the camera still runs first». È falso: se il movimento si azzera solo dopo un frame presentato, mentre la camera lo applica ancora prima dell'acquisizione (`src/app/engine.cpp:1613-1685` e `:1784`; `src/scene/camera.cpp`, `updateFPS` e `updateOrbit`), un giro perso applica lo stesso movimento due volte. Il commit del passo 1 introduce un difetto che nessun test del passo vede. | Nel passo 1 azzerare ancora a ogni giro; spostare `consumeMotion()` a «solo se presentato» nel passo 2, insieme all'acquisizione. |
| 8 | S2 | 16 | La soglia di RF16-2 è «open:both reports taken on the M5 Max in the same session»: è una condizione di misura, non un valore. Il gate non può fallire, ed è l'unico che misura la memoria sul dispositivo. | Fissare un calo minimo rispetto al genitore, ricavato dal modello del ticket (10135 → 6284 MiB), prima della misura. |
| 9 | S3 | 32 | RF32-2 usa la lista dei casi di 07, ma `blocked_by` è vuoto. | Aggiungere 07. Stesso difetto, fuori dai 20: 54, 56, 86, 97. |
| 10 | S3 | 05, 32, 08, 01-sintesi | 05 porta D03 e 32 porta D06, ma nessuno dei due aspetta la risposta: 05 aggiunge solo test e registra le violazioni di oggi; 32 resta anche se D06 è rifiutata (08, riga D06). Così 50 risulta a valle di D03. | `decisions: []` in entrambi; le decisioni del nucleo diventano sei; ricalcolare 57, 32 e la colonna «A valle». |
| 11 | S3 | 07, 09 | «Il confronto rifiuta una base» che non è il genitore, ma `--parent` è scritto a mano e viene confrontato solo con l'ultimo anello. Se un ticket integrato salta il proprio anello, chi segue può dichiarare l'anello vecchio e il comando accetta. `rf.07.chain` non copre il caso. | `compare` esce con 2 se `git diff --quiet <anello> <genitore reale> -- src shaders` trova differenze; aggiungere il caso al test. |
| 12 | S3 | 44a | `tools/test_f16_battery.py:2501` conserva una riga `RT-PROXY-TRANSITION` con `forced_full 1`, campo che il ticket elimina; il file non è fra i lettori elencati. Nel passo 1 «Red» e «Green» sono fusi in una riga (ticket, riga 83). | Aggiungere il file ai lettori o dichiarare storico il campione; separare le due righe. |

## Ticket senza problemi

01, 04, 06, 11, 12, 13, 14, 17, 42.

Per 50 e 52 l'unico problema è il numero di schema (2).

## Che cosa è stato ricontrollato

- **Ancore**: tutte quelle dei 106 ticket compaiono una sola volta nel sorgente.
- **Riferimenti**: nessun rinvio a ticket eliminati nei 106 ticket e nei documenti del piano. Nessun `blocked_by` pendente.
- **Ordine**: le 19 righe della tabella di 08 coincidono con `owns` e non violano le dipendenze. Il primo gruppo del nucleo non dipende da ticket esterni al gruppo.
- **Numeri di 08**: 28 ticket su `engine.cpp`, 76 con GPU, 57 senza decisioni tecniche e 32 senza alcuna decisione sono riproducibili dai metadati attuali. In 01-sintesi tornano le somme delle righe rimovibili e 7,9 → 3,9 GB.
- **44**: nell'ordine finale (dal passo 2) input e tempo dei giri persi sono conservati. `isKeyPressed` ha lettori solo in `handleShortcuts`, che gira prima di `frame()` (`engine.cpp:1338-1354`).
- **74e**: le cinque coppie invertite esistono (`engine.h:304-402`).
- **Rifiuti**: per D06, D07, D09, D12 e D15 le conseguenze in 08 sono coerenti con i ticket.

## Limiti

I numeri prodotti dalle prove CPU (05, 06, 16, 17) non sono stati rieseguiti. Il comportamento sul dispositivo non è verificato.
