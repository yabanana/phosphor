# Contraddittorio F: secondo passaggio sui ticket

Letti per intero i 20 ticket richiesti e `08-piano.md`, confrontati con lo snapshot del sorgente. Nessun processo GPU, nessuna modifica ai ticket. Percorsi `src/`, `shaders/` e `tools/` riferiti allo snapshot; gli altri a questa cartella.

## Problemi

Gravità: **A** = un gate o un ordine di lavoro è sbagliato; **B** = testo che porta fuori strada chi scrive.

| N. | Ticket | Gravità | Problema e prova | Correzione minima |
|---|---|---|---|---|
| 1 | 24 | A | Il controllo di RF24-2 è `--debug-lighting-corrupt 6` (`tickets/24-reservoir-age.md:30`). Il parser accetta solo nomi (`src/core/launch_options.cpp:881-890`): il processo esce per errore d'uso e il controllo "fallisce" senza provare il checker. | `--debug-lighting-corrupt light`; richiedere la riga di fallimento del checker, non solo l'uscita diversa da 0. |
| 2 | 23 | A | Il controllo di RF23-2 è `--debug-gi-corrupt` senza valore (`tickets/23-ddgi-ray-support.md:30`). Il parser vuole `cache`, `probe` o `pdf` (`launch_options.cpp:877-880`): stesso falso controllo del n. 1. | `--debug-gi-corrupt probe`, con la stessa richiesta sulla riga di fallimento. |
| 3 | 45 | A | Il piano dice che 45 segue le correzioni dei pesi (`08-piano.md:28`) e 25 dice che 45 "must come after" (`tickets/25-specular-history.md:81`), ma `blocked_by` di 45 contiene solo 07 (`tickets/45-motion-is-not-an-epoch.md:8-10`). La regola non è verificabile dal grafo. | Aggiungere a `blocked_by` di 45 il ticket 25 e le altre correzioni dei pesi che il piano intende, nominandole. |
| 4 | 08-piano | A | In sette righe della tabella dei file contesi ticket del secondo giro precedono ticket del nucleo: riga 70 (60b, 65a prima di 24), 71 (55, 58, 60, 60a, 60b, 61 prima di 24), 72 (56, 61 prima di 10, 25, 45), 73 (58, 60, 60a, 60b, 61, 95a prima di 45), 74 (60, 60b, 61 prima di 18), 76 (54 prima di 28), 79 (30, 60b, 73, 73a prima di 10). Contraddice `08-piano.md:3`: il secondo giro si decide dopo i risultati del nucleo. | Mettere prima i ticket del nucleo in ogni riga, oppure scrivere che quelli a immagini identiche possono anticipare la fase 2 finché F17 è aperto. |
| 5 | 27 | B | Dice "changes images on purpose" e dipende da D01 (righe 13 e 127), ma nessun bench cambia `rate` (riga 99) e RF27-1 chiede riferimenti invariati (righe 73 e 158). Il piano lo mette fra quelli che cambiano le immagini (`08-piano.md:26-28`). | Togliere D01 e la riga 127, spostarlo nella fase 1 del nucleo. |
| 6 | 73, 60b | B | 60b elimina i termini `Overflow*` del gate (`tickets/60b-overflow-skip-as-parameter.md:70`) e precede 73 nell'ordine (`08-piano.md:79-80`). 73 enumera ancora tre proprietari di overflow, 10 risposte e 65.536 combinazioni (righe 35, 41, 72). | In 73 derivare il numero dai termini presenti alla revisione di lavoro; il valore attuale vale solo se 60b non è integrato. |
| 7 | 74a | B | Dice che 32 aggiunge il segmento di script al record per vista (riga 80). 32 ora introduce invece `PendingViews` (`tickets/32-scripted-camera-cut.md:58`), che 74a non nomina. | Correggere la frase e dire se `ViewHistory` assorbe `PendingViews` o la lascia in `Engine`. |
| 8 | 25 | B | Attribuisce a 45 la nuova definizione di cambiamento e i reset per movimento (righe 81 e 117). 45 ora cambia solo le chiavi; il movimento è in 45a. | Nella riga 117 mettere 45a; nella riga 81 distinguere 45 (chiavi) da 45a (movimento). |
| 9 | 05, 08-piano | B | 05 dichiara D03 (riga 10), ma è un test che registra le violazioni di oggi e non tocca `src/`: vale con ogni esito di D03. Così una decisione che serve a 40 (secondo giro) sembra fermare 05 e quindi 50 (`08-piano.md:101` e 122, `01-sintesi.md:72`). | Togliere D03 da 05; le decisioni del nucleo passano da sette a sei. |
| 10 | 28 | B | Il passo 5 cambia il lobo sottile di DI per tutti i materiali (riga 161). RF28-3 elenca `subsurface-thin-point` senza modalità luci (riga 122), e la chiave con quel nome è `--lighting legacy` (`tools/f15_check.py:654-657`): il gate può non vedere una regressione di DI sul caso predefinito. Resta il test CPU. | Dichiarare nel gate anche la variante `--lighting restir` (`f15_check.py:658`). |

## Nucleo

Nessun ticket del nucleo dipende da un ticket fuori dal nucleo. I prerequisiti meno evidenti sono giustificati: 04 e 05 servono a 50, 06 a 28, 17 a 52, 32 a 44. Restano da correggere la collocazione di 27 (n. 5), D03 (n. 9) e l'ordine dei file (n. 4).

## Ticket senza problemi

10, 18, 21, 26, 24a, 45a, 60, 60a, 53b, 53, 74. In 60b l'unico punto è l'accordo con 73 (n. 6).

## Controlli eseguiti

- Tutte le ancore dei 20 ticket compaiono una sola volta nello snapshot.
- Ogni `blocked_by` indica un ticket esistente; nella tabella dei file nessun ticket precede un proprio prerequisito.
- Ricerche dei "Done when": 60b non lascia file fuori da `owns`; per 53 resta solo `tests/test_metalfx_fixture_runner.py`, che 53b elimina; per 24 restano solo file della nebbia.
- Obiezioni del rapporto D: recepite, salvo i rimandi rimasti indietro (n. 6, 7, 8).

## Limiti

Analisi statica: nessun gate è stato eseguito e nessun controllo negativo è stato visto fallire. I numeri di riga dei ticket sono quelli della versione letta.
