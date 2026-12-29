# Refactoring generale · mappa e punto di ripresa

**Mandato.** Review completa e piano di refactoring del motore. Solo analisi e documentazione: nessuna modifica a motore, shader, test, configurazioni o regole; nessun rendering, benchmark o processo GPU. **Dal 2026-12-22 è autorizzato il solo passo 1 (ticket 01, 04, 05, 06, 07) sul ramo `refactor/general`.** Ogni passo successivo richiede una conferma.

**Stato.** Consegnato il 2026-12-22. 106 ticket, tutti `draft`. Decisioni del nucleo prese lo stesso giorno: base `main` a `635f0134`, F17 in pausa, nucleo di 25 ticket, 5 declinati. Nessuna conferma sul dispositivo.

**Revisione analizzata.** `phase/f17` a `81d38a9ce6b9` (main con F16 a `635f0134` più la prima ondata F17). Regole e CLI da `codex/engineering-rules` a `8d6f1b91`.

| Documento | Contenuto |
|---|---|
| [01-sintesi](01-sintesi.md) | giudizio, criticità, opportunità, decisioni |
| [02-baseline](02-baseline.md) | misure riproducibili e affidabilità degli strumenti |
| [03-problemi](03-problemi.md) | rilievi con severità, certezza e ticket |
| [04-copertura](04-copertura.md) | che cosa è stato letto e come |
| [05-architettura-attuale](05-architettura-attuale.md) | moduli, dipendenze, flusso |
| [06-invarianti](06-invarianti.md) | proprietà false, provate, empiriche, dedotte |
| [07-architettura-obiettivo](07-architettura-obiettivo.md) | confronto delle alternative e scelte |
| [08-piano](08-piano.md) | nucleo, secondo giro, catalogo, ordine, decisioni |
| [09-parita](09-parita.md) | come si dimostra che nulla è cambiato |
| [10-contraddittorio](10-contraddittorio.md) | che cosa hanno contestato i revisori e l'esito |
| [11-riduzione](11-riduzione.md) | dove stanno le righe, obiettivo realistico, sequenza |
| [12-standard](12-standard.md) | che cosa significa pulito, API, passata per modulo |
| [decisions](decisions.md) · [index](index.md) | decisioni aperte · elenco generato dei ticket |
| [review/](review/) · [proofs/](proofs/) · [tickets/](tickets/) | rapporti per area · prove eseguibili · interventi |

**Per riprendere.** Leggere 01 e 08, poi verificare che la revisione di partenza sia ancora quella: i numeri di riga valgono per `81d38a9ce6b9`; le ancore del nucleo sono state controllate anche su `main` a `635f0134`. Controllo dei ticket: `python3 -I tools/phase_plan.py lint --anchors --phase refactoring` su una copia di quella revisione.
