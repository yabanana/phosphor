---
name: phosphor-equivalence
description: Dimostra correttezza, minimalità dello stato e parità in Phosphor. Usa invarianti, Z3, macchine di Mealy e test generativi per API C++, stati ECS, grafi, shader e segnali temporali.
---

# Verificare una garanzia

Chi usa il sistema può accorgersi della differenza subito, al prossimo frame o alla successiva operazione? Fissa prima il contratto, le versioni e il dominio. In sola analisi ricava il controesempio e formula la prova senza eseguirla.

## Scegli i dati sufficienti

Nel [ticket](../../../runbooks/controlli.md) lega ogni controllo all’esatta revisione. Per le catture del refactoring usa `quality identity` con SHA attesi indipendenti, entrambe le directory e i due binari archiviati. Isola il primo valore divergente. Se ritiri un modello indica il caso escluso e il nuovo controllo che lo rileva. Mantieni esplicito il limite di una prova sul solo manifest.

Cerca due situazioni ammesse che la rappresentazione ridotta confonde. Quale informazione del passato può ancora cambiare l’esito? Per una sequenza descrivi lo stato iniziale e, dopo ogni passo, ciò che deve restare vero. Verifica anche rifiuti, interruzioni, scarto e ripetizione del comando. Per un ciclo indica cosa ne garantisce la fine.

| Proprietà | Coppia o sequenza che distingue gli esiti |
|---|---|
| Identità | Stesso ID persistente e ID distrutto e riutilizzato nello stesso frame. Verifica generazione, posa e moto |
| Variante pronta | Ultimo materiale con una proprietà che la perde e acquista un’altra, poi stesso cambio con un secondo portatore. Confronta pipeline richiesta e servita fino al rilascio delle modifiche |
| Delta | Sincronizzazione con modifiche seguita da drawable assente, poi acquisizione. Ripeti senza modifiche e con due perdite consecutive. Verifica mirror e lavoro effettivo |
| Storico | A parità di moto e profondità cambia solo materiale, poi solo vista. Verifica risorsa precedente, validità, segnale e convergenza |
| Concorrenza | Completamento in ritardo dopo resize, annullamento o reload. Identifica l’ultima lettura, la generazione che può pubblicare e il momento sicuro di riuso |

## Scegli la prova minima sufficiente

Congela gli ID prima della prova. Registra separatamente i dati grezzi della candidata e del controllo con [`measure`](../../../runbooks/controlli.md#misure-riproducibili). Per un mutante esigi l’asserzione prevista. Un timeout, un crash o una build fallita rendono la prova incompleta. Alla prima contraddizione conserva l’originale e segnala `incident` anche se la review è già positiva.

Segui [contratti e stato minimo](../../../runbooks/dimostrazioni.md). Per una proprietà universale scrivi la negazione e cerca un testimone con `./phosphor quality prove`. Verifica dominio non vuoto, esito di confutazione e sensibilità a un mutante plausibile. Rendi visibili le ipotesi che il chiamante deve garantire. Una divergenza in un modello va ricondotta al percorso reale.

Per una macchina finita usa `./phosphor quality states --model <modello> --candidate <riduzione>`. Per trasferire la conclusione al prodotto verifica entrambi i versi. Ogni comportamento ammesso deve essere rappresentato e ogni prefisso e suffisso usato per il limite inferiore deve essere realizzabile dal chiamante. Per una proiezione specifica quali osservazioni hai escluso.

Per [prove registrate e mutazioni isolate](../../../runbooks/qualita.md#confronti-e-controlli-negativi) usa `quality equivalence` e `quality mutation`. Esplicita i campi promessi oltre ai controlli standard. Per invarianti portabili riusa `quality run properties`. Verifica che il caso selezionato eserciti davvero l’errore che vuoi distinguere.

- Per un dominio piccolo enumera combinazioni ammesse e rifiutate, incluso il confine. Per un dominio grande genera sequenze da stati indipendenti, conserva seed e riduci il caso. Confronta una regola incrementale con una ricostruzione semplice dai dati iniziali.
- Per una proprietà universale dimostra che l’invariante vale all’inizio e dopo ogni transizione ammessa. Per la parità considera entrambi i versi e gli esiti futuri possibili. Per hazard o aliasing indica ordine, durata e motivazione di ogni dipendenza eliminata.
- Per dati discreti e ABI richiedi l’identità prevista dal contratto. Confronta solo byte definiti. Per floating point scegli prima precisione, tolleranza e casi non finiti. Per segnali stocastici fissa semi, rumore del riferimento e criteri di [collaudo](../../../runbooks/collaudo.md). Un confronto A/B può condividere lo stesso errore. Verifica un atteso indipendente.
- Per logica critica, quando consentito, altera in isolamento una sola decisione. La prova deve passare sull’originale corretto e fallire sul difetto per il motivo previsto. Se la mutazione è equivalente scegline un’altra. Se sfugge, controlla il percorso, la fixture e l’asserzione.

Scrivi garanzia, ipotesi e limite. Separa dimostrazione, campione osservato e verifiche pendenti. Per un bug indica anche la differenza voluta e prova la parità sul resto. Per una proprietà critica aperta conserva il caso nel [punto di ripresa](../../../runbooks/memoria.md).
