---
name: phosphor-cpp
description: Progetta, scrivi o rivedi C++20 in Phosphor, dalle API della scena alla logica portabile e al codice host. Usala per decidere proprietà, stati, costi e comportamento del chiamante.
---

# C++20 in Phosphor

Applica lo [stile del progetto](../../../engineering-style.md). Parti da una vera chiamata e da un caso in cui deve produrre un esito diverso. Nei percorsi che raggiungono il dispositivo abbina [phosphor-metal](../phosphor-metal/SKILL.md).

## Confini e firme

Segui il [ticket](../../../runbooks/controlli.md) se assegnato. Per un campo segnalato come solo scritto cerca anche `operator==` sintetizzato, hash, serializzazione e layout condiviso. Dimostra la lettura con due valori che cambiano l’esito. Per un controllo che cerca testo nel sorgente conserva il difetto con una prova sul chiamante prima di rimuoverlo.

Parti da una funzione pura sui dati già disponibili. Per ogni stato persistente indica il seguito che renderebbe osservabile la sua perdita. Per bit, maschere e indici usa i tipi e le promozioni effettive. Dimostra i limiti prima di restringere o sommare. Distingui intervalli inclusivi di pass e intervalli semiaperti di byte con [le prove collegate ai sorgenti](../../../runbooks/dimostrazioni.md#cosa-viene-provato).

Usa [la CLI](../../../runbooks/qualita.md) sul percorso concreto. `architecture` mostra quali header propagano una modifica. `dead-code` suggerisce candidati da verificare, comprese scritture che possono avere un lettore in MSL. Per overload, macro e ownership conferma con `run query`, `run tidy` o `run analyzer` sulla vera unità di compilazione.

- Cerca il proprietario dei dati nei target CMake. Mantieni `phosphor_core` compilabile su Linux, inclusi grafo, scene, regole e test. Esponi il minimo necessario al client. Un backend concreto può adattare una decisione portabile senza introdurre un’altra gerarchia di renderer.
- Prova a scambiare `view` e `slot`, dimensione interna e di output, indice e generazione. Se la chiamata resta plausibile e sbagliata, usa un tipo esistente, un valore aggregato coerente o nomi distinti. Evita sequenze di booleani. Rappresenta alternative esclusive con un unico stato valido.
- Con un risultato binario usa un predicato. Per assenza legittima valuta `std::optional`. Se il chiamante deve distinguere rifiuto, esaurimento, lavoro differito o fallimento, mantieni quella distinzione nel risultato. Conserva dettagli e contesto fino a CLI e report.

## Proprietà e durata

Per una rappresentazione più piccola cerca l’evento che la smentisce tra due frame, dopo un reset e con una richiesta rifiutata. Conta anche lavoro aggiunto, memoria e controlli spostati sul chiamante nel [documento di progetto](../../../runbooks/controlli.md#stato-e-chiamanti).

Indica proprietario, durata e invalidazione di ogni `span`, riferimento, puntatore e callback. Una vista presa da un vettore può scadere a crescita o riordino. Una lambda che cattura `this` merita una verifica di copia, spostamento e distruzione del proprietario. Usa valori e RAII quando bastano. Per lavoro asincrono dimostra anche chi garantisce completamento e rilascio dopo cancellazione o errore.

Costruisci i dati temporanei e validali prima di pubblicare stato coordinato. Se la pubblicazione può restare parziale specifica quali effetti sono osservabili e come si riprova. Controlla range prima di moltiplicazioni, narrowing e offset in byte. Prova zero, ultimo valore valido, primo fuori limite e input non finiti dove pertinenti.

## Percorso caldo

- In `ECS` usa accesso const per leggere. `getComponent` su un `ECS` mutabile è l’unico accesso che marca una modifica. Non conservare quel riferimento dopo `endFrame` né dopo un’aggiunta o una rimozione. Prima di `endFrame` tutti i consumatori devono avere letto le modifiche.
- Per `SceneStore` segui aggiunta, rimozione, riuso dello stesso ID, spostamento dello slot e acquisizione fallita del drawable. Confronta la scena effettiva con lo stato desiderato anche dopo un frame saltato.
- Scegli contenitori per ordine, identità, duplicati e invalidazione. Conta iterazioni sull’intera capacità, copie, riallocazioni, lock e cambi di thread per frame. Rileggi anche il costo nascosto nei getter. Per stato congelato considera un valore locale condiviso fra lettori della stessa fase.
- Per una scelta strutturale annota al primo verde il [confronto mirato](../../../runbooks/misure.md). Per una nuova regola portabile usa doctest attraverso il chiamante, con dati attesi indipendenti e un caso che distingue una soluzione plausibile ma errata.
