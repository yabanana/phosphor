---
name: phosphor-metal
description: Progetta o rivedi backend Metal 4 e shader MSL di Phosphor. Segui una risorsa dalla decisione host al pass effettivo, inclusi ABI, barriere, varianti, storico temporale e fallback.
---

# Metal 4 e MSL

Leggi **Architecture rules** in [CLAUDE.md](../../../CLAUDE.md) e il contratto della fase. Segui il produttore, il primo consumatore e l’ultimo uso in volo. Porta al chiamante un esito verificabile. Verifica le firme negli header metal-cpp e nell’SDK effettivi. Le API Metal 3 con nomi simili richiedono verifica.

## Un pass alla volta

Prima di ridurre uno stato separa l’informazione osservabile dalla replica fisica necessaria finché la GPU usa la risorsa. Per la validità dello storico applica il [modello a due viste](../../../runbooks/dimostrazioni.md#macchine-a-stati) e poi dimostra quale texture si legge. Per semplificare una formula specifica il modello numerico e ripeti la prova numerica sul dispositivo autorizzato.

1. **Contratto.** Indica chi abilita il pass, quali input lo rendono inutile, formati, unità, estensione attiva e allocata, campioni, precisione e spazio colore. Verifica pixel ai bordi e dimensioni dispari. Distingui profondità reverse-Z, coordinate di vista, motion corrente → precedente in pixel e jitter. Tieni esplicite pre-esposizione e conversioni HDR.
2. **ABI.** Mantieni una sola dichiarazione condivisa dei dati GPU nel layout di competenza, partendo da `src/renderer/gpu_types.h`. Verifica dimensione, allineamento, offset, stride, slot degli argomenti, spazi di indirizzamento e valori dei flag su entrambi i lati. Per layout fissi usa scalari espliciti e asserzioni. Un `float3` MSL richiede attenzione all’allineamento. Conserva ordine delle operazioni e controllo di contrazione nei percorsi con parità bit a bit.
3. **Proprietà.** Usa `GpuMemory`, `frameUploads()`, staging di caricamento e `TransientHeap` secondo la durata. Verifica etichette, budget, residency prima del commit e rilascio dopo l’ultimo utilizzo. Alterna slot in volo, resize e sostituzione di risorse. Verifica cosa succede se un pass viene saltato.
4. **Grafo.** Dichiara ogni lettura e scrittura con versione e stadi reali. Riesamina alias, primo accesso, import per frame e persistenti, chiave di ricompilazione, piani per famiglia e stato fra pass fusi. Per compute → ICB indicizzato controlla Vertex, per argomenti mesh e oggetti Object|Mesh. Verifica i vincoli specifici di encoder ripresi e code asincrone. Dimostra l’ordine fra produttore e consumatore anche in assenza di errori visivi.
5. **Pipeline.** Richiedi descrittori a `PipelineCache`. Distingui variante richiesta, servita, fallback e pubblicazione a `beginFrame()`. Una modifica a constant, stato, modulo o include richiede confronto fra build, reload, archivio e generatore delle varianti. Controlla anche `.inc` e header annidati. Verifica il fallback con la stessa scena e la ricostruzione dell’archivio solo quando pertinente.
6. **Storico.** Disegna la sequenza `A₀, B₀, A₁` per due viste. Quale texture legge A₁? Da quale vista, epoca, materiale e generazione? Per ogni criterio di scarto identifica il dato salvato e il confronto effettivo. Cambia un solo dato a profondità e moto uguali. Prova anche taglio camera, cambio risoluzione e mancata acquisizione.
7. **Limiti.** Mantieni limiti espliciti per loop, indici, code e capacità. Nessuna attesa fra threadgroup. Tieni i command buffer ben sotto un secondo. Per overflow verifica il percorso conservativo, la telemetria e che ogni elemento valido venga servito. Per varianti Apple10 verifica il comportamento Apple9 o dichiara il tier richiesto.

## Prova decisiva

Alla prima differenza conserva frame di entrambe le versioni, vista, seme, log, comandi, shader e impronte del binario. Per regressioni di materiali confronta anche l’intera matrice pertinente. La sola lista di identità non esercita tutte le combinazioni. Se emerge un problema difficile formula una domanda circoscritta per il coordinatore. Nessun writer consulta Codex direttamente.

Nel ruolo writer segui la [protezione CPU](../../../runbooks/controlli.md#writer-solo-cpu) e lascia le catture al coordinatore. Per il coordinatore verifica commit eseguito, binario e metallib. Traccia ogni scarto, anche di un pixel. Una ripetizione favorevole lascia da spiegare lo scarto precedente. Se cambia l’ABI porta in review il controllo sostitutivo e il suo caso negativo.

Esegui [`./phosphor quality shaders`](../../../runbooks/qualita.md) se il ruolo lo consente. Verifica quali layout, binding, moduli, funzioni e varianti sono stati riconosciuti. Per un pass nuovo aggiungi una prova del contratto dal primo consumatore. Se cambia la grafia dello shader, ricontrolla la copertura con una mutazione nota. Il coordinatore sceglie fra `run graph`, `run validation`, `run variants` e `run capture` secondo il rischio.

Segui [collaudo](../../../runbooks/collaudo.md) e il ruolo assegnato. Per un effetto opzionale prova spento, assente, primo uso e uso stabile. Verifica la risorsa o il segnale prima della composizione, poi l’immagine finale e la sequenza. Mostra quale controllo negativo discrimina l’errore. Dichiara le prove che richiedono il dispositivo. Una misura di costo segue [il protocollo prestazionale](../../../runbooks/misure.md#prestazioni).
