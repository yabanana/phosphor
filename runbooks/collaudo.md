# Verifica dal chiamante al dispositivo

## Seleziona le prove

Parti dal rischio e dai livelli consentiti dal mandato. Usa i gate previsti per la fase e segui le limitazioni del ruolo. Ogni prova dichiara prima ingresso, risultato, errore che deve rilevare, vicino valido e punto di osservazione.

| Modifica | Prova pertinente |
|---|---|
| Istruzioni e skill | Controlla collegamenti, nomi, discovery su entrambi i client e una richiesta realistica con il caso contrario |
| Invariante, riduzione dello stato o riscrittura numerica | [`quality prove` e `quality states`](dimostrazioni.md) dove applicabili. Riproduci il controesempio sul confine osservabile. Confronta modello e implementazione anche per errori e fallback |
| Regola portabile, CLI, report | doctest o test del tool dal chiamante, estremi e rifiuti, effetti osservabili anche al secondo tentativo. Per un file verifica contenuto, destinazione non scrivibile ed esito del processo |
| ECS, grafo, lifetime | Confronta stato atteso e mirror, modello di dipendenze e uso successivo. Verifica anche sequenze, slot riutilizzati, overflow, ASan/UBSan dove supportati |
| Host Metal, shader o layout | Controllo host, build reale di app e metallib, validazione pertinente, readback e confronto del segnale. Prova anche varianti, fallback, assenza della funzione e percorso di attivazione |
| Effetto temporale o stocastico | Clip per vista con transizione, disocclusione, resize e taglio. Misura errore e recupero nelle regioni difficili, separa sfarfallio, scie e rumore del riferimento |
| Ottimizzazione | Stessi controlli di correttezza, poi [misure su carico equivalente](misure.md#prestazioni) |

Scrivi un atteso indipendente. Includi casi di regressione che falliscano per la ragione giusta. Se la regola è critica usa [phosphor-equivalence](../.agents/skills/phosphor-equivalence/SKILL.md). Per un refactoring un test che pretende una sequenza di caratteri richiede una motivazione strutturale, per esempio ABI o vincoli dello shader. Controlla l’effetto alla frontiera reale. Prima di sostituire una prova dimostra che la nuova intercetti il difetto. Rispetta i gate protetti.

## CPU e build

Per questi controlli usa le [ricette della CLI](qualita.md#strumenti-nativi) quando disponibili. `run` mostra un piano. Aggiungi `--execute` solo per il livello di prova consentito. Verifica risultati e log anche se il processo ha restituito zero. Per due raccolte esistenti usa [il confronto offline](qualita.md#confronti-e-controlli-negativi).

Fuori dagli slot regolati da un brief, scegli una directory separata e verifica i target del ramo. Esempio per la parte portabile con dipendenze disponibili o accesso autorizzato. Se il ramo usa il lock condiviso, invoca la build tramite il comando con peso 1 indicato sotto.

```sh
cmake -S . -B build/portable -G Ninja -DCMAKE_BUILD_TYPE=Debug -DPHOSPHOR_BUILD_APP=OFF -DPHOSPHOR_BUILD_TESTS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/portable --parallel 4
ctest --test-dir build/portable --output-on-failure --no-tests=error
```

Controlla i casi selezionati e quelli saltati. Per un filtro doctest verifica il numero di casi realmente eseguiti. Verifica anche Release se contano ottimizzazioni o precisione. Per il core usa una build Debug separata con `PHOSPHOR_SANITIZE=ON` se supportata. Su Linux il target `metal_syntax_check` controlla l’host con stub. Su macOS `tools/syntax_check_macos.sh`, dove presente, espone limiti e fallimenti noti. Per MSL e app serve la build Apple descritta in [CLAUDE.md](../CLAUDE.md).

## Ruoli e risorse della macchina

Nel nuovo slot segui la [procedura writer](controlli.md#writer-solo-cpu). Verifica cache, grafo Ninja, sorgente della guardia e binari già presenti prima di eseguire test. Un export in shell può bloccare la CLI ma non configura CMake. In caso di discordanza isola una nuova build nel tuo slot e conserva quella altrui.

- Lo slot writer usa solo i comandi e preset del brief, incluso `tools/f16_build.sh` quando previsto. Il codice 97 della protezione `PHOSPHOR_NO_GPU_RUN` indica un avvio GPU rifiutato. Un risultato CPU lascia pendenti i gate su dispositivo.
- Sul ramo con `tools/heavy_lock.py` controlla `python3 -I tools/heavy_lock.py status`. Per una build ordinaria senza wrapper usa `python3 -I tools/heavy_lock.py run --weight 1 --holder portable -- cmake --build build/portable --parallel 4` in sostituzione del comando di build diretto. Per una prova GPU o una finestra di timing il coordinatore usa peso 2. Un solo processo di verifica GPU per volta. Controlla quali lock prende già il runner e acquisiscili una sola volta. Se il ramo precedente è privo dei wrapper, coordina l’esclusività prima di eseguire.
- Se il lock risulta occupato attendi il turno. Evita override manuali, terminazione di processi altrui e sovrapposizione con misure in corso. Per una finestra invalidata segui il protocollo di ripartenza del runner. In particolare i costi F16 richiedono una cartella nuova.

## Dispositivo e immagini

Al primo scarto salva la coppia e i metadati con [`incident` o `equivalence --ticket`](controlli.md#prima-divergenza). Attendi la conservazione prima di riusare i percorsi. Una matrice include tutte le chiavi attese su entrambi i lati. File mancante, confronto non leggibile o dominio diverso bloccano il verdetto. Distingui parità di immagini, di grafi e di contatori. Tieni separati controlli negativi intenzionali ed esiti imprevisti.

Solo per il coordinatore autorizzato. Per una prova isolata del percorso visibilità, con build Release pronta e wrapper disponibili, imposta `RUN_DIR` a una nuova directory di prova con padre esistente. Questo comando verifica l’avvio e il percorso scelto. I gate della funzione restano quelli del piano.

```sh
python3 -I tools/heavy_lock.py run --weight 2 --holder smoke -- python3 -I tools/gpu_lock.py python3 -I tools/run_checked.py --record "$RUN_DIR" -- build/release/phosphor --bench 5 --scene procedural --offscreen --resolution 1280x720 --render-path visibility --fixed-timestep --no-ui --frames 8 --warmup 2 --report "$RUN_DIR/report.json"
```

In questo esempio `gpu_lock.py` riconosce il peso 2 e controlla i processi concorrenti senza riacquisire il lock. I runner di fase possono gestire direttamente entrambi i vincoli. Per il timing verifica anche la finestra con `tools/quiet_gate.py` secondo il protocollo del ramo.

Controlla stato del processo, eventuale segnale, marcatore `EXIT`, log completo e report nuovo, frame realmente misurati, famiglia e variante effettive. Una riga PASS isolata non chiude una prova. Se uno dei file attesi manca, cerca la causa prima di procedere.

Per `tools/visual_check.sh` usa riferimenti ottenuti dalla base verificata con identici asset, flag e dimensioni. `--update` scrive le reference e si usa solo sulla base in una directory dedicata. Per la candidata confronta senza aggiornamento. Esegui API e shader validation come previsto. Per controllare l’archivio usa API validation da sola. Per varianti, cambio scena, reload, misure e gate specializzati leggi i comandi della fase. Mantieni i controlli negativi e le tolleranze fissate prima del confronto.

Registra le prove disponibili, le anomalie e i limiti secondo [consegna](rilascio.md). La [politica hardware](../docs/plans/HARDWARE_VALIDATION.md) distingue accettazione sul dispositivo provato, fallback forzato e certificazione fisica.
