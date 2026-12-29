# Correggere un difetto

## Trova la prima divergenza

Ricostruisci atteso e osservato con SHA, preset, input, asset, seed, dimensioni, famiglia fisica ed effettiva. Per un errore temporale conserva la sequenza che prepara lo stato e il primo frame divergente. Cerca un vicino valido cambiando un solo dato.

Segui lo stesso dato dal produttore al primo consumatore che sbaglia. Verifica se l’eseguibile carica gli shader e l’archivio previsti. Controlla anche il generatore della fixture, la cattura e il confronto. Usa la skill `diagnosing-bugs` del ramo se disponibile e utile.

| Sintomo | Primo confronto utile |
|---|---|
| Oggetto scomparso | Visibilità e generazione nell’ECS, delta consumati, slot caricato, classe di culling, limite lista e percorso overflow |
| Scia o contaminazione | Stessa vista fra due frame, poi due viste alternate. Controlla provenienza, moto, profondità e identità del materiale separatamente |
| Variante errata dopo reload | Dipendenze della build e del watcher, flag per modulo, metallib caricata, generazione della cache e momento di pubblicazione |
| Stallo o allocazione | Primo uso, attivazione, steady state, resize e pressione memoria. Separa attesa CPU, lavoro GPU e costo della strumentazione |
| Report mancante o verde inatteso | Destinazione valida e invalida, esito di apertura, scrittura e chiusura, stato del processo e freschezza dei file |

## Correggi e verifica

In sola lettura indica ipotesi, percorso, caso minimo, correzione e prova mancante. Per una modifica autorizzata fissa il difetto con una regressione alla frontiera osservabile. Dimostra il fallimento atteso sulla base e il successo sulla candidata. Copri anche il vicino valido, il tentativo successivo a un errore e gli altri consumatori della regola.

Intervieni nel punto che dispone dei dati decisivi. Conserva il motivo dell’errore fino al chiamante. Isola pulizia e ottimizzazione dal cambio di comportamento. Per il resto applica [parità](../.agents/skills/phosphor-equivalence/SKILL.md). Se il difetto è intermittente conserva anche i fallimenti e cerca la condizione che li distingue. Una ripetizione riuscita da sola lascia aperta la diagnosi.

Cerca l’ipotesi smentita nei percorsi vicini e lascia il test dove avrebbe intercettato l’errore. Per una lezione riutilizzabile segui [memoria](memoria.md).
