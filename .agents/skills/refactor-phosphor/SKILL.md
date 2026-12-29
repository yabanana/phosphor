---
name: refactor-phosphor
description: Pianifica, esegui o valuta un refactoring o un’ottimizzazione di Phosphor. Scegli un percorso osservabile, preserva i contratti e misura il costo fino ai chiamanti C++ e GPU.
---

# Rifattorizzare Phosphor

Per una richiesta generale costruisci una mappa corta dei percorsi più costosi da capire o da eseguire. Scegli il primo intervento dalla frequenza di modifica, dal rischio e dalla prova disponibile. Per una review o un piano fermati al confronto richiesto. Per un bug isolato segui [bugfix](../../../runbooks/bugfix.md).

## Prima della modifica

Per un nuovo intervento sostanziale autorizzato apri il [ticket](../../../runbooks/controlli.md). Alla ripresa leggi `audit`. Fissa il caso discriminante al primo verde e conserva quel commit. Sul risultato finale chiedi i due giudizi sulle revisioni complete. Prima di integrare verifica che le dipendenze siano accettate e presenti nella base.

Segui il [percorso breve della CLI](../../../runbooks/qualita.md#percorso-breve). Per la prima scelta incrocia `hotspots`, `architecture`, `duplication` e `dead-code`. Identifica cosa paga realmente il chiamante. Per uno spostamento cerca la vecchia e la nuova firma nel JSON di `diff`. Un calo apparente dovuto a codice non riconosciuto lascia il confronto aperto.

1. Identifica un comportamento e il chiamante che lo osserva, la base esatta e una regressione plausibile. Segui anche reload, diagnostica, fallback, configurazioni storiche supportate e consumer del report se coinvolti.
2. Cerca stati duplicati, eccezioni che i client devono ricordare, fasi temporali confuse e lavoro ripetuto. Decidi quale costo vuoi eliminare. Registra la [base](../../../runbooks/misure.md) includendo file di partenza, destinazione e chiamanti.
3. Fissa le [garanzie di parità](../phosphor-equivalence/SKILL.md). Usa prove già affidabili o caratterizza l’originale. Se una prova dipende dalla grafia del sorgente, individua il rischio che protegge e metti prima in sicurezza il comportamento. Mantieni i vincoli statici necessari e i gate protetti della fase.
4. Disegna l’operazione minima e una variante che rimuova il presupposto più costoso. Simula la prossima modifica a una sola regola. Quali file, chiamanti, stati e prove devono cambiare insieme?

## Una decisione alla volta

Per una wave dichiara `members` con gli SHA completi di tutti i contributi e verifica di nuovo il risultato composto. Includi il costo dei chiamanti e conserva le prove delle alternative scartate. Anche i sottoagenti Claude possono chiedere un [consulto](../../../runbooks/orchestrazione.md) mirato. Solo il coordinatore assegna un ticket di scrittura a Sol.

Scrivi la relazione tra stato iniziale e candidato. Per ogni comando dimostra che gli effetti coincidono e che i successori conservano la relazione. Per una macchina finita usa [`quality states`](../../../runbooks/dimostrazioni.md#macchine-a-stati) e confronta le classi distinguibili. Per algoritmi e dati condivisi controlla la [prova simbolica](../../../runbooks/dimostrazioni.md#contratti-z3) su entrambe le versioni e verifica che le ipotesi coincidano.

- Per un metodo che coordina un frame, separa decisione portabile ed effetti solo se questo rende indipendente la verifica. Conserva ordine di caricamento, sincronizzazione, acquisizione, encoding, pubblicazione e recupero. Evita un nuovo contenitore che esponga tutto lo stato del motore.
- Per una scansione ripetuta considera prima di eliminare un dato senza lettori. Poi riusa il valore nello stesso intervallo di validità. Valuta una cache persistente soltanto dopo aver contato invalidazioni, memoria e aggiornamenti richiesti.
- Per API inutili cerca anche chiamanti indiretti, esempi, varianti generate e contratti pubblici. Rimuovi insieme argomento e costo che impone ai chiamanti. Preserva le compatibilità richieste.
- Per un cambiamento esteso usa passi integrabili e reversibili, ciascuno con prova propria. Evita due implementazioni permanenti. Tieni distinta un’eventuale correzione che cambia l’esito e conserva il controesempio minimo.

## Decisione finale

Al primo verde e sul diff finale confronta i [picchi nei file toccati](../../../runbooks/misure.md) e i chiamanti. Segui anche funzioni spostate e responsabilità trasferite. Mostra una distinzione di stato o una decisione eliminata, l’effetto sul chiamante e un controesempio che il test rileva. Se il percorso bersaglio resta invariato, spiega il vincolo oppure mantienilo aperto nel piano. Per una tesi di velocità applica il criterio del piano su carichi equivalenti.

Riporta cosa il chiamante può smettere di fare, quale costo rimane e la prova che esclude l’alternativa. Se emerge uno scarto inspiegato isola il passo, conserva l’evidenza e riparti dall’ultima versione verificata. Segui la [review indipendente](../../../runbooks/sviluppo.md#review-indipendente).
