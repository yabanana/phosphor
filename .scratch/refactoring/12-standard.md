# Standard del refactoring profondo

Mandato del proprietario (2026-12-22): progetto molto pulito, API utilizzabili e comprensibili, soluzione minima, niente codice superfluo. Prevale sul testo dei ticket scritti prima, che miravano al cambiamento più piccolo. Le regole di base restano in [engineering-style.md](../../engineering-style.md).

## Che cosa chiamiamo superfluo

Contato su `main` a `635f0134`, tabelle generate escluse: `python3 -I proofs/slop.py <albero>`. Sono ricerche testuali: indicano dove guardare, non quante righe spariranno.

| Segnale | Oggi | Regola |
|---|---:|---|
| Commenti in `src/` e `shaders/` che citano ticket, review, fasi o decisioni | 4.247 | il motivo resta, la cronologia va in Git |
| Righe oltre 120 colonne in `src/` e `shaders/` | 11.214 | un'idea per riga |
| Identificatori con il numero di fase (`f16GateOpen_`, `F16ParseResult`) | 107 | il nome dice che cosa fa, non quando è nato |
| File con il numero di fase nel nome | 9 | come sopra |
| Dichiarazioni con almeno 7 parametri | 42 | un valore con campi nominati, o meno dipendenze |
| Dichiarazioni con almeno 2 `bool` | 26 | un tipo che nomina la scelta |
| File di test C++ che leggono il sorgente come testo | 57 su 168 | si prova l'effetto; il testo solo per ABI e vincoli degli shader |
| Copie di `stripNonCode`, `countOf`, `readFile` nei test | 38, 39, 36 | una |
| Lettori PFM negli strumenti con lo stesso nome | 13 | uno |

## Quando un pezzo è pulito

1. Si legge in ordine senza aprire il ticket che lo ha prodotto.
2. Ogni regola sta in un posto. Cambiarla tocca un file e la sua prova.
3. L'uso sbagliato non compila o viene rifiutato con un messaggio che dice che cosa fare.
4. Nessun parametro, opzione, ramo o tipo senza un chiamante reale.
5. I commenti spiegano un vincolo sorprendente. Il resto lo dice il codice.
6. I test provano il comportamento e trovano il mutante del ticket.
7. Un revisore indipendente prova a togliere ancora qualcosa e non ci riesce senza perdere una garanzia.

## API per chi usa il motore

Oggi per disegnare un oggetto `TorusDemo` crea l'entità, aggiunge tre componenti, richiama `updateMatrix`, accende la visibilità con `setVisible(true)` e passa cinque vettori della mesh. Se si dimentica un passo, l'oggetto non compare e nessuno lo segnala.

```cpp
const MeshHandle torus = scene.uploadMesh(ProceduralMeshes::generateTorus(1.5f, 0.5f, 64, 32));
const EntityID gold = spawn(ecs, scene, {.mesh = torus, .local = pose, .material = goldMaterial});
setLocal(ecs, gold, nextPose);
```

| Obiettivo | Ticket |
|---|---|
| Un oggetto, una chiamata controllata; `teardown` non serve più | [91](tickets/91-scene-construction-api.md), esteso a tutte le scene di prova |
| Una sola trasformazione: la matrice locale | [90](tickets/90-transform-local-matrix.md) [90a](tickets/90a-migrate-transform-trs.md) [90b](tickets/90b-remove-transform-trs.md) |
| Un'iterazione del motore ha un nome | [92](tickets/92-engine-step.md) |
| Una pagina che dice come aggiungere scena, materiale, pass e opzione | [93](tickets/93-extension-and-diagnosis-guide.md) |
| Meno parametri e booleani, nomi senza numero di fase | dentro la passata per modulo |

Restano fuori libreria condivisa e interfaccia C: sono funzioni nuove di F39–F41.

## Passata per modulo

Segue correzioni e struttura, altrimenti si ripulisce codice destinato a sparire. Un modulo per volta, con immagini identiche al genitore:

`core` → `scene` → `rendergraph` e `pipeline` → `renderer` → `platform/metal` → `app` e `imgui` → `testbench` → `shaders` → `tests` → `tools`.

Per ogni modulo: lettura completa; elenco di ciò che si toglie, rinomina o unisce; modifica; conteggio prima e dopo; review indipendente. Il ticket di ogni modulo si scrive quando tocca a lui, sul codice di quel momento.

Gli shader si rinominano per ultimi: cambiano i nomi delle pipeline e l'archivio va rigenerato.
