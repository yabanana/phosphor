# Architettura obiettivo

Nessuna riscrittura. La struttura portabile, il render graph, l'ECS e la memoria reggono: cambiano i proprietari delle decisioni, non le tecniche. Le decisioni aperte stanno in [decisions.md](decisions.md); qui si motivano le scelte e si mostra dove porta il piano.

## Cinque principi applicati al codice esistente

1. **Un dato per frame non nasce in una funzione in cache.** `declare` descrive solo struttura; `prepare` produce i dati. Elimina la classe di errori di L01-01.
2. **Un frame perso non perde dati.** L'ordine attuale resta (D06 rifiutata): il taglio di camera diventa persistente e i recuperi esistenti restano.
3. **Una regola, un posto.** Composizione dei lobi, copertura alpha, record del materiale, elenco delle opzioni, elenco delle pipeline per proprietario.
4. **La storia dipende da ciò che il segnale osserva.** Un cambio invalida solo se altera quel segnale. Il peso temporale è la lunghezza salvata.
5. **La prova osserva il prodotto dall'esterno**, quando può farlo senza provare un codice diverso. I controlli negativi della trasparenza restano nelle pipeline di prodotto proprio per questo.

## Proprietari

```mermaid
flowchart LR
  subgraph shell[AppShell]
    W[finestra, input, UI]
  end
  subgraph scene[SceneRuntime]
    E[ECS, SceneStore, camera, tempo]
  end
  subgraph render[FrameRenderer]
    R[contesto, pipeline, moduli, grafo e chiave]
    H[ViewHistory]
    T[TransparencyCoordinator]
  end
  subgraph obs[Osservatori]
    B[BenchmarkRecorder]
    S[SelfChecks]
    C[CaptureSet]
  end
  W --> E
  E -- "dati del frame" --> R
  R --> H
  R --> T
  R -- "FrameRecord in sola lettura" --> obs
```

Il diagramma mostra i proprietari logici. Il piano ne estrae quattro: `ViewHistory` (74a), `BenchmarkRecorder` (71), `SelfChecks` e `CaptureSet` (72), e separa preparazione e dichiarazione del frame (74). Shell, scena, renderer e trasparenza restano raggruppamenti dentro `Engine`: una classe per ciascuno sposterebbe campi senza un chiamante che lo chieda.

`Engine` ha oggi 190 campi, contati a mano (191 secondo la CLI): 22 vanno alla shell, 13 alla scena, 27 al renderer, 9 alle storie, 28 alla trasparenza, 38 alle misure, 44 agli autotest, 9 alle catture ([L01](review/L01.md)). Spostarli non riduce il codice da solo. Riduce ciò che si deve sapere per cambiare una parte.

Sequenza del frame:

```
eventi → pipeline → scena: avanza e sincronizza
→ acquisizione (se manca: recupero) → storia: inizio vista
→ renderer: prepare (dati) → declare solo se la chiave cambia (struttura)
→ esecuzione → invio → storia: pubblica
→ osservatori
```

## Confronto delle scelte principali

A è l'intervento minimo. B toglie l'ipotesi più costosa. In grassetto la scelta consigliata.

| Scelta | Correttezza | Semplicità e stato | Prestazioni | Verificabilità | Migrazione |
|---|---|---|---|---|---|
| **Ordine del frame** · A correggere i recuperi | restano casi da coprire | cresce il codice di recupero | uguale | un test per recupero | bassa |
| **B acquisire prima** ([D06](decisions.md)) | la perdita non esiste | cade il bit di copia intera e due funzioni di ripristino | drawable tenuto più a lungo: da misurare | modello a stati più piccolo | media, cambio di contratto |
| **Hazard fra frame** · A aggiungere i lettori | copre il caso semplice | altra regola | uguale | enumerazione, resta un caso con due code | bassa |
| **B barriera di inizio frame** ([D03](decisions.md)) | 0 violazioni nel modello | cade il calcolo per import | può ridurre la sovrapposizione: da misurare | enumerazione completa | bassa, conferma sul dispositivo |
| **Invalidazione delle storie** · **A togliere le cause estranee** (subito) | conservativa | meno cause | meno frame rumorosi | caso per caso | bassa |
| **B movimento con rifiuto locale** ([D04](decisions.md), poi) | richiede limiti di ritardo | una causa sola | convergenza in moto: da misurare | riferimento dinamico | media, cambia F10 e F12 |
| **Scomposizione di `Engine`** · **A per proprietari** | invariata | un proprietario per campo | invariata | dump del grafo e report identici | graduale |
| B interfaccia comune a tutti i pass | invariata | un livello in più, nessuna decisione in meno | invariata | uguale | alta |
| **Opzioni** · **A tabella per i 230 rami semplici** | implicazioni valutate una volta | una riga per opzione | fuori dal frame | oracolo sul parser attuale | media |
| B anche i rifiuti in tabella | condizioni meno leggibili | mini linguaggio da mantenere | uguale | peggiore | alta |
| **Lobi dei materiali** · A una quadratura comune | corregge un percorso | restano quattro copie | uguale | parziale | bassa |
| **B due operazioni pure condivise** | una regola per tutti i percorsi | cinque copie diventano una | da controllare in AIR | provabile su CPU | media |
| **Trattenuta delle modifiche F16** · **A modulo puro** ([D25](decisions.md)) | invariata | politica separata dallo specchio | invariata | fuzz esistente | media |
| B tutto o niente | alcuni delta aspettano | meno casi | uguale | più semplice | alta |
| **Overflow della visibilità** · **A dichiararlo solo se possibile** ([D10](decisions.md), subito) | garanzia intatta | codice invariato, 5 pass in meno | fino a 38 byte per pixel in meno con 60a | limite provato con Z3 | bassa |
| B eliminare gemelle e garanzia | sopra il limite la scena va rifiutata | 889 righe in meno | come A | più semplice | media |
| **C maschera in un campo libero** (poi) | garanzia intatta | 889 righe di prodotto in meno | da provare sul dispositivo | shader compilati, immagine non verificata | media, richiede D22 |

## Interfacce per chi usa il motore

**Creare un oggetto** ([91](tickets/91-scene-construction-api.md)). Oggi il toro di esempio richiede 32 righe e quattro regole implicite.

```cpp
const MeshHandle torus = scene.uploadMesh(ProceduralMeshes::generateTorus(1.5f, 0.5f, 64, 32));
const EntityID gold = scene.spawn({.mesh = torus, .local = pose, .material = goldMaterial});
scene.setLocal(gold, nextPose);
```

Restano visibili matrice locale, proprietà del materiale, geometria immutabile dopo il caricamento e accesso ECS per gli aggiornamenti in massa.

**Incorporare il motore** (catalogo, F39–F41). `Engine(config, surface)`, `load(scene)`, `step()`. Restano visibili thread proprietario, costo di un cambio di scena, fallimento di un passo e tagli di camera.

**Aggiungere un pass.** Un elenco di moduli da cui derivano chiave e collegamento delle risorse. L'ordine resta scritto a mano, perché è una decisione.

**Aggiungere una proprietà di materiale.** Resta un'operazione con molti passaggi: ABI, texture, permutazioni e archivio delle pipeline sono vincoli reali. Il piano offre una guida e un solo punto di composizione, non un sistema di plugin.

## Che cosa non si fa

- Nessun livello RHI, nessuna astrazione per altre piattaforme.
- Nessuna interfaccia virtuale comune fra pass con ingressi diversi.
- Nessuna sostituzione dell'ECS: una valutazione di Bevy appartiene a F39–F41.
- Nessuna fusione fra stimatore e campionamento nei materiali.
- Nessuna riga tolta a scapito di una garanzia: l'obiettivo di dimensione è in [11](11-riduzione.md), quello di chiarezza in [12](12-standard.md).
