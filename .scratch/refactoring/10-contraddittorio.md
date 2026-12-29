# Contraddittorio

Quattro revisori che non avevano partecipato alla review hanno provato a smentirla. Hanno riletto il sorgente e rieseguito le prove CPU meno costose. Le obiezioni più pesanti sono state ricontrollate dal coordinatore prima di accettarle.

| Rapporto | Oggetto | Esito |
|---|---|---|
| [A](review/contraddittorio-A.md) | 25 rilievi S1 e S2 di L01–L07 | 0 confutati, 14 confermati, 11 corretti |
| [B](review/contraddittorio-B.md) | 16 rilievi S2 di L08–L14 | 0 confutati, 7 confermati, 9 corretti |
| [C](review/contraddittorio-C.md) | piano, dipendenze, garanzie, gate | 23 obiezioni, 3 gravi |
| [D](review/contraddittorio-D.md) | necessità e semplicità | 16 obiezioni |

## Che cosa è cambiato

Il piano è passato da 122 a 106 ticket e ora distingue nucleo, secondo giro e catalogo ([08](08-piano.md)).

**Il metodo di confronto.** Ogni gate confrontava con una base che gli stessi ticket avrebbero reso vecchia. Ora usa la revisione genitore, e chi cambia immagini ricongela ([09](09-parita.md)). Le correzioni d'immagine aspettano i gate di identità di F17 (D01).

**Correzioni che avrebbero fatto danni.**
- 19 avrebbe rifiutato, nel percorso predefinito, mesh che oggi si disegnano intere.
- 44 avrebbe perso input e tempo a ogni drawable mancato.
- 56 toglieva una funzione con due chiamanti, creduta senza uso.
- 24 applicava alla GI una conclusione provata solo per la luce diretta. Il modello GI ora esiste: togliere solo l'età peggiora 11 frame su 200, con tetto 16 nessuno. La GI è il ticket 24a.

**Gate che non vedevano il difetto.**
- 10: catturava solo frame ricompilati, dove l'errore non compare.
- 23: con una sorgente emissiva dava zero prima e dopo.
- 40: non provava il frame precedente né gli stadi Vertex e Object|Mesh.
- 45: il limite sul ritardo valeva solo per cause che durano più frame. La parte sul movimento è ora 45a.

**Soluzioni più semplici.**
- 60b: le pipeline gemelle dell'overflow si sostituiscono con un campo libero, senza perdere la garanzia. Gli shader modificati compilano in una copia; l'immagine non è provata sulla GPU.
- 70: controlla la chiave del grafo con una diagnostica del compilatore, senza tipi nuovi.
- 50 precede 40: prima si toglie l'ottimizzatore, poi si riscrivono le barriere.
- 32: una maschera di viste, 5 file invece di 14.
- 53: la rimozione di MetalFX denoised passa da cinque ticket a due, uno per gli strumenti e uno per il motore.

**Tolti dal piano.** 48a, 54a (fuso in 54), 53a, 53c e 53d (fusi in 53), 61a, 64, 64a, 73b, 73c, 74b, 74c, 74d, 75a, 77a, 80, 84a, 92a, 95c, 96a, 97a. Spostavano campi, rinominavano, oppure ottimizzavano senza un collo di bottiglia misurato. Aggiunti: 02a, 24a, 45a, 60b, 74e.

**Severità abbassate a S3.** L01-03, L07-04, L10-02, L14-02.

## Obiezioni respinte o accolte in parte

- **28a dentro 82.** No: 28a corregge un S2 visibile, 82 ammette zero pixel diversi.
- **81 insieme a 22.** No: 22 corregge tre argomenti, 81 unisce copie e attende D22.
- **Togliere i tre `mutable` della camera scriptata.** No: basta conservare subito la risposta nell'unico chiamante di prodotto.
- **97 solo nel catalogo.** No per il filtro delle righe, che toglie un ciclo doppio (22 righe nette). Sì per la misura dei tempi.
- **Togliere gli esperimenti di prestazione.** Restano 95b nel secondo giro e 96, 96b nel catalogo: il mandato chiede esperimenti riproducibili.

## Che cosa ha retto

- Tutti i difetti S1, con le prove rieseguite dove possibile su CPU.
- Le rimozioni 50, 51, 54, 57, 58, 63 e 65a: lettori seguiti uno per uno.
- Il grafo delle dipendenze senza cicli e la proprietà dei file.
- L'ordine «acquisire, poi simulare», purché unito alla rimozione dei recuperi.

## Secondo passaggio

Due revisori hanno riletto il nucleo corretto e i ticket collegati: [E](review/contraddittorio-E.md) (12 problemi) e [F](review/contraddittorio-F.md) (10). Tutti accolti.

- **Gate F17 non considerati.** Il piano guardava solo le catture. F17 ha gate anche su opzioni, schema del report e testo del motore: 51 e 74e passano dopo la sua chiusura, il numero di schema resta 14 fino ad allora.
- **Controlli che fallivano per il motivo sbagliato.** In 23 e 24 il parser rifiutava l'opzione scritta nel ticket: il controllo sarebbe risultato valido senza provare nulla.
- **Doppio movimento in 44.** Il primo passo avrebbe applicato due volte lo stesso input: lo spostamento avviene ora insieme all'acquisizione.
- **Soglia assente in 16** e **ripetibilità non garantita in 07**: aggiunte.
- **95** crea nuove coppie di storie: entrano nell'oracolo di 05 prima dell'integrazione.
- **Ordine**: il nucleo precede il secondo giro in ogni file conteso; 45 segue 21, 23, 24 e 25; 27 non cambia immagini di riferimento e torna in prima fase.

Queste ultime correzioni hanno superato il controllo automatico, non un terzo revisore.

## Limiti

Nessuno ha usato la GPU. Al primo passaggio i revisori hanno letto per intero circa 50 ticket e di tutti hanno controllato i metadati. La ricerca di difetti mancati è stata mirata, non esaustiva: ha trovato un S3 e un S4 nuovi, più i lettori PFM divergenti (L12-12).

Le decisioni del proprietario del 2026-12-22 sono successive a questa revisione: base `main`, F17 in pausa, cinque ticket declinati. I passaggi che citano l'attesa di F17 o i ticket 44, 44a, 50, 51 e 52 descrivono il piano di allora.
