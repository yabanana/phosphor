# Prova pilota su strumenti e test: famiglia decal

Base letta: worktree `rf-prep` (main 635f0134 più ticket 01, 04, 05, 07). Nessun sorgente modificato, nessuna build, nessuna GPU. Righe = codice non vuoto e non commento, contate come in `proofs/count_code.py` (le docstring Python contano come codice).

## 1. Esito in breve

- Famiglia: 6 strumenti Python 2.531 righe, 7 test Python 4.895, 11 test C++ 10.373. Totale 17.799, esclusi 6 wrapper `.sh`, chiavi, CMake e `.metal`.
- Prototipo su `f16_decal_shade.py` (374 → 148 righe) più un esecutore comune. **32 righe di mutanti (difetti e casi al limite ammessi) rese da un motore finto e 16 casi corretti danno lo stesso verdetto con lo strumento attuale e con il prototipo.**
- Estrapolazione, non misura: strumenti da 2.531 a circa 1.230 righe (−51%), con ipotesi prudente circa 1.810 (−28%); test Python da 4.895 a circa 3.060 (−37%). Per il C++ nessuna stima: non c'è un prototipo.
- **Il pilota non sostiene l'obiettivo strumenti 111.660 → 30.000 (27% del totale):** qui resta circa il 48%.
- I test C++ che leggono testo di shader **non** sono già coperti dal test del preprocessore: quello scopre 2 mutanti su 12. Vanno sostituiti prima di essere cancellati (§5).

## 2. Che cosa scopre ogni controllo

| Controllo | Difetti che scopre |
|---|---|
| `f16_decal_check` (45 casi) | Decal diversa dal materiale equivalente anche per 1 pixel a 8 bit (DEC-1); impronta diversa dal riferimento analitico, maschera di piano o area errata (DEC-2); 1 ULP fuori impronta (DEC-3); decal attiva con risoluzione tile o adattiva; comparsa al fotogramma sbagliato; overflow non decorato non contato; percorso binning non percorso; guida lobi FAIL. |
| Validità della run (nello stesso file, usata da altri 4 strumenti della famiglia) | Timeout, segnale, riga EXIT diversa dal codice di uscita, overflow non forzato, pipeline di ripiego, rapporto assente o illeggibile, PFM malformato, Apple9 non effettivo, conteggio decal errato, fotogrammi rinviati, GPU occupata, budget esaurito, eccezione, sommario non scrivibile. |
| `f16_decal_mask_check` (12) | Riga `DECALS check` mancante, doppia, fuori ordine o FAIL; tessere diverse da 3.600; passata assente; allocazioni GPU nei fotogrammi misurati; contatori del rapporto incoerenti. |
| `f16_decal_overflow` (scene × forme) | Percorso indicizzato di overflow diverso da meshlet per albedo, rugosità, metallo, occlusione, HDR, texture, normale (DEC-6); overflow senza decal. |
| `f16_decal_shade` (16) | Normale oltre 0,2° (DEC-4); guida e resolve oltre 2^-10; bit diversi fuori impronta; emissione diversa da (2; 1; 0,5), anche con SSR; emissione che entra nella guida DI (DEC-7). |
| `f16_decal_texture` (10) | Filtro o derivate errati, p99 dell'errore relativo (DEC-5); pixel con alfa zero modificati; texture 1×1 diversa dalla costante. |
| `f16_decal_attach` (14) | Decal agganciata che tocca pixel altrui (DEC-8); esito dipendente dall'ordine di creazione (DEC-9); decal orfana ancora disegnata; righe risolte non verificate. |
| `test_f16_decal_module` | Codice decal nei moduli base; modulo esatto compilabile senza matematica sicura; siti, fetch, ciclo, normale o emissione assenti dai moduli decal. |
| `test_decal_math`, `_apply`, `_normal`, `_attach`, `_texture` (parte numerica) | Errori di matematica CPU/MSL contro oracoli indipendenti in doppia precisione. |
| `test_decal_mask`, `_scene`, `_overflow`, `_exact_module`, `_sites`, `_probe` (parte non testuale) | Grafo e accessi, estrazione della scena, mappatura delle pipeline, regole dei siti, scene di prova. |

## 3. Stesso difetto, più controlli

| Difetto | Dove è ripetuto | Proposta |
|---|---|---|
| Bit diversi fuori impronta (DEC-3) | `judge_outside` in check, attach, shade (49 righe) | una verifica `SameBits(a, b, outside=…)` |
| Identità async, transients, Apple9 | check, overflow, shade, texture, attach | stessa `SameBits`: con intestazione PFM già verificata, byte uguali e bit uguali coincidono |
| `whole`, `guide-pairs`, `identical` | tre giudici in shade | stessa `SameBits`: tutte le soglie in ULP valgono 0 |
| Overflow non applicato | check, overflow, shade | una verifica `OverflowApplied` |
| Impronta contro riferimento | check, attach (tre funzioni) | una verifica `Footprint` |
| Impronta quasi vuota (90%) | shade, texture, overflow, attach | dentro la verifica che usa l'impronta |
| Righe `DECALS check` e controllo `mask` | mask_check, attach | una verifica `CheckLines` |
| Comando accettato dal motore | 7 file C++ e 5 tabelle Python ridigitate | un elenco di comandi, letto da un solo test C++ (§4) |
| Tabella delle chiavi | ridigitata in 6 test Python | un test di invarianti |

Le verifiche su dispositivo e gli oracoli CPU che toccano la stessa formula **non** sono duplicati: l'oracolo dice quale matematica è sbagliata, il dispositivo dice che il motore la usa. Restano entrambi.

## 4. Struttura minima

```text
tools/capture_run.py        esecuzione, validità, SameBits, LogLine, main (usato anche da f16_blend_ray.py)
tools/decal_check.py        verifiche decal, tabella CASES, tabella CONTROLS
tools/decal_check.sh        unico wrapper
tools/fake_renderer.py      motore finto comune ai test
tools/test_decal_check.py   tabella di mutanti e invarianti
tools/test_decal_module.py  test del preprocessore, più regole di posizione (§5)
tests/testdata/decal-commands.txt   un comando per riga, riesaminato a ogni modifica
tests/support/decal_cases.h         rig, vista e superfici comuni ai test C++
```

Un caso è un elenco di verifiche; una verifica nomina le proprie run. Una coppia non può quindi citare una run che non esiste e un controllo negativo è un caso normale che deve uscire con 1:

```python
"normal-resolve": [NormalAngle("normal-plane", GR, W, G), NormalAngle("normal-sphere", SR, V, S)],
("normal", "normal-lerp"): [LogLine(SL, "…"), NormalAngle("normal-sphere", SL, V)],
```

- Il comando resta `BINARY OUTDIR CASE [--control NAME]` con uscite 0, 1, 2, 3 e `summary.json`: `f16_check.py` non cambia.
- I nomi dei casi diventano i nomi delle chiavi: oggi `apple9`, `async`, `transients` e `temporal` si ripetono fra strumenti.
- `forced`, `timing`, `lobe_guide` e `decal_check` spariscono come parametri: si ricavano dalle opzioni della run.
- L'elenco dei comandi sostituisce tabelle ridigitate e 7 sezioni C++ di lancio (546 righe con i casi di rifiuto, che restano). check, shade, texture e attach hanno 371 run e 297 comandi distinti; overflow e mask si aggiungono. Sono dati, da non presentare come codice eliminato.

## 5. Test C++ che leggono testo sorgente

30 casi in 9 file, circa 2.235 righe di sezione. 15 leggono testo di shader o header, 15 leggono host, CMake o script.

**Costo già pagato dal prodotto:** il ticket 97 toglie da `decal_apply.h` un secondo ciclo che esiste solo perché un test ammette una scansione di bit per file.

Prova eseguita sul preprocessore (CPU), 13 mutanti di shader in una copia temporanea:

| Mutante | Test del preprocessore attuale | Regole di posizione (43 righe, prototipo) |
|---|---|---|
| normale applicata prima della mappa | non scoperto | scoperto |
| emissione prima di `out.color` | non scoperto | scoperto |
| emissione sempre nella guida DI | non scoperto | scoperto |
| `decalKey` fuori dal blocco | scoperto | non scoperto |
| `surface.pixel` assegnato fuori dal blocco | non scoperto | scoperto |
| aritmetica in `decal_hook.h` | non scoperto | scoperto |
| `shade` copiato dopo il test su `applied` | non scoperto | scoperto |
| `float` e divisione in `decals.metal` | non scoperto | scoperto |
| sampler anisotropo | non scoperto | scoperto |
| blocco quad prima della guida | non scoperto | scoperto |
| sito di `forward_surface.inc` perso | scoperto | scoperto |
| secondo ciclo in `decals.metal` | non provato | scoperto |
| `#define` in più e inutilizzato | non scoperto | non scoperto (equivalente) |

I due insieme scoprono 12 mutanti su 13; il tredicesimo non cambia il programma. Le regole di posizione vanno quindi aggiunte prima di togliere i casi C++.

| Casi | Sostituto |
|---|---|
| `_sites` 4 (material_shading, resolve, hook, modulo), `_exact_module` 1 (dieci righe), `_normal` 1, `_texture` 2, `_overflow` 1 (O7 a), `_mask` 1, `_attach` 2 (T15a, T15b) | regole di posizione e conteggi nel test del preprocessore; ciclo di `decalApply` nei casi numerici T5; T15b nel test `rf.97.slot-test-in-loop` |
| `_probe` 3 (chiave storica) | cancellati con il codice dal ticket 54 |
| `_sites` 1 e `_exact_module` 1 (SPECULAR_MS) | `runsShadeSurface` spostata nella parte portabile e provata con una tabella di nomi |
| `_normal` T8 d, `_texture` T11 (bit di debug) | una funzione portabile che calcola tutti i bit insieme: l'ordine non esiste più; sul dispositivo restano i controlli `normal-lerp` e `quad-derivatives` |
| `_exact_module` flag in archive_check e reloader | la metà reloader la toglie il ticket 62; l'altra è ridondante: il modulo rifiuta di compilare senza flag, provato dal test del preprocessore |
| `_exact_module` elenco del reloader | cancellato dal ticket 62 |
| `_scene` 1 (file in CMake) | nessuno: senza quel file il test non si collega |
| `_exact_module` ordine in App.cmake e `binPipeline`; `_sites` nessun `PHOSPHOR_DECAL_MODULE` nei file di build; `_overflow` O7 b–e; `_attach` T15 c, d, e; `_probe` tabella vecchia (2) | **restano**, sul modulo comune del ticket 02: oggi nessuna prova CPU osserva quell'effetto |

Per il ciclo di `decalApply` va prima mostrato che T5 scopre due mutanti: test di visita su `DECAL_APPLY_CHANNELS` e chiave prima del conteggio. Non l'ho provato: richiede una build.

## 6. Copie

**Python, strumenti:** `main` in 6 file (157 righe), `parse_arguments` 6 (122), `run_rig` 5 (87), `judge_outside` 3 (49), `judge_control` 4; `build_command`, `write_summary`, `read_report_file`, `pass_names`, `nonzero`, `difference`, `single` in 2 file ciascuno.

**Python, test:** `FAKE_RENDERER` 6 varianti; `canned`, `prepare`, `run_main`, `report_for`, `literal` in 5 file; `merge`, `log_for`, `load_module`, `summary`, `verdict` in 4; `pfm_bytes` 3 identiche.

**C++:** 58 gruppi di funzioni o strutture identiche nella famiglia, **984 righe di copie in eccesso**. Le maggiori:

| Funzione | File identici | Righe per copia |
|---|---|---|
| `stripNonCode` | 4 | 46 |
| `scanDecalBlocks` | 3 | 33 |
| `codeLines` | 3 | 30 |
| `frozenCommand` | 4 (altri 2 diversi) | 19 |
| `parseArgs` | 9 | 7 |
| `wordCount` | 6 | 10 |
| `readSource` | 7 (l'ottavo non controlla l'apertura) | 7 |
| `splitLines` | 4 | 14 |
| `expectAccepted` | 6 | 8 |
| `computeDesc` | 5 | 7 |
| `frozenBase` | 6 | 5 |
| `nearestPlane` | 2 | 23 |

## 7. Decisione per file

| File | Decisione | Perché non si perde una garanzia |
|---|---|---|
| `tools/f16_decal_check.py` | dividere: 225 righe comuni in `capture_run.py`, resto in `decal_check.py` | stesse regole di validità, scritte una volta |
| `f16_decal_{shade,texture,attach,overflow,mask_check}.py` | fondere in `decal_check.py` | ogni caso resta una riga di tabella con le stesse soglie |
| sei `f16_decal_*_check.sh` | uno solo | identici salvo il nome; mask_check non usa numpy ma può averlo |
| `test_f16_decal_{check,shade,texture,attach,overflow,mask_check}.py` | fondere in `test_decal_check.py` | tabella di mutanti di §8; le tabelle di comandi passano all'elenco |
| parte di riferimento degli stessi test (shade 141 righe, texture 133, attach 42) | spostare in `test_f16_reference_decal.py` | provano `f16_reference.py`, non lo strumento; restano invariate |
| `test_f16_decal_module.py` | tenere, aggiungere le regole di posizione; `HistoryKeyText` esce con il ticket 54 | §5 |
| `tools/f16_reference.py` | tenere | oracolo indipendente |
| `tools/f16_keys/{37b,38b1,38b2,38c,39,40,41}.py` | tenere, cambiare `script` e `rig` | il registro accetta solo chiavi con proprietario uguale al nome del file |
| `tools/f16_keys/42.py` | fuori dal pilota, lo cambia il ticket 54 | valuta `f16_clip_check` |
| `tests/test_decal_math.cpp`, `_scene.cpp`, `_apply.cpp` | tenere, supporto comune; via il caso CMake di `_scene` | oracoli e comportamento |
| `_normal`, `_texture`, `_attach`, `_overflow`, `_exact_module`, `_mask` | tenere la parte di comportamento; testo secondo §5; lancio nell'elenco comandi | i casi di rifiuto del parser restano |
| `_sites.cpp` | tenere le regole `rf.54.sites`, togliere i testi di shader | §5 |
| `_probe.cpp` | tenere scena `decal-clip`, tabella vecchia, O7; la chiave esce con il ticket 54 | il comportamento provato sparisce con il codice |
| `tests/f16/msl/*.metal` | tenere 38b1, 39, 40; `42_decal_key` esce con il ticket 54 | compilano gli header in MSL, prova che il C++ non dà |
| `tests/f16/{36…42b}.cmake` (15 file) | un solo `decal.cmake` | stessi ctest; il glob li registra comunque |

Da aggiornare insieme: `f16_o7_sweep.py` e il suo test, `f16_blend_ray.py`, `f16_battery.py`, 13 manifest in `tools/f16_battery/`, `f16_keys/04.py`, `test_f16_check.py`, `test_f16_battery_manifest_c.py`.

## 8. Mutanti che devono restare scoperti

- **Immagini:** 1 pixel a 8 bit; 1 ULP fuori impronta; 2^-9 dentro l'impronta (2^-11 ammesso); componente negativa della normale; maschera di piano contro grigio 0,5; bit su alfa zero; 5% dell'area con errore 10%; ordine di creazione invertito; margine 0,25; frazione 0,9; 499 pixel di maschera (500 ammessi).
- **Normale ed emissione (provati nel prototipo):** 0,3° scoperto e 0,1° ammesso, su piano, sfera, metà scala e specchiata; guida e resolve a 2^-9; 2e-5 in D1; 5e-5 ammesso e 1,5e-4 scoperto con SSR; 1 ULP nella guida DI; pixel di banda ammesso; pixel interno ammesso fuori impronta; contatore overflow; emissione persa in overflow; impronta quasi tutta banda.
- **Righe del motore:** controllo senza riga o con riga doppia; riga `DECALS check` mancante, doppia, fuori ordine o FAIL; 3.599 tessere; un'allocazione in più; contatori di binning errati; guida lobi FAIL.
- **Validità:** EXIT diverso, segnale, timeout, GPU occupata, budget esaurito, PFM o rapporto malformato, conteggio errato, fotogrammi rinviati, Apple9 non effettivo, variabile `PHOSPHOR_DIAGNOSTIC_*` ereditata, eccezione, sommario non scrivibile → 3; argomenti errati → 2 senza run.
- **Controlli negativi:** ognuno esce con 1 se discrimina e con 0 se non discrimina.
- **Tabella:** opzione persa da una run, segnale tolto da un caso, caso senza chiave e chiave senza caso.
- **Shader:** i 12 non equivalenti di §5.

## 9. Prototipo e misure

Prototipo temporaneo, fuori dal repository. Risultati:

| Prova | Esito |
|---|---|
| Test attuale di shade | 45 su 45 |
| Tabella nuova (32 mutanti, 16 casi corretti) sul prototipo e sullo strumento attuale | stesso verdetto in tutti i casi |
| 23 mutazioni nel codice del prototipo | 22 scoperte; una equivalente (run non valida: senza dati l'uscita resta 3) |
| Banda di bordo giudicata per errore, inserita nello strumento **attuale** (2 punti) | **non scoperta** dal test attuale; scoperta dalla tabella nuova |

| Parte | Prima | Dopo |
|---|---|---|
| `f16_decal_shade.py` | 374 | 148 |
| esecutore comune, una volta sola | dentro ogni file | 89 nuove + 225 già in `f16_decal_check.py` |
| test di shade, esclusi i 141 del riferimento | 595 | 153, più 39 righe di comandi |
| motore finto, una volta sola | in ogni test | 91 |

**Estrapolazione.** Strumenti: 314 comuni + 148 + 1.932 righe degli altri cinque × 0,40 = circa 1.230. Se gli altri si riducessero solo a 0,70, circa 1.810. Test Python: rapporto 0,26 applicato solo a shade, texture, overflow e attach; `test_f16_decal_check`, `_mask_check` e `_module` lasciati interi perché il prototipo non copre le regole di validità. Un solo strumento su sei non dà un margine d'errore statistico.

**Differenze volute rispetto a oggi, da accettare prima di partire:**

1. `emission-ssr` perde la run `E-hdr-ssr-control`, che pubblica un numero sulla parete e non giudica nulla.
2. Escono dal sommario altri numeri mai giudicati: angoli per zona, piano senza ingresso del motore, rapporto con nebbia. Nessun altro strumento li legge.
3. Cinque casi esportano anche lo snapshot del riferimento: più scrittura su disco, stessa immagine attesa.
4. I nomi delle run e lo schema di `summary.json` cambiano; `f16_check.py` chiede solo che il file sia leggibile.

## 10. Ordine e limiti

1. Dopo i ticket 02, 02a, 54, 62 e 97. I gate RF54-1, RF54-2 e RF97-1 chiamano i wrapper attuali: vanno chiusi prima, o aggiornati nello stesso commit.
2. Primo passo: `capture_run.py` e shade, con la tabella di mutanti eseguita su vecchio e nuovo. Poi uno strumento per volta, con lo stesso confronto, cancellando il vecchio nello stesso commit.
3. Poi regole di posizione, quindi cancellazione dei casi C++ di testo. Infine elenco dei comandi e supporto C++.
4. Su dispositivo, il coordinatore esegue una volta tutte le chiavi decal con il vecchio e il nuovo strumento: stesso codice di uscita per ogni chiave e per ogni controllo.

Non verificato: nessuna esecuzione su GPU; nessun test C++ eseguito; l'elenco comandi letto dal parser C++ è solo progettato; texture, attach, overflow, check e mask non hanno un prototipo.
