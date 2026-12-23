# Ticket 28, 24a, 28a e 82: cause, soglie e dipendenze

**Aggiornamento.** Il ticket `lighting-2` (e6f50c8d) ha applicato le correzioni di 28 senza ray tracing, 28a e 82: le tre soglie sono rispettate. Restano aperte le decisioni 28-RT e 24a. Il testo sotto descrive lo stato precedente.

Base letta: 8f0f3872. I percorsi `shaders/…`, `src/…`, `tools/…`, `tests/…` e `.scratch/…` sono relativi a questa cartella. Non ho eseguito build, renderer o programmi GPU. Script di analisi: `scratch/qfour/`.

## Sintesi

| Ticket | Causa | Soglia originale | Serve |
|---|---|---|---|
| 28, `--rt off` | A N·V ≤ 0 il composito lascia il diffuso intero, ma il kernel delle sonde restituisce comunque E, trasmissione e sheen | Raggiungibile (previsto 1,0003) | 3 condizioni nel composito |
| 28, RT | Massimo per pixel di uno stimatore stocastico | Sbagliata: il progetto usa già la media per sfera | Decisione del proprietario |
| 24a | Il criterio boccia anche la build precedente contro se stessa | Sbagliata | Decisione del proprietario e nuove catture |
| 28a | Due formule equivalenti in algebra, diverse in float32 | Raggiungibile (0 px) | Una sola formula, `texXfRotate` |
| 82 | Nessun prodotto ha cambiato ordine: i coseni dello sheen sono ricalcolati | Raggiungibile, da provare | Passare `nl, nv, nh` del chiamante |

Stato comune: implementati e integrati (merge a0dc4c27, de055b64, 4ab53175, 9697c4e4). Nessuno dei quattro è verificato per intero o accettato. Le correzioni qui sotto sono proposte, non compilate e non provate.

## Ticket 28: picco della fornace bianca

### Causa con `--rt off --reflections probes`

- `shaders/reflection_composite.metal:119-121`: se N·V ≤ 0, `envDiffuse = 1`. Il commento dice che nessun trasporto restituisce una stima speculare in quel punto. Le righe 138 e 153 saltano anche 1 − E esteso e 1 − t.
- `shaders/reflection_probes.metal:179`: il kernel delle sonde usa `nv = max(0, dot(n,v))` e non rifiuta. Somma E, sheen e trasmissione dichiarata (`:228`, `shaders/reflection_common.h:231-243`). Solo il termine a dispersione multipla è escluso (`:202`, `:217`).
- L'energia viene quindi contata due volte sull'anello di silhouette.

Verifica con le tabelle DFG e sheen del motore (`s28b.py`):

| Sfere | Somma attuale | Prevista | Misurata | Con la correzione (prevista) |
|---|---|---:|---:|---:|
| 1 e 5, sheen | s + E·s + Es + (1−E)·s | 1,256244 | 1,256244 | 1,00009 |
| 3 e 7, sottile t = 0,5 | 1 + E + 0,5·(1−E) | 1,915852 | 1,915836 | 1,00035 |

Con E(0) = 0,83136 e s = 0,25615. I pixel sopra 1,005 sono 8, con due soli valori, a (858,261), (786,276), (786,443), (858,458) e (606,262), (613,325), (613,394), (606,457).

**Correzione a `gates.md`.** La frase «identici prima e dopo» vale per 4 pixel su 8. I quattro dello sheen valevano 1,3819 con gli shader vecchi e 1,2562 ora.

Il difetto precede il refactoring: la regola nasce in e9569acd (2026-11-14). Per la stessa ragione un dielettrico bianco semplice con `--reflections probes` dovrebbe dare 1,83 sull'anello (previsto, non misurato).

### Modifica minima

In `shaders/reflection_composite.metal:119`:

```metal
const bool noSpecularEstimate=!(nvRaw>0.0f); // every transport drops the multiple-scattering term there
// The prefiltered probe kernel returns E and the declared transmission at N.V <= 0 too: only a traced estimate leaves the base whole.
const bool fullDiffuse=noSpecularEstimate&&!(p.flags&REFLECT_COMPOSE_SHEEN_FROM_PROBE);
```

- Usare `fullDiffuse` al posto di `noSpecularEstimate` alle righe 121, 138 e 153. Le condizioni sulla dispersione multipla (128, 145, 163) restano.
- Il flag esiste già e vale esattamente «riflessioni da sonde» (`src/platform/metal/reflection_passes.cpp:288`). Non serve nuovo stato.
- Scartata: rifiutare N·V ≤ 0 nel kernel delle sonde. Con GI spenta toglierebbe anche lo sheen, che il composito non riaggiunge (`:202`).

### Con RT la soglia per pixel è sbagliata

- `tools/f15_check.py:219-223` (aa58b66b, 2026-11-13, prima del refactoring) stabilisce la media per sfera ≤ 1,005 per il trasporto stocastico. Il limite per pixel resta al percorso deterministico. Motivo scritto lì: una sfera di metallo puro, che non può guadagnare energia, arriva a 1,013–1,019 su tre semi.
- RF28-2 applica invece `FURNACE_LIMIT` per pixel, nato per una scena con riflessioni spente (`tools/f15_layers.py:43`).

| Cattura | Massimo | Pixel > 1,005 | Medie per sfera (raggio < 48 px) |
|---|---:|---:|---|
| nuovo, RT spento | 1,9158 | 8 | 0,953–1,0001 |
| shader vecchi, RT spento | 1,9158 | 39.796 | 0,953–1,1551 |
| nuovo, RT | 1,1020 | 8.046 | 0,953–1,0008 |
| shader vecchi, RT | 1,4527 | 39.780 | 0,953–1,1557 |

**Decisione richiesta (28-RT):** adottare per il ramo RT la regola già esistente. Il nuovo passa, gli shader vecchi falliscono. Il limite per pixel resta su `--rt off`.

### Prova

- **Rosso:** `new-off.pfm` esistente, 8 pixel sopra 1,005. Un test CPU diretto non c'è, perché il kernel legge texture.
- **Controllo discriminante:** `ctl-off.pfm`, 39.796 pixel sopra soglia.
- **Parità:** 0 px contro il parent con riflessioni SSR e RT. Con `probes` può cambiare solo l'anello N·V ≤ 0: elencare quelle catture come differenza voluta.

```sh
cd <worktree>
env SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0 build/links/<build>/phosphor \
  --scene procedural --bench 2 --material-scenario transmission-rtoff-layered --render-path visibility \
  --geometry-path mesh --rt off --reflections probes --shadows off --lighting legacy --gi off --ao off \
  --lighting-denoise off --reflection-samples 8 --lighting-seed 1 --post --upscaler native \
  --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing \
  --debug-lighting 1 --pipeline-sync --specular-ms on \
  --capture-linear OUT.pfm --capture-linear-frame 127 --capture-linear-signal hdr
# RT: --rt on --reflections rt --capture-linear-accumulate 112
```

## Ticket 24a: RMSE grezzo di ReSTIR GI

### Che cosa si può dire oggi

- Le sequenze `new-s*` e `old-s*` non esistono più in `build/links/gates/rf24a`. Restano log, `snapshot/` e due riferimenti. «30 frame, peggiore 0,37» viene da `gates.md` e non è ricalcolabile.
- Il codice fa ciò che il ticket dichiara: nessuna età, limite 16 (`shaders/restir_gi.metal:55`, `src/renderer/gpu_types.h:1105`, `src/renderer/gi_reservoir.h:85`).

### Perché la soglia è sbagliata, a prescindere dal refactoring

1. **Boccia due build identiche.** Il criterio è: media di 3 semi nuovi − media di 3 semi vecchi > escursione dei 3 vecchi. Con due campioni della stessa distribuzione gaussiana scatta nel 7,25% dei frame: circa 14 frame su 199 (`s24aa.py`). Con code pesanti sale a 40–59 (lognormali di prova).
2. **Simulazione vecchio contro vecchio.** Usa 52.000 pixel, 16 ripetizioni e campioni lognormali (`s24sim.py`).
   - Vecchio contro vecchio: da 6 a 68 frame falliti, scarto massimo da 0,26 a 7,41.
   - Nuovo contro vecchio: da 0 a 26 frame falliti.
   - RMSE medio sui frame 33–199: 1,587 → 0,882.
   - Il modello non ha riuso spaziale né crescita dell'atlante.
3. **Il riferimento non è convergente.** `ref.log` dichiara `converged: true` con soglia 10,0, mentre il valore predefinito dello strumento è 0,02 (`tools/f12_reference.py:511`).
   - Fra 16 e 64 campioni l'RMSE grezzo relativo è 1,42. Il 95% dell'errore quadratico sta nello 0,1% dei pixel (52 su 51.900), contro una mediana di 0,157.

**Limite.** Questo invalida il criterio, non dimostra che il nuovo codice sia migliore sull'RMSE grezzo. I 30 frame osservati superano il massimo simulato per nuovo contro vecchio (26): serve ripetere la misura.

**Costo reale da dichiarare.** Con segnale stazionario e senza riuso spaziale, il limite 16 ha più rumore atteso del vecchio nei frame 17–32, fino al 6,55% al frame 32. Dal 33 in poi il rumore medio scende da 0,313 a 0,175 (unità: deviazione di un campione). Nel modello del ticket, dove l'indiretto cresce, nessun frame peggiora oltre il 2% (`.scratch/refactoring/proofs/L08-gi-age.out`).

Nessuna modifica del codice soddisfa la soglia alla lettera, perché fallisce anche a codice invariato. Togliere l'età con limite 32 peggiora 11 frame su 200 nel modello. Un limite variabile nel tempo aggiunge stato.

### Decisione richiesta (24a), da fissare prima di misurare

- 12 semi per build. Per ogni seme un solo valore: RMSE medio nelle finestre 1–16, 17–32 e 33–199.
- Test di permutazione a una coda, livello totale 1%, sull'ipotesi «nuovo peggiore».
- Riferimento convergente secondo lo strumento (0,02), oppure motivazione scritta di un altro valore.
- Accettare o rifiutare esplicitamente il costo atteso nei frame 17–32.
- Mediana (0,162 → 0,144) e sfarfallio (0,43 → 0,15) restano misure di supporto, non un sostituto scelto a posteriori.

### Prova

- **Rosso CPU:** `rf.24a.static_history_has_no_period` (`tests/test_gi.cpp:416`), col mutante che ripristina `age < 32`.
- **Controlli:** parent contro parent deve passare; limite 32 senza età deve risultare più lento fra i frame 32 e 80; `--debug-gi-corrupt pdf` deve fallire (già visto: 300 su 300).
- Conservare i PFM in una cartella durevole con SHA della build.

```sh
env SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0 build/links/<24a|batch3>/phosphor \
  --bench 6 --lighting-scene cornell --render-path visibility --rt on --lighting restir --gi restir \
  --warmup 0 --fixed-timestep --no-ui --offscreen --no-vsync --resolution 640x360 --frames 200 \
  --lighting-seed <1..12> --capture-linear-sequence DIR --capture-every 1 --capture-linear-signal indirect-diffuse
```

## Ticket 28a: 2 e 1 pixel con trasformazione ruotata

### Causa

- **Pila di strati:** ruota il vettore in 2D con `texXfRotate` (`shaders/material_shading.h:315`, `:331`).
- **Materiale singolo:** ruota la base in 3D con `texXfFrame` (`:714` anisotropia, `:738` coat).
- Le due formule coincidono in algebra, non in float32. Su 400.000 casi a 90° il 74% delle normali differisce, al massimo di 2,1e-7 (`fin.py`).
- Pixel, tutti a un livello di 255: coat (1849,790) 189/188 e (1484,1075) 211/210; aniso (1200,923) 218/217.
- Senza rotazione le coppie sono identiche. La fusione a peso 1 restituisce il vettore esatto (`src/renderer/layer_blend.h:144-147`, `shaders/material_shading.h:404`).

### Modifica minima: soglia 0 raggiungibile

In `shaders/material_shading.h`, ramo `else if (anisoOn)` (da riga 710):

```metal
const float3 an = anisotropyOf(e1, textures, in.uv, in.uvDx, in.uvDy, xf);
const float2 d = texXfRotate(xf, TT_SLOT_ANISOTROPY, float3(an.xy, 0.0f)).xy; // as in the layer decode
anisoDir = Tn * d.x + B * d.y;
anisoStrength = an.z;
```

e per il coat (righe 735-742):

```metal
if (!coatBlended) cn = texXfRotate(xf, TT_SLOT_COAT_NORMAL, coatNormalTexel(e0, textures, in.uv, in.uvDx, in.uvDy, xf));
coat.normal = normalize(Tn * cn.x + B * cn.y + N0 * cn.z);
```

- Cadono due rami e la soglia non cambia. La normale di base (`:727`) può seguire la stessa forma: `texXfFrame` resterebbe senza chiamanti e si eliminerebbe. Non serve al gate.
- **Differenza voluta:** i materiali singoli con coat o anisotropia ruotati possono cambiare per arrotondamento rispetto al parent. Senza trasformazione devono restare a 0 px.

### Prova

- **Rosso:** RF28A-1 oggi, 2 e 1 px. Il test CPU `tests/test_bsdf_energy.cpp:210` tollera 1e-5 e non può vedere questo scarto.
- **Controllo:** build `28a-oldshaders`, 1.569.923 e 1.588.408 px diversi.

```sh
for b in coat aniso; do for v in weights=0,1,0,0 single=1; do
env SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0 build/links/<build>/phosphor \
  --scene procedural --bench 2 --material-scenario terrain/block=$b/rotate=on/$v --render-path visibility \
  --geometry-path mesh --reflections ssr --lighting-denoise custom --no-ui --fixed-timestep \
  --pipeline-sync --warmup 30 --frames 1 --capture OUT-$b-${v%%=*}.png; done; done
```

## Ticket 82: `sheen-grid-point` prima e dopo

### I numeri da correggere

Confronto `batch5` (9e0ba809) contro `batch6` (e144ca35), 480×270. L'associazione build–commit è dedotta dalle date dei file. `s82.py`:

| Opzioni | Pixel diversi | Scarto massimo |
|---|---:|---:|
| `--rt on --lighting restir --gi ddgi --reflections ssr --lighting-denoise custom` | 681 | 7 ULP (6,0e-8) |
| `--rt on --lighting restir` | 52 | 4 ULP |
| `--rt on --lighting clustered` | 964 | 79 ULP (1,2e-7) |
| illuminazione predefinita | 0 | 0 |

Non è quindi «1 ULP in 681 pixel» con entrambe le modalità. In half float le differenze spariscono. Nell'elenco dei 359 scenari è l'unico che cambia (`g82.out`: 358 uguali).

### Causa

- **Nessun ordine di prodotti è cambiato.** Nell'AIR entrambe le versioni calcolano `(lobo * incident) * NdotL` e poi `fmuladd(result, scale, …)`, con gli stessi flag fast-math.
- È cambiata l'origine dei coseni. Prima il blocco sheen usava `nl, nv, nh` già calcolati (`shaders/materials/di_lobe.h:149`, `:156-157`). Dal commit aa53a759 la riga 181 chiama `sheenLayerLight`, che ricalcola N·L, H, N·V e N·H e aggiunge un'uscita su N·L ≤ 0 (`shaders/materials/light_lobes.h:229-237`).
- N·H entra in una potenza con esponente 0,5/r², circa 102 alla rugosità minima 0,07. Un ULP in ingresso ne produce decine: compatibile con 79, mentre un prodotto riordinato ne darebbe pochi.
- **Non verificato:** il codice macchina finale del driver.

### Righe che ripristinano il percorso, con la regola scritta una volta

`shaders/materials/light_lobes.h`, al posto delle righe 229-237:

```metal
// The sheen over `value` for one light at the caller's cosines; `incident` scales the sheen lobe like `value`.
static float3 sheenLayer(float3 value, SheenParams sheen, float NdotL, float NdotV, float NdotH, const constant float* table,
                         float3 incident) {
    const float scale = bsdfSheenScaleLight(sheen.color, sheen.roughness, NdotV, NdotL, table);
    return value * scale + bsdfSheenLobe(sheen.color, sheen.roughness, NdotL, NdotV, NdotH) * incident * NdotL;
}
static float3 sheenLayerLight(float3 value, float3 N, float3 V, float3 L, SheenParams sheen, const constant float* table) {
    const float NdotL = saturate(dot(N, L));
    if (NdotL <= 0.0f) return float3(0.0);
    const float3 H = normalize(V + L);
    return sheenLayer(value, sheen, NdotL, max(dot(N, V), 1e-4f), saturate(dot(N, H)), table, float3(1.0f));
}
```

`shaders/materials/di_lobe.h:181`:

```metal
result = sheenLayer(result, {lobe.sheenColor, lobe.sheenRoughness}, nl, nv, nh, phosphor::SheenTable, incident);
```

`layerLight` (`light_lobes.h:248`) non cambia. Il parametro predefinito `incident` sparisce. Se il dispositivo non dà 0 px, RF82-1 impone di non prendere il passo: ripristinare il solo sheen di DI.

### Prova

- **Rosso:** 681, 52 e 964 px sulla build attuale. Un test CPU non può essere rosso: con aritmetica esatta le due forme fanno le stesse operazioni.
- **Controllo negativo:** build attuale con `clustered`, deve dare 964. Controllo di stabilità: illuminazione predefinita, deve restare 0.
- Dopo il verde, ripetere i 359 scenari con `scratch/g82.sh`.

```sh
env SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0 build/links/<build>/phosphor \
  --scene procedural --bench 2 --render-path visibility --geometry-path mesh --warmup 0 --frames 4 --no-vsync \
  --no-ui --fixed-timestep --pipeline-sync --offscreen --resolution 480x270 --material-scenario sheen-grid-point \
  --rt on --lighting <clustered|restir> --capture-linear OUT.pfm --capture-linear-frame 3
# terza riga: --lighting restir --gi ddgi --reflections ssr --lighting-denoise custom
```

## Dipendenze reali

Fonte: `blocked_by` dei file in `.scratch/refactoring/tickets/`.

| Ticket | Stato | Dipendenza dichiarata | Che cosa serve davvero | Bloccato dal difetto aperto? |
|---|---|---|---|---|
| 29 | integrato (99be255f) | 28 | Che DI componga il lobo sottile con ior, film e sheen | No, il picco è nel composito |
| 82 | integrato (9697c4e4) | 28, 28a, 06, 07 | Valori corretti dei lobi (28) e parità strato/singolo (28a) | Da 28 no. Da 28a sì, per la decodifica ruotata: finché non è 0 la parità non è provata |
| 56a | integrato (0c477825) | 24a, 56, 63 | La parola dell'età liberata nel record | No per la struttura. Sì per RF56A-2, che usa lo stesso tipo di criterio: con due semi scatta nel 19,6% dei confronti fra build identiche (caso gaussiano). In `gates.md` non c'è un suo esito |
| 45 | integrato (5fed0826) | 07, 21, 23, 24, 25 | **Nessuno dei quattro.** 24 è la parte DI | No. Meno azzeramenti allungano però le storie GI: la nuova misura 24a va fatta sulla testa attuale, oltre che isolata |
| 96 | non integrato, nessun merge trovato | 07, 28 | I pesi in `reflection_common.h` fermi prima dell'esperimento | No, la correzione tocca `reflection_composite.metal`. Usare come base la revisione corretta |
| 28a | integrato | 28 | Solo l'ordine di modifica della stessa funzione | No |
| 99 | aperto | 29, 56a, 82 (28, 24a e 28a per via transitiva) | Esito onesto di ogni gate | Sì, finché restano le due decisioni e le prove sul dispositivo |

## Ordine consigliato

1. Applicare 82 e 28a: file vicini, soglia 0 già definita.
2. Applicare 28 nel composito, con l'elenco delle catture `probes` che cambiano.
3. Portare al proprietario 28-RT e 24a. Solo dopo, catturare i semi.
4. Correggere `gates.md`: 4 pixel identici su 8 per il 28; numeri e causa per l'82; riferimento non convergente per il 24a.

**Prima prova mancante:** `sheen-grid-point` con `clustered` sulla build corretta. Atteso 0 px contro `batch5`.