# Pulizia dell'albero

Base: `cdaf4955`. Nessun sorgente modificato. D26 e la parte di D24 sugli script restano decisioni del proprietario: qui ci sono le prove e l'elenco pronto. Le righe sono quelle di `proofs/count_code.py` (senza vuote e commenti), salvo dove è scritto «fisiche».

## Esito

| Voce | Oggi | Dopo | Tolte |
|---|---:|---:|---:|
| `legacy/` | 12.488 | 0 | 12.488 |
| `bench/` | 35.840 | 14.817 | 21.023 |
| `tools/` | 120.937 | 118.375 | 2.562 |
| `CMakeLists.txt` e `cmake/` | 909 | 833 | 76 |
| **Totale del ramo** | **376.532** | **340.383** | **36.149** |

I numeri «dopo» vengono da una copia di prova con le cancellazioni applicate, non da una stima. Il totale comprende `.scratch/` e i file aggiunti dopo `635f0134`, quindi supera i 369.928 di 11-riduzione.

Tre cose cambiano rispetto a [11-riduzione](../11-riduzione.md):

1. Gli esperimenti chiusi non vanno a zero: ne restano 3.025 righe su 24.048, perché tre pezzi hanno ancora un lettore vivo.
2. I «16 ticket F17 che citano `bench/`» sono quasi tutti `src/testbench/`. Su `phase/f17` (`81d38a9c`) i file di ticket con quella stringa sono 15, e solo 3 parlano davvero di `bench/`: 29b e 38b in generale, P09 di un futuro `bench/f17_spike` che non esiste. Nessuno cita una cartella chiusa o `legacy/`. F17 non blocca niente.
3. Dei 26 script, 5 conviene tenerli.

## Chi legge che cosa

Nessuna di queste cartelle è eseguita da CI o CTest. La CI macOS compila però tutti i target (`cmake --build build`), quindi «compilata» vuol dire anche tempo di CI.

| Cartella | Righe | Compilata | Prova eseguita | Evidenza citata | Esito |
|---|---:|---|---|---|---|
| `legacy/vulkan` | 12.488 | no | no | README, LICENSING, RENDERER, ROADMAP, F0, F11, F12, CLAUDE.md | **togliere** dopo modifica dei documenti |
| `timestamp_spike` | 740 | sì | no | opt-log | **togliere** con il blocco CMake |
| `agx_link_stress` | 260 | sì | a mano, `tools/agx_link_stress.py` (75) | ticket F15 24 | **togliere** con lo script. Il crash AGX resta aperto e non riprodotto |
| `f16_spike` | 5.935 | sì | no | opt-log, 16 file in `.scratch/f16`, commenti in `oit_layout.h` e `rt_consumer.cpp` | **togliere** prima di ridurre F9: ne usa `f9_common` e gli shader |
| `f5_spike` | 5.339 | sì | a mano: CLAUDE.md prescrive F5-K2 e F5-K3 | opt-log, F5 | **togliere** dopo modifica di CLAUDE.md e dell'aggancio in `transforms.metal` |
| `f6_spike` | 701 | sì | a mano: CLAUDE.md nomina F6-S3 e F6-S4 | opt-log, F6, OPT-3 | **togliere** dopo modifica di CLAUDE.md |
| `f9_spike` | 6.318 | sì | **S4 sì** | opt-log, F9, F14.4 | **ridurre a S4** (1.657) |
| `f8_spike` | 943 | no | **sì**, a ogni nuova versione di MetalFX | 12 documenti | **ridurre** a 395 |
| `barrier_spike` | 973 | sì | **prevista** dai gate RF40-1 e RF40-2 | opt-log, playbook, ROADMAP, `barrier_plan.h` | **tenere** fino al ticket 40 |
| `f13_budget` | 518 | no | a mano | 4 documenti F13/F14 | **togliere** prima degli script F12: importa `f12_oracle_validate` |
| `metalfx_denoised` | 262 | no | no | 4 documenti F13/F14 | **togliere**; correggere i ticket 53 e 53b, che dicono «restano» |
| `opt0_spike` | 1.421 | no | no | opt-log | **togliere**; il contatore vivo è `tools/air_ops.py` |
| `opt1_spike` | 638 | no | no | opt-log | **togliere**; l'ottimizzatore resta e non lo usa |
| `bench/results` | 0 | no | letto da `soc_model` e roofline | opt-log, playbook | **tenere**: sono i dati citati, non codice |

### Perché tre pezzi restano

- **`f9_spike`, solo S4.** È l'unico programma che produce `assets/manifests/sponza.rtproxy.json` (procedura in `tools/rt_proxy_cook/README.md`). `tools/f9_check.py` usa quel file. Il manifest contiene l'impronta di vertici, mesh e indici: un ticket che cambia il caricamento di Sponza può obbligare a rigenerarlo. Restano `s4_proxy.cpp`, `f9_common.{h,cpp}`, `f9_rt.h`, `f9_trace.metal`, `s4_proxy.metal` e il README ridotto a S4.
- **`f8_spike`, solo il riproduttore.** L'avviso in `metalfx_lifetime.cpp` e `HARDWARE_VALIDATION.md` chiedono di rilanciarlo a ogni nuova versione di MetalFX; è successo con la 41.1. Restano `metalfx_lifetime_matrix.mm`, `run_lifetime_matrix.py` e il README. Restano anche `APPLE_FEEDBACK.md` e `apple_feedback_repro.m`: è una segnalazione per Apple mai inviata, decide il proprietario.
- **`barrier_spike`.** Il ticket 40 vi aggiunge quattro casi. Dopo la sua chiusura si toglie.

### `bench/soc`

- Non dipende da ciò che esce: include solo i propri file, `core/process.h` e `diagnostics/soc_results.h`. Due commenti nominano altre cartelle (`b18_barriers.cpp:2`, `soc_bench.cpp:30`).
- Al contrario, F5, F6, F9 e F16 compilano `harness.cpp` e `soc_bench.cpp`. Con S4 la macro `SOC_RESULTS_DIR` serve ancora.
- Senza `s1e_heap_release.cpp`, `Context::submitAsync` resta senza chiamanti e va tolta. `waitIdle` resta solo a uso interno.

## I 26 script del ticket 98

Riverificati: ci sono tutti, 3.947 righe fisiche e 3.502 contate. 17 non sono raggiunti da nulla. Gli altri 9 compaiono solo in `f16_gpu_process_set.json`, che elenca processi da sorvegliare e non li avvia. Con lo stesso criterio ne emerge un ventisettesimo, `f9_bench`: **va tenuto**, perché `HARDWARE_VALIDATION.md` lo prescrive per i dispositivi futuri.

| Esito | Script | Motivo |
|---|---|---|
| **Tenere** (5) | `f10_quality` | la forma chiusa della penombra serve ai ticket 07a e 21 |
| | `f10_f12_check` | lo importa `f10_quality` |
| | `f15_lobe_guide_coplanar_check` | unica prova che usa `--debug-lobe-guide-no-rog` |
| | `f15_layers_archive` | raccoglie le pipeline a strati per l'archivio; serve fino alla rinomina degli shader |
| | `f15_encoding_check` | ha un test che passa: il ticket 98 lo registra |
| **Togliere** (21, 2.445 righe) | `f7_f8_bench`, `f11_energy_check`, i 12 di F12, i 2 di F13, `f15_coat_emitter_check`, `f15_coat_only_check`, `f15_layers_timing`, `f15_module_ab`, `f15_subsurface_emulation` | nessun chiamante e nessun ticket aperto che li esegua |

Escono con loro `tools/test_f12_gi_cost.py` (34, non registrato) e `tools/f12_receiver_barycentric.cpp` (8). Limite: la ricerca è per nome. Se una persona ne lancia uno a mano, lo sa solo lei.

## Ordine di rimozione

Un commit per passo. L'ultima revisione che contiene tutto è `635f0134`, già su `origin/main`: è quella da scrivere nei documenti.

1. **`legacy/`** (119 file). Modificare `CLAUDE.md:91-92`, `README.md:52`, `docs/LICENSING.md` (materiale di terzi), `docs/RENDERER.md:23` e `:211`. ROADMAP, F0, F11 e F12 restano: raccontano da dove venivano gli algoritmi.
2. **Cartelle non compilate**: `opt0_spike`, `opt1_spike`, `metalfx_denoised`, `f13_budget`. Togliere `graph_solver` da `graph_select.py` e `graph_scenarios.sh`, e il rinvio in `f13_reference.py:487`.
3. **`f16_spike`**. Blocco in `App.cmake`, voce in `PHOSPHOR_GPU_EXECUTABLES`, commenti in `oit_layout.h` (2) e `rt_consumer.cpp` (1).
4. **`f5_spike` e `f6_spike`**. Come sopra; `CLAUDE.md:212` e `:235`; commenti in `cull_reference.h:7`, `meshlet_cook.cpp:11`, `soc_bench.cpp:30`. Aggiornare i ticket 20 e 90b, che citano file di F5.
5. **`kDropAppend`** in `shaders/transforms.metal`: lo accende solo F5-K3. Commit separato, perché tocca uno shader.
6. **`timestamp_spike` e `agx_link_stress`**, con `tools/agx_link_stress.py`. Blocchi CMake; voce in `f16_collect.py:27`.
7. **`f9_spike` ridotto a S4** (escono 4.661 righe) e `submitAsync` dall'harness.
8. **`f8_spike` ridotto**: escono `denoised_encode.mm`, `denoised_native_spike.patch`, `isolated_temporal_probe.mm`, `metalfx_arc_lifetime.swift`, `metalfx_lifetime.mm` (548 righe più la patch). Accorciare il README.
9. **I 21 script**, dopo il passo 2. Commenti in `material_validation.cpp:678` e `terrain_fixture.h:45`.
10. **Elenco dei processi GPU**: togliere da `f16_gpu_process_set.json` 7 binari e 6 script. Il modello `*_spike` resta. Togliere `agx_link_stress` anche da `test_gpu_process_watch.py`.
11. **Documenti**: sostituire con la revisione gli 11 collegamenti che si rompono, in 7 file: opt-log (4), metalfx-lifetime del 2026-10-03 (2), F8_METALFX_LIFETIME, F10_F14_HANDOFF e i tre del passo 1. Le citazioni senza collegamento restano.
12. **Dopo il ticket 40**: `barrier_spike` (973).

Restano senza chiamanti, da togliere altrove: `PHOSPHOR_DIAGNOSTIC_DENOISE_REFERENCE` e `PHOSPHOR_DIAGNOSTIC_AERIAL_REFERENCE`, accese solo da `f13_budget/quality.py`, con il ramo `ATMOSPHERE_REFERENCE_AERIAL`; lo scenario `clearcoat-grid-coat-only-sun`, usato solo da `f15_coat_only_check` e dai test.

## Prova che nulla si è rotto

**Già fatta, su una copia.** Con le cancellazioni e le modifiche CMake dei passi 1–4 e 6–9. Non erano applicati il passo 5, la rimozione di `submitAsync` e le modifiche a commenti, documenti ed elenco dei processi:

- 148 file di test Python prima, 147 dopo: l'unica differenza è `test_f12_gi_cost.py`, tolto apposta. 130 passano prima e 129 dopo.
- I 18 che non passano sono gli stessi prima e dopo. Qui mancano Mitsuba, Pillow, Hypothesis, Z3 o la cartella generata, uno va oltre 240 s e alcuni vanno lanciati dalla loro cartella. Tre di questi ultimi, rilanciati nel modo giusto, passano in entrambe le copie.
- `20a-denoised-factory.patch`, che modifica `App.cmake`, si applica ancora.

**Non fatta:** configurazione CMake, compilazione, test C++ e `test_f16_decal_module.py`, che legge `App.cmake` e richiede gli header generati.

**Da fare a ogni passo**, solo CPU:

```bash
cmake -S . -B build -G Ninja -DPHOSPHOR_NO_GPU_RUN=ON && cmake --build build   # tutti i target
ctest --test-dir build --output-on-failure
python3 -I tools/test_gpu_process_watch.py                                     # non registrato in CTest
rg -n '<nomi tolti>' CMakeLists.txt cmake src shaders tests tools bench CLAUDE.md README.md runbooks
python3 -I .scratch/refactoring/proofs/count_code.py .
```

- La prova decisiva è `cmp` su `phosphor.metallib` prima e dopo: i passi 1–4 e 6–11 non toccano il codice degli shader, quindi deve essere identico. Se le informazioni di debug lo impediscono, si confronta l'AIR.
- Al passo 5 si confronta l'AIR di `transforms.metal`: il ramo è già costante e falso, quindi le istruzioni devono coincidere.
- Nella ricerca finale sono ammessi i nomi usati come dati di prova in `test_gpu_lock.py`, `test_gpu_process_watch.py`, `test_f16_battery_closure.py`, `test_f16_collect.py` e nel suo rapporto di crash.
- Nessuna prova GPU è necessaria. S4 e il riproduttore F8 vanno però lanciati una volta dal coordinatore dopo i passi 7 e 8.

## Da chiedere al proprietario

1. **D26**: togliere `legacy/` e gli esperimenti, tenendo `bench/soc`, S4, il riproduttore F8 e, fino al ticket 40, `barrier_spike`? Consiglio: sì.
2. **D24**: togliere i 21 script? Consiglio: sì, salvo quelli che lancia a mano.
3. La segnalazione per Apple in `f8_spike`: inviarla, tenerla o toglierla? Finché non decide, resta.
