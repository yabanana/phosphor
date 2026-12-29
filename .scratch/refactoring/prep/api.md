# API per chi scrive una scena

Base: `cdaf4955`. Nessun sorgente modificato. I conteggi sono righe e file trovati per testo in `src/testbench`, salvo diversa indicazione. Dichiarazioni ed esempi sono stati verificati con `clang++ -std=c++20 -Wall -Wextra -fsyntax-only` su una copia di `src` fuori dal progetto: provano che si compila, non che l’immagine è giusta. **Non verificato:** collegamento, esecuzione, immagini.

## 1. Perché cambiarla

| Oggi | Conteggio |
|---|---:|
| `createEntity()` / `addComponent(` | 93 / 232, 19 file |
| `updateMatrix()`: se manca, l’oggetto resta dov’era | 107, 19 file |
| `setVisible(true)`: se manca, l’oggetto non compare e nessuno lo segnala | 53, 19 file |
| `uploadMesh(` con cinque o sei vettori sciolti | 50, 19 file |
| Corpi di `teardown`, quasi solo elenchi di entità | 19 su 19 |
| `GPUMaterial placeholder`, poi `addMaterial`, poi `setMaterialDescription` | 21, 3 file |
| Copie locali di una funzione «crea istanza», «crea luce» o «crea materiale» | 10 nomi diversi |

## 2. Dichiarazioni

```cpp
// scene/ecs.h
class EntityRef {                       // an entity and its incarnation: a recycled id does not match
public:
    EntityRef() = default;              // refers to nothing
    [[nodiscard]] EntityID id() const;
private:
    friend class ECS;
    EntityRef(EntityID id, u32 incarnation);
};

class ECS {
public:
    EntityID createEntity();
    void     destroyEntity(EntityID entity);
    void     clear();                                                 // ids restart from 0, incarnations never do

    template <typename T> T&       addComponent(EntityID entity, T&& component);  // throws: dead entity, duplicate
    template <typename T> const T& getComponent(EntityID entity) const;           // never marks
    template <typename T> T&       modifyComponent(EntityID entity);              // marks; valid until the next add or destroy

    [[nodiscard]] EntityRef ref(EntityID entity) const;               // throws: dead entity
    [[nodiscard]] bool      alive(EntityRef ref) const;
};

// scene/components.h
struct Trs {
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};
    [[nodiscard]] glm::mat4 matrix() const;
};
struct TransformComponent { glm::mat4 local{1.0f}; };                 // relative to the parent, or to the attached instance
struct HierarchyComponent { EntityRef parent; };
struct DecalComponent     { /* as today */ EntityRef attachedTo; };

// renderer/gpu_scene.h
struct MeshHandle      { explicit constexpr MeshHandle(u32 i);      u32 index; };
struct LibraryMaterial { explicit constexpr LibraryMaterial(u32 i); u32 index; };

MeshHandle      GpuScene::uploadMesh(const MeshData& mesh);           // setup only
LibraryMaterial GpuScene::addMaterial(std::string name, const MaterialDescription& description);

// scene/spawn.h
struct MeshObject {
    MeshHandle mesh;                                                  // no default: omitting it does not compile
    glm::mat4  local{1.0f};
    std::variant<MaterialComponent, LibraryMaterial> material;
    bool visible      = true;
    bool castsShadows = true;
    bool isStatic     = false;
};
template <typename T>
concept PlacedComponent = std::same_as<T, LightComponent> || std::same_as<T, ParticleEmitterComponent>
                       || std::same_as<T, DecalComponent>;

EntityID spawn(ECS& ecs, MeshObject object);
template <PlacedComponent T> EntityID spawn(ECS& ecs, const glm::mat4& local, T component);
```

`TestBench::update` e `teardown` ricevono un corpo vuoto. Oggi 4 `update` su 19 sono già vuoti. Il motore chiama `ecs_->clear()` accanto a `gpuScene_->clear()`.

### Differenze dai ticket, da decidere prima di 91

| Ticket | Qui | Motivo |
|---|---|---|
| 91: `spawn(ecs, scene, …)` controlla l’intervallo | senza `GpuScene` | `update(float, ECS&)` non la riceve, e **3 scene creano istanze lì**: `million_instances`, `decal_validation`, `transparency_validation`. L’intervallo lo segnala lo store (48) |
| 91: tipi distinti per mesh e materiale, scartati | adottati | `MeshHandle` compare in 50 righe e 22 file di `src`, `tests` e `bench`. In cambio quattro errori su mesh e materiale non compilano (§5) |
| 91: `addMesh` | assente | `MeshData` e `GeometryStreams` sono lo stesso tipo, tranne `colors`. Uniti, basta `uploadMesh` |
| 91: `setLocal` | assente | inoltra una sola assegnazione; il nome `local` la rende già chiara |
| 90b: il campo resta `worldMatrix` | `local` | per un figlio il nome è falso. Sono 54 righe in 18 file di `src` e `tests` |
| 30: `childOf` + `parentIncarnation` | `EntityRef` | un tipo sostituisce `childOf`, `attachDecal` e due campi, con la stessa regola per figli e decalcomanie |
| — | `modifyComponent` | oggi leggere con un `ECS&` non costante segna la modifica: per evitarlo i test scrivono `as_const` su 183 righe. Dopo il cambio di nome il compilatore trova ogni scrittura rimasta |

Scartate: una classe `Scene` (secondo modo di fare le stesse cose); la generazione dentro `EntityID` (345 righe e 54 file in `src`, e ogni tabella indicizzata per id dovrebbe separarla).

## 3. Tre esempi completi

Righe non vuote della classe, stesso comportamento, versione di oggi scritta per esteso e compilata contro i sorgenti attuali. `getName` e `getDefaultCamera` sono esclusi da entrambe.

| Esempio | Oggi | Dopo |
|---|---:|---:|
| Oggetto che ruota | 36 | 16 |
| Luce con genitore | 60 | 20 |
| Emettitore in moto con decalcomania | 56 | 20 |

### Oggetto

```cpp
class SpinningTorus : public TestBench {
    Trs      pose_{.position = {0.0f, 1.5f, 0.0f}};
    EntityID torus_ = INVALID_ENTITY;
    float    angle_ = 0.0f;

    void setup(ECS& ecs, GpuScene& scene, TextureManager&) override {
        const MaterialComponent gold{
            .baseColorFactor = {1.0f, 0.766f, 0.336f, 1.0f}, .metallicFactor = 1.0f, .roughnessFactor = 0.3f};
        const MeshHandle mesh = scene.uploadMesh(ProceduralMeshes::generateTorus(1.5f, 0.5f, 64, 32));
        torus_ = spawn(ecs, {.mesh = mesh, .local = pose_.matrix(), .material = gold});
    }

    void update(float dt, ECS& ecs) override {
        angle_ += dt * 0.5f;
        pose_.rotation = glm::angleAxis(angle_, glm::vec3(0.0f, 1.0f, 0.0f));
        ecs.modifyComponent<TransformComponent>(torus_).local = pose_.matrix();
    }
};
```

**Oggi servono anche:** elenco delle entità, cinque vettori della mesh, `updateMatrix` due volte, `setVisible`, `setCastsShadows`, un `materialIndex` che il materiale proprio ignora, `teardown`.

### Luce con genitore

```cpp
class LampPost : public TestBench {
    Trs             pose_;
    const glm::mat4 bulb_ = Trs{.position = {0.0f, 3.0f, 0.0f}}.matrix(); // local to the post
    EntityID        post_ = INVALID_ENTITY, light_ = INVALID_ENTITY;
    float           time_ = 0.0f;

    void setup(ECS& ecs, GpuScene& scene, TextureManager&) override {
        const MeshHandle cube   = scene.uploadMesh(ProceduralMeshes::generateCube(0.5f));
        const MeshHandle sphere = scene.uploadMesh(ProceduralMeshes::generateSphere(0.2f, 32, 16));
        post_ = spawn(ecs, {.mesh = cube, .local = pose_.matrix()});
        const EntityID globe = spawn(ecs, {.mesh = sphere, .local = bulb_});
        ecs.addComponent(globe, HierarchyComponent{ecs.ref(post_)});
        light_ = spawn(ecs, pose_.matrix() * bulb_, LightComponent{.type = LightType::Point, .intensity = 40.0f});
    }

    void update(float dt, ECS& ecs) override {
        time_ += dt;
        pose_.position.x = std::sin(time_);
        ecs.modifyComponent<TransformComponent>(post_).local = pose_.matrix();
        ecs.modifyComponent<TransformComponent>(light_).local = pose_.matrix() * bulb_;
    }
};
```

**Il motore non fa seguire un genitore alle luci**, e l’API non lo finge. La gerarchia si risolve sulla GPU, solo per le istanze; `extractLights` ignora `HierarchyComponent`. Il globo, che è una mesh, segue da solo; la luce si riscrive. Se il palo si muovesse con `MotionComponent`, la luce non potrebbe seguirlo: quella posizione esiste solo sulla GPU. Nessuna scena né il caricatore glTF mette oggi una luce sotto un genitore, quindi non aggiungo la funzione.

### Emettitore animato e decalcomania

```cpp
class SmokingCart : public TestBench {
    Trs             pose_;
    const glm::mat4 exhaust_ = Trs{.position = {0.0f, 0.5f, -1.0f}}.matrix(); // local to the cart
    EntityID        cart_ = INVALID_ENTITY, smoke_ = INVALID_ENTITY;

    void setup(ECS& ecs, GpuScene& scene, TextureManager& textures) override {
        cart_  = spawn(ecs, {.mesh = scene.uploadMesh(ProceduralMeshes::generateCube(0.5f)), .local = pose_.matrix()});
        smoke_ = spawn(ecs, pose_.matrix() * exhaust_,
                       ParticleEmitterComponent{.spreadAngle = 0.3f, .rate = 200.0f, .lifetimeMax = 2.0f});
        const Trs side{.position = {0.5f, 0.0f, 0.0f}, // local to the cart, projected along its X
                       .rotation = glm::angleAxis(glm::half_pi<float>(), glm::vec3(0.0f, 1.0f, 0.0f)),
                       .scale    = {0.8f, 0.8f, 0.1f}};
        const u32 logo = textures.loadTexture("assets/logo.png", true);
        spawn(ecs, side.matrix(), DecalComponent{.baseColorTexIndex = logo, .attachedTo = ecs.ref(cart_)});
    }

    void update(float dt, ECS& ecs) override {
        pose_.position.z += dt;
        ecs.modifyComponent<TransformComponent>(cart_).local  = pose_.matrix();
        ecs.modifyComponent<TransformComponent>(smoke_).local = pose_.matrix() * exhaust_;
    }
};
```

La decalcomania segue il carrello senza essere riscritta. L’emettitore no: con un genitore verrebbe rifiutato con un avviso.

## 4. Invarianti

| Invariante | Come la rispetta | Prova mancante |
|---|---|---|
| Ogni scrittura è segnata | scrive solo `modifyComponent`. `spawn` passa da `addComponent`. Riscrivere la stessa matrice non produce aggiornamenti, perché `setInstance` confronta i byte | `getArray<T>()` non costante resta una seconda via |
| Id riusati | `EntityRef` confronta l’incarnazione. `clear()` passa da `destroyEntity` e non azzera `nextIncarnation_` | `rf.30.recycled_parent`, `rf.91.clear_restarts_ids_not_incarnations` |
| Geometria immutabile dopo il caricamento | `update` non riceve `GpuScene`; dopo il caricamento `uploadMesh` lancia (31) | chi conserva un puntatore alla scena lo scopre solo in esecuzione |
| Matrice locale al genitore | il campo si chiama `local`; senza genitore coincide con quella mondo | nessun tipo distingue le due |

Ordine: 30 → 31 → 48 → 90 → 90a → 90b → 91 → 93. Il 92 è indipendente: `Engine::step()` resta privata finché non esiste un secondo chiamante. La guida del 93 descrive questi tre esempi e nient’altro sulla scena.

## 5. Quali errori compilano ancora

Prove di compilazione: 10 usi sbagliati rifiutati. Una ha corretto il progetto: con `EntityRef` aggregato, `HierarchyComponent{cart}` **compilava** e lasciava l’incarnazione a zero. Da qui il costruttore privato.

**Rifiutati dal compilatore:** mesh omessa; entità al posto della mesh; materiale al posto della mesh; numero al posto del materiale; `MeshInstanceComponent` nella seconda `spawn`; `Trs` al posto della matrice; scrittura tramite `getComponent`; id nudo come genitore; id nudo come bersaglio di una decalcomania; `EntityRef` costruito a mano.

| Compila ancora | Che cosa succede | Chiusura |
|---|---|---|
| `MeshHandle{7}` inesistente | non disegnato, contato | 48 |
| `LibraryMaterial{7}` inesistente | oggi usa in silenzio il materiale 0 | 48 |
| Componente doppio | oggi solo `assert` | 30 |
| Luce con `HierarchyComponent` | resta ferma | avviso del 90 |
| **`MotionComponent` su un figlio** | ignorato in silenzio | **scoperto**: da aggiungere al 48 |
| **Genitore invisibile** | anche il figlio sparisce, in silenzio | **scoperto**: da aggiungere al 48 |
| **Id riciclato in `modifyComponent`** | scrive su un’altra entità | **scoperto**: accettato, costo sopra |
| **Riferimento tenuto oltre un `spawn`** | memoria non valida | **scoperto**: solo la regola scritta nella dichiarazione |
| Matrice mondo data a un figlio | posizione sbagliata | nessuna; il nome aiuta |
| Id di entità come indice di texture | texture sbagliata | nessuna: gli indici restano `u32` |
| Emettitore senza `rate` | non emette nulla | nessuna: zero è un emettitore fermo legittimo |
| Scala nulla su una luce | direzione NaN | controllo in `extractLights`, da mettere nel 90 |
| `EntityRef{}` in `HierarchyComponent` | avviso dello store | sufficiente |
| `material` omesso | materiale bianco visibile | accettabile |

## 6. Firme con troppi parametri

`slop.py` conta 42 dichiarazioni con almeno 7 parametri e 26 con almeno 2 `bool`: 65 voci distinte. **Dieci sono falsi positivi**, chiamate o virgole dentro stringhe: `log.h:21`, `blend_gate.h:129`, `decal_apply.h:317` e `:454`, `particle_collide.h:191`, `particle_order_math.h:90`, `transparent_order_math.h:84`, `transparency_pass_rules.h:695`, `:700`, `:714`. Restano **55: 35 da ridurre, 3 da eliminare, 4 da spostare nei test, 13 da mantenere**. Quelle vere con almeno 7 parametri sono 32.

**Limite:** lo script salta le funzioni definite nell’header. Una ricerca separata ne trova altre 47 (22 con almeno 7 parametri, 27 con almeno 2 `bool`), non controllate una per una. Le più lunghe sono formule condivise con MSL: `transmissionShadowSurfaceLn` e `visibilityBarycentrics` (13), `transformSurfaceNormal` (12).

P/B = parametri e `bool` veri, senza le virgole dei template. Percorsi da `src/`.

| Dichiarazione | P/B | Esito | Firma minima o motivo |
|---|---:|---|---|
| `computeUnitTimes` diagnostics/pass_timings.h:41 | 8/1 | riduci | `(span<const u64> ticks, span<const u32> start, span<const u32> end, double tickNs, span<UnitTime> out)`; `UnitTime{float ms; bool valid;}`. Spariscono due coppie puntatore+numero e due uscite parallele |
| `AtmospherePasses` platform/metal/atmosphere_passes.h:29 | 8/0 | mantieni | costruttore, un chiamante, otto tipi diversi: uno scambio non compila; un contenitore nasconderebbe le dipendenze |
| `DirectLightingPasses` platform/metal/direct_lighting_passes.h:11 | 8/0 | mantieni | come sopra |
| `GiPasses` platform/metal/gi_passes.h:15 | 7/0 | mantieni | come sopra |
| `ReflectionPasses` platform/metal/reflection_passes.h:13 | 7/0 | mantieni | come sopra |
| `ShadowPasses` platform/metal/shadow_passes.h:38 | 7/0 | mantieni | come sopra |
| `VisibilityRenderer` platform/metal/visibility_renderer.h:33 | 9/5 | riduci | `(context, pipelines, scene, mesh, Options)`; `Options{bool binning, checks, tileResolve, adaptive, lighting;}` scritto con i nomi. I quattro default non servono: l’unico chiamante passa tutto |
| `prepareFrame` platform/metal/visibility_renderer.h:36 | 11/0 | riduci | via `exposure` e `debugMode`, già dentro `constants`; le quattro dimensioni in `HistoryRegistry::Extent` → 6 |
| `prepareFrame` platform/metal/post_processor.h:35 | 14/2 | riduci | `prepareFrame(const FrameParams&)` con campi nominati: oggi cinque `u32` e due `bool` contigui si scambiano senza errore |
| `prepareFrame` platform/metal/decal_passes.h:83 | 8/0 | riduci | `(slot, constants, nearPlane, Extent, mipBias)` → 5 |
| `prepareFrame` platform/metal/denoise_passes.h:14 | 7/3 | riduci | `(frame, epoch, revisions, bool useDirectLighting, SoftContent)`; `enum class SoftContent {Changed, CameraMoved, Still}`. L’unico chiamante passa `softSignals` costante, e `stationary` vale solo se `softChange` è falso: tre stati, non quattro |
| `setTransparentOverflowSkip` platform/metal/direct_lighting_passes.h:62 | 4/3 | riduci | `(const OverflowSkipFrame&)`; `OverflowSkipFrame{bool skip, control, wanted; u32 listBits;}` costruito una volta: oggi tre chiamate consecutive ripetono gli stessi quattro argomenti |
| `setTransparentOverflowSkip` platform/metal/shadow_passes.h:65 | 4/3 | riduci | stesso valore |
| `setTransparentOverflowSkip` platform/metal/visibility_renderer.h:144 | 4/3 | riduci | stesso valore |
| `setFrame` renderer/overflow_skip.h:121 | 3/3 | riduci | stesso valore |
| `overflowSkipServe` renderer/overflow_skip.h:61 | 3/3 | riduci | `(bool skip, TwinState)`; `enum class TwinState {Absent, Compiling, Final}`: definitivo implica presente |
| `overflowSkipReady` renderer/overflow_skip.h:64 | 3/3 | riduci | `(bool control, TwinState)` |
| `overflowSkipWarning` renderer/overflow_skip.h:67 | 3/2 | riduci | `(const char* pass, bool control, TwinState)` |
| `overflowSkipReport` renderer/overflow_skip.h:323 | 4/2 | mantieni | testo di diagnosi, un chiamante di prodotto; un tipo in più costa più di quanto chiarisce |
| `newTextureView` platform/metal/gpu_memory.h:69 | 7/0 | mantieni | ricalca la chiamata Metal; restano scambiabili solo i due `NS::Range` |
| `check` platform/metal/gpu_scene_check.h:31 | 9/1 | riduci | via `drawGateOpen`, mai passato; il resto in `SceneCheckInput`, condiviso con `compareScene` |
| `compareScene` renderer/scene_check.h:66 | 7/1 | riduci | `(const SceneCheckInput&, const SceneReadback&)`; `gpuDriven` diventa un campo del readback |
| `prewarmAlphaVariants` platform/metal/mesh_renderer.h:113 | 2/2 | riduci | `(const SceneStore&)`: l’unico chiamante passa due getter dello store |
| `onFrameFeedback` platform/metal/metal_context.h:244 | 5/2 | mantieni | privata, un chiamante, argomenti con nome |
| `binPipeline` platform/metal/visibility_renderer.h:187 | 3/2 | mantieni | privata, tre chiamate nello stesso file |
| `prepare` platform/metal/volume_diagnostics.h:21 | 7/1 | riduci | una sola chiamata con `VolumeCheckFrame{…}`: le due funzioni hanno lo stesso unico chiamante, su righe consecutive |
| `temporalState` platform/metal/volume_diagnostics.h:22 | 4/3 | riduci | assorbita da `prepare` |
| `atmosphereSingleScattering` renderer/atmosphere.h:35 | 8/1 | riduci | `(settings, Ray{point, direction}, Sun{toward, irradiance}, steps, limit, ground)`: oggi quattro `dvec3` contigui |
| `atmosphereSingleScatteringReference` renderer/atmosphere.h:40 | 9/1 | riduci | stessi `Ray` e `Sun`; l’integrazione resta separata, perché è l’oracolo |
| `makeAtmosphereParams` renderer/atmosphere.h:90 | 11/0 | riduci | le sette grandezze della vista in `AtmosphereView{cameraPosition, inverseViewProjection, viewProjection, width, height, frame, view}` |
| `makeCullParams` renderer/cull_reference.h:36 | 10/0 | riduci | via `cameraForward`, **mai letto nel corpo**; vista e limiti in due valori |
| `decalMasksOnCpu` renderer/decal_mask.h:112 | 8/1 | riduci | restituisce `{rects, masks, counter}` al posto di tre uscite; la usano solo i test |
| `decalSiteFacts` renderer/decal_sites.h:38 | 4/2 | riduci | `(store, options, guides)`: `rows` è `true` in entrambe le chiamate di prodotto; il test che passa `false` imposta il campo |
| `decalSitesReady` renderer/decal_sites.h:45 | 3/2 | mantieni | un chiamante di prodotto, due locali con lo stesso nome dei parametri |
| `denoiseParameters` renderer/denoise_settings.h:17 | 8/1 | riduci | `(settings, DenoiseView{width, height, signal, view, epoch, revision, reset})`: sei `u32` contigui |
| `denoiseSpatialWeight` renderer/denoise_settings.h:62 | 8/0 | mantieni | oracolo della formula dello shader; stesso ordine dei termini |
| `begin` renderer/history_registry.h:31 | 5/2 | riduci | `(view, extent, scene, HistoryReset)`; `enum class HistoryReset {None, CameraCut, Explicit}`. Otto chiamate; quella della nebbia passa due volte lo stesso `reset` |
| `sampleTexturedLight` renderer/light_sampling.h:32 | 8/0 | sposta | in `tests/`: tolta la funzione sotto, la usano solo i test |
| `bruteForceTextured` renderer/light_sampling.h:46 | 9/0 | elimina | **zero chiamanti** in `src`, `tests`, `bench`, `tools` |
| `sync` renderer/particle_step_control.h:57 | 5/2 | riduci | `(ecs, StepState, dt, frameIndex)`; `enum class StepState {Inactive, Compiling, Ready}` |
| `reflectionFallbackEmissionShare` renderer/reflection_settings.h:24 | 5/3 | sposta | in `tests/`: nessun chiamante di prodotto |
| `reflectionSSR` renderer/reflection_settings.h:35 | 9/0 | sposta | come sopra |
| `composeSignalLighting` renderer/reflection_settings.h:47 | 7/1 | sposta | come sopra |
| `selectTransparentLights` renderer/scene_extract.h:69 | 7/1 | riduci | restituisce `{bool selected; u32 sun;}` al posto di `bool` + `sunOut`; `out` resta, per riusare la memoria |
| `setRoutedBlendGate` renderer/scene_store.h:233 | 3/2 | riduci | riceve il valore `routed` che il chiamante per frame già scompone in tre campi |
| `setTransmissionRouting` renderer/scene_store.h:242 | 2/2 | riduci | `(TransmissionRouting)`; `enum class {Off, Selected, All}`: `routeAll` senza `enabled` non significa nulla |
| `lobeFeatureUnion` renderer/scene_store.h:397 | 2/2 | mantieni | quattro casi tutti validi, un chiamante di prodotto; 35 usi nei test |
| `transparentListFacts` renderer/transparent_list.h:126 | 3/2 | riduci | `(bool enabled, store)`: i tre usi leggono solo la congiunzione. In `engine_f16_oit.cpp` la stessa chiamata compare dodici volte: calcolarla una per funzione |
| `transparentFramesRegrow` renderer/transparent_list.h:233 | 6/2 | riduci | `(optional<Capacity> set, Capacity base, bool listRuns)`; `Capacity{u64 instances; u32 slots;}` |
| `addWrite` rendergraph/render_graph.h:343 | 8/0 | mantieni | privata; la chiamano solo i metodi tipizzati di `PassBuilder` |
| `buildScenario` rendergraph/scenario.h:153 | 7/0 | riduci | restituisce `optional<Scenario>`; spariscono `bool` e `out` |
| `completeGeometry` scene/mesh_processing.h:32 | 4/3 | riduci | `(MeshData&)`: un flusso vuoto è un attributo assente. Il loader deve smettere di riempire `uvs` di zeri |
| `mesh` testbench/lighting_validation.h:52 | 8/1 | elimina | sostituita da `spawn(ecs, {…})` |
| `mesh` testbench/reflection_validation.h:41 | 10/1 | elimina | come sopra |
| `createInstance` testbench/million_instances.h:90 | 7/0 | riduci | `(ecs, rng, MeshObject)`; moto e genitore li aggiunge chi chiama |

Prima i tre casi che tolgono codice senza scegliere nulla: `bruteForceTextured`, `cameraForward`, `drawGateOpen`. Poi `OverflowSkipFrame` e `TwinState`, che chiudono sette voci con due tipi.
## 7. Altro codice morto nella stessa API

- `GpuScene::updateInstances`, `updateLights`, `updateMaterials`: zero chiamanti in `src`, `tests`, `bench`.
- `flushMeshData()`: non fa nulla, un chiamante. `sealMaterialLibrary`: solo un test ne legge lo stato, e il commento che dice «`setMaterialDescription` is rejected» è falso (55).
- `CameraComponent`: nessun uso.
- `texture_manager.h` dichiara la texture metallo-ruvidità predefinita «metallic 0, roughness 0.5»; il codice la crea bianca.
- Texture predefinite nei materiali: 55 righe in 10 file. Bianca e metallo-ruvidità sembrano superflue, perché lo shader usa 1 quando mancano. La normale no: 128/255 non è 0,5. **Serve un confronto di immagini** prima di toglierle.
