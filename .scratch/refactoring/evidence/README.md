# Prove dei ticket integrati

Registro ricostruito dai log rimasti, dal 23 dicembre 2026. [records.json](records.json) ha una voce per ticket: base, candidato, integrazione, test, primo rosso, controllo negativo, dispositivo, review, limiti e prove mancanti.

**Stati.** «Integrato» vuol dire solo che il codice è nel ramo. «Verificato» vuol dire che ogni prova del ticket ha un esito registrato. «Accettato» vale solo per i ticket chiusi nel registro di `./phosphor quality`, con due approvazioni sulla revisione integrata.

**Primo rosso.** «Dichiarato dall'autore» vuol dire che resta la frase dell'autore, non l'output. Un primo rosso perso non si può rifare: al suo posto valgono i mutanti eseguiti sulla revisione attuale.

| Stato | Ticket |
|---|---:|
| integrato, prove incomplete | 67 |
| integrato, limite aperto | 8 |
| verificato | 5 |

| Ticket | Stato | Base | Candidato | Integrazione | Primo rosso | Review sulla revisione finale | Prima prova mancante |
|---|---|---|---|---|---|---|---|
| 01 | integrato, prove incomplete | 47f78425 | 0d28f06f | 439d8445 | non recuperabile | no | RF01-1 with its empty-set control |
| 02 | integrato, prove incomplete | bef0b3ca | bbaaf016 | 353c41d1 | dichiarato dall’autore | no | review (behaviour and design) of bbaaf016 |
| 03 | integrato, prove incomplete | bbaaf016 | e2acaead | d6bf0177 | dichiarato dall’autore | no | review of e2acaead (its two blocking fixes) and of 8344569c |
| 04 | integrato, prove incomplete | 47f78425 | 1a4b0e35 | 417bb3b6 | dichiarato dall’autore | no | a recorded names_the_field mutant |
| 05 | integrato, prove incomplete | 47f78425 | b310b148 | 29da5181 | non recuperabile | no | behaviour and design review of the oracle, on which ticket 40 will rely |
| 06 | integrato, prove incomplete | 47f78425 | a76752f9 | fe787515 | non recuperabile | no | execution of the two mutants |
| 07 | integrato, limite aperto | 47f78425 | 56b09faf | 83117178 | non recuperabile | no | explanation or reproduction of the one-pixel difference of sponza-d2 (an intermittent failure is not a pass) |
| 07a | integrato, prove incomplete | 1b192516 | b7cd9f25 | 634ab865 | dichiarato dall’autore | no | RF07A-1..3 with their negative controls, before 45a or 46 use the tool |
| 10 | integrato, prove incomplete | cdaf4955 | f7c22c21 | ecead3ba | dichiarato dall’autore | no | behaviour and design review of f7c22c21 |
| 11 | integrato, prove incomplete | cdaf4955 | c45f9001 | 9bed45a2 | dichiarato dall’autore | no | review of f013b46e and c45f9001 (product code changed after the only review) |
| 12 | integrato, prove incomplete | c45f9001 | ed3f81fe | 5a4353ea | dichiarato dall’autore | no | review of the new logic written in merge 5a4353ea (material_description_io.cpp), the riskiest unreviewed code of this group |
| 13 | integrato, prove incomplete | cdaf4955 | 90ee1e70 | fe8ca8f7 | dichiarato dall’autore | no | review of 90ee1e70 (product code after the accept) |
| 14 | integrato, prove incomplete | a7ade351 | 1e26a563 | 6f614c84 | dichiarato dall’autore | no | review of the layer resolution as merged in 5a4353ea |
| 15 | verificato | bef0b3ca | bfcce6f0 | 21fd4af2 | dichiarato dall’autore | sì | for the new mandate: a separate design review |
| 16 | integrato, prove incomplete | cdaf4955 | 3313056e | 2edd0769 | dichiarato dall’autore | no | RF16-3 on the two large-resource configurations, with the flip-byte control |
| 17 | integrato, prove incomplete | cdaf4955 | 6a2ca59d | cfc8ec25 | dichiarato dall’autore | no | RF17-1 on the final code |
| 18 | integrato, prove incomplete | cdaf4955 | 3d17707a | bd8879bf | dichiarato dall’autore | no | Independent behaviour and design reviews of 3d17707a, in particular f55ad473 and d5057d1b |
| 19 | integrato, prove incomplete | 89db030f | 52669c14 | 884aac42 | dichiarato dall’autore | no | Independent reviews of 52669c14: the change from invalid handle to exception affects every caller |
| 20 | integrato, prove incomplete | 072489c1 | 52be96f4 | d630d320 | dichiarato dall’autore | no | Independent reviews of 52be96f4 |
| 21 | integrato, limite aperto | cdaf4955 | 8604d878 | 486e5dcf | non recuperabile | no | Independent reviews of the final state of the sun history (the largest change made after a recorded review in this group) |
| 22 | integrato, prove incomplete | bef0b3ca | 73dee54c | 13306311 | dichiarato dall’autore | sì | RF22-1: extend a glass receiver scene with a different transform per slot; the parent must fail |
| 23 | integrato, limite aperto | cdaf4955 | 24ff8131 | 1930a8b3 | dichiarato dall’autore | no | Explain or bound the remaining +4.65% on Z (reference at 256 spp, single-bounce difference, probe interpolation) |
| 24 | integrato, prove incomplete | b9dd572b | cbb37540 | 024676cd | dichiarato dall’autore | no | Independent behaviour and design reviews of cbb37540 |
| 24a | integrato, limite aperto | 486e5dcf | 904f32c1 | de055b64 | dichiarato dall’autore | no | A decision, with a cause, on the 30 frames that are worse on raw RMSE; the threshold must not be replaced by the median |
| 25 | integrato, prove incomplete | f7c22c21 | c588ff76 | 7c811b06 | dichiarato dall’autore | no | RF25-1: error 64 frames after the camera stops, against the parent |
| 26 | integrato, prove incomplete | cdaf4955 | 393bf468 | 817741fd | dichiarato dall’autore | no | RF26-2: the atmo-*, fog-homogeneous-oracle and fog-slicing* cases, with fog-moving-light* and fog-disocclusion* as controls that must differ |
| 27 | integrato, prove incomplete | cdaf4955 | c4e87414 | e37e1c8e | dichiarato dall’autore | no | Second independent review (design) of the final revision |
| 28 | integrato, limite aperto | cdaf4955 | fde094e6 | a0dc4c27 | dichiarato dall’autore | no | RF28-3: two captures of the same build to separate run-to-run spread from a real change, then record the outcome |
| 28a | integrato, limite aperto | 486e5dcf | b026d87a | 4ab53175 | dichiarato dall’autore | no | RF28A-3 with the parent build as failing control |
| 29 | integrato, prove incomplete | 500a8578 | 7d566216 | 99be255f | dichiarato dall’autore | no | RF29-2: actual before and after comparison of the support report |
| 30 | integrato, prove incomplete | 6a9e76fc | c1f9e299 | a83090e5 | dichiarato dall’autore | no | RF30-1 on decal-attached-children, parent against candidate, with its control |
| 31 | integrato, prove incomplete | 6a9e76fc | 89db030f | b358dda5 | dichiarato dall’autore | sì | Second independent review |
| 32 | integrato, prove incomplete | cdaf4955 | 2a867d29 | c90713d3 | non recuperabile | no | device run with --debug-drop-drawable on a cut frame |
| 33 | integrato, prove incomplete | 6a9e76fc | 8d2e8604 | 845a2f50 | non recuperabile | no | RF33-2 with its control on the parent |
| 34 | integrato, prove incomplete | bef0b3ca | 3b97dc4e | 7aec16a3 | non recuperabile | no | a test or a recorded run that triggers the UploadRing refusal |
| 40a | integrato, limite aperto | bef0b3ca | 18ef1386 | 4062ef66 | log grezzo | no | review, integration and gates RF40-2, RF40-3, RF40-4 of the planner change on refactor/lane-w6-C |
| 41 | integrato, prove incomplete | 486e5dcf | 20faf82d | 4f6e65f1 | non recuperabile | no | two independent reviews of 20faf82d |
| 42 | integrato, prove incomplete | 47ca5bf5 | 7acaabed | 4882874a | dichiarato dall’autore | no | RF42-2 with its --pipeline-sync control |
| 43 | integrato, prove incomplete | 486e5dcf | a2f4e42f | 7aa82463 | non recuperabile | no | two independent reviews of a2f4e42f |
| 45 | integrato, prove incomplete | 486e5dcf | 4730f72b | 5fed0826 | non recuperabile | no | RF45-2 with moving casters |
| 47 | integrato, limite aperto | 43feceef | 500a8578 | 3e2f7d4a | non recuperabile | no | tools/f6_check.sh must refuse null, with a test |
| 47a | integrato, prove incomplete | af717c07 | f338e5b6 | f24abd3e | non recuperabile | no | registration of tools/test_perf_record.py and of the self-test in CTest |
| 48 | integrato, prove incomplete | c1f9e299 | d47b417e | 5fbeba5e | non recuperabile | no | RF48-1 over the full F16 fixture list |
| 49 | integrato, prove incomplete | 73dee54c | 072489c1 | 50115947 | non recuperabile | no | a device check of a length below 2^-14 through the MSL packing |
| 53 | integrato, prove incomplete | 930df4ce | 106573c6 | b49eff65 | non recuperabile | no | RF53-4 control: the SDK reduction that keeps the scaler alive, not run again |
| 53b | integrato, prove incomplete | f8f7df38 | 930df4ce | fa4c94d5 | non recuperabile | no | a decision or a proof that the brute-force plus DDGI pipelines are still harvested without denoised-request |
| 54 | integrato, prove incomplete | bef0b3ca | d6393543 | 05b8eef2 | non recuperabile | no | RF54-1 against the parent bef0b3ca with the decal, shade and texture rigs, and the stale control |
| 55 | integrato, prove incomplete | 486e5dcf | 8c820e42 | d57270f4 | non recuperabile | no | build of soc_bench on macOS with one short merge of two runs, recorded |
| 56 | integrato, prove incomplete | f8f7df38 | 502fa3e8 | 303d5eff | dichiarato dall’autore | no | A device scene where the build before the ticket fails RF56-1, or a written decision that no such scene exists |
| 56a | verificato | 9e0ba809 | 7031ceb6 | 0c477825 | dichiarato dall’autore | no | cost in scenes larger than Sponza |
| 57 | integrato, prove incomplete | bef0b3ca | 89ede3e7 | 0f09e7b6 | caratterizzazione | sì | RF57-1 on the volume corpus, with a light count that is not a power of two |
| 58 | integrato, prove incomplete | 8c820e42 | 8e9710ef | 1499beba | caratterizzazione | no | A test that turns red when an explicit reset is ignored |
| 59 | integrato, prove incomplete | 307e428d | 07b27775 | 20c86231 | dichiarato dall’autore | no | RF59-2 timing |
| 60 | integrato, prove incomplete | f8f7df38 | 1af467a5 | ccb72efc | dichiarato dall’autore | no | Two independent reviews of 1af467a5 |
| 60a | integrato, prove incomplete | 1af467a5 | f5089786 | a2000352 | dichiarato dall’autore | sì | RF60a-3: time and heap of this ticket alone, which was the condition for merging steps 2 and 3 |
| 61 | integrato, prove incomplete | 3b97dc4e | fafdc393 | 9f368447 | caratterizzazione | no | RF61-1 and RF61-2 |
| 62 | integrato, prove incomplete | bef0b3ca | e8710816 | 45a19411 | dichiarato dall’autore | no | RF62-2: hot reload on the device after an edit in a shader subdirectory |
| 63 | integrato, prove incomplete | 4730f72b | f506e763 | 0a6c1c68 | dichiarato dall’autore | no | A valid glass or volume scene where the sun changes the image, with CSM and with RT |
| 70 | integrato, prove incomplete | 336a9596 | b8ade3ed | 12508165 | dichiarato dall’autore | no | A test or device run that shows the graph is rebuilt when lobeActive switches, with a control that fails without the bump |
| 71 | integrato, prove incomplete | 8d2e8604 | 336a9596 | b442d80b | dichiarato dall’autore | no | RF71-2 with a control that allocates in the measured window |
| 72 | integrato, prove incomplete | a2f4e42f | c1924aa9 | c0fef0bd | dichiarato dall’autore | no | A lighting self check whose corrupted run fails, and a correction of the gates.md row |
| 73 | integrato, prove incomplete | 6a9e76fc | 721c50f5 | 951fa770 | dichiarato dall’autore | no | RF73-1 with the control that turns the gate off |
| 73a | integrato, prove incomplete | 486e5dcf | f981d527 | 43e1b16e | log grezzo | no | A glass scene whose image changes with the sun source |
| 74e | integrato, prove incomplete | 7acaabed | 9e320231 | 0ab0b786 | dichiarato dall’autore | no | The leak control: a RetainPtr leaked on purpose must be reported |
| 75 | integrato, prove incomplete | e2acaead | 8c306f37 | c5246651 | dichiarato dall’autore | no | Independent reviews of 8c306f37 and of the hand-resolved merge c5246651 |
| 76 | integrato, prove incomplete | bfcce6f0 | c99df46a | 28e3a0d6 | dichiarato dall’autore | no | Independent reviews of c99df46a |
| 77 | integrato, prove incomplete | d489a336 | f3577901 | 6b016e28 | dichiarato dall’autore | no | Independent reviews of f3577901 and of the merge resolution |
| 78 | integrato, prove incomplete | b026d87a | 57affd0e | b7b33ae9 | caratterizzazione | no | RF78-1 on every material fixture and chess scenario, batch4 build against batch5 build |
| 82 | verificato | cb53fbc5 | 8cae9e35 | 9697c4e4 | caratterizzazione | no | RF82-2: times of resolve, DI and composite |
| 84 | integrato, prove incomplete | 486e5dcf | 307e428d | 2f14f3bd | caratterizzazione | no | RF84-1 with a moving camera and all four signals, listed by kernel |
| 86 | integrato, prove incomplete | f8f7df38 | 493d1dc8 | 8441818c | dichiarato dall’autore | no | Independent reviews of 493d1dc8 |
| 88 | integrato, prove incomplete | 486e5dcf | 43feceef | 9868ca09 | dichiarato dall’autore | no | Independent reviews of 43feceef |
| 90 | integrato, prove incomplete | 8344569c | ab6d98d9 | 9065cde9 | dichiarato dall’autore | sì | A run or test that emits the unsupported-light warning, and its corrected text |
| 90a | integrato, prove incomplete | ab6d98d9 | 5d34f27d | 69768589 | caratterizzazione | no | Device run of the two changed 34.c battery controls |
| 90b | verificato | 5d34f27d | 3aecdd27 | 90010ed4 | non recuperabile | sì | A second independent review (behaviour and design apart) if the new rule applies to integrated tickets |
| 92 | integrato, prove incomplete | 486e5dcf | bd6d9742 | 6f2cb38c | non recuperabile | sì | Its mutant, which must stop at the first lost drawable |
| 95 | integrato, prove incomplete | cdaf4955 | b9dd572b | ca9a5971 | dichiarato dall’autore | no | Independent reviews of b9dd572b |
| 95a | integrato, prove incomplete | f506e763 | 264fb6f1 | b642dd4e | dichiarato dall’autore | no | Independent reviews of 264fb6f1 and of the merge resolution in shadow_passes.cpp |
| 95c | integrato, prove incomplete | 9e0ba809 | 88b78e6a | 4dee0534 | dichiarato dall’autore | no | CSM images batch6 against batch7, with API validation, with a control |
| 97 | verificato | f981d527 | db3eba06 | 4a968c45 | dichiarato dall’autore | sì | A second independent review (behaviour and design apart) if the new rule applies to integrated tickets |

Altri registri: [rilievi e invarianti](findings.md), [controlli ritirati](retired-checks.md), [soglie non rispettate](missed-thresholds.md).
