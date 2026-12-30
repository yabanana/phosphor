# F17 owner batch (ticket P08)

Answered 2026-12-18. The owner delegated every owner-level decision of F17 to the planner ("prendi tu le decisioni migliori
possibili"). Each answer is recorded verbatim with its reasons in `decisions.md` under the decision it answers.

| Decision | Question | Answer | Tickets it changes |
|---|---|---|---|
| D08 | How are transparent surfaces and particles blurred by depth of field and motion blur? | Default accepted: with the depth and motion of the opaque surface behind them, a declared approximation measured by DOF-6 and MBL-8; front depth/motion export stays a candidate ticket | none (the default is what the tickets state); ticket 96 item 6 lists it |
| D14 | Are the F17 effects off by default, each with its own option implying `--post`, with one frozen contract? | Default accepted | none |
| D16 | What is the development acceptance on the M5 Max, and what share of the 2.0 ms line does each effect get? | CST-1 judges rows (a) and (b) against 2.0 ms. Effect budget `E = max(2.0 − R, 0.8)` ms with `R` measured by spike S8 (P09); slices bloom 0.22 E, depth of field 0.32 E (row 1080: 0.3 × that), motion blur 0.22 E, display operators 0.14 E, reserve 0.10 E for `Post pre-exposure` and the grain (judged only in CST-1); `R` is the non-F17 part of the CST-1 sum; `R > 1.2` ms makes CST-1 partial with `R` as the cause | 16b, 29b, 38b, 49c (thresholds computed by the rule), P09 (spike S8) |
| D17 | Which reconstruction rows does the budget include? | Amended default accepted: (a) temporal scaler without Float32 physical lighting, (b) the lit preset as the product runs it, native for reference | none |
| D19 | Is there a short device smoke when an integration ticket is merged? | Default accepted | none |

No answer differs from its default except D16, whose default left the per-effect split unspecified: the rule above fills it,
and the four cost gates name it in their `open:` thresholds (filled from the S8 record at freeze).
