# Prove dei ticket integrati

[records.json](records.json) ha una voce per ognuno degli 80 ticket integrati prima del registro di `./phosphor quality`: base, candidato, integrazione, test, primo rosso, controllo negativo, dispositivo, review, limiti e prove mancanti. È ricostruito dai log rimasti, dal 23 dicembre 2026. [open.md](open.md) dice che cosa resta aperto.

**Stati.** «Integrato» vuol dire solo che il codice è nel ramo. «Verificato» vuol dire che ogni prova del ticket ha un esito registrato. «Accettato» vale solo per i ticket chiusi nel registro della CLI, con due approvazioni sulla revisione integrata.

**Primo rosso.** Quando resta soltanto la frase dell'autore, la voce lo dice («author statement»). Un primo rosso perso non si può rifare: al suo posto valgono i mutanti eseguiti sulla revisione attuale.

Per vedere stato e prima prova mancante di ogni ticket:

```sh
python3 -I -c 'import json,sys; [print(r["id"], r["status"], "reviewed:", r["finalRevisionReviewed"], "|", (r["missing"] or ["-"])[0]) for r in json.load(open(sys.argv[1]))]' .scratch/refactoring/evidence/records.json
```
