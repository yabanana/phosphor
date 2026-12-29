# Phosphor · Codex e Claude Code

**Scrivi la soluzione più semplice di cui sai dimostrare la correttezza. Conserva solo le distinzioni che cambiano un esito osservabile.**

Rispondi in italiano. Codice, commenti e commit in inglese. Phosphor è un renderer Metal 4 autonomo per Apple silicon.

## Prima di intervenire

- Anche alla ripresa o in delega, verifica [mandato, worktree e stato](runbooks/memoria.md). Rispetta ruolo, brief e vincoli di [CLAUDE.md](CLAUDE.md). Proteggi il lavoro altrui. In sola analisi proponi le prove.
- Per [analisi](runbooks/analisi.md), [bug](runbooks/bugfix.md) e [sviluppo](runbooks/sviluppo.md) parti dal chiamante. Leggi [stile](engineering-style.md) e, per decisioni critiche, [contratti e stato minimo](runbooks/dimostrazioni.md).
- Apri le skill pertinenti anche se il client non le elenca. [C++20](.agents/skills/phosphor-cpp/SKILL.md) · [Metal](.agents/skills/phosphor-metal/SKILL.md) · [Refactoring](.agents/skills/refactor-phosphor/SKILL.md) · [Prove e parità](.agents/skills/phosphor-equivalence/SKILL.md).

## Verifica e consegna

Usa [`./phosphor quality`](runbooks/qualita.md) entro il mandato. Per modifiche sostanziali segui il [ticket](runbooks/controlli.md) e [misura](runbooks/misure.md) base, primo verde e risultato finale inclusi i chiamanti. [Writer solo CPU](runbooks/collaudo.md). Il coordinatore gestisce un processo GPU per volta.

Per cambi critici o trasversali segui la [review indipendente](runbooks/sviluppo.md#review-indipendente). Alla [consegna](runbooks/rilascio.md) indica garanzie, ipotesi, limiti e prima prova mancante. Solo il coordinatore gestisce pubblicazioni autorizzate.
