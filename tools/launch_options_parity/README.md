# Parity of the launch options

`parseLaunchOptions` refuses a command line at the first broken rule. The 170 rules between options are read in a fixed order and
have fixed texts. These programs compare two versions of the parser on every line that they generate: the bool, the text of the
first error and every member of `LaunchOptions`, also after a refusal. They were written for the change that put the rules in
`applyImplications`, `brokenRule` and `brokenTransparencyRule`. CPU only, macOS with Homebrew SDL3.

    work=$(mktemp -d)                                # about 3 GB
    sh run.sh "$work" [CANDIDATE_COMMIT]             # DIFFERENCES 0 and exit 0: the same parser
    sh faults.sh "$work"                             # eight faults of the candidate: parity.cpp must report each one
    python3 -I defects.py "$work"                    # 26 defects: the test that each one names must fail

`DEPS` names a folder with `<dependency>-src` for a build without network, `JOBS` the number of parallel jobs, `START` another commit to
compare with (`69486cc3`, the last one before the change).

| File | What it does |
|---|---|
| `model.py` | the rules as predicates over a finite domain; an exhaustive search gives the lines of each class |
| `instrument.py` | the parser of the model commit with each refusal turned into a record: the oracle that checks the model |
| `obs.cpp`, `fields.py`, `build.sh`, `flags.sh` | one parser as a dylib that shows its answer and every member |
| `logger.cpp` | records the command lines of the existing tests |
| `parity.cpp` | runs both parsers and counts the differences by class |
| `faults.py`, `faults.sh` | negative controls of the comparison |
| `defects.json`, `defects.py` | negative controls of the tests in `tests/test_launch_options.cpp` and its neighbours |

## What it shows

- **By enumeration:** for 147 rules the condition of the model equals the one of the parser on every combination of the classes of the
  options that the rule reads, the other options not written.
- **By runs:** each rule alone and as the first error, each branch, each pair and each triple of rules that can be broken together
  in two orders, each line one option away from a refusal, the bad words of each option.
- **Not shown:** the other 23 rules have more than a million combinations each and are covered by the runs only. Words of one class
  are taken to behave alike: a parser that compares with a new constant needs that value in the table `D` of `model.py`. Repeated
  options and more than three broken rules are sampled. `obs.cpp` clears the error text before each call.
- **Known gaps of the model:** it gives every text option the same word, few numbers to `--ao-radius`, `--camera-climb` and
  `--warmup`, and its lines for eight operands stop at an earlier rule. The class `tests` closes them: it runs the lines of the test
  "launch options: each operand of a rule and each exchange of two rules changes an answer". Do not drop that class.

That test and its neighbours were checked with one mutant for each rule (155), operand (436) and exchange of two neighbours (133).
Only 25 exchanges survive, and no line can show them: the two conditions exclude each other, or the exchange has no effect.

The model is the one of `0e98d538`. A new rule or a new option needs its predicate in `model.py`, and its line in the test
"launch options: each rule between options keeps its text and its place", which is the check that stays when this comparison is no
longer run. Where the rule is written decides which error comes first.
