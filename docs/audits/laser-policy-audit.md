# Laser policy audit — TH10 / TH11 / TH15

## 结论 / Maintainer decision

**已完成静态提取与入口清点，不等于全符卡几何/预测验证。** Extraction is complete for the locally audited gameplay ECL set. Native collision evidence and synthetic counterexamples identify real projection-contract gaps; they do **not** certify all attacks, difficulties, forecasts, or survival. No live game was used for this audit/documentation pass. **Deathbomb counts as failure** for the requested evaluation: neither a successful deathbomb nor absence of a recorded life decrement establishes success. Life-loss/deathbomb avoidance is not solved here.

This document preserves the results of the parallel independent Docker/Ghidra investigations and subsequent ECL inventory. It does not rerun those investigations. Only documentation and sanitized derived metadata belong under `docs/audits/`; no game assets, raw ECL, script bodies/arguments, decompilation, or audio belong in Git. No Git writes are part of this documentation task. Follow [AGENTS.md](../../AGENTS.md) before implementation, especially native-field verification.

### Evidence levels / 证据等级

| Label | What it establishes | What it does not establish |
| --- | --- | --- |
| INVENTORIED | Physical ECL files/instruction headers checked; syntactic attack/reference closure recorded | Runtime paths, per-difficulty execution, collision safety |
| BINARY-STATIC | Independent fresh Ghidra import/analysis, targeted decompilation corroborated by disassembly/constants | Newly live-verified offsets, exact named-spell runtime state |
| SYNTHETIC | Offline native-supported parameter counterexample against pure projection/policy code | Recorded gameplay, observed spell parameters, survival rate |
| COMMITTED MITIGATION | A bounded source fix exists in the identified commit | Whole-game or whole-spell forecast verification |
| PENDING / UNVERIFIED | Concurrent implementation reported or visible in working tree | Reviewed committed behavior, passed final suite, live support |
| LIVE | **Not performed** | No live safety or no-death claim is available |

## Scope and provenance / 范围与来源

Primary **local, ignored, not shipped** evidence:
[TH10 report](../../build/audit-th10/REPORT.md),
[TH11 report](../../build/audit-th11/REPORT.md),
[TH15 report](../../build/audit-th15/REPORT.md),
[ECL inventory report](../../build/audit-spells/REPORT.md).
These relative links resolve in the audit workspace but will be absent in a clean checkout. The checked-in metadata and this summary are deliberately not substitutes for retaining private evidence locally.

| Target (original executable, not localization executable) | SHA-256 |
| --- | --- |
| `th10_fsl/th10.exe` | `2f14760b6fbbf57549541583283badb9a19a4222b90f0a146d5aa17f01dc9040` |
| `th11_dld/th11.exe` | `2978b17f6184d100d249d4311348dd30c5c32ec75c014b667a525b797d3d8813` |
| `th15_gzz/th15.exe` | `67a642357c8777089f468aab9c7a0ae346ebdb62849d842a7b7b18d1e6910364` |

All three native investigators actually imported/analyzed separate projects using `blacktop/ghidra:12.1.3`, recorded image ID `sha256:055a9c4f3933ff74d665a9d24126a143ebe999a61aed8613225be394929d9f9a`. Games were mounted read-only. TH10/TH15 used a writable shared build mount but isolated project/output paths; TH11 mounted only its audit directory writable. No game process attachment/input/save access was performed.

Extraction used locally obtained open-source thtk/ECLmap tooling in disposable `gcc:16.2.0-trixie`, recorded image ID `sha256:ef558a40d1f13115293feee01526dbdb9aaad7c9c5a00da05f471ce042e855c1`. Mutable source branches are not version pins; the retained source-archive hashes are:

- thtk: `3940bcfa2324d1298075e251a6b53a0ba84e14bee68b17e52e5cfd51462cc663`.
- ECLmap: `13672fd413e359f254357423a9f27080d86c882d678bec0e94605a75a63fa1ef`.

Input DAT SHA-256: TH10 `1fb1d0ffe34115f563f5feb43755c0feee2315b0ac2b32e2f9e84c81e9433bea`; TH11 `3cb521c5d420d8cbad6494d53bcdb048bcc396abf95c18fac68e38fd2d19f8e2`; TH15 `f3802e71db30f99b86d61b6e98b8325716c5cbae892547c563dded7837862ae7`.

Only `*.ecl` was extracted; archive directory listing was broader. No ANM/STD/MSG/SHT/WAV/OGG/BGM or music metadata was extracted; `thbgm.dat` was not opened. ECL sound-command IDs/resource references do not imply extraction of referenced assets. This document retains none of those commands.

## Checked inventory / 已核对清单

| Game | ECL files | Functions | Physical instructions | Registration sites | Attack roots¹ | Laser spawn sites | All laser/config sites |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TH10 | 8 | 653 | 18,533 | 74 | 81 | 38 | 38 |
| TH11 | 20 | 851 | 25,199 | 78 | 102 | 48 | 48 |
| TH15 | 23 | 798 | 26,410 | 74 | 97 | 25 | 50 |

¹ Attack roots are the **union of registration functions and conventional Boss/MBoss identifiers** selected by the inventory, not every function, unique card, or exclusively playable nonspell. Of the 81/102/97 roots, 40/54/41 respectively contain registration sites; the remaining 41/48/56 are conventional-only roots, not a count of unique nonspells. All 280 roots (including nonspell/conventional roots) appear in [the focused table](attack-coverage.md) and [sanitized TSV](attack-coverage.tsv). Each is **INVENTORIED / geometry-forecast NOT_VERIFIED**. Overlapping root closures must not be summed. Zero direct laser sites is not zero hazards. Stage/interstitial enemy functions outside this root selection remain in local `functions.tsv` and `laser-sites.tsv`.

An independent SCPT/ECLH header walk matched **all 70,142 physical instructions**, including offsets, opcode, script time, difficulty mask and function, with no unrepresented instruction headers. This checks extraction/dump completeness, not decoder semantics or an ECL interpreter. The native reports' early “no unpacker/per-spell inventory” limitations were superseded **only for extraction/inventory** by the later successful extraction report; their semantic and live-validation limitations remain.

### Difficulty, family and graph limitations

- Registration sites **≠ unique cards**. Candidate internal IDs expand to TH10 0..109 (110), TH11 0..174 (175), TH15 0..118 (119), without gaps. These are candidates, not executed/reachable card coverage. Blanket expansion also leaves 2/2/4 negative rows respectively (difficulty-gated early midboss registrations); they are retained as invalid candidates, not counted as cards.
- The `spell`/`spell2`/`spell3` difficulty adjustment is native-static confirmed for TH10 only. TH11/TH15 ID adjustment remains community-map candidate semantics. Display number = candidate index + 1 is not runtime verification.
- The derived table reports literal registration and laser-site masks separately: `*` means unqualified; E/N/H/L are mask labels. No intersection of every branch/call-site mask, rank, shot selection or Extra path is interpreted. A listed mask does not prove the instruction executes on that difficulty.
- Family counts are physical sites grouped by inventory labels, **not objects or frame emissions**. TH10 opcode families have native dispatcher corroboration in its local report; TH11/TH15 exact ECL-opcode-to-handler linkage remains open. A community mnemonic cannot prove vtable, time unit or motion semantics. TH15 has 25 configuration/timing sites in addition to 25 spawn sites; curve-command sites are not ordinary straight beams.
- Closure follows resolved quoted-function references, including spawned subroutines/imports, excluding interrupt-transition edges. Other lifecycle callbacks can overinclude behavior. It is neither a difficulty/path interpreter nor proof of temporal overlap. Numeric/dynamic names, native callbacks, enemy lifetime overlap and bullet transformations can escape it.
- TH10/TH11 selected quoted references have no unresolved/ambiguous matches; TH15 has 13 ambiguous edges and one unresolved debug reference `st06.ecl:MainMBossDebug -> MBoss`. These are not silently resolved. The separate TH15 investigator's **28 spell-root** scan (six laser-bearing roots) is a narrower scan, not the 97-root attack inventory.
- Bullet-extension sites number 697/818/692; selected callback/special-native sites number 44 for TH11 and 93 for TH15. No direct laser opcode is not a proof of benign geometry. TH15 Extra scripts are inventoried, but its current environment supports stages 1..6.

## Named user cases / 指定案例的精确入口

Links below target sanitized inventory rows; emitter names are metadata, not reproduced script. Source instructions/offsets remain in local reports and TSVs.

| Case | Exact script roots and relevant emitters | Established / still missing |
| --- | --- | --- |
| **Yuugi / 勇仪, TH11 stage 3** | [`stage03.ecl:Boss2`](attack-coverage.md#th11-stage03-ecl-boss2) reaches `RCir01Boss2_at` and `RCir01Boss2_at2`; [midboss root](attack-coverage.md#th11-stage03-ecl-mboss) and `RCir01MBoss_at/at2`; stage emitter `RCir01_at` is outside the conventional-root summary | Nonspell/spawned-enemy laser arrays matter. Yuugi spell-root closures contain no direct laser opcode; that is not exclusion of callback/bullet hazards. Native timing/motion and difficulty paths are not spell-verified. |
| **Satori / 觉, TH11 stage 4** | [`stage04.ecl:BossCard1`](attack-coverage.md#th11-stage04-ecl-bosscard1) → `BossCard1_at`; imported [`stage4c00a.ecl:BossCard3_00A`](attack-coverage.md#th11-stage4c00a-ecl-bosscard3_00a), [`stage4c01b.ecl:BossCard3_01B`](attack-coverage.md#th11-stage4c01b-ecl-bosscard3_01b), [`stage4c01c.ecl:BossCard2_01C`](attack-coverage.md#th11-stage4c01c-ecl-bosscard2_01c) | All six `stage4c00a/b/c` and `stage4c01a/b/c` imports extracted. Interstitial `RCir01_at/RCir01b_at` each have six direct laser sites and must not be omitted. Callback setter and alternating angular behavior require native-motion review; no six-branch safety certification. |
| **Sanae / 早苗, TH10 stage 5** | [`stage05.ecl:BossCard1`](attack-coverage.md#th10-stage05-ecl-bosscard1) and [`BossCard2`](attack-coverage.md#th10-stage05-ecl-bosscard2); latter → `BossCard2_atEt` → `Boss2Et_at`, **not** the nonspell `Boss2` closure | Two direct-laser spell families inventoried; candidate internal IDs 61..64 and 65..68. `BossCard3/4` closures have no direct laser commands, not proven safety. Copy/inheritance, phase and motion semantics remain. |
| **Junko / 纯狐, TH15 stage 6** | [`st06bs.ecl:BossCard2`](attack-coverage.md#th15-st06bs-ecl-bosscard2) → `BossCard2_at2`; [`BossCard5`](attack-coverage.md#th15-st06bs-ecl-bosscard5) → `BossCard5_at` | Script-backed timed warning and curved-command use; curves occur in both families. Candidate IDs 82..85 and 94..97. Native future curves and warning activation are not certified. No observed death/replay is claimed. |

Other TH15 laser-bearing spell roots: [`st03bs:BossCard3`](attack-coverage.md#th15-st03bs-ecl-bosscard3), [`st04bs:BossCard4`](attack-coverage.md#th15-st04bs-ecl-bosscard4), [`st05bs:BossCard2`](attack-coverage.md#th15-st05bs-ecl-bosscard2), [`st05bs:BossCard4`](attack-coverage.md#th15-st05bs-ecl-bosscard4). Stage emitters in `st03.ecl`, `st04.ecl`, `st07.ecl` also matter. A boss-spell-only audit misses them.

## Fix status and remaining gaps / 修复状态与缺口

Source links identify ownership, not a frozen working-tree snapshot. The integration pass has committed mitigations `b9b677e`, `74a3b0c`, and `33d1c86`; the current full suite passed 19 CTest and 517 Python tests, with Release build/CTest and static analysis passing. Concurrent source edits below remain pending until separately tested and reviewed. These automated checks are not live or per-spell certification.

| Area | Evidence / consequence | Status and required contract |
| --- | --- | --- |
| TH10 wide timed width | BINARY-STATIC: above raw width 32 the timed class can exceed raw width/4. | **COMMITTED MITIGATION `b9b677e`** in [types.py](../../python/auto_th10/types.py), with [regressions](../../tests/python/test_types.py): conservative projection, raw snapshot preserved, float32-boundary rounding accounted for. Straight-class false positives remain possible. No full-spell claim. |
| TH10 native motion and warning phases | Growth, rotation, attachment, translation and reflections exist. Five-float projection lacks identity/schedule; current-list membership is not collision activation. SYNTHETIC growth/rotation states can reach the player after current-distance pruning discards the beam. | **OPEN**: native motion plus warning→widening→active→fade schedule; retain future activation without calling all warnings lethal now. New fields require live verification. [snapshot.c](../../src/th10/snapshot.c). |
| TH11 custom contact | BINARY-STATIC callback 1 tests a remote arc/ring of 32 oriented rectangles and can call the death transition. Ordinary aim box is not a conservative enclosure. SYNTHETIC counterexample is not a named-card observation. | **OPEN**: preserve callback/ANM/HP state or explicit unsupported geometry; never silently substitute aim box. [projection.py](../../python/auto_th11/projection.py). |
| TH11 moving forecasts | Untimed extension reaches cap before subsequent-tick translation. Anonymous same-angle matching discarded this native motion. | **COMMITTED MITIGATION `33d1c86`**: moving identity, lifetime, speed-scaled growth/cap/velocity and extension-before-translation. First-sample, parallel-beam, reuse and cap-boundary regressions pass. Scripted acceleration and future changes remain unmodeled. [snapshot.c](../../src/th11/snapshot.c), [projection.py](../../python/auto_th11/projection.py). |
| TH11 timed native motion | Native translation/rotation is immediate, including warning; attachment can move the origin. Prior-sample inference misses first samples/discontinuities and may cull early. | **OPEN**: distinct immediate translation, native spin and attachment handling. The moving-line mitigation does not fix this subtype. [snapshot.c](../../src/th11/snapshot.c), [dodging.py](../../training/dodging.py). |
| Shared rectangle ranking | Euclidean closest-centre time is not closest-edge time for an elongated rectangle. A crossing hazard was discarded behind 24 harmless decoys, causing a frame-two zero-margin hit in the synthetic fixture. | **COMMITTED MITIGATION `74a3b0c`**: minimize discrete rectangle clearance using convex search. Full-hazard no-bomb closed-loop regression passes; independent review matched 50,000 randomized exhaustive scans. No-input ranking still cannot guarantee safety for every candidate against omitted hazards. [dodging.py](../../training/dodging.py). |
| TH15 timed warnings / short lines | Warning infinite lasers disappear before future activation; line length ≤16 is dropped before growth can predict its first lethal tick. | **PENDING / UNVERIFIED concurrent warning-activation work**; short-line completeness not assumed. Retain inactive geometry, stable identity, full/effective width and schedule; test skipped/zero-duration transitions and lengths 10/12/16/16+epsilon. [snapshot.c](../../src/th15/snapshot.c), [session.py](../../python/auto_th15/session.py). |
| TH15 future curves | BINARY-STATIC moving trajectory samples become anonymous current rectangles. Repeated/changing tangents defeat exact-angle association. Junko use is script-backed. | **OPEN**: curve+segment identity, trajectory timing and native forecast or conservative swept envelope/unsupported marker. A single shared track for all segments is insufficient. |
| TH15 custom contact | Native custom callbacks are unmodeled in projection. | **OPEN / uncharacterized**: this audit **did not establish that a specific TH15 custom callback actually damages the player**. Do not transfer TH11's proven callback behavior to TH15. |
| Pending bullets / nonlinear bullets | TH15 pre-hit spawning bullets can activate at age 8 but are filtered out; TH11 warming bullets can transition into collision during update. Acceleration/transforms/native callbacks defeat generic linear extrapolation. | **OPEN**: delayed eligibility + spawn motion; age7/8 and multiframe-action tests. Do not mark all spawn sprites immediately lethal. TH10 transitional states can instead be overreported. |
| TH15 exact width32 line | Native branch is `<32`; audited adapter used `<=32`, overestimating at exactly32. | **OPEN / unverified**: false danger, not undersized collision. Check 31.999/32/32.001; do not conflate line/infinite formulas. No script-backed exact32 line occurrence established. |
| Converging trap / joint planning | SYNTHETIC: 12 constant-velocity inward bullets lure the player inward and hit at frame 53 with zero margin; a fixed outward diagonal survives 100 frames at margin 4.5. This is a complete offline counterexample, not a named-spell replay. Future endpoints are scored against stale hazard positions; denser/translated cages need escape viability beyond time alignment. | **PENDING / UNVERIFIED endpoint-time work; enclosure planning OPEN**: retain full closed-loop/all-hazard regressions and outward witnesses. Deathbomb/bomb fallback must not count as successful dodging. |

Positive checks prevent misguided fixes: TH10/TH11 native straight contact trims to nominal `[0.1L,0.9L]`, so current full drawn `[0,L]` is longitudinally conservative, not a missing-endpoint bug. TH15 line/infinite geometry uses distinct origins/width formulas. Its curve half-segment forward shift matches native evidence; do not “center” it without contrary proof. The TH15 beam type checked has non-damaging callbacks; excluding that type itself is not a proven lost damaging laser (children require separate coverage). Unknown TH11 laser vtables explicitly fail snapshot support rather than silently certify safety.

## Reproduction / 本地复核

Run from repository root in Git Bash with the existing Pixi environment and authorized local game files. **The following audit scripts/projects are LOCAL evidence files, not shipped tools.** A clean checkout cannot run them until the retained audit workspace is restored. Do not download game binaries/assets. Check hashes/image IDs and inspect local scripts before rerunning; imports require fresh private project names/directories, never another worker's project. Scripts contain workspace-specific `D:/` paths. Preserve outputs if evidence retention matters.

```sh
# Native static analysis: exact Docker invocations live in these local files.
bash build/audit-th10/import.sh
bash build/audit-th10/target.sh lasers.txt 0041c330 0041c510 0041c8c0 0041d3d0 0041d7c0 0041e700 0041ea40 0041be00
bash build/audit-th10/target.sh geometry.txt 004267f0 004266b0 0041e5c0 0041c8c1 0041f800 004074b0 00407560 004076a0 00407780 004078e0 00407a30
bash build/audit-th10/evidence.sh
bash build/audit-th11/run-initial.sh
bash build/audit-th11/run-followup.sh
bash build/audit-th11/run-assembly.sh
bash build/audit-th15/run.sh
bash build/audit-th15/followup.sh

# Isolated synthetic witnesses; -S -B avoids editable-import build hooks/bytecode.
.pixi/envs/default/python.exe -S -B build/audit-th10/contracts.py
.pixi/envs/default/python.exe -S -B build/audit-th11/constants.py
.pixi/envs/default/python.exe -S -B build/audit-th11/witnesses.py

# Existing local extraction tooling, ECL-only selection (inspect extract.sh first).
MSYS_NO_PATHCONV=1 docker run --rm -v D:/projects/auto-th10/build/audit-spells:/work gcc:16.2.0-trixie bash /work/tooling/build.sh
MSYS_NO_PATHCONV=1 docker run --rm -v D:/projects/auto-th10/build/audit-spells:/work -v D:/th_game:/games:ro gcc:16.2.0-trixie bash /work/extract.sh
.pixi/envs/default/python.exe -S -B build/audit-spells/inventory.py
.pixi/envs/default/python.exe -S -B build/audit-spells/structural_check.py

# Shipped docs-only derivation: reads four metadata TSVs per game, not ECL/assets.
.pixi/envs/default/python.exe -S -B docs/audits/derive-coverage.py
.pixi/envs/default/python.exe -S -B docs/audits/derive-coverage.py --check
```

The original TH10/TH11 first Python witness invocations lacked `-S` and unexpectedly triggered an editable-package CMake build/install reporting no work/up-to-date. Clean isolated reruns are the relevant witnesses, not evidence of a deliberately run full suite. Decompiled inferred calling conventions are imperfect; collision claims rely on corroborating instructions/constants, not guessed prototypes.

[derive-coverage.py](derive-coverage.py) reads only local `spells.tsv`, `attacks.tsv`, `laser-sites.tsv`, `edges.tsv`; independently recomputes non-transition closure, checks per-root function/site/spawn counts against the inventory, and writes only the two documentation tables. Output fields are allowlisted metadata; no arguments, spell text, instructions, raw assets or callback bodies are emitted. `--check` writes nothing and checks deterministic equivalence for all 280 roots.

## Documentation verification / 文档校验

For this documentation pass: deterministic derivation/`--check` passed for all 280 roots; registration totals and per-root closure/function/laser/spawn counts matched the local metadata. All 34 relative links/explicit anchors resolved in the retained workspace. UTF-8/LF, final-newline and trailing-whitespace checks passed; `git diff --check` was clean and the index was empty at inspection. Independent read-only review of these four documentation files against the reports/metadata found no issues. No source build/test suite or live game was run by this docs task; concurrent source edits were left untouched.

## Acceptance boundary / 后续验收

Before promoting any pending work: inspect its committed diff, independently review, run focused native/projection/shared-policy regressions and the full suite, and obtain required live verification for new native fields. Record exact executable/version/difficulty/shot/path and evidence for each named attack; explicitly track unsupported callbacks, scripted discontinuities and delayed hazards. Treat new unknown behavior as unsupported, not stationary-safe by default.

A later authorized gameplay evaluation must separately report death events, deathbomb attempts, bombs, lives lost, clear status and unsupported snapshots across declared attacks/difficulties/seeds. **This pass supplies none of those live measurements and claims neither deathbomb success nor solved life loss.**
