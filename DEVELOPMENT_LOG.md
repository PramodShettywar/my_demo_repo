# Development log

## Roadmap

1. Inspect environment and datasets
2. Simulator, validation and feature engine
3. Training protocol and benchmarks
4. Explanations, storage and API
5. Investigation agent
6. Dashboard
7. Tests, Docker and documentation

All steps are complete.

## Findings that changed the design

| Finding | Action |
|---|---|
| ULB has no customer key, and PaySim payers rarely repeat, so neither supports behavioural features | Wrote a simulator for the platform and kept both public sets as benchmarks |
| First simulator: only fraud ever paid external accounts, making payee age a giveaway | Gave legitimate customers external payees; added a regression test |
| PaySim validation PR-AUC was about 1.0. One rule, `amount == oldbalanceOrg`, finds 97.8% of fraud with 100% precision | Excluded payer balance; PR-AUC fell to a believable level |
| Shuffled-label check scored three times the base rate, because early stopping still saw real validation labels | Shuffled those too and averaged five runs; it is now close to the base rate |
| `.gitignore` entry `data/` also matched `src/fraudshield/data/`; found when the container failed to import it | Anchored the pattern to the repository root |
| Two training jobs at once were many times slower because each used every core | Added `FRAUDSHIELD_JOBS` |
| The interface displayed "100.0%" fraud probability | Shows ">99.9%"; a prediction is never certain |

## Decisions

- **Time-based splits only.** Random splits would let the model see a customer's future.
- **Separate validation sets** for model choice and for thresholds, so neither inflates the other. The test period drives no decision.
- **Selection stays on validation data**, even where another model did better on the test period, as Random Forest did on ULB.
- **SMOTE was selected for the platform model** by a margin too small to matter (0.9081 against 0.9080 without it). Rebalancing barely affects boosted trees here.
- **LightGBM for ranking, rules for naming.** Pattern rules describe alerts and never raise them.
- **Rule-based assistant as fallback**, clearly labelled, so the product works without an API key.

## Verification

- 116 automated tests pass, including scenarios on the full trained model
- Rebuilding from scratch reproduced identical platform and ULB metrics
- Every page was exercised in Chromium: light, dark and phone width, with no console errors
- The API examples in `docs/API.md` were run as written
- The Docker image was built, started, trained and restarted on a reduced dataset. The Debian mirror was blocked in the build sandbox, so `libgomp1`
  was copied in for that test; the `apt-get` line in the Dockerfile itself has not been run
- Not verified: calls to the live Claude API (no key was available)
