# Exitcurve

A fleet manager asks which machines are likely to fail within twelve months. Some machines retire first. Others stop reporting. I built this experiment to measure how much a prediction changes when those two outcomes are handled separately.

![Fleet risk report](evidence/preview.png)

## Reproduce the study

Use Python 3.12. Run the following from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m exitcurve --assets 6000 --seed 37 --draws 500
.\.venv\Scripts\python.exe -m exitcurve.study
Start-Process .\out\exitcurve.html
```

The offline planner ranks simulated assets for a chosen horizon and inspection budget. Select one to compare its failure and retirement curves with the fleet average. Save the top-ranked list as CSV. The Model evaluation tab shows calibration by risk group and monthly errors. Imported CSVs receive the aggregate evaluation only, with no asset-level records embedded in the report. Flagging a machine does not imply that inspecting it prevents a failure.

## What I measured

Five independently seeded, synthetic fleets each contain 4,200 training assets and 1,800 held-out assets. Lower mean monthly Brier scores are better. [Results for every seed](evidence/study.json) include the corresponding full-follow-up score from the simulator.

| Estimator | Mean weighted Brier score |
| --- | ---: |
| Aalen–Johansen population curve | 0.13481 |
| Additive multinomial logistic regression | 0.11212 |
| Neural network with a load and vibration interaction | 0.10968 |

The network scored lower than additive regression in all five simulations. The generator includes a nonlinear load and vibration effect, and the network gets an explicit interaction feature. This comparison measures the entire specification. It cannot isolate the effect of network depth.

On seed 37 the model scored 0.10730 versus 0.13401 for the population curve. The paired 95% bootstrap interval for the difference was [−0.03202, −0.02178] across 500 resamples of held-out assets with the model fixed. The simulator's full outcomes gave 0.10867. Treating early dropouts as event-free gave an optimistic 0.09878.

## Score another asset

```powershell
.\.venv\Scripts\python.exe -m exitcurve --model out/model.json --score 7 0.81 2.3
.\.venv\Scripts\python.exe -m exitcurve --csv out/observed.csv --cutoff 7 --out imported
```

The first command accepts age, load and vibration. It returns twelve monthly rows of probabilities in the order in service, failed, retired. The second command refits from observed data. The JSON model contains numerical arrays and a format version.

Use a CSV with this exact header and one row per asset.

```csv
asset_id,cohort,age,load,vibration,months,event
a017,3,7,0.81,2.3,6,retired
a018,8,2,0.54,1.1,12,censored
```

The two rows illustrate the schema. Use the generated file for a complete fitting example. Cohort is an integer enrollment group. Groups before the cutoff train the model. Use nonoverlapping observation windows when applying this split to historical data. Age and vibration are nonnegative baseline features. Load is between zero and one. Keep units consistent. Months counts completed months from 1 to 12. Events are `failure`, `retired` or `censored`. A machine still in service at month 12 is censored at 12. Events take precedence over dropout in the same month.

## Implementation and assumptions

1. `data.py` validates rows and keeps latent simulator outcomes outside training. Synthetic cohort IDs designate independent groups without an engineered time trend.
2. `model.py` expands only observed asset-months. A 16-unit tanh network predicts three conditional outcomes with a softmax. Explicit backpropagation and Adam fit the monthly log likelihood. Multiplying each event hazard by survival to the beginning of its month gives the increment in cumulative incidence.
3. `evaluate.py` estimates censoring survival in the evaluation sample. A known event at month s receives weight 1/G(s) after that event. An asset still followed at t receives 1/G(t). Earlier dropouts contribute zero. Retired machines remain observed negatives for failure. The evaluation averages per-asset squared errors over 12 months and recomputes the weights in each paired resample.
4. `study.py` fits the additive reference by Newton iterations and compares five seeds. Tests include finite-difference gradients, tied events, no follow-up support, leakage, model reload and conservation of probability.

The weighting assumes independent dropout and sufficient follow-up. Correlated failures, informative dropout or maintenance interventions would need a different evaluation. Imported data never receives the simulator-only comparison.
