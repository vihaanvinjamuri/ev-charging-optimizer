# EV Charging Optimizer

Python code for a multi-objective EV charging framework that schedules charging to balance electricity cost against a battery stress proxy, for one vehicle or several vehicles sharing one grid connection. It is the code behind the preprint on Zenodo:

Vinjamuri, V. (2026). Multi-Objective Optimization of Electric Vehicle Charging: A Computational Framework for Balancing Electricity Cost and Battery Degradation under Grid Constraints. Preprint on Zenodo. https://doi.org/10.5281/zenodo.25124437

Live app: https://vihaan-ev-charging-optimizer.streamlit.app

## What it does

Each schedule is the solution of a convex quadratic program written in CVXPY. It minimises

    sum_t price_t * P_t * dt  +  lambda * sum_t P_t^2

subject to the battery state-of-charge update, the charger power limit and the target state of charge. For several vehicles it adds a shared grid cap. The squared-power term is a comparative proxy for battery stress. It is not a lifespan prediction and is not calibrated against measured ageing.

The default scenario is a 60 kWh battery, a 7 kW charger, 95% efficiency, 15-minute slots, arrival at 18:00, a 10 hour window, and a charge from 30% to 90%. The tariff is illustrative.

| Strategy | Cost (INR) | Stress proxy |
|---|---|---|
| Immediate charging | 279.87 | 1050 |
| Cost-only | 185.37 | depends on the solver, see the note below |
| Multi-objective, lambda = 0.2 | 215.85 | 617.4 |

Against cost-only, lambda = 0.2 costs 16.4% more and lowers the stress proxy by 34.0%.

Note: when several time slots share a price, many cost-only schedules tie on cost, so the cost-only stress value can differ between solvers and versions. The cost and the lambda = 0.2 figures are stable.

## Install

Python 3.14 was used for the versions pinned in requirements.txt. Other recent versions may need different pins.

```bash
git clone https://github.com/vihaanvinjamuri/ev-charging-optimizer.git
cd ev-charging-optimizer
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

Use `streamlit run app.py`, not `python app.py`. The app opens at http://localhost:8501. Tabs include Single Vehicle, Multi-Vehicle (Shared Grid), Sensitivity Analysis, Compare Vehicles and At-Home Devices. Vehicle presets cover 15 Indian models (10 cars, 5 scooters) and set only battery capacity and maximum charger power. Scooter charger ratings are approximate.

## Reproduce the main results

```bash
python reproduce_results.py
```

This regenerates the headline numbers of the results chapter from the code in this repository. The fairness and robustness analyses are in `fairness_constraint.py` and `stress_test.py`.

## Check the solver

```bash
python validate.py
```

This replays each schedule through the battery equations, recomputes cost and stress directly, compares the cost-only case with a hand-built greedy solution, and cross-checks CVXPY against an independent SciPy solve. It prints a pass or fail result for each check.

## Use the modules directly

```python
from evcharge import pricing
from evcharge.optimizer import solve_single_vehicle

price_vector = pricing.build_price_vector(arrival_hour=18.0, n_intervals=40, dt_hours=0.25)
result = solve_single_vehicle(
    price_vector, dt_hours=0.25, capacity_kwh=60.0, efficiency=0.95,
    soc_init=30.0, soc_target=90.0, p_max=7.0, degradation_weight=0.2,
)
print(result.cost, result.degradation, result.status)
```

## Repository layout

```
app.py                  Streamlit app
reproduce_results.py    regenerates the headline results
validate.py             solver cross-checks
fairness_constraint.py  shared-grid fairness variant
stress_test.py          robustness checks
find_clean_taper.py     ACN-Data session search (needs your own API token, set as an environment variable)
.devcontainer/          dev container settings
requirements.txt
CITATION.cff
LICENSE
evcharge/
    battery.py          state-of-charge model
    pricing.py          time-of-use pricing
    degradation.py      stress proxy
    optimizer.py        single-vehicle optimiser and immediate-charging baseline
    multi_vehicle.py    shared-grid optimiser
    sensitivity.py      parameter sweeps
    scenarios.py        runs the three single-vehicle strategies
```

## Data

The analysis of a real charging session in the paper uses Caltech's ACN-Data. That dataset is not redistributed here. Download it from its own site under its own terms.

## Limitations

The stress metric is a comparative proxy. Battery tapering, temperature and battery state of health are not modelled. Tariffs are illustrative unless stated otherwise.

## How to cite

Use the "Cite this repository" button on GitHub, or the Zenodo record for this software. Please also cite the preprint above.

## License

MIT. See `LICENSE`.
