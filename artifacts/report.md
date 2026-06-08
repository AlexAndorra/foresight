# Forecaster comparison — 787 held-out player-matches (2023/24 + 2024/25)

Higher log score is better; lower RPS / Brier is better. Goal-count classes {0, 1, 2, 3+}.

```
     model  log_score         ls_95CrI    RPS  Brier  entropy
       sfm    -0.8247 [-0.884, -0.773] 0.0976 0.4713   0.8068
 base_rate    -0.8471 [-0.906, -0.789] 0.1010 0.4836   0.7997
gemma_3_4b    -1.6134 [-1.662, -1.567] 0.2550 0.8176   1.2704
```

## P(row beats column) on log score

```
            base_rate  gemma_3_4b   sfm
base_rate         NaN         1.0  0.01
gemma_3_4b       0.00         NaN  0.00
sfm              0.99         1.0   NaN
```

## Robustness of the headline (rare-event sensitivity)

```
Per-class mean log-score edge (sfm - base_rate; > 0 means sfm better):
  class 0: n= 525  edge=-0.0266
  class 1: n= 208  edge=+0.0749
  class 2: n=  41  edge=+0.2329
  class 3: n=  13  edge=+0.4952

P(sfm beats base_rate): all rows=0.989  |  excl. 3+ goals=0.935  |  excl. >=2 goals=0.622
```

## Provenance

seed=971; held-out = 2023/24 + 2024/25 (players seen in training). SFM convergence: max R-hat=1.010, divergences=12.

![calibration](calibration.webp)
