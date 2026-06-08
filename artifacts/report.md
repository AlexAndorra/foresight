# Forecaster comparison — 787 held-out player-matches (2023/24 + 2024/25)

Higher log score is better; lower RPS / Brier is better. Goal-count classes {0, 1, 2, 3+}.

```
     model  log_score         ls_95CrI    RPS  Brier  entropy
       sfm    -0.8247 [-0.884, -0.773] 0.0976 0.4713   0.8068
 base_rate    -0.8471 [-0.906, -0.789] 0.1010 0.4836   0.7997
gemma_3_4b    -0.8493 [-0.906, -0.794] 0.1012 0.4853   0.8298
```

## P(row beats column) on log score

```
            base_rate  gemma_3_4b   sfm
base_rate         NaN        0.75  0.01
gemma_3_4b       0.25         NaN  0.01
sfm              0.99        0.99   NaN
```

![calibration](calibration.webp)
