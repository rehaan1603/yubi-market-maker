# Benchmark results

```json
{
  "seeds": "5000..5019",
  "steps_per_episode": 5000,
  "throughput_steps_per_s": 60185,
  "python": "3.12.10",
  "numpy": "2.5.3",
  "platform": "Windows-11-10.0.26300-SP0",
  "max_inv": 50
}
```

| regime | agent | PnL mean | PnL p5 | PnL std | Sharpe | MaxDD | fills | spread capture | adverse cost | max inv | breaches |
|---|---|---|---|---|---|---|---|---|---|---|---|
| calm | fixed_spread | -87 | -943 | 707 | -0.17 | 755 | 54 | 11 | 160 | 50 | 0 |
| calm | skew_only | -76 | -469 | 243 | -0.19 | 380 | 63 | 67 | 109 | 17 | 0 |
| calm | adaptive | 147 | -110 | 176 | 0.95 | 164 | 78 | 205 | 59 | 17 | 0 |
| volatile | fixed_spread | -2769 | -5136 | 1816 | -1.05 | 4244 | 398 | 22 | 2933 | 50 | 0 |
| volatile | skew_only | -1794 | -3138 | 742 | -2.39 | 2001 | 459 | 521 | 2452 | 17 | 0 |
| volatile | adaptive | 389 | -14 | 317 | 0.75 | 470 | 177 | 851 | 403 | 22 | 0 |
| toxic | fixed_spread | -3286 | -6068 | 1674 | -1.71 | 3913 | 792 | 9 | 3919 | 50 | 0 |
| toxic | skew_only | -1770 | -2437 | 390 | -3.07 | 1859 | 815 | 771 | 2608 | 17 | 0 |
| toxic | adaptive | 346 | -384 | 609 | 0.66 | 463 | 372 | 1033 | 653 | 32 | 0 |
| regime_switch | fixed_spread | -1556 | -3227 | 1624 | -0.90 | 2408 | 421 | 10 | 2252 | 50 | 0 |
| regime_switch | skew_only | -1038 | -1596 | 415 | -1.93 | 1194 | 443 | 443 | 1579 | 17 | 0 |
| regime_switch | adaptive | 344 | -165 | 327 | 0.79 | 366 | 216 | 672 | 335 | 26 | 0 |
