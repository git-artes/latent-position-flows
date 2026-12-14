# Embedding dimension as in graspologic (training graphs)

| data | n | d used | first elbow: share of graphs | second elbow (the default): share of graphs | median | max (MultipleASE) | mean graph | negative eigenvalues among the second-elbow ones |
|---|---|---|---|---|---|---|---|---|
| abide | 116 | 8 | 1: 10%, 2: 39%, 3: 42%, 4: 9% | 2: 1%, 3: 11%, 4: 40%, 5: 40%, 6: 9% | 4 | 6 | [3, 5] | 0.0 |
| taxi100 | 100 | 3 | 1: 46%, 2: 54%, 3: 0% | 2: 1%, 3: 99%, 5: 0% | 3 | 5 | [2, 3] | 0.0 |
| t3 | 64 | 2 | 1: 70%, 2: 30% | 2: 38%, 3: 38%, 4: 22%, 5: 3% | 3 | 5 | [1, 2] | 0.9 |
| famspmid | 64 | 2 | 1: 76%, 2: 24% | 2: 59%, 3: 25%, 4: 14%, 5: 2% | 2 | 5 | [1, 2] | 0.6 |

Noise removed per dimension (trace / d, mean over nodes and graphs)

| data | sigma | CLT part S | blur part tau^2 (eps .2) | ratio |
|---|---|---|---|---|
| abide | 0.282 | 0.00742 | 0.00496 | 0.67 |
| taxi100 | 0.507 | 0.00476 | 0.01608 | 3.38 |
| t3 | 0.389 | 0.01439 | 0.00945 | 0.66 |
| famspmid | 0.391 | 0.01370 | 0.00956 | 0.70 |
