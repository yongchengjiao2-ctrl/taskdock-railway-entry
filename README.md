# A railway from population cells

55.2 on the five practice cities, passing all three tests in each.  
I start from a short peak tour with express chords and a separate spanning tree, then rewire both against directness, vulnerable track and the population served. I share suitable approaches at junctions, bend lines toward dense gaps, add feeders and trim their tips without losing coverage.  
The biggest saving came from replacing the fixed ring with a topology search that budgets vulnerable track, removing 135.4 km across the practice set in that iteration.  
It may fail where an unusually extensive real railway serves a dispersed population better than the density-based target predicts, or where the counted peaks are an atypical subset.

## Run

Use Python 3.12 with NumPy 2.2.6, SciPy 1.15.3 and NetworkX 3.4.2. These versions match the [practice kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa).

```sh
python entry.py city.json network.json
```

The input contains `people` and `peaks`. The output contains `nodes`, `links`, and the indices of the original peaks in their input order.

Each run uses fixed seeds and a fixed number of proposals. The program needs no city identifiers, reference networks, saved routes or online services.
