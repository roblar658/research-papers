## Effect of different wavelets, compared to W3. CDF 9/7 (JPEG2000) + CVD-MAC and CVD-DCT + CVD-MAC

Results shows W3. CDF 9/7 (JPEG2000) + CVD-MAC and W2. CDF 5/3 (LeGall) + CVD-MAC is far better than CVD-DCT + CVD-MAC.

## Effect of batching sequential images inside one image, while using delta huffman and EMA smoothing

Normal image only use 8 bits (0-255), rest of values can be used for other stuff;one
can store number like 10104, that contains more information, without need of using a extra channel (like alpha)

Results: storing 2 sequential (and somethimes 4 sequential images) inside 1 image gives the best results, but 8 images degrades compression and throughtput of server/client communcation.

## Finding anomality in vidoes using delta huffman and EMA smoothing
 Finding anomality in videos using delta huffman and EMA smoothing
 
## Improvement work on new jpeg baseline; adaptive arimetic+prediction+quadtree
Results: Got improvement wiht MSE-Optimal RDOQ, Chroma-from-Luma
Prediction, and Unified Pure-Binary CABAC (better arimethic coding, instead of pure adaptive arimetic coding)

## What should huffman be replaced with in JPEG baseline (1992)?
Document that compares huffman with other approaches, like  Fibonacci, Exp-Golomb, Golomb-Rice,
Adaptive Arithmetic, and rANS.

Results shows Adaptive ariithmetics is the best choice.

## Several documents of improved version of ROF, with blind picking of different ROF models
Using noise statistics, to choose the right ROF models, for better denoising results. 

Not perfect in high noise scenarios, for some types of noise.

Is tested in both light and dark contexts.

## Overview of rudin ocher fatimi, for improved denoising
Rudin ocher fatimi combined with Chambolle’s dual projection and Nesterov
acceleration (FISTA), adaptive momentum restart, and a damped log-secant Morozov discrepancy
controller.

Also gives directions to litterature, where other authuors may have found improvments - improvement of handling periodic noise and uniform noise
## Paired comparisions of [quad tree of block sizes + intra prediction] and [only quad tree] jpeg
Shows [quad tree of block sizes + intra prediction], in jpeg, seems to always be the better choice.
## Handling static 8x8 block weakness in baseline jpeg using quad tree
Shows one always should use a quad tree to dynamically set block sizes.
## Jpeg prediction extention of  baseline jpeg
Shows primitive prediction have varying compression results, depending on light conditions - adaptive prediction (related to direction) seems to be the best option.

## Jpeg from information theoretical perspective

Identifies information theoretical weaknesses in JPEG baseline (from 1992) and show how modern solutions (including modern JPEG) fills that gap.

## Cluster overview (>1000 pages about 200 existing clustering algorithms, containing at least 400 new mathematical results in computer science)

Corresponding monograph compiler:

https://github.com/roblar658/clusterOverview/tree/main/monograph/

Code and datasets used for benchmarking:

https://github.com/roblar658/clusterOverview/

## Chord bisector clustering

Correspinding file : chordBisectClustering.py

<img width="959" height="566" alt="image" src="https://github.com/user-attachments/assets/dd0595e2-1a61-48b6-a6ae-ee7dc5ed8c90" />

## Symplectic Discrepancy-Lattice Clustering 

Corresponding file: SDGClustering.py

Has following output for test data:

<img width="959" height="544" alt="image" src="https://github.com/user-attachments/assets/cb7e9e7e-966b-477b-abab-d61208401c30" />
