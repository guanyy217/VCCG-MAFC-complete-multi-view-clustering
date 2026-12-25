# Image Segmentation data

The examples derive from *Image Segmentation* (1990), UCI Machine Learning Repository. [Dataset DOI 10.24432/C5GP4N](https://doi.org/10.24432/C5GP4N). The [UCI record](https://archive.ics.uci.edu/dataset/50/image+segmentation) licenses the dataset under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The bundle retains the benchmark's frozen example order and original view split. The 19 published numeric attributes are grouped into nine region and edge features in `X0` and ten color features in `X1`. The two arrays are float32 and stored in `data/features.npz`. The class indices in `data/labels.npy` use the paper benchmark order BRICKFACE, SKY, FOLIAGE, CEMENT, WINDOW, PATH and GRASS. All 2,310 feature-label rows, including duplicates, were checked against the concatenated public UCI files [as mirrored here](https://github.com/scoliann/KnnEnsemble/blob/master/datasets/imageSegmentation/segmentation.dataAndTest).

The derived example arrays are shared under CC BY 4.0. The MIT license applies to the software. The dataset includes features and class indices. It contains no raw images.
