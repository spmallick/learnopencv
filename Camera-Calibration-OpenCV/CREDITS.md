# Photo and data credits

Yuqi Han, Qi Cai and Yuanxin Wu, Shanghai Jiao Tong University.
[Camera Calibration Dataset with Two Scenarios: Fixed Camera and Fixed Pattern, version 1](https://doi.org/10.5281/zenodo.16728769), Zenodo, 2025.
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The 46 files in the release ZIP under `data/GoPro` are unchanged JPEGs from the fixed-camera GoPro Wide folder. The source was checked on December 30, 2026. The files keep the original pixels, file names and camera metadata. The manifest records the original SHA-256 digests. Photo 1 is filed in that folder but its GoPro setting differs from the other 216. All measurements in this package use this same directory.

Minakshi Das and Satya Mallick, LearnOpenCV, selected views, detected and refined the corners, extracted the photo setting, calculated the fits and prepared the comparisons. The coordinate cache, error tables, paired plot and board coverage diagram derive from these observations. The file `undistorted.jpg` is image 144 remapped with the five-coefficient calibration from 39 views, cropped by the choice of output camera matrix and saved as a JPEG. The notebook also displays overlays and comparisons. These photo derivatives and supplied dataset extracts carry the same [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms. Retain the credits and indicate further changes when sharing them.

Method by Zhengyou Zhang in [A Flexible New Technique for Camera Calibration](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/), 2000. Calculations use [OpenCV](https://opencv.org/). GoPro is a trademark of its owner. No endorsement by the dataset authors or camera manufacturer is implied.
