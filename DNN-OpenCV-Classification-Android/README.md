## Image Classification with OpenCV for Android

**This repository contains the code for [Image Classification with OpenCV for Android](https://www.learnopencv.com/image-classification-with-opencv-for-android/) blogpost**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/iryux8cmo872fwd/AAAnz-XBt21iS9_tubco6tGia?dl=1)


## Export and check the MobileNetV2 model

Run the following commands in this directory using Python 3.12 on Linux.
The first run downloads the original ImageNet V1 weights through torchvision.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python Mobilenetv2ToOnnx.py
python Mobilenetv2ToOnnx.py --input_image test_img_cup.jpg
```

The default input is `test_img_cup.jpg`. The script compares the PyTorch and
ONNX Runtime scores to three decimal places, prints the predicted class
and writes a single `models/pytorch_mobilenet.onnx` file. It uses the
legacy PyTorch ONNX exporter and opset 10 to keep the model readable by
OpenCV 4.3. The supplied example produces the class `cup`.
The Android project already includes a model in `app/src/main/assets` inside
`img_classification_android`. Re-exporting it is optional.

## Original OpenCV 4.3 build notes

The following native build notes are retained for readers of the original
tutorial. They describe an older Linux setup with Python 3.7. Keep it
separate from the Python 3.12 exporter above. The exporter does not need
a source build of OpenCV. Do not copy older Python extension modules into
the export environment.

### OpenCV

In this blog post we are using OpenCV 4.3.0 unavailable via `pip`. The first step is building the OpenCV library. To do so:

1. Check the list of the below libraries. Install the missed dependencies:

```bash
sudo apt-get update
sudo apt-get install build-essential cmake unzip pkg-config
sudo apt-get install libjpeg-dev libpng-dev libtiff-dev
sudo apt-get install libavcodec-dev libavformat-dev libswscale-dev libv4l-dev
sudo apt-get install libxvidcore-dev libx264-dev
sudo apt-get install libgtk-3-dev
sudo apt-get install libatlas-base-dev gfortran
sudo apt-get install python3-dev
```

For OpenCV Java installation we used default Java Runtime Environment and Java Development Kit:

```bash
sudo apt-get install default-jre
sudo apt-get install default-jdk
sudo apt-get install ant
```

2. Download the latest OpenCV version from the official repository:

```bash
cd ~
wget -O opencv.zip https://github.com/opencv/opencv/archive/4.3.0.zip
wget -O opencv_contrib.zip https://github.com/opencv/opencv_contrib/archive/4.3.0.zip
```

3. Unzip the downloaded archives:

```bash
unzip opencv.zip
unzip opencv_contrib.zip
```

4. Rename the directories to match CMake paths:

```bash
mv opencv-4.3.0 opencv
mv opencv_contrib-4.3.0 opencv_contrib
```

5. Compile OpenCV. Create and enter a build directory:

```bash
cd ~/opencv
mkdir build && cd build
```

6. Run CMake to configure the OpenCV build. Don't forget to set the right pass to the ``PYTHON_EXECUTABLE``:

```bash
cmake -D CMAKE_BUILD_TYPE=RELEASE \
 -D CMAKE_INSTALL_PREFIX=/usr/local \
 -D INSTALL_PYTHON_EXAMPLES=OFF \
 -D INSTALL_C_EXAMPLES=OFF \
 -D OPENCV_ENABLE_NONFREE=ON \
 -D OPENCV_EXTRA_MODULES_PATH=~/opencv_contrib/modules \
 -D PYTHON_EXECUTABLE=~/env/bin/python3 \
 -D ANT_EXECUTABLE=/usr/bin/ant \
 -D BUILD_SHARED_LIBRARY=OFF \
 -D BUILD_TESTS=OFF \
 -D BUILD_PERF_TESTS=OFF \
 -D BUILD_EXAMPLES=ON ..
```

If you want to configure the build with some specific Java version, please, add the following fields, verifying the paths:

```bash
 -D JAVA_AWT_INCLUDE_PATH=/usr/lib/jvm/java-1.x.x-openjdk-amd64/include \
 -D JAVA_AWT_LIBRARY=/usr/lib/jvm/java-1.x.x-openjdk-amd64/lib/libawt.so \
 -D JAVA_INCLUDE_PATH=/usr/lib/jvm/java-1.x.x-openjdk-amd64/include \
 -D JAVA_INCLUDE_PATH2=/usr/lib/jvm/java-1.x.x-openjdk-amd64/include/linux \
 -D JAVA_JVM_LIBRARY=/usr/lib/jvm/java-1.x.x-openjdk-amd64/include/jni.h \
```

7. Check the output and make sure that everything is set correctly. After that we're ready to build it with:

```bash
make -j8
```

Make sure, you didn't get any errors. In case of successful completion you will find the following files in the ``build`` directory ``lib/python3/cv2.cpython-37m-x86_64-linux-gnu.so``.

Then run the following command:

```bash
sudo ldconfig
```

which creates the necessary links and cache to our freshly built shared library.

The last step is to move ``lib/python3/cv2.cpython-37m-x86_64-linux-gnu.so`` into the virtual environment installed packages:

```bash
cp lib/python3/cv2.cpython-36m-x86_64-linux-gnu.so ~/env/lib/python3.7/site-packages/cv2.so
```

### OpenCV Android

For Android application development we will need [OpenCV for Android](https://github.com/opencv/opencv/releases/tag/4.3.0):

```bash
wget https://github.com/opencv/opencv/releases/download/4.3.0/opencv-4.3.0-android-sdk.zip -O opencv-4.3.0-android-sdk.zip
unzip opencv-4.3.0-android-sdk.zip
rm opencv-4.3.0-android-sdk.zip
```

---

<p align="center">
  <a href="https://bigvision.ai/">
    <img src="https://bigvision.ai/logos/logo.png" alt="BigVision.AI" width="300">
  </a>
</p>

<h2 align="center">Build Production-Ready Computer Vision &amp; AI Solutions</h2>

<p align="center">
  LearnOpenCV is maintained by <a href="https://bigvision.ai/"><strong>BigVision.AI</strong></a>, a computer vision and AI consulting company. We help organizations design, build, optimize, and deploy production-ready AI solutions. Our team has deep expertise in computer vision, deep learning, multimodal AI, and edge deployment, with experience solving complex technical challenges across industries.
</p>

<p align="center">
  Have a project in mind? Talk with our expert AI solution builders.
</p>

<p align="center">
  <a href="https://bigvision.ai/expert-ai-solution-builders?utm_source=locv-github">
    <img src="https://img.shields.io/badge/Get%20in%20Touch-087EA4?style=for-the-badge" alt="Get in Touch with BigVision.AI">
  </a>
</p>
