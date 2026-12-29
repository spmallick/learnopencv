# copyright (c) 2020 PaddlePaddle Authors. All Rights Reserve.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
This code is refer from:
https://github.com/WenmuZhou/DBNet.pytorch/blob/master/data_loader/modules/iaa_augment.py
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import cv2
import numpy as np


def _sample(value):
    """Read a fixed value or sample a range from the training configuration."""
    if isinstance(value, (tuple, list)):
        low, high = value
        return np.random.uniform(low, high)
    return float(value)


class IaaAugment:
    """Apply the geometric operations used in the bundled detection configs.

    Keep the original YAML name and accept both the named and positional forms.
    Each random choice is shared between the image and every text polygon.
    """

    def __init__(self, augmenter_args=None, **kwargs):
        if augmenter_args is None:
            augmenter_args = [
                {"type": "Fliplr", "args": {"p": 0.5}},
                {"type": "Affine", "args": {"rotate": [-10, 10]}},
                {"type": "Resize", "args": {"size": [0.5, 3]}},
            ]
        if isinstance(augmenter_args, dict):
            augmenter_args = [augmenter_args]
        parameters = {"Fliplr": "p", "Affine": "rotate", "Resize": "size"}
        self.operations = []
        for item in augmenter_args:
            if isinstance(item, dict):
                name, args = item["type"], item["args"]
            else:
                name, value = item
                args = {parameters.get(name): value}
            if name not in parameters or set(args) != {parameters[name]}:
                raise ValueError(f"Unsupported IaaAugment operation {item!r}")
            self.operations.append((name, args[parameters[name]]))

    def __call__(self, data):
        if not self.operations:
            return data
        image = data["image"]
        # Work on a copy so the caller's original labels remain available.
        polys = np.array(data["polys"], dtype=np.float32, copy=True)
        for name, parameter in self.operations:
            height, width = image.shape[:2]
            if name == "Fliplr":
                if np.random.random() < parameter:
                    image = cv2.flip(image, 1)
                    if polys.size:
                        # The labels use continuous coordinates on [0, width].
                        polys[..., 0] = width - polys[..., 0]
            elif name == "Affine":
                # The configuration measures positive rotation clockwise.
                angle = -_sample(parameter)
                center = ((width - 1) / 2.0, (height - 1) / 2.0)
                matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                image = cv2.warpAffine(image, matrix, (width, height))
                if polys.size:
                    # Pixel centers are offset by half a pixel from box edges.
                    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
                    polys = cv2.transform(polys.reshape(-1, 1, 2), matrix).reshape(polys.shape)
            elif name == "Resize":
                scale = _sample(parameter)
                if scale <= 0:
                    raise ValueError("Resize scale must be positive")
                new_width = max(1, round(width * scale))
                new_height = max(1, round(height * scale))
                image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                # Account for rounding when the source dimensions are odd.
                if polys.size:
                    polys *= [new_width / width, new_height / height]

        data["image"], data["polys"] = image, polys
        return data
