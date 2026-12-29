import os


def get_images_paths(d):
    # Feed the database writers the same image files as the direct loaders.
    extensions = (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif")
    return [
        os.path.join(d, name)
        for name in sorted(os.listdir(d))
        if name.lower().endswith(extensions) and os.path.isfile(os.path.join(d, name))
    ]
