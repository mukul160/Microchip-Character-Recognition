import sys, numpy, matplotlib, cv2, sklearn, torch

print("Python     ", sys.version.split()[0])
print("numpy      ", numpy.__version__)
print("matplotlib ", matplotlib.__version__)
print("opencv     ", cv2.__version__, "| from:", cv2.__file__)
print("sklearn    ", sklearn.__version__)
print("torch      ", torch.__version__, "| CUDA available:", torch.cuda.is_available())

img = cv2.imread("data/Test_Image_2026.bmp", cv2.IMREAD_GRAYSCALE)
print("image      ", None if img is None else f"{img.shape}, dtype {img.dtype}")