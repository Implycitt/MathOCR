import cv2
import numpy as np


def open_image(image_path: str) -> np.ndarray:
	image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
	assert image is not None

	return image


def image_normalize(image: np.ndarray) -> None:
	image = image.astype(np.float32)
	image_min = np.amin(image)
	image_max = np.amax(image)
	norm = (
		(image - image_min) * (1.0 / (image_max - image_min)).astype(np.float32) * 255
	)
	return norm


def image_resolution() -> None:
	pass


def image_binarization() -> None:
	pass


def image_alignment() -> None:
	pass


def image_denoise() -> None:
	pass
