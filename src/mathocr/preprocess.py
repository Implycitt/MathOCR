import cv2
import numpy as np


def open_image(image_path: str) -> np.ndarray:
	image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
	assert image is not None

	return image


def image_normalize(image: np.ndarray) -> np.ndarray:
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


def keystone_effect_correction(image: np.ndarray) -> np.ndarray:
	corrected_keystone: np.ndarray = np.array([])
	return corrected_keystone


def _shi_tomasi(image: np.ndarray) -> None:
	pass


def _sobel(image: np.ndarray) -> np.ndarray:
	Sobel_x = np.array([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]])
	Sobel_y = np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]])
	[rows, columns] = np.shape(image)
	sobel_image = np.zeros(shape=(rows, columns))

	for x in range(rows - 2):
		for y in range(columns - 2):
			grad_x = np.sum(np.multiply(Sobel_x, image[x : x + 3, y : y + 3]))
			grad_y = np.sum(np.multiply(Sobel_y, image[x : x + 3, y : y + 3]))
			sobel_image[x + 1, y + 1] = np.sqrt(grad_x**2 + grad_y**2)

	return sobel_image
