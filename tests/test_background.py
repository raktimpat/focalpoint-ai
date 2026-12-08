import numpy as np
import pytest

from focalpoint.background import composite, refine_mask, to_rgba


def test_refine_mask_returns_uint8_same_shape():
    soft = np.zeros((64, 64), np.float32)
    soft[16:48, 16:48] = 0.9
    out = refine_mask(soft)
    assert out.shape == (64, 64)
    assert out.dtype == np.uint8
    assert out[32, 32] > 200
    assert out[0, 0] == 0


def test_refine_mask_keeps_only_largest_component():
    soft = np.zeros((80, 80), np.float32)
    soft[5:15, 5:15] = 1.0    # small blob
    soft[30:70, 30:70] = 1.0  # large blob
    out = refine_mask(soft, blur_sigma=0)
    assert out[10, 10] == 0
    assert out[50, 50] == 255


def test_refine_mask_rejects_non_2d_input():
    with pytest.raises(ValueError):
        refine_mask(np.zeros((4, 4, 3), np.float32))


def test_composite_uses_solid_background_outside_mask():
    image = np.full((8, 8, 3), 10, np.uint8)
    mask = np.zeros((8, 8), np.uint8)
    mask[:4] = 255
    out = composite(image, mask, background=(255, 255, 255))
    assert (out[:4] == 10).all()
    assert (out[4:] == 255).all()


def test_to_rgba_sets_alpha_from_mask():
    image = np.zeros((2, 2, 3), np.uint8)
    mask = np.array([[255, 0], [0, 255]], np.uint8)
    out = to_rgba(image, mask)
    assert out.shape == (2, 2, 4)
    assert out[..., 3].tolist() == [[255, 0], [0, 255]]
