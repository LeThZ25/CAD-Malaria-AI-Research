import numpy as np
from PIL import Image, ImageDraw

from cell_segmentation import crop_cells, detect_cells


def test_blank_image_has_no_candidates():
    assert detect_cells(Image.new('RGB', (320, 240), 'white'), 48)['cells'] == []


def test_separated_and_touching_cells_keep_coordinate_mapping():
    image = Image.new('RGB', (360, 260), (205, 225, 200))
    draw = ImageDraw.Draw(image)
    centers = [(70, 70), (185, 150), (228, 150)]
    for x, y in centers:
        draw.ellipse((x-27, y-27, x+27, y+27), fill=(175, 125, 155), outline=(130, 75, 120), width=3)
    result = detect_cells(image, 54)
    assert len(result['cells']) == 3
    for x, y in centers:
        assert any(c['bbox'][0] <= x < c['bbox'][2] and c['bbox'][1] <= y < c['bbox'][3]
                   for c in result['cells'])
    for cell, crop in zip(result['cells'], crop_cells(image, result['cells'])):
        x0, y0, x1, y1 = cell['crop_box']
        assert 0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height
        assert crop.width == crop.height
        np.testing.assert_array_equal(np.array(crop), np.array(image)[y0:y1, x0:x1])


def test_edge_exclusion_and_limit_are_explicit():
    image = Image.new('RGB', (300, 200), (205, 225, 200))
    draw = ImageDraw.Draw(image)
    for x, y in [(0, 80), (100, 80), (210, 80)]:
        draw.ellipse((x-25, y-25, x+25, y+25), fill=(170, 110, 150))
    result = detect_cells(image, 50, limit=1)
    assert result['total_candidates'] == 2
    assert result['truncated'] and len(result['cells']) == 1
    assert all(c['bbox'][0] > 0 for c in result['cells'])


def test_downsampled_detection_returns_original_pixel_coordinates():
    image = Image.new('RGB', (2160, 1800), (205, 225, 200))
    draw = ImageDraw.Draw(image)
    draw.ellipse((780, 680, 1100, 1000), fill=(175, 125, 155), outline=(130, 75, 120), width=12)
    cells = detect_cells(image, 320)['cells']
    assert len(cells) == 1
    x0, y0, x1, y1 = cells[0]['bbox']
    assert x0 <= 940 < x1 and y0 <= 840 < y1
    assert x1-x0 > 250 and y1-y0 > 250


def test_batch_chunking_preserves_order_and_handles_last_partial_batch():
    from unittest.mock import patch
    from multicell_ui import batch_scores
    class Model:
        def __init__(self): self.sizes=[]
        def predict(self, batch, verbose=0):
            self.sizes.append(len(batch))
            return batch[:, 0, 0, 0, None]
    images = list(range(65))
    def fake_preprocess(value, name):
        return np.full((1, 2, 2, 3), value/100, dtype='float32'), None
    model = Model()
    with patch('multicell_ui.preprocess_rgb', side_effect=fake_preprocess):
        scores = batch_scores(model, images, 'custom_cnn')
    assert model.sizes == [32, 32, 1]
    np.testing.assert_allclose(scores, np.arange(65)/100, atol=1e-6)
