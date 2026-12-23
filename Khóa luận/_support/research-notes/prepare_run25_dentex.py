"""Prepare only the DENTEX repack's diagnosis training films for academic transfer."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image, ImageOps


REVISION = 'c1a6e6e488e79abb6be4b2d0c662f021db6dbbd5'
REPO = 'tirandazdylan/dentex-panoramic'
SOURCE_FILE = 'diagnosis/train-00000-of-00001.parquet'
SOURCE_SHA256 = 'be89066026604e4c70df1781768db9c333cdc641fe14e29e620a3d0534870247'
SIZE = 448
CLASSES = ('Impacted', 'Caries', 'Periapical Lesion', 'Deep Caries')


def pad_film(image, size=SIZE):
    """Letterbox with an explicit coordinate transform for tooth boxes."""
    image = ImageOps.exif_transpose(image).convert('RGB')
    width, height = image.size
    scale = size / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - w) // 2, (size - h) // 2
    canvas = Image.new('RGB', (size, size))
    canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), (left, top))
    return canvas, (w / width, h / height, left, top), (left, top, left + w, top + h)


def box_in_canvas(box, transform, bounds):
    x, y, w, h = map(float, box)
    sx, sy, left, top = transform
    x1 = max(bounds[0], min(bounds[2], x * sx + left))
    y1 = max(bounds[1], min(bounds[3], y * sy + top))
    x2 = max(bounds[0], min(bounds[2], (x + w) * sx + left))
    y2 = max(bounds[1], min(bounds[3], (y + h) * sy + top))
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Invalid tooth rectangle after resizing.')
    return [x1, y1, x2, y2]


def prepare(parquet, destination):
    import pyarrow.parquet as pq

    destination.mkdir(parents=True, exist_ok=True)
    with parquet.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError('Pinned source parquet checksum mismatch.')
    f = pq.ParquetFile(parquet)
    if f.metadata.num_rows != 565:
        raise ValueError('Expected the pinned diagnosis training partition.')
    films, seen, counts = [], set(), [0] * len(CLASSES)
    with zipfile.ZipFile(destination / 'films.zip', 'w', compression=zipfile.ZIP_STORED) as archive:
        for batch in f.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                film_id = row['film_id']
                if film_id in seen:
                    raise ValueError('Duplicate film in training partition.')
                seen.add(film_id)
                with Image.open(io.BytesIO(row['image']['bytes'])) as original:
                    if ImageOps.exif_transpose(original).size != (row['width'], row['height']):
                        raise ValueError('Source annotation dimensions disagree.')
                    image, transform, bounds = pad_film(original)
                boxes, labels = row['objects']['bbox'], row['objects']['diagnosis']
                if len(boxes) != len(labels):
                    raise ValueError('Source boxes and diagnoses disagree.')
                annotations = []
                for box, label in zip(boxes, labels):
                    if not 0 <= label < len(CLASSES):
                        raise ValueError('Unexpected DENTEX label.')
                    annotations.append({'box': box_in_canvas(box, transform, bounds), 'class': label})
                    counts[label] += 1
                buffer = io.BytesIO()
                image.convert('L').save(buffer, format='PNG', optimize=True)
                encoded = buffer.getvalue()
                name = f'film_{len(films):04d}.png'
                archive.writestr(name, encoded)
                films.append({'file': name, 'sha256': hashlib.sha256(encoded).hexdigest(),
                              'bounds': bounds, 'annotations': annotations})
    if sum(counts) != 2879:
        raise ValueError('Unexpected diagnosis count in pinned training partition.')
    manifest = {'source': REPO, 'revision': REVISION, 'source_file': SOURCE_FILE,
                'source_sha256': digest,
                'size': SIZE, 'classes': CLASSES, 'films': films, 'class_counts': counts,
                'source_split': 'train', 'external_validation_or_test_opened': False}
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    (destination / 'ATTRIBUTION.txt').write_text(
        'DENTEX Challenge 2023, Hamamci et al., arXiv:2305.19112 and MICCAI 2023.\n'
        'Original: https://doi.org/10.5281/zenodo.7812323\n'
        'Original HF data: https://huggingface.co/datasets/ibrahimhamamci/DENTEX\n'
        f'Repacked source: https://huggingface.co/datasets/{REPO}/tree/{REVISION}\n'
        'Source repack lists CC BY 4.0; original HF dataset lists CC BY-NC-SA 4.0.\n'
        'This modified academic research copy follows CC BY-NC-SA 4.0.\n'
        'https://creativecommons.org/licenses/by-nc-sa/4.0/\n'
        'Changes: training films only, grayscale PNG letterboxed to 448px, adjusted boxes, renamed files.\n',
        encoding='utf8')
    print(f'Prepared {len(films)} training films; annotation class counts: {counts}')


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[3] / '_support/dist/run25-external'
    prepare(root / 'diagnosis-train.parquet', root / 'upload')
