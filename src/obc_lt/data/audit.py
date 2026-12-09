"""Decode, hash, and group originals without altering them."""
import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from obc_lt.common import save_json


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        x, y = self.find(x), self.find(y)
        self.parent[max(x, y)] = min(x, y)


def inspect_image(args):
    path, raw, mapping = args
    rel = path.relative_to(raw)
    class_id = rel.parts[1]
    char = mapping.get(class_id, ' / '.join(mapping.get(x, '') for x in class_id.split('_')))
    row = {'path': rel.as_posix(), 'class_id': class_id, 'char': char,
           'source': next((p.split('_')[0] for p in reversed(rel.parts[2:]) if p.split('_')[0] in {'X','L','G','Y','H'}), 'UNKNOWN'), 'width': 0, 'height': 0, 'mode': '', 'ok': 0,
           'sha1': '', 'pixel_sha1': '', 'phash': '', 'error': ''}
    small = np.zeros(1024, dtype=np.uint8)
    try:
        payload = path.read_bytes()
        row['sha1'] = hashlib.sha1(payload).hexdigest()
        with Image.open(io.BytesIO(payload)) as im:
            im.load()
            row.update(width=im.width, height=im.height, mode=im.mode)
            gray = im.convert('L')
            row['pixel_sha1'] = hashlib.sha1(str(gray.size).encode() + gray.tobytes()).hexdigest()
            row['phash'] = str(imagehash.phash(gray))
            small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS)).flatten()
            row['ok'] = 1
    except Exception as e:
        row['error'] = '{}: {}'.format(type(e).__name__, str(e))
    return row, small


def audit(raw_dir, out_dir, phash_threshold=4, rmse_threshold=0.06, workers=4):
    if not 0 <= phash_threshold <= 8:
        raise ValueError('Supported pHash threshold: 0..8')
    raw, out = Path(raw_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mapping_file = raw / 'deciphered/ID_to_chinese.json'
    mapping = json.loads(mapping_file.read_text(encoding='utf-8'))
    paths = sorted(p for p in (raw / 'deciphered').rglob('*') if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.gif'})
    if not paths:
        raise ValueError('No deciphered images found')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inspected = list(tqdm(pool.map(inspect_image, ((p, raw, mapping) for p in paths)), total=len(paths), desc='decode/hash'))
    rows = [r for r, _ in inspected]
    small = np.stack([s for _, s in inspected])
    uf = UnionFind(len(rows))
    exact, pixels = {}, {}
    pairs = []
    for i, row in enumerate(rows):
        if not row['ok']:
            continue
        for key, table, reason in [('sha1', exact, 'file_exact'), ('pixel_sha1', pixels, 'pixel_exact')]:
            value = row[key]
            if value in table:
                j = table[value]
                if uf.find(i) != uf.find(j):
                    pairs.append((j, i, reason, 0, 0.0))
                uf.union(i, j)
            else:
                table[value] = i
    # Multi-index hashing: with threshold+1 disjoint bands any pair within
    # threshold must agree in at least one band (pigeonhole principle).
    bands = phash_threshold + 1
    edges = np.linspace(0, 64, bands + 1, dtype=int)
    buckets = [defaultdict(list) for _ in range(bands)]
    hashes = {}
    checked = 0
    for i, row in enumerate(tqdm(rows, desc='near duplicates')):
        if not row['ok']:
            continue
        value = int(row['phash'], 16)
        keys = [(value >> int(edges[b])) & ((1 << int(edges[b+1]-edges[b])) - 1) for b in range(bands)]
        candidates = set()
        for b, key in enumerate(keys):
            candidates.update(buckets[b].get(key, []))
        for j in sorted(candidates):
            if uf.find(i) == uf.find(j):
                continue
            distance = bin(value ^ hashes[j]).count('1')
            if distance <= phash_threshold:
                checked += 1
                rmse = float(np.sqrt(np.mean((small[i].astype(np.float32)/255 - small[j].astype(np.float32)/255)**2)))
                if rmse <= rmse_threshold:
                    uf.union(i, j)
                    pairs.append((j, i, 'phash_rmse', distance, rmse))
        hashes[i] = value
        # identical thumbnails have identical decisions against all future pairs;
        # keep one representative per pixel hash to avoid quadratic exact groups.
        if pixels[row['pixel_sha1']] == i:
            for b, key in enumerate(keys):
                buckets[b][key].append(i)
    for i, row in enumerate(rows):
        row['dup_group'] = 'g{:07d}'.format(uf.find(i)) if row['ok'] else ''
    df = pd.DataFrame(rows)
    df.to_csv(out / 'manifest.csv', index=False, lineterminator='\n')
    pair_rows = [{'path_a': rows[a]['path'], 'path_b': rows[b]['path'], 'class_a': rows[a]['class_id'],
                  'class_b': rows[b]['class_id'], 'reason': reason, 'phash_distance': d, 'rmse': e}
                 for a,b,reason,d,e in pairs]
    pd.DataFrame(pair_rows, columns=['path_a','path_b','class_a','class_b','reason','phash_distance','rmse']).to_csv(out/'duplicate_pairs.csv',index=False)
    valid = df[df.ok == 1]
    counts = valid.groupby('class_id').dup_group.nunique()
    multi = valid.groupby('dup_group').class_id.nunique()
    cross_ids = set(multi[multi > 1].index)
    valid[valid.dup_group.isin(cross_ids)].to_csv(out/'cross_class_duplicates.csv',index=False)
    stats = {'images': len(df), 'classes': int(df.class_id.nunique()), 'corrupt': int((df.ok == 0).sum()),
             'mapping_entries': len(mapping), 'missing_mapping': int((df['char'] == '').sum()),
             'sources': {str(k): int(v) for k,v in df.source.value_counts().sort_index().items()},
             'independent_groups': int(valid.dup_group.nunique()), 'cross_class_groups': len(cross_ids),
             'classes_ge3_groups': int((counts>=3).sum()), 'images_ge3_groups': int(valid[valid.class_id.isin(counts[counts>=3].index)].shape[0]),
             'classes_2_groups': int((counts==2).sum()), 'classes_1_group': int((counts==1).sum()),
             'phash_threshold': phash_threshold, 'normalized_rmse_threshold': rmse_threshold,
             'group_count_quantiles': counts.quantile([0,.25,.5,.75,.9,1]).to_dict(),
             'near_pairs_checked_rmse': checked}
    save_json(out/'audit.json',stats)
    counts.rename('independent_groups').to_csv(out/'class_group_counts.csv')
    report = '# 全量数据检查（实测）\n\n' + '\n'.join('- {}: {}'.format(k,v) for k,v in stats.items())
    report += '\n\n去重：文件 SHA-1 或解码灰度像素 SHA-1 相同；近似重复要求 64-bit pHash 汉明距离 ≤ {} 且 32×32 灰度归一化 RMSE ≤ {}。全局传递闭包成组，原图不删除。\n'.format(phash_threshold, rmse_threshold)
    report += '\n跨类别重复见 cross_class_duplicates.csv；不修改标签、不删除图像。近似检索不能证明不存在所有语义或几何变形重复。\n'
    (out/'data_report.md').write_text(report,encoding='utf-8')
    return stats
