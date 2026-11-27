"""Inference for the supplied MRDenseNet joblib bundle (research prototype)."""
import os
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

MODEL_FILE = Path(__file__).resolve().parent / 'mrdensenet_yonetmelik_modeli.joblib'
BACKBONES = {'MobileNetV2': 1280, 'ResNet50': 2048, 'DenseNet201': 1920}
COMBINATIONS = {
    'F1_MobileNetV2': ('MobileNetV2',),
    'F2_ResNet50': ('ResNet50',),
    'F3_DenseNet201': ('DenseNet201',),
    'F4_Mob_Res': ('MobileNetV2', 'ResNet50'),
    'F5_Mob_Dense': ('MobileNetV2', 'DenseNet201'),
    'F6_Res_Dense': ('ResNet50', 'DenseNet201'),
    'F7_Tumu': ('MobileNetV2', 'ResNet50', 'DenseNet201'),
}


def load_bundle(path=MODEL_FILE):
    # Only load the developer's own trusted file: joblib is pickle-based.
    bundle = joblib.load(path)
    required = {'sinif_isimleri', 'id_to_sinif', 'secili_modeller', 'secilen_strateji'}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError('Model dosyası beklenen yapıda değil.')
    strategy = bundle['secilen_strateji']
    if strategy.get('tip') != 'imv' or len(strategy['top_modeller']) != strategy['m']:
        raise ValueError('Beklenmeyen oylama stratejisi.')
    for name, method in strategy['top_modeller']:
        part = bundle['secili_modeller'][name]
        n = sum(BACKBONES[b] for b in COMBINATIONS[name])
        idx = np.asarray(part['secili_idx'])
        if part['scaler'].n_features_in_ != n or idx.ndim != 1 or np.any(idx < 0) or np.any(idx >= n):
            raise ValueError(f'{name}: özellik boyutları uyuşmuyor.')
        if part[method].n_features_in_ != len(idx):
            raise ValueError(f'{name}: sınıflandırıcı boyutu uyuşmuyor.')
    return bundle


def make_extractors(bundle):
    # TensorFlow is imported only for image inference, not model inspection/tests.
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
    import tensorflow as tf
    from tensorflow.keras.applications import mobilenet_v2, resnet50, densenet
    factories = {
        'MobileNetV2': (mobilenet_v2.MobileNetV2, mobilenet_v2.preprocess_input),
        'ResNet50': (resnet50.ResNet50, resnet50.preprocess_input),
        'DenseNet201': (densenet.DenseNet201, densenet.preprocess_input),
    }
    needed = {b for name, _ in bundle['secilen_strateji']['top_modeller'] for b in COMBINATIONS[name]}
    # 224px and Keras ImageNet weights are explicit assumptions: not serialized in joblib.
    return {name: (factory(weights='imagenet', include_top=False,
                           input_shape=(224, 224, 3), pooling='avg'), preprocess)
            for name, (factory, preprocess) in factories.items() if name in needed}


def image_features(image, extractors):
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(image).convert('RGB')
    # Keras load_img defaults to nearest; original resize setting is not known.
    batch = np.asarray(image.resize((224, 224), Image.Resampling.NEAREST), dtype=np.float32)[None, ...]
    features = {}
    for name, (network, preprocess) in extractors.items():
        x = preprocess(batch.copy())
        vec = np.asarray(network(x, training=False)).reshape(1, -1)
        if vec.shape != (1, BACKBONES[name]) or not np.isfinite(vec).all():
            raise ValueError(f'{name}: geçersiz özellik vektörü {vec.shape}.')
        features[name] = vec
    return features


LABELS = ('O', 'A', 'B', 'C', 'D', 'Siva_catlagi')


def select_candidate(scores, width=None, d_confirmed=False):
    """Experimental minimum-grade constraint, not a complete regulation engine."""
    if width is not None and (not np.isfinite(width) or width < 0):
        raise ValueError('Çatlak genişliği negatif veya geçersiz olamaz.')
    allowed = list(LABELS)
    reasons = []
    if width is not None and width > 0:
        if width > 3:
            allowed = ['C', 'D']
            reasons.append('Doğrulanmış deprem kaynaklı beton çatlağı > 3 mm: yalnız C/D adayları.')
        elif width > 0.5:
            allowed = ['B', 'C', 'D']
            reasons.append('Doğrulanmış beton çatlağı > 0,5 mm: en az B adayı.')
        else:
            allowed = ['A', 'B', 'C', 'D']
            reasons.append('Pozitif, doğrulanmış beton çatlağı: O ve sıva sınıfı hariç.')
    if d_confirmed:
        allowed = ['D']
        reasons.append('D ölçütünün sağlandığı kullanıcı tarafından doğrulandı; görüntü tahmini değildir.')
    # In an exact score tie, show the higher grade as a conservative candidate,
    # not a verified engineering classification. Plaster is not an ordinal grade.
    priority = {'Siva_catlagi': -1, 'O': 0, 'A': 1, 'B': 2, 'C': 3, 'D': 4}
    ranking = sorted(allowed, key=lambda k: (scores[k], priority[k]), reverse=True)
    raw = sorted(LABELS, key=lambda k: (scores[k], priority[k]), reverse=True)
    margin = (scores[ranking[0]] - scores[ranking[1]]) if len(ranking) > 1 else None
    return {'label': ranking[0], 'raw_label': raw[0], 'allowed': allowed,
            'reasons': reasons, 'ranking': ranking, 'margin': margin,
            'rule_override': d_confirmed, 'width_used': width is not None and width > 0}


def predict_features(bundle, features, width=None, d_confirmed=False):
    """Keep original votes; experimental class-distance ranking over selected KNNs.
    Scores are relative similarity indices, NOT probabilities or validated confidence.
    """
    votes, group_scores, distances_table = [], [], []
    for name, method in bundle['secilen_strateji']['top_modeller']:
        part = bundle['secili_modeller'][name]
        x = np.concatenate([np.asarray(features[b]).reshape(1, -1) for b in COMBINATIONS[name]], axis=1)
        x = part['scaler'].transform(x)[:, part['secili_idx']]
        model = part[method]
        label = int(model.predict(x)[0])
        votes.append({'model': name, 'classifier': method.upper(), 'label': bundle['id_to_sinif'][label]})
        knn = part['knn']
        # _y stores encoded labels; map through classes_ (not raw integer assumptions).
        y = np.asarray(knn.classes_)[np.asarray(knn._y).reshape(-1)]
        # Reuse the fitted Manhattan KNN, requesting all training neighbors.
        d, ix = knn.kneighbors(x, n_neighbors=len(y), return_distance=True)
        neighbor_labels = y[ix[0]]
        per_class = {}
        for label_id in knn.classes_:
            ds = d[0][neighbor_labels == label_id]
            if len(ds) == 0:
                raise ValueError('Eğitimde sınıf örneği yok.')
            # Same number of neighbors per class to reduce raw vote-count imbalance.
            per_class[bundle['id_to_sinif'][int(label_id)]] = float(np.mean(ds[:min(3, len(ds))]))
        # Normalize within each feature group; smaller distance is better.
        scale = max(float(np.median(list(per_class.values()))), 1e-12)
        similarity = {k: 1.0 / (1.0 + v / scale) for k, v in per_class.items()}
        group_scores.append(similarity)
        distances_table.append({'model': name, 'distances': per_class})
    scores = {k: float(np.mean([g[k] for g in group_scores])) for k in LABELS}
    result = select_candidate(scores, width, d_confirmed)
    counts = Counter(v['label'] for v in votes)
    result.update({'votes': votes, 'counts': dict(counts), 'total': len(votes),
                   'agreement': max(counts.values()), 'scores': scores,
                   'distances': distances_table})
    return result
