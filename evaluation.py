"""Batch evaluation for the unchanged V2 scoring algorithm."""
import io
import math
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from inference import LABELS, predict_features, select_candidate

ABSTAIN = 'Kararsiz'
METHODS = {'v1': 'V1 - özgün oylama', 'raw': 'V2 - yalnız fotoğraf', 'hybrid': 'V2 - genişlik filtresi'}
EXTS = {'.jpg', '.jpeg', '.png', '.webp'}
MAX_IMAGE = 15 * 1024**2
MAX_TOTAL = 300 * 1024**2
MAX_COUNT = 500


def norm(value):
    s = unicodedata.normalize('NFKD', str(value).strip().casefold().replace('ı', 'i'))
    return ''.join(c for c in s if not unicodedata.combining(c))


def photo_key(value):
    return unicodedata.normalize('NFC', PurePosixPath(str(value).strip().replace('\\', '/')).name).casefold()


def grade(value):
    s = re.sub(r'[\s_-]+', '', norm(value))
    aliases = {k.lower(): k for k in LABELS[:5]}
    aliases.update({'0':'O', 'sivacatlagi':'Siva_catlagi', 'siva':'Siva_catlagi'})
    if s not in aliases:
        raise ValueError(f'Geçersiz sınıf: {value!r}')
    return aliases[s]


def read_labels(data, filename):
    if filename.lower().endswith('.xlsx'):
        df = pd.read_excel(io.BytesIO(data), dtype=object, engine='openpyxl')
    else:
        for encoding in ('utf-8-sig', 'cp1254'):
            try:
                df = pd.read_csv(io.BytesIO(data), dtype=object, sep=None, engine='python', encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError('CSV kodlaması okunamadı.')
    aliases = {'photo_id': {'photoid','photo','filename','fotograf','fotografadi','fotoid'},
               'actual_class': {'actualclass','class','hasarsinifi','gerceksinif','sinif'},
               'width': {'crackwidthmm','widthmm','catlakgenisligimm','catlakgenisligi'},
               'confirmed': {'structuralcrackconfirmed','betoncatlagidogrulandi'}}
    canonical = lambda s: re.sub(r'[^a-z0-9]', '', norm(s))
    cols = {}
    for c in df.columns:
        for key, names in aliases.items():
            if canonical(c) in names:
                if key in cols: raise ValueError(f'Tekrarlanan sütun: {key}')
                cols[key] = c
    if not {'photo_id','actual_class'} <= cols.keys():
        raise ValueError('Photo_ID ve Actual_Class sütunları zorunlu.')
    rows, seen = [], set()
    for i, row in df.iterrows():
        if row.isna().all(): continue
        try:
            name = row[cols['photo_id']]
            if pd.isna(name) or not str(name).strip(): raise ValueError('Photo_ID boş.')
            key = photo_key(name)
            if key in seen: raise ValueError(f'Tekrarlanan dosya adı: {name}')
            label = grade(row[cols['actual_class']])
            w = row[cols['width']] if 'width' in cols else None
            w = None if pd.isna(w) or str(w).strip()=='' else float(str(w).replace(',', '.'))
            if w is not None and (not math.isfinite(w) or w < 0): raise ValueError('Geçersiz çatlak genişliği.')
            flag = row[cols['confirmed']] if 'confirmed' in cols else None
            confirmed = False
            if not pd.isna(flag) and str(flag).strip():
                f = norm(flag)
                if f in ('1','1.0','true','yes','evet','e'): confirmed = True
                elif f not in ('0','0.0','false','no','hayir','h'): raise ValueError('Structural_Crack_Confirmed için yes/no veya evet/hayır kullan.')
            rows.append({'photo_id':str(name).strip(),'key':key,'actual':label,'width_mm':w,'confirmed':confirmed})
            seen.add(key)
        except (ValueError, TypeError) as e:
            raise ValueError(f'Etiket tablosu satır {i+2}: {e}') from e
    if not rows or len(rows)>MAX_COUNT: raise ValueError(f'1–{MAX_COUNT} etiket gerekli.')
    return rows


def collect_images(files, archive=None):
    images, total = {}, 0
    def add(name, data):
        nonlocal total
        if PurePosixPath(name).suffix.lower() not in EXTS: return
        key = photo_key(name)
        if key in images: raise ValueError(f'Aynı isimli birden fazla fotoğraf: {name}')
        total += len(data)
        if len(data)>MAX_IMAGE or total>MAX_TOTAL or len(images)>=MAX_COUNT:
            raise ValueError('Fotoğraf başına 15 MB, toplam 300 MB ve 500 fotoğraf sınırı.')
        images[key] = data
    if archive is not None:
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            for info in z.infolist():
                p = PurePosixPath(info.filename)
                if info.is_dir() or '__MACOSX' in p.parts or p.name.startswith('.') or p.suffix.lower() not in EXTS: continue
                if info.file_size > MAX_IMAGE or total+info.file_size > MAX_TOTAL or len(images)>=MAX_COUNT:
                    raise ValueError('ZIP açılmış boyut/fotoğraf sınırını aşıyor.')
                add(info.filename, z.read(info))
    for f in files or []: add(f.name, f.getvalue())
    return images


def open_image(data):
    if len(data)>MAX_IMAGE: raise ValueError('Fotoğraf 15 MB sınırını aşıyor.')
    with Image.open(io.BytesIO(data)) as raw:
        if raw.width*raw.height>40_000_000: raise ValueError('Fotoğraf çözünürlüğü çok yüksek.')
        return ImageOps.exif_transpose(raw).convert('RGB')


def evaluate_one(bundle, features, row):
    width = row['width_mm'] if row['confirmed'] else None
    result = predict_features(bundle, features, width, False)
    votes = Counter(v['label'] for v in result['votes'])
    top, count = votes.most_common(1)[0]
    v1 = top if count > len(result['votes'])/2 else ABSTAIN
    return {**row, 'v1':v1, 'raw':result['raw_label'], 'hybrid':result['label'],
            'width_used':result['width_used'], 'error':''}


def metrics(rows):
    # Same successfully processed cohort for all methods. Abstentions count as incorrect.
    ok = [r for r in rows if not r.get('error')]
    actual = [r['actual'] for r in ok]
    supported = [g for g in LABELS if g in actual]
    summary, details, matrices = [], {}, {}
    if not ok: return pd.DataFrame(), details, matrices
    for method, title in METHODS.items():
        pred = [r[method] for r in ok]
        cm = confusion_matrix(actual, pred, labels=[*LABELS, ABSTAIN])[:len(LABELS), :]
        p,r,f,n = precision_recall_fscore_support(actual,pred,labels=list(LABELS),zero_division=0)
        correct = sum(a==b for a,b in zip(actual,pred))
        abstained = pred.count(ABSTAIN)
        ix = [i for i,g in enumerate(LABELS) if g in supported]
        d_missed = sum(a=='D' and b!='D' for a,b in zip(actual,pred))
        summary.append({'Yöntem':title,'Test edilen':len(ok),'Doğru':correct,'Yanlış (kararsız dahil)':len(ok)-correct,
                        'Kararsız':abstained,'Accuracy (%)':100*correct/len(ok), 'Coverage (%)':100*(len(ok)-abstained)/len(ok),
                        'Macro F1':float(np.mean(f[ix])), 'Balanced Accuracy (%)':100*float(np.mean(r[ix])),
                        'D kaçırılan':d_missed, 'D → O/A/B/Sıva':sum(a=='D' and b in ('O','A','B','Siva_catlagi') for a,b in zip(actual,pred))})
        details[method] = pd.DataFrame({'Sınıf':LABELS,'Precision':p,'Recall':r,'F1':f,'Support':n})
        matrices[method] = pd.DataFrame(cm,index=pd.Index(LABELS,name='Gerçek'),columns=[*LABELS,ABSTAIN])
    return pd.DataFrame(summary), details, matrices


def excel_report(rows, summary, details, matrices, notes):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer,engine='openpyxl') as writer:
        pd.DataFrame(rows).drop(columns=['key'],errors='ignore').to_excel(writer,sheet_name='Fotoğraf sonuçları',index=False)
        summary.to_excel(writer,sheet_name='Karşılaştırma',index=False)
        pd.DataFrame({'Açıklama':notes}).to_excel(writer,sheet_name='Test notları',index=False)
        for method in details:
            details[method].to_excel(writer,sheet_name=f'{method} sınıf metrikleri',index=False)
            matrices[method].to_excel(writer,sheet_name=f'{method} confusion matrix')
        from openpyxl.styles import Font, PatternFill
        for ws in writer.book.worksheets:
            ws.freeze_panes='B2'; ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]: cell.font=Font(bold=True,color='FFFFFF'); cell.fill=PatternFill('solid',fgColor='234A65')
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width=min(75,max(13,max(len(str(c.value or '')) for c in col)+2))
            # Uploaded text must not become an Excel formula.
            for row in ws.iter_rows():
                for cell in row:
                    if cell.data_type=='f': cell.data_type='s'
    return buffer.getvalue()
