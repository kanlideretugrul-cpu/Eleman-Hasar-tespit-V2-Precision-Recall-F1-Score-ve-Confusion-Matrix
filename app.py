import hashlib
import io
import json
import threading

import pandas as pd
from evaluation import (METHODS, read_labels, collect_images, open_image, evaluate_one, metrics, excel_report)

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from inference import load_bundle, make_extractors, image_features, predict_features

st.set_page_config(page_title='CE491 | Damage AI V3', page_icon='🏗️', layout='centered')
LABELS = {'O':'O','A':'A','B':'B','C':'C','D':'D','Siva_catlagi':'Sıva çatlağı'}
def display_label(label):
    return LABELS.get(label, label)

@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_bundle()

@st.cache_resource(show_spinner=False)
def get_extractors():
    return make_extractors(get_bundle()), threading.Lock()

st.title('CE491 | Damage AI V3')
st.caption('MRDenseNet · Tekil analiz ve bağımsız toplu performans testi')
st.warning('Araştırma prototipi. Tahminler doğrulanmamıştır; bina güvenliği veya kullanım kararı için kullanılamaz.')
with st.sidebar:
    st.header('V3 · V2 karar yöntemi')
    st.write('Kayıtlı üç KNN korunur. Her sınıfın en yakın üç eğitim örneğinin ortalama uzaklığı ile yeni bir aday puanı hesaplanır. Üç özellik grubuna eşit ağırlık verilir.')
    st.write('Puan bir olasılık değildir. Eğitimle aynı CNN ön işleme henüz doğrulanmadı. Yeni puanlama bağımsız testte değerlendirilmedi.')
    st.write('Çatlak filtresi deneysel, kısmi bir mühendislik kuralıdır; tam yönetmelik uygulaması değildir.')
try:
    bundle = get_bundle()
except Exception as exc:
    st.error(f'Model yüklenemedi: {exc}')
    st.stop()

def clear_analysis():
    st.session_state.pop('analysis', None)


def photo_changed():
    clear_analysis()
    st.session_state['single_input_epoch'] = st.session_state.get('single_input_epoch', 0) + 1


def reset_single():
    photo_changed()
    old = st.session_state.get('single_epoch', 0)
    st.session_state.pop(f'single_file_{old}', None)
    st.session_state['single_epoch'] = old + 1


def single_page():
    st.session_state.setdefault('single_epoch', 0)
    st.button('Yeni fotoğraf / analizi temizle', key='single_reset', on_click=reset_single)
    epoch = st.session_state['single_epoch']
    uploaded = st.file_uploader('1. Eleman fotoğrafı', type=['jpg','jpeg','png','webp'], key=f'single_file_{epoch}', on_change=photo_changed)
    image = None
    photo_bytes = None
    if uploaded is not None:
        try:
            photo_bytes = uploaded.getvalue()
            if len(photo_bytes) > 15 * 1024 * 1024:
                raise ValueError('Fotoğraf 15 MB sınırını aşıyor.')
            with Image.open(io.BytesIO(photo_bytes)) as raw:
                if raw.width * raw.height > 40_000_000:
                    raise ValueError('Fotoğraf çözünürlüğü çok yüksek.')
                image = ImageOps.exif_transpose(raw).convert('RGB')
            st.image(image, caption='Yüklenen fotoğraf', use_container_width=True)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            st.error(f'Fotoğraf açılamadı: {exc}')

    input_epoch = st.session_state.get('single_input_epoch', 0)
    st.subheader('2. Çatlak genişliği (opsiyonel)')
    known = st.checkbox('Deprem kaynaklı eğilme/kesme beton çatlağının genişliği ölçüldü (sıva çatlağı değil)', key=f'single_known_{input_epoch}', on_change=clear_analysis)
    width = None
    if known:
        width = st.number_input('Maksimum beton çatlak genişliği (mm)', min_value=0.0, value=None, step=0.1, format='%.3f', placeholder='Örn. 6.0', key=f'single_width_{input_epoch}', on_change=clear_analysis)
    st.caption('Ölçülmediyse boş bırak. 0 mm hasarsızlık anlamına gelmez ve filtreyi etkinleştirmez. 3 mm üzerindeki doğrulanmış beton çatlağı C/D adaylarını bırakır.')
    with st.expander('İsteğe bağlı mühendis doğrulaması'):
        st.caption('Bu bilgi fotoğraftan otomatik tespit edilmez. Yalnız yerinde değerlendirme veya yetkin mühendis doğrulaması varsa işaretle.')
        d_confirmed = st.checkbox('D sınıfı fiziksel hasar ölçütünün sağlandığı doğrulandı (ör. çekirdek beton ezilmesi / donatı kopması ile ilgili ölçütler)', key=f'single_d_{input_epoch}', on_change=clear_analysis)

    request_key = (hashlib.sha256(photo_bytes).hexdigest(), width, d_confirmed) if image is not None else None
    if st.button('Fotoğrafı analiz et', type='primary', use_container_width=True, disabled=image is None, key='single_analyze'):
        st.session_state.pop('analysis', None)
        try:
            with st.spinner('Görüntü özellikleri ve sınıf uzaklıkları hesaplanıyor…'):
                extractors, lock = get_extractors()
                with lock:
                    result = predict_features(bundle, image_features(image, extractors), width, d_confirmed)
            st.session_state['analysis'] = (request_key, result)
        except Exception as exc:
            st.error(f'Analiz tamamlanamadı: {exc}')

    saved = st.session_state.get('analysis')
    if saved and saved[0] == request_key and request_key is not None:
        result = saved[1]
        st.divider()
        st.subheader('3. Analiz sonucu')
        c1,c2 = st.columns(2)
        c1.metric('Nihai aday sınıf', display_label(result['label']))
        c2.metric('Sadece görüntü adayı', display_label(result['raw_label']))
        if result['rule_override']:
            st.info('Nihai aday, kullanıcının D ölçütü doğrulamasına dayanıyor; otomatik tespit değildir.')
        st.warning('Mühendis doğrulaması gerekli. Görüntü ön işleme ve yeni puanlama henüz bağımsız doğrulanmadı.')
        if result['agreement'] == 1:
            st.warning('Özgün üç KNN arasında çoğunluk yok. Yine de mesafe sıralamasından bir aday gösteriliyor.')
        if result['label'] == 'Siva_catlagi':
            st.info('Sıva çatlağı adayı taşıyıcı elemanda hasar olmadığını kanıtlamaz.')
        if result['reasons']:
            st.write('**Uygulanan filtre:** ' + ' '.join(result['reasons']))
        else:
            st.write('**Uygulanan filtre:** Yok; yalnız görüntü sıralaması.')
        st.write('**İzinli adaylar:** ' + ', '.join(display_label(k) for k in result['allowed']))
        st.write('**Girilen genişlik:** ' + (f'{width:.3f} mm' if width is not None else 'Girilmedi'))
        st.subheader('4. Sınıf benzerlik puanları')
        rows = [{'Sınıf':display_label(k), 'Benzerlik puanı':round(result['scores'][k],4), 'Filtre': 'Aday' if k in result['allowed'] else 'Elendi'} for k in sorted(result['scores'], key=result['scores'].get, reverse=True)]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption('0–1 aralığında göreli uzaklık tabanlı puan. Güven yüzdesi, doğruluk veya sınıf olasılığı değildir. Tam eşitlikte daha ağır sınıf araştırma adayı seçilir.')
        st.subheader('5. Orijinal model kararları')
        st.dataframe([{'Özellik grubu':v['model'],'Yöntem':v['classifier'],'Tahmin':display_label(v['label'])} for v in result['votes']], hide_index=True, use_container_width=True)
        st.caption(f"Özgün oy uyumu: {result['agreement']}/{result['total']}. V2 aday seçimi orijinal oylamadan ayrıdır.")
        report = {'version':'3.0','dosya':uploaded.name,'catlak_genisligi_mm':width,'d_kriteri_kullanici_dogrulamasi':d_confirmed,'on_isleme_dogrulandi':False,'bagimsiz_test_dogrulandi':False,'arastirma_prototipi':True,**result}
        st.download_button('Sonucu JSON olarak indir', json.dumps(report, ensure_ascii=False, indent=2), 'damage_ai_v3_sonuc.json', 'application/json', use_container_width=True, key='single_download')

def batch_page():
    st.header('Model performans testi')
    st.write('Aynı fotoğraflarda V1 oylaması, V2 yalnız görüntü ve V2 çatlak filtresi karşılaştırılır. Eğitim ve model seçimi için kullanılmamış, mümkünse farklı yapı/elemanlara ait fotoğraflar kullan.')
    st.caption('V3, V2 tahmin algoritmasını değiştirmez; performans ölçümü ve arayüz güncellemesidir.')
    template = ('Photo_ID,Actual_Class,Crack_Width_mm,Structural_Crack_Confirmed\n'
                'Foto (1764).jpg,C,6,yes\nFoto (1765).jpg,D,,no\nFoto (1766).jpg,A,0.3,yes\n')
    st.download_button('Örnek etiket tablosu (Excel ile açılan CSV)', '\ufeff'+template, 'test_etiket_sablonu.csv', 'text/csv', key='template')
    st.caption('Photo_ID: tam dosya adı; Actual_Class: O/A/B/C/D/Sıva çatlağı. Crack_Width_mm boş olabilir. Structural_Crack_Confirmed: yes yalnız gerçekten ölçülmüş ve mühendisçe doğrulanmış deprem kaynaklı taşıyıcı beton çatlağı için; yoksa no veya boş. Bu sütun yoksa genişlik filtresi uygulanmaz. Gerçek sınıfa bakarak genişlik veya doğrulama doldurma.')
    mode = st.radio('Fotoğraf yükleme yöntemi', ['Birden çok fotoğraf', 'ZIP dosyası'], horizontal=True, key='batch_mode')
    photos = st.file_uploader('Test fotoğraflarını seç', type=['jpg','jpeg','png','webp'], accept_multiple_files=True, key='batch_photos') if mode=='Birden çok fotoğraf' else []
    archive = st.file_uploader('Fotoğrafların ZIP dosyası', type=['zip'], key='batch_zip') if mode=='ZIP dosyası' else None
    labels_file = st.file_uploader('Gerçek sınıflar tablosu', type=['xlsx','csv'], key='batch_labels')
    independent = st.checkbox('Bu test verilerini eğitimde, model seçiminde veya filtre ayarlamada kullanmadım.', key='independent')
    st.caption('İşlem sınırı: 500 fotoğraf, fotoğraf başına 15 MB, toplam açılmış boyut 300 MB. Çok büyük setlerde küçük bağımsız gruplar kullan.')
    if not labels_file or not (photos or archive):
        st.session_state.pop('batch_result', None)
        return
    # Stable signature of actual uploaded data, not just filenames.
    label_bytes = labels_file.getvalue()
    archive_bytes = archive.getvalue() if archive else None
    signature = hashlib.sha256()
    signature.update(label_bytes); signature.update(labels_file.name.encode()); signature.update(str(independent).encode())
    if archive_bytes is not None: signature.update(archive_bytes)
    for f in photos: signature.update(f.name.encode()); signature.update(f.getvalue())
    sig = signature.hexdigest()
    saved = st.session_state.get('batch_result')
    if saved and saved['signature'] != sig:
        st.session_state.pop('batch_result', None)
    try:
        rows = read_labels(label_bytes, labels_file.name)
        images = collect_images(photos, archive_bytes)
    except Exception as exc:
        st.error(f'Test girdileri okunamadı: {exc}')
        return
    matched = sum(r['key'] in images for r in rows)
    extra = len(set(images)-{r['key'] for r in rows})
    a,b,c = st.columns(3)
    a.metric('Etiketli satır', len(rows)); b.metric('Eşleşen fotoğraf', matched); c.metric('Eksik fotoğraf', len(rows)-matched)
    if extra: st.info(f'{extra} yüklenen fotoğrafın etiketi yok; teste katılmayacak.')
    if matched < len(rows): st.warning('Eksik fotoğraflar sonuç dosyasında hata olarak belirtilir. Accuracy yalnız ortak işlenebilen fotoğraflardan hesaplanır; kapsamı ayrıca raporlanır.')
    if not independent: st.warning('Bu test keşif amaçlı sayılacak; bağımsız nihai doğruluk olarak raporlanmamalı.')
    if st.button('Toplu testi başlat', type='primary', use_container_width=True, disabled=matched==0, key='batch_start'):
        st.session_state.pop('batch_result', None)
        results = []
        bar = st.progress(0, text='Model hazırlanıyor…')
        try:
            extractors, lock = get_extractors()
        except Exception as exc:
            st.error(f'CNN modelleri yüklenemedi: {exc}'); bar.empty(); return
        for i,row in enumerate(rows):
            bar.progress(i/len(rows), text=f'{i+1}/{len(rows)} · {row["photo_id"]}')
            try:
                if row['key'] not in images: raise ValueError('Fotoğraf yüklenmedi.')
                image = open_image(images[row['key']])
                with lock:
                    features = image_features(image, extractors)
                    result = evaluate_one(bundle, features, row)
                results.append(result)
            except Exception as exc:
                results.append({**row,'error':str(exc)[:350]})
        bar.progress(1.0, text='Test tamamlandı.')
        st.session_state['batch_result'] = {'signature':sig,'results':results,'independent':independent,'extra':extra}
    saved = st.session_state.get('batch_result')
    if not saved or saved['signature']!=sig: return
    results = saved['results']
    summary, details, matrices = metrics(results)
    ok = [r for r in results if not r.get('error')]
    failed = len(results)-len(ok)
    notes = [f'Bağımsızlık kullanıcı beyanı: {saved["independent"]}; otomatik doğrulanmadı.',
             f'Etiketli fotoğraf: {len(results)}; işlenen: {len(ok)}; eksik/hatalı: {failed}; etiketsiz yüklenen: {saved["extra"]}.',
             'Accuracy ortak işlenen örneklerden; V1 kararsız sonuçları yanlış sayılır. İşleme hataları üç yöntemden de hariç ve ayrı raporlanır.',
             'Macro F1 ve balanced accuracy yalnız testte gerçek örneği bulunan sınıfların ortalamasıdır. Sıfır support varsa tam altı sınıf performansı değildir.',
             'V2 hibrit filtre yalnız doğrulanmış pozitif beton çatlak genişliğini kullanır. D elle doğrulaması toplu testte kapalıdır.',
             'CNN ön işleme özgün eğitim koduyla henüz doğrulanmadı. Benzerlik puanları olasılık değildir. Araştırma prototipi.']
    st.divider(); st.subheader('Test sonuçları')
    st.write(f'İşlenen: **{len(ok)}/{len(results)}** · Eksik/hatalı: **{failed}** · Pozitif genişlik filtresi uygulanan: **{sum(bool(r.get("width_used")) for r in ok)}**')
    if failed: st.error('Bazı satırlar değerlendirilemedi. Bu sonuç tüm yüklenen setin doğruluğu değildir; hata satırlarını incele.')
    if not summary.empty:
        hybrid = summary.iloc[2]
        a,b,c,d = st.columns(4)
        a.metric('Hibrit Accuracy', f'{hybrid["Accuracy (%)"]:.1f}%')
        b.metric('Doğru', int(hybrid['Doğru'])); c.metric('Yanlış', int(hybrid['Yanlış (kararsız dahil)']))
        d.metric('Macro F1', f'{hybrid["Macro F1"]:.3f}')
        st.bar_chart(summary.set_index('Yöntem')['Accuracy (%)'])
        st.dataframe(summary.round(4), hide_index=True, use_container_width=True)
        present = {r['actual'] for r in ok}
        absent = [display_label(k) for k in LABELS if k not in present]
        if absent: st.warning('Testte gerçek örneği olmayan sınıflar: '+', '.join(absent)+'. Makro ortalamalar yalnız temsil edilen sınıflar üzerinden.')
        if not any(r.get('width_used') for r in ok): st.info('Doğrulanmış pozitif genişlik yok; hibrit ve yalnız fotoğraf sonuçları aynıdır.')
        selected = st.selectbox('Ayrıntılı metrik yöntemi', list(METHODS), format_func=METHODS.get, key='metric_method')
        st.subheader('Confusion Matrix')
        st.caption('Satırlar gerçek sınıf, sütunlar model tahmini. Kararsız sütunu V1 için ayrılmıştır.')
        matrix = matrices[selected].rename(index=LABELS,columns=LABELS)
        st.dataframe(matrix, use_container_width=True)
        st.subheader('Sınıf bazlı Precision / Recall / F1')
        detail = details[selected].copy(); detail['Sınıf'] = detail['Sınıf'].map(display_label)
        st.dataframe(detail.round(4), hide_index=True, use_container_width=True)
        st.caption('D sınıfının daha düşük hasar sınıfına veya sıva çatlağına tahmini ayrı kritik hata olarak sayılır. D recall için gerçek D örneği gerekir.')
    else: st.error('İşlenmiş fotoğraf yok; doğruluk hesaplanamadı.')
    st.subheader('Fotoğraf bazında sonuçlar')
    st.dataframe(pd.DataFrame(results).drop(columns=['key'],errors='ignore'), hide_index=True, use_container_width=True)
    st.download_button('Tüm test sonuçlarını Excel olarak indir', excel_report(results, summary, details, matrices, notes), 'CE491_V3_test_sonuclari.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='batch_download')
    with st.expander('Metriklerin hesaplanışı ve sınırlamalar'):
        for note in notes: st.write(note)

page = st.radio('İşlem seç', ['Tekil fotoğraf analizi','Model performans testi'], horizontal=True, key='page')
if page == 'Tekil fotoğraf analizi':
    single_page()
else:
    batch_page()
st.divider()
st.caption('CE491 Graduation Project · Araştırma prototipi V3')
