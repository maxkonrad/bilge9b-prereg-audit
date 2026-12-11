# Ön Kayıt Protokolü (Preregistration Protocol)

- **Çalışma Başlığı:** *Türkçe Temel Modelde Nicemleme mi, Bağlam Düzeni mi? `BILGEM-AI/Bilge-9B-base` Üzerinde Ön Kayıtlı Bir 3 × 2 Faktöriyel Denetim*
- **Sürüm:** `v1.0` (Veri toplama öncesi dondurulmuş protokol)
- **Tarih:** 2026-12-12
- **Hedef Model:** `BILGEM-AI/Bilge-9B-base` (TÜBİTAK BİLGEM, sıfırdan Türkçe öncelikli ~9B temel model, sohbet şablonu yok)
- **Hedef Altyapı:** Google Colab Pro (NVIDIA A100 40GB birincil; L4 24GB yedek — donanım ve kütüphane sürümleri `run_manifest.json` içine otomatik kaydedilir)

---

## 1. Motivasyon

Açık ağırlıklı dil modellerinde pratik dağıtım ve değerlendirme kararları (4-bit / 8-bit nicemleme, 0-shot vs. few-shot istemleme) çoğu zaman sistematik olarak ayrıştırılmadan raporlanır. Özellikle Türkçe gibi sondan eklemeli (agglutinative) bir dilde sıfırdan eğitilmiş bir **base** modelde (`Bilge-9B-base`):
1. 4-bit/8-bit nicemlemenin bilgi tabanlı çoktan seçmeli görevler (**TR-MMLU**) ile çok adımlı üretken matematik (**GSM8K-TR**) üzerindeki göreli hasarı ne kadardır?
2. Temel bir modelde 0-shot yerine 5-shot bağlam vermenin etkisi, BF16 ile 4-bit NF4 arasındaki farktan daha mı büyüktür?
3. Üst-1 (top-1) doğruluk benzer kalsa bile olasılık kalibrasyonu (**ECE**) veya tekrar/kesilme (truncation) oranları bozulmakta mıdır?

Bu protokol, tüm deney koşullarını, veri kesitlerini, cevap ayrıştırıcısını ve istatistiksel karar kurallarını **GPU üzerinde tek bir değerlendirme dahi çalıştırılmadan önce** sabitlemek için yazılmıştır.

---

## 2. Deney Tasarımı (3 × 2 Eşleştirilmiş Faktöriyel)

Her iki veri setinde de **aynı sorular** tüm koşullarda değerlendirilir (madde-içi / paired design):

### Bağımsız Değişkenler
1. **Hassasiyet (Precision — 3 düzey):**
   - `bf16`: Referans tam `torch.bfloat16` ağırlıklar.
   - `int8`: `bitsandbytes` 8-bit (`load_in_8bit=True`, varsayılan outlier eşiği `6.0`).
   - `nf4`: `bitsandbytes` 4-bit NF4 (`bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.bfloat16`).
2. **İstem Düzeni (Prompting — 2 düzey):**
   - `0-shot`: Görev başlığı + soru (örnek yok).
   - `5-shot`: Test setiyle tamamen ayrık (zero-leakage) 5 sabit Türkçe örnek + hedef soru.

Toplam **6 koşul × 2 benchmark = 12 değerlendirme koşusu**.

---

## 3. Veri Setleri ve Sızıntı Önleme (Zero Leakage)

1. **TR-MMLU (`malhajar/mmlu_tr-v0.2`):**
   - Tüm konu konfigürasyonları alfabetik sırayla yüklenir.
   - `5-shot` örnekleri **yalnızca** `dev` (yoksa `validation`) bölünmesinden her konunun ilk 5 maddesi olarak alınır.
   - Test değerlendirmesi `test` bölünmesinden yapılır. Konu başına en fazla `max_per_subject = 35` madde sabit tohum (`seed = 20261212`) ile deterministik katmanlı örneklem olarak seçilir (57 konu × ≤35 ≈ ~1.850–1.995 soru; istenirse `--full-mmlu` ile tamamı çalıştırılabilir ancak birincil ön kayıt kesiti `experiment.yaml` içinde sabitlenmiştir).
   - **Değerlendirme Yöntemi:** Base modelin cevaptan hemen sonraki pozisyonda `" A"`, `" B"`, `" C"`, `" D"` (ve boşluksuz alternatiflerinin) tek-token log-olasılıkları üzerinden deterministik seçim (ayrıca tam şık metni uzunluk-normalize log-olasılığı ikincil tanı metriği olarak kaydedilir).
2. **GSM8K-TR (`ytu-ce-cosmos/gsm8k_tr`):**
   - Veri setinin tek tablosu (`8,792` satır) sabit tohum (`seed = 20261212`) ile deterministik olarak karıştırılır.
   - İlk **5 madde** yalnızca `5-shot` bağlam örneği olarak ayrılır; sonraki **500 madde** (`N = 500`) sabit test seti olur (sıfır kesişim).
   - **Üretim Ayarları:** Tamamen deterministik greedy decoding (`do_sample=False`, `max_new_tokens=320`, durdurma dizeleri: `["\nSoru:", "\n\nSoru:"]`).
   - **Ayrıştırıcı (Parser):** `src/bilge_audit/parser.py` içinde dondurulmuştur. Önce açık `Cevap:` / `####` kalıbı aranır; bulunamazsa son sayısal ifade (Türkçe binlik nokta `.` ve ondalık virgül `,` kurallarına duyarlı şekilde) çıkarılır. Ham üretim metni ve kullanılan ayrıştırıcı modu (`strict` vs `fallback`) her soru için JSONL dosyasına kaydedilir.

Veri seti yüklemesi tamamlandığında, değerlendirilen tüm soruların kanonik JSON temsili için bir **dataset SHA-256** özeti hesaplanır ve `run_manifest.json` dosyasına yazılır.

---

## 4. Ön Kayıtlı Hipotezler ve Karar Kuralları

Tüm birincil hipotezler, deney çalıştırılmadan önce belirlenen aşağıdaki nicel ölçütlerle değerlendirilir:

### H1 — Bağlam Düzeni vs. 4-bit Nicemleme Büyüklüğü
- **Hipotez:** Temel bir modelde (`Bilge-9B-base`), `5-shot` bağlam eklemenin doğruluk kazanımı (`|Acc(bf16, 5-shot) - Acc(bf16, 0-shot)|`), 4-bit NF4 nicemleme kaybından (`|Acc(bf16, 5-shot) - Acc(nf4, 5-shot)|`) istatistiksel olarak daha büyüktür.
- **Karar Kuralı:** Madde-bazlı eşleştirilmiş bootstrap (10.000 tekrar, `seed = 20261212`) ile hesaplanan farkın %95 güven aralığının alt sınırı `> 0` ise **H1 desteklenir** (TR-MMLU ve GSM8K-TR için ayrı ayrı raporlanır).

### H2 — Görev Türüne Göre Nicemleme Hassasiyeti
- **Hipotez:** 4-bit NF4 nicemlemesinin neden olduğu doğruluk kaybı (`5-shot` rejiminde `Acc(bf16) - Acc(nf4)`), üretken çok adımlı matematik görevinde (**GSM8K-TR**), log-olasılık tabanlı bilgi görevine (**TR-MMLU**) kıyasla daha büyüktür.
- **Karar Kuralı:** İki bağımsız test seti üzerindeki `Δ_GSM8K - Δ_MMLU` farkının 10.000 tekrarlı bootstrap %95 güven aralığı `> 0` ise **H2 desteklenir**.

### H3 — 8-bit Nicemlemenin Pratik Eşdeğerliği (TOST)
- **Hipotez:** `int8` nicemleme, TR-MMLU (`5-shot`) üzerinde `bf16` ile **±1.5 yüzde puan** sınırları içinde pratik olarak eşdeğerdir.
- **Karar Kuralı:** `Acc(int8, 5-shot) - Acc(bf16, 5-shot)` için eşleştirilmiş %95 bootstrap güven aralığı tamamen `[-0.015, +0.015]` aralığının içinde kalıyorsa **H3 (pratik eşdeğerlik) desteklenir**.

### H4 — Gizli Bozulma: Kalibrasyon (ECE) ve Üretim Kesilmesi
- **Hipotez:** `nf4` nicemleme, TR-MMLU üzerinde Beklenen Kalibrasyon Hatasını (10-kutu ECE) artırır ve GSM8K-TR üzerinde maksimum token sınırına çarpma (`truncated`) / döngüsel tekrar (`loop_detected`) oranını yükseltir.
- **Karar Kuralı:** `ECE(nf4) - ECE(bf16)` için %95 bootstrap GA `> 0` veya GSM8K-TR kesilme/döngü oranında McNemar `p < 0.05` ise **H4 desteklenir**.

---

## 5. İstatistiksel Analiz Planı

- **Nokta Tahmini ve Güven Aralıkları:** Her koşul için doğruluk (ve TR-MMLU için makro konu ortalaması, ortalama NLL, Brier skoru, 10-kutu ECE) ile birlikte 10.000 tekrarlı bootstrap %95 güven aralığı raporlanır.
- **Eşleştirilmiş Karşılaştırmalar:** Aynı maddeler üzerindeki tüm temel karşılaştırmalar için:
  - İki yönlü tam (exact) **McNemar testi** (uyumsuz çiftler `n01`, `n10` açıkça raporlanır).
  - Birincil karşılaştırma ailesi üzerinde **Holm-Bonferroni** çoklu test düzeltmesi (`α = 0.05`).
- **Sistem Verimliliği:** Her koşulda pik VRAM (GB), model yükleme süresi (sn), soru başına gecikme (sn) ve üretim hızı (token/sn) ölçülerek **Doğruluk–VRAM–Hız Pareto sınırı** çizilir.

---

## 6. Sapma Politikası (Deviation Policy)

Ön kayıt dondurulduktan sonra:
- Kod, prompt şablonu, ayrıştırıcı veya veri kesiti değiştirilmez.
- Teknik bir zorunluluk (örn. Colab'da OOM nedeniyle batch size düşürme — matematiksel sonucu değiştirmeyen ayarlar hariç) veya veri hatası nedeniyle değişiklik gerekirse, bu durum blog/raporun **"Ön Kayıttan Sapmalar"** bölümünde tarih, gerekçe ve eski/yeni SHA-256 özetleriyle şeffaf biçimde belgelenir.
- Ön kayıtta tanımlanmayan her ilave analiz (örn. belirli bir TR-MMLU alt alanına derin bakış) raporda açıkça **"Keşifsel (Exploratory) Analiz"** etiketiyle ayrılır.
