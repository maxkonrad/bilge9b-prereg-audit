# Bilge-9B-base Üzerinde Ön Kayıtlı Bir Denetim: 4-bit Nicemleme mi Daha Çok Etki Ediyor, Yoksa 5-Shot Bağlam mı?

{{DRY_RUN_BANNER}}

> **Tekrarlanabilirlik Özeti**
> - **Deney Kimliği:** `{{EXPERIMENT_NAME}}` (Protokol `v{{PROTOCOL_VERSION}}`)
> - **Donanım:** `{{GPU_NAME}}`
> - **Kütüphaneler:** `transformers {{TRANSFORMERS_VERSION}}`, `bitsandbytes {{BITSANDBYTES_VERSION}}`
> - **Veri Kesiti SHA-256:** TR-MMLU `{{TR_MMLU_SHA256}}…` · GSM8K-TR `{{GSM8K_TR_SHA256}}…`

---

## 1. Neden Bu Denetimi Yaptık?

Açık ağırlıklı bir modeli değerlendirirken ya da yerelde çalıştırırken verdiğimiz iki temel mühendislik kararı var:
1. Ağırlıkları **BF16** mı tutacağız, yoksa **8-bit / 4-bit NF4** ile sıkıştırıp VRAM bütçesini üçte bire mi indireceğiz?
2. Temel (**base**) bir modeli **0-shot** mı, yoksa **5-shot** örneklerle mi ölçeceğiz?

TÜBİTAK BİLGEM tarafından sıfırdan Türkçe öncelikli eğitilen **`BILGEM-AI/Bilge-9B-base`** modeli için bu iki etkiyi aynı sorular üzerinde, tek bir **3 × 2 eşleştirilmiş faktöriyel** tasarımla ve deneyden önce dondurulmuş bir ön kayıt protokolüyle (`PREREGISTRATION.md`) ölçtük.

---

## 2. Ön Kayıtlı Hipotez Sonuçları (H1–H4)

Aşağıdaki karar tablosu, tek bir GPU koşusu dahi başlatılmadan önce dondurulmuş eşik değerleri ve 10.000 tekrarlı eşleştirilmiş bootstrap güven aralıklarıyla otomatik üretilmiştir:

{{HYPOTHESES_TABLE}}

---

## 3. Tüm Koşulların Performans ve Verimlilik Özeti

{{CONDITION_TABLE}}

![Nicemleme × Few-Shot Doğruluk Grafiği](figures/fig1_precision_fewshot_accuracy.png)

---

## 4. Eşleştirilmiş Karşılaştırmalar (Paired Bootstrap & McNemar)

Aynı test soruları üzerinde iki koşul arasındaki farklar (Holm-Bonferroni çoklu test düzeltmesiyle):

{{COMPARISONS_TABLE}}

![Eşleştirilmiş Farklar Orman Grafiği](figures/fig2_paired_deltas_forest.png)

---

## 5. VRAM – Doğruluk Sınırı ve Gizli Bozulmalar (H4)

Üst-1 doğruluk tek başına hikayenin tamamını anlatmaz. Aşağıdaki iki grafik, bir yandan VRAM tasarrufu–doğruluk takasını, diğer yandan nicemlemenin kalibrasyon (**ECE**) ile üretim kesilmesi / tekrar döngüsü (**truncation & loop**) oranlarına etkisini gösterir:

![Doğruluk – VRAM Pareto Sınırı](figures/fig3_vram_accuracy_pareto.png)

![Kalibrasyon ve Üretim Bozulmaları](figures/fig4_hidden_degradation.png)

---

## 6. Mühendisler İçin Pratik Çıkarımlar

*(Gerçek Colab Pro koşusu tamamlandıktan sonra bu bölümü yukarıdaki H1–H4 bulgularına göre 3–4 maddelik net özetle son hâline getirin.)*

1. **Base model değerlendirmesi:** 0-shot yerine 5-shot bağlam düzeninin skora etkisi…
2. **8-bit vs 4-bit seçimi:** Bilgi ağırlıklı görevlerde vs. çok adımlı matematiksel üretimde…
3. **Kalibrasyon ve durma davranışı:** Top-1 doğruluk yakın görünse dahi ECE ve tekrar döngüsü açısından…

---

## 7. Ön Kayıttan Sapmalar ve Keşifsel Notlar

- **Protokol sapması:** *(Yoksa "Ön kayıtlı protokolden hiçbir sapma yapılmamıştır." yazın; batch size vb. değişiklik olduysa tarih ve gerekçeyle ekleyin.)*
- **Keşifsel analizler:** *(Konu bazlı TR-MMLU kırılımları veya örnek GSM8K-TR hata incelemeleri bu başlık altında açıkça "Keşifsel" etiketiyle paylaşılır.)*
