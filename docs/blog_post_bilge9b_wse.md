# Bilge-9B-base Üzerinde Weight-Space Editing Denetimi: %0'dan %66.2'ye Tek Bir Bayrak, Validation Serabı ve 5 Kollu Held-Out Gerçeklik Kontrolü

> **Özet (TL;DR):** TÜBİTAK BİLGEM'in sıfırdan Türkçe eğittiği `BILGEM-AI/Bilge-9B-base` (9.03B parametre, `Qwen3ForCausalLM`) üzerinde MIT CSAIL tarzı **eğitimsiz Weight-Space Editing** (cerrahi `mlp.down_proj` sütun projeksiyonu) ile **Masked Sparse Gradient Descent** ve **BF16 LoRA**'yı aynı held-out test setlerinde (**GSM8K-TR `N=500`** + **TR-MMLU `N=1,995`**) karşılaştırdık.
>
> **3 ana bulgu:**
> 1. **Inference Config Tuzağı (`+66.20 yp`):** Modelin varsayılan `generation_config.json` dosyasındaki `repetition_penalty=1.1`, `do_sample=False` ile miras alınıp 5-shot Türkçe GSM8K doğruluğunu **%0.00'a (0/120)** çökertti. Tek bir `repetition_penalty=1.0` parametresi ağırlıklara hiç dokunmadan doğruluğu **%66.20**'ye çıkardı.
> 2. **Validation Serabı vs. Held-Out Gerçeği:** Ayrık doğrulama setinde (`N=80`) 18 cerrahi ayarın 16'sı baseline'ı geçip **`+6.25 yp`** (`65.00% → 71.25%`) sıçramış görünse de, dondurulmuş **`N=500` held-out** setinde bu kazanım tamamen kayboldu (**`-1.00 yp`**, McNemar `p = 0.5682`).
> 3. **Eğitimsiz WSE vs. Aynı Sütunlarda Sparse GD vs. LoRA:** Aynı `1,048,576` ağırlıkta (%0.0116) ne eğitimsiz cerrahi (`%65.20`) ne de Masked Sparse GD (`%65.60`) baseline'ı (`%66.20`) istatistiksel olarak geçebildi; 47.2M parametreli BF16 LoRA (`%66.80`, `+0.60 yp`, `p = 0.8221`) üst-1 doğrulukta benzer kalsa da **üretim kesilmesini %70** (`%4.0 → %1.2`), **tekrar döngüsünü %59** (`%3.4 → %1.4`) azalttı ve **TR-MMLU'da sıfır unutma** (`%55.99 → %56.39`) gösterdi.

---

## 1. Motivasyon: MIT CSAIL'in 131.072 Ağırlığı ve Cochran'ın Denetimi

Kasım 2026'da MIT CSAIL, `Qwen3.5-0.8B` modelinde gradient descent olmadan sadece 131.072 ağırlığa (%0.016) cerrahi müdahale ederek (**Weight-Space Programming**) MATH-500 doğruluğunu %7.9'dan %48.1'e çıkardığını duyurdu. Kısa süre sonra Theodore O. Cochran ([arXiv:2612.05890](https://arxiv.org/abs/2612.05890)), ön kayıtlı bir baseline denetimiyle bu kazanımın **%82'sinin** ağırlıklara hiç dokunmadan yalnızca inference ayarıyla (`thinking off`) yakalandığını gösterdi.

Biz aynı bilimsel soruyu **sıfırdan Türkçe öncelikli eğitilmiş 9B bir temel modelde** ([`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base)) sorduk:
- Ağırlıkların yalnızca **%0.0116'sına** (`1,048,576 / 9,031,693,312`) eğitim yapmadan cerrahi müdahale etmek Türkçe matematik muhakemesini (`GSM8K-TR`) iyileştirir mi?
- Aynı katman ve aynı sütunlarda **gradient descent** (Masked Sparse GD) ve standart **BF16 LoRA** (`r=16`) ile kıyaslandığında ne olur?
- Genel Türkçe bilgi (**TR-MMLU**, 57 konu, `N=1,995`) üzerinde yan etki / unutma (*catastrophic forgetting*) oluşur mu?

---

## 2. Bulgu #1 — `Bilge-9B-base`'de Gizli Inference Tuzağı: `0.0% → 66.2%`

Deneyin ilk teşhis koşusunda (`N=120` ayrık GSM8K-TR, 5-shot, `do_sample=False`), `Bilge-9B-base` şaşırtıcı biçimde **0 / 120 (%0.00)** aldı. Ham çıktıları açtığımızda modelin Türkçe imlasının bile dağıldığını gördük:

```text
[Varsayılan generation_config.json — repetition_penalty=1.1]
"Puppye kibleyi öneren hayvan sayısını bulmak istiyoruz (X). Yumu dog kibleını
önerenlerin oranı (%Y)... yumyepets / tümvetler ... yümü petleri seven vetterların..."
```

Kök sebep modelin ağırlıklarında değil, Hugging Face deposundaki `generation_config.json` dosyasındaydı:

```json
{
  "do_sample": true,
  "repetition_penalty": 1.1,
  "temperature": 0.6,
  "top_p": 0.9
}
```

`transformers` kütüphanesinde `do_sample=False` geçilse dahi **`repetition_penalty=1.1` sessizce miras alınıyor**. 5-shot bağlamda `"Soru:"`, `"Cevap:"`, problemdeki sayılar ve özel isimler (`"Yummy Dog Kibble"`, `"veteriner"`) zaten geçtiği için `1.1` cezası modelin hem sorudaki kelimeleri tekrar etmesini hem de `"Cevap:"` yazmasını engelliyordu.

Tek bir satırla **`repetition_penalty=1.0`** verdiğimiz anda aynı soru pırıl pırıl çözüldü:

```text
[repetition_penalty=1.0 — Ağırlıklara 0 dokunuş]
Boris'in dağının yüksekliği: 10.000 - 2.500 = 7.500 fit
Hugo'nun tırmandığı toplam mesafe: 3 * 10.000 = 30.000 fit
Boris'in aynı mesafeyi tırmanması için gereken tırmanış sayısı: 30.000 / 7.500 = 4
Cevap: 4
```

![Inference Config Tuzağı vs. Ağırlık Müdahaleleri](https://raw.githubusercontent.com/maxkonrad/bilge9b-prereg-audit/main/docs/figures/fig1_inference_trap_vs_weight_edits.png)

> **Pratik Ders:** `BILGEM-AI/Bilge-9B-base` ile greedy değerlendirme veya 5-shot çıkarım yapan herkes `model.generate(..., repetition_penalty=1.0)` geçmelidir; aksi hâlde modelin gerçek kapasitesinin tamamı sessizce gizleniyor.

---

## 3. Deney Tasarımı: Sıfır Veri Sızıntısı ve 5 Kollu Kontrol

`ytu-ce-cosmos/gsm8k_tr` veri setindeki 8.792 soru sabit tohum (`seed = 20261212`) ile karıştırılıp **tamamen ayrık (sıfır kesişimli)** 5 dilime bölündü:

| Dilim | Boyut | Kullanım Amacı |
|---|---:|---|
| `dev_5shot` `[0:5]` | 5 | Sabit 5-shot Türkçe bağlam örnekleri |
| `test` `[5:505]` | 500 | Dondurulmuş held-out GSM8K-TR değerlendirmesi |
| `diag` `[505:625]` | 120 | WSE aktivasyon teşhisi (`PASS` vs `FAIL` yön çıkarma) |
| `val` `[625:705]` | 80 | WSE `(katman, k, alpha)` taraması ve kilit seçimi |
| `gd_train` `[705:1105]` | 400 | Masked Sparse GD ve BF16 LoRA SFT eğitimi (2 epoch) |

### Cerrahi Weight-Space Editing Nasıl Çalıştı?
1. **Katman Ayrışımı (`diag`, `N=120`):** Modelin doğru çözdüğü (`77/120`) ve yanlış çözdüğü (`43/120`) üretimlerde 36 transformer katmanının tamamında `mlp.down_proj` aktivasyonları toplandı. Fisher ayrışım skoru en yüksek 4 katman keskin biçimde geç-orta katmanlarda kümelendi: **Katman `[30, 27, 28, 29]`**.

![Bilge-9B-base Katman Bazlı Hata Ayrışımı](https://raw.githubusercontent.com/maxkonrad/bilge9b-prereg-audit/main/docs/figures/wse_fig1_layer_separability.png)

2. **Sütun Lokalizasyonu & Rank-1 Cerrahi:** Her katmanda başarısızlık yönüne ($\hat{v}_l = \mathrm{unit}(\mu_{\mathrm{fail},l} - \mu_{\mathrm{pass},l})$) en fazla pozitif katkı yapan `top-k` `mlp.down_proj` sütunu seçildi ve optimizer/backprop olmadan doğrudan projeksiyon çıkarıldı:

$$W_{l, [:, S_l]} \leftarrow W_{l, [:, S_l]} - \alpha \, \hat{v}_l (\hat{v}_l^\top W_{l, [:, S_l]})$$
3. **5 Kontrollü Kol (A100 40GB, BF16):**
   - `unedited`: Dokunulmamış `Bilge-9B-base`
   - `wse_edited`: Kilitlenen cerrahi yama (`layers=[30, 27, 28, 29], k=64, alpha=1.5` → `1,048,576` ağırlık = `%0.01161`, L2 norm `3.865`, SHA-256 `68fa5e58a77a29bc…`)
   - `wse_random_control`: Aynı 4 katmanda aynı sayıda **rastgele** 64 sütuna aynı projeksiyon
   - `sparse_gd`: WSE'nin seçtiği **birebir aynı 4 katman × 64 sütun** üzerinde `SparseColumnDeltaLinear` ile maskeli AdamW (`50` adım, `128 sn`, `18.78 GB` pik VRAM, loss `0.7433 → 0.6834`)
   - `lora_sft`: Standart `peft` BF16 LoRA (`r=16, alpha=32`, `47,185,920` ağırlık = `%0.5224`, `50` adım, `243 sn`, `19.47 GB` pik VRAM, loss `0.6096 → 0.4960`)

---

## 4. Bulgu #2 — Validation Serabı (`+6.25 yp`) vs. Held-Out Gerçeği (`-1.00 yp`)

Ayrık doğrulama setinde (`N=80`, baseline `%65.00`) 18 farklı `(katman sayısı, k, alpha)` kombinasyonunu taradığımızda sonuçlar ilk bakışta olağanüstü görünüyordu:
- **18 ayarın 16'sı** baseline'ı geçti, hiçbiri baseline'ın altına düşmedi.
- Kazanan ayar (`layers=[30, 27, 28, 29], k=64, alpha=1.5`) doğruluğu **`%65.00 → %71.25 (+6.25 yp)`** taşıdı!

**Ancak** aynı kilitlenmiş yamayı dokunulmamış **`N=500` held-out** test setinde çalıştırdığımızda bu `+6.25 yp` sıçrama tamamen eridi (**`-1.00 yp`**, %95 GA `[-3.60, +1.80]`, McNemar `p = 0.5682`):

![Validation Serabı vs. Held-Out Gerçeklik Kontrolü](https://raw.githubusercontent.com/maxkonrad/bilge9b-prereg-audit/main/docs/figures/fig2_val_mirage_vs_heldout.png)

Bu tablo, ağırlık düzenleme araştırmalarında neden **küçük bir validation seti üzerinde tarama yapıp oradaki en iyi skoru raporlamanın tehlikeli olduğunu** somut olarak gösteriyor: `N=80`'de yalnızca 5 ekstra soruyu doğru bilmek `+6.25 yp` olarak görünür ve çoklu tarama (*selection bias*) bunu kolayca gerçek bir mekanik kazanım gibi gösterebilir.

---

## 5. Bulgu #3 — 5 Kollu Held-Out Sonuçları ve Gizli Farklar

| Kol | Değişen / Eğitilen Ağırlık | GSM8K-TR (`N=500`) | Strict Parse / Kesilme / Döngü | TR-MMLU (`N=1,995`) |
|---|---:|---|---|---|
| **Dokunulmamış (`unedited`)** | `0` (%0) | **66.20%** `[62.00%, 70.40%]` | `96.0%` / `4.0%` / `3.4%` | **55.99%** `[53.83%, 58.15%]` |
| **Rastgele Sütun (`wse_random_control`)** | `1,048,576` (%0.0116) | **66.40%** `[62.20%, 70.60%]` | `95.2%` / `4.8%` / `3.8%` | **55.79%** `[53.63%, 57.99%]` |
| **Weight-Space Edit — 0 GD (`wse_edited`)** | `1,048,576` (%0.0116) | **65.20%** `[61.00%, 69.20%]` | `96.0%` / `4.0%` / `2.8%` | **55.04%** `[52.88%, 57.19%]` |
| **Aynı Sütunlar Sparse GD (`sparse_gd`)** | `1,048,576` (%0.0116) | **65.60%** `[61.40%, 69.80%]` | `96.0%` / `4.0%` / `3.2%` | **55.54%** `[53.38%, 57.69%]` |
| **Standart BF16 LoRA (`lora_sft`)** | `47,185,920` (%0.5224) | **66.80%** `[62.60%, 70.80%]` | **`98.8%`** / **`1.2%`** / **`1.4%`** | **56.39%** `[54.24%, 58.60%]` |

![5 Kollu Held-Out Karşılaştırma](https://raw.githubusercontent.com/maxkonrad/bilge9b-prereg-audit/main/docs/figures/fig3_five_arm_heldout_and_forgetting.png)

### Eşleştirilmiş İstatistiksel Testler (10.000 Bootstrap + Tam McNemar)
- **GSM8K-TR (`WSE − Unedited`):** `-1.00 yp` `[-3.60, +1.80]`, `n10=22 / n01=27`, `p = 0.5682`
- **GSM8K-TR (`WSE − Random Control`):** `-1.20 yp` `[-4.00, +1.60]`, `n10=22 / n01=28`, `p = 0.4799`
- **GSM8K-TR (`Sparse GD − WSE`, birebir aynı 1.05M ağırlık):** `+0.40 yp` `[-2.60, +3.40]`, `n10=30 / n01=28`, `p = 0.8957`
- **GSM8K-TR (`LoRA − Unedited`):** `+0.60 yp` `[-3.00, +4.00]`, `n10=41 / n01=38`, `p = 0.8221`
- **TR-MMLU Unutma Kontrolü:** Tüm kollarda fark `< 1.0 yp` ve istatistiksel olarak anlamsız (`p = 0.1856` WSE, `p = 0.5522` Sparse GD, `p = 0.6324` LoRA).

### Neden `Qwen3.5-0.8B`'deki `+40 yp` Burada Olmadı? (Mekanistik Yorum)
1. **Tek-modlu mekanik engel vs. çok-modlu muhakeme hataları:** `Qwen3.5-0.8B`'de hataların **%93'ü** tek bir tekrar döngüsü (*thinking loop*) patolojisiydi; tek bir doğrusal MLP yönünü kesmek bu kilidi açabildi. `Bilge-9B-base`'de ise `repetition_penalty=1.0` düzeltildiğinde döngü/kesilme oranı zaten çok düşüktü (`%3.4` döngü, `%4.0` kesilme). Kalan `%33.8` hata tek bir yönde değil, çeşitli aritmetik ve mantık adımlarına dağılmış durumda.
2. **Soru bazlı denge (`n10 ≈ n01`):** Her müdahale onlarca soruyu tersine çevirdi (WSE `22` düzeltti / `27` bozdu; Sparse GD `28` / `31`; LoRA `41` / `38`). Bu, `Bilge-9B-base`'in `%66.2` bandında zaten kendi 5-shot Türkçe matematik tavanına yakın çalıştığını gösteriyor.
3. **LoRA'nın gerçek ama sessiz kazancı — Format ve Durma Disiplini:** LoRA üst-1 doğrulukta sadece `+0.60 yp` eklese de **üretim kesilmesini %70** (`%4.0 → %1.2`), **tekrar döngüsünü %59** (`%3.4 → %1.4`) düşürdü ve katı `Cevap:` biçimine uyumu **`%98.8`**'e çıkardı.

---

## 6. Tekrarlanabilirlik

Tüm kod, dondurulmuş ön kayıt protokolü ([PREREGISTRATION.md](https://github.com/maxkonrad/bilge9b-prereg-audit/blob/main/PREREGISTRATION.md)), analiz JSON'ları ([wse_summary_stats.json](https://github.com/maxkonrad/bilge9b-prereg-audit/blob/main/docs/data/wse_summary_stats.json)) ve Colab Pro A100 defteri ([bilge9b_wse_colab.ipynb](https://github.com/maxkonrad/bilge9b-prereg-audit/blob/main/notebooks/bilge9b_wse_colab.ipynb)) [maxkonrad/bilge9b-prereg-audit](https://github.com/maxkonrad/bilge9b-prereg-audit) GitHub deposunda açıktır. Deneyin tamamı tek bir NVIDIA A100 (40 GB) GPU üzerinde ~1.5 saatte sıfırdan yeniden üretilebilir.
