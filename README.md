# Bilge-9B-base: Weight-Space Editing vs. Sparse GD vs. LoRA — Ön Kayıtlı Denetim

TÜBİTAK BİLGEM'in sıfırdan Türkçe eğittiği **`BILGEM-AI/Bilge-9B-base`** (`9.03B` parametre, `Qwen3ForCausalLM`) üzerinde **eğitimsiz cerrahi ağırlık müdahalesi (Weight-Space Editing)**, **aynı sütunlarda Masked Sparse Gradient Descent** ve **Standart BF16 LoRA (`r=16`)** yöntemlerini sıfır veri sızıntılı 5 kollu bir deneyle kıyaslayan açık araştırma deposu.

> 📖 **Tam Teknik Blog / Rapor:** [`docs/blog_post_bilge9b_wse.md`](docs/blog_post_bilge9b_wse.md)  
> 📊 **Ham İstatistikler (JSON):** [`docs/data/wse_summary_stats.json`](docs/data/wse_summary_stats.json)  
> 📓 **Colab Pro (A100) Defteri:** [`notebooks/bilge9b_wse_colab.ipynb`](notebooks/bilge9b_wse_colab.ipynb)

---

## Temel Bulgular (NVIDIA A100 40GB, BF16)

1. **Gizli Inference Config Tuzağı (`0.0% → 66.20%`):** `BILGEM-AI/Bilge-9B-base`'in varsayılan `generation_config.json` dosyasındaki `repetition_penalty=1.1` ayarı, `do_sample=False` geçilse bile miras alınıp 5-shot Türkçe GSM8K doğruluğunu **%0.00'a (0/120)** çökertti. Tek bir `repetition_penalty=1.0` bayrağı ağırlıklara hiç dokunmadan **+66.20 yüzde puan** kazandırdı.
2. **Validation Serabı vs. Held-Out Gerçeği:** Ayrık doğrulama setinde (`N=80`) 18 cerrahi ayarın 16'sı baseline'ı geçerek **`+6.25 yp`** (`65.00% → 71.25%`) sıçrasa da, kilitlenen yama (`layers=[30, 27, 28, 29], k=64, alpha=1.5`, `%0.0116` ağırlık) dokunulmamış **`N=500` held-out** setinde **`-1.00 yp`** (`p = 0.5682`) verdi.
3. **5 Kollu Held-Out Kıyaslama:** Üst-1 doğrulukta hiçbir ağırlık müdahalesi baseline'ı istatistiksel olarak geçemedi (tüm McNemar `p > 0.18`) ve hiçbiri TR-MMLU'da (`N=1,995`, 57 konu) anlamlı unutma yapmadı; ancak **LoRA (`r=16`)** üretim kesilmesini **%70** (`%4.0 → %1.2`), tekrar döngüsünü **%59** (`%3.4 → %1.4`) azaltarak katı `Cevap:` uyumunu **`%98.8`**'e çıkardı.

![Inference Config Tuzağı vs. Ağırlık Müdahaleleri](docs/figures/fig1_inference_trap_vs_weight_edits.png)

### Held-Out Performans Tablosu (`GSM8K-TR N=500` & `TR-MMLU N=1,995`)

| Kol | Değişen / Eğitilen Ağırlık | GSM8K-TR Doğruluk (%95 GA) | Strict / Kesilme / Döngü | TR-MMLU Doğruluk (%95 GA) |
|---|---:|---|---|---|
| **Varsayılan Config (`rep_penalty=1.1`)** | `0` (%0) | `0.00%` *(0/120 diag)* | — | — |
| **Dokunulmamış (`unedited`, `rep_penalty=1.0`)** | `0` (%0) | **66.20%** `[62.00%, 70.40%]` | `96.0%` / `4.0%` / `3.4%` | **55.99%** `[53.83%, 58.15%]` |
| **Rastgele Sütun Kontrolü (`wse_random_control`)** | `1,048,576` (%0.0116) | **66.40%** `[62.20%, 70.60%]` | `95.2%` / `4.8%` / `3.8%` | **55.79%** `[53.63%, 57.99%]` |
| **Weight-Space Edit — 0 GD (`wse_edited`)** | `1,048,576` (%0.0116) | **65.20%** `[61.00%, 69.20%]` | `96.0%` / `4.0%` / `2.8%` | **55.04%** `[52.88%, 57.19%]` |
| **Aynı Sütunlar Sparse GD (`sparse_gd`)** | `1,048,576` (%0.0116) | **65.60%** `[61.40%, 69.80%]` | `96.0%` / `4.0%` / `3.2%` | **55.54%** `[53.38%, 57.69%]` |
| **Standart BF16 LoRA (`lora_sft`, `r=16`)** | `47,185,920` (%0.5224) | **66.80%** `[62.60%, 70.80%]` | **`98.8%`** / **`1.2%`** / **`1.4%`** | **56.39%** `[54.24%, 58.60%]` |

![Validation Serabı vs. Held-Out Gerçeklik Kontrolü](docs/figures/fig2_val_mirage_vs_heldout.png)

![Katman Bazlı Hata Ayrışımı](docs/figures/wse_fig1_layer_separability.png)

---

## Depo Yapısı

```text
bilge9b-prereg-audit/
├── PREREGISTRATION.md                   # Ön kayıt protokolü ve istatistiksel karar kuralları
├── configs/experiment.yaml              # Model, seed, benchmark ve istatistik ayarları
├── manifest/FROZEN_MANIFEST.json        # Kod ve protokol SHA-256 doğrulama özeti
├── docs/
│   ├── blog_post_bilge9b_wse.md         # Yayınlanmaya hazır tam Türkçe teknik blog yazısı
│   ├── data/wse_summary_stats.json      # A100 koşusunun tam istatistik JSON çıktısı
│   └── figures/                         # Yayın kalitesinde 4 PNG grafik
├── src/bilge_audit/
│   ├── weight_editor.py                 # Aktivasyon teşhisi + geri alınabilir MLP sütun cerrahisi
│   ├── gd_baselines.py                  # SparseColumnDeltaLinear (Masked Sparse GD) + BF16 LoRA
│   ├── wse_analysis.py                  # 5 kollu paired bootstrap, McNemar ve grafikler
│   ├── evaluator.py                     # Resume-safe BF16/INT8/NF4 değerlendirici (TR-MMLU & GSM8K-TR)
│   ├── datasets_tr.py / prompts.py / parser.py / stats.py / freeze.py
├── scripts/
│   ├── run_wse.py                       # Weight-Space Editing (Unedited + WSE + Random Control)
│   ├── run_gd_baselines.py              # Masked Sparse GD ve BF16 LoRA kolları
│   ├── analyze_wse.py                   # 5 kollu analiz ve rapor üretimi
│   ├── run_audit.py / analyze_results.py / freeze_protocol.py
├── notebooks/
│   ├── bilge9b_wse_colab.ipynb          # 5 kollu WSE + Sparse GD + LoRA Colab Pro defteri
│   └── bilge9b_colab_pro_audit.ipynb    # 3x2 Quantization × Few-shot Colab Pro defteri
└── tests/test_pipeline.py               # Gerçek PyTorch cerrahi + izolasyon + dry-run testleri
```

---

## Yeniden Üretme

### Yerel Dry-Run ve Testler (GPU Gerekmez)
```bash
pip install -e ".[dev]"
pytest -v
python scripts/freeze_protocol.py --verify
```

### Colab Pro (A100 40GB) Üzerinde Tam 5 Kollu Deney
1. Hugging Face'te [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) lisansını kabul edip Colab Secrets içine `HF_TOKEN` ekleyin.
2. [`notebooks/bilge9b_wse_colab.ipynb`](notebooks/bilge9b_wse_colab.ipynb) defterini A100 GPU ile çalıştırın (~1.5 saat, tüm aşamalar Google Drive üzerine resume-safe kaydedilir).

---

## Lisans

- Kod, analiz betikleri ve rapor: MIT Lisansı.
- Model ağırlıkları TÜBİTAK BİLGEM'in `bilge-community-1.0` lisansına tabidir ve bu repoda barındırılmaz.
