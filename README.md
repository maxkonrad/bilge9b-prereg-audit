# Bilge-9B-base Ön Kayıtlı (Preregistered) Denetim Çalışması

`BILGEM-AI/Bilge-9B-base` üzerinde **nicemleme (BF16 / INT8 / 4-bit NF4)** ve **few-shot (0-shot / 5-shot)** etkilerini Türkçe bilgi (**TR-MMLU**) ve çok adımlı matematiksel muhakeme (**GSM8K-TR**) görevlerinde ölçen, tekrarlanabilir ve ön kayıtlı deney deposu.

Bu çalışma, *arXiv:2612.05890* makalesindeki ön kayıtlı deney ve baseline denetimi disiplinini (dondurulmuş protokol, SHA-256 bütünlük doğrulaması, ham çıktı loglaması ve eşleştirilmiş istatistiksel analiz) Türkçe açık ağırlıklı temel model ekosistemine uyarlar.

---

## Araştırma Sorusu

> Sıfırdan Türkçe öncelikli eğitilmiş 9B bir **temel (base)** modelde (`Bilge-9B-base`), pratik çıkarım kararları — yani **4-bit/8-bit nicemleme** ile **0-shot / 5-shot bağlam düzeni** — doğruluk, kalibrasyon (ECE) ve VRAM/hız bütçesini görev türüne göre nasıl etkiler?

### 3 × 2 Faktöriyel Deney Matrisi

| Faktör | Düzeyler |
|---|---|
| **Hassasiyet (Precision)** | `bf16` (referans), `int8` (`bitsandbytes` LLM.int8), `nf4` (4-bit NormalFloat + double quant) |
| **İstem Düzeni (Prompting)** | `0-shot`, `5-shot` |
| **Benchmark 1 (Bilgi)** | `TR-MMLU` (`malhajar/mmlu_tr-v0.2`, 57 konu, log-olasılık tabanlı değerlendirme) |
| **Benchmark 2 (Muhakeme)** | `GSM8K-TR` (`ytu-ce-cosmos/gsm8k_tr`, `N=500` sabit test kesiti, greedy üretim) |

Tüm hipotezler, eşik değerleri ve istatistiksel karar kuralları deney çalıştırılmadan önce [`PREREGISTRATION.md`](PREREGISTRATION.md) içinde dondurulmuştur.

---

## Depo Yapısı

```text
bilge9b-prereg-audit/
├── PREREGISTRATION.md               # Ön kayıtlı hipotezler, protokol ve karar kuralları
├── configs/
│   └── experiment.yaml              # Deneyin tek doğruluk kaynağı (model, seed, veri, koşullar)
├── src/bilge_audit/
│   ├── config.py                    # Konfigürasyon yükleyici ve kanonik hash
│   ├── datasets_tr.py               # TR-MMLU ve GSM8K-TR deterministik yükleyicileri
│   ├── prompts.py                   # Base model Türkçe 0-shot / 5-shot şablonları
│   ├── parser.py                    # Türkçe sayı/cevap ayrıştırıcı (GSM8K-TR)
│   ├── evaluator.py                 # BF16/INT8/NF4 değerlendirici + resume-safe JSONL log
│   ├── stats.py                     # Paired bootstrap CI, McNemar, Holm-Bonferroni, TOST, ECE
│   ├── plots.py                     # Yayın kalitesinde grafik üretici
│   ├── freeze.py                    # Kod ve protokol SHA-256 dondurma aracı
│   └── report_gen.py                # Analiz çıktılarından blog/rapor doldurucu
├── scripts/
│   ├── freeze_protocol.py           # Ön kayıt öncesi SHA-256 manifest üretimi
│   ├── run_audit.py                 # Tek veya tüm koşulları çalıştıran CLI (dry-run destekli)
│   └── analyze_results.py           # İstatistik + grafik + blog raporu üretimi
├── notebooks/
│   └── bilge9b_colab_pro_audit.ipynb # Colab Pro (A100/L4) uçtan uca çalıştırma defteri
├── docs/
│   └── blog_report_template.md      # Otomatik doldurulabilen Türkçe teknik blog şablonu
└── tests/
    └── test_pipeline.py             # Birim testleri + uçtan uca dry-run doğrulaması
```

---

## Hızlı Başlangıç

### 1. Yerel Kurulum ve Dry-Run Doğrulaması (GPU Gerekmez)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Birim testlerini ve uçtan uca sentetik dry-run hattını çalıştır
pytest -v

# Protokol ve kod SHA-256 özetini dondur (ön kayıt öncesi)
python scripts/freeze_protocol.py
```

### 2. Ön Kayıt (Preregistration) Adımı

GPU deneyini başlatmadan önce:
1. `python scripts/freeze_protocol.py` komutunu çalıştırıp `manifest/FROZEN_MANIFEST.json` dosyasını oluşturun.
2. Tüm dosyaları GitHub'a gönderin ve bir **tag** (örn. `prereg-v1.0`) açın.
3. (İsteğe bağlı) `PREREGISTRATION.md` ve `manifest/FROZEN_MANIFEST.json` dosyalarını [OSF](https://osf.io/) üzerinde zaman damgalayın.

### 3. Colab Pro Üzerinde Çalıştırma

1. [Hugging Face `BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) sayfasından **TÜBİTAK Bilge Community License Agreement** onayını verin ve okuma yetkili bir `HF_TOKEN` alın.
2. `notebooks/bilge9b_colab_pro_audit.ipynb` defterini Google Colab Pro'da **A100 (40GB)** (veya L4 24GB) GPU ile açın.
3. Defter, Google Drive üzerine otomatik kayıt (`resume-safe`) yaparak tüm 3 × 2 koşulları çalıştırır; bağlantı kopsa bile kaldığı sorudan devam eder.
4. Üretilen `results/` klasörünü yerel repoya kopyalayıp analizi çalıştırın:

```bash
python scripts/analyze_results.py \
  --results-dir results \
  --output-dir analysis
```

Bu komut:
- `analysis/summary_stats.json` (tüm metrikler, paired bootstrap %95 GA, McNemar p-değerleri, TOST eşdeğerlik ve ECE)
- `analysis/figures/*.png` (yayın kalitesinde grafikler)
- `analysis/blog_report.md` (sayıları otomatik doldurulmuş Türkçe blog/teknik rapor taslağı)

dosyalarını tek seferde üretir.

---

## Lisans ve Atıf

- Deney kodu ve rapor şablonu MIT Lisansı altındadır.
- Model ağırlıkları TÜBİTAK BİLGEM tarafından sağlanan `bilge-community-1.0` lisansına tabidir ve bu repoda barındırılmaz.
