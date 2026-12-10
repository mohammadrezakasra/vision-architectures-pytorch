<div align="center">

# 🧠 Vision Architectures in PyTorch
### Modular CNN Implementations, Controlled Empirical Benchmarks & Hardware-Aware Profiling

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-F59E0B?style=for-the-badge&logo=python&logoColor=white&labelColor=2563EB" alt="Python"></a>
  &nbsp;&nbsp;
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x-F97316?style=for-the-badge&logo=pytorch&logoColor=white&labelColor=DC2626" alt="PyTorch"></a>
  &nbsp;&nbsp;
  <a href="https://jupyter.org/"><img src="https://img.shields.io/badge/Notebooks-Jupyter-EC4899?style=for-the-badge&logo=jupyter&logoColor=white&labelColor=7C3AED" alt="Jupyter"></a>
</p>

<p>
  <a href="https://github.com/mohammadrezakasra/vision-architectures-pytorch/commits/main"><img src="https://img.shields.io/github/last-commit/mohammadrezakasra/vision-architectures-pytorch?style=for-the-badge&logo=github&logoColor=white&labelColor=0D9488&color=10B981" alt="Last Commit"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/mohammadrezakasra/vision-architectures-pytorch"><img src="https://img.shields.io/github/repo-size/mohammadrezakasra/vision-architectures-pytorch?style=for-the-badge&logo=files&logoColor=white&labelColor=6366F1&color=06B6D4" alt="Repo Size"></a>
  &nbsp;&nbsp;
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge&logo=opensourceinitiative&logoColor=white&labelColor=0284C7" alt="License"></a>
</p>

<p>
  <strong>🌐 Language:</strong>
  <a href="#1-overview">English</a> •
  <a href="#بخش-فارسی-پیادهسازی-ماژولار-و-بنچمارک-معماریهای-بینایی-ماشین-در-pytorch">فارسی</a>
</p>

</div>

---

## 1. Overview

**`vision-architectures-pytorch`** is a modular research and engineering repository implementing classical, modern, and custom convolutional neural network (CNN) architectures from scratch in PyTorch. Each study has its own reproducible benchmark notebook with a unified training pipeline (`Trainer`), mixed-precision (`AMP`) training, complexity profiling (`Params`, `MACs`, `FLOPs`), and GPU latency measurement.

* **Detailed analyses, per-class breakdowns, and training logs are documented at the top of each notebook.**

---

## 2. Architecture Zoo

> *To add a model, append one row to this table.*

| Model | Module | Family | Key Features | Params | FLOPs | Best Test Acc |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`KasraNet-V1-IncepNeXt`** | `model_05_kasranet_v1_incepnext.py` | Custom Hybrid | Multi-scale branches (`1×1`, `3×3`, `5×5`) + grouped conv (`C=16`) | `1.06M` | `315.33M` | **95.27%** *(CIFAR-10)* |
| **`KasraNet-V2-IncepNeXt-SE` (r=16)** | `model_09_kasranet_v2_incepnext_se.py` | Custom Hybrid + SE | V1 + standard Squeeze-and-Excitation gate (`r=16`) | `1.10M` | `316.34M` | **95.15%** *(CIFAR-10)* |
| **`KasraNet-V2-IncepNeXt-SE` (3-layer, ablation)** | `model_10_kasranet_v2_incepnext_se_fc3.py` | Custom Hybrid + SE | V1 + non-standard 3-layer SE gate (`C→C/2→C/2→C`) | `1.49M` | `317.11M` | **95.16%** *(CIFAR-10)* |
| **`ResNeXt-29`** | `model_07_resnext_29.py` | Residual / Grouped | Aggregated residual transformations (`depth=29, C=2`) | `1.42M` | `433.77M` | **95.15%** *(CIFAR-10)* |
| **`WideResNet-28-2`** | `model_06_wide_resnet_28.py` | Wide Residual | Dense $3\times3$ convolutions, doubled channel width | `1.47M` | `432.52M` | **94.45%** *(CIFAR-10)* |
| **`DualBranchResNet-28`** | `model_08_dual_branch_resnet_28.py` | Lightweight Multi-Path | Parallel two-branch residual topology | `0.74M` | `222.37M` | **94.34%** *(CIFAR-10)* |
| **`VGG-16` (Light Head)** | `model_03_vgg_16_classic.py` | Deep Homogeneous | Stacked $3\times3$ filters + funnel classifier for $32\times32$ | — | — | **89.30%** *(CIFAR-10)* |
| **`VGG-10` (Large Kernels)** | `model_04_custom_vgg_10.py` | Custom Shallow | Large early filters ($11\times11$, $7\times7$, $5\times5$) | — | — | **84.79%** *(CIFAR-10)* |
| **`LeNet-5 Classic`** | `model_01_lenet5_classic.py` | Classical CNN | Explicit pooling / subsampling | — | — | **98.84%** *(MNIST)* |
| **`LeNet-5 Modern`** | `model_02_lenet5_modern.py` | Strided CNN | Learnable strided convolutions replacing pooling | — | — | **98.68%** *(MNIST)* |

> **Note on SE variants:** Both V2 rows are single-seed runs. Differences under about 0.3% are within run-to-run noise. The SE gate did not produce a measurable accuracy gain over V1.

---

## 3. Benchmark Notebooks

> *Each notebook has bilingual (English/Persian) documentation in its first cell.*

| # | Notebook | Dataset | Core Question | Result |
| :-: | :--- | :---: | :--- | :--- |
| **01** | `01_mnist_lenet5_classic_vs_modern.ipynb` | `MNIST` | Pooling vs. strided conv under `SGD` and `AdamW`, with identical initial weights | **`LeNet-5 Classic + SGD` (98.84%)**. Pooling gave better results here. |
| **02** | `02_cifar10_vgg10_vs_vgg16.ipynb` | `CIFAR-10` | Deep $3\times3$ stacks (`VGG-16`) vs. large kernels (`VGG-10`) | **`VGG-16` (89.30% vs. 84.79%)**. Large kernels blur fine textures; the cat class drops by 19.4%. |
| **03** | `03_cifar10_wide_resnet28_vs_resnext29_dual_branch28.ipynb` | `CIFAR-10` | `KasraNet-V1` vs. `WRN-28`, `ResNeXt-29`, `DualBranch-28` | **`KasraNet-V1` (95.27%)** with 27% fewer FLOPs than `WRN-28`. `DualBranch-28` is fastest (`20,645 img/s`). |
| **04** | `04_cassava_leaf_kasranet_v1_vs_resnext29.ipynb` | Cassava Leaf Disease (Kaggle) | `KasraNet-V1` vs. `ResNeXt-29` on a real-world 5-class dataset | ⏳ **In progress.** Training was interrupted, so no final result is reported. Train/validation leakage was fixed. |
| **05** | `05_cifar100_kasranet_v1_transfer_learning.ipynb` | `CIFAR-100` | Transfer from CIFAR-10 weights: frozen linear probe, then full fine-tuning | **`68.93%` test accuracy** (epoch 17, early stop). The linear probe alone reached only 19.13%. *The checkpoint was selected on the test set, which is optimistic. Selecting on validation is the correct protocol.* |
| **06** | `06_cifar10_kasranet_v2_incepnext_se_fc3.ipynb` | `CIFAR-10` | Does a non-standard 3-layer SE gate help `KasraNet-V1`? | **No measurable gain (95.16%)**. Adds about 40% parameters (`1.49M`). Kept as a reference. |
| **07** | `07_cifar10_kasranet_v2_incepnext_se.ipynb` | `CIFAR-10` | Does a standard SE gate (`r=16`) help `KasraNet-V1`? | **No measurable gain (95.15% vs. 95.27%)**. Adds about 4% parameters (`1.10M`). V1 is the simpler choice. |

### Notebook 05: Two-Stage Transfer Learning Details

| Stage | Backbone | Epochs | Optimizer | Train Acc | Test Acc |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **1. Linear probe** | Frozen | 100 | `AdamW(lr=1e-3)` | 18.81% | 19.13% |
| **2. Full fine-tuning** | Unfrozen | 17 (early stop) | `AdamW(lr=3e-4)`, FP16 AMP | 85.72% | **68.93%** |

* **Weight loading:** The 10-class CIFAR-10 head is replaced by a 100-class head. Only shape-matched backbone weights are loaded (`strict=False`). `thop` buffers are removed.
* **Why stage 1 stalls:** With the backbone frozen, one linear layer must separate 100 classes using features learned for 10 coarse classes. Train and test accuracy are both near 19%, which indicates underfitting, not overfitting.
* **Why stage 2 works:** Unfreezing does not reset weights. The optimizer state is rebuilt, but the model continues from stage 1, so accuracy rises quickly.
* **Protocol caveat:** The best checkpoint was chosen on the test set. In future runs, hold out 5,000 training images as validation for checkpoint selection and use the test set once.

---

## 4. Datasets & Preprocessing

| Dataset | Input | Splits (Train / Val / Test) | Augmentation & Regularization |
| :--- | :---: | :---: | :--- |
| **MNIST** | $1 \times 28 \times 28$ | Standard | Channel normalization, shared initial weights (`state_dict`) |
| **CIFAR-10** | $3 \times 32 \times 32$ | `45,000 / 5,000 / 10,000` (stratified, `seed=42`) | `RandomCrop(32, pad=4)`, `RandomHorizontalFlip`, `RandomErasing`, `LabelSmoothing(0.1)` |
| **CIFAR-100** | $3 \times 32 \times 32$ | `50,000 / 10,000` (standard) | Same crop and flip, with CIFAR-100 normalization statistics |
| **Cassava Leaf Disease** | $3 \times 224 \times 224$ | Stratified `90 / 10` split of train | `RandomResizedCrop`, flips, affine, color jitter, Gaussian blur |

---

## 5. Repository Structure & Quick Start

```text
vision-architectures-pytorch/
├── models/
│   ├── cnn/
│   │   ├── __init__.py
│   │   ├── custom_vgg_10.py
│   │   ├── dual_branch_resnet_28.py
│   │   ├── kasranet_v1_incepnext.py
│   │   ├── kasranet_v2_incepnext_se.py          # standard SE, r=16
│   │   ├── kasranet_v2_incepnext_se_fc3.py      # 3-layer SE ablation (reference)
│   │   ├── lenet5_classic.py
│   │   ├── lenet5_modern.py
│   │   ├── resnext_29.py
│   │   ├── vgg_16_classic.py
│   │   └── wide_resnet_28.py
│   └── vit/                                      # work in progress
├── utils/                                        # Trainer (AMP, scheduler, checkpointing), dataset helpers
├── notebooks/                                    # bilingual benchmark notebooks (01 to 07)
├── checkpoints/                                  # not tracked by git
├── data/                                         # not tracked by git
└── README.md
```

```bash
git clone https://github.com/mohammadrezakasra/vision-architectures-pytorch.git
cd vision-architectures-pytorch
pip install torch torchvision thop pandas scikit-learn
```

---
---

<div dir="rtl" align="right" style="line-height: 1.8;">

# بخش فارسی: پیاده‌سازی ماژولار و بنچمارک معماری‌های بینایی ماشین در PyTorch

## ۱. معرفی مخزن

مخزن **`vision-architectures-pytorch`** یک چارچوب ماژولار برای پیاده‌سازی از پایه‌ی معماری‌های کلاسیک، مدرن و اختصاصی CNN در PyTorch است. هر آزمایش نوت‌بوک بنچمارک مستقل و قابل تکرار دارد که از پایپ‌لاین آموزش یکپارچه (`Trainer`)، شتاب‌دهی `AMP FP16`، پروفایلینگ (`Params`، `MACs`، `FLOPs`) و زمان‌سنجی GPU استفاده می‌کند.

* **تحلیل‌های تفصیلی و جدول‌های کامل هر آزمایش در ابتدای همان نوت‌بوک آمده‌اند.**

---

## ۲. بانک معماری‌ها

> *برای افزودن مدل جدید، فقط یک سطر به این جدول اضافه کنید.*

| مدل | فایل | خانواده | ویژگی کلیدی | پارامترها | FLOPs | بهترین دقت تست |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`KasraNet-V1-IncepNeXt`** | `model_05_kasranet_v1_incepnext.py` | ترکیبی اختصاصی | شاخه‌های چندمقیاسی + کانولوشن گروهی (`C=16`) | `1.06M` | `315.33M` | **95.27%** *(CIFAR-10)* |
| **`KasraNet-V2-IncepNeXt-SE` (r=16)** | `model_09_kasranet_v2_incepnext_se.py` | ترکیبی + SE | V1 با گیت استاندارد SE (`r=16`) | `1.10M` | `316.34M` | **95.15%** *(CIFAR-10)* |
| **`KasraNet-V2-IncepNeXt-SE` (۳ لایه، آزمایشی)** | `model_10_kasranet_v2_incepnext_se_fc3.py` | ترکیبی + SE | V1 با گیت SE غیراستاندارد (`C→C/2→C/2→C`) | `1.49M` | `317.11M` | **95.16%** *(CIFAR-10)* |
| **`ResNeXt-29`** | `model_07_resnext_29.py` | باقیمانده / گروهی | تبدیل‌های باقیمانده گروهی (`depth=29, C=2`) | `1.42M` | `433.77M` | **95.15%** *(CIFAR-10)* |
| **`WideResNet-28-2`** | `model_06_wide_resnet_28.py` | باقیمانده عریض | کانولوشن‌های $3\times3$ با دو برابر عرض کانال | `1.47M` | `432.52M` | **94.45%** *(CIFAR-10)* |
| **`DualBranchResNet-28`** | `model_08_dual_branch_resnet_28.py` | چندمسیره سبک | دو شاخه موازی با تمرکز بر سرعت | `0.74M` | `222.37M` | **94.34%** *(CIFAR-10)* |
| **`VGG-16` (سر سبک)** | `model_03_vgg_16_classic.py` | عمیق همگن | پشته $3\times3$ + طبقه‌بند قیفی برای $32\times32$ | — | — | **89.30%** *(CIFAR-10)* |
| **`VGG-10` (هسته بزرگ)** | `model_04_custom_vgg_10.py` | کم‌عمق اختصاصی | فیلترهای بزرگ ($11\times11$، $7\times7$، $5\times5$) | — | — | **84.79%** *(CIFAR-10)* |
| **`LeNet-5 Classic`** | `model_01_lenet5_classic.py` | کلاسیک | کاهش ابعاد با `Pooling` | — | — | **98.84%** *(MNIST)* |
| **`LeNet-5 Modern`** | `model_02_lenet5_modern.py` | کانولوشن گام‌دار | جایگزینی Pooling با کانولوشن گام‌دار | — | — | **98.68%** *(MNIST)* |

> **یادداشت درباره نسخه‌های SE:** هر دو ردیف V2 با یک seed اجرا شده‌اند. اختلاف کمتر از حدود ۰.۳٪ در حد نویز است. گیت SE بهبود قابل اندازه‌گیری نسبت به V1 نداد.

---

## ۳. فهرست نوت‌بوک‌های بنچمارک

| شماره | نوت‌بوک | دیتاست | سؤال اصلی | نتیجه |
| :-: | :--- | :---: | :--- | :--- |
| **01** | `01_mnist_lenet5_classic_vs_modern.ipynb` | `MNIST` | Pooling در برابر کانولوشن گام‌دار با `SGD` و `AdamW` و وزن اولیه یکسان | **`LeNet-5 Classic + SGD` (98.84%)**. Pooling در این مسئله بهتر عمل کرد. |
| **02** | `02_cifar10_vgg10_vs_vgg16.ipynb` | `CIFAR-10` | پشته‌های عمیق $3\times3$ (`VGG-16`) در برابر هسته‌های بزرگ (`VGG-10`) | **`VGG-16` (89.30% در برابر 84.79%)**. هسته‌های بزرگ بافت‌های ظریف را محو می‌کنند؛ کلاس گربه ۱۹.۴٪ افت داشت. |
| **03** | `03_cifar10_wide_resnet28_vs_resnext29_dual_branch28.ipynb` | `CIFAR-10` | `KasraNet-V1` در برابر `WRN-28`، `ResNeXt-29` و `DualBranch-28` | **`KasraNet-V1` (95.27%)** با ۲۷٪ FLOPs کمتر از `WRN-28`. `DualBranch-28` سریع‌ترین است (`20,645 img/s`). |
| **04** | `04_cassava_leaf_kasranet_v1_vs_resnext29.ipynb` | Cassava Leaf (کگل) | `KasraNet-V1` در برابر `ResNeXt-29` روی دیتاست واقعی ۵ کلاسه | ⏳ **در حال انجام.** آموزش قطع شده و نتیجه نهایی ثبت نشده است. نشت داده بین train و validation اصلاح شده است. |
| **05** | `05_cifar100_kasranet_v1_transfer_learning.ipynb` | `CIFAR-100` | انتقال وزن‌های CIFAR-10: ابتدا لایه خطی، سپس فاین‌تیونینگ کامل | **دقت تست ۶۸.۹۳٪** (epoch 17، با توقف زودهنگام). لایه خطی تنها ۱۹.۱۳٪ داد. *چک‌پوینت روی مجموعه تست انتخاب شده که خوش‌بینانه است. انتخاب بر اساس validation روش صحیح است.* |
| **06** | `06_cifar10_kasranet_v2_incepnext_se_fc3.ipynb` | `CIFAR-10` | آیا گیت SE سه‌لایه غیراستاندارد به `KasraNet-V1` کمک می‌کند؟ | **بدون بهبود قابل اندازه‌گیری (95.16%)**. حدود ۴۰٪ پارامتر اضافه (`1.49M`). به‌عنوان مرجع نگه داشته شده است. |
| **07** | `07_cifar10_kasranet_v2_incepnext_se.ipynb` | `CIFAR-10` | آیا گیت SE استاندارد (`r=16`) کمک می‌کند؟ | **بدون بهبود قابل اندازه‌گیری (95.15% در برابر 95.27%)**. حدود ۴٪ پارامتر اضافه (`1.10M`). V1 ساده‌تر است. |

### جزئیات نوت‌بوک ۰۵: انتقال یادگیری دومرحله‌ای

| فاز | بدنه | ایپاک | بهینه‌ساز | دقت Train | دقت Test |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **۱. لایه خطی** | فریز | ۱۰۰ | `AdamW(lr=1e-3)` | ۱۸.۸۱٪ | ۱۹.۱۳٪ |
| **۲. فاین‌تیونینگ کامل** | آنفریز | ۱۷ (توقف زودهنگام) | `AdamW(lr=3e-4)`، FP16 AMP | ۸۵.۷۲٪ | **۶۸.۹۳٪** |

* **بارگذاری وزن:** لایه ۱۰ کلاسه CIFAR-10 با لایه ۱۰۰ کلاسه جایگزین شد. فقط وزن‌های بدنه‌ای که ابعادشان یکسان است بارگذاری شد (`strict=False`). بافرهای `thop` حذف شدند.
* **چرا فاز اول متوقف شد:** با بدنه فریز، یک لایه خطی باید ۱۰۰ کلاس را با ویژگی‌هایی جدا کند که برای ۱۰ کلاس کلی یاد گرفته شده‌اند. دقت Train و Test هر دو نزدیک ۱۹٪ است، که نشانه underfitting است، نه overfitting.
* **چرا فاز دوم کار کرد:** آنفریز کردن وزن‌ها را ریست نمی‌کند. بهینه‌ساز دوباره ساخته می‌شود، ولی مدل از همان نقطه فاز اول ادامه می‌دهد، برای همین دقت سریع بالا می‌رود.
* **نکته پروتکل:** چک‌پوینت روی مجموعه تست انتخاب شده است. در اجراهای بعدی، ۵۰۰۰ تصویر از train را به‌عنوان validation جدا کنید و تست را فقط یک‌بار استفاده کنید.

---

## ۴. دیتاست‌ها و پیش‌پردازش

| دیتاست | ورودی | تقسیم (Train / Val / Test) | افزونه‌سازی و منظم‌سازی |
| :--- | :---: | :---: | :--- |
| **MNIST** | $1 \times 28 \times 28$ | استاندارد | نرمال‌سازی کانال‌ها، وزن اولیه مشترک (`state_dict`) |
| **CIFAR-10** | $3 \times 32 \times 32$ | `45,000 / 5,000 / 10,000` (لایه‌ای، `seed=42`) | `RandomCrop(32, pad=4)`، `RandomHorizontalFlip`، `RandomErasing`، `LabelSmoothing(0.1)` |
| **CIFAR-100** | $3 \times 32 \times 32$ | `50,000 / 10,000` (استاندارد) | مثل CIFAR-10، با آماره‌های نرمال‌سازی CIFAR-100 |
| **Cassava Leaf** | $3 \times 224 \times 224$ | تقسیم لایه‌ای `90 / 10` از train | `RandomResizedCrop`، flip، affine، color jitter، Gaussian blur |

---

## ۵. ساختار مخزن و شروع سریع

```text
vision-architectures-pytorch/
├── models/
│   ├── cnn/
│   │   ├── __init__.py
│   │   ├── custom_vgg_10.py
│   │   ├── dual_branch_resnet_28.py
│   │   ├── kasranet_v1_incepnext.py
│   │   ├── kasranet_v2_incepnext_se.py          # SE استاندارد r=16
│   │   ├── kasranet_v2_incepnext_se_fc3.py      # آزمایش SE سه‌لایه (مرجع)
│   │   ├── lenet5_classic.py
│   │   ├── lenet5_modern.py
│   │   ├── resnext_29.py
│   │   ├── vgg_16_classic.py
│   │   └── wide_resnet_28.py
│   └── vit/                                      # در حال توسعه
├── utils/                                        # Trainer و کمک‌های دیتاست
├── notebooks/                                    # نوت‌بوک‌های بنچمارک دوزبانه (01 تا 07)
├── checkpoints/                                  # در گیت نیست
├── data/                                         # در گیت نیست
└── README.md
```

---

</div>