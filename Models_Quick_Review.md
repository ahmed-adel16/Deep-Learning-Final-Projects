# مراجعة سريعة للمشروعين قبل المناقشة

## Project 1 — Flower Classification

**الفكرة:** ندخل صورة وردة ونختار نوعها من بين 104 أنواع. أربع CNNs، وQwen-VL، بالإضافة إلى Ensemble يجمع الأربع CNNs. إجمالي 6 طرق للتوقع.

| Model | بيعمل إيه؟ | المصدر | نفذناه / استخدمناه إزاي؟ |
|---|---|---|---|
| Custom CNN | يستخرج ملامح الصورة ويحدد النوع. | كتبناه Locally بـ PyTorch. | 3 Conv blocks: 32 → 64 → 128 channels، ثم Pooling وLinear(128, 104). درّبناه من الصفر. |
| VGG11 | يستخرج ملامح الصورة باستخدام طبقات convolutions متتالية. | TorchVision، أوزان ImageNet. | `models.vgg11(weights="DEFAULT")`؛ استبدلنا الـ classifier بـ 104 outputs. درّبنا الـ head ثم آخر feature block. |
| ResNet18 | يتعلم ملامح الصورة مع shortcut connections. | TorchVision، أوزان ImageNet. | `models.resnet18(weights="DEFAULT")`؛ استبدلنا `fc` بـ 104 outputs. درّبنا الـ head ثم `layer4`. |
| GoogLeNet | يستخدم filters بأحجام مختلفة بالتوازي داخل Inception modules. | TorchVision، أوزان ImageNet. | `models.googlenet(weights="DEFAULT")`؛ عدّلنا الـ head لـ 104 outputs وأوقفنا auxiliary heads. درّبنا الـ head ثم `inception5b`. |
| Qwen-VL | يفهم الصورة والـ prompt ويرجع اسم الوردة كنص. | Hugging Face: [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). | `AutoProcessor` و`from_pretrained()`، ندخّل صورة وPrompt. استخدمنا Zero-shot من غير تدريب إضافي، و4-bit لتقليل VRAM. |
| Ensemble | يجمع توقعات الأربع CNNs. | عملناه Locally بالكود. | نحسب Softmax لكل موديل، ونعمل متوسط الـ 104 احتمالات، ثم argmax لاختيار النوع. |

**أهم نتيجة:** Ensemble وصل 87.07% Test Accuracy. أفضل CNN لوحده ResNet18 وصل 83.86%.

**مكان الكود:** `01_Data.ipynb` للداتا، `02_CNNs.ipynb` للتدريب، `03_Evaluation.ipynb` للتقييم وQwen، `app.py` للتطبيق.

## Project 2 — AI Text Detection

**الفكرة:** ندخل نص بالإنجليزية ونحدد هل هو Human (0) أو AI (1). أربع موديلات، وكل موديل درّبناه على Raw وClean Text؛ يعني 8 نتائج اختبار.

| Model | بيعمل إيه؟ | المصدر | نفذناه / استخدمناه إزاي؟ |
|---|---|---|---|
| RNN | يقرأ الكلمات بالتتابع ويحفظ معلومات عن اللي قبله. | كتبناه Locally بـ PyTorch. | Embedding(32)، ثم `nn.RNN(32, 32)`، ثم Dropout وLinear(32, 1). اتدرّب من الصفر. |
| LSTM | يقرأ النص بالتتابع ويستخدم gates للاحتفاظ بالمعلومات المهمة. | كتبناه Locally بـ PyTorch. | نفس فكرة RNN لكن استخدمنا `nn.LSTM(32, 32)`. اتدرّب من الصفر. |
| BERT | يفهم الكلمات والسياق باستخدام Attention. | Hugging Face: [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased). | `AutoTokenizer.from_pretrained()` و`AutoModel.from_pretrained()`؛ أول token يطلع vector حجمه 768. ضفنا Head ودربناه، ثم Fine-tuning لآخر encoder block. |
| RoBERTa | Transformer لفهم سياق النص، بتدريب مسبق مختلف عن BERT. | Hugging Face: [roberta-base](https://huggingface.co/FacebookAI/roberta-base). | نفس خطوات BERT باستخدام أوزانه والـ tokenizer الخاص بيه. درّبنا الـ Head ثم آخر encoder block. |

**الـ Classification Head في BERT وRoBERTa:** 768 → 512 → 256 → 128 → 64 → 1. وجرّبنا Head أبسط: 768 → 64 → 1.

**طريقة التوقع:** Sigmoid يحوّل الـ score لاحتمال AI. لو الاحتمال ≥ 0.5 نتوقع AI، ولو أقل من 0.5 نتوقع Human.

**أهم نتيجة:** RoBERTa على Original Text وصل 99.60% Test Accuracy على HC3. ده مقياس على الداتا المستخدمة، مش ضمان لاكتشاف كل نصوص AI.

**مكان الكود:** `prepare.py` للداتا والـ preprocessing، `models.py` للموديلات والتدريب، `evaluate.py` للنتائج، والنوتبوكس بتشرح وتشغّل الدوال، و`app.py` للتطبيق.

## احفظ الفرق في جملة

- **From scratch:** الشبكة بتبدأ بأوزان عشوائية وتتعلم من الداتا بتاعتنا بالكامل.
- **Transfer Learning:** بنستخدم pretrained weights ونضيف Head يناسب المهمة بتاعتنا.
- **Fine-tuning:** بندرب جزءًا من طبقات الموديل الجاهز بالإضافة للـ Head.
- **Zero-shot:** بنستخدم الموديل الجاهز مباشرة من غير تدريب إضافي على الداتا.
- **Ensemble:** بنجمع احتمالات الموديلات المختلفة عشان نطلع توقع واحد.

## تجربة التطبيقين

- Project 1: http://127.0.0.1:5050
- Project 2: http://127.0.0.1:5051
