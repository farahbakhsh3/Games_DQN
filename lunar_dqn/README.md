# Pixel Lander + DQN (TensorFlow، فقط CPU)

یک بازی فرود روی ماه (Lunar Lander) با pygame، به‌همراه یک عامل **Double / Dueling / n-step / Prioritized DQN**
با همون معماری پروژه‌های dino، Flappy و Snake. فیزیک، زمین و گرافیک همه اورجینال و با کد نوشته شده
(بدون Box2D، بدون فایل تصویر): آسمان پرستاره، سیاره‌ی دوردست، زمین ناهموار تصادفی، سکوی فرود چراغ‌دار،
شعله‌ی موتور و ذرات، و انفجار موقع سقوط.

## نصب

```
python -m venv .venv
.venv\Scripts\activate          (ویندوز؛ روی لینوکس/مک: source .venv/bin/activate)
pip install -r requirements.txt
```

نیازی به CUDA یا کارت گرافیک نیست.

## قوانین بازی

فرودگر بالای صفحه با سرعت و کجی تصادفی شروع می‌کنه. باید روی **سکوی راه‌راه** (جای سکو و شکل زمین هر بار عوض می‌شه) فرود بیاد:

* هر دو پا روی سکو، سرعت افقی ≤ ۱٫۰، سرعت فرود ≤ ۱٫۵ و کجی ≤ ۰٫۲ رادیان (~۱۱°) ← **فرود موفق**.
* هر برخورد دیگه (تند، کج، کنار سکو، بدنه به زمین، خروج از صفحه) ← **سقوط**.
* **امتیاز** = ۰ اگه فرود نیومده؛ بین ۷۵ تا ۱۰۰ اگه فرود اومده (نرم‌تر، صاف‌تر و وسط‌تر = بیشتر).
* اکشن‌ها: `۰` هیچ‌کاری، `۱` چرخش به چپ، `۲` موتور اصلی، `۳` چرخش به راست.

## ساختار: بازی / یادگیری / تست جدا از هم

```
main.py                  خط فرمان (argparse): play, train, test, select, tune, plot

game/                    --- بازی ---
  settings.py            همه‌ی ثابت‌ها (جاذبه، قدرت موتور، حدود فرود، اندازه‌ها)
  world.py               LunarWorld: فیزیک، برخورد، قوانین فرود (بدون pygame)
  terrain.py             زمین تصادفی + سکو + پیش‌بینی نقطه‌ی برخورد
  action.py              اکشن‌ها
  env.py                 LunarEnv: محیط RL شبیه Gym (مشاهده‌ی ۱۳تایی، پاداش)
  env_config.py, reward.py   پیکربندی محیط و پاداش
  render.py              رسم با pygame
  human.py               بازی قابل‌بازی

learning/                --- یادگیری ---   (همون معماری Flappy / Snake)
  config.py, agent.py, network.py, trainer.py, replay_buffer.py, sum_tree.py, nstep.py,
  tuner.py, plotter.py, checkpoint.py, ...

testing/                 --- تست ---
  evaluator.py, selector.py, viewer.py, eval_summary.py

tests/                   تست‌های واحد (بدون نیاز به TensorFlow و pygame)
```

## عامل چی می‌بینه؟ (۱۳ عدد)

| اندیس | معنی |
|-------|------|
| 0–1   | فاصله‌ی افقی تا مرکز سکو؛ ارتفاع پایه‌ها از سکو |
| 2–3   | سرعت افقی و عمودی |
| 4–5   | کجی (مثبت = دماغه به راست) و سرعت چرخش |
| 6–8   | ارتفاع از زمین زیر فرودگر و ۲ واحد چپ/راست‌تر (پرهیز از تپه‌ها) |
| 9     | دقیقاً بالای سکوئه؟ |
| 10–12 | **نگاه به آینده:** اگه موتورها رو خاموش کنه کجا (نسبت به سکو)، با چه سرعتی و چه زمانی به زمین می‌خوره |

## پاداش و بهینه‌سازی‌هایی که اعمال شده

* **شکل‌دهی بر پایه‌ی پتانسیل:** هر فریم تغییر `-(فاصله تا سکو + سرعت + کجی)` پرداخت می‌شه؛ نزدیک‌تر، آهسته‌تر و صاف‌تر شدن پاداش می‌گیره
  و مجموعش به مسیر وابسته نیست. سوخت (موتور اصلی گرون‌تر از چرخش)، فرود `+۱۰`، سقوط `-۱۰`.
* **`--time-penalty 0.01`:** بدون اون عامل یاد می‌گرفت تا ابد معلق بمونه (نه فرود، نه سقوط) و هیچ‌وقت فرود نمی‌اومد.
* **گاما `۰٫۹۹۵` و n-step = `۵`** (پیش‌فرض): در مقایسه با `۰٫۹۹ / ۳` فرود موفق از ~۵۰٪ و ناپایدار به ~۹۹٪ رسید و
  خیلی زودتر شروع شد. ترکیب نرخ یادگیری `۵e-4` با `--tau 0.01` خراب کرد (هیچ فرودی)، پس `۱e-3 → ۱e-4` ماند.
* **پیش‌بینی برخورد** (مشاهده‌ی ۱۰–۱۲)، محیط خیلی سریع (~۳۸ هزار قدم/ثانیه، بدون numpy در فیزیک)،
  ۸ محیط موازی و جستجوی تنظیمات (`tune`) روی همین فضای مفید.

## دستورها

`python main.py <دستور> -h` همه‌ی پارامترها رو نشون می‌ده.

| دستور    | کار                                                                                  |
|----------|--------------------------------------------------------------------------------------|
| `play`   | خودت فرودگر رو هدایت کن (`↑`/`W`/`Space` موتور، `←→`/`A D` چرخش، `Esc` خروج)            |
| `train`  | آموزش عامل (ارزیابی دوره‌ای، چک‌پوینت، `best.npz`، لاگ CSV، `--resume`)               |
| `test`   | ارزیابی یک وزن روی seedهای ثابت؛ با `--render` پرواز رو می‌بینی                        |
| `select` | همه‌ی چک‌پوینت‌های یک اجرا رو روی seedهای تازه می‌سنجه و بهترین رو کپی می‌کنه          |
| `tune`   | جستجوی تصادفی هایپرپارامتر با آموزش‌های کوتاه                                         |
| `plot`   | نمودار آموزش، ارزیابی و loss از لاگ‌های CSV                                           |

### نمونه‌ها

```
# --- بازی انسانی ---
python main.py play
python main.py play --seed 5 --scale 1.5          # همیشه همون زمین و شروع؛ پنجره‌ی بزرگ‌تر

# --- آموزش ---
python main.py train --out-dir runs/test --steps 40000 --learning-starts 3000 --eval-every 10000   # تست سلامت
python main.py train --out-dir runs/best --threads 4                       # آموزش اصلی (۶۰۰ هزار قدم)
python main.py train --out-dir runs/best --threads 4 --target-score 90     # توقف زودهنگام وقتی میانگین ارزیابی به ۹۰ رسید
python main.py train --out-dir runs/best --resume runs/best/last.npz       # ادامه‌ی آموزش
python main.py train --out-dir runs/x --time-limit-min 60                  # سقف زمانی
python main.py train --out-dir runs/x --frame-skip 1 --time-penalty 0.005  # تصمیم‌گیری ۵۰ بار در ثانیه
python main.py train -h                                                    # همه‌ی پارامترها

# --- تست و تماشا ---
python main.py test --model runs/best/best.npz --render --episodes 5                  # تماشا (زمان واقعی)
python main.py test --model runs/best/best.npz --render --fps 150                     # تماشای سریع‌تر
python main.py test --model runs/best/best.npz --episodes 50 --seed 999000           # ارزیابی روی ۵۰ پرواز تازه
python main.py test --model runs/best/best.npz --epsilon 0.05                         # مقاومت در برابر حرکت تصادفی
python main.py test --model runs/best/best.npz --frame-skip 1                         # تصمیم‌گیری سریع‌تر از زمان آموزش
python main.py test --model runs/best/best.npz --episodes 50 --csv r.csv --json r.json

# --- انتخاب بهترین چک‌پوینت ---
python main.py select --dir runs/best --metric p10 --episodes 50    # p10 = کیفیت در بدترین ۱۰٪ پروازها
python main.py select --dir runs/best --metric mean --top 10 --output my_best.npz
python main.py test --model best_selected.npz --render

# --- جستجوی هایپرپارامتر و نمودار ---
python main.py tune --trials 8 --trial-steps 150000
python main.py plot --run-dir runs/best
```

## چطور لاگ آموزش رو بخونیم

* خطوط `[eval ...]` معیار واقعی‌اند (بدون اکتشاف، روی ۲۰ پرواز ثابت): `mean` = میانگین امتیاز،
  `landed` = درصد فرود موفق، `crashed` = درصد سقوط. (`landed` + `crashed` < ۱۰۰٪ یعنی بقیه تا سقف قدم معلق مونده‌اند.)
* میانگین حدود ۹۰ یعنی تقریباً همه‌ی پروازها فرود موفق دارن (هر فرود ۷۵ تا ۱۰۰).
* ستون `score` توی خطوط `step ...` مربوط به بازی‌های آموزشیه که با اکتشاف (`eps`) انجام می‌شن.
* اوایل آموزش `landed 0%` عادیه؛ فرود موفق وقتی شروع می‌شه که عامل یاد بگیره دور سکو آروم شه.
  اگه تا ~۲۰۰ هزار قدم هم `landed` صفر موند و `crashed` هم صفر بود (معلق مونده)، `--time-penalty` رو بیشتر کن.
* ارزیابی‌ها بالا و پایین می‌پرن (در DQN عادیه). بعد از آموزش با `select --metric p10` پایدارترین چک‌پوینت رو بردار.

## چیزهایی که می‌شه تنظیم کرد

* `--frame-skip 2`: عامل ۲۵ بار در ثانیه تصمیم می‌گیره. `1` دقیق‌تره ولی کندتره و بهتره `--gamma 0.998` هم بشه.
* `--time-penalty`, `--land-reward`, `--crash-penalty`, `--dist-weight`, `--speed-weight`, `--angle-weight`,
  `--main-fuel`, `--side-fuel`: همه‌ی ضریب‌های پاداش.
* `--max-episode-steps 800`: طول پروازهای آموزشی؛ `--eval-max-steps 1000`: سقف قدم در ارزیابی.
* `--gamma 0.995 --n-step 5`, `--utd`, `--lr`, `--no-per`, `--no-double`, `--no-dueling` و بقیه (`train -h`).
* `--threads 4`: تعداد هسته‌های TensorFlow. عدد کم معمولاً بهتره چون بقیه‌ی هسته‌ها صرف شبیه‌سازی می‌شن.

## تست

```
python -m unittest discover -s tests -t .
```

بدون TensorFlow و pygame اجرا می‌شن: فیزیک، فرود/سقوط، زمین، مشاهده‌ها، محیط، پاداش، بافر، چک‌پوینت، CLI و کل
حلقه‌ی آموزش/ارزیابی/انتخاب/tune با یک عامل ساختگی numpy.
