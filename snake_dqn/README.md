# Pixel Snake + DQN (TensorFlow، فقط CPU)

یک بازی مار (Snake) با pygame، به‌همراه یک عامل **Double / Dueling / n-step / Prioritized DQN**
با همون معماری پروژه‌های dino و Flappy. گرافیک کاملاً اورجینال و با کد کشیده شده (مار لیمویی، جواهرهای کهربایی).

## نصب

```
python -m venv .venv
.venv\Scripts\activate          (ویندوز؛ روی لینوکس/مک: source .venv/bin/activate)
pip install -r requirements.txt
```

نیازی به CUDA یا کارت گرافیک نیست.

## ساختار: بازی / یادگیری / تست جدا از هم

```
main.py                  خط فرمان (argparse): play, train, test, select, tune, plot

game/                    --- بازی ---
  settings.py            ثابت‌ها (اندازه‌ی تخته، سلول، سرعت)
  world.py               SnakeWorld: قوانین (حرکت، خوردن، برخورد، گرسنگی، برد) بدون pygame
  action.py              اکشن‌ها (مستقیم / چپ / راست نسبت به جهت سر) و جهت‌ها
  env.py                 SnakeEnv: محیط RL شبیه Gym (مشاهده‌ی ۲۵تایی، پاداش)
  env_config.py, reward.py   پیکربندی محیط و پاداش
  render.py              رسم با pygame
  human.py               بازی قابل‌بازی (جهت‌ها / WASD)

learning/                --- یادگیری ---   (همون معماری Flappy)
  config.py              TrainConfig: همه‌ی هایپرپارامترها (پیش‌فرض CLI از اینجاست)
  agent.py, network.py   DQNAgent و شبکه‌ی Q با head دوئلینگ (TensorFlow)
  trainer.py             حلقه‌ی آموزش (محیط‌های موازی، لاگ، ارزیابی، چک‌پوینت، resume)
  replay_buffer.py, sum_tree.py, nstep.py   بافر اولویت‌دار (PER) و بازده n-step
  tuner.py, plotter.py, checkpoint.py, ...

testing/                 --- تست ---
  evaluator.py, selector.py, viewer.py, eval_summary.py

tests/                   تست‌های واحد (بدون نیاز به TensorFlow و pygame)
```

## عامل چی می‌بینه؟

مشاهده (۲۵ عدد) «نسبت به سر مار» هست (egocentric)، پس همون شبکه روی هر اندازه‌ی تخته کار می‌کنه.
برای هر سه حرکت (مستقیم / چپ / راست) یه جستجوی BFS انجام می‌شه که می‌دونه بدن مار در حال حرکته
(هر خونه‌ی بدن بعد از چند حرکت آزاد می‌شه):

| اندیس | معنی |
|-------|------|
| 0–2   | خطر فوری: خونه‌ی هر حرکت کشنده‌ست؟ |
| 3–5   | فاصله تا اولین مانع در هر حرکت |
| 6–7   | جای غذا نسبت به سر (جلو، راست) |
| 8–10  | فضای در دسترس بعد از هر حرکت |
| 11–13 | طول کوتاه‌ترین مسیر امن تا غذا بعد از هر حرکت (۱ = نمی‌رسه) |
| 14–16 | بعد از هر حرکت به غذا می‌رسه؟ |
| 17–19 | بعد از هر حرکت به دم خودش می‌رسه؟ (راه فرار) |
| 20–22 | **نگاه به آینده:** بعد از این حرکت و خوردن غذا (در کوتاه‌ترین مسیر)، مار هنوز به دمش می‌رسه؟ (۰ = غذا مار رو تو تله می‌ندازه) |
| 23    | طول مار |
| 24    | گرسنگی (چند حرکت از آخرین غذا) |

### ماسک اکشن (`--action-mask`، پیش‌فرض روشن)

حرکتی مجازه که فوراً نکشه **و** یا راه رسیدن به دم باز بمونه یا فضای آزاد از طول مار بیشتر باشه
(`game/masking.py`). هم موقع انتخاب حرکت (حریصانه و تصادفی) و هم توی هدف‌های Q (روی حرکت‌های ممنوعِ
حالت بعدی bootstrap نمی‌شه) اعمال می‌شه. تنظیم همراه چک‌پوینت ذخیره می‌شه، پس `test` و `select`
خودشون همون رو به کار می‌برن؛ برای مقایسه: `python main.py test --model ... --no-action-mask`.
با `train --no-action-mask` هم می‌تونی بدون ماسک آموزش بدی.

اکشن‌ها: ۰ = مستقیم، ۱ = چپ، ۲ = راست. پاداش: غذا `+1`، مرگ `-2`، و یک شکل‌دهی کوچک `±0.05` برای
نزدیک/دور شدن از غذا. اگه مار `۲ × تعداد خونه‌ها` حرکت غذا نخوره می‌میره (جلوی چرخیدن بی‌پایان رو می‌گیره).

## دستورها

`python main.py <دستور> -h` همه‌ی پارامترها رو نشون می‌ده.

| دستور    | کار                                                                                  |
|----------|--------------------------------------------------------------------------------------|
| `play`   | خودت بازی کن (جهت‌ها / WASD، `Esc` خروج). بدون آرگومان هم همین                        |
| `train`  | آموزش عامل (ارزیابی دوره‌ای، چک‌پوینت، `best.npz`، لاگ CSV، `--resume`)               |
| `test`   | ارزیابی یک وزن روی seedهای ثابت؛ با `--render` بازی‌کردنش رو می‌بینی                   |
| `select` | همه‌ی چک‌پوینت‌های یک اجرا رو روی seedهای تازه می‌سنجه و بهترین رو کپی می‌کنه          |
| `tune`   | جستجوی تصادفی هایپرپارامتر با آموزش‌های کوتاه                                         |
| `plot`   | نمودار آموزش، ارزیابی و loss از لاگ‌های CSV                                           |

### نمونه‌ها

```
# --- بازی انسانی ---
python main.py play                              # جهت‌ها / WASD، Esc خروج
python main.py play --grid-size 16 --speed 12    # تخته‌ی بزرگ‌تر و سریع‌تر
python main.py play --seed 5                     # همیشه همون ترتیب غذاها

# --- آموزش ---
python main.py train --out-dir runs/test --steps 30000 --learning-starts 3000 --eval-every 10000   # تست سلامت (چند دقیقه)
python main.py train --out-dir runs/best --threads 4                       # آموزش اصلی (۱ میلیون قدم)
python main.py train --out-dir runs/best --threads 4 --target-score 120    # توقف زودهنگام وقتی میانگین ارزیابی به ۱۲۰ رسید
python main.py train --out-dir runs/best --resume runs/best/last.npz       # ادامه‌ی آموزش
python main.py train --out-dir runs/nomask --no-action-mask                # بدون ماسک اکشن
python main.py train --out-dir runs/g16 --grid-size 16                     # آموزش روی تخته‌ی ۱۶×۱۶
python main.py train --out-dir runs/x --eps-end 0.005 --gamma 0.995 --n-step 5 --time-limit-min 90
python main.py train -h                                                    # همه‌ی پارامترها

# --- تست و تماشا ---
python main.py test --model runs/best/best.npz --render --episodes 3 --fps 20       # تماشا (--fps = حرکت در ثانیه)
python main.py test --model runs/best/best.npz --episodes 50 --seed 999000          # ارزیابی روی ۵۰ بازی‌ی تازه
python main.py test --model runs/best/best.npz --no-action-mask                     # بدون سپر ایمنی (توانایی خود شبکه)
python main.py test --model runs/best/best.npz --grid-size 16 --render              # همون عامل روی تخته‌ی بزرگ‌تر
python main.py test --model runs/best/best.npz --epsilon 0.05                       # تست مقاومت در برابر حرکت تصادفی
python main.py test --model runs/best/best.npz --episodes 50 --csv r.csv --json r.json   # ذخیره‌ی نتیجه‌ها

# --- انتخاب بهترین چک‌پوینت ---
python main.py select --dir runs/best --metric p10 --episodes 50     # p10 = کیفیت در بدترین ۱۰٪ بازی‌ها
python main.py select --dir runs/best --metric mean --top 10 --output my_best.npz
python main.py test --model best_selected.npz --render

# --- جستجوی هایپرپارامتر و نمودار ---
python main.py tune --trials 8 --trial-steps 150000
python main.py plot --run-dir runs/best
```

## چطور لاگ آموزش رو بخونیم

* **امتیاز = تعداد غذاهای خورده‌شده.** تو تخته‌ی ۱۲×۱۲ سقف نظری ۱۴۱ هست (۳ خونه‌ی اولیه‌ی مار).
* ستون `score` توی خطوط `step ...` مربوط به بازی‌های آموزشیه که با اکتشاف (`eps`) انجام می‌شن.
  **معیار واقعی خطوط `[eval ...]`** هستن (بدون اکتشاف، روی ۲۰ بازی ثابت).
* `died` درصد بازی‌های ارزیابیه که با مرگ تموم شدن (بقیه به سقف قدم رسیدن). با ماسک پایین میاد؛
  بدون ماسک تقریباً همیشه ۱۰۰٪ ـه. معیار اصلی امتیازه.
* `--target-score 120` آموزش رو وقتی متوقف می‌کنه که میانگین ارزیابی ≥ ۱۲۰ بشه.
* `Q` باید حدود چند واحد تا چند ده واحد و ثابت بمونه؛ اگه منفجر شد یا `loss` رفت بالا، یه چیزی اشتباهه.
* ارزیابی‌ها بالا و پایین می‌پرن (در DQN عادیه). بعد از آموزش با `select` پایدارترین چک‌پوینت رو بردار.

## چیزهایی که می‌شه تنظیم کرد

* `--action-mask / --no-action-mask`: فیلتر حرکت‌های کشنده یا تله (بالا).
* `--grid-size 12`: اندازه‌ی تخته. بزرگ‌تر = سخت‌تر و کندتر.
* `--approach-reward 0.05`: شکل‌دهی نزدیک‌شدن به غذا؛ `0` خاموشش می‌کنه (یادگیری کندتر ولی بدون سوگیری).
* `--death-penalty 2`, `--starve-factor 2`, `--gamma 0.99` (برای برنامه‌ریزی بلندتر `0.995` امتحان کن).
* `--max-episode-steps 3000`: طول بازی‌های آموزشی. `--eval-max-steps 4000`: سقف قدم در ارزیابی.
* `--n-step`, `--utd`, `--lr`, `--no-per`, `--no-double`, `--no-dueling` و بقیه (`train -h`).
* `--threads 4`: تعداد هسته‌های TensorFlow. عدد کم معمولاً بهتره چون بقیه‌ی هسته‌ها صرف شبیه‌سازی می‌شن.

## تست

```
python -m unittest discover -s tests -t .
```

بدون TensorFlow و pygame اجرا می‌شن: قوانین بازی، مشاهده‌ها، محیط، بافر، چک‌پوینت، CLI و کل حلقه‌ی
آموزش/ارزیابی/انتخاب/tune با یک عامل ساختگی numpy.
