# Pixel Flap + DQN (TensorFlow، فقط CPU)

یک بازی به سبک Flappy Bird با pygame، به‌همراه یک عامل **Double / Dueling / n-step / Prioritized DQN**
که با TensorFlow و فقط روی CPU یاد می‌گیره بازی کنه. گرافیک بازی کاملاً اورجینال و با کد کشیده شده
(پرنده‌ی فیروزه‌ای، ستون‌های سنگی، آسمان غروب).

## نصب

هر نسخه‌ی پایتونی که TensorFlow پشتیبانی کنه (۳.۹ تا ۳.۱۲ انتخاب مطمئنیه):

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
  settings.py            همه‌ی ثابت‌ها (اندازه، فیزیک، فاصله‌ی لوله‌ها، ...)
  world.py               FlappyWorld: فیزیک، لوله‌ها، برخورد، امتیاز (بدون pygame)
  pipe.py, action.py     لوله و اکشن‌ها (هیچ‌کاری / بال‌زدن)
  env.py                 FlappyEnv: محیط RL شبیه Gym (مشاهده‌ی ۶تایی، پاداش)
  env_config.py, reward.py   پیکربندی محیط و پاداش
  render.py              رسم با pygame (همه‌ی تصویرها با کد ساخته می‌شن)
  human.py               بازی قابل‌بازی (Space / کلیک)

learning/                --- یادگیری ---
  config.py              TrainConfig: همه‌ی هایپرپارامترها (پیش‌فرض CLI از اینجاست)
  agent.py, network.py   DQNAgent و شبکه‌ی Q با head دوئلینگ (TensorFlow)
  trainer.py             حلقه‌ی آموزش (محیط‌های موازی، لاگ، ارزیابی، چک‌پوینت، resume)
  replay_buffer.py, sum_tree.py, nstep.py   بافر اولویت‌دار (PER) و بازده n-step
  tuner.py               جستجوی تصادفی هایپرپارامتر
  plotter.py             نمودار یادگیری
  checkpoint.py          خواندن/نوشتن وزن‌ها (.npz)
  ...                    schedules, csv_log, ...

testing/                 --- تست ---
  evaluator.py           اجرای هم‌زمان چندین بازی با یک عامل
  selector.py            انتخاب بهترین چک‌پوینت یک اجرا
  viewer.py              تماشای عامل در پنجره‌ی بازی
  eval_summary.py        آمار نتیجه‌ها (میانگین، میانه، p10، نرخ برخورد)

tests/                   تست‌های واحد (بدون نیاز به TensorFlow و pygame)
```

## دستورها

`python main.py <دستور> -h` همه‌ی پارامترها رو نشون می‌ده.

| دستور    | کار                                                                                       |
|----------|-------------------------------------------------------------------------------------------|
| `play`   | خودت بازی کن (`Space` / `↑` / `W` / کلیک = بال‌زدن، `Esc` خروج). بدون آرگومان هم همین     |
| `train`  | آموزش عامل (ارزیابی دوره‌ای، چک‌پوینت، `best.npz`، لاگ CSV، `--resume`)                    |
| `test`   | ارزیابی یک وزن روی seedهای ثابت؛ با `--render` بازی‌کردنش رو می‌بینی                        |
| `select` | همه‌ی چک‌پوینت‌های یک اجرا رو روی seedهای تازه می‌سنجه و بهترین رو کپی می‌کنه               |
| `tune`   | جستجوی تصادفی هایپرپارامتر با آموزش‌های کوتاه                                              |
| `plot`   | نمودار آموزش، ارزیابی و loss از لاگ‌های CSV                                                |

### نمونه‌ها

```
# یه بار خودت بازی کن
python main.py play

# تست کوتاه برای اطمینان از سالم‌بودن نصب (چند دقیقه)
python main.py train --out-dir runs/test --steps 30000 --learning-starts 3000 --eval-every 10000

# آموزش اصلی
python main.py train --out-dir runs/best --threads 4 --target-score 90

# تماشای عامل آموزش‌دیده
python main.py test --model runs/best/best.npz --render --episodes 3

# ارزیابی روی ۵۰ بازی‌ی تازه
python main.py test --model runs/best/best.npz --episodes 50 --seed 999000

# انتخاب پایدارترین چک‌پوینت (p10 = کیفیت در بدترین ۱۰٪ بازی‌ها)
python main.py select --dir runs/best --metric p10 --episodes 50
python main.py test --model best_selected.npz --render

# ادامه‌ی آموزش، جستجوی هایپرپارامتر، نمودار
python main.py train --out-dir runs/best --resume runs/best/last.npz
python main.py tune --trials 8 --trial-steps 150000
python main.py plot --run-dir runs/best
```

## چطور لاگ آموزش رو بخونیم

* **امتیاز = تعداد لوله‌های ردشده.** سقف امتیاز در ارزیابیِ پیش‌فرض (۴۰۰۰ قدم) برابر **۹۳** هست؛ عاملی که
  هیچ‌وقت نمی‌میره دقیقاً ۹۳ می‌گیره. با `--eval-max-steps` یا `--frame-skip` عوض می‌شه.
* ستون `score` توی خطوط `step ...` مربوط به بازی‌های آموزشیه که با اکتشاف (`eps`) انجام می‌شن، پس
  اوایل کار کمه. **معیار واقعی خطوط `[eval ...]`** هستن (بدون اکتشاف، روی ۲۰ بازی ثابت).
* `--target-score 90` آموزش رو وقتی متوقف می‌کنه که میانگین ارزیابی ≥ ۹۰ و برخورد ۰٪ باشه
  (یعنی هر ۲۰ بازی تا سقف رفته باشن).
* `Q` به سقفی حدود ۲۰ تا ۳۰ می‌رسه و ثابت می‌شه؛ اگه از ۱۰۰ رد کرد یا `loss` منفجر شد، یه چیزی اشتباهه.
* ارزیابی‌ها ممکنه بالا و پایین بپرن (در DQN عادیه). بعد از آموزش با `select` پایدارترین چک‌پوینت رو انتخاب کن.

## چیزهایی که می‌شه تنظیم کرد

* `--explore-flap-prob 0.1`: توی حرکت‌های تصادفیِ اکتشاف، فقط ۱۰٪ احتمال بال‌زدن هست. اگه ۵۰٪ بود، پرنده
  مدام به سقف می‌چسبید و هیچ‌وقت لوله‌ای رد نمی‌کرد.
* `--frame-skip 2`: عامل ۳۰ بار در ثانیه تصمیم می‌گیره. `1` دقیق‌تره ولی کندتره.
* `--n-step`, `--gamma`, `--utd`, `--lr`, `--no-per`, `--no-double`, `--no-dueling` و بقیه (`train -h`).
* `--flap-penalty 0.01`: اگه پرنده بی‌دلیل زیاد بال می‌زنه.
* `--threads 4`: تعداد هسته‌های TensorFlow. عدد کم معمولاً بهتره چون بقیه‌ی هسته‌ها صرف شبیه‌سازی می‌شن.

## تست

```
python -m unittest discover -s tests -t .
```

بدون TensorFlow و pygame اجرا می‌شن: فیزیک و برخورد بازی، محیط، بافر، چک‌پوینت، CLI و کل حلقه‌ی
آموزش/ارزیابی/انتخاب/tune با یک عامل ساختگی numpy.
