# Highway Racer — بازی مسابقه‌ای شبه‌سه‌بعدی با DQN

این پوشه نسخه‌ی کلاسیک و مستقل Highway Racer است. بازی با Python و Pygame پیاده‌سازی شده و عامل یادگیری تقویتی آن از Deep Q-Network (DQN) با PyTorch استفاده می‌کند.

برخلاف پروژه‌های جدیدتر این مخزن، این پروژه از `main.py` واحد استفاده نمی‌کند؛ هر مرحله اسکریپت مستقل دارد: `train.py`، `test.py`، `select_best.py`، `tune.py` و `plot.py`.

## امکانات

- بازی رانندگی شبه‌سه‌بعدی با ترافیک چندلاین.
- کنترل انسانی با فرمان، گاز و ترمز.
- عامل DQN با شبکه‌ی fully-connected و replay memory.
- ذخیره‌ی checkpointهای دوره‌ای با فرمت PyTorch یعنی `.pt`.
- ارزیابی مدل، انتخاب checkpoint برتر و رسم نمودار آموزش.
- چرخه‌ی روز، غروب، شب و شرایط متغیر دید/آب‌وهوا در مراحل بازی.

## پیش‌نیازها و نصب

نیازمندی‌ها: Python، NumPy، PyTorch، Pygame و Matplotlib. این پوشه فایل `requirements.txt` ندارد؛ پس وابستگی‌ها را دستی نصب کنید. نسخه‌ی Python را مطابق نسخه‌ی PyTorch انتخاب کنید.

**Windows (PowerShell):**

```powershell
cd racer
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pygame matplotlib torch
```

**Linux / macOS:**

```bash
cd racer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pygame matplotlib torch
```

برای انتخاب build مناسب PyTorch و CUDA (در صورت نیاز)، از راهنمای رسمی نصب PyTorch استفاده کنید. اجرای پروژه الزاماً به CUDA نیاز ندارد و می‌تواند روی CPU انجام شود.

## بازی انسانی

از پوشه‌ی `racer`:

```bash
python racer_play.py
python racer_play.py --seed 42
```

| کلید | عملکرد |
|---|---|
| ← / A | فرمان چپ |
| → / D | فرمان راست |
| ↑ / Space | گاز |
| ↓ | ترمز |
| Esc | خروج |

## آموزش عامل

```bash
python train.py --episodes 400 --out runs/base
```

آموزش کوتاه برای بررسی نصب:

```bash
python train.py --episodes 5 --out runs/smoke --seed 7 --save-every 1
```

گزینه‌های CLI:

| گزینه | پیش‌فرض | توضیح |
|---|---:|---|
| `--episodes` | 400 | تعداد episodeهای آموزش |
| `--out` | `runs/base` | پوشه‌ی خروجی |
| `--seed` | 0 | seed اولیه |
| `--lr` | 0.0005 | نرخ یادگیری |
| `--gamma` | 0.98 | ضریب تنزیل |
| `--hidden` | 256 | اندازه‌ی لایه‌ی پنهان |
| `--batch` | 128 | اندازه‌ی batch |
| `--eps-steps` | 60000 | تعداد گام‌های زمان‌بندی epsilon |
| `--save-every` | 25 | فاصله‌ی ذخیره‌ی checkpoint بر حسب episode |

برای راهنمای خود CLI:

```bash
python train.py --help
```

### خروجی آموزش

در مسیر مشخص‌شده با `--out`:

- `ckpt_epXXXX.pt`: checkpoint دوره‌ای.
- `last.pt`: checkpoint نهایی.
- `log.csv`: episode، return، score، تعداد سبقت‌ها، سبقت‌گرفته‌شدن‌ها، تصادف‌ها، روزها، گام‌ها، epsilon و loss.

اسکریپت آموزش به‌تنهایی `best.pt` نمی‌سازد؛ برای این کار `select_best.py` را اجرا کنید.

## انتخاب بهترین checkpoint

```bash
python select_best.py runs/base --episodes 8
```

آرگومان اول مسیر اجرای آموزش است. گزینه‌های `--episodes` (پیش‌فرض ۸) و `--seed` (پیش‌فرض ۷۷۷) تعداد episode و seed ارزیابی را تعیین می‌کنند. این اسکریپت checkpointهای `ckpt_ep*.pt` و `last.pt` را ارزیابی می‌کند، نتایج را در `select.csv` می‌نویسد و بهترین فایل را به `best.pt` کپی می‌کند. برای انتخاب قابل‌اعتمادتر، تعداد episodeهای ارزیابی را افزایش دهید.

## ارزیابی (Testing)

```bash
python test.py runs/base/best.pt --episodes 20
python test.py runs/base/best.pt --episodes 3 --render
```

| گزینه | پیش‌فرض | توضیح |
|---|---:|---|
| آرگومان `model` | — | مسیر checkpoint با فرمت `.pt` (اجباری) |
| `--episodes` | 10 | تعداد episodeهای ارزیابی |
| `--seed` | 12345 | seed شروع ارزیابی |
| `--render` | خاموش | نمایش گرافیکی اجرای عامل |

گزارش هر episode شامل score، خودروهای سبقت‌گرفته‌شده، تعداد دفعات سبقت‌گرفته‌شدن، تصادف‌ها، روزهای تکمیل‌شده و return است. در پایان میانگین score و return چاپ می‌شود.

اجرای زنده‌ی عامل در پنجره‌ی بازی:

```bash
python racer_play.py --agent runs/base/best.pt
```

## جست‌وجوی هایپرپارامتر (Tuning)

```bash
python tune.py --trials 8 --episodes 120 --out runs/tune
```

- `--trials`: تعداد ترکیب‌های آزمایش‌شده (پیش‌فرض ۸).
- `--episodes`: تعداد episode برای هر آزمایش (پیش‌فرض ۱۲۰).
- `--out`: پوشه‌ی نتایج (پیش‌فرض `runs/tune`).

فضای جست‌وجوی فعلی شامل `lr`، `gamma`، `hidden`، `batch` و `eps_steps` است. نتایج در `tune.csv` ثبت می‌شوند و رتبه‌بندی بر اساس میانگین score در ۲۰ episode آخر هر آزمایش انجام می‌شود.

## رسم نمودار

```bash
python plot.py runs/base --out runs/base/curves.png
python plot.py runs/base runs/other --out comparison.png
```

اسکریپت `plot.py` فایل `log.csv` هر پوشه را می‌خواند و نمودارهای episode return، score، تعداد سبقت‌ها و تعداد تصادف‌ها را تولید می‌کند.

## محیط یادگیری تقویتی

فضای عمل شامل ۹ عمل گسسته است که ترکیب فرمان و پدال‌اند:

| شناسه | عمل |
|---:|---|
| 0 | بدون ورودی |
| 1 | گاز |
| 2 | راست |
| 3 | چپ |
| 4 | ترمز |
| 5 | ترمز + راست |
| 6 | ترمز + چپ |
| 7 | گاز + راست |
| 8 | گاز + چپ |

محیط در هر تصمیم چند فریم بازی را اجرا می‌کند (frame skip پیش‌فرض ۴). مشاهده‌ها ویژگی‌های عددی وضعیت خودرو، موقعیت عرضی، وضعیت تصادف/چرخش، پیشرفت مرحله، زمان، انحنای مسیر و اطلاعات ترافیک را شامل می‌شوند؛ تعریف دقیق در `racer_env.py` و `racer_game.py` است.

تصادف الزاماً episode را تمام نمی‌کند؛ طبق منطق بازی سرعت کاهش می‌یابد و وضعیت خودرو برای مدتی تغییر می‌کند. پایان episode به شرایط بازی و سقف گام محیط وابسته است.

## ساختار فایل‌ها

```text
racer/
├── dqn.py             # عامل DQN، شبکه و replay memory
├── racer_env.py       # wrapper محیط RL و پاداش
├── racer_game.py      # منطق بازی، فیزیک، ترافیک و رندر
├── racer_play.py      # بازی انسانی و اجرای زنده‌ی عامل
├── train.py           # آموزش
├── test.py            # ارزیابی checkpoint
├── select_best.py     # انتخاب checkpoint برتر
├── tune.py            # جست‌وجوی هایپرپارامتر
├── plot.py            # نمودار لاگ‌ها
└── README.md
```

## تست و محدودیت‌ها

در ساختار فعلی این پوشه، مجموعه‌ی تست خودکار مستقلی (پوشه‌ی `tests/`) وجود ندارد؛ بنابراین ادعای اجرای تست واحد صحیح نیست. برای smoke test می‌توان چرخه‌ی آموزش، انتخاب و ارزیابی را با چند episode بررسی کرد:

```bash
python train.py --episodes 5 --out runs/smoke --save-every 1
python select_best.py runs/smoke --episodes 2
python test.py runs/smoke/best.pt --episodes 2
```

این بررسی جایگزین تست جامع قوانین بازی و الگوریتم نیست.

## عیب‌یابی

- **خطای import مربوط به torch:** مطمئن شوید PyTorch در همان محیط مجازی فعال نصب شده است.
- **خطای pygame یا پنجره‌ی نمایش:** نصب Pygame و پشتیبانی محیط دسکتاپ را بررسی کنید؛ برای ارزیابی headless گزینه‌ی `--render` را حذف کنید.
- **فایل مدل پیدا نمی‌شود:** ابتدا بررسی کنید آموزش `last.pt` ساخته باشد؛ سپس `select_best.py` را اجرا کنید تا `best.pt` تولید شود.
- **نتایج ناپایدارند:** seed و تعداد episodeهای ارزیابی را ثابت نگه دارید و تعداد episodeها را افزایش دهید.

## مجوز

این پروژه بخشی از مخزن [Games_DQN](https://github.com/farahbakhsh3/Games_DQN) و تحت مجوز GPL-3.0 آن است. متن مجوز: [LICENSE](../LICENSE).
