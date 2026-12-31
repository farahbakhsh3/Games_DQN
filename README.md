# Games_DQN — مجموعه بازی‌های یادگیری تقویتی

مجموعه‌ای از پیاده‌سازی‌های مستقل بازی و عامل‌های یادگیری تقویتی (Reinforcement Learning) با تمرکز بر **Deep Q-Network (DQN)**، محیط‌های شبیه‌سازی‌شده، ارزیابی تکرارپذیر و مقایسه‌ی روش‌های یادگیری.

> زبان اصلی کدها Python است. هر پوشه‌ی بازی یک پروژه‌ی مستقل با محیط، عامل، ابزار آموزش/ارزیابی و تست‌های خودش است. دستورات را از داخل همان پوشه اجرا کنید؛ اجرای `python main.py` از ریشه‌ی مخزن برای پروژه‌های زیرپوشه‌ای معتبر نیست.

## فهرست پروژه‌ها

| پوشه | بازی / مسئله | روش‌های اصلی | نقطه‌ی ورود |
|---|---|---|---|
| [backgammon_dqn](backgammon_dqn/README.md) | تخته‌نرد | Hybrid TD شبیه TD-Gammon و DQN | `main.py` |
| [breakout_dqn](breakout_dqn/README.md) | Breakout | برنامه‌ریزی + ارزش‌گذاری TD و DQN | `main.py` |
| [flappy_dqn](flappy_dqn/README.md) | Flappy Bird | Double / Dueling / n-step / PER DQN | `main.py` |
| [g2048_dqn](g2048_dqn/README.md) | 2048 | n-tuple TD + Expectimax و DQN | `main.py` |
| [lunar_dqn](lunar_dqn/README.md) | Lunar Lander | DQN | `main.py` |
| [pixel_runner_dqn](pixel_runner_dqn/README.md) | Pixel Runner | Double / Dueling / n-step / PER DQN | `main.py` |
| [racer](racer/README.md) | Highway Racer (نسخه‌ی کلاسیک) | DQN مبتنی بر PyTorch | چند اسکریپت مستقل |
| [racer_dqn](racer_dqn/README.md) | Pixel Racer | DQN | `main.py` |
| [snake_dqn](snake_dqn/README.md) | Snake | DQN با action masking | `main.py` |
| [tetris_dqn](tetris_dqn/README.md) | Tetris | afterstate TD + جست‌وجو و DQN | `main.py` |

هر README جزئیات قوانین بازی، فضای مشاهده و عمل، نصب وابستگی‌ها، فرمان‌های آموزش و ارزیابی، تنظیمات و وضعیت تست همان پروژه را توضیح می‌دهد.

## شروع سریع

### ۱. دریافت مخزن

```bash
git clone https://github.com/farahbakhsh3/Games_DQN.git
cd Games_DQN
```

### ۲. ورود به پوشه‌ی یک بازی

برای نمونه:

```bash
cd snake_dqn
```

### ۳. ساخت محیط مجازی و نصب وابستگی‌ها

Python 3.10 تا 3.12 نقطه‌ی شروع مناسبی برای پروژه‌های مبتنی بر TensorFlow است؛ نسخه‌ی دقیق سازگار به نسخه‌ی TensorFlow نصب‌شده و سیستم‌عامل بستگی دارد. هر پروژه فایل `requirements.txt` مستقل دارد.

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

برای خروج از محیط مجازی:

```bash
deactivate
```

**نکته‌ی مهم:** وابستگی‌های همه‌ی بازی‌ها را در یک محیط مشترک نصب نکنید. پروژه‌ی قدیمی `racer` از PyTorch استفاده می‌کند، در حالی که بیشتر پروژه‌های جدیدتر بر TensorFlow بنا شده‌اند. محیط مجازی جداگانه از تداخل نسخه‌ها جلوگیری می‌کند.

### ۴. مشاهده‌ی راهنمای CLI

در پروژه‌هایی که `main.py` دارند:

```bash
python main.py --help
python main.py train --help
python main.py test --help
```

نام و گزینه‌های فرمان‌ها بین بازی‌ها یکسان فرض نشده‌اند. README همان پروژه مرجع فرمان‌های نمونه است.

## چرخه‌ی معمول آزمایش

در بیشتر پروژه‌های دارای CLI، گردش‌کار به شکل زیر است:

1. **Play:** اجرای بازی انسانی برای شناخت کنترل‌ها و قوانین.
2. **Train:** آموزش عامل و ذخیره‌ی checkpoint و لاگ‌ها.
3. **Test:** ارزیابی checkpoint روی episodeها و seedهای مشخص.
4. **Select:** انتخاب checkpoint مناسب از بین checkpointهای یک اجرا، در صورت پشتیبانی پروژه.
5. **Plot:** رسم منحنی‌های آموزش و ارزیابی، در صورت پشتیبانی پروژه.
6. **Tune:** جست‌وجوی محدود هایپرپارامترها، در صورت پشتیبانی پروژه.

نمونه‌ی عمومی (نام گزینه‌ها باید با README پروژه تطبیق داده شود):

```bash
python main.py train --out-dir runs/experiment_01
python main.py test --model runs/experiment_01/best.npz --episodes 50
python main.py select --dir runs/experiment_01 --episodes 50 --metric p10
python main.py plot --run-dir runs/experiment_01
```

در بعضی پروژه‌ها به‌جای `--out-dir` از `--out` استفاده می‌شود و بعضی پروژه‌ها الگوریتم آموزشی جداگانه‌ای مانند `td` یا `ntuple` دارند. فرمان‌های بالا را بدون بررسی به پروژه‌ی دیگر تعمیم ندهید.

## آموزش (Training)

- آموزش معمولاً از طریق `train` انجام می‌شود؛ پروژه‌های دارای روش جایگزین ممکن است `td` یا `ntuple` داشته باشند.
- برای نخستین اجرا، از تعداد قدم/episode کم و یک پوشه‌ی خروجی جدید استفاده کنید تا نصب و مسیر ذخیره‌سازی بررسی شود.
- سپس بودجه‌ی آموزش، تعداد محیط‌های موازی، اندازه‌ی batch، نرخ یادگیری، gamma، n-step و تنظیمات replay را متناسب با پروژه افزایش دهید.
- مقدارهای پیش‌فرض هر پروژه در پیکربندی یادگیری و parser خط فرمان تعریف شده‌اند؛ برای فهرست کامل گزینه‌ها از `--help` استفاده کنید.
- آموزش را با seed ثبت‌شده و پوشه‌ی خروجی مستقل اجرا کنید تا مقایسه‌ی آزمایش‌ها قابل‌ردیابی باشد.

## تست و ارزیابی (Testing & Evaluation)

برای پروژه‌های مبتنی بر `unittest`، از داخل پوشه‌ی پروژه اجرا کنید:

```bash
python -m unittest discover -s tests -t .
```

برخی پروژه‌ها ممکن است تست‌های خود را با همین الگو اجرا کنند، اما دستور و تعداد تست‌ها را در README همان پروژه بررسی کنید.

**تست واحد با ارزیابی عامل یکی نیست:**
- تست‌های واحد صحت قوانین، محیط، replay buffer، checkpoint، trainer و CLI را بررسی می‌کنند.
- فرمان `test` یک مدل آموزش‌دیده را روی چند episode اجرا می‌کند و معیارهای عملکرد را گزارش می‌دهد.
- `--render` (در صورت پشتیبانی) اجرای عامل را در پنجره‌ی گرافیکی نشان می‌دهد و به وابستگی گرافیکی نیاز دارد.

## خروجی‌های معمول آموزش

بسته به پروژه، پوشه‌ی اجرا می‌تواند شامل این موارد باشد:

- `best.npz`: checkpoint برتر طبق ارزیابی دوره‌ای.
- `last.npz`: آخرین checkpoint ذخیره‌شده.
- `ckpt_*.npz`: checkpointهای میانی.
- `train_log.csv` و `eval_log.csv`: لاگ آموزش و ارزیابی.
- `config.json`: پیکربندی آزمایش.

این نام‌ها در همه‌ی پروژه‌ها تضمین‌شده نیستند؛ برای پروژه‌ی قدیمی `racer` فرمت checkpoint برابر `.pt` است و خروجی‌های آن متفاوت‌اند.

## معماری و الگوریتم‌ها

در پروژه‌های DQN ممکن است این مؤلفه‌ها به‌کار رفته باشند:

- **DQN:** تخمین تابع ارزش عمل (Q(s,a)).
- **Double DQN:** کاهش بیش‌برآوردی مقدار Q.
- **Dueling Network:** تفکیک ارزش وضعیت و مزیت عمل.
- **n-step returns:** انتقال سیگنال پاداش در چند گام.
- **Prioritized Experience Replay (PER):** نمونه‌گیری اولویت‌دار از تجربه‌ها.
- **Target network:** پایدارتر کردن هدف‌های یادگیری.
- **Action masking:** حذف عمل‌های غیرمجاز از انتخاب و bootstrap.
- **Hybrid TD / afterstate / n-tuple / Expectimax:** روش‌های تخصصی در بعضی بازی‌ها که الزاماً DQN نیستند.

وجود هر الگوریتم در یک پروژه را از README و کد همان پروژه بررسی کنید؛ این فهرست به معنی استفاده‌ی همه‌ی بازی‌ها از تمام روش‌ها نیست.

## نکات سازگاری و عیب‌یابی

- **TensorFlow:** نسخه‌های TensorFlow پشتیبانی‌شده به Python و سیستم‌عامل وابسته‌اند. اگر نصب با خطای wheel یا نسخه‌ی Python مواجه شد، ابتدا نسخه‌ی Python و نسخه‌ی TensorFlow را با هم تطبیق دهید.
- **GPU:** README بعضی پروژه‌ها اجرای CPU را هدف می‌گیرد. وجود کارت NVIDIA به‌تنهایی به معنی استفاده‌ی TensorFlow از GPU نیست.
- **Pygame:** اجرای آموزش headless و تست واحد ممکن است بدون پنجره‌ی گرافیکی انجام شود؛ برای `play` و `--render` محیط نمایش و نصب pygame لازم است.
- **PyTorch:** فقط پروژه‌ی کلاسیک `racer` در این مجموعه به PyTorch وابسته است.
- **مسیرها:** فرمان‌ها را از پوشه‌ی همان پروژه اجرا کنید تا importها و مسیرهای نسبی درست resolve شوند.
- **checkpoint:** مدل‌های بازی‌های مختلف و حتی روش‌های مختلف در یک بازی الزاماً با هم سازگار نیستند. checkpoint را فقط با همان پروژه و معماری سازنده‌ی آن بارگذاری کنید.

## وضعیت نتایج و بازتولیدپذیری

نتایج گزارش‌شده در READMEهای پروژه‌ها به آزمایش‌های مشخص همان پیاده‌سازی تعلق دارند. آن‌ها را نتیجه‌ی تضمین‌شده روی هر سخت‌افزار یا نسخه‌ی کتابخانه تلقی نکنید. هنگام مقایسه، seed، تعداد episodeها، سقف قدم، نسخه‌ی وابستگی‌ها و تنظیمات ارزیابی را ثابت نگه دارید.

## مجوز

این مخزن تحت مجوز **GNU General Public License v3.0** منتشر شده است. متن کامل در فایل [LICENSE](LICENSE) قرار دارد.
