# Pixel Runner + DQN (TensorFlow, فقط CPU)

بازی دونده‌ی بی‌پایان با pygame، به‌همراه یک عامل **Double / Dueling / n-step / Prioritized DQN**
که با TensorFlow (آخرین نسخه) و فقط روی CPU آموزش می‌بینه. کل پروژه شیءگرا و ماژولاره: **هر کلاس در ماژول خودش**.

## نصب

هر نسخه‌ی پایتونی که TensorFlow پشتیبانی کنه (۳.۹ تا ۳.۱۲ انتخاب مطمئنیه) و آخرین نسخه‌ی TensorFlow کافیه.
پروژه **فقط روی CPU** اجرا می‌شه و نیازی به CUDA یا کارت گرافیک نیست.

```
python -m venv .venv
.venv\Scripts\activate          (ویندوز؛ روی لینوکس/مک: source .venv/bin/activate)
pip install -r requirements.txt
```

روی ویندوز، نسخه‌های جدید TensorFlow بدون GPU کار می‌کنن، پس همین `tensorflow` معمولی درسته.
روی لینوکس می‌تونی به‌جاش `tensorflow-cpu` (سبک‌تر) نصب کنی.

## دستورها

همه از `main.py` اجرا می‌شن. `python main.py <دستور> -h` همه‌ی پارامترها رو نشون می‌ده.

| دستور    | کار                                                                                     |
|----------|-----------------------------------------------------------------------------------------|
| `play`   | خودت بازی کن (`Space`/`↑` پرش، `↓` خم‌شدن، `Esc` خروج). بدون آرگومان هم همین اجرا می‌شه |
| `train`  | آموزش عامل (ارزیابی دوره‌ای، چک‌پوینت، `best.npz`، لاگ CSV، `--resume`)                  |
| `test`   | ارزیابی یک وزن روی seedهای ثابت؛ با `--render` بازی‌کردنش رو می‌بینی                      |
| `select` | همه‌ی چک‌پوینت‌های یک اجرا رو روی seedهای جدید می‌سنجه و بهترین رو کپی می‌کنه             |
| `tune`   | جستجوی تصادفی هایپرپارامتر با آموزش‌های کوتاه                                            |
| `plot`   | نمودار آموزش، ارزیابی و loss از لاگ‌های CSV                                              |

### نمونه‌ها

```
# تست کوتاه برای اطمینان از سالم‌بودن نصب (چند دقیقه)
python main.py train --out-dir runs/test --steps 50000 --learning-starts 5000 --eval-every 10000

# آموزش اصلی
python main.py train --out-dir runs/best --threads 4 --num-envs 8 \
       --steps 2000000 --n-step 3 --batch-size 256 --utd 0.25 --target-score 8000

# نسخه‌ی سریع‌تر برای CPU ضعیف
python main.py train --out-dir runs/fast --threads 4 --steps 1000000 \
       --utd 0.125 --no-per --eps-decay-steps 200000 --target-score 8000

# ادامه‌ی آموزش
python main.py train --out-dir runs/best --resume runs/best/last.npz

# انتخاب پایدارترین چک‌پوینت (p10 = کیفیت در بدترین ۱۰٪ بازی‌ها)
python main.py select --dir runs/best --metric p10

# تماشا و ارزیابی
python main.py test --model runs/best/best.npz --render
python main.py test --model best_selected.npz --episodes 50 --csv results.csv

# جستجوی هایپرپارامتر و نمودار
python main.py tune --trials 8 --trial-steps 300000
python main.py plot --run-dir runs/best
```

## ساختار پروژه

```
main.py                 نقطه‌ی ورود
cli/                    خط فرمان (الگوی Command؛ هر زیردستور یک کلاس)
  parser.py             CliParser          ساخت argparse و اجرای دستور
  base.py               Command            کلاس پایه‌ی انتزاعی دستورها
  train_command.py      TrainCommand       train
  evaluate_command.py   EvaluateCommand    test
  select_command.py     SelectCommand      select
  tune_command.py       TuneCommand        tune
  plot_command.py       PlotCommand        plot
  play_command.py       PlayCommand        play
  toggle_action.py      ToggleAction       جفت --flag / --no-flag
runner/                 بازی و محیط RL (بدون نیاز به pygame، به‌جز رسم‌کردن)
  world.py              GameWorld          وضعیت کامل بازی (headless)
  player.py             Player             فیزیک پرش و hit-box
  obstacle.py           Obstacle           یک مانع
  obstacle_kind.py      ObstacleKind       مشخصات خانواده‌ی موانع
  spawner.py            ObstacleSpawner    زمان و نوع ظهور موانع
  scenery.py            Scenery            ابر و دست‌انداز زمین
  cloud.py              Cloud
  hitbox.py             HitBox
  frame_result.py       FrameResult
  highscore.py          HighScoreStore     ذخیره‌ی رکورد
  env.py                RunnerEnv          محیط شبیه Gym
  env_config.py         EnvConfig          پیکربندی محیط
  reward.py             RewardConfig       پاداش‌ها
  observation.py        ObservationBuilder بردار مشاهده‌ی ۱۵تایی
  action.py             Action             سه اکشن: دویدن / پرش / خم‌شدن
  game.py               HumanGame          نسخه‌ی قابل‌بازی (pygame)
  renderer.py           Renderer           رسم (pygame)
  sprites.py            SpriteFactory      ساخت اسپرایت‌ها
  sprite_set.py         SpriteSet
  hud.py                Hud
  window_closed.py      WindowClosed
rl/                     یادگیری تقویتی
  q_agent.py            QAgent             واسط عامل (Trainer/Evaluator فقط به این وابسته‌ان)
  agent.py              DQNAgent           پیاده‌سازی TensorFlow
  network.py            QNetwork           شبکه‌ی Q با head دوئلینگ
  network_spec.py       NetworkSpec        مشخصات شبکه (داخل هر چک‌پوینت ذخیره می‌شه)
  trainer.py            Trainer            حلقه‌ی آموزش
  evaluator.py          Evaluator          اجرای بازی‌ها و گزارش نتیجه
  replay_buffer.py      ReplayBuffer       بافر با PER اختیاری
  sum_tree.py           SumTree
  nstep.py              NStepAccumulator
  transition.py         Transition
  batch.py              Batch
  schedules.py          LinearSchedule     epsilon / lr / beta
  config.py             TrainConfig        همه‌ی هایپرپارامترها (پیش‌فرض CLI از اینجاست)
  checkpoint.py         Checkpoint         خواندن/نوشتن .npz
  checkpoint_meta.py    CheckpointMeta
  selector.py           CheckpointSelector
  tuner.py              HyperparameterTuner
  plotter.py            LearningCurvePlotter
  viewer.py             AgentViewer        تماشای عامل (pygame)
  tf_runtime.py         TFRuntime          تنظیم CPU/نخ/seed
  csv_log.py, eval_summary.py, episode_result.py, learn_result.py, train_result.py
tests/                  تست‌های واحد (بدون نیاز به TensorFlow و pygame)
```

## تست

```
python -m unittest discover -s tests -t .
```

تست‌ها بدون TensorFlow و pygame اجرا می‌شن: محیط با اثرانگشت بازی اصلیِ تک‌فایلی مقایسه می‌شه،
و حلقه‌ی آموزش، بافر، چک‌پوینت و CLI با عامل ساختگی چک می‌شن.

## الگوریتم

Double DQN، شبکه‌ی Dueling، بازده n-step (پیش‌فرض ۳)، بافر اولویت‌دار (PER)، به‌روزرسانی نرم شبکه‌ی هدف،
کاهش خطی learning rate، Huber loss و برش گرادیان. همه با `--no-per`، `--no-double`، `--no-dueling` و غیره قابل خاموش‌کردنن.

## نکات

* **خروجی هر آموزش:** `best.npz` (بهترین ارزیابی)، `last.npz`، `ckpt_*.npz`، `train_log.csv`، `eval_log.csv`، `config.json`.
* **`--resume`:** فقط وزن‌ها و شماره‌ی قدم برگردونده می‌شه؛ حالت optimizer از صفر شروع می‌شه.
* **سقف ارزیابی:** مدل خوب به سقف قدم‌ها می‌رسه و امتیازها یکی می‌شن؛ برای توقف زودهنگام `--target-score` بذار.
* **سرعت:** ستون `st/s` تو لاگ آموزش سرعت رو نشون می‌ده. `--threads` تعداد هسته‌های TensorFlow رو تعیین می‌کنه؛
  عدد کم (۲ تا ۴) معمولاً بهتره چون بقیه‌ی هسته‌ها صرف شبیه‌سازی بازی می‌شن. اگه کنده، `--utd 0.125` یا `--no-per` رو امتحان کن.
