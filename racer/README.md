# Highway racer (pixel pseudo-3D) + DQN

    pip install numpy pygame torch matplotlib

    python racer_play.py                       # play: arrows steer, SPACE gas, DOWN brake
    python train.py --episodes 400 --out runs/base
    python select_best.py runs/base            # picks best checkpoint -> runs/base/best.pt
    python test.py runs/base/best.pt --render  # watch the agent
    python tune.py --trials 8 --episodes 120   # hyper-parameter search
    python plot.py runs/base --out curves.png

Actions (9): NOOP, GAS, RIGHT, LEFT, BRAKE, BRAKE+RIGHT, BRAKE+LEFT, RIGHT+GAS, LEFT+GAS.
Crash = speed drop (not game over). Quota 200 cars on day 1, 300 later; cars overtaking you add to it.
Day cycle: day -> dusk -> night -> dawn; from day 2 random fog or snow.
Game over when a day ends before the quota is reached.
