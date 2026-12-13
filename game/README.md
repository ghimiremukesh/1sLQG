# Hidden goal

The preview supports both roles with the frozen 25-move navigation policies. P1 sees the private goal. P2 uses only the starting state, prior and completed P1 controls. The human score is the negative cost for P1 and the cost for P2. Both players have bounded commands. Clipping can change the LQ guarantees.

From the repository root, use a checkout with the history of the public gh-pages branch available locally. The preparation script reads the pinned version of its stylesheet, replay files and legacy opponent weights and exports the new policy from the experiment archive.

~~~bash
python game/prepare.py runs/game
python -m game.check runs/game
python -m http.server 48431 --bind 127.0.0.1 --directory runs/game
~~~

Visit http://127.0.0.1:48431/ for P2 or add `?role=p1` for P1. The check compares all commands, states and final scores to Python across 36 rounds. It requires Node.js.
