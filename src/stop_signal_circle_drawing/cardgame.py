#!/usr/bin/env python3

import datetime
import pathlib
import random
import sys

import numpy as np
import polars as pl
from psychopy import core, logging, monitors, visual
from psychopy.data import (
    ExperimentHandler,
    TrialHandler,
    TrialHandlerExt,
    createFactorialTrialList,
)
from psychopy.event import Mouse
from psychopy.gui.qtgui import Dlg
from psychopy.hardware.keyboard import Keyboard, KeyPress
from psychopy_dblab_stim import CardStimulus

# local import
from .task import (
    KEY_TTL,
    ask_save_state,
    get_info,
    get_key_presses,
    run_goodbye,
    setup_ttl,
)

FPS = 60
TIMEOUT = 4


"""From Wanjun's paper

* Value distributions for each option type

We used beta distributions for option values because Poker card numbers are
bounded between 1 and 13. These values are generated using ‘betarnd’ function in
MATLAB using Equation 7. And then round to the nearest integer. The parameter A
and B for beta functions is derived using Equation 8 & Equation 9 (same as
equation 16 &17 in the main text). The parameter m is set to 7/12 for high
distributions and 5/12 for low distributions. The parameter var is set to 0.04
for broad distributions and 0.01 for narrow distributions. Based on the above
setting, the A and B parameters for the first four value distributions used in
the magnitude learning task in this study are: 1) broad-high (BH): A=2.9612,
B=2.1152; 2) broad-low (BL): A=2.1152, B=2.9612;3) narrow-high (NH): A=13.5949,
B=9.7106;4) narrow-low (NL): A=9.7106, B= 13.5949

(For the bimodal distribution, they are drawn from a very high (m=9/12) and a
very low (m=3/12) with a very low variance (var=0.005). For the very high
distribution A=27.3750, B=9.1250; for the very low distribution A=9.1250,
B=27.3750. The bimodal-high (BiH) is 1/3 probability of the very low
distribution 2/3 of the very high distribution; while the bimodal-low (BiL) is
2/3 probability of the very low distribution 1/3 of the very high distribution)

"""


def run_cardgame_trial(
    win: visual.Window,
    clock: core.Clock,
    cards: CardStimulus,
    keyboard: Keyboard,
    points: visual.TextStim,
    exp: ExperimentHandler,
    ttl: ExperimentHandler | None,
    trials: TrialHandler,
):
    order_selection = [
        None,
        (0, 1),
        (1, 0),
    ]  # map from order (1,2) in the csv file to a map between deck and side
    for trial in trials:
        clear_keyboard_handle_ttl(keyboard, ttl)
        this_order = order_selection[trial["order"]]
        card_backs = ("stimulus/" + trial["opt1"], "stimulus/" + trial["opt2"])
        correct_key = ["1", "2"][this_order[int(trial["correctopt"]) - 1]]
        values = ("stimulus/" + trial["opt1_out"], "stimulus/" + trial["opt2_out"])

        cards.update_images(card_backs[this_order[0]], card_backs[this_order[1]])
        key = show_cards_wait_input(win, cards, TIMEOUT, keyboard, ttl)
        if key is not None:
            trials.addData("key", key.name)
            trials.addData("rt", key.rt)
        else:  # timeout
            trials.addData("key", "")
            trials.addData("rt", TIMEOUT)
            exp.nextEntry()
            show_timeout(win, points, keyboard, ttl)
            continue

        # wait_blank_screen(win, 0.3)

        cards.update_images(values[this_order[0]], values[this_order[1]])
        points.text = trial["diff"]

        # TODO: handle timeout
        if key == correct_key:
            points.color = "green"
        else:
            points.color = "red"

        # TODO: show card back or other frame with selected card
        show_cards_wait(win, cards, points, 1, 1)

        # TODO: clock timings for timeline construction of lab data
        exp.nextEntry()


def show_timeout(
    win: visual.Window,
    points: visual.TextStim,
    keyboard: Keyboard,
    ttl: ExperimentHandler | None,
):
    points.text = "Too slow\n\nPress to continue"
    points.color = "white"
    # TODO: touchpad tap?
    while len(list(get_key_presses(keyboard, ttl))) == 0:
        points.draw()
        win.flip()


def clear_keyboard_handle_ttl(keyboard: Keyboard, ttl: ExperimentHandler | None):
    for key in keyboard.getKeys(waitRelease=False):
        if key == KEY_TTL and ttl is not None:
            ttl.addData("stamp", key.rt)
            ttl.nextEntry()
        if key == "escape":
            raise KeyboardInterrupt


def show_cards_wait(
    win: visual.Window,
    cards: CardStimulus,
    points: visual.TextStim,
    time1: float,
    time2: float,
):
    # FIXME: if this is really long, it should handle ttl and escape key
    assert time1 < 2 and time2 < 2
    for frame in range(int(FPS * time1)):
        cards.draw()
        win.flip()
    for frame in range(int(FPS * time2)):
        cards.draw()
        points.draw()
        win.flip()


def wait_blank_screen(win: visual.Window, time: float):
    # FIXME: if this is really long, it should handle ttl and escape key
    assert time < 2
    for frame in range(int(FPS * time)):
        win.flip()


def show_cards_wait_input(
    win: visual.Window,
    cards: CardStimulus,
    timeout: int,
    keyboard: Keyboard,
    ttl: ExperimentHandler | None,
) -> KeyPress | None:
    # TODO: don't hardcode 1 and 2
    # TODO: mouse/touchpad input
    for frame in range(FPS * timeout):
        cards.draw()
        win.flip()
        for key in get_key_presses(keyboard, ttl):
            if key == "1":
                return key
            elif key == "2":
                return key
            else:
                print(f"Unknown key: {key}")
    return None


def parse_condition_csv(f: pathlib.Path) -> dict:
    data = pl.read_csv(f)
    return data.to_dicts()


def get_card_backs(f: pathlib.Path, blockid: str) -> list[dict[str, str]]:
    data = pl.read_csv(f)
    return (
        data.filter(pl.col("blockn").str.contains(blockid))
        .select("opt1", "opt2")
        .to_dicts()
    )


def get_condition_block(
    state: dict,
    block_source: str = "blocklist_2023master",  # TODO get 20-trial versions?
    mapping_source: str = "blocks_online.csv",
) -> TrialHandler:
    folder = pathlib.Path() / "stimulus" / "conditions" / block_source
    block = "block1"  # TODO block selection?
    trial_list = parse_condition_csv(
        folder / f"{block}.csv",
    )
    card_back_mapping = get_card_backs(folder / mapping_source, block)
    assert len(card_back_mapping) == 1
    trial_list = [{**x, **card_back_mapping[0]} for x in trial_list]
    return TrialHandler(trial_list, nReps=1, extraInfo={"block": block, **state})


def main():
    root = pathlib.Path(sys.argv[0]).parent.parent.parent
    state_path = root / "cardgame_state.json"
    state = get_info(state_path)
    print(f"Got state {state}")

    win = visual.Window(
        # FIXME screen settings
        # size=ExperimentSettings.screen["resolution"],
        # screen=ExperimentSettings.screen["screen"],
        size=[1920, 1200],
        #
        fullscr=True,
        waitBlanking=False,
        monitor="default",
        units="deg",
        checkTiming=False,
        color="black",
    )
    win.flip()
    print("Window initialized")
    mouse = Mouse(win=win, visible=True, newPos=(0, 0))
    print("Mouse initialized")
    keyboard = Keyboard()
    print("Keyboard initialized")
    clock = core.Clock()
    print("Clock initialized")
    cards = CardStimulus(win, 10, 10)
    # circle = DrawingCircle(
    #     win,
    #     mouse,
    #     clock,
    #     # pre-allocate np.ndarrays for the mouse positions across all frames
    #     max_drawing_segments=100,
    #     max_drawing_samples=FPS * 100,  # TODO: bigger buffer?
    #     backgroundColor="black",
    # )
    print("Card stim initialized")
    message = visual.TextStim(
        win,
        text="",
        pos=(0, 0),
        height=2,
        color="white",
        wrapWidth=34,
        alignText="left",
        anchorHoriz="center",
    )
    print("Text stim initialized")
    start_timestamp = datetime.datetime.now().isoformat()
    ttl = setup_ttl(state, root, start_timestamp, task="cardgame")

    points = visual.TextStim(
        win, text="0", pos=(0, 0), height=3, color="grey", name="Points"
    )

    print("ttl initialized")

    exp = ExperimentHandler(
        dataFileName=root
        / "logs"
        / "cardgame_{patient}_{datetime}.csv".format(
            patient=state["patient"], datetime=start_timestamp
        ),
        savePickle=False,
        saveWideText=False,
        name="Cardgame",
        extraInfo=state,
    )

    task_trials: TrialHandler = get_condition_block(state)
    exp.addLoop(task_trials)

    # block_list = createFactorialTrialList(
    #     {"mean_1": [6, 8], "variance_1": [1, 2], "mean_2": [6, 8], "variance_2": [1, 2]}
    # )
    # block_list = list(
    #     filter(
    #         lambda block: (
    #             block["mean_1"] <= block["mean_2"]
    #             and not (
    #                 block["mean_1"] == block["mean_2"]
    #                 and block["variance_1"] == block["variance_2"]
    #             )
    #         ),
    #         block_list,
    #     )
    # )
    # block_list: list[dict[str, str | int]] = [
    #     {"mean_1": 6, "mean_2": 6, "variance_1": 1, "variance_2": 2},
    #     # {"mean_1": 6, "mean_2": 6, "variance_1": 2, "variance_2": 1},
    #     {"mean_1": 6, "mean_2": 8, "variance_1": 1, "variance_2": 1},
    #     {"mean_1": 6, "mean_2": 8, "variance_1": 1, "variance_2": 2},
    #     {"mean_1": 6, "mean_2": 8, "variance_1": 2, "variance_2": 1},
    #     {"mean_1": 6, "mean_2": 8, "variance_1": 2, "variance_2": 2},
    #     {"mean_1": 8, "mean_2": 8, "variance_1": 1, "variance_2": 2},
    #     # {"mean_1": 8, "mean_2": 8, "variance_1": 2, "variance_2": 1},
    # ]

    # card_backs = ["cover" + str(i) for i in range(1, 33)]
    # card_colors = ["S", "H", "C", "D"]

    # # sample covers without replacement
    # random.shuffle(card_backs)

    # for i, block in enumerate(block_list):
    #     block_list[i]["left_cover"] = card_backs.pop()
    #     block_list[i]["right_cover"] = card_backs.pop()

    # blocks = TrialHandler(block_list, 1)

    print("Experiment data initialized")
    try:
        # run_intro(win, keyboard, mouse, ttl, state, message)
        run_cardgame_trial(
            win,
            clock,
            cards,
            keyboard,
            points,
            exp,
            ttl,
            task_trials,
        )
        run_goodbye(win, keyboard, mouse, ttl, state)
        ask_save_state(state_path, state)
    except Exception as e:
        print(e)
    finally:
        exp.saveAsWideText(exp.dataFileName, fileCollisionMethod="overwrite")
        if ttl is not None:
            ttl.saveAsWideText(ttl.dataFileName, fileCollisionMethod="overwrite")
        win.close()
        exp.close()


if __name__ == "__main__":
    main()
