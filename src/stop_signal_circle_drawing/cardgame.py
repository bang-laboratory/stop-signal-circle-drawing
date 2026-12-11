#!/usr/bin/env python3

import datetime
import pathlib
import random
import re
import sys

import polars as pl
from psychopy import core, event, logging, visual
from psychopy.data import (
    ExperimentHandler,
    TrialHandler,
)
from psychopy.hardware.keyboard import Keyboard, KeyPress
from psychopy_dblab_stim import CardStimulus

# local import
from .task import (
    KEY_TTL,
    ask_save_state,
    configure_logging,
    get_info,
    get_key_presses,
    run_goodbye,
    setup_ttl,
)

FPS = 60


class PointerPress:
    name: str
    tDown: float
    rt: float | None
    duration: float | None

    def __init__(
        self,
        name: str,
        tDown: float,
        rt: float | None = None,
        duration: float | None = None,
    ):
        self.name = name
        self.tDown = tDown
        self.rt = rt
        self.duration = duration

    def __repr__(self):
        return f"PointerPress({self.name})"

    def __str__(self):
        return self.name

    def __eq__(self, other):
        return self.name == other

    def __ne__(self, other):
        return self.name != other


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


def reset_mouse_state():
    # the mouse button state is stored as a global variable in the module
    # and updated for example in _onGLFWMouseButton
    event.mouseButtons = [0, 0, 0]


def keypress_to_index(press: KeyPress | PointerPress) -> int:
    if press.name in ["1", "mouse_left", "left"]:
        return 0
    elif press.name in ["2", "mouse_right", "right"]:
        return 1
    else:
        raise KeyError(f"Key not defined {press}")


def run_cardgame_block(
    win: visual.Window,
    clock: core.MonotonicClock,
    keyboard: Keyboard,
    mouse: event.Mouse,
    ttl: ExperimentHandler | None,
    root: pathlib.Path,
    state: dict,
    exp: ExperimentHandler,
):
    cards = CardStimulus(win, 10, (-5, 0), (5, 0))
    cardframes = CardStimulus(win, 10, (-6.5, 1), (6.5, 1))
    print("Card stim initialized")
    points = visual.TextStim(
        win, text="0", pos=(0, 0), height=3, color="grey", name="Points"
    )
    points_accumulator_stim = visual.TextStim(
        win, text="0", pos=(0, -8), height=3, color="white", name="PointsAccumulated"
    )

    trials: TrialHandler = get_condition_block(state, exp)

    order_selection = [
        None,
        (0, 1),
        (1, 0),
    ]  # map from order (1,2) in the csv file to a map between deck and side
    points_accumulated = 0
    for trial in trials:
        clear_keyboard_handle_ttl(keyboard, ttl)
        reset_mouse_state()
        this_order = order_selection[trial["order"]]
        card_backs = ("stimulus/" + trial["opt1"], "stimulus/" + trial["opt2"])
        values = ("stimulus/" + trial["opt1_out"], "stimulus/" + trial["opt2_out"])

        cards.update_images(card_backs[this_order[0]], card_backs[this_order[1]])
        trials.addData("time_show_start_trial", clock.getTime())
        key = show_cards_wait_input(
            win, cards, points_accumulator_stim, mouse, keyboard, ttl
        )
        option_idx_pressed = keypress_to_index(key)
        # print(
        #     f"selected {['left', 'right'][option_idx_pressed]} side with button: {key}"
        # )

        trials.addData("key", key.name)
        trials.addData("time_click_response", key.tDown)

        points.text = trial["diff"]

        if trial["correctopt"] == 3:  # 3 means tied
            points.color = "white"
            trials.addData("response_feedback", "tied")
        elif option_idx_pressed == this_order[int(trial["correctopt"] - 1)]:
            points.color = "green"
            points_accumulated += trial["diff"]
            trials.addData("response_feedback", "win")
        else:
            points.color = "red"
            points_accumulated -= trial["diff"]
            trials.addData("response_feedback", "loss")

        show_cards_wait(
            win,
            trials,
            clock,
            keyboard,
            ttl,
            mouse,
            cards,
            cardframes,
            points,
            str(points_accumulated),
            points_accumulator_stim,
            card_backs,
            values,
            this_order,
            option_idx_pressed,
            0.5 + random.expovariate(1 / 0.5),
            0.5 + random.expovariate(1 / 0.5),
            0.5 + random.expovariate(1 / 0.5),
        )

        exp.nextEntry()

    run_goodbye(win, keyboard, mouse, ttl, state)
    ask_save_state(root / "cardgame_state.json", state, trials)


def clear_keyboard_handle_ttl(keyboard: Keyboard, ttl: ExperimentHandler | None):
    for key in keyboard.getKeys(waitRelease=False):
        if key == KEY_TTL and ttl is not None:
            ttl.addData("stamp", key.rt)
            ttl.nextEntry()
        if key == "escape":
            raise KeyboardInterrupt


def show_cards_wait(
    win: visual.Window,
    trials: TrialHandler,
    clock: core.MonotonicClock,
    keyboard: Keyboard,
    ttl: ExperimentHandler | None,
    mouse: event.Mouse,
    cards: CardStimulus,
    cardframes: CardStimulus,
    points: visual.TextStim,
    points_accumulated: str,
    points_accumulator_stim: visual.TextStim,
    card_backs: tuple,
    values: tuple,
    this_order: tuple,
    option_idx_pressed: int,
    time1: float,
    time2: float,
    time3: float,
):
    # highlight selected side
    if option_idx_pressed == 0:
        cardframe = cardframes.left_stim
        selected_card = cards.left_stim
        non_selected_card = cards.right_stim
    else:
        cardframe = cardframes.right_stim
        selected_card = cards.right_stim
        non_selected_card = cards.left_stim
    cardframe.setImage(card_backs[this_order[option_idx_pressed]])

    # cards.update_images(values[this_order[0]], values[this_order[1]])

    for _ in range(int(FPS * time1)):
        cardframe.draw()
        cards.draw()
        points_accumulator_stim.draw()
        _ = get_key_presses(keyboard, ttl)
        win.flip()

    selected_card.setImage(values[this_order[option_idx_pressed]])

    trials.addData("time_show_selected", clock.getTime())
    for _ in range(int(FPS * time2)):
        cardframe.draw()
        cards.draw()
        points_accumulator_stim.draw()
        _ = get_key_presses(keyboard, ttl)
        win.flip()

    points_accumulator_stim.text = points_accumulated
    non_selected_card.setImage(values[this_order[1 - option_idx_pressed]])
    trials.addData("time_show_feedback", clock.getTime())

    while True:
        cardframe.draw()
        cards.draw()
        points.draw()
        points_accumulator_stim.draw()
        win.flip()

        if len(list(get_key_presses(keyboard, ttl))) > 0:
            break
        if get_mouse_press(mouse, cards) is not None:
            break

    trials.addData("time_click_next_trial", clock.getTime())
    wait_blank_screen(win, keyboard, ttl, mouse, cards, time3)

    trials.addData("jitter_time_1", time1)
    trials.addData("jitter_time_2", time2)
    trials.addData("jitter_time_3", time3)


def wait_blank_screen(
    win: visual.Window,
    keyboard: Keyboard,
    ttl: ExperimentHandler | None,
    mouse: event.Mouse,
    cards: CardStimulus,
    time: float,
):
    for _ in range(int(FPS * time)):
        if len(list(get_key_presses(keyboard, ttl))) > 0:
            break
        if get_mouse_press(mouse, cards) is not None:
            break
        win.flip()


def show_cards_wait_input(
    win: visual.Window,
    cards: CardStimulus,
    points_accumulator_stim: visual.TextStim,
    mouse: event.Mouse,
    keyboard: Keyboard,
    ttl: ExperimentHandler | None,
) -> KeyPress | PointerPress:
    # TODO: don't hardcode keys 1 and 2
    # TODO: investigate mouse "reaction time" clock vs reset time etc
    # for frame in range(FPS * timeout):
    while True:
        cards.draw()
        points_accumulator_stim.draw()
        win.flip()
        for key in get_key_presses(keyboard, ttl):
            if key == "1":
                return key
            elif key == "2":
                return key
            else:
                print(f"Unknown key: {key}")
        if (pointerpress := get_mouse_press(mouse, cards)) is not None and (
            pointerpress.name in ("mouse_left", "mouse_right")
        ):
            return pointerpress


def get_mouse_press(mouse: event.Mouse, cards: CardStimulus) -> PointerPress | None:
    for button_pressed, time in zip(*mouse.getPressed(getTime=True)):
        if button_pressed:
            if cards.left_stim.contains(mouse):
                return PointerPress("mouse_left", tDown=time)
            elif cards.right_stim.contains(mouse):
                return PointerPress("mouse_right", tDown=time)
            else:
                return PointerPress("mouse", tDown=time)


def parse_condition_csv(f: pathlib.Path) -> list[dict]:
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
    exp: ExperimentHandler,
    block_source: str = "blocklist_2023master",  # TODO get more blocks?
    mapping_source: str = "blocks_online.csv",
) -> TrialHandler:
    folder = pathlib.Path() / "stimulus" / "conditions" / block_source
    available_blocks = [
        path
        for path in folder.iterdir()
        if re.search("^block[0-9]+.csv$", path.name) is not None
        and path.name not in state["completed_blocks"]
    ]
    block = random.sample(available_blocks, 1)[0]
    trial_list = parse_condition_csv(block)
    card_back_mapping = get_card_backs(folder / mapping_source, block.name)
    assert len(card_back_mapping) == 1
    trial_list = [{**x, **card_back_mapping[0]} for x in trial_list]

    trials = TrialHandler(
        trial_list,
        nReps=1,
        method="sequential",  # card sequences are pregenerated and RF - both human and in silico models - are highly path-dependent
    )
    exp.addLoop(trials)
    exp.extraInfo = {
        **exp.extraInfo,
        "block": block.name,
        "block_source": block_source,
        "mapping_source": mapping_source,
    }
    return trials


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
    mouse = event.Mouse(win=win, visible=True, newPos=(0, 0))
    print("event.Mouse initialized")
    keyboard = Keyboard()
    print("Keyboard initialized")
    clock = logging.defaultClock
    print("Clock initialized")

    start_timestamp = datetime.datetime.now().isoformat()
    ttl = setup_ttl(state, root, start_timestamp, task="cardgame")
    print("ttl initialized")

    exp = ExperimentHandler(
        dataFileName=root
        / "logs"
        / "cardgame_{patient}_{datetime}.csv".format(
            patient=state["patient"], datetime=start_timestamp
        ),
        savePickle=False,
        saveWideText=False,
        name="cardgame",
        extraInfo=state,
    )
    print("Experiment data initialized")

    try:
        # run_intro(win, keyboard, mouse, ttl, state, message)
        run_cardgame_block(win, clock, keyboard, mouse, ttl, root, state, exp)
    except Exception as e:
        logger.exception("Critical error")
    finally:
        exp.saveAsWideText(exp.dataFileName, fileCollisionMethod="overwrite")
        if ttl is not None:
            ttl.saveAsWideText(ttl.dataFileName, fileCollisionMethod="overwrite")
        exp.close()
        win.close()


logger = configure_logging(__name__)
if __name__ == "__main__":
    main()
