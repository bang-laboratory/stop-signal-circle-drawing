# /bin/env python3

"""
On linux, set the wacom tablet to use the appropriate screen
xsetwacom --set 'Wacom Intuos S Pen stylus' MapToOutput DP-3-3

On linux, requires giving "realtime" permissions to the python binary
set_cap sys_cap_nice+ep /usr/bin/python
"""

import colorsys
import datetime
import json
import logging
import pathlib
import random
import sys
from typing import Callable, Generator, Union

import psychopy.logging as psychopy_logging


class PsychopyLoggerStdlibTarget:
    """Looks like a psychopy LogFile to psychopy's root logger,
    but forwards each entry into standard logging instead."""

    level = psychopy_logging.DEBUG
    stream = None  # psychopy's flush() checks this attribute; None is fine

    def __init__(self, std_logger: logging.Logger):
        self.std_logger = std_logger

    def write(self, txt: str):
        line = txt.rstrip("\n")
        if not line:
            return
        _, levelname, message = line.split("\t", 2)
        level = psychopy_logging._levelNames.get(levelname, psychopy_logging.INFO)
        self.std_logger.log(level, message)


def configure_logging(name: str) -> logging.Logger:
    pathlib.Path("logs").mkdir(exist_ok=True)
    pathlib.Path("data").mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter("%(asctime)s - %(levelname)5s - %(name)s - %(message)s")

    fh = logging.FileHandler(f"logs/{name}_{ts}.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root_logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.DEBUG)
    sh.setFormatter(fmt)
    root_logger.addHandler(sh)

    logger = logging.getLogger(name)

    # route psychopy's output into this logger
    psychopy_logging.root.addTarget(PsychopyLoggerStdlibTarget(logger))
    psychopy_logging.console.setLevel(
        psychopy_logging.CRITICAL
    )  # silence its stdout spam

    return logger


logger = configure_logging(__name__)


import numpy as np
import scipy
from psychopy import core, monitors, visual
from psychopy.data import (
    ExperimentHandler,
    TrialHandler,
    TrialHandlerExt,
    createFactorialTrialList,
)
from psychopy.event import Mouse
from psychopy.gui.qtgui import Dlg
from psychopy.hardware.keyboard import Keyboard, KeyPress
from psychopy_dblab_stim import DrawingCircle, WacomPen, serialise_segment_list

from .colors import hex_to_psychopy_rgb, interpolate_color

FPS = 60
KEY_LEFT = ["left", "1", "z"]
KEY_RIGHT = ["right", "2", "x"]
KEY_TTL = "t"


COLORS = {
    # "points_green": "green",
    # "points_red": "red",
    # "points_gray": "gray",
    # "points_yellow": "yellow",
    # Colors from Vejdirektoratet:
    "circle_green": "#05ab66",
    "circle_red": "#e1654a",
    "circle_gray": "#c6c6c6",
}


def check_exit(keyboard: Keyboard, ttl: ExperimentHandler | None):
    # logger.info(f"Checking for keypresses: {keyboard}")
    for key in keyboard.getKeys(waitRelease=False):
        logger.debug(f"Keypress: {key}")
        if key == KEY_TTL and ttl is not None:
            ttl.addData("stamp", key.tDown)
            ttl.nextEntry()
        if key == "escape":
            raise KeyboardInterrupt


def get_key_presses(
    keyboard: Keyboard, ttl: ExperimentHandler | None
) -> Generator[KeyPress, None, None]:
    # logger.info(f"Checking for keypresses: {keyboard}")
    for key in keyboard.getKeys(waitRelease=False):
        logger.debug(f"Keypress: {key}")
        if key == KEY_TTL and ttl is not None:
            ttl.addData("stamp", key.tDown)
            ttl.nextEntry()
        elif key == "escape":
            raise KeyboardInterrupt
        else:
            yield key


# def get_points(state: str, direction: str, rotations: list[np.array]) -> float:
#     PENALTY_CONSTANT = -1  # points per rotation

#     if state == "go":
#         return (
#             sum(
#                 np.maximum(x, 0) if direction == ">>" else np.maximum(-x, 0)
#                 for x in rotations
#             )
#             * 10
#         )
#     elif state == "stop":
#         return sum(abs(segment) * PENALTY_CONSTANT for segment in rotations) * 10


def run_circledrawing_stopsignal_blocks(
    win: visual.Window,
    clock: core.Clock,
    circle: DrawingCircle,
    keyboard: Keyboard,
    sign_this: visual.ImageStim,
    message: visual.TextStim,
    mouse: Mouse,
    wacom: WacomPen,
    # sign_next: visual.ImageStim,
    exp: ExperimentHandler,
    ttl: ExperimentHandler | None,
    trial_list: list[dict],
    blocks: TrialHandler,
):
    for block_id, block in enumerate(blocks):
        task_trials = TrialHandlerExt(
            trialList=trial_list,
            nReps=1,
            method="fullRandom",
        )

        # guarantee gaps between rares of at least 2 via rejection sampling
        resample_trials_constraint(task_trials, block_ok_rare_gap)

        exp.addLoop(task_trials)
        run_circledrawing_stopsignal_trials(
            win,
            clock,
            circle,
            keyboard,
            wacom,
            sign_this,
            # sign_next,
            exp,
            ttl,
            task_trials,
            block_id,
        )

        if not blocks.thisN == (blocks.nTotal - 1):  # in last block
            show_instructions(
                win,
                message,
                keyboard,
                ttl,
                mouse,
                f"Færdig med {blocks.thisN + 1} ud af {blocks.nTotal} ture.\nHold en kort pause.\n\nBrug {peek_next_trial(blocks)['hand']} hånd.",
                min_wait=10 * FPS,
                wait_over_message="\n\nTryk når du vil tegne igen.",
            )


def run_circledrawing_stopsignal_trials(
    win: visual.Window,
    clock: core.Clock,
    circle: DrawingCircle,
    keyboard: Keyboard,
    wacom: WacomPen,
    sign_this: visual.ImageStim,
    # sign_next: visual.ImageStim,
    exp: ExperimentHandler,
    ttl: ExperimentHandler | None,
    trials: TrialHandler,
    block_id: int,
    # fixation_time=1,
    # move_time: tuple[float, float] = (3, 5),
    # stop_time: tuple[float, float] = (1, 2),
):
    # TODO future questions for authors
    # - can we see script
    # - timings
    # - whats the reason for switching directions

    # initial state
    current_state = "counterclockwise"
    last_moving_state = "counterclockwise"

    first_trial = peek_next_trial(trials)
    assert first_trial is not None
    next_state = calc_next_state(
        current_state, last_moving_state, first_trial["trialtype"]
    )
    sign_this.image = pathlib.Path("stimulus") / "roadsigns" / f"{current_state}.png"
    # sign_next.image = pathlib.Path("stimulus") / "roadsigns" / f"{next_state}.png"
    circle.reset_drawing(reset_touch=True)

    interpolation_time = 0.5

    ##############
    # initial "go" signal pre-trial
    circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_green"])
    wait_time = calc_wait_time(
        {"timetype": "common"}
    )  # move_time[0] + np.random.exponential(scale=move_time[1] - move_time[0])

    # wait for first input
    while not circle.has_drawing_samples():
        circle.draw()
        sign_this.draw()
        win.flip()
        check_exit(keyboard, ttl)
    for frame, interp_color in zip(
        range(int(FPS * interpolation_time)),
        interpolate_color(
            COLORS["circle_green"],
            COLORS["circle_gray"],
            int(FPS * interpolation_time),
        ),
    ):
        circle.outer_circle.color = interp_color
        circle.draw()
        sign_this.draw()
        win.flip()
        check_exit(keyboard, ttl)

    circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_gray"])
    for _ in range(int(FPS * (wait_time - interpolation_time))):
        circle.draw()
        sign_this.draw()
        win.flip()
        check_exit(keyboard, ttl)

    # logger.info(list(circle.count_rotations()))
    #
    # pre_round_points += get_points(
    #     current_state, current_direction, circle.count_rotations()
    # )

    current_state = next_state

    #############
    # each trial is either a "stop" or "go" signal + a variable time gray "continue" period
    for trial in trials:
        wait_time = calc_wait_time(trial)
        next_state = calc_next_state(
            current_state, last_moving_state, trial["trialtype"]
        )
        # pre_cue = calc_precue(
        #     current_state, next_state, last_moving_state, trial["precue"]
        # )
        logger.info(
            f"Trial: {current_state=}, {trial['trialtype']=}, {trial['timetype']=}, {next_state=}"
        )
        sign_this.image = (
            pathlib.Path("stimulus") / "roadsigns" / f"{current_state}.png"
        )
        # sign_next.image = pathlib.Path("stimulus") / "roadsigns" / f"{pre_cue}.png"

        # direction_marker.text = current_direction
        trials.addData("block_id", block_id)
        trials.addData("wait_time", wait_time)
        trials.addData("time_trialstart", clock.getTime())
        circle.reset_drawing()

        wait_timer = 0
        first_colored_flip = None
        if current_state in ["clockwise", "counterclockwise"]:
            last_moving_state = current_state
            current_circle_color = COLORS["circle_green"]
            circle.outer_circle.color = hex_to_psychopy_rgb(current_circle_color)
            # points.color = COLORS["points_gray"]

            # wait for first input IN THE CORRECT DIRECTION

            while not (
                circle.has_drawing_samples()
                and circle.drawing_correct_direction(current_state)
            ):
                circle.draw()
                # sign_next.draw()
                if wait_timer > 2 * FPS:
                    newsize = 7 + np.sin(2 * np.pi * wait_timer / 30)
                    sign_this.size = (newsize, newsize)
                sign_this.draw()
                flip_ts = win.flip()
                if first_colored_flip is None:
                    first_colored_flip = flip_ts
                check_exit(keyboard, ttl)
                wait_timer += 1
            print(f"Found {current_state} drawing, continuing")

            t = circle.first_touch_edge_timestamp("down", not_before=first_colored_flip)
            trials.addData("time_drawing_started", t)
        else:  # stop
            current_circle_color = COLORS["circle_red"]
            circle.outer_circle.color = hex_to_psychopy_rgb(current_circle_color)
            # only start stop time duration after we stop drawing
            while circle._touch:
                circle.draw()
                # sign_next.draw()
                if wait_timer > 2 * FPS:
                    newsize = 7 + np.sin(2 * np.pi * wait_timer / 30)
                    sign_this.size = (newsize, newsize)
                sign_this.draw()
                flip_ts = win.flip()
                if first_colored_flip is None:
                    first_colored_flip = flip_ts
                check_exit(keyboard, ttl)
                wait_timer += 1
            t = circle.first_touch_edge_timestamp("up", not_before=first_colored_flip)
            trials.addData("time_drawing_stopped", t)
        trials.addData("time_first_colored_frame", first_colored_flip)
        sign_this.size = (4, 4)
        # continue for interpolation_time seconds
        for frame, interp_color in zip(
            range(int(FPS * interpolation_time)),
            interpolate_color(
                current_circle_color,
                COLORS["circle_gray"],
                int(FPS * interpolation_time),
            ),
        ):
            circle.outer_circle.color = interp_color
            circle.draw()
            # sign_next.draw()
            sign_this.draw()
            latest_frame_flip = win.flip()
            if first_colored_flip is None:
                first_colored_flip = latest_frame_flip
            check_exit(keyboard, ttl)

        trials.addData("time_gray_start", latest_frame_flip)
        # continue with the gray "Move time" circle
        circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_gray"])
        for _ in range(int(FPS * (wait_time - interpolation_time))):
            circle.draw()
            # sign_next.draw()
            sign_this.draw()
            latest_frame_flip = win.flip()
            check_exit(keyboard, ttl)

        # pre_round_points += get_points(
        #     current_state, current_direction, circle.count_rotations()
        # )

        trials.addData("time_trialend", latest_frame_flip)
        trials.addData("reaction_time", t - first_colored_flip)
        logger.debug(f"Saving {len(circle.wacom_data)} rows of movement data")
        movement_data = circle.wacom_data.export()
        # logger.info(f"{circle.wacom_data=}")
        # if current_state == "go":'
        # reaction time = time_drawing_started - time_trialstart
        # if current_state == "stop":
        # reaction_time = time_drawing_stopped - time_trialstart
        trials.addData("wacom_data", movement_data)
        trials.addData("state", current_state)
        # trials.addData("cued_state", pre_cue)
        exp.nextEntry()
        current_state = next_state


def run_goodbye(
    win: visual.Window,
    keyboard: Keyboard,
    mouse: Mouse,
    ttl: ExperimentHandler | None,
    state: dict,
):

    text = visual.TextStim(
        win,
        text="This experiment session is completed.\nPress any key to exit.",
        wrapWidth=80,
    )
    # TODO: keep recording ttl until it ends
    while any(mouse.getPressed()):
        text.draw()
        win.flip()
    while not any(get_key_presses(keyboard, ttl)) and not any(mouse.getPressed()):
        text.draw()
        win.flip()


def get_info(state_path: pathlib.Path) -> dict[str, str]:
    """
    Two ways of running
    - in lab, ask patient info, errors allowed for debugging
    - at home, don't ask, never crash
    """
    if state_path.exists():
        with open(state_path) as f:
            state = json.load(f)
        return state
    else:
        dialog = Dlg(title="Stop Signal circle", alwaysOnTop=True)
        dialog.addField(key="patient", label="Patient*", required=True)
        dialog.addField(key="mode", label="Mode*", choices=["laboratory", "home"])
        # dialog.addField(
        #     key="run",
        #     label="Run*",
        #     required=True,
        #     initial="surgery/run-1",
        #     choices=["training", "surgery/run-1", "surgery/run-2"],
        # )
        data = dialog.show()
        dialog.validate()
        if data is not None and all(data.values()):
            # logger.info(data)
            retval = dict(data)
            retval["completed_blocks"] = []
            return retval
        else:
            raise ValueError("Dialog input invalid")


def ask_save_state(
    state_path: pathlib.Path,
    state: dict,  # , task_trials: TrialHandler
):
    # assert type(task_trials.extraInfo) is dict
    # state["completed_blocks"].append(task_trials.extraInfo["block"])

    if state["mode"] == "laboratory":
        dialog = Dlg(title="Save state and go to at-home mode?", alwaysOnTop=True)
        dialog.addText(f"Patient: {state['patient']} ")
        dialog.addField(key="gohome", label="Go to home mode?", choices=["yes", "no"])
        data = dialog.show()
        if data["gohome"] == "yes":
            state["mode"] = "home"
            with open(state_path, "w") as f:
                json.dump(state, f)
    elif state["mode"] == "home":
        with open(state_path, "w") as f:
            json.dump(state, f)


def run_intro(
    win: visual.Window,
    keyboard: Keyboard,
    mouse: Mouse,
    ttl: ExperimentHandler | None,
    block,
    state: dict,
    message: visual.TextStim,
):

    if state["mode"] == "laboratory":
        show_instructions(
            win,
            message,
            keyboard,
            ttl,
            mouse,
            [
                "Opgaven er at køre så mange omgange du kan.\nNår der bliver rødt skal du stoppe indtil det bliver grønt igen.",
                "Du kan blive bedt om at køre med og imod urets retning.\n\nTrafikskiltet viser hvilken retning du skal køre.",
                f"Brug {block['hand']} hånd.\nTryk når du er klar til at tegne",
            ],
        )

    elif state["mode"] == "home":
        show_instructions(
            win,
            message,
            keyboard,
            ttl,
            mouse,
            [
                "Kør omgange når der bliver grønt, stop med at tegne når der bliver rødt",
                "Registrer en hændelse på din DBS telefon nu.\n\nTryk når du er klar til at tegne",
            ],
        )


def show_instructions(
    win: visual.Window,
    message: visual.TextStim,
    keyboard: Keyboard,
    ttl: ExperimentHandler | None,
    mouse: Mouse,
    text: Union[str, list[str]],
    min_wait: int = 0,
    wait_over_message: str | None = None,
):

    if type(text) is str:
        text = [text]

    message.color = "white"
    message.alignText = "left"

    text_idx = 0
    message.text = text[text_idx]
    message.draw()
    win.flip()
    print("INSTRUCTIONS", text)

    frame = 0
    while True:
        message.draw()
        win.flip()
        frame += 1
        if wait_over_message is not None and frame > min_wait:
            # TODO: this system doesn't work for multi page instructions
            message.text += wait_over_message
            wait_over_message = None
        for key in get_key_presses(keyboard, ttl):
            if key in KEY_LEFT:
                if text_idx > 0:
                    text_idx -= 1
                    message.text = text[text_idx]
                    continue
                # elif len(text) == 1:
                #     # for 1 length messages, continue on any button
                #     # continue from instructions
                #     return
            else:  # key in KEY_RIGHT:
                # any key continues instructions
                if text_idx < len(text) - 1:
                    text_idx += 1
                    message.text = text[text_idx]
                    continue
                elif frame > min_wait:
                    logger.debug(f"Exiting pause after {frame} frames")
                    return
        if mouse.getPressed()[0]:  # left click -> continue
            while mouse.getPressed()[0]:  # wait for de-press
                core.wait(0.01)
            if text_idx < len(text) - 1:
                text_idx += 1
                message.text = text[text_idx]
                continue
            elif frame > min_wait:
                logger.debug(f"Exiting pause after {frame} frames")
                return

        elif mouse.getPressed()[1]:  # middle click -> go back
            while mouse.getPressed()[1]:  # wait for de-press
                core.wait(0.01)
            if text_idx > 0:
                text_idx -= 1
                message.text = text[text_idx]
                continue

        elif mouse.getPressed()[2]:  # right click -> go back
            while mouse.getPressed()[2]:  # wait for de-press
                core.wait(0.01)
            if text_idx > 0:
                text_idx -= 1
                message.text = text[text_idx]
                continue


def peek_next_trial(trials: TrialHandler) -> dict | None:
    """
    Based on TrialHandler.__next__, but without changing state
    """

    if trials.thisTrialN == -1:  # before first trial
        return trials.trialList[trials.sequenceIndices[0][0]]

    nextTrialN = trials.thisTrialN + 1
    if nextTrialN == len(trials.trialList):
        # start a new repetition
        nextTrialN = 0
        nextRepN = trials.thisRepN + 1
    else:
        nextRepN = trials.thisRepN

    if nextRepN > trials.nReps:
        return None

    nextIndex = trials.sequenceIndices[nextTrialN][nextRepN]
    return trials.trialList[nextIndex]


def calc_next_state(current_state: str, last_moving_state: str, switch_statement: str):
    """
    Given a current state (ie "clockwise") and a result for the state switching ("switch to the expected")
    return the next state (ie "stop").

    last_moving_state is here to differentiate between stop (came from clockwise) and stop (came from counterclockwise)
    """
    match switch_statement:
        case "stay":
            return current_state
        case "switch_expected":
            match current_state:
                case "stop":
                    if last_moving_state == "clockwise":
                        return "counterclockwise"
                    elif last_moving_state == "counterclockwise":
                        return "clockwise"
                case "clockwise":
                    return "stop"
                case "counterclockwise":
                    return "stop"
        case "switch_unexpected":
            match current_state:
                case "stop":
                    return last_moving_state
                case "clockwise":
                    return "counterclockwise"
                case "counterclockwise":
                    return "clockwise"
        case _:
            raise KeyError


def calc_precue(
    current_state: str,
    next_state: str,
    last_moving_state: str,
    precue_trial_status: str,
) -> str:
    """What should we display for the "upcoming"?"""
    match precue_trial_status:
        case "reliable":
            return next_state
        case "unreliable_none":
            return "unknown"
        case "unreliable_stay":
            return current_state
        case "unreliable_expected":
            match current_state:
                case "stop":
                    if last_moving_state == "clockwise":
                        return "counterclockwise"
                    elif last_moving_state == "counterclockwise":
                        return "clockwise"
                case "clockwise":
                    return "stop"
                case "counterclockwise":
                    return "stop"
                case _:
                    raise KeyError
        case "unreliable_unexpected":
            match current_state:
                case "stop":
                    return last_moving_state
                case "clockwise":
                    return "counterclockwise"
                case "counterclockwise":
                    return "clockwise"
                case _:
                    raise KeyError
        case _:
            raise KeyError


def block_ok_rare_gap(
    trials: TrialHandler, order: np.ndarray, min_gap: int = 2
) -> bool:
    """order: this block's trial indices, in presentation order."""
    last_rare = -1
    for pos, idx in enumerate(order):
        if trials.trialList[idx]["timetype"] == "rare":
            if pos - last_rare - 1 < min_gap:
                return False
            last_rare = pos
    return True


def resample_trials_constraint(
    trials: TrialHandler, block_ok: Callable, max_attempts: int = 10000
):
    seq = trials.sequenceIndices
    rng = np.random.default_rng(
        trials.seed
    )  # TODO: is there a problem reusing this seed?
    for block in range(seq.shape[1]):
        for it in range(max_attempts):
            if block_ok(trials, seq[:, block]):
                logger.info(
                    f"Found valid order for block {block} after {it + 1} attempts"
                )
                break
            rng.shuffle(seq[:, block])
        else:
            # raise RuntimeError()
            logger.exception(
                f"No valid order found for block {block} after {it + 1} attempts"
            )


def calc_wait_time(trial: dict) -> float:
    match trial["timetype"]:
        case "common":
            return scipy.stats.uniform.rvs(
                loc=4,
                scale=2,
            )
        case "rare":
            return scipy.stats.uniform.rvs(
                loc=2,
                scale=1,
            )
        case _:
            raise KeyError


def ttl_has_gone_quiet(clock, keyboard, ttl: ExperimentHandler):
    """
    check that it has been at least 1 second + epsilon since the last ttl trigger
    """
    # process input buffer
    list(get_key_presses(keyboard, ttl))
    last_stamp = ttl.entries[-1].get("stamp")
    if last_stamp is None:
        return True
    logger.debug(f"Waiting for TTL to quet.. {last_stamp=}")
    return (clock.getTime() - last_stamp) >= 2  # 2 seconds


def setup_ttl(
    state: dict,
    root: pathlib.Path,
    timestamp: str,
    task: str = "stopsignal_circle",
) -> ExperimentHandler | None:
    if state["mode"] == "laboratory":
        return ExperimentHandler(
            dataFileName=root
            / "data"
            / "{task}_{patient}_{datetime}_ttl.csv".format(
                task=task, patient=state["patient"], datetime=timestamp
            ),
            savePickle=False,
            saveWideText=False,
            name=task,
            extraInfo=state,
        )
    else:
        logger.warning("No TTL set up")
        return None


def main():
    root = pathlib.Path(sys.argv[0]).parent.parent.parent
    state_path = root / "stop_signal_state.json"
    state = get_info(state_path)
    logger.debug(f"Got state {state}")

    win = visual.Window(
        # FIXME screen settings
        # size=ExperimentSettings.screen["resolution"],
        # screen=ExperimentSettings.screen["screen"],
        size=[1920, 1200],
        #
        fullscr=True,
        waitBlanking=True,
        monitor="default",
        units="deg",
        checkTiming=False,
        color="black",
    )
    # maintain focus
    win.winHandle.push_handlers(
        on_deactivate=lambda: win.winHandle.activate(),
    )
    win.flip()
    logger.info("Window initialized")
    mouse = Mouse(win=win, visible=True, newPos=(0, 0))
    logger.info("Mouse initialized")
    keyboard = Keyboard()
    logger.info("Keyboard initialized")
    clock = core.Clock()
    psychopy_logging.setDefaultClock(clock)
    logger.info("Clock initialized")
    wacom = WacomPen(clock=clock)
    logger.info("Wacom tablet initialized")
    circle = DrawingCircle(
        win,
        wacom,
        clock,
        radius=6,
        circleWidth=5,
        backgroundColor="black",
        pos=(0, 0),
    )
    sign_this = visual.ImageStim(win, pos=(0, 0), size=(4, 4))
    # sign_next = visual.ImageStim(win, pos=(0, 2.5), size=(2, 2))
    logger.info("Circle stim initialized")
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
    logger.info("Text stim initialized")
    start_timestamp = datetime.datetime.now().isoformat()
    ttl = setup_ttl(state, root, start_timestamp)
    # direction_marker = visual.TextStim(
    #     win, text="<<", pos=(0, 13), height=4, color="gray"
    # )
    # points = visual.TextStim(win, text="0", pos=(0, 0), height=3, color="grey")

    logger.info("ttl initialized")

    exp = ExperimentHandler(
        dataFileName=root
        / "data"
        / "stopsignal_circle_{patient}_{datetime}.csv".format(
            patient=state["patient"], datetime=start_timestamp
        ),
        savePickle=False,
        saveWideText=False,
        name="Stop signal circle drawing",
        extraInfo=state,
    )
    # task_trials = TrialHandler(
    #     createFactorialTrialList({"direction": ["<<", ">>"]}),
    #     method="sequential",
    #     nReps=1,
    # )

    # simplified specification assuming p(draw|stop) = p(stop|draw) and p(draw|draw) = p(stop|stop)
    # NOTE: if you make rares too common, the constraint for 2+ gaps will be too hard to fulfill
    task_trial_list = [
        # 2 / (2+6) = 25% of trials are oddballs
        {"trialtype": "switch_expected", "timetype": "common", "weight": 9},
        {"trialtype": "switch_expected", "timetype": "rare", "weight": 3},
        {"trialtype": "switch_unexpected", "timetype": "common", "weight": 9},
        {"trialtype": "switch_unexpected", "timetype": "rare", "weight": 3},
        {"trialtype": "stay", "timetype": "common", "weight": 9},
        {"trialtype": "stay", "timetype": "rare", "weight": 3},
    ]

    hands = ["venstre", "højre"]
    random.shuffle(hands)  # random starting hand
    task_blocks = TrialHandler(
        [
            {"blocktype": "standard", "hand": hands[0]},
            {"blocktype": "standard", "hand": hands[1]},
        ],
        nReps=3,
    )
    exp.addLoop(task_blocks)

    logger.info("Experiment data initialized")
    try:
        run_intro(
            win, keyboard, mouse, ttl, peek_next_trial(task_blocks), state, message
        )
        run_circledrawing_stopsignal_blocks(
            win,
            clock,
            circle,
            keyboard,
            sign_this,
            message,
            mouse,
            wacom,
            # sign_next,
            exp,
            ttl,
            task_trial_list,
            task_blocks,
        )
        run_goodbye(win, keyboard, mouse, ttl, state)
        ask_save_state(state_path, state)
    except Exception:
        logger.exception("Critical error")
    finally:
        circle.wacom_data._buf.view((np.float64, len(circle.wacom_data._buf.dtype)))[
            : circle.wacom_data._n, :
        ]
        with np.printoptions(threshold=sys.maxsize, linewidth=sys.maxsize):
            with open("wacom_buffer.csv", "w") as f:
                np.savetxt(
                    f,
                    circle.wacom_data[:, :],
                    fmt="%g",
                    delimiter=",",
                    header=",".join(circle.drawing_data_names),
                )
        exp.saveAsWideText(exp.dataFileName, fileCollisionMethod="overwrite")
        if ttl is not None:
            while not ttl_has_gone_quiet(clock, keyboard, ttl):
                win.flip()
            ttl.saveAsWideText(ttl.dataFileName, fileCollisionMethod="overwrite")
        win.close()
        exp.close()
        logger.info("Data saved.")
        wacom.close()


if __name__ == "__main__":
    main()
