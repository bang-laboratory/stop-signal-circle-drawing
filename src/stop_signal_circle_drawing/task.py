# /bin/env python3

"""
On linux, set the wacom tablet to use the appropriate screen
xsetwacom --set 'Wacom Intuos S Pen stylus' MapToOutput DP-3-3
"""

import colorsys
import datetime
import json
import pathlib
import sys
from typing import Generator, Union

import numpy as np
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
from psychopy_dblab_stim import DrawingCircle

from .colors import hex_to_psychopy_rgb, interpolate_color

FPS = 60
KEY_LEFT = ["left", "1", "z"]
KEY_RIGHT = ["right", "2", "x"]
KEY_TTL = "t"

logging.console.setLevel(logging.DEBUG)

"""
TODO

- "yellow state" when drawing wrong direction
- points back to gray when not drawing
- sounds? car animation?
- penalty by time instead. scale by reward in previous go trial

"""

COLORS = {
    "points_green": "green",
    "points_red": "red",
    "points_gray": "gray",
    "points_yellow": "yellow",
    "circle_green": "#31a354",
    "circle_red": "#f03b20",
    "circle_gray": "#9e9e9e",
}


def check_exit(keyboard: Keyboard, ttl: ExperimentHandler | None):
    # print(f"Checking for keypresses: {keyboard}")
    for key in keyboard.getKeys(waitRelease=False):
        print(f"Keypress: {key}")
        if key == KEY_TTL and ttl is not None:
            ttl.addData("stamp", key.rt)
            ttl.nextEntry()
        if key == "escape":
            raise KeyboardInterrupt


def get_key_presses(
    keyboard: Keyboard, ttl: ExperimentHandler | None
) -> Generator[KeyPress, None, None]:
    # print(f"Checking for keypresses: {keyboard}")
    for key in keyboard.getKeys(waitRelease=False):
        print(f"Keypress: {key}")
        if key == KEY_TTL and ttl is not None:
            ttl.addData("stamp", key.rt)
            ttl.nextEntry()
        if key == "escape":
            raise KeyboardInterrupt
        else:
            yield key


def get_points(state: str, direction: str, rotations: list[np.array]) -> float:
    PENALTY_CONSTANT = -1  # points per rotation

    if state == "go":
        return (
            sum(
                np.maximum(x, 0) if direction == ">>" else np.maximum(-x, 0)
                for x in rotations
            )
            * 10
        )
    elif state == "stop":
        return sum(abs(segment) * PENALTY_CONSTANT for segment in rotations) * 10


def run_circledrawing_stopsignal_trial(
    win: visual.Window,
    clock: core.Clock,
    circle: DrawingCircle,
    keyboard: Keyboard,
    direction_marker: visual.TextStim,
    points: visual.TextStim,
    exp: ExperimentHandler,
    ttl: ExperimentHandler | None,
    trials: TrialHandler,
    # fixation_time=1,
    go_time: float = 1,
    move_time: tuple[float, float] = (3, 5),
    # stop_time: tuple[float, float] = (1, 2),
):
    # TODO questions for authors
    # - can we see script
    # - timings
    # - whats the reason for switching directions

    # initial state
    current_direction = "<<"
    current_state = "go"

    ##############
    # initial "go" signal pre-trial
    circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_green"])
    direction_marker.text = current_direction
    wait_time = move_time[0] + np.random.exponential(scale=move_time[1] - move_time[0])
    pre_round_points = 0

    # wait for first input
    while not circle.has_samples():
        circle.draw()
        direction_marker.draw()
        points.draw()
        win.flip()
        check_exit(keyboard, ttl)
    for frame, interp_color in zip(
        range(int(FPS * go_time)),
        interpolate_color(
            COLORS["circle_green"],
            COLORS["circle_gray"],
            int(FPS * go_time),
        ),
    ):
        if circle.in_ongoing_line:
            points.text = f"{pre_round_points + get_points(current_state, current_direction, circle.count_rotations()):.0f}"
            points.color = COLORS["points_green"]
        circle.outer_circle.color = interp_color
        circle.draw()
        direction_marker.draw()
        points.draw()
        win.flip()
        check_exit(keyboard, ttl)

    circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_gray"])
    for _ in range(int(FPS * wait_time)):
        if circle.in_ongoing_line:
            points.text = f"{pre_round_points + get_points(current_state, current_direction, circle.count_rotations()):.0f}"
            points.color = COLORS["points_green"]
        circle.draw()
        direction_marker.draw()
        points.draw()
        win.flip()
        check_exit(keyboard, ttl)

    # print(list(circle.count_rotations()))
    #
    pre_round_points += get_points(
        current_state, current_direction, circle.count_rotations()
    )

    circle.reset_drawing()

    #############
    # each trial is either a "stop" or "go" signal + a variable time gray "continue" period
    for trial in trials:
        # unit: seconds. resolution: 1 frame
        # first param: min time
        # second param: mean exponential extra time after min
        wait_time = move_time[0] + np.random.exponential(
            scale=move_time[1] - move_time[0]
        )

        if trial["trialtype"] == "switch":
            if current_state == "go":
                current_state = "stop"
                # switch direction when we go from "go" to "stop" to prepare for next go
                current_direction = "<<" if current_direction == ">>" else ">>"
            else:  # came from "stop"
                current_state = "go"
        else:  # trialtype = "stay"
            pass

        direction_marker.text = current_direction
        trials.addData("move_duration", wait_time)
        trials.addData("time_trialstart", clock.getTime())

        if current_state == "go":
            current_circle_color = COLORS["circle_green"]
            circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_green"])
            points.color = COLORS["points_gray"]

            # wait for first input
            while not circle.has_samples():
                circle.draw()
                direction_marker.draw()
                points.draw()
                win.flip()
                check_exit(keyboard, ttl)
            trials.addData("time_drawing_started", clock.getTime())
        else:  # stop
            current_circle_color = COLORS["circle_red"]
            circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_red"])
            points.color = COLORS["points_gray"]
            # only start stop time duration after we stop drawing
            while circle.in_ongoing_line:
                if circle.in_ongoing_line:
                    points.text = f"{pre_round_points + get_points(current_state, current_direction, circle.count_rotations()):.0f}"
                    points.color = COLORS["points_red"]
                circle.draw()
                direction_marker.draw()
                points.draw()
                win.flip()
                check_exit(keyboard, ttl)
            trials.addData("time_drawing_stopped", clock.getTime())

        # continue for go_time seconds
        for frame, interp_color in zip(
            range(int(FPS * go_time)),
            interpolate_color(
                current_circle_color,
                COLORS["circle_gray"],
                int(FPS * go_time),
            ),
        ):
            if circle.in_ongoing_line:
                points.text = f"{pre_round_points + get_points(current_state, current_direction, circle.count_rotations()):.0f}"
                if current_state == "go":
                    points.color = COLORS["points_green"]
                elif current_state == "stop":
                    points.color = COLORS["points_red"]

            circle.outer_circle.color = interp_color
            circle.draw()
            direction_marker.draw()
            points.draw()
            win.flip()
            check_exit(keyboard, ttl)

        trials.addData("time_gray_start", clock.getTime())
        # continue with the gray "Move time" circle
        circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_gray"])
        for _ in range(int(FPS * wait_time)):
            if circle.in_ongoing_line:
                points.text = f"{pre_round_points + get_points(current_state, current_direction, circle.count_rotations()):.0f}"
                if current_state == "go":
                    points.color = COLORS["points_green"]
                elif current_state == "stop":
                    points.color = COLORS["points_red"]
            circle.draw()
            direction_marker.draw()
            points.draw()
            win.flip()
            check_exit(keyboard, ttl)

        pre_round_points += get_points(
            current_state, current_direction, circle.count_rotations()
        )

        trials.addData("time_gray_stop", clock.getTime())
        carry_over_ongoing_line = circle.in_ongoing_line
        movement_data = circle.reset_drawing()
        circle.in_ongoing_line = carry_over_ongoing_line
        # if current_state == "go":
        # reaction time = time_drawing_started - time_trialstart
        # if current_state == "stop":
        # reaction_time = time_drawing_stopped - time_trialstart
        trials.addData("drawing_vertices", movement_data)
        exp.nextEntry()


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
    while (not get_key_presses(keyboard, ttl)) and (not any(mouse.getPressed())):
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
            # print(data)
            retval = dict(data)
            retval["completed_blocks"] = []
            return retval
        else:
            raise ValueError("Dialog input invalid")


def ask_save_state(state_path: pathlib.Path, state: dict, task_trials: TrialHandler):
    assert type(task_trials.extraInfo) is dict
    state["completed_blocks"].append(task_trials.extraInfo["block"])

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
                "Opgaven er at køre så mange omgange du kan. Når der bliver rødt skal du stoppe indtil det bliver grønt igen."
                "Du skal skiftvis køre med og imod urets retning\n\nPilen viser hvilken retning du skal køre >>",
                "Tryk når du er klar til at tegne",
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
):

    if type(text) is str:
        text = [text]

    message.color = "white"
    message.alignText = "left"

    text_idx = 0
    message.text = text[text_idx]
    message.draw()
    win.flip()

    while True:
        for key in get_key_presses(keyboard, ttl):
            if key in KEY_LEFT:
                if text_idx > 0:
                    text_idx -= 1
                    message.text = text[text_idx]
                    message.draw()
                    win.flip()
                # elif len(text) == 1:
                #     # for 1 length messages, continue on any button
                #     # continue from instructions
                #     return
            else:  # key in KEY_RIGHT:
                # any key continues instructions
                if text_idx < len(text) - 1:
                    text_idx += 1
                    message.text = text[text_idx]
                    message.draw()
                    win.flip()
                else:
                    return
        if mouse.getPressed()[0]:  # left click -> continue
            while mouse.getPressed()[0]:  # wait for de-press
                core.wait(0.01)
            if text_idx < len(text) - 1:
                text_idx += 1
                message.text = text[text_idx]
                message.draw()
                win.flip()
            else:
                return

        elif mouse.getPressed()[1]:  # middle click -> go back
            while mouse.getPressed()[1]:  # wait for de-press
                core.wait(0.01)
            if text_idx > 0:
                text_idx -= 1
                message.text = text[text_idx]
                message.draw()
                win.flip()

        elif mouse.getPressed()[2]:  # right click -> go back
            while mouse.getPressed()[2]:  # wait for de-press
                core.wait(0.01)
            if text_idx > 0:
                text_idx -= 1
                message.text = text[text_idx]
                message.draw()
                win.flip()


def setup_ttl(
    state: dict,
    root: pathlib.Path,
    timestamp: str,
    task: str = "stopsignal_circle",
) -> ExperimentHandler | None:
    if state["mode"] == "laboratory":
        return ExperimentHandler(
            dataFileName=root
            / "logs"
            / "{task}_{patient}_{datetime}_ttl.csv".format(
                task=task, patient=state["patient"], datetime=timestamp
            ),
            savePickle=False,
            saveWideText=False,
            name=task,
            extraInfo=state,
        )
    else:
        return None


def main():
    root = pathlib.Path(sys.argv[0]).parent.parent.parent
    state_path = root / "stop_signal_state.json"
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
    circle = DrawingCircle(
        win,
        mouse,
        clock,
        # pre-allocate np.ndarrays for the mouse positions across all frames
        max_drawing_segments=100,
        max_drawing_samples=FPS * 100,  # TODO: bigger buffer?
        backgroundColor="black",
    )
    print("Circle stim initialized")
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
    ttl = setup_ttl(state, root, start_timestamp)
    direction_marker = visual.TextStim(
        win, text="<<", pos=(0, 13), height=4, color="gray"
    )
    points = visual.TextStim(win, text="0", pos=(0, 0), height=3, color="grey")

    print("ttl initialized")

    exp = ExperimentHandler(
        dataFileName=root
        / "logs"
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
    task_trials = TrialHandlerExt(
        trialList=[
            {"trialtype": "switch", "weight": 4},
            {"trialtype": "stay", "weight": 1},
        ],
        nReps=2,
        method="fullRandom",
    )

    exp.addLoop(task_trials)

    print("Experiment data initialized")
    try:
        run_intro(win, keyboard, mouse, ttl, state, message)
        run_circledrawing_stopsignal_trial(
            win,
            clock,
            circle,
            keyboard,
            direction_marker,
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
