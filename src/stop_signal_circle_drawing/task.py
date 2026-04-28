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

import numpy as np
from psychopy import core, monitors, visual
from psychopy.data import (
    ExperimentHandler,
    TrialHandler,
    TrialHandlerExt,
    createFactorialTrialList,
)
from psychopy.event import Mouse
from psychopy.gui.qtgui import Dlg
from psychopy.hardware.keyboard import Keyboard
from psychopy_dblab_stim import DrawingCircle

from .colors import hex_to_psychopy_rgb, interpolate_color

FPS = 60

"""
TODO

- "yellow state" when drawing wrong direction
- points per completed round

"""

COLORS = {
    "points_green": "green",
    "points_red": "red",
    "points_gray": "gray",
    "points_yellow": "yellow",
    "circle_green": "#31a354",
    "circle_red": "#f03b20",
    "circle_gray": "#9e9e9e",  # or keep lightness of the green with #5c5c5c
}


def check_exit(keyboard: Keyboard):
    for key in keyboard.getKeys():
        if key == "escape":
            raise KeyboardInterrupt


def run_circledrawing_stopsignal_trial(
    win: visual.Window,
    clock: core.Clock,
    circle: DrawingCircle,
    keyboard: Keyboard,
    direction_marker: visual.TextStim,
    points: visual.TextStim,
    exp: ExperimentHandler,
    trials: TrialHandler,
    # fixation_time=1,
    go_time: float = 1,
    move_time: tuple[float, float] = (3, 5),
    # stop_time: tuple[float, float] = (1, 2),
):
    # TODO(maybe): check that 2. drawing right way around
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

    # wait for first input
    while not circle.has_samples():
        circle.draw()
        direction_marker.draw()
        points.draw()
        win.flip()
        check_exit(keyboard)
    for frame, interp_color in zip(
        range(int(FPS * go_time)),
        interpolate_color(
            COLORS["circle_green"],
            COLORS["circle_gray"],
            int(FPS * go_time),
        ),
    ):
        if circle.in_ongoing_line:
            points.text = str(int(points.text) + 1)
            points.color = COLORS["points_green"]
        circle.outer_circle.color = interp_color
        circle.draw()
        direction_marker.draw()
        points.draw()
        win.flip()
        check_exit(keyboard)

    circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_gray"])
    for _ in range(int(FPS * wait_time)):
        if circle.in_ongoing_line:
            points.text = str(int(points.text) + 1)
            points.color = COLORS["points_green"]
        circle.draw()
        direction_marker.draw()
        points.draw()
        win.flip()
        check_exit(keyboard)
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
                check_exit(keyboard)
            trials.addData("time_drawing_started", clock.getTime())
        else:  # stop
            current_circle_color = COLORS["circle_red"]
            circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_red"])
            points.color = COLORS["points_gray"]
            # only start stop time duration after we stop drawing
            while circle.in_ongoing_line:
                if circle.in_ongoing_line:
                    points.text = str(int(points.text) - 1)
                    points.color = COLORS["points_red"]
                circle.draw()
                direction_marker.draw()
                points.draw()
                win.flip()
                check_exit(keyboard)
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
            if current_state == "go" and circle.in_ongoing_line:
                points.text = str(int(points.text) + 1)
                points.color = COLORS["points_green"]
            elif current_state == "stop" and circle.in_ongoing_line:
                points.text = str(int(points.text) - 1)
                points.color = COLORS["points_red"]

            circle.outer_circle.color = interp_color
            circle.draw()
            direction_marker.draw()
            points.draw()
            win.flip()
            check_exit(keyboard)

        trials.addData("time_gray_start", clock.getTime())
        # continue with the gray "Move time" circle
        circle.outer_circle.color = hex_to_psychopy_rgb(COLORS["circle_gray"])
        for _ in range(int(FPS * wait_time)):
            if current_state == "go" and circle.in_ongoing_line:
                points.text = str(int(points.text) + 1)
                points.color = COLORS["points_green"]
            elif current_state == "stop" and circle.in_ongoing_line:
                points.text = str(int(points.text) - 1)
                points.color = COLORS["points_red"]
            circle.draw()
            direction_marker.draw()
            points.draw()
            win.flip()
            check_exit(keyboard)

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


def run_goodbye(win: visual.Window, keyboard: Keyboard, state: dict):

    text = visual.TextStim(
        win,
        text="This experiment session is completed.\nPress any key to exit.",
        wrapWidth=80,
    )
    while not keyboard.getKeys():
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
            print(data)
            return dict(data)
        else:
            raise ValueError("Dialog input invalid")


def ask_save_state(state_path: pathlib.Path, state: dict):
    if state["mode"] == "laboratory":
        dialog = Dlg(title="Save state and go to at-home mode?", alwaysOnTop=True)
        dialog.addText(f"Patient: {state['patient']} ")
        dialog.addField(key="gohome", label="Go to home mode?", choices=["yes", "no"])
        data = dialog.show()
        if data["gohome"] == "yes":
            with open(state_path, "w") as f:
                state["mode"] = "home"
                json.dump(state, f)


def main():
    root = pathlib.Path(sys.argv[0]).parent.parent.parent
    state_path = root / "stop_signal_state.json"
    state = get_info(state_path)

    win = visual.Window(
        # FIXME screen settings
        # size=ExperimentSettings.screen["resolution"],
        # screen=ExperimentSettings.screen["screen"],
        size=[2560, 1440],
        #
        fullscr=True,
        waitBlanking=False,
        monitor="default",
        units="deg",
        checkTiming=False,
        color="black",
    )
    mouse = Mouse(win=win, visible=True, newPos=(0, 0))
    keyboard = Keyboard()
    clock = core.Clock()
    circle = DrawingCircle(
        win,
        mouse,
        clock,
        # pre-allocate np.ndarrays for the mouse positions across all frames
        max_drawing_segments=100,
        max_drawing_samples=FPS * 100,  # TODO: bigger buffer?
        backgroundColor="black",
    )
    direction_marker = visual.TextStim(
        win, text="<<", pos=(0, 13), height=4, color="gray"
    )
    points = visual.TextStim(win, text="0", pos=(0, 0), height=3, color="grey")

    exp = ExperimentHandler(
        dataFileName=root
        / "logs"
        / "stopsignal_circle_{patient}_{datetime}.csv".format(
            patient=state["patient"], datetime=datetime.datetime.now().isoformat()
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

    try:
        run_circledrawing_stopsignal_trial(
            win, clock, circle, keyboard, direction_marker, points, exp, task_trials
        )
        run_goodbye(win, keyboard, state)
        ask_save_state(state_path, state)
    finally:
        exp.saveAsWideText(exp.dataFileName, fileCollisionMethod="overwrite")
        win.close()
        exp.close()


if __name__ == "__main__":
    main()
