# /bin/env python3

"""
On linux, set the wacom tablet to use the appropriate screen
xsetwacom --set 'Wacom Intuos S Pen stylus' MapToOutput DP-3-3
"""

import datetime
import json
import pathlib
import sys

import numpy as np
from psychopy import core, monitors, visual
from psychopy.data import (
    ExperimentHandler,
    TrialHandler,
    createFactorialTrialList,
)
from psychopy.event import Mouse
from psychopy.gui.qtgui import Dlg
from psychopy.hardware.keyboard import Keyboard
from psychopy_dblab_stim import DrawingCircle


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
    exp: ExperimentHandler,
    trials: TrialHandler,
    # fixation_time=1,
    go_time: float = 0.2,
    move_time: tuple[float, float] = (3, 5),
    stop_time: tuple[float, float] = (1, 2),
):
    # TODO(maybe): check that 2. drawing right way around
    # TODO questions for authors
    # - can we see script
    # - timings
    # - whats the reason for switching directions

    for trial in trials:
        # unit: seconds. resolution: 1 frame
        # first param: min time
        # second param: mean exponential extra time after min
        move_time_actual = move_time[0] + np.random.exponential(
            scale=move_time[1] - move_time[0]
        )

        stop_time_actual = stop_time[0] + np.random.exponential(
            scale=stop_time[1] - stop_time[0]
        )

        circle.reset_drawing()  # TODO: can we ever have data here??
        circle.outer_circle.color = "green"
        trials.addData("move_duration", move_time_actual)
        trials.addData("stop_duration", stop_time_actual)
        trials.addData("time_screen_green", clock.getTime())
        direction_marker.text = trial["direction"]

        # wait for first input
        while not circle.has_samples():
            circle.draw()
            direction_marker.draw()
            win.flip()
            check_exit(keyboard)
        trials.addData("time_drawing_start", clock.getTime())
        # continue for go_time seconds
        for frame in range(int(60 * go_time)):
            circle.draw()
            direction_marker.draw()
            win.flip()
            check_exit(keyboard)

        # continue with the gray "Move time" circle
        circle.outer_circle.color = "gray"
        for frame in range(int(60 * move_time_actual)):
            circle.draw()
            direction_marker.draw()
            win.flip()
            check_exit(keyboard)
        # movement_data = circle.reset_drawing()

        # stop time
        circle.outer_circle.color = "red"
        trials.addData("time_screen_red", clock.getTime())

        while circle.in_ongoing_line:
            # only start stop time duration after we stop drawing
            circle.draw()
            direction_marker.draw()
            win.flip()
            check_exit(keyboard)
        trials.addData("time_drawing_stop", clock.getTime())
        for frame in range(int(60 * stop_time_actual)):
            circle.draw()
            direction_marker.draw()
            win.flip()
            check_exit(keyboard)
        total_data = circle.reset_drawing()
        trials.addData("drawing_vertices", total_data)
        exp.nextEntry()

        # # for segment in green_data:
        # #     print(f"{segment=}")
        # for vert, time in total_data:
        #     assert len(vert) == len(time)
        #     print(f"{vert=}, {time=}")


#    print(green_data)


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
        max_drawing_samples=60 * 10,  # TODO: bigger buffer?
        backgroundColor="black",
    )
    direction_marker = visual.TextStim(
        win, text="<<", pos=(0, 13), height=4, color="gray"
    )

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
    task_trials = TrialHandler(
        createFactorialTrialList({"direction": ["<<", ">>"]}),
        method="sequential",
        nReps=1,
    )

    exp.addLoop(task_trials)

    try:
        run_circledrawing_stopsignal_trial(
            win, clock, circle, keyboard, direction_marker, exp, task_trials
        )
        run_goodbye(win, keyboard, state)
        ask_save_state(state_path, state)
    finally:
        exp.saveAsWideText(exp.dataFileName, fileCollisionMethod="overwrite")
        win.close()
        exp.close()


if __name__ == "__main__":
    main()
