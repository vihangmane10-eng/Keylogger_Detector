import time
import socket
import os
from datetime import datetime

LOG_FILE = "log.txt"
PID_FILE = "simulator_pid.txt"

HOST = "127.0.0.1"
PORT = 5050

INTERVAL = 1


def create_test_log():
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    fake_events = [
        "[TEST] user_event_A",
        "[TEST] user_event_B",
        "[TEST] user_event_C"
    ]

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n--- Test Event {timestamp} ---\n")

        for event in fake_events:
            f.write(event + "\n")

    print(f"[SIMULATOR] log.txt updated at {timestamp}")


def main():

    print("=" * 60)
    print("SAFE NETWORK BEHAVIOR SIMULATOR")
    print("=" * 60)

    pid = os.getpid()

    print("PID:", pid)

    with open(PID_FILE, "w") as f:
        f.write(str(pid))

    print("PID file:", PID_FILE)
    print("Log file:", LOG_FILE)
    print("Network target:", f"{HOST}:{PORT}")
    print("Log interval:", INTERVAL, "second")
    print()
    print("This program does NOT capture real keyboard input.")
    print("The network connection will remain open until stopped.")
    print("Press CTRL+C to stop.")
    print("=" * 60)

    sock = None

    try:
        # Create ONE persistent connection
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)

        print("[NETWORK] Connecting to test server...")

        sock.connect((HOST, PORT))

        print("[NETWORK] Connection established.")
        print("[NETWORK] Connection will remain active.")

        # Send initial test data
        test_data = (
            "KEYLOGGER_DETECTOR_TEST_DATA|"
            "THIS_IS_DUMMY_DATA|"
            "NOT_REAL_USER_INFORMATION"
        )

        sock.sendall(test_data.encode("utf-8"))

        print("[NETWORK] Test data sent.")

        print()
        print("[SIMULATOR] Running...")
        print("=" * 60)

        # Keep updating log while keeping the SAME connection alive
        while True:

            create_test_log()

            # Send harmless heartbeat data
            heartbeat = f"SIMULATOR_HEARTBEAT|{datetime.now()}"

            try:
                sock.sendall(heartbeat.encode("utf-8"))
                print("[NETWORK] Heartbeat sent.")
            except Exception as e:
                print("[NETWORK] Connection lost:", e)
                break

            time.sleep(INTERVAL)

    except ConnectionRefusedError:
        print("[ERROR] Test server is not running.")
        print("[ERROR] Start test_server.py first.")

    except KeyboardInterrupt:
        print()
        print("[SIMULATOR] Stopping...")

    except Exception as e:
        print("[SIMULATOR] Error:", e)

    finally:

        if sock is not None:
            try:
                sock.close()
            except:
                pass

        print("[NETWORK] Connection closed.")
        print("[SIMULATOR] Stopped.")


if __name__ == "__main__":
    main()