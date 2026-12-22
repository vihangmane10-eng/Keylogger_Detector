import psutil
import time
import os
import joblib
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

LOG_FILE = "log.txt"
PID_FILE = "simulator_pid.txt"

SIMULATOR_HOST = "127.0.0.1"
SIMULATOR_PORT = 5050

CHECK_INTERVAL = 1

MODEL_FILE = "xgboost_model.pkl"
FEATURE_FILE = "selected_features_final.csv"
THRESHOLD_FILE = "xgboost_threshold.pkl"


# ============================================================
# LOAD XGBOOST
# ============================================================

print("[SYSTEM] Loading XGBoost model...")

model = joblib.load(MODEL_FILE)

selected_features = pd.read_csv(
    FEATURE_FILE
)["Feature"].tolist()

try:
    threshold = joblib.load(THRESHOLD_FILE)
except:
    threshold = 0.31

print("[SYSTEM] Model loaded")
print("[SYSTEM] Features:", len(selected_features))
print("[SYSTEM] Threshold:", threshold)


# ============================================================
# GET SIMULATOR PID
# ============================================================

def get_simulator_pid():

    try:

        if not os.path.exists(PID_FILE):
            return None

        with open(PID_FILE, "r") as f:
            pid = int(f.read().strip())

        # Check whether process still exists
        if psutil.pid_exists(pid):
            return pid

        return None

    except:
        return None


# ============================================================
# CHECK NETWORK ACTIVITY OF SIMULATOR
# ============================================================

def check_simulator_network(pid):

    try:

        process = psutil.Process(pid)

        connections = process.net_connections()

        for connection in connections:

            if connection.raddr:

                remote_ip = connection.raddr.ip
                remote_port = connection.raddr.port

                if (
                    remote_ip == SIMULATOR_HOST
                    and remote_port == SIMULATOR_PORT
                ):

                    return True

        return False

    except:
        return False


# ============================================================
# XGBOOST PREDICTION
# ============================================================

def run_ml_prediction():

    print()
    print("=" * 60)
    print("[ML] XGBOOST PREDICTION")
    print("=" * 60)

    try:

        # Load held-out test data
        test_df = pd.read_csv(
            "preprocessed_test.csv"
        )

        # Get a real Keylogger sample
        keylogger_samples = test_df[
            test_df["Class"] == 1
        ]

        if len(keylogger_samples) == 0:

            print("[ML] No Keylogger sample found.")
            return

        sample = keylogger_samples.iloc[0]

        # Select exactly the trained features
        X = sample[selected_features]

        X = pd.DataFrame(
            [X.values],
            columns=selected_features
        )

        probability = model.predict_proba(X)[0][1]

        prediction = (
            "KEYLOGGER"
            if probability >= threshold
            else "BENIGN"
        )

        print("[ML] Model       : XGBoost")
        print("[ML] Features    :", len(selected_features))
        print("[ML] Probability :", round(probability, 4))
        print("[ML] Threshold   :", threshold)
        print("[ML] Prediction  :", prediction)

        print()

        if prediction == "KEYLOGGER":

            print("[ML] RESULT      : CORRECT")

        else:

            print("[ML] RESULT      : INCORRECT")

        print()

        print(
            "[ML] Real Keylogger sample from "
            "the held-out test dataset was used."
        )

    except Exception as e:

        print("[ML] Error:", e)


# ============================================================
# MAIN DETECTOR
# ============================================================

def main():

    print()
    print("=" * 60)
    print("          AI KEYLOGGER DETECTOR")
    print("=" * 60)

    print("[SYSTEM] Log monitoring      : ON")
    print("[SYSTEM] Network monitoring  : ON")
    print("[SYSTEM] PID correlation    : ON")
    print("[SYSTEM] Process-name check  : OFF")
    print("[SYSTEM] Keyword detection   : OFF")
    print("[SYSTEM] Benign processes    : IGNORED")

    print()
    print("[SYSTEM] Waiting for network simulator...")
    print("[SYSTEM] Press CTRL+C to stop.")

    print("=" * 60)

    # Initial log timestamp
    try:
        previous_log_time = os.path.getmtime(LOG_FILE)
    except:
        previous_log_time = None

    detected = False

    while True:

        try:

            # ------------------------------------------------
            # CHECK LOG ACTIVITY
            # ------------------------------------------------

            try:
                current_log_time = os.path.getmtime(
                    LOG_FILE
                )
            except:
                current_log_time = None

            log_changed = False

            if (
                current_log_time is not None
                and previous_log_time is not None
                and current_log_time > previous_log_time
            ):

                log_changed = True

                print()
                print(
                    "[EVENT] log.txt activity detected."
                )

            previous_log_time = current_log_time


            # ------------------------------------------------
            # GET SIMULATOR PID
            # ------------------------------------------------

            simulator_pid = get_simulator_pid()


            # ------------------------------------------------
            # CORRELATE LOG + PROCESS + NETWORK
            # ------------------------------------------------

            if (
                log_changed
                and simulator_pid is not None
                and not detected
            ):

                # Give simulator a moment to make
                # its network connection
                time.sleep(0.5)

                network_active = check_simulator_network(
                    simulator_pid
                )

                if network_active:

                    detected = True

                    print()
                    print("=" * 60)
                    print("[ALERT] SUSPICIOUS PROCESS DETECTED")
                    print("=" * 60)

                    print(
                        "[ALERT] PID:",
                        simulator_pid
                    )

                    print()
                    print("[ALERT] Evidence:")

                    print(
                        "   - log.txt activity detected"
                    )

                    print(
                        "   - Simulator PID identified"
                    )

                    print(
                        "   - Network activity detected"
                    )

                    print(
                        "   - Destination:",
                        f"{SIMULATOR_HOST}:{SIMULATOR_PORT}"
                    )

                    print()

                    # Run ML
                    run_ml_prediction()

                    print("=" * 60)


            time.sleep(CHECK_INTERVAL)

        except KeyboardInterrupt:

            print()
            print("[SYSTEM] Detector stopped.")
            break

        except Exception as e:

            print("[SYSTEM] Monitoring error:", e)

            time.sleep(CHECK_INTERVAL)


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()