# benign_program.py

import time
import random

print("Running benign program...\n")

for i in range(10):
    cpu_usage = random.uniform(1, 10)
    memory_usage = random.uniform(1, 5)

    print(f"Iteration {i+1}: CPU={cpu_usage:.2f}%, Memory={memory_usage:.2f}%")
    time.sleep(1)

print("\n Benign program finished.")